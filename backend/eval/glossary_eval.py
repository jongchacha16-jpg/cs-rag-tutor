"""용어사전 평가: 한국어 질의 → 영문 개념 매칭 품질 + 임계값 τ 선택.

왜 Recall@1 만으로는 안 되는가: 항상 최근접 개념을 돌려주면 Recall@1 은 좋아
보이지만 범위 밖 질의("점심 메뉴 추천해줘")까지 엉뚱한 용어로 오염시킨다.
그래서 **운영 임계값 τ** 가 산출물이고, Recall 은 그 τ 에서 읽는 값이다.

질의 유형을 나누는 이유 — 해결 경로가 다르다:
  T1 정확한 용어   → 별칭 정확일치로 결정적 처리 (비용·지연 0)
  T2 서술형        → 의미 유사도만이 답. 혼자 공부하는 사람은 용어를 모르고 묻는다
  T3 개념·관계형   → 정답이 여러 개일 수 있어 gold 를 리스트로 둔다
  T4 범위 밖       → **기각해야** 정답. 여기서 발동하면 RAG 질의를 오염시킨다

사용법:  python eval/glossary_eval.py [--tau 0.35] [--sweep]
"""
import argparse
import json
import sys
import time
from collections import defaultdict

sys.path.insert(0, ".")

from sqlalchemy import text as sql

from core import observability as obs
from core.config import settings
from db.postgres import SessionLocal, init_db
from services.glossary import lookup

TYPES = ("T1", "T2", "T3", "T4")
LABELS = {"T1": "정확한 용어", "T2": "서술형", "T3": "개념·관계형", "T4": "범위 밖(기각 기대)"}


def probe(db, qs, k=3):
    """질의별 후보를 한 번만 뽑아 둔다. τ 스윕이 임베딩을 재호출하지 않게 한다.

    후보 계산을 **여기서 다시 하지 않는다.** 예전에는 `resolve` 의 로직을 복제했고
    거기서 임베딩 모델 인자를 빠뜨려, 카드(3-large)와 질의(3-small)가 다른 모델로
    임베딩됐다 — 점수가 조용히 무의미해져 서술형 Recall 이 0/19 로 나왔다
    (2026-11-20). 운영 경로가 돌려주는 `Resolution.candidates` 를 그대로 쓴다.
    """
    out = []
    for q in qs:
        t0 = time.perf_counter()
        # τ=0 으로 열어 두고 후보 전체를 받는다 — 스윕은 이 점수들로만 한다.
        r = lookup.resolve(db, q["q"], k=k, tau=0.0)
        ms = (time.perf_counter() - t0) * 1000
        out.append({**q, "route": r.route, "cand": r.candidates, "ms": round(ms, 1)})
    return out


def score_at(rows, tau):
    """τ 에서의 지표. 반환: (유형별 집계, 정밀도, 재현율, macro-F1, 기각수)"""
    per = defaultdict(lambda: {"n": 0, "r1": 0, "r3": 0, "fired": 0})
    tp = fp = 0
    for r in rows:
        p = per[r["t"]]
        p["n"] += 1
        exact = r["route"] == "alias_exact"
        kept = [c for c in r["cand"] if c[0] >= tau] if not exact else r["cand"]
        fired = bool(kept)
        p["fired"] += fired
        if r["t"] == "T4":
            fp += fired
            continue
        hit1 = bool(kept) and kept[0][1] in r["gold"]
        hit3 = any(c[1] in r["gold"] for c in kept)
        p["r1"] += hit1
        p["r3"] += hit3
        tp += hit3
        fp += fired and not hit3
    pos = sum(per[t]["n"] for t in ("T1", "T2", "T3"))
    prec = tp / max(tp + fp, 1)
    rec = tp / max(pos, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    abstain = per["T4"]["n"] - per["T4"]["fired"]
    return per, prec, rec, f1, abstain


def corpus_coverage(db, qs):
    """gold 개념이 **코퍼스에 실제로 있는지**. 없으면 용어사전을 고쳐도
    최종 검색은 실패하므로, 이 수치 없이는 평가 결과를 해석할 수 없다."""
    gold = sorted({g for q in qs for g in q["gold"]})
    if not gold:
        return 0, 0, []
    rows = db.execute(sql("SELECT title FROM documents WHERE title = ANY(:t)"),
                      {"t": gold}).scalars().all()
    have = set(rows)
    return len(have), len(gold), [g for g in gold if g not in have]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau", type=float, default=settings.glossary_min_similarity)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--queries", default="eval/glossary_queries.json")
    a = ap.parse_args()

    # ORM 과 실제 스키마를 맞춘다. 멱등이며, 이게 없으면 새 컬럼이 추가된 뒤
    # 첫 ORM 질의가 psycopg UndefinedColumn 으로 죽는다 (2026-11-27 profile_meta).
    init_db()
    db = SessionLocal()
    qs = json.load(open(a.queries))
    n_concepts = db.execute(sql("SELECT count(*) FROM concepts WHERE status='ok'")).scalar()
    print(f"용어사전 {n_concepts}개 개념 / 평가 질의 {len(qs)}건 / τ={a.tau}\n")

    t0 = time.perf_counter()
    rows = probe(db, qs)
    elapsed = time.perf_counter() - t0

    per, prec, rec, f1, abstain = score_at(rows, a.tau)
    print(f"{'유형':<22}{'건수':>5}{'Recall@1':>11}{'Recall@3':>11}{'발동':>8}")
    print("-" * 60)
    for t in TYPES:
        p = per[t]
        if t == "T4":
            print(f"{LABELS[t]:<20}{p['n']:>7}{'—':>11}{'—':>11}"
                  f"{p['fired']:>6}/{p['n']}   기각 {abstain}/{p['n']}")
        else:
            print(f"{LABELS[t]:<20}{p['n']:>7}{p['r1']:>8}/{p['n']}{p['r3']:>8}/{p['n']}"
                  f"{p['fired']:>6}/{p['n']}")
    print("-" * 60)
    print(f"정밀도 {prec:.3f}  재현율(@3) {rec:.3f}  macro-F1 {f1:.3f}  네거티브 기각 {abstain}/{per['T4']['n']}")

    lat = sorted(r["ms"] for r in rows)
    print(f"\n지연: 중위 {lat[len(lat)//2]:.0f}ms, p95 {lat[int(len(lat)*0.95)]:.0f}ms "
          f"(정확일치 경로는 임베딩 호출이 없어 ~0ms)")
    print(f"전체 {elapsed:.1f}s / 질의 {len(qs)}건")

    if a.sweep:
        print(f"\n{'τ':>6}{'Recall@3':>11}{'정밀도':>9}{'재현율':>9}{'macroF1':>10}{'네거기각':>10}")
        best = None
        for i in range(15, 61):
            tau = i / 100
            p, pr, rc, ff, ab = score_at(rows, tau)
            r3 = sum(p[t]["r3"] for t in ("T1", "T2", "T3"))
            if i % 5 == 0:
                print(f"{tau:>6.2f}{r3:>8}/{sum(p[t]['n'] for t in ('T1','T2','T3'))}"
                      f"{pr:>9.3f}{rc:>9.3f}{ff:>10.3f}{ab:>7}/{p['T4']['n']}")
            if best is None or ff > best[1]:
                best = (tau, ff, pr, rc, ab)
        print(f"\n★ macro-F1 최대: τ={best[0]:.2f} (F1={best[1]:.3f}, 정밀도={best[2]:.3f}, "
              f"재현율={best[3]:.3f}, 네거티브 기각 {best[4]}/{per['T4']['n']})")

    have, total, missing = corpus_coverage(db, qs)
    print(f"\n{'='*60}\n코퍼스 커버리지: gold 개념 {have}/{total} 이 실제 문서로 존재")
    if missing:
        print("!! 아래 개념은 코퍼스에 없다 — 용어사전이 맞혀도 최종 검색은 실패한다:")
        for m in missing:
            print(f"   - {m}")
        print("   → 이 상태에서는 종단 Recall 수치를 해석할 수 없다. 코퍼스를 먼저 고칠 것.")

    print("\n--- 오답 사례 ---")
    for r in rows:
        if r["t"] == "T4":
            continue
        kept = [c for c in r["cand"] if c[0] >= a.tau] or (
            r["cand"] if r["route"] == "alias_exact" else [])
        if not any(c[1] in r["gold"] for c in kept):
            top = f"{kept[0][1]} ({kept[0][0]:.3f})" if kept else f"기각 (최고 {r['cand'][0][0]:.3f})"
            print(f"  X [{r['t']}] {r['q']}\n        → {top}   기대 {r['gold']}")
    for r in rows:
        if r["t"] != "T4":
            continue
        kept = [c for c in r["cand"] if c[0] >= a.tau]
        if kept:
            print(f"  ! [T4] {r['q']} → {kept[0][1]} ({kept[0][0]:.3f}) — 오염")
    obs.flush()


if __name__ == "__main__":
    main()
