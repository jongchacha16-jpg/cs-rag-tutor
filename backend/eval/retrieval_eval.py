"""종단 검색 평가: 용어사전 확장이 **실제 검색 결과**를 개선하는가.

이것이 용어사전 계층의 존재 근거가 되는 유일한 수치다. `glossary_eval.py` 의
라우팅 정확도는 진단값이고, 여기서 재는 것은 "정답 문서가 상위 k 에 들어오는가"다.

같은 질의를 두 번 돌린다:
  baseline  — 원문 질문 그대로 (현재 운영 동작)
  expanded  — 용어사전으로 영문 용어를 덧붙인 질문
두 다리(벡터/어휘)의 기여를 따로 남겨 어느 쪽이 개선을 만들었는지 구분한다.

사용법:  python eval/retrieval_eval.py [--k 5]
"""
import argparse
import json
import sys
import time
from collections import defaultdict

sys.path.insert(0, ".")

from sqlalchemy import text as sql

from core import observability as obs
from db.postgres import SessionLocal, init_db
from services.glossary import lookup
from services.retrieval import hybrid

LABELS = {"T1": "정확한 용어", "T2": "서술형", "T3": "개념·관계형", "T4": "범위 밖"}


def run_one(db, q, subject, k):
    t0 = time.perf_counter()
    hits = hybrid.search(db, q, subject, k=k)
    return {"titles": [h["title"] for h in hits],
            "max_sim": round(max((h.get("sim") or 0) for h in hits), 4) if hits else 0.0,
            "fts": fts_terms(q),
            "ms": round((time.perf_counter() - t0) * 1000, 1)}


def fts_terms(q):
    return hybrid.fts_query(q)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--queries", default="eval/glossary_queries.json")
    a = ap.parse_args()

    # ORM 과 실제 스키마를 맞춘다. 멱등이며, 이게 없으면 새 컬럼이 추가된 뒤
    # 첫 ORM 질의가 psycopg UndefinedColumn 으로 죽는다 (2026-11-27 profile_meta).
    init_db()
    db = SessionLocal()
    qs = [q for q in json.load(open(a.queries)) if q["gold"]]   # 네거티브는 제외
    docs = db.execute(sql("SELECT count(*) FROM documents")).scalar()
    chunks = db.execute(sql("SELECT count(*) FROM chunks")).scalar()
    print(f"코퍼스 {docs}문서 / {chunks}청크 · 평가 질의 {len(qs)}건 · k={a.k}\n")

    # gold 개념이 코퍼스에 있는지부터 — 없으면 그 질의의 실패는 해석 불가
    gold_all = sorted({g for q in qs for g in q["gold"]})
    present = set(db.execute(sql("SELECT title FROM documents WHERE title = ANY(:t)"),
                             {"t": gold_all}).scalars().all())
    print(f"gold 개념 커버리지: {len(present)}/{len(gold_all)}")
    if len(present) < len(gold_all):
        print("  코퍼스에 없는 개념:", ", ".join(g for g in gold_all if g not in present))
    print()

    per = defaultdict(lambda: {"n": 0, "base": 0, "exp": 0, "gained": [], "lost": []})
    rows = []
    for q in qs:
        # 커버리지 밖 질의는 집계에서 빼고 따로 센다 — 섞으면 수치가 오염된다
        covered = any(g in present for g in q["gold"])
        res = lookup.resolve(db, q["q"])
        eq = lookup.expand(q["q"], res.terms)
        b = run_one(db, q["q"], q["subject"], a.k)
        e = run_one(db, eq, q["subject"], a.k)
        bh = any(t in q["gold"] for t in b["titles"])
        eh = any(t in q["gold"] for t in e["titles"])
        rows.append({**q, "covered": covered, "terms": res.terms, "route": res.route,
                     "b": b, "e": e, "bh": bh, "eh": eh})
        if not covered:
            continue
        p = per[q["t"]]
        p["n"] += 1
        p["base"] += bh
        p["exp"] += eh
        if eh and not bh:
            p["gained"].append(q["q"])
        if bh and not eh:
            p["lost"].append(q["q"])

    print(f"{'유형':<16}{'건수':>5}{'baseline':>11}{'확장 후':>11}{'변화':>8}")
    print("-" * 54)
    tn = tb = te = 0
    for t in ("T1", "T2", "T3"):
        p = per[t]
        if not p["n"]:
            continue
        tn += p["n"]; tb += p["base"]; te += p["exp"]
        d = p["exp"] - p["base"]
        print(f"{LABELS[t]:<14}{p['n']:>7}{p['base']:>8}/{p['n']}{p['exp']:>8}/{p['n']}"
              f"{d:>+8}")
    print("-" * 54)
    print(f"{'합계':<14}{tn:>7}{tb:>8}/{tn}{te:>8}/{tn}{te-tb:>+8}"
          f"   Recall@{a.k} {tb/max(tn,1):.3f} → {te/max(tn,1):.3f}")

    skipped = sum(1 for r in rows if not r["covered"])
    if skipped:
        print(f"\n(커버리지 밖 {skipped}건은 집계에서 제외)")

    # 어휘 다리가 실제로 살아났는지
    rev = [r for r in rows if r["covered"] and not r["b"]["fts"] and r["e"]["fts"]]
    print(f"\n어휘 다리 복구: {len(rev)}/{tn} 질의에서 빈 fts_query → 라틴 용어 획득")

    lat_b = sorted(r["b"]["ms"] for r in rows)
    lat_e = sorted(r["e"]["ms"] for r in rows)
    print(f"지연: baseline 중위 {lat_b[len(lat_b)//2]:.0f}ms / 확장 중위 {lat_e[len(lat_e)//2]:.0f}ms"
          f" (확장은 용어사전 임베딩 1회가 추가된다)")

    for t, key, title in (("gained", "gained", "확장으로 새로 맞춘 질의"),
                          ("lost", "lost", "확장 때문에 잃은 질의")):
        items = [q for tt in ("T1", "T2", "T3") for q in per[tt][key]]
        if items:
            print(f"\n--- {title} ({len(items)}건) ---")
            for q in items:
                r = next(x for x in rows if x["q"] == q)
                print(f"  {q}\n      용어={r['terms']}\n"
                      f"      전: {r['b']['titles'][:3]} (max_sim {r['b']['max_sim']})\n"
                      f"      후: {r['e']['titles'][:3]} (max_sim {r['e']['max_sim']})")

    print("\n--- 양쪽 다 실패 ---")
    for r in rows:
        if r["covered"] and not r["bh"] and not r["eh"]:
            print(f"  X [{r['t']}] {r['q']}\n      용어={r['terms']} 경로={r['route']}\n"
                  f"      후: {r['e']['titles'][:3]} (max_sim {r['e']['max_sim']})  기대 {r['gold']}")
    obs.flush()


if __name__ == "__main__":
    main()
