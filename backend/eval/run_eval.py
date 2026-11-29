"""골든셋 자동 채점: 검색 정확도 / 생성 품질 / 근거 첨부 / 범위 밖 처리.

구 하네스(2026-09)가 수치를 오염시킨 결함 세 가지를 모두 막는다:

1. **채점 결함** — `must_include` 문자열 완전일치는 정답을 오답으로 만들었다.
   답변이 `O(n²)` 로 맞게 썼는데 `"n^2"` 일치를 요구해 실패로 셌다.
   → `any_of` 로 허용 표기를 열거하고, 비교 전에 정규화한다(상첨자·공백·대소문자).

2. **히스토리 오염** — 모든 항목이 같은 `user_id` 를 써서 `ChatTurn` 히스토리가
   다음 질문에 섞였다(`history_turns=6`). 1번 문제의 답이 7번 문제의 문맥이 된다.
   → 항목마다 `user_id` 를 다르게 쓰고, 실행 전에 그 사용자들의 흔적을 지운다.

3. **쿼터 차단** — `free` 티어는 `free_daily_quota=5` 에서 막힌다. 6항목만으로도
   6번째가 조용히 `error` 이벤트가 되고, 구 채점기는 그걸 "오답 + 출처 없음"으로
   셌다. 30항목이면 25항목이 그렇게 사라진다.
   → 평가용 프로필을 `paid` 로 만들고, `error` 이벤트가 하나라도 나오면 **실패로
     보고한다**(조용히 넘기지 않는다).

`paid` 티어를 쓰는 또 다른 이유: `free_max_tokens=600` 은 열거형 답변(ACID 4개,
데드락 4조건)을 중간에서 자른다. 그건 생성 품질이 아니라 원가 설정의 결과이므로
생성 품질 측정에서 분리한다. 무료 티어 절단은 별개로 확인할 사항이다.

사용법:  python eval/run_eval.py [--tier paid] [--only <id 접두사>]
"""
import argparse
import asyncio
import json
import re
import sys
import time
import unicodedata
from collections import defaultdict

sys.path.insert(0, ".")

from sqlalchemy import text as sql

from core import observability as obs
from db.models import UserProfile
from db.postgres import SessionLocal, init_db, session_scope
from services.tutor.chain import stream_answer

LABELS = {"T1": "용어 질의", "T2": "서술형", "T3": "개념·관계형", "T4": "범위 밖"}

# A/B 공정 조건: 두 엔진이 같은 수준 프롬프트와 같은 top_k 를 쓰게 한다.
EVAL_LEVEL = "intermediate"
_SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")


def norm(s: str) -> str:
    """비교용 정규화. `O(n²)` 와 `O(n^2)`, `상호배제` 와 `상호 배제` 를 같게 본다."""
    s = unicodedata.normalize("NFKC", s).translate(_SUP).lower()
    s = s.replace("^", "")                      # n^2 → n2, n² → n2
    return re.sub(r"\s+", "", s)


def covered(text: str, groups: list[list[str]]) -> tuple[int, list[list[str]]]:
    """각 그룹 중 하나라도 들어 있으면 그 그룹은 충족. (충족 수, 누락 그룹)"""
    t = norm(text)
    missing = [g for g in groups if not any(norm(v) in t for v in g)]
    return len(groups) - len(missing), missing


async def run_item(db, item, tier, *, engine="classic", graph=None):
    uid = f"eval-{item['id']}"          # 항목마다 다른 사용자 → 히스토리 격리
    p = db.get(UserProfile, uid)
    if not p:
        p = UserProfile(user_id=uid)
        db.add(p)
    p.tier, p.daily_used = tier, 0
    # **두 엔진의 레벨을 같게 고정한다.** 안 하면 classic 은 p.levels 가 비어
    # `beginner` 로, langgraph 는 `intermediate` 하드코딩으로 돌아 시스템 프롬프트가
    # 달라진다. `intermediate` 로 맞추는 이유는 top_k 까지 함께 일치하기 때문이다 —
    # langgraph 의 setup_beginner 는 top_k=4 를 쓰고 setup_intermediate 는
    # settings.top_k(=6) 를 쓰므로, beginner 로 맞추면 검색 폭이 6 vs 4 로 갈린다.
    # (과거 운영기록의 골든셋 0.900 은 beginner 조건이라 이 수치와 직접 비교 불가.)
    p.levels = {item["subject"]: EVAL_LEVEL}
    db.commit()

    text, sources, errors, notices, datasources = "", [], [], [], []
    t0 = time.perf_counter()
    if engine == "langgraph":
        from services.agent.graph import run_tutor_agent

        try:
            res = await asyncio.to_thread(
                run_tutor_agent,
                graph,
                {
                    "user_id": uid,
                    "subject": item["subject"],
                    "question": item["q"],
                    "level_tier": EVAL_LEVEL,
                    "hitl_enabled": False,
                },
                thread_id=f"eval-{item['id']}",
                user_id=uid,
                subject=item["subject"],
            )
            text = res.get("final_answer", "")
            sources = res.get("sources") or []
            # 과목 팬아웃은 classic 과의 비교를 교란한다 (classic 은 항상 1과목).
            # 어느 항목에서 일어났는지 보이게 남긴다.
            datasources = list(res.get("datasources") or [])
            if res.get("low_similarity_notice"):
                notices.append(res["low_similarity_notice"])
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
    else:
        async for ev in stream_answer(db, uid, item["subject"], item["q"]):
            if ev["event"] == "token":
                text += ev["data"]
            elif ev["event"] == "sources":
                sources = ev["data"]
            elif ev["event"] == "error":
                errors.append(ev["data"])
            elif ev["event"] == "notice":
                notices.append(ev["data"])
    return {"text": text, "sources": sources, "errors": errors, "notices": notices,
            "datasources": datasources,
            "ms": round((time.perf_counter() - t0) * 1000)}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="paid", choices=["free", "paid"])
    ap.add_argument("--engine", default="classic", choices=["classic", "langgraph"],
                    help="평가 대상 RAG 엔진 (classic 기준선 vs langgraph 멀티에이전트)")
    ap.add_argument("--web-search", action="store_true",
                    help="langgraph 엔진 실행 시 조건부 외부 웹 검색 슬롯 활성화")
    ap.add_argument("--only", default=None, help="id 접두사로 일부만 실행")
    ap.add_argument("--goldenset", default="eval/golden_set.json")
    a = ap.parse_args()

    # ORM 과 실제 스키마를 맞춘다. 멱등이며, 이게 없으면 새 컬럼이 추가된 뒤
    # 첫 ORM 질의가 psycopg UndefinedColumn 으로 죽는다 (2026-11-27 profile_meta).
    init_db()
    db = SessionLocal()
    items = json.load(open(a.goldenset))["items"]
    if a.only:
        items = [i for i in items if i["id"].startswith(a.only)]

    # 지난 실행의 히스토리·쿼터 잔재를 지운다. 남겨 두면 다음 실행이 오염된다.
    uids = [f"eval-{i['id']}" for i in items]
    db.execute(sql("DELETE FROM chat_turns WHERE user_id = ANY(:u)"), {"u": uids})
    db.commit()

    lg_graph = None
    if a.engine == "langgraph":
        from services.agent.graph import build_tutor_master_graph

        lg_graph = build_tutor_master_graph(
            db_factory=session_scope,
            use_llm=True,
            enable_hitl=False,
            enable_web_search=a.web_search,
            persist_history=False,
        )

    docs = db.execute(sql("SELECT count(*) FROM documents")).scalar()
    concepts = db.execute(sql("SELECT count(*) FROM concepts WHERE status='ok'")).scalar()
    print(f"코퍼스 {docs}문서 / 용어사전 {concepts}개념 / 항목 {len(items)} "
          f"/ engine={a.engine} / tier={a.tier}\n")

    rows = []
    with obs.observe("eval.golden_set", as_type="chain",
                     input={"items": len(items), "tier": a.tier, "engine": a.engine}) as run:
        for it in items:
            r = await run_item(db, it, a.tier, engine=a.engine, graph=lg_graph)
            titles = [s["title"] for s in r["sources"]]
            src_ok = (not it["expect_source"]) or any(t in it["expect_source"] for t in titles)
            n_cov, missing = covered(r["text"], it["any_of"])
            kw_ok = not missing
            forbidden = [w for w in it.get("forbid", []) if norm(w) in norm(r["text"])]
            rows.append({**it, **r, "titles": titles, "src_ok": src_ok, "kw_ok": kw_ok,
                         "n_cov": n_cov, "missing": missing, "forbidden": forbidden})
            mark = "O" if (kw_ok and src_ok and not forbidden) else "X"
            print(f"{mark} [{it['t']}] {it['q'][:40]:<42} "
                  f"출처{'O' if src_ok else 'X'} 키워드{n_cov}/{len(it['any_of'])}"
                  f"{' 금지어!' if forbidden else ''}")
        obs.safe_update(run, output={"items": len(rows)})

    # ---------------- 집계 ----------------
    blocked = [r for r in rows if r["errors"]]
    if blocked:
        print(f"\n!! {len(blocked)}항목이 error 이벤트로 막혔다 — 수치를 신뢰할 수 없다:")
        for r in blocked:
            print(f"   {r['id']}: {r['errors']}")

    per = defaultdict(lambda: {"n": 0, "src": 0, "kw": 0, "both": 0})
    for r in rows:
        p = per[r["t"]]
        p["n"] += 1
        p["src"] += r["src_ok"]
        p["kw"] += r["kw_ok"]
        p["both"] += r["kw_ok"] and r["src_ok"] and not r["forbidden"]

    # 과목 팬아웃: classic 은 항상 1과목이므로, 2과목 이상 검색한 항목은
    # 출처 일치 확률이 아키텍처와 무관하게 올라간다. 교란을 명시한다.
    fanned = [r for r in rows if len(r.get("datasources") or []) > 1]
    if fanned:
        print(f"\n※ 과목 팬아웃 {len(fanned)}항목 — classic 과 검색 범위가 다르다:")
        for r in fanned:
            print(f"   {r['id']}: {' + '.join(r['datasources'])}")

    print(f"\n{'유형':<16}{'건수':>5}{'출처 정확':>11}{'키워드':>9}{'종합':>8}")
    print("-" * 52)
    T = defaultdict(int)
    for t in ("T1", "T2", "T3", "T4"):
        p = per[t]
        if not p["n"]:
            continue
        for k in ("n", "src", "kw", "both"):
            T[k] += p[k]
        print(f"{LABELS[t]:<14}{p['n']:>7}{p['src']:>8}/{p['n']}{p['kw']:>6}/{p['n']}{p['both']:>5}/{p['n']}")
    print("-" * 52)
    print(f"{'합계':<14}{T['n']:>7}{T['src']:>8}/{T['n']}{T['kw']:>6}/{T['n']}{T['both']:>5}/{T['n']}")
    print(f"출처 정확도 {T['src']/T['n']:.3f} · 키워드 충족률 {T['kw']/T['n']:.3f} "
          f"· 종합 {T['both']/T['n']:.3f}")

    # 그룹 단위 부분점수 — 전부/전무보다 해석이 쉽다
    tot_g = sum(len(r["any_of"]) for r in rows)
    cov_g = sum(r["n_cov"] for r in rows)
    print(f"키워드 그룹 커버리지 {cov_g}/{tot_g} ({cov_g/tot_g:.3f})")

    nosrc = [r for r in rows if r["t"] != "T4" and not r["sources"]]
    print(f"근거 첨부: {sum(1 for r in rows if r['sources'])}/{len(rows)} "
          f"(출처 없는 본문 질의 {len(nosrc)}건)")
    lowsim = [r for r in rows if r["notices"]]
    print(f"유사도 미달 공지: {len(lowsim)}건" + (f" — {[r['id'] for r in lowsim]}" if lowsim else ""))
    lat = sorted(r["ms"] for r in rows)
    print(f"지연 중위 {lat[len(lat)//2]}ms / p95 {lat[int(len(lat)*0.95)]}ms")

    bad = [r for r in rows if r["forbidden"]]
    if bad:
        print(f"\n!! 금지어(음차) 검출 {len(bad)}건 — prompts.py 규칙 4 회귀:")
        for r in bad:
            print(f"   {r['id']}: {r['forbidden']}")

    print("\n--- 실패 상세 ---")
    for r in rows:
        if r["kw_ok"] and r["src_ok"] and not r["forbidden"]:
            continue
        print(f"X [{r['t']}] {r['id']}: {r['q']}")
        if not r["src_ok"]:
            print(f"     출처 {r['titles'][:4]}  기대 {r['expect_source']}")
        for g in r["missing"]:
            print(f"     누락 키워드군 {g}")
        if r["forbidden"]:
            print(f"     금지어 {r['forbidden']}")
    obs.flush()


if __name__ == "__main__":
    asyncio.run(main())
