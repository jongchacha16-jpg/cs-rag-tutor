"""골든셋 건전성 검사 — 기대 출처가 기대 키워드를 실제로 담고 있는가. 비용 0.

왜 필요한가. `arch-cache-miss` 는 `expect_source=['CPU cache']` 인데 기대 키워드
`compulsory` 는 `Cache replacement policies` 에만(그것도 스트리밍 예시로 한 번) 있었다.
그런 항목은 검색을 재는 게 아니라 **모델의 사전지식을 잰다** — 근거에 충실한 시스템이
떨어지고 자유연상하는 쪽이 붙는다. 2026-11-27 LangGraph A/B 에서 실제로 그렇게 갈려
결론이 뒤집혔다.

**한국어 표기만으로 된 키워드군은 결함이 아니다.** 코퍼스가 영문 위키피디아라 한국어
단어는 원래 청크에 없고, 그걸 한국어로 옮기는 것이 LLM 의 역할이다. 라틴 문자 표기가
하나라도 있는 군만 "출처가 지지하지 못한다"고 말할 수 있다. 이 필터가 없으면
오탐이 3배로 뜬다(처음 돌렸을 때 4건 중 3건이 오탐이었다).

    .venv/bin/python eval/golden_audit.py                             # golden_set.json
    .venv/bin/python eval/golden_audit.py eval/golden_multi.json      # 다른 평가셋

항목을 새로 쓸 때마다 돌린다. 결함을 확인했고 그대로 남길 항목은 `_결함` 필드로
기록한다 (`_설계._결함` 참조).
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sqlalchemy import text as sql

from db.postgres import SessionLocal, init_db
from eval.run_eval import covered          # 채점과 **같은** 정규화를 쓴다


def has_latin(group: list[str]) -> bool:
    return any(any("a" <= ch.lower() <= "z" for ch in w) for w in group)


def main() -> int:
    init_db()
    db = SessionLocal()
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(__file__), "golden_set.json")
    items = json.load(open(path))["items"]
    print(f"대상 파일: {path}")

    ok, bad, noted = [], [], []
    for it in items:
        exp = it.get("expect_source") or []
        if not exp:                       # 범위 밖 항목은 기대 출처가 없다
            continue
        # **과목으로 거르지 않는다.** `documents.title` 은 전역 고유(206/206 실측)라
        # 제목만으로 문서가 정해진다. 그리고 교차 과목 항목(`x-*`)은 `expect_source` 가
        # 두 과목에 걸쳐 있어 과목으로 거르면 기대 출처 절반이 사라진다.
        rows = db.execute(sql("""
            SELECT c.content FROM chunks c JOIN documents d ON d.id = c.document_id
            WHERE d.title = ANY(:t)"""), {"t": exp}).scalars().all()
        if not rows:
            bad.append((it, f"기대 출처 문서가 코퍼스에 없다: {exp}"))
            continue
        _, missing = covered(" ".join(rows), it["any_of"])
        missing = [g for g in missing if has_latin(g)]
        if not missing:
            ok.append(it["id"])
        elif "_결함" in it:
            noted.append(it["id"])
        else:
            bad.append((it, "키워드군 미포함: " + "; ".join("|".join(g) for g in missing)))

    print(f"검사 대상 {len(ok) + len(noted) + len(bad)}항목 (범위 밖 제외)")
    print(f"  건전 {len(ok)} / 기록된 결함 {len(noted)} / **미기록 결함 {len(bad)}**")
    for i in noted:
        print(f"  - {i}: `_결함` 으로 기록된 항목 (아키텍처 비교에서 제외할 것)")
    for it, why in bad:
        print(f"  ! {it['id']:<22} expect_source={it.get('expect_source')}")
        print(f"  {'':<24} {why}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
