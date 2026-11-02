"""골든셋 자동 채점: must_include 포함률 + 출처 첨부율."""
import asyncio, json
from db.postgres import SessionLocal
from services.tutor.chain import stream_answer

async def main():
    db = SessionLocal()
    gold = json.load(open("eval/golden_set.json"))
    hit = src = 0
    for g in gold:
        text, has_src = "", False
        async for ev in stream_answer(db, "eval-user", g["subject"], g["q"]):
            if ev["event"] == "token": text += ev["data"]
            if ev["event"] == "sources" and ev["data"]: has_src = True
        ok = all(k.lower() in text.lower() for k in g["must_include"])
        hit += ok; src += has_src
        print(f"{'✓' if ok else '✗'} {g['q']}")
    print(f"정답 포함률 {hit}/{len(gold)}, 출처 첨부율 {src}/{len(gold)}")

asyncio.run(main())
