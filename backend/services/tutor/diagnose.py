"""간이 적응형 진단: medium 시작, 정답이면 상위 난이도, 오답이면 하위. 5문항."""
import json
from core.llm import client, MODEL
from services.tutor.prompts import DIAGNOSE_SYSTEM
from services.indexing.subjects import SUBJECT_LABELS

ORDER = ["easy", "medium", "hard"]
SESSIONS: dict[str, dict] = {}  # MVP: 메모리. 운영 시 Redis/DB로 이동


def gen_question(subject: str, difficulty: str) -> dict:
    r = client.messages.create(
        model=MODEL, max_tokens=400, system=DIAGNOSE_SYSTEM,
        messages=[{"role": "user", "content": f"과목: {SUBJECT_LABELS[subject]}, 난이도: {difficulty}"}])
    txt = r.content[0].text.strip().strip("`")
    txt = txt[txt.find("{"):txt.rfind("}") + 1]
    q = json.loads(txt)
    q["difficulty"] = difficulty
    return q


def start(user_id: str, subject: str) -> dict:
    q = gen_question(subject, "medium")
    SESSIONS[user_id] = {"subject": subject, "asked": [q], "results": [], "weak": []}
    return {"index": 1, "total": 5, **{k: q[k] for k in ("question", "options", "difficulty")}}


def submit(user_id: str, choice: int) -> dict:
    s = SESSIONS[user_id]
    cur = s["asked"][-1]
    correct = choice == cur["answer"]
    s["results"].append((cur["difficulty"], correct))
    if not correct:
        s["weak"].append(cur["topic"])
    if len(s["results"]) >= 5:
        return {"done": True, **finish(s)}
    idx = ORDER.index(cur["difficulty"])
    nxt = ORDER[min(idx + 1, 2)] if correct else ORDER[max(idx - 1, 0)]
    q = gen_question(s["subject"], nxt)
    s["asked"].append(q)
    return {"done": False, "correct": correct, "index": len(s["results"]) + 1, "total": 5,
            **{k: q[k] for k in ("question", "options", "difficulty")}}


def finish(s: dict) -> dict:
    weight = {"easy": 1, "medium": 2, "hard": 3}
    score = sum(weight[d] for d, ok in s["results"] if ok)  # 최대 15
    level = "beginner" if score <= 5 else "intermediate" if score <= 10 else "advanced"
    return {"subject": s["subject"], "score": score, "level": level, "weak_topics": s["weak"]}
