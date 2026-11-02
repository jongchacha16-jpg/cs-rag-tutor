import json
from core.llm import client, MODEL
from services.tutor.prompts import CURRICULUM_SYSTEM
from services.indexing.subjects import SUBJECT_LABELS


def build(subject: str, level: str, weak_topics: list[str]) -> dict:
    r = client.messages.create(
        model=MODEL, max_tokens=900, system=CURRICULUM_SYSTEM,
        messages=[{"role": "user", "content":
                   f"과목: {SUBJECT_LABELS[subject]}, 수준: {level}, 취약 주제: {', '.join(weak_topics) or '없음'}"}])
    txt = r.content[0].text
    return json.loads(txt[txt.find("{"):txt.rfind("}") + 1])
