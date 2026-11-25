"""한국어 질의 → 영문 개념 용어. 2경로 + 기각 게이트.

설계 근거 (2026-11-13 실측, 개념카드 50건 / 질의 36건):

경로 A 별칭 **정확일치** — 정확한 용어 질의(T1) 10/10, 네거티브 오발동 0/8.
  결정적이고 비용·지연이 0 이므로 걸리면 그대로 쓴다.

경로 A' 부분일치는 **우선권을 주지 않는다**. 주면 해롭다:
  "피벗으로 분할하고 재귀 호출하는 정렬" 안의 `재귀` 가 Recursion 별칭에 걸려
  정답(Quicksort)을 가로막았다. 서술형 12건 중 2건 발동, 그 2건 모두 오답.
  그래서 부분일치는 경로 B 후보에 **합치기만** 한다 — 검색 단계가 실제 문서
  내용으로 다시 순위를 매기므로 후보가 하나 더 섞이는 건 해롭지 않다.

경로 B 의미 유사도 — top-1 치환은 위험하고 top-3 확장은 쓸 만하다:
  서술형 Recall@1 6/12 → **Recall@3 10/12**, 개념형 3/6 → **6/6**.
  오답 사례가 "분할 정복", "기수 정렬" 처럼 의미가 인접한 것들이라 top-3 안에
  정답이 같이 들어온다. 그래서 하나를 고르지 않고 여러 개를 넘긴다.

기각 임계값 τ — 양성 최저 0.319, 네거티브 최고 0.346 으로 **좁게 겹친다**.
  τ 스윕 결과 0.30 에서 macro-F1 0.842 (네거티브 기각 7/8),
  0.35 에서 네거티브 **8/8 기각**·정밀도 0.846 로 오염이 없다.
  코퍼스 쪽 `min_similarity` 와 같은 0.35 를 기본값으로 쓴다. 겹침이 있는 만큼
  '완벽한 임계값은 없다' — 그래서 기각 사유를 스팬에 남긴다.
"""
import re
import unicodedata
from dataclasses import dataclass, field

from sqlalchemy import text as sql
from sqlalchemy.orm import Session

from core import observability as obs
from core.config import settings
from services.indexing.embedder import embed

SEM_SQL = sql("""
SELECT en_title, ko_title, 1 - (embedding <=> CAST(:q AS vector)) AS score
FROM concepts WHERE status = 'ok'
ORDER BY embedding <=> CAST(:q AS vector) LIMIT :k
""")

_HANGUL = re.compile(r"[가-힣]")


def normalize(s: str) -> str:
    """공백·기호를 지운 비교용 키. `퀵정렬`/`퀵 정렬`/`퀵-정렬` 을 같게 만든다."""
    return re.sub(r"[\s\-_·()]+", "", unicodedata.normalize("NFKC", s)).lower()


def has_hangul(s: str) -> bool:
    return bool(_HANGUL.search(s))


@dataclass
class Resolution:
    terms: list[str] = field(default_factory=list)   # 질의에 덧붙일 영문 용어
    route: str = "abstain"                           # alias_exact | semantic | abstain
    scores: list[float] = field(default_factory=list)
    reason: str = ""
    # τ 적용 **전**의 후보 전체 (점수, 영문 제목). 평가 하네스가 이걸로 τ 를 스윕한다.
    # 이 필드가 없을 때 하네스가 후보 계산을 복제했고, 거기서 임베딩 모델 인자를
    # 빠뜨려 카드(3-large)와 질의(3-small)가 다른 모델로 임베딩됐다 — 점수가 조용히
    # 무의미해져 서술형 Recall 이 0/19 로 나왔다 (2026-11-20). 복제를 없앤다.
    candidates: list[tuple[float, str]] = field(default_factory=list)


_lex: dict[str, str] | None = None


def _lexicon(db: Session) -> dict[str, str]:
    """정규화된 한국어 표기 → 영문 제목. 206개 수준이라 메모리에 들고 있는다."""
    global _lex
    if _lex is None:
        rows = db.execute(sql(
            "SELECT en_title, ko_title, aliases FROM concepts WHERE status='ok'")).all()
        _check_model(db)
        _lex = {}
        for en, ko, al in rows:
            for form in [ko, *(al or [])]:
                _lex.setdefault(normalize(form), en)
        _lex.update(_base_names(rows, set(_lex)))
    return _lex


def _check_model(db: Session) -> None:
    """저장된 카드의 임베딩 모델이 현재 설정과 같은지 확인한다.

    다르면 **조용히 틀린 결과**가 난다 — 서로 다른 모델의 벡터를 비교하면 점수가
    무의미해지는데 예외도 경고도 나지 않는다. 그래서 여기서 멈춘다.
    """
    want = settings.glossary_embed_model
    got = {m for (m,) in db.execute(sql(
        "SELECT DISTINCT embed_model FROM concepts WHERE status='ok'"))}
    if not got or got == {want}:
        return
    raise RuntimeError(
        f"용어사전 임베딩 모델 불일치: 저장된 카드는 {sorted(got)} 로 만들어졌는데 "
        f"설정은 {want!r} 다. 서로 다른 모델의 벡터를 비교하면 점수가 무의미해진다. "
        f"`python -c \"from db.postgres import SessionLocal; "
        f"from services.glossary.builder import build; build(SessionLocal())\"` "
        f"로 용어사전을 재구축할 것.")


def _base_names(rows, existing: set[str]) -> dict[str, str]:
    """괄호 구분자가 붙은 ko 제목의 **기본명**도 키로 등록한다.

    왜 필요한가 (2026-11-20 실측): ko 제목 29건이 구분자를 달고 있는데
    (`큐 (자료 구조)`, `스레드 (컴퓨팅)`, `재귀 (컴퓨터 과학)`) `normalize` 는 괄호만
    지우고 구분자 텍스트는 남긴다. 그래서 사용자가 실제로 치는 `큐`, `스레드`,
    `트랜잭션`, `인덱스` 로는 **한 건도 조회되지 않았다.**

    두 가지를 걸러낸다:

    1. **모호한 기본명** — 두 개념이 같은 기본명을 가지면 넣지 않는다. 어느 쪽인지
       알 수 없는 것을 정확일치로 단정하면 틀린 용어로 질의를 오염시킨다.
    2. **라틴 기본명** — 넣지 않는다. 괄호 별칭에서 `ack`(→TCP), `get`(→HTTP),
       `view`(→View (SQL)), `index`, `join`, `solid` 같은 짧은 라틴 토큰이 나오는데,
       부분일치 경로(3자 이상)에서 **다른 단어 속에 박혀 발동한다** —
       `stack`·`packet` 이 `ack` 를 포함하므로 스택 질문이 TCP 를 끌어오고,
       `target` 이 `get` 을, `review` 가 `view` 를 끌어온다. 게다가 용어사전의
       목적은 한국어→영어이고, 라틴 용어는 이미 `fts_query` 가 집는다.
    """
    cand: dict[str, set[str]] = {}
    for en, ko, al in rows:
        for form in [ko, *(al or [])]:
            if "(" not in form:
                continue
            base = normalize(form.split("(")[0])
            if not base or not has_hangul(base):
                continue
            cand.setdefault(base, set()).add(en)
    # 기존 정식 표기 키를 덮어쓰지 않는다 — 정식 표기가 항상 우선이다.
    return {b: next(iter(ens)) for b, ens in cand.items()
            if len(ens) == 1 and b not in existing}


def reset_cache() -> None:
    """용어사전을 다시 만든 뒤 호출. 안 하면 구 사전이 프로세스에 남는다."""
    global _lex
    _lex = None


def resolve(db: Session, question: str, k: int = 3,
            tau: float | None = None) -> Resolution:
    tau = settings.glossary_min_similarity if tau is None else tau
    with obs.observe("glossary.resolve", as_type="retriever",
                     input={"question": question, "k": k, "tau": tau}) as span:
        # 한글이 없으면 이미 영문 질의다 — 임베딩 호출을 아낀다.
        if not has_hangul(question):
            obs.safe_update(span, output={"terms": [], "route": "skip"},
                            metadata={"reason": "한글 없음 — 번역 불필요"})
            return Resolution(route="skip", reason="한글 없음")


        lex = _lexicon(db)
        nq = normalize(question)

        if nq in lex:                                     # 경로 A: 정확일치
            r = Resolution([lex[nq]], "alias_exact", [1.0], "별칭 정확일치",
                           candidates=[(1.0, lex[nq])])
            obs.safe_update(span, output={"terms": r.terms, "route": r.route},
                            metadata={"exact": True})
            return r

        # 카드와 **같은 모델**로 임베딩해야 한다 (위 _check_model 참조).
        qv = embed([question], input_type="query",
                   model=settings.glossary_embed_model)[0]
        rows = db.execute(SEM_SQL, {"q": str(qv), "k": k}).mappings().all()
        kept = [r for r in rows if r["score"] >= tau]

        # 경로 A': 부분일치는 후보로만 합친다 (우선권 없음)
        sub = [v for key, v in lex.items() if len(key) >= 3 and key in nq]
        terms = list(dict.fromkeys([r["en_title"] for r in kept] + sub))

        route = "semantic" if terms else "abstain"
        reason = ("" if terms else
                  f"최고 유사도 {rows[0]['score']:.3f} < τ {tau} — 범위 밖 질의로 보고 확장하지 않음"
                  if rows else "용어사전이 비어 있음")
        obs.safe_update(
            span,
            output={"terms": terms, "route": route},
            metadata={"candidates": [{"en": r["en_title"], "ko": r["ko_title"],
                                      "score": round(r["score"], 4)} for r in rows],
                      "kept": len(kept), "substring_hits": sub,
                      "max_score": round(rows[0]["score"], 4) if rows else 0.0,
                      "tau": tau, "below_tau": not kept, "reason": reason})
        return Resolution(terms, route, [round(r["score"], 4) for r in kept], reason,
                          candidates=[(float(r["score"]), r["en_title"]) for r in rows])


def expand(question: str, terms: list[str]) -> str:
    """원문은 그대로 두고 영문 용어를 덧붙인다.

    치환하지 않는 이유: 용어 해석이 틀렸을 때 원문이 남아 있으면 벡터 검색이
    복구할 여지가 있다. 치환하면 틀린 용어 하나에 질의 전체가 끌려간다.
    """
    return f"{question} {' '.join(terms)}" if terms else question
