"""RAG 파이프라인 계측 검증 — 임베딩 / 하이브리드 검색 / 루트 체인.

실제 Langfuse·DB·API 없이 가짜로 전 경로를 태운다.
"""
import pytest

from core import observability as obs
from core.config import settings
from tests.test_llm_observability import FakeClient


@pytest.fixture
def lf(monkeypatch):
    fake = FakeClient()
    monkeypatch.setattr(obs, "client", lambda: fake)
    return fake


# ---------------------------------------------------------------- 임베딩

def test_임베딩이_embedding_스팬에_토큰과_차원을_남긴다(lf, monkeypatch):
    from services.indexing import embedder

    monkeypatch.setattr(settings, "embed_provider", "voyage")
    monkeypatch.setattr(embedder, "_embed_voyage",
                        lambda texts, it: ([[0.0] * 1024 for _ in texts], 137))

    out = embedder.embed(["a", "b"], input_type="query")
    assert len(out) == 2 and len(out[0]) == 1024

    sp = lf.by_name("embed")
    assert sp.attrs["as_type"] == "embedding"
    assert sp.attrs["model"] == embedder.VOYAGE_MODEL
    assert sp.attrs["input"] == {"count": 2, "input_type": "query"}
    assert sp.ends == 1

    m = sp.merged
    assert m["output"] == {"count": 2, "dim": 1024}
    assert m["usage_details"] == {"input": 137}      # 임베딩도 과금 대상이다
    assert m["metadata"]["provider"] == "voyage"
    assert m["metadata"]["elapsed_s"] >= 0


def test_로컬_임베딩은_토큰_과금이_없어_usage_를_보내지_않는다(lf, monkeypatch):
    from services.indexing import embedder

    monkeypatch.setattr(settings, "embed_provider", "local")
    monkeypatch.setattr(embedder, "_embed_local", lambda texts: ([[0.1] * 1024], 0))

    embedder.embed(["a"])
    assert lf.by_name("embed").merged["usage_details"] is None


def test_임베딩이_실패하면_스팬에_ERROR_가_남고_예외는_올라간다(lf, monkeypatch):
    from services.indexing import embedder

    monkeypatch.setattr(settings, "embed_provider", "voyage")
    def boom(texts, it):
        raise RuntimeError("voyage 장애")
    monkeypatch.setattr(embedder, "_embed_voyage", boom)

    with pytest.raises(RuntimeError):
        embedder.embed(["a"])

    sp = lf.by_name("embed")
    assert sp.merged["level"] == "ERROR" and sp.ends == 1


# ---------------------------------------------------------------- 하이브리드 검색

class FakeResult:
    def __init__(self, rows):
        self._rows = rows

    def mappings(self):
        return self

    def all(self):
        return self._rows

    def __iter__(self):
        # glossary._check_model 은 결과를 .all() 없이 바로 순회한다
        return iter(self._rows)


class FakeDB:
    """VEC_SQL / FTS_SQL 을 순서대로 받아 준비된 행을 돌려준다."""

    def __init__(self, vec_rows, fts_rows):
        self._queue = [vec_rows, fts_rows]
        self.calls = 0

    def execute(self, sql, params):
        self.calls += 1
        return FakeResult(self._queue.pop(0))


def _row(i, score, title=None):
    return {"id": i, "section_path": f"s{i}", "content": f"c{i}",
            "title": title or f"T{i}", "url": f"u{i}", "score": score}


def test_검색이_retriever_스팬에_융합_전_후보를_각각_남긴다(lf, monkeypatch):
    from services.retrieval import hybrid

    # 용어사전 다리는 여기서 검증 대상이 아니다 — 끄지 않으면 FakeDB 가
    # concepts 조회까지 받아야 하고, 두 다리의 후보 검증이 흐려진다.
    monkeypatch.setattr(settings, "glossary_expand", False)
    monkeypatch.setattr(hybrid, "embed", lambda t, input_type=None: [[0.0] * 1024])
    db = FakeDB(vec_rows=[_row(11, 0.71), _row(7, 0.55)],
                fts_rows=[_row(7, 0.9), _row(42, 0.4)])

    # 두 다리를 모두 태우려면 라틴 용어가 있어야 한다 — 없으면 FTS 를 건너뛴다(G6)
    q = "퀵정렬(quicksort)"
    hits = hybrid.search(db, q, "algorithms", k=3)

    assert [h["id"] for h in hits] == [7, 11, 42]      # RRF: 양쪽에 걸린 7 이 1위
    sp = lf.by_name("hybrid.search")
    assert sp.attrs["as_type"] == "retriever"
    assert sp.attrs["input"] == {"query": q, "subject": "algorithms", "k": 3}
    assert sp.ends == 1

    m = sp.merged["metadata"]
    # 융합 후에는 어느 쪽이 기여했는지 복원할 수 없다 — 그래서 각각 남긴다
    assert m["vector_candidate_ids"] == [11, 7]
    assert m["fts_candidate_ids"] == [7, 42]
    assert m["fts_query"] == "quicksort"          # 라틴 용어만 뽑아 OR 로 묶는다
    assert m["fts_skipped_no_latin"] is False
    assert m["max_sim"] == 0.71
    assert m["min_similarity"] == settings.min_similarity
    assert m["below_threshold"] is False
    assert m["rrf_k"] == 60 and m["candidate_limit"] == 6


def test_유사도가_임계값_미달이면_스팬에_below_threshold_로_드러난다(lf, monkeypatch):
    """chain.py 의 '유사도가 낮아 일반 지식 위주로 답합니다' 분기를 만드는 값이다."""
    from services.retrieval import hybrid

    monkeypatch.setattr(settings, "glossary_expand", False)
    monkeypatch.setattr(hybrid, "embed", lambda t, input_type=None: [[0.0] * 1024])
    db = FakeDB(vec_rows=[_row(1, 0.10)], fts_rows=[])

    hybrid.search(db, "무관한 질문", "os", k=3)

    m = lf.by_name("hybrid.search").merged["metadata"]
    assert m["max_sim"] == 0.10
    assert m["below_threshold"] is True


def test_임베딩_스팬이_검색_스팬_안에서_열린다(lf, monkeypatch):
    """retriever 를 현재 스팬으로 열어야 embed 가 자식으로 중첩된다."""
    from services.retrieval import hybrid
    from services.indexing import embedder

    monkeypatch.setattr(settings, "glossary_expand", False)
    monkeypatch.setattr(settings, "embed_provider", "voyage")
    monkeypatch.setattr(embedder, "_embed_voyage", lambda t, it: ([[0.0] * 1024], 3))
    db = FakeDB(vec_rows=[], fts_rows=[])

    hybrid.search(db, "q", "os", k=2)

    # 생성 순서가 중첩 순서다: 부모(hybrid.search) 가 먼저 열린다
    assert [s.name for s in lf.spans] == ["hybrid.search", "embed"]


# ---------------------------------------------------------------- 루트 체인

class FakeProfile:
    def __init__(self, tier="free", daily_used=0, levels=None):
        self.tier, self.daily_used = tier, daily_used
        self.levels = levels or {}


async def test_쿼터_초과는_루트_체인_스팬에_WARNING_으로_남는다(lf, monkeypatch):
    from services.tutor import chain

    monkeypatch.setattr(chain, "get_profile",
                        lambda db, uid: FakeProfile(tier="free", daily_used=99))

    evs = [e async for e in chain.stream_answer(None, "u1", "algorithms", "질문")]

    assert evs == [{"event": "error", "data": "무료 일일 한도(5회) 초과"}]
    sp = lf.by_name("rag.chat")
    assert sp.attrs["as_type"] == "chain"
    assert sp.attrs["input"] == {"question": "질문", "subject": "algorithms"}
    assert sp.merged["level"] == "WARNING"
    assert sp.merged["output"] == {"blocked": "quota"}
    assert sp.ends == 1


async def test_루트_체인_스팬에_수준_티어_쿼터가_메타로_붙는다(lf, monkeypatch):
    from services.tutor import chain

    monkeypatch.setattr(chain, "get_profile",
                        lambda db, uid: FakeProfile(tier="paid", daily_used=2,
                                                    levels={"os": "advanced"}))
    monkeypatch.setattr(chain, "search", lambda db, q, s: [])

    # 검색 결과가 비면 notice 뒤 LLM 호출로 넘어간다 — 거기서 끊어 스팬만 본다
    gen = chain.stream_answer(None, "u1", "os", "질문")
    first = await gen.__anext__()
    await gen.aclose()

    assert first["event"] == "notice"
    # aclose() 가 GeneratorExit 를 던져 뒤에 metadata={"aborted": True} 갱신이 하나 더
    # 붙는다. merged 는 마지막 값으로 덮으므로 해당 갱신을 직접 찾는다.
    metas = [u["metadata"] for u in lf.by_name("rag.chat").updates if "metadata" in u]
    assert {"level": "advanced", "tier": "paid", "daily_used": 2, "quota": 5} in metas


async def test_소비자가_중간에_끊어도_루트_스팬이_닫힌다(lf, monkeypatch):
    """async generator 이므로 yield 지점에서 GeneratorExit 가 올라온다."""
    from services.tutor import chain

    monkeypatch.setattr(chain, "get_profile", lambda db, uid: FakeProfile(tier="paid"))
    monkeypatch.setattr(chain, "search", lambda db, q, s: [])

    gen = chain.stream_answer(None, "u1", "os", "질문")
    await gen.__anext__()
    await gen.aclose()

    assert lf.by_name("rag.chat").ends == 1


# ---------------------------------------------------------------- OpenAI 임베딩 분기

class FakeEmbedHTTP:
    """embedder 가 쓰는 httpx.Client 대역. 요청 본문을 기록하고 역순으로 응답한다."""

    def __init__(self):
        self.bodies = []

    def __call__(self, *a, **kw):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def post(self, url, headers=None, json=None):
        import httpx
        self.bodies.append(json)
        n = len(json["input"])
        dim = json["dimensions"]
        # index 를 뒤섞어 돌려준다 — 정렬하지 않으면 순서가 깨진다
        data = [{"index": i, "embedding": [float(i)] * dim} for i in reversed(range(n))]
        # raise_for_status() 가 request 를 요구하므로 함께 붙인다
        return httpx.Response(200, json={"data": data, "usage": {"total_tokens": 11 * n}},
                              request=httpx.Request("POST", url))


def test_openai_임베딩이_1024차원을_요청하고_순서를_복원한다(lf, monkeypatch):
    from services.indexing import embedder

    monkeypatch.setattr(settings, "embed_provider", "openai")
    fake = FakeEmbedHTTP()
    monkeypatch.setattr(embedder.httpx, "Client", fake)

    out = embedder.embed(["a", "b", "c"], input_type="document")

    body = fake.bodies[-1]
    assert body["model"] == embedder.OPENAI_MODEL
    assert body["dimensions"] == 1024          # Vector(1024) 스키마와 일치해야 한다
    # 응답이 역순으로 와도 입력 순서대로 복원된다 (index 정렬)
    assert [v[0] for v in out] == [0.0, 1.0, 2.0]

    sp = lf.by_name("embed")
    assert sp.attrs["model"] == embedder.OPENAI_MODEL
    assert sp.merged["output"] == {"count": 3, "dim": 1024}
    assert sp.merged["usage_details"] == {"input": 33}


def test_provider_에_허용되지_않은_값은_설정_단계에서_막힌다():
    import pydantic
    from core.config import Settings

    with pytest.raises(pydantic.ValidationError):
        Settings(database_url="postgresql://x/y", embed_provider="voyageai")


# ---------------------------------------------------------------- 어휘 검색 쿼리 (G6)

@pytest.mark.parametrize("question,expected", [
    # 한국어 + 괄호 영문 — CS 학습자가 실제로 쓰는 형태
    ("위상 정렬(topological sorting)은 어떤 문제에 쓰이나요?", "topological | sorting"),
    ("B-tree와 B+tree의 차이는?", "b-tree | tree"),
    # 순수 한국어 — 영문 코퍼스에서 어휘 검색이 원리적으로 불가능하다
    ("해시 테이블의 충돌 해결 방법을 알려줘", ""),
    ("퀵정렬의 평균 시간복잡도는?", ""),
    # 중복 제거 + 순서 유지
    ("merge sort vs merge sort", "merge | sort | vs"),
])
def test_fts_query_는_라틴_용어만_OR_로_묶는다(question, expected):
    """plainto_tsquery 는 모든 토큰을 AND 로 묶어 0건이 된다 (G6).
    한국어 토큰은 영문 코퍼스에 없으므로 AND 전체가 실패한다."""
    from services.retrieval.hybrid import fts_query
    assert fts_query(question) == expected


def test_라틴_용어가_없으면_FTS_를_건너뛰고_벡터만_쓴다(lf, monkeypatch):
    """결과를 조용히 비우는 대신 스팬에 이유를 남긴다."""
    from services.retrieval import hybrid

    monkeypatch.setattr(hybrid, "embed", lambda t, input_type=None: [[0.0] * 1024])
    executed = []

    class DB:
        def execute(self, sql, params):
            executed.append(params.get("q"))
            class R:
                def mappings(self): return self
                def all(self): return []
            return R()

    monkeypatch.setattr(settings, "glossary_expand", False)
    hybrid.search(DB(), "해시 테이블의 충돌 해결 방법", "algorithms", k=3)

    assert len(executed) == 1          # 벡터 쿼리만 실행된다 (FTS 는 아예 안 돈다)
    m = lf.by_name("hybrid.search").merged["metadata"]
    assert m["fts_skipped_no_latin"] is True
    assert m["fts_query"] == ""


def test_용어_수는_상한으로_제한된다():
    from services.retrieval.hybrid import fts_query, _MAX_TERMS
    q = " ".join(f"term{i}" for i in range(30))
    assert len(fts_query(q).split(" | ")) == _MAX_TERMS


# ------------------------------------------------- 용어사전 융합 다리

class GlossaryDB:
    """concepts 조회 + VEC_SQL/FTS_SQL 을 구분해 응답하는 가짜 세션.

    `legs` 는 (벡터행, 어휘행) 쌍의 큐다 — 원문 질의용, 확장 질의용 순서로 넣는다.
    """

    def __init__(self, lex_rows, sem_rows, vec_legs, fts_legs=()):
        self.lex_rows, self.sem_rows = lex_rows, sem_rows
        # 벡터·어휘 큐를 **독립적으로** 받는다. (벡터, 어휘) 쌍으로 묶으면 안 된다 —
        # 라틴 용어가 없는 순수 한국어 원문 질의는 FTS 를 **건너뛰므로** 어휘 큐가
        # 전진하지 않고, 확장 질의가 원문용 칸을 집어가 배치가 어긋난다.
        # (이 실수로 융합 순서 테스트가 한 번 무효가 됐다 — 구 구현에서도 통과했다.)
        self._vec = list(vec_legs)
        self._fts = list(fts_legs)
        self.queries = []

    def execute(self, sql=None, params=None):
        text = str(sql)
        if "aliases" in text:
            return FakeResult(self.lex_rows)    # _lexicon 은 .all() 을 호출한다
        if "embed_model" in text:
            # 빈 집합 → 모델 검사를 건너뛴다 (정합성 검증은 test_glossary.py 몫)
            return FakeResult([])
        if "FROM concepts" in text:
            return FakeResult(self.sem_rows)
        self.queries.append((params or {}).get("q"))
        q = self._fts if "to_tsvector" in text else self._vec
        return FakeResult(q.pop(0) if q else [])


def test_용어사전_확장은_원문을_대체하지_않고_별도_다리로_융합된다(lf, monkeypatch):
    """실측(2026-11-13) Recall@5: 원문만 0.667 / 확장 치환 0.800 / 융합 0.867.

    치환은 서술형에서 순증이 0 이었다 — 주입한 영문 용어의 유사도가 0.29→0.57 로
    치솟아 원문 질의가 맞혔던 히트를 상위 k 밖으로 밀어내기 때문이다. 융합은
    상실이 0 건이었다. 그래서 네 다리(원문 벡터/어휘 + 확장 벡터/어휘)를 RRF 로 묶는다.
    """
    from services.glossary import lookup
    from services.retrieval import hybrid

    lookup.reset_cache()
    monkeypatch.setattr(settings, "glossary_expand", True)
    monkeypatch.setattr(hybrid, "embed", lambda t, input_type=None: [[0.0] * 1024])
    monkeypatch.setattr(lookup, "embed",
                        lambda t, input_type=None, model=None: [[0.0] * 1024])

    db = GlossaryDB(
        lex_rows=[("Greedy algorithm", "탐욕 알고리즘", ["그리디 알고리즘"])],
        sem_rows=[{"en_title": "Dijkstra's algorithm", "ko_title": "데이크스트라",
                   "score": 0.52}],
        # 원문 다리는 정답(9)을 찾고, 확장 다리는 엉뚱한 것(77)을 찾는다
        vec_legs=[[_row(9, 0.29, "Greedy algorithm")],
                  [_row(77, 0.57, "Dijkstra's algorithm")]])

    hits = hybrid.search(db, "매 단계에서 가장 좋아 보이는 것을 고르는 기법",
                         "algorithms", k=5)

    # 원문이 찾은 정답이 **살아남아야** 한다 — 치환이면 사라졌다
    assert 9 in [h["id"] for h in hits]
    assert 77 in [h["id"] for h in hits]

    m = lf.by_name("hybrid.search").merged["metadata"]
    assert m["glossary_route"] == "semantic"
    assert m["glossary_terms"] == ["Dijkstra's algorithm"]
    assert m["expanded_query"].startswith("매 단계에서")      # 원문이 앞에 남는다
    assert m["vector_candidate_ids"] == [9]
    assert m["expanded_vector_candidate_ids"] == [77]
    # 유사도는 여러 다리 중 최대값을 쓴다 (어휘 다리의 ts_rank 는 섞지 않는다)
    assert m["max_sim"] == 0.57
    # 확장 질의는 라틴 용어를 얻어 어휘 다리를 되살린다 (G6)
    assert m["fts_query"] == "" and m["expanded_fts_query"] == "dijkstra | algorithm"


def test_용어사전이_기각하면_확장_다리를_열지_않는다(lf, monkeypatch):
    """범위 밖 질의(실측 네거티브 10/10 기각)에서 검색 호출이 2배가 되지 않아야 한다."""
    from services.glossary import lookup
    from services.retrieval import hybrid

    lookup.reset_cache()
    monkeypatch.setattr(settings, "glossary_expand", True)
    monkeypatch.setattr(hybrid, "embed", lambda t, input_type=None: [[0.0] * 1024])
    monkeypatch.setattr(lookup, "embed",
                        lambda t, input_type=None, model=None: [[0.0] * 1024])

    db = GlossaryDB(lex_rows=[("Hash table", "해시 테이블", [])],
                    sem_rows=[{"en_title": "Hash table", "ko_title": "해시 테이블",
                               "score": 0.30}],          # τ=0.35 미달
                    vec_legs=[[_row(1, 0.2)]])

    hybrid.search(db, "점심 메뉴 추천해줘", "algorithms", k=3)

    assert len(db.queries) == 1                 # 벡터 1회뿐 — 확장 다리가 없다
    m = lf.by_name("hybrid.search").merged["metadata"]
    assert m["glossary_route"] == "abstain"
    assert m["expanded_query"] is None
    assert "0.300" in m["glossary_reason"]      # 왜 기각했는지가 남는다


def test_glossary_expand_가_꺼지면_용어사전을_아예_조회하지_않는다(lf, monkeypatch):
    from services.retrieval import hybrid

    monkeypatch.setattr(settings, "glossary_expand", False)
    monkeypatch.setattr(hybrid, "embed", lambda t, input_type=None: [[0.0] * 1024])
    db = FakeDB(vec_rows=[_row(1, 0.5)], fts_rows=[])

    hybrid.search(db, "한국어 질문", "os", k=3)

    m = lf.by_name("hybrid.search").merged["metadata"]
    assert m["glossary_route"] == "disabled"
    assert m["glossary_terms"] == [] and m["expanded_query"] is None


def test_질의별로_먼저_융합해야_확장_다리가_투표권을_2배_갖지_않는다(lf, monkeypatch):
    """회귀: 네 다리를 한꺼번에 RRF 하면 확장 질의가 원문을 압도한다.

    순수 한국어 원문은 라틴 용어가 없어 어휘 다리가 비어 **다리 1개**만 내는데,
    확장 질의는 벡터+어휘 **2개**를 낸다. 일괄 RRF 는 그걸 그대로 투표수로 받아
    확장 쪽에 2배 가중을 준다. 실측(2026-11-13) 서술형 Recall@5 13/19 → 15/19,
    전체 0.822 → 0.844 가 이 차이였다.

    배치: 원문 벡터가 정답(9)을 1위로 찾고, 확장은 잡음(77)을 벡터·어휘 양쪽에서
    1위로 찾으며 정답은 2위로만 올린다.
      일괄 RRF  → 77: 1/60+1/60 = .0333 > 9: 1/60+1/61 = .0331  → 잡음이 1위
      질의별 선융합 → 9: 1/60+1/61 = .0331 > 77: 1/60 = .0167  → 정답이 1위
    """
    from services.glossary import lookup
    from services.retrieval import hybrid

    lookup.reset_cache()
    monkeypatch.setattr(settings, "glossary_expand", True)
    monkeypatch.setattr(hybrid, "embed", lambda t, input_type=None: [[0.0] * 1024])
    monkeypatch.setattr(lookup, "embed",
                        lambda t, input_type=None, model=None: [[0.0] * 1024])

    correct = _row(9, 0.29, "Greedy algorithm")
    noise = _row(77, 0.57, "Dijkstra's algorithm")
    db = GlossaryDB(
        lex_rows=[("Greedy algorithm", "탐욕 알고리즘", [])],
        sem_rows=[{"en_title": "Dijkstra's algorithm", "ko_title": "데이크스트라",
                   "score": 0.52}],
        # 원문은 벡터 1개만 (라틴 용어가 없어 FTS 를 건너뛴다),
        # 확장은 벡터+어휘 2개. 잡음이 확장 양쪽에서 1위, 정답은 벡터 2위로만.
        vec_legs=[[correct], [noise, correct]],
        fts_legs=[[noise]])

    hits = hybrid.search(db, "매 단계에서 가장 좋아 보이는 것을 고르는 기법",
                         "algorithms", k=5)

    # 원문이 1위로 찾은 정답이 **최종 1위를 지켜야** 한다
    assert [h["id"] for h in hits][0] == 9, "확장 다리가 원문을 압도했다 — 일괄 RRF 회귀"
    assert [h["id"] for h in hits] == [9, 77]


def test_한국어_질의가_정답을_찾았으면_유사도_주의문이_뜨지_않는다(lf, monkeypatch):
    """회귀: `min_similarity` 는 한국어 질의를 다루기 전 0.35 로 정해져 있었다.

    순수 한국어 질의는 영문 코퍼스에서 **정답 문서를 1위로 찾아도 0.25~0.28** 이다.
    실측(2026-11-20): `데드락 발생의 4가지 필요조건은?` 이 Deadlock 을 1위로 찾고도
    max_sim 0.2824 로 "관련 자료의 유사도가 낮아 일반 지식 위주로 답합니다" 주의문을
    받았다. 맞은 답변에 붙는 거짓 경고다.

    질의 85건 분포(용어사전 τ=0.35 적용): 검색 성공 0.256~0.725 / 범위 밖 0.112~0.242.
    → 0.25 에서 성공 오발동 0/60, 범위 밖 올바른 발동 14/14.
    """
    from services.retrieval import hybrid

    monkeypatch.setattr(settings, "glossary_expand", False)
    monkeypatch.setattr(hybrid, "embed", lambda t, input_type=None: [[0.0] * 1024])
    db = FakeDB(vec_rows=[_row(1, 0.2824, "Deadlock (computer science)")], fts_rows=[])

    hybrid.search(db, "데드락 발생의 4가지 필요조건은?", "os", k=3)

    m = lf.by_name("hybrid.search").merged["metadata"]
    assert m["max_sim"] == 0.2824
    assert m["below_threshold"] is False, "한국어 질의의 정상 유사도를 '낮다'고 판정했다"


def test_범위_밖_질의는_여전히_임계값_미달로_잡힌다(lf, monkeypatch):
    """임계값을 내렸어도 환각 게이트는 살아 있어야 한다.

    범위 밖 질의의 max_sim 상한이 0.242 였으므로 0.25 가 틈새에 들어간다. 틈새가
    **좁다**(0.014) — Langfuse 의 `max_sim`/`below_threshold` 로 계속 관찰할 것.
    """
    from services.retrieval import hybrid

    monkeypatch.setattr(settings, "glossary_expand", False)
    monkeypatch.setattr(hybrid, "embed", lambda t, input_type=None: [[0.0] * 1024])
    db = FakeDB(vec_rows=[_row(1, 0.242)], fts_rows=[])

    hybrid.search(db, "점심 메뉴 추천해줘", "algorithms", k=3)

    assert lf.by_name("hybrid.search").merged["metadata"]["below_threshold"] is True
