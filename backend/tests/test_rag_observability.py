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

    hybrid.search(DB(), "해시 테이블의 충돌 해결 방법", "algorithms", k=3)

    assert len(executed) == 1          # 벡터 쿼리만 실행된다 (FTS 는 아예 안 돈다)
    m = lf.by_name("hybrid.search").merged["metadata"]
    assert m["fts_skipped_no_latin"] is True
    assert m["fts_query"] == ""


def test_용어_수는_상한으로_제한된다():
    from services.retrieval.hybrid import fts_query, _MAX_TERMS
    q = " ".join(f"term{i}" for i in range(30))
    assert len(fts_query(q).split(" | ")) == _MAX_TERMS
