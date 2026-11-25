"""용어사전 2경로 설계 회귀 테스트.

각 테스트는 실측으로 정해진 설계 결정 하나를 고정한다. 주석의 수치는
docs/운영기록.md 의 2026-11-13 측정에서 왔다.
"""
import pytest

from core.config import settings
from services.glossary import lookup
from services.glossary.lookup import Resolution, expand, normalize


class FakeRows:
    def __init__(self, rows):
        self._rows = rows

    def mappings(self):
        return self

    def all(self):
        return self._rows

    def __iter__(self):
        # _check_model 은 결과를 .all() 없이 바로 순회한다
        return iter(self._rows)


class FakeDB:
    """concepts 조회만 흉내 내는 세션. 키·DB 없이 경로 분기를 전부 태운다."""

    def __init__(self, lex_rows, sem_rows):
        self.lex_rows, self.sem_rows = lex_rows, sem_rows
        self.sem_called = 0

    def execute(self, stmt, params=None):
        text = str(stmt)
        if "aliases" in text:
            return FakeRows(self.lex_rows)      # _lexicon 은 .all() 을 호출한다
        if "embed_model" in text:
            # 기본값은 빈 집합 — 모델 검사를 건너뛴다(용어사전 미구축과 같은 취급).
            # 모델 정합성 테스트는 ModelDB 가 덮어쓴다.
            return FakeRows([])
        self.sem_called += 1
        return FakeRows(self.sem_rows)


@pytest.fixture(autouse=True)
def _clear_cache():
    lookup.reset_cache()
    yield
    lookup.reset_cache()


@pytest.fixture
def db():
    return FakeDB(
        lex_rows=[("Quicksort", "퀵 정렬", ["퀵정렬", "퀵소트", "빠른 정렬"]),
                  ("Recursion (computer science)", "재귀", ["재귀 호출"]),
                  ("Process (computing)", "프로세스", [])],
        sem_rows=[{"en_title": "Quicksort", "ko_title": "퀵 정렬", "score": 0.50},
                  {"en_title": "Merge sort", "ko_title": "합병 정렬", "score": 0.44},
                  {"en_title": "Sorting algorithm", "ko_title": "정렬 알고리즘", "score": 0.40}])


@pytest.fixture
def no_embed(monkeypatch):
    """임베딩이 **호출되면** 터지게 한다 — 호출 회피 자체가 검증 대상이다."""
    def boom(*a, **k):
        raise AssertionError("임베딩이 호출되면 안 되는 경로다")
    monkeypatch.setattr(lookup, "embed", boom)


def test_normalize_collapses_spacing_and_symbols():
    # 사용자는 띄어쓰기를 지키지 않는다. 실측: ko 위키 넘겨주기가 변형을 덮지만
    # `퀵-정렬` 처럼 넘겨주기에도 없는 표기는 정규화가 흡수해야 한다.
    assert normalize("퀵 정렬") == normalize("퀵정렬") == normalize("퀵-정렬")
    assert normalize("Hash Table") == normalize("hash-table")


def test_exact_alias_hits_without_embedding(db, no_embed):
    """정확일치는 결정적이고 임베딩을 쓰지 않는다 (T1 16/16, 지연 ~0ms)."""
    r = lookup.resolve(db, "퀵소트")
    assert r.route == "alias_exact"
    assert r.terms == ["Quicksort"]
    assert db.sem_called == 0


def test_english_query_skips_embedding(db, no_embed):
    """한글이 없으면 이미 영문 질의다 — 번역할 것이 없으므로 호출을 아낀다."""
    r = lookup.resolve(db, "what is quicksort time complexity")
    assert r.route == "skip"
    assert r.terms == []
    assert db.sem_called == 0


def test_substring_does_not_override_semantic(db, monkeypatch):
    """회귀: 부분일치에 우선권을 주면 서술형 질의를 망친다.

    실측(2026-11-13): "피벗으로 분할하고 재귀 호출하는 정렬" 안의 `재귀` 가
    Recursion 별칭에 걸려 정답 Quicksort 를 가로막았다. 서술형 12건 중 2건
    발동, 그 2건 전부 오답. 그래서 부분일치는 후보로만 합친다.
    """
    monkeypatch.setattr(lookup, "embed", lambda *a, **k: [[0.0] * 1024])
    r = lookup.resolve(db, "피벗으로 분할하고 재귀 호출하는 정렬")
    assert r.route == "semantic"
    # 의미 후보가 앞에 오고, 부분일치는 뒤에 섞인다 — 치환하지 않는다
    assert r.terms[0] == "Quicksort"
    assert "Recursion (computer science)" in r.terms


def test_abstains_below_tau_with_reason(db, monkeypatch):
    """τ 미달이면 확장하지 않는다. 네거티브 10/10 기각이 이 분기에서 나온다."""
    monkeypatch.setattr(lookup, "embed", lambda *a, **k: [[0.0] * 1024])
    db.sem_rows = [{"en_title": "Hash table", "ko_title": "해시 테이블", "score": 0.30}]
    r = lookup.resolve(db, "점심 메뉴 추천해줘", tau=0.35)
    assert r.route == "abstain"
    assert r.terms == []
    # 왜 기각했는지가 남아야 한다 — 조용히 비우면 디버깅이 불가능하다
    assert "0.300" in r.reason and "0.35" in r.reason


def test_keeps_only_candidates_above_tau(db, monkeypatch):
    monkeypatch.setattr(lookup, "embed", lambda *a, **k: [[0.0] * 1024])
    r = lookup.resolve(db, "정렬하는 방법 알려줘", tau=0.45)
    assert r.terms == ["Quicksort"]          # 0.50 만 통과, 0.44/0.40 은 탈락
    assert r.scores == [0.5]


def test_expand_appends_and_never_replaces():
    """틀린 용어 하나에 질의 전체가 끌려가지 않도록 원문을 남긴다."""
    q = "해시 충돌 해결 방법"
    out = expand(q, ["Hash table", "Hash function"])
    assert out.startswith(q)
    assert "Hash table" in out and "Hash function" in out
    assert expand(q, []) == q


def test_resolution_defaults_are_safe():
    r = Resolution()
    assert r.terms == [] and r.route == "abstain"


# --------------------------------------------- 괄호 제목의 기본명

@pytest.fixture
def paren_db():
    """괄호 구분자가 붙은 ko 제목들. 실제 코퍼스의 형태를 그대로 쓴다."""
    return FakeDB(
        lex_rows=[("Queue (abstract data type)", "큐 (자료 구조)", []),
                  ("Thread (computing)", "스레드 (컴퓨팅)", ["멀티스레딩 (컴퓨팅)"]),
                  # 라틴 기본명이 나오는 별칭 — TCP 의 'ACK (네트워크)' 류
                  ("Transmission Control Protocol", "전송 제어 프로토콜", ["ACK (네트워크)"]),
                  # 같은 기본명을 가진 두 개념 → 모호하므로 등록하면 안 된다
                  ("Heap (data structure)", "힙 (자료 구조)", []),
                  ("Heapsort", "힙 (정렬)", [])],
        sem_rows=[])


def test_괄호_제목의_기본명으로도_조회된다(paren_db, no_embed):
    """회귀: `normalize` 가 괄호만 지우고 구분자 텍스트를 남겨서, 사용자가 실제로
    치는 `큐`·`스레드` 로는 한 건도 조회되지 않았다 (2026-11-20 실측)."""
    assert lookup.resolve(paren_db, "큐").terms == ["Queue (abstract data type)"]
    assert lookup.resolve(paren_db, "스레드").terms == ["Thread (computing)"]
    # 별칭의 기본명도 등록된다
    assert lookup.resolve(paren_db, "멀티스레딩").terms == ["Thread (computing)"]


def test_모호한_기본명은_등록하지_않는다(paren_db, no_embed):
    """`힙 (자료 구조)` 와 `힙 (정렬)` 이 둘 다 있으면 `힙` 은 어느 쪽인지 알 수 없다.
    모르는 것을 정확일치로 단정하면 틀린 용어로 질의를 오염시킨다."""
    lex = lookup._lexicon(paren_db)
    assert lookup.normalize("힙") not in lex
    # 정식 표기는 그대로 살아 있다
    assert lex[lookup.normalize("힙 (자료 구조)")] == "Heap (data structure)"


def test_라틴_기본명은_등록하지_않는다(paren_db, no_embed):
    """회귀 — 이게 가장 위험하다. `ACK (네트워크)` 에서 기본명 `ack` 를 뽑아 넣으면
    3자 이상이라 **부분일치 경로에서 다른 단어 속에 박혀 발동한다**:
    `stack`·`packet` 이 `ack` 를 포함하므로 스택 질문이 TCP 를 끌어온다.
    같은 이유로 `get`(→HTTP, `target` 에 박힘), `view`(→View (SQL), `review`) 도 뺀다.
    """
    lex = lookup._lexicon(paren_db)
    assert "ack" not in lex
    # 정식 표기로는 당연히 찾을 수 있다
    assert lex[lookup.normalize("전송 제어 프로토콜")] == "Transmission Control Protocol"


def test_기본명이_정식_표기를_덮지_않는다(no_embed):
    """어떤 개념의 정식 표기가 다른 개념의 기본명과 같으면 정식 표기가 이긴다."""
    db = FakeDB(
        lex_rows=[("Tree (abstract data type)", "트리", []),            # 정식 표기
                  ("Trie", "트리 (자료 구조 변형)", [])],                  # 기본명이 '트리'
        sem_rows=[])
    assert lookup._lexicon(db)[lookup.normalize("트리")] == "Tree (abstract data type)"


# --------------------------------------------- 임베딩 모델 정합성

class ModelDB(FakeDB):
    """concepts.embed_model 조회에 답하는 가짜 세션."""

    def __init__(self, stored_models, **kw):
        super().__init__(lex_rows=[("Quicksort", "퀵 정렬", [])], sem_rows=[], **kw)
        self.stored = [(m,) for m in stored_models]

    def execute(self, stmt, params=None):
        if "embed_model" in str(stmt):
            return FakeRows(self.stored)
        return FakeDB.execute(self, stmt, params)


def test_카드와_설정의_임베딩_모델이_다르면_즉시_멈춘다(monkeypatch, no_embed):
    """회귀 — 이건 **조용히 틀리는** 종류의 결함이다.

    서로 다른 모델의 벡터를 비교하면 점수가 무의미해지는데 예외도 경고도 나지 않는다.
    실측(2026-11-20): 평가 하네스가 `resolve` 의 후보 계산을 복제하면서 모델 인자를
    빠뜨려 카드(3-large)와 질의(3-small)가 다른 모델로 임베딩됐고, 서술형 Recall 이
    0/19 로 나왔다. 아무 오류도 보이지 않아 '모델 교체가 실패했다'고 오판할 뻔했다.
    """
    monkeypatch.setattr(settings, "glossary_embed_model", "text-embedding-3-large")
    db = ModelDB(["text-embedding-3-small"])
    with pytest.raises(RuntimeError, match="임베딩 모델 불일치"):
        lookup.resolve(db, "퀵정렬")


def test_모델이_같으면_통과한다(monkeypatch, no_embed):
    monkeypatch.setattr(settings, "glossary_embed_model", "text-embedding-3-large")
    db = ModelDB(["text-embedding-3-large"])
    assert lookup.resolve(db, "퀵 정렬").terms == ["Quicksort"]


def test_모델_정보가_없으면_검사를_건너뛴다(monkeypatch, no_embed):
    """구축 전이거나 구 스키마(컬럼이 빈 문자열)인 상태를 불일치로 오해하면,
    `ALTER TABLE` 로 컬럼만 추가한 직후에 전체가 멈춘다. 그래서 건너뛴다."""
    monkeypatch.setattr(settings, "glossary_embed_model", "text-embedding-3-large")
    db = ModelDB([])
    assert lookup.resolve(db, "퀵 정렬").terms == ["Quicksort"]   # 예외 없이 동작


def test_질의는_용어사전_모델로_임베딩된다(db, monkeypatch):
    """카드와 같은 모델을 써야 한다 — 이 인자를 빠뜨린 것이 위 0/19 의 원인이었다."""
    monkeypatch.setattr(settings, "glossary_embed_model", "text-embedding-3-large")
    seen = {}

    def spy(texts, input_type=None, model=None):
        seen["model"] = model
        return [[0.0] * 1024]

    monkeypatch.setattr(lookup, "embed", spy)
    lookup.resolve(db, "정렬하는 방법 알려줘")
    assert seen["model"] == "text-embedding-3-large"
