# CS RAG 튜터: Corrective RAG 적용 설계 — 3단계 등급과 이중 `Send` 지식 정제

> **상태 (2026-12-06 정정)**: 이전 머리말은 *"설계 문서 (미구현). 코드 변경은 아직 없다"* 였다.
> **구현됐다** — `backend/services/agent/subject_crag.py` 에 이중 `Send` Map-Reduce,
> `Overwrite([])`, `RetryPolicy(max_attempts=3)`, 그리고 설계에 없던 앞단 조기 차단
> (`early_oos_reject`, LLM 0회)이 들어갔다. 실측은 [`평가_2026-11-27.md`](./평가_2026-11-27.md)
> §9·§10·§12, 파일 맵은 [`implement.md`](./implement.md) §4.
>
> **설계와 달라진 것**: §10 은 *"웹 보정은 넣지 않는다"* 고 결정했지만 실제로는
> `tools.py` 에 `should_trigger_web_search()` + `tavily_web_search()` 로 **기본 OFF
> 옵트인**(`LANGGRAPH_ENABLE_WEB_SEARCH`)으로 넣었고 `subject_crag.py` 에 배선돼 있다.
> **다만 켜고 측정한 기록이 없다** — 운영기록에 Tavily 실행 흔적이 0건이다.
> §5~§8 은 구현 당시 따른 명세이므로 코드와 대조용으로 유효하다.
> **출처 아키텍처**: LLM_04 `05_Agent/LAR_03_Corrective_RAG.ipynb` (§1 등급·정제 체인, §2 이중 `Send` Map-Reduce)
> **원 논문**: Yan et al., *Corrective Retrieval Augmented Generation* (2024)
> **관련 문서**: [RAG 검색분석 및 LangGraph 설계](RAG_검색분석_및_LangGraph_설계.md) · [Adaptive RAG 설계](LangGraph_Adaptive_RAG_설계.md) · [Self-RAG 설계](LangGraph_Self_RAG_설계.md)

---

## 1. 개요

Corrective RAG(CRAG)는 검색 결과를 **생성 전에** 세 등급으로 진단하고, 등급마다 다르게 처리한다.

| 등급 | 의미 | CRAG 처리 | cs-rag-tutor 처리 |
|---|---|---|---|
| **`correct`** | 질문에 직접 답할 근거 | 즉시 `knowledge_strips` 로 채택 | 청크 전문을 strip으로 채택 |
| **`ambiguous`** | 부분 관련, 간접 언급 | `Send` 병렬 정제로 1~2문장만 추출 | 같다. 영문 청크에서 질문에 기여하는 문장만 남긴다 |
| **`incorrect`** | 질문과 무관 | 폐기 → HITL 승인 → 외부 웹 검색 | 폐기. 웹 검색 대신 기존 `rewrite_query` 재검색과 `fallback_notice` 로 보정한다 (§10) |

LAR_03은 이것을 **이중 `Send` Map-Reduce**로 구현한다. 1차 `Send` 는 hit마다 등급 평가 worker를 띄우고, 2차 `Send` 는 `ambiguous` hit마다 정제 worker를 띄운다. 두 단계 모두 hit 수만큼 병렬로 실행되므로, 지연은 hit 수와 상관없이 단계당 LLM 호출 한 번 분량이다.

---

## 2. 도입 근거

| 한계 (기존 문서 §1.2) | 실측 근거 | CRAG의 대응 |
|---|---|---|
| **2. "자신 있게 틀린" 문서 미차단** | 오답 문서가 `max_sim 0.362~0.595` 로 `min_similarity=0.25` 게이트를 통과한다 | hit마다 LLM 등급 평가를 한다. `incorrect` 는 유사도와 상관없이 컨텍스트에서 빠진다 |
| **컨텍스트 잡음** (신규) | 청크는 `== Section ==` 경계 기준이고 최대 3,200자다. 부분 관련 청크도 전문이 들어가 생성 프롬프트를 채운다 | `ambiguous` 청크는 1~2문장 strip으로 줄인다. 근거는 유지하고 잡음만 걷어낸다 |
| **1. 반의어·서술형 검색 실패** (부분) | `alg-stack-lifo` 질문에 `Deque`, `Queue` 가 반환된다 | 이 문서들은 `incorrect` 또는 `ambiguous` 로 등급이 내려간다. strip이 0건이면 기존 `rewrite_query` 재검색으로 간다 |

---

## 3. 노트북 패턴 → cs-rag-tutor 대응표

| LAR_03 원본 | cs-rag-tutor 신규 | 역할 |
|---|---|---|
| `MultiGradeDocuments` (Pydantic) | `CRAG_GRADER_PROMPT` + JSON `{"relevance", "reason"}` | 3단계 등급 |
| `RefinedKnowledge` (Pydantic) | `KNOWLEDGE_REFINER_PROMPT` + JSON `{"knowledge_strip", "useful"}` | 1~2문장 정제 |
| `GradeWorkerInput` / `RefineWorkerInput` | `GradeWorkerInput` / `RefineWorkerInput` = `{question, subject, hit}` | 독립 Worker 스키마 |
| `distribute_documents_for_grading` | `distribute_hits_for_grading` | 1차 `Send` Fan-out |
| `grade_single_document` | `grade_single_hit` (`make_grade_node`) | 등급 worker |
| `collect_graded_documents` | `node_collect_graded_hits` | 등급 집계, correct 채택 |
| `distribute_knowledge_for_refining` | `distribute_hits_for_refining` | 2차 `Send` Fan-out (ambiguous만) |
| `refine_single_knowledge` | `refine_single_hit` (`make_refine_node`) | 정제 worker |
| `collect_refined_knowledge` | `node_collect_refined_knowledge` | strip 누적, sources 재번호 |
| `decide_next_action` | `route_retrieval_quality` (**판정 기준 변경**) | strip 유무로 분기 |
| `transform_query` | 기존 `node_rewrite_query` | 재검색 |
| `question` / `search_query` 분리 | 기존 `question` / `active_query` | 등급 평가와 정제는 원본 `question` 기준으로 한다 |
| `hitl_web_approval` + `web_search` (Tavily) | — (§10 향후 확장) | 외부 보정 |

---

## 4. 그래프 설계

`setup_*` 이전 구간(7단계 진단, 수준 분기)은 그대로 둔다.

```mermaid
flowchart TD
    SB["setup_* (기존)<br/>top_k 4 / 6 / 8"] --> RET["retrieve_docs<br/>hybrid.search(active_query)"]

    RET -.->|"Send hit_1..k"| GW["grade_single_hit<br/>correct / ambiguous / incorrect"]
    RET -->|"hit 0건"| CG
    GW --> CG["collect_graded_hits<br/>등급 집계 · correct → strip<br/>graded_hits = Overwrite([])"]

    CG -.->|"Send ambiguous hit만"| RW["refine_single_hit<br/>1~2문장 knowledge strip"]
    CG -->|"ambiguous 0건"| CR
    RW --> CR["collect_refined_knowledge<br/>useful strip 추가 · sources 재번호<br/>refined_hits = Overwrite([])"]

    CR -->|"strip >= 1"| GEN["generate_answer<br/>knowledge_strips 컨텍스트"]
    CR -.->|"strip 0 & rewrite_attempts < 1"| RQ["rewrite_query (기존)"]
    RQ --> RET
    CR -->|"strip 0 & 재시도 후"| FB["fallback_notice (기존)"]
    FB --> GEN
    GEN --> E(("END"))
```

---

## 5. 구현 명세: Import · State

### 5.1 Import와 langgraph 미설치 폴백

`backend/.venv` 에는 지금 `langgraph` 가 **설치돼 있지 않다**. `requirements.txt` 에 `langgraph>=1.0` 을 추가한다 (LLM_04 실습 환경은 1.2.18).
기존 `HAS_LANGGRAPH` 패턴을 유지해서, langgraph 없이도 distribute와 collect 함수를 단위 테스트할 수 있게 한다.

```python
import operator
from dataclasses import dataclass
from typing import Annotated, Any, Literal, TypedDict

try:
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import Overwrite, RetryPolicy, Send
    HAS_LANGGRAPH = True
except ImportError:
    HAS_LANGGRAPH = False
    START, END, StateGraph, RetryPolicy = "__start__", "__end__", None, None

    @dataclass
    class Send:            # 테스트용 최소 스텁: 필드 이름은 langgraph와 같다
        node: str
        arg: Any

    @dataclass
    class Overwrite:
        value: Any
```

### 5.2 State

```python
class GradeWorkerInput(TypedDict):
    question: str      # 원본 질문 (active_query 아님)
    subject: str
    hit: dict          # hybrid.search 반환 dict: id, title, url, section_path, content, sim, rrf

RefineWorkerInput = GradeWorkerInput

class TutorGraphState(TypedDict, total=False):
    # ... 기존 필드 유지 ...
    graded_hits: Annotated[list[dict], operator.add]    # {"hit", "grade", "reason"}
    refined_hits: Annotated[list[dict], operator.add]   # {"hit", "useful", "content"}
    knowledge_strips: list[dict]   # {"hit", "tag": "correct" | "refined", "content"}
    grade_counts: dict[str, int]   # {"correct": n, "ambiguous": n, "incorrect": n}
```

> **누적 리스트 초기화**: `rewrite_query → retrieve_docs` 루프가 있으므로 `graded_hits` 와 `refined_hits` 는 매 라운드 collect 노드에서 `Overwrite([])` 로 비운다. 비우지 않으면 2라운드 collect가 1라운드 등급까지 다시 센다 (LAR_03 §2 주의 3).

---

## 6. 구현 명세: 프롬프트 · LLM 호출

`core/llm.py` 는 구조화 출력을 제공하지 않는다. JSON만 출력하도록 지시하고, 파싱 실패 시에는 **안전 기본값**을 쓴다. 파서(`_parse_json`)는 [Adaptive RAG 설계 §6](LangGraph_Adaptive_RAG_설계.md)의 공용 모듈을 쓴다.

```text
[CRAG_GRADER_PROMPT]
당신은 컴퓨터과학 튜터의 검색 결과 심사관입니다. 아래 [자료]가 학습자 [질문]에 답할 근거인지 3단계로 판정하세요.
- correct: 질문의 핵심(정의, 동작 원리, 복잡도, 조건 등)에 직접 답할 수 있는 정보를 포함
- ambiguous: 질문과 관련된 개념이지만 일부만 다루거나 간접적으로만 언급
- incorrect: 질문의 개념과 무관하거나, 이름은 비슷하지만 다른 개념 (예: LIFO 질문에 Queue 문서)
자료는 영문, 질문은 한국어일 수 있습니다. 언어 차이는 판정에 영향을 주지 않습니다.
JSON만 출력: {"relevance": "correct|ambiguous|incorrect", "reason": "판정 근거 1문장"}

[KNOWLEDGE_REFINER_PROMPT]
부분 관련(ambiguous) 자료에서 학습자 질문에 도움이 되는 핵심 사실만 1~2문장으로 추출하세요.
원문의 전문 용어는 영어 그대로 유지합니다. 질문에 실질적으로 기여할 내용이 없으면 useful을 "no"로 판정하세요.
JSON만 출력: {"knowledge_strip": "...", "useful": "yes|no"}
```

| 호출 | `max_tokens` | 파싱 실패 기본값 | 이유 |
|---|---|---|---|
| 등급 | 200 | `"ambiguous"` | 버리지도, 그대로 믿지도 않고 정제 단계에서 한 번 더 본다 |
| 정제 | 200 | `useful=False` | 근거를 만들어 넣지 않는다 |

LLM 호출은 `core.llm.client.messages.create` 를 재사용하므로 Langfuse `llm.create` generation 스팬이 자동으로 붙는다. 이 클라이언트는 호출마다 새 `httpx.Client` 를 열기 때문에 `Send` 병렬 스레드에서 공유 상태가 없다.

**dry-run (`use_llm=False`) 휴리스틱**: DB나 LLM 없이 그래프를 시뮬레이션하는 기존 동작을 유지하기 위한 규칙이다.

| | 규칙 |
|---|---|
| 등급 | `sim >= 0.40` 이면 correct, `sim >= settings.min_similarity` (0.25) 이면 ambiguous, 나머지는 incorrect |
| 정제 | `content` 앞 2문장, `useful=True` |

0.40은 dry-run 전용 값이다. 운영 판정은 LLM이 한다. 기존 실측(검색 성공 중위 0.570, 오답 통과 0.362~0.595)이 보여 주듯 유사도만으로는 correct를 가를 수 없다.

---

## 7. 구현 명세: 노드 · 라우터 · 배선

### 7.1 노드

```python
def distribute_hits_for_grading(state) -> list[Send] | str:
    hits = state.get("retrieved_hits") or []
    if not hits:
        return "collect_graded_hits"
    payload = {"question": state.get("question", ""), "subject": state.get("subject", "algorithms")}
    return [Send("grade_single_hit", {**payload, "hit": h}) for h in hits]

def node_collect_graded_hits(state) -> dict:
    counts = {"correct": 0, "ambiguous": 0, "incorrect": 0}
    graded, strips = [], []
    for item in state.get("graded_hits", []):
        counts[item["grade"]] += 1
        graded.append({**item["hit"], "grade": item["grade"]})
        if item["grade"] == "correct":
            strips.append({"hit": item["hit"], "tag": "correct", "content": item["hit"]["content"]})
    return {"retrieved_hits": graded, "knowledge_strips": strips,
            "grade_counts": counts, "graded_hits": Overwrite([])}

def distribute_hits_for_refining(state) -> list[Send] | str:
    ambiguous = [h for h in state.get("retrieved_hits", []) if h.get("grade") == "ambiguous"]
    if not ambiguous:
        return "collect_refined_knowledge"
    payload = {"question": state.get("question", ""), "subject": state.get("subject", "algorithms")}
    return [Send("refine_single_hit", {**payload, "hit": h}) for h in ambiguous]

def node_collect_refined_knowledge(state) -> dict:
    strips = list(state.get("knowledge_strips", []))      # 새 리스트: 입력 상태를 변이하지 않는다
    for item in state.get("refined_hits", []):
        if item["useful"]:
            strips.append({"hit": item["hit"], "tag": "refined", "content": item["content"]})
    sources = [{"n": i + 1, "title": s["hit"]["title"], "url": s["hit"]["url"],
                "section": s["hit"]["section_path"]} for i, s in enumerate(strips)]
    return {"knowledge_strips": strips, "sources": sources, "refined_hits": Overwrite([])}
```

> **ambiguous 목록 전달 방식**: LAR_03은 `retrieved_documents` 를 `(doc, grade)` 튜플로 덮어써서 2차 Fan-out이 등급을 읽는다. 여기서도 `node_collect_graded_hits` 가 `retrieved_hits` 를 `{**hit, "grade": g}` 로 덮어쓰므로, `graded_hits` 를 비운 뒤에도 `distribute_hits_for_refining` 이 등급을 읽을 수 있다.

`make_grade_node(use_llm=True, grader=None)` 와 `make_refine_node(use_llm=True, refiner=None)` 는 기존 `make_generate_node` 처럼 클로저 팩토리로 만든다. `grader`/`refiner` 인자는 테스트에서 fake 함수를 넣기 위한 것이다.

### 7.2 기존 노드 변경

| 노드 | 변경 | 이유 |
|---|---|---|
| `make_retrieve_node` | `sources` 계산을 빼고 `retrieved_hits`, `max_sim` 만 반환한다 | 출처 번호 `[n]` 이 실제 컨텍스트(strip) 순서와 맞아야 한다 |
| `make_generate_node` | 컨텍스트를 `retrieved_hits` 대신 `knowledge_strips` 로 조립한다: `[n] title > section \| tag\ncontent` | incorrect 청크를 프롬프트에서 뺀다 |
| `route_retrieval_quality` | `max_sim` 스칼라 대신 `knowledge_strips` 유무로 판정 (아래) | LAR_03 `decide_next_action` 과 같다 |

```python
def route_retrieval_quality(state) -> Literal["generate", "rewrite_query", "fallback_notice"]:
    """조건부 엣지 2: 등급 평가·정제를 거친 knowledge strip 기반 분기."""
    if state.get("knowledge_strips"):
        return "generate"
    if state.get("rewrite_attempts", 0) < 1 and state.get("question"):
        return "rewrite_query"
    return "fallback_notice"
```

`max_sim` 은 계속 상태에 남겨서 Langfuse 관찰용으로 쓴다. 지금 `hybrid.search` 스팬 메타데이터의 `below_threshold` 와 같은 용도다.

### 7.3 배선 (`build_tutor_graph`)

```python
retry = RetryPolicy(max_attempts=3, initial_interval=0.5)
builder.add_node("grade_single_hit", make_grade_node(use_llm=use_llm), retry_policy=retry)
builder.add_node("collect_graded_hits", node_collect_graded_hits)
builder.add_node("refine_single_hit", make_refine_node(use_llm=use_llm), retry_policy=retry)
builder.add_node("collect_refined_knowledge", node_collect_refined_knowledge)

builder.add_conditional_edges("retrieve_docs", distribute_hits_for_grading,
                              ["grade_single_hit", "collect_graded_hits"])
builder.add_edge("grade_single_hit", "collect_graded_hits")
builder.add_conditional_edges("collect_graded_hits", distribute_hits_for_refining,
                              ["refine_single_hit", "collect_refined_knowledge"])
builder.add_edge("refine_single_hit", "collect_refined_knowledge")
builder.add_conditional_edges("collect_refined_knowledge", route_retrieval_quality,
                              {"generate": "generate_answer",
                               "rewrite_query": "rewrite_query",
                               "fallback_notice": "fallback_notice"})
# 기존 유지: rewrite_query → retrieve_docs, fallback_notice → generate_answer, generate_answer → END
```

기존의 `retrieve_docs → route_retrieval_quality` 조건부 엣지는 지운다.

---

## 8. 테스트 계획 (`tests/test_langgraph_tutor.py`)

기존 진단 테스트 5개는 그대로 둔다. `test_retrieval_quality_conditional_edges` 는 입력을 `knowledge_strips` 기준으로 바꾼다.

| # | 테스트 | 확인할 것 |
|---|---|---|
| 1 | `distribute_hits_for_grading` | hit 3개면 `Send` 3개. payload `question` 이 원본이고 `active_query` 가 아니다. hit 0건이면 `"collect_graded_hits"` |
| 2 | `node_collect_graded_hits` | `grade_counts` 가 맞다. correct만 strip이 된다. `graded_hits` 가 `Overwrite` 다. `retrieved_hits` 에 grade가 붙는다 |
| 3 | `distribute_hits_for_refining` | ambiguous만 `Send` 된다. 0건이면 `"collect_refined_knowledge"` |
| 4 | refine worker (fake refiner) | `useful=yes` 면 strip 내용이 들어간다. `no` 면 `useful=False`. 깨진 JSON이면 안전 기본값이다 |
| 5 | `node_collect_refined_knowledge` | 입력 `knowledge_strips` 리스트 객체를 변이하지 않는다. `sources` 가 1부터 다시 번호 매겨진다 |
| 6 | 통합 (`pytest.importorskip("langgraph")`) | `monkeypatch` 로 `services.retrieval.hybrid.search` 가 sim 0.5 / 0.3 / 0.1 hit를 반환하게 하고 `build_tutor_graph(db=object(), use_llm=False).invoke(...)` 를 실행한다. `grade_counts == {"correct": 1, "ambiguous": 1, "incorrect": 1}`, strip 2건, `answer` 의 DRY-RUN 문자열 |

`make_retrieve_node` 는 `hybrid.search` 를 함수 **안에서** import하므로, 모듈 속성을 monkeypatch하면 그대로 적용된다.

```bash
cd backend
.venv/bin/pip install -r requirements.txt -r requirements-dev.txt
.venv/bin/python -m pytest tests/test_langgraph_tutor.py -q
.venv/bin/python -m pytest -q
.venv/bin/python -c "from services.tutor.langgraph_tutor import build_tutor_graph; \
print(build_tutor_graph(use_llm=False).get_graph().draw_mermaid())"
```

Mermaid 출력에서 `grade_single_hit` 와 `refine_single_hit` 의 Fan-out·Fan-in 엣지를 확인한다.

---

## 9. 세 아키텍처 비교

| | [Adaptive RAG](LangGraph_Adaptive_RAG_설계.md) | [Self-RAG](LangGraph_Self_RAG_설계.md) | Corrective RAG (이 문서) |
|---|---|---|---|
| **검증 위치** | 검색 **전** (질문 복잡도), 생성 **후** (4축 품질) | 검색 후 (관련성), 생성 **후** (환각·유용성) | 검색 후, 생성 **전** (3단계 등급) |
| **판정 단위** | 질문 1개 | hit별 + 답변 1개 | hit별 |
| **실패 시 행동** | 전략 승격 후 재시도 | 재생성, 한도 도달 시 보류 또는 경고 | 부분 관련은 정제, 무관은 폐기, 전부 실패 시 재검색 |
| **`Send` 사용** | 없음 (정적 Fan-out) | 1회 (관련성 채점) | **2회** (등급 → 정제) |
| **추가 LLM 호출** (top_k=6) | +1~2 | +8~12 | +6 (등급) + ambiguous 수 (정제) |
| **스트리밍 호환** | 품질 루프를 끄면 호환 | 게이트 ②③ 때문에 버퍼링 필요 | **호환**. 모든 판정이 생성 전에 끝난다 |
| **해결하는 한계 (기존 §1.2)** | 3 (전략·프로파일 단절) | 2 + 검증 없는 생성 + 평가 하네스 | 2 + 컨텍스트 잡음, 1 일부 |

**도입 순서 권고**: CRAG를 먼저 넣는다. 한계 2를 해결하면서 스트리밍 운영 경로(`chain.py`)와 충돌하지 않는 유일한 선택지다. 그다음 Self-RAG의 평가 하네스(§7, 운영 경로와 무관)를 붙이고, Adaptive RAG는 IR 벤치마크(Adaptive §7.2)로 효과를 확인한 뒤 결정한다. CRAG의 등급 평가와 Self-RAG의 게이트 ①은 하는 일이 같으므로 둘 중 하나만 둔다.

---

## 10. 범위 밖과 향후 확장

- **외부 웹 검색 + HITL 승인 (LAR_03 §2~3)**: 코퍼스가 6과목 206개 개념 시드로 의도적으로 좁혀져 있고(기존 문서 §1.1①), 범위 밖 질문은 안내 후 학습 주제로 되돌리는 것이 정책이다(BASE_RAG_RULES 4번). 그래서 웹 보정은 넣지 않는다. 넣는다면 `incorrect` 만 남은 경우에 한해 `interrupt()` 승인 게이트 뒤에서 위키백과 API 검색으로 범위를 제한하고, `thread_id` 별 checkpointer가 필요하다 ([Self-RAG 설계 §6](LangGraph_Self_RAG_설계.md)).
- **Prompt Registry**: LAR_03의 `lar03-crag-grader` 같은 Langfuse 프롬프트 관리는 2차로 미룬다.
- **위험: 비용**: 질문당 LLM 호출이 최대 `top_k + ambiguous 수` 만큼 늘어난다 (beginner 4~8, intermediate 6~12, advanced 8~16). 호출당 200토큰으로 제한하고, Langfuse에서 `grade_counts` 분포를 보며 top_k를 조정한다.
