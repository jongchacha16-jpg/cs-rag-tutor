# CS RAG 튜터: Adaptive RAG 적용 설계 — 질문 복잡도별 검색 전략 라우팅

> **상태 (2026-12-06 정정)**: 이전 머리말은 *"설계 문서 (미구현). 코드 변경은 아직 없다"* 였다.
> **라우팅은 구현됐다** — `backend/services/agent/graph.py` 의 `detect_subjects_by_rules()`
> (규칙 1차) → LLM 보조 → `route_datasources()` 로 6과목 병렬 Fan-out(최대 3과목),
> `_LLM_ROUTER_COMPARE_RE` 로 비교 질의 오발동 방지. 다중 과목 팬아웃은 2026-11-27 에
> 처음 측정해 `golden_multi.json` 6/6 통과(종합 1.000)다 —
> [`평가_2026-11-27.md`](./평가_2026-11-27.md) §12.
>
> **§7.2 IR 벤치마크는 실행하지 않았다.** `eval/retrieval_eval.py` 에 전략 열을 넣지
> 않았고, 측정한 것은 골든셋 A/B 다. §7.2 가 도입 판정 근거로 지정한 `iterative` 분기는
> **코드에 없는데, 벤치마크로 기각해서가 아니라 측정하지 않은 채 넣지 않은 것**이다.
> 비교 질의는 다중 과목 Fan-out 이 대신 처리하고 있고 그 방식이 `iterative` 보다
> 나은지는 재 본 적이 없다.
> **출처 아키텍처**: LLM_04 `05_Agent/LAR_01_Adaptive_RAG.ipynb` (§3 그래프 통합, §5 IR 벤치마크)
> **원 논문**: Jeong et al., *Adaptive-RAG: Learning to Adapt Retrieval-Augmented LLMs through Question Complexity* (NAACL 2024)
> **관련 문서**: [RAG 검색분석 및 LangGraph 설계](RAG_검색분석_및_LangGraph_설계.md) · [Self-RAG 설계](LangGraph_Self_RAG_설계.md) · [Corrective RAG 설계](LangGraph_Corrective_RAG_설계.md)

---

## 1. 개요

Adaptive RAG는 **질문의 복잡도를 먼저 판정**하고, 그 결과에 따라 검색 횟수와 형태를 다르게 고른다.

| 전략 | 선택 기준 | cs-rag-tutor 질문 예시 (골든셋) | 검색 횟수 |
|---|---|---|---|
| **`no_retrieval`** | 인사, 범위 밖 질문, 메타 질문 | `점심 메뉴 추천해줘`, `넌 누가 만들었어?` (T4) | 0회 |
| **`single_lookup`** | 개념 하나의 정의·원리·성질 | `퀵정렬의 최악 시간복잡도와 그 이유는?` (T1/T2) | 1회 |
| **`iterative`** | 두 개념의 비교·관계 | `TCP와 UDP의 차이는?`, `RISC와 CISC의 차이는?` (T3) | 2회 병렬 |

지금의 튜터 그래프는 모든 질문을 `retrieve_docs` 한 번으로 처리한다. 범위 밖 질문에도 임베딩과 DB 조회를 하고, 비교 질문도 한 번의 검색으로 두 개념을 모두 찾기를 기대한다.

---

## 2. 도입 근거

기존 설계 문서 §1.2의 한계 중 이 아키텍처가 다루는 항목이다.

| 한계 (기존 문서 §1.2) | 실측 근거 | Adaptive RAG의 대응 |
|---|---|---|
| **3. 검색 전략과 학습자 프로파일 단절** | `chain.py` 는 모든 질문에 같은 쿼리로 검색한다 | 수준(`level_tier`)이 top_k와 프롬프트를 정하고, **질문 복잡도**가 검색 형태를 정한다. 두 축을 분리한다 (§4.3) |
| **범위 밖 질문의 낭비** (신규 관찰) | T4 4건도 매번 `hybrid.search` 를 탄다. `glossary_expand=True` 이면 원문과 확장 질의를 각각 검색하므로 검색 호출이 2배다 (`core/config.py` 주석) | `no_retrieval` 로 임베딩과 DB 조회를 0회로 만든다 |
| **비교 질문의 한쪽 누락** (가설) | T3 8건 중 5건이 "A와 B의 차이"이고, `expect_source` 가 2개 문서다 (예: `Transmission Control Protocol` + `User Datagram Protocol`) | `iterative` 가 개념별로 검색을 나눠 두 문서를 각각 확보한다. §7의 "양쪽 커버율"로 검증한다 |

> 비교 질문 누락은 아직 **측정하지 않은 가설**이다. §7의 벤치마크로 먼저 실측하고, 단일 검색이 이미 양쪽을 잘 찾는다면 `iterative` 분기는 도입하지 않는다.

---

## 3. 노트북 패턴 → cs-rag-tutor 대응표

| LAR_01 구성 요소 | 노트북 구현 | cs-rag-tutor 대응 |
|---|---|---|
| 쿼리 라우터 | `analysis_graph` 서브그래프. `router_chain` (LLM 구조화 출력 `QueryRoute`) | `node_analyze_query`. **규칙 우선, LLM은 보조** (§5.2). 신호는 `glossary.resolve().route`, `hybrid.fts_query`, 비교 표현 정규식 |
| 중복 제거 리듀서 | `reduce_unique_documents` (`metadata["id"]` 기준, 첫 등장 순서 유지) | `reduce_unique_hits` (hit dict의 `id` = chunk id 기준) |
| 정적 Fan-out/Fan-in | `iterative_subgraph`: `START → [menu_branch, wine_branch] → synthesize_pairing` | `comparison_subgraph`: `START → [concept_a_branch, concept_b_branch] → synthesize_comparison` |
| 단일 조회 | `single_lookup_agent` (`create_agent` + `ToolRuntime`) | 기존 `retrieve_docs` → `route_retrieval_quality` → `rewrite_query` / `fallback_notice` 경로를 그대로 재사용 |
| 검색 없음 | `no_retrieval_node` (2문장 응답) | `node_no_retrieval`: BASE_RAG_RULES 4번 원칙("과목 범위 밖이면 짧게 안내하고 학습 주제로 되돌린다")을 따르는 짧은 응답 |
| 품질 루프 | `final_node` 4축 평가 → 0.70 미만이면 `Command(goto="analysis")`, `MAX_RETRY=2` | `node_final_quality` 가 같은 4축과 임계값을 쓴다. 단 재시도 시 **전략을 승격**한다 (§5.4) |
| 복원력·캐시 | `RetryPolicy(max_attempts=3)`, `CachePolicy(ttl=300)` + `InMemoryCache` | 검색 브랜치 노드에 같은 정책을 붙인다 |
| 시각화 | `Command[Literal[...]]` 반환 타입 선언 → `get_graph(xray=True)` | 같다 |
| IR 벤치마크 | §5: 5대 검색 전략 × HitRate·MRR·NDCG·Recall@K | `eval/retrieval_eval.py` 에 전략 열과 T3 "양쪽 커버율"을 추가한다 (§7) |

---

## 4. 그래프 설계

### 4.1 변경 범위

7단계 진단 노드, `confirm_profile`, `setup_*` 은 **그대로 둔다**. `setup_*` 이후 구간만 바뀐다.

```mermaid
flowchart TD
    SB["setup_beginner / setup_intermediate / setup_advanced<br/>top_k · System Msg 설정 (기존)"] --> AN

    subgraph ANALYSIS["analysis (규칙 우선 라우터)"]
        AN["analyze_query<br/>glossary route · 비교 정규식 · LLM 보조"]
    end

    AN -->|"no_retrieval"| NR["no_retrieval<br/>범위 밖 안내 · 학습 주제로 복귀"]
    AN -->|"single_lookup"| RET["retrieve_docs (기존)<br/>hybrid.search 1회"]
    AN -->|"iterative"| IT

    subgraph IT["comparison_subgraph (정적 Fan-out/Fan-in)"]
        direction LR
        CA["concept_a_branch<br/>hybrid.search(A)"] --> SC["synthesize_comparison<br/>reduce_unique_hits 병합"]
        CB["concept_b_branch<br/>hybrid.search(B)"] --> SC
    end

    RET -->|"max_sim >= 0.25"| GEN
    RET -->|"미달 & 첫 시도"| RW["rewrite_query (기존)"] --> RET
    RET -->|"재시도 후 미달"| FB["fallback_notice (기존)"] --> GEN
    IT --> GEN["generate_answer (기존)"]
    GEN --> FQ{"final_quality<br/>overall >= 0.70?"}
    FQ -->|"PASS 또는 retry >= 2"| E(("END"))
    FQ -.->|"FAIL & retry < 2<br/>전략 승격"| AN
    NR --> E
```

### 4.2 전략 결정 규칙

| 순서 | 조건 | 전략 | 비고 |
|---|---|---|---|
| 1 | 비교 표현 정규식에 맞고, 대상 개념이 정확히 2개로 분리된다 | `iterative` | 정규식 예: `(.+?)(와\|과\|랑\|하고\|vs\.?)\s*(.+?)(의)?\s*(차이\|비교\|장단점)` |
| 2 | `glossary.resolve().route` 가 `alias_exact` 또는 `semantic` | `single_lookup` | 용어사전이 CS 개념으로 매칭했다 |
| 3 | `route == "skip"` (한글 없음, 영문 질의) | `single_lookup` | 영문 질의는 FTS가 바로 작동한다 |
| 4 | `route == "abstain"` | **LLM 라우터**로 판정 (`no_retrieval` 또는 `single_lookup`) | 아래 주의 참고 |

> ⚠️ **`abstain` 만으로 범위 밖이라고 단정하지 않는다.** `config.py` 주석에 기록된 대로 `데드락…`(0.313)처럼 턱걸이로 기각되는 **본문 질의**가 있다. `abstain` 은 "용어사전이 확신하지 못했다"는 뜻일 뿐이다. 이 경우에만 LLM 라우터를 호출하므로, 대부분의 질문은 LLM 호출 없이 라우팅된다.

### 4.3 수준 분기와 전략 분기는 직교한다

| | `no_retrieval` | `single_lookup` | `iterative` |
|---|---|---|---|
| **beginner** (top_k=4) | 범위 밖 안내 | 검색 1회, k=4 | 개념별 k=2 × 2 |
| **intermediate** (top_k=6) | 범위 밖 안내 | 검색 1회, k=6 | 개념별 k=3 × 2 |
| **advanced** (top_k=8) | 범위 밖 안내 | 검색 1회, k=8 | 개념별 k=4 × 2 |

`iterative` 의 브랜치별 k는 `max(2, retrieval_top_k // 2)` 다. 병합 후 컨텍스트 크기가 `single_lookup` 과 같아지므로 생성 토큰 비용이 늘지 않는다.

---

## 5. State · 노드 · 라우터 명세

### 5.1 State 추가 필드

```python
from typing import Annotated

def reduce_unique_hits(left: list[dict] | None, right: list[dict] | None) -> list[dict]:
    """chunk id 기준 첫 등장 순서를 유지하며 병합 (LAR_01 reduce_unique_documents 대응)."""
    merged, seen = [], set()
    for h in (left or []) + (right or []):
        if h["id"] not in seen:
            seen.add(h["id"])
            merged.append(h)
    return merged

class TutorGraphState(TypedDict, total=False):
    # ... 기존 필드 유지 ...
    adaptive_strategy: Literal["no_retrieval", "single_lookup", "iterative"]
    route_reason: str                 # 규칙 번호 또는 LLM 근거 1문장
    comparison_targets: list[str]     # iterative 전용: [개념 A, 개념 B]
    comparison_summary: str           # synthesize_comparison 산출 (개념별 출처 정렬표)
    quality_scores: dict              # relevance / completeness / consistency / overall
    adaptive_retry_count: int
```

> **주의**: 기존 `retrieved_hits` 는 덮어쓰기 필드다. `iterative` 서브그래프의 **내부 상태에만** `Annotated[list[dict], reduce_unique_hits]` 를 쓰고, 메인 그래프로는 래퍼 노드가 결과를 매핑한다 (LAR_01의 `iterative_node` 래퍼 패턴). 메인 상태에 리듀서를 걸면 `rewrite_query` 재검색 때 이전 hit가 남는다.

### 5.2 노드

| 노드 | 입력 | 출력 | 실패 처리 |
|---|---|---|---|
| `analyze_query` | `question`, `subject`, `adaptive_retry_count`, `quality_scores` | `adaptive_strategy`, `route_reason`, `comparison_targets` | LLM 라우터 JSON 파싱 실패 시 `single_lookup` (가장 안전한 기본값) |
| `no_retrieval` | `question`, `system_message` | `answer`, `retrieved_hits=[]`, `sources=[]` | 없음 |
| `comparison_subgraph` (래퍼) | `comparison_targets`, `subject`, `retrieval_top_k` | `retrieved_hits` (병합), `comparison_summary`, `sources`, `max_sim` | 한쪽 브랜치가 0건이면 그 사실을 `comparison_summary` 에 적고 계속 진행 |
| `concept_*_branch` | 개념 문자열 | `hits` (리듀서 누적) | `RetryPolicy(max_attempts=3, initial_interval=0.5)` |
| `synthesize_comparison` | 병합 hits | 개념 → 상위 출처 제목 정렬표 | — |
| `final_quality` | `question`, 컨텍스트, `answer` | `quality_scores`, `Command(goto=END \| "analyze_query")` | 평가 JSON 파싱 실패 시 재시도하지 않고 END (평가기 장애로 루프를 돌리지 않는다) |

`synthesize_comparison` 은 LAR_01 `synthesize_pairing` 에 해당한다. 노트북은 대표 조합의 예산을 계산해 근거로 넘겼다. 튜터에서는 **"개념 A 근거 [1][2] / 개념 B 근거 [3][4]"** 정렬표를 만들어 생성 프롬프트에 넘긴다. 중급 트랙 프롬프트의 "비교표" 지시와 출처 번호 표기가 이 정렬표를 근거로 맞물린다.

### 5.3 라우터

```python
def route_adaptive_strategy(state) -> Literal["no_retrieval", "single_lookup", "iterative"]:
    return state.get("adaptive_strategy", "single_lookup")
```

`single_lookup` 은 기존 `retrieve_docs` 로 연결된다. 그 뒤의 `route_retrieval_quality` → `rewrite_query` / `fallback_notice` 는 바꾸지 않는다.

### 5.4 품질 루프: 노트북과 다른 점 (전략 승격)

LAR_01의 `final_node` 는 품질이 미달하면 `analysis` 로 돌아가 **라우터를 다시 실행**한다. LLM 라우터는 비결정적이라 다른 전략이 나올 수 있지만, 이 설계의 라우터는 **규칙 우선**이다. 같은 입력이면 같은 전략이 나오므로 그대로 옮기면 똑같은 실행을 반복하게 된다. 그래서 재시도 때는 `quality_scores` 를 보고 **전략을 한 단계 올린다**.

| 이전 전략 | 재시도 시 | 근거 |
|---|---|---|
| `no_retrieval` | `single_lookup` | 범위 밖으로 오판했을 가능성 |
| `single_lookup` | `single_lookup` + 기존 `node_rewrite_query` 적용 | 같은 쿼리로 다시 검색하는 낭비를 피한다 |
| `iterative` | `iterative`, 브랜치 k를 2배로 | 비교 근거 부족 |

`MAX_RETRY = 2` 와 임계값 `overall >= 0.70` 은 LAR_01 값을 그대로 쓴다. 단 튜터 골든셋으로 분포를 재보고 다시 정한다 (§7).

---

## 6. 프롬프트 · LLM 호출 설계

`core/llm.py` 는 OpenAI 호환 `client.messages.create(...)` 만 제공하고 구조화 출력(`with_structured_output`)은 없다. 그래서 JSON만 출력하도록 지시하고, 파서는 실패 시 안전 기본값으로 떨어진다.

| 프롬프트 | 출력 JSON | 파싱 실패 기본값 | `max_tokens` |
|---|---|---|---|
| `ADAPTIVE_ROUTER_PROMPT` (`abstain` 질문만) | `{"strategy": "no_retrieval\|single_lookup", "reason": "..."}` | `single_lookup` | 120 |
| `QUALITY_EVAL_PROMPT` | `{"relevance": 0~1, "completeness": 0~1, "consistency": 0~1, "overall_score": 0~1, "explanation": "..."}` | 재시도 없이 END | 200 |

```python
_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S)

def _parse_json(text: str) -> dict | None:
    m = _FENCE.search(text) or re.search(r"(\{.*\})", text, re.S)
    try:
        return json.loads(m.group(1)) if m else None
    except json.JSONDecodeError:
        return None
```

이 파서는 Self-RAG와 CRAG 설계에서도 공용으로 쓴다. 구현 시 `services/tutor/llm_json.py` 하나로 뺀다.

---

## 7. 비용 · 지연 추정 및 IR 벤치마크

### 7.1 질문당 호출 수 (intermediate, top_k=6 기준)

| 전략 | `hybrid.search` | LLM 호출 | 현재 대비 |
|---|---|---|---|
| 현재 (전 질문 공통) | 1회 (원문+확장 = 내부 2다리) | 생성 1 | 기준 |
| `no_retrieval` | **0회** | 응답 1 (+ `abstain` 이면 라우터 1) | 검색 비용 −100% |
| `single_lookup` | 1회 | 생성 1 + 품질평가 1 | LLM +1 |
| `iterative` | 2회 **병렬** (지연은 1회분) | 생성 1 + 품질평가 1 | 검색 +1, LLM +1 |
| 재시도 최악 (`MAX_RETRY=2`) | 위 × 3 | 위 × 3 | — |

품질 평가 1회(200토큰)가 모든 검색 경로에 붙는 것이 가장 큰 고정 비용이다. 무료 티어(`free_max_tokens=600`)에서는 `final_quality` 를 끄는 설정 플래그(`adaptive_quality_loop: bool`)를 둔다.

### 7.2 IR 벤치마크 계획 (LAR_01 §5 대응)

`eval/retrieval_eval.py` 는 지금 `baseline` 과 `expanded` 두 조건을 비교한다. 여기에 **전략 열**을 더한다.

| 측정 | 대상 | 지표 |
|---|---|---|
| 라우팅 정확도 | 골든셋 30건 (T1·T2 → single, T3 비교 5건 → iterative, T4 → no_retrieval) | 혼동 행렬, 정확도 |
| 비교 질문 양쪽 커버율 | T3 비교 5건 | `expect_source` 2개가 **모두** 상위 k에 드는 비율: `single_lookup` 과 `iterative` 비교 |
| 기존 지표 유지 | `glossary_queries.json` 56건 | Recall@5가 현재 값보다 떨어지지 않을 것 |

**도입 판정**: 양쪽 커버율이 `iterative` 에서 확실히 오르지 않으면 `iterative` 분기는 넣지 않는다. 그 경우 `no_retrieval` 만 도입한다.

---

## 8. 테스트 · 검증 계획

기존 `tests/test_langgraph_tutor.py` 처럼 **langgraph 없이도 노드와 라우터를 단독으로 테스트**할 수 있게 한다.

1. `analyze_query` 규칙: `TCP와 UDP의 차이는?` 는 `iterative` 이고 `comparison_targets == ["TCP", "UDP"]` 다. `퀵정렬의 최악 시간복잡도와 그 이유는?` 는 `single_lookup` 이다 (비교 정규식 오탐 방지: "~와 그 이유").
2. `abstain` 경로: glossary를 fake로 바꿔 `route="abstain"` 을 반환하게 하고, fake LLM 라우터의 응답이 반영되는지, JSON이 깨졌을 때 `single_lookup` 으로 떨어지는지 확인한다.
3. `reduce_unique_hits`: 중복 id는 첫 등장 하나만 남고 순서가 유지된다.
4. 전략 승격: `quality_scores.overall=0.5`, `adaptive_retry_count=0`, 이전 전략 `single_lookup` 이면 `rewrite_query` 를 적용한다.
5. 통합 (`pytest.importorskip("langgraph")`): `services.retrieval.hybrid.search` 를 monkeypatch로 바꿔 개념별로 다른 hit를 돌려주게 한다. `build_tutor_graph(db=object(), use_llm=False)` 로 비교 질문을 실행해 두 개념의 hit가 모두 병합되는지 확인한다.

---

## 9. 범위 밖과 위험

- **범위 밖**: LAR_01의 Langfuse Prompt Registry 연동(`lar01-query-router`)과 Supervisor 패턴(메뉴·와인 전문 에이전트)은 옮기지 않는다. 튜터 프롬프트는 지금처럼 코드에 둔다.
- **위험 1. 비교 정규식 오탐**: `퀵정렬과 병합정렬의 트레이드오프` 는 비교가 맞지만, `프로세스와 관련된 시스템 콜` 은 비교가 아니다. "차이·비교·장단점·트레이드오프·vs" 키워드가 **함께** 있어야만 `iterative` 로 보낸다.
- **위험 2. 3개 이상 비교**: `해시 충돌 해결 방법들`처럼 대상 수가 정해지지 않은 질문은 정적 Fan-out에 맞지 않는다. 대상 수가 바뀌는 경우는 `Send` 동적 Fan-out이 필요하다. [Corrective RAG 설계](LangGraph_Corrective_RAG_설계.md)의 `Send` 패턴을 참고한다.
- **위험 3. 품질 평가 비용**: §7.1의 플래그로 티어별로 끌 수 있게 한다.
