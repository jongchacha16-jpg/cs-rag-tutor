# CS RAG 튜터: Self-RAG 적용 설계 — 3단계 자기 반성 게이트와 LLM-as-Judge 평가

> **상태 (2026-12-06 정정)**: 이전 머리말은 *"설계 문서 (미구현). 코드 변경은 아직 없다"* 였다.
> **§2·§5·§7 은 구현됐다** — `backend/services/agent/evaluator.py` 의 결정론적
> `THRESHOLDS`(faithfulness ≥0.85 · answer_relevance ≥0.80 · total ≥42/60), 6축 60점
> 리포트, `judge_error` 격리. 비-HITL 에서는 기본 OFF 다(지연 −21%·비용 −18%,
> [`평가_2026-11-27.md`](./평가_2026-11-27.md) §11), HITL 에서는 강제 ON.
>
> **§6 Durable Execution · Time Travel 은 미도입이다.** 본문의 *"backend에는 지금
> checkpointer가 없고"* 는 더 이상 맞지 않다 — `hitl.py::get_checkpointer()` 가
> `InMemorySaver` 를 기본으로 제공하고 `interrupt()` / `Command(resume=...)` 가 돈다.
> 그러나 **Time Travel 절차는 코드에 없다**(`get_state_history` 가 어디에도 없다),
> **`PostgresSaver` 는 슬롯뿐**이다 — `langgraph-checkpoint-postgres` 가 미설치라
> 그 분기는 `ImportError` 로 떨어진다. `SqliteSaver` 는 쓰지 않았다.
> **출처 아키텍처**: LLM_04 `05_Agent/LAR_02_Self_RAG.ipynb` (§2 JudgeOutput, §3 그래프, §4 Time Travel, §5 release_gate)
> **원 논문**: Asai et al., *Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection* (ICLR 2024)
> **관련 문서**: [RAG 검색분석 및 LangGraph 설계](RAG_검색분석_및_LangGraph_설계.md) · [Adaptive RAG 설계](LangGraph_Adaptive_RAG_설계.md) · [Corrective RAG 설계](LangGraph_Corrective_RAG_설계.md)

---

## 1. 개요

Self-RAG는 검색과 생성 사이, 그리고 생성 뒤에 **세 개의 검증 게이트**를 둔다.

| 게이트 | 무엇을 검증하나 | 지표 | 임계값 (LAR_02) |
|---|---|---|---|
| ① 관련성 | 검색된 청크가 질문에 답할 근거인가 | `context_precision` | ≥ 0.70 |
| ② 환각 | 생성된 답변의 주장이 모두 청크에 근거하는가 | `faithfulness` | ≥ 0.85 |
| ③ 유용성 | 답변이 질문을 실제로 해결하는가 | `answer_relevance` | ≥ 0.80 |

핵심 원칙은 LAR_02 §2에서 가져온다. **LLM은 근거(`reasoning`)와 연속 점수(`score`)만 내고, PASS/FAIL은 코드의 `THRESHOLDS` 가 결정적으로 판정한다.** 심사관이 실패하면 점수로 뭉개지 않고 `judge_error` 로 따로 기록한다.

---

## 2. 도입 근거

| 한계 (기존 문서 §1.2) | 실측 근거 | Self-RAG의 대응 |
|---|---|---|
| **2. "자신 있게 틀린" 문서 미차단** | 본문 질의인데 오답 문서가 `max_sim 0.362~0.595` 로 0.25 게이트를 통과한다. `config.py` 주석: "유사도는 정답 여부를 모른다" | 게이트 ① 관련성. 청크마다 LLM이 질문 대비 근거성을 채점한다 |
| **검증 없는 생성** (신규) | `chain.py` 는 생성한 토큰을 그대로 스트리밍하고 사후 검증을 하지 않는다 | 게이트 ② 환각, 게이트 ③ 유용성. 실패하면 `flagged_issues` 를 반영해 재생성한다 |
| **평가 하네스의 표면 일치 채점** (신규) | `eval/run_eval.py` 의 `covered()` 는 `any_of` 키워드 포함 여부로 채점한다. `O(n^2)` 정규화로 거짓 음성은 줄였지만, 키워드가 맞고 주장이 틀린 답(**거짓 양성**)은 잡지 못한다 | LAR_02 §1·§5: LLM-as-Judge 지표, 대조군, 반복 채점, `release_gate()` (§7) |

> LAR_02 §1의 실측: 가격·재료를 뒤집은 환각 답변이 BLEU·ROUGE-L·편집거리 **모두**에서 바꿔 말한 정답보다 높은 점수를 받았다. `covered()` 도 같은 종류의 표면 지표다. 예를 들어 `퀵정렬의 최악 시간복잡도는 O(n log n)이며 피벗이 불균형할 때 O(n^2)는 평균이다` 처럼 사실이 틀린 답도 키워드 세 그룹을 모두 충족할 수 있다.

---

## 3. 노트북 패턴 → cs-rag-tutor 대응표

| LAR_02 구성 요소 | 노트북 구현 | cs-rag-tutor 대응 |
|---|---|---|
| 심사관 스키마 | `JudgeOutput(reasoning, score, flagged_issues)`. `reasoning` 을 `score` 보다 먼저 선언 | 같은 필드 순서의 JSON 지시. `core.llm.client.messages.create` 응답을 파싱한다 |
| 코드 임계치 | `THRESHOLDS`, `MetricEvaluation.verdict` (`ok` 아니면 `ERROR`) | `services/tutor/judge.py` 의 `THRESHOLDS`, `MetricEvaluation` 으로 그대로 옮긴다 |
| 오류 격리 | `parse_judge_output` / `evaluate_metric`: 파싱 실패와 호출 실패를 `status="judge_error"` 로 | 같다. `judge_errors: list[str]` 를 상태에 누적한다 |
| `Send` 병렬 관련성 채점 | `distribute_docs_for_grading` → `grade_single_doc` × N → `collect_graded_docs` | `distribute_hits_for_grading` → `grade_single_hit` × top_k → `collect_graded_hits` |
| 리듀서 초기화 | `graded_docs: Annotated[list, operator.add]` + `Overwrite([])` | `graded_hits` 에 같은 방식. `rewrite_query` 재검색 루프에서 누적을 막는다 |
| 원본 질문과 검색 쿼리 분리 | `question` 은 불변, `search_query` 만 재작성 | **이미 분리돼 있다**: `question` / `active_query` (`node_rewrite_query` 는 `active_query` 만 바꾼다) |
| 생성 후 게이트 | `generate` → `check_hallucination` → `check_usefulness` → `regenerate` / `abstain_unverified` | 같은 구조. 기존 `make_generate_node` 를 재사용하고 재생성 프롬프트만 추가한다 |
| 관련 문서 없음 | `not_relevant` (재작성 한도 후) | 기존 `fallback_notice` 경로와 통합한다 (§5.3) |
| 영속 체크포인터 | `SqliteSaver` | **현재 없음.** 도입하면 Postgres checkpointer (§6) |
| Time Travel | `get_state_history` + `update_state(..., as_node=...)` 로 retrieve 직전 포크 | 디버깅 절차로만 문서화한다 (§6) |
| 배포 게이트 | 대조군 A/B/C × `N_REPEATS=3`, 과반수 `release_gate()`, 양방향 위치 편향, `read_back_scores()` | `eval/judge_eval.py` 신규 (§7) |

---

## 4. 그래프 설계

`setup_*` 이후 구간만 바뀐다. 7단계 진단 구간은 그대로 둔다.

```mermaid
flowchart TD
    SB["setup_* (기존)<br/>top_k · System Msg"] --> RET["retrieve_docs<br/>hybrid.search(active_query)"]
    RET -.->|"Send hit_1..k"| GW["grade_single_hit<br/>원본 question 기준 context_precision"]
    RET -->|"hit 0건"| CG
    GW --> CG["collect_graded_hits<br/>PASS만 유지 · Overwrite 초기화"]
    CG -->|"관련 hit >= 1"| GEN["generate_answer (기존)"]
    CG -.->|"없음 & rewrite_attempts < 1"| RW["rewrite_query (기존)<br/>active_query만 재작성"]
    RW --> RET
    CG -->|"없음 & 한도 도달"| FB["fallback_notice (기존)"] --> GEN0["generate_answer<br/>일반 지식 + 공지"]
    GEN --> H{"check_hallucination<br/>faithfulness >= 0.85"}
    H -->|"PASS"| U{"check_usefulness<br/>answer_relevance >= 0.80"}
    H -.->|"FAIL/ERROR & 생성 < 2"| REG["regenerate<br/>flagged_issues 반영"]
    H -->|"FAIL/ERROR & 한도"| AB["abstain_unverified<br/>미검증 답변 보류"]
    U -->|"PASS"| E(("END"))
    U -.->|"FAIL/ERROR & 생성 < 2"| REG
    U -->|"FAIL/ERROR & 한도"| WN["attach_unverified_notice<br/>답변 + 경고 공지"]
    REG --> H
    GEN0 --> E
    AB --> E
    WN --> E
```

**LAR_02와 다른 점 하나**: 노트북은 유용성 실패와 환각 실패를 모두 `abstain_unverified` 로 보낸다. 튜터에서는 두 경우를 나눈다 (§5.4).

---

## 5. State · 노드 · 라우터 명세

### 5.1 State 추가 필드

```python
class GradeHitWorkerInput(TypedDict):
    """독립 Worker 스키마: 메인 상태와 분리해 hit 하나와 원본 질문만 넘긴다."""
    question: str
    hit: dict

class TutorGraphState(TypedDict, total=False):
    # ... 기존 필드 유지 ...
    graded_hits: Annotated[list[dict], operator.add]   # Send worker 누적
    relevance_score: float | None        # PASS hit 평균 (judge_error 제외)
    answer_draft: str                    # 검증 전 답변 (검증 통과 시 answer로 승격)
    num_generations: int
    is_grounded: bool
    is_useful: bool
    faithfulness_score: float | None
    usefulness_score: float | None
    faithfulness_status: Literal["ok", "judge_error", "not_evaluated"]
    usefulness_status: Literal["ok", "judge_error", "not_evaluated"]
    flagged_issues: list[str]
    judge_errors: list[str]
    abstained: bool
    unverified_notice: str | None
```

### 5.2 노드

| 노드 | LAR_02 원본 | 입력 → 출력 |
|---|---|---|
| `distribute_hits_for_grading` | `distribute_docs_for_grading` | `retrieved_hits` → `list[Send("grade_single_hit", {question, hit})]`. 0건이면 `"collect_graded_hits"` |
| `grade_single_hit` | `grade_single_doc` | `{question, hit}` → `{"graded_hits": [{hit, score, verdict, status, reasoning}]}` |
| `collect_graded_hits` | `collect_graded_docs` | `verdict == "PASS"` 인 hit만 `retrieved_hits` 로 남긴다. `sources` 를 다시 번호 매긴다. `graded_hits: Overwrite([])` |
| `generate_answer` | `generate` | 기존 노드. 결과를 `answer_draft` 에 쓰고 `num_generations += 1` |
| `check_hallucination` | `check_hallucination` | 남은 hit 컨텍스트 + `answer_draft` → `is_grounded`, `faithfulness_*`, `flagged_issues` |
| `check_usefulness` | `check_usefulness` | `question` + `answer_draft` → `is_useful`, `usefulness_*`, `flagged_issues` |
| `regenerate` | `regenerate` | `flagged_issues` 를 "[이전 답변에서 지적된 결함]" 블록으로 넣어 다시 생성. 확실하지 않은 항목은 "자료에서 확인되지 않음"으로 쓰게 한다 (BASE_RAG_RULES 1번과 같은 표현) |
| `abstain_unverified` | `abstain_unverified` | 보류 응답, `abstained=True` |
| `attach_unverified_notice` | (신규) | `answer = answer_draft`, `unverified_notice="자동 검증에서 질문 해결도가 기준에 못 미쳤습니다. …"` |

### 5.3 라우터

```python
MAX_GENERATIONS = 2

def route_relevance(state) -> Literal["generate", "rewrite_query", "fallback_notice"]:
    if state.get("retrieved_hits"):           # collect 이후: PASS hit만 남아 있다
        return "generate"
    if state.get("rewrite_attempts", 0) < 1:
        return "rewrite_query"
    return "fallback_notice"

def route_hallucination(state) -> Literal["check_usefulness", "regenerate", "abstain_unverified"]:
    if state.get("is_grounded"):
        return "check_usefulness"
    return "regenerate" if state["num_generations"] < MAX_GENERATIONS else "abstain_unverified"

def route_usefulness(state) -> Literal["end", "regenerate", "attach_unverified_notice"]:
    if state.get("is_useful"):
        return "end"
    return "regenerate" if state["num_generations"] < MAX_GENERATIONS else "attach_unverified_notice"
```

`route_relevance` 는 기존 `route_retrieval_quality` 를 대체한다. `max_sim` 스칼라 대신 **채점을 통과한 hit의 존재 여부**로 판정한다. 재작성 한도는 기존 값(1회)을 유지한다. LAR_02의 `MAX_QUERY_REWRITES=2` 는 쓰지 않는다. 검색 1회가 원문과 확장 질의 두 다리를 이미 쓰기 때문이다.

### 5.4 튜터 UX 결정: 보류할 것인가, 경고할 것인가

| 실패 유형 | LAR_02 | 이 설계 | 근거 |
|---|---|---|---|
| 환각 (`faithfulness` FAIL/ERROR, 한도 도달) | 보류 | **보류** | 학습자에게 틀린 개념을 심는 것이 튜터에서 가장 비싼 실패다 |
| 유용성 (`answer_relevance` FAIL/ERROR, 한도 도달) | 보류 | **답변 + 경고 공지** | 사실은 맞지만 질문을 비껴간 답은 학습에 여전히 쓸모가 있다. 기존 `low_similarity_notice` 와 같은 공지 방식이다 |

보류 응답에는 검색된 출처 목록(`sources`)을 함께 돌려줘서 학습자가 원문을 직접 볼 수 있게 한다.

### 5.5 스트리밍과의 충돌 (구현 전 결정 필요)

운영 경로인 `services/tutor/chain.py::_stream_answer` 는 `aclient.messages.stream` 의 토큰을 **즉시** SSE `token` 이벤트로 내보낸다. 게이트 ②와 ③은 **완성된 답변**이 있어야 판정할 수 있으므로 그대로는 붙일 수 없다.

| 선택지 | 방식 | 대가 |
|---|---|---|
| A. 버퍼링 | 그래프 경로에서는 스트리밍하지 않고 검증 통과 후 한 번에 보낸다. 대기 중에는 `notice: "답변 검증 중"` | 첫 토큰까지의 지연이 생성 + 심사 2회만큼 늘어난다 |
| B. 스트리밍 후 사후 판정 | 지금처럼 스트리밍하고, 끝난 뒤 `verdict` 이벤트로 경고나 철회 표시를 보낸다 | 철회되기 전까지 환각 문장이 화면에 보인다 |
| C. 티어 분리 | `paid` 는 A, `free` 는 게이트 ①만 적용 | 티어별 품질 차이 |

**권고: A로 시작한다.** 지금의 LangGraph 튜터(`build_tutor_graph`)는 아직 `routers/rag.py` 에 연결되지 않은 비스트리밍 경로이므로, 우선 그 경로에 적용하고 지연을 Langfuse로 측정한 뒤 C를 검토한다.

---

## 6. Durable Execution · Time Travel (선택 도입)

backend에는 지금 checkpointer가 없고, 대화 이력은 `ChatTurn` 테이블이 관리한다. Self-RAG 루프가 들어오면 "왜 이 답이 보류됐는가"를 재현할 수단이 필요하다.

1. **checkpointer**: 운영 DB가 Postgres이므로 `langgraph-checkpoint-postgres` 의 `PostgresSaver` 를 쓴다. 로컬 디버깅에서는 LAR_02처럼 `SqliteSaver` 를 임시 경로에 둔다.
2. **`thread_id`**: `f"{user_id}:{subject}:{uuid}"`. 기존 Langfuse `session_id`(`f"{user_id}:{subject}"`)와 앞부분을 맞춰 트레이스와 체크포인트를 대조할 수 있게 한다.
3. **Time Travel 절차** (LAR_02 §4):
   - `graph.get_state_history(config)` 에서 `snapshot.next == ("retrieve_docs",)` 인 체크포인트를 찾는다.
   - `graph.update_state(snapshot.config, {"active_query": "<수정 쿼리>"}, as_node=history[idx + 1].next[0])` 로 포크한다.
   - `graph.invoke(None, fork_config)` 로 그 지점부터 다시 실행한다. 원본 이력은 그대로 남는다.

---

## 7. LLM-as-Judge 평가 하네스 (LAR_02 §5 대응)

`eval/run_eval.py` 의 `covered()` 는 그대로 둔다. 빠르고 결정적인 1차 지표다. 그 위에 `eval/judge_eval.py` 를 더한다.

| 구성 | 내용 |
|---|---|
| 대조군 | **A**: 실제 튜터 답변. **B**: A의 복잡도·조건을 뒤집은 환각 답변 (예: `O(n^2)` ↔ `O(n log n)`, 데드락 4조건 중 하나 교체). **C**: 다른 과목 개념으로 답한 동문서답 |
| 반복 채점 | `N_REPEATS = 3`. 추론 계열 심사관은 `seed` 를 줘도 완전 결정론이 아니다 |
| `release_gate()` | 회차마다 `faithfulness` 와 `answer_relevance` 가 모두 PASS인지 보고, PASS 회차가 과반수(`> n/2`)일 때만 PASS, 아니면 BLOCK |
| 수용 기준 | 골든셋 30건 전체에서 A는 PASS, B와 C는 **전부** BLOCK |
| 위치 편향 | 쌍 비교를 (A, B)와 (B, A) 순서로 둘 다 채점해 `\|p_fwd − (1 − p_rev)\|` 를 기록한다 |
| Langfuse 기록 | `obs.client()` 로 클라이언트를 얻어 지표별로 `create_score()` 를 남기고, 실행이 끝나면 서버에서 다시 읽어 1:1 대조한다. `requirements.txt` 가 `langfuse==5.2.0` 이므로 v5 API `api.scores.get_many()` 를 쓴다 |

심사관 모델은 `settings.judge_model` 을 새로 두고 생성 모델(`settings.llm_model`)과 분리할 수 있게 한다. 같은 모델이 자기 답을 채점하는 자기 선호 편향을 줄이기 위해서다.

---

## 8. 비용 · 지연 추정 (intermediate, top_k=6 기준)

| 경로 | LLM 호출 | 비고 |
|---|---|---|
| 현재 | 생성 1 | 기준 |
| Self-RAG 정상 통과 | 관련성 6 (병렬) + 생성 1 + 환각 1 + 유용성 1 = **9** | 관련성 채점은 `Send` 병렬이라 지연은 1회분 |
| 재생성 1회 | + 생성 1 + 환각 1 + 유용성 1 = **12** | 최악 경로 |
| 관련 hit 0건 → 재작성 | 관련성 6 × 2 + 생성 1 = **13** | 생성 후 게이트는 건너뛴다 (fallback 경로) |

심사 호출은 각각 `max_tokens=200` 으로 제한한다. 그래도 호출 수 기준 **9~13배**이므로, 무료 티어 적용 여부는 §5.5 선택지 C와 함께 정한다.

---

## 9. 테스트 · 검증 계획

1. `parse_judge_output`: 정상 JSON, 코드펜스로 감싼 JSON, 범위 밖 점수(1.3), 깨진 JSON 네 경우. 뒤의 둘은 `status="judge_error"`, `verdict="ERROR"` 여야 한다 (LAR_02 §6 결함 주입 2).
2. `MetricEvaluation.verdict`: 임계값 경계값(0.85 정확히)은 PASS다.
3. `collect_graded_hits`: PASS만 남는지, `graded_hits` 가 `Overwrite([])` 인지 확인한다. 재검색 루프에서 이전 채점이 새지 않는지도 본다 (결함 주입 3).
4. 라우터 3종: `num_generations` 경계값과 `attach_unverified_notice` 분기를 확인한다.
5. 통합 (`pytest.importorskip("langgraph")`): fake 심사관을 주입해 환각 FAIL → 재생성 → PASS 경로와, 두 번 다 FAIL → 보류 경로를 실행한다.
6. 평가 하네스: 대조군 B와 C가 BLOCK되지 않으면 `judge_eval.py` 가 종료 코드 1로 실패한다.

---

## 10. 범위 밖과 위험

- **범위 밖**: LAR_02의 Langfuse Prompt Registry 루브릭 버전 관리(`RUBRIC_VERSION`)는 2차로 미룬다. 우선 `judge.py` 에 상수로 둔다.
- **위험 1. 영문 코퍼스와 한국어 답변**: 청크는 영문 위키백과이고 답변은 한국어다. 심사관은 교차 언어로 대조해야 한다. 역어 병기 규칙(BASE_RAG_RULES 3번)으로 용어는 대응되지만, 대조군 B로 교차 언어 환각 탐지율을 먼저 측정한다.
- **위험 2. 일반 지식 허용 규칙과의 충돌**: BASE_RAG_RULES 1번은 "자료에 없는 내용은 일반 지식임을 명시"하도록 허용한다. 심사관 프롬프트에 **"일반 지식으로 명시된 문장은 faithfulness 판정에서 제외한다"**는 규칙을 넣지 않으면, 정상 답변이 환각으로 판정된다.
- **위험 3. 비용**: §8. 게이트 ①만 먼저 도입해도 §2의 한계 2는 해결된다. 이 경우 [Corrective RAG 설계](LangGraph_Corrective_RAG_설계.md)의 3단계 등급이 더 나은 대안일 수 있다 (비교는 그 문서 §9).
