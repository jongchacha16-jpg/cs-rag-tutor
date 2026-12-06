# CS RAG 튜터: RAG 문서검색 심층 분석 & LangGraph 수준별 튜터링 아키텍처 설계

이 문서는 **최신 코드베이스(2026-11-20 기준)**를 바탕으로 `cs-rag-tutor`의 **RAG 문서검색 아키텍처의 강점과 한계**를 정밀 분석하고, 이를 **LangGraph 기반의 7단계 학습자 진단 + 수준별 조건부 엣지 + 맞춤형 System Message 파이프라인**으로 고도화하는 설계와 구현을 정리합니다.

---

## 1. 현재 프로젝트의 RAG 문서검색 아키텍처 심층 분석

현재 프로젝트의 검색 파이프라인은 단순한 "질문 → 벡터 검색 Top-K" 수준을 넘어, **실측 데이터(질의 85건, 골든셋 30건)**를 바탕으로 4개의 계층으로 고도화되어 있습니다.

### 1.1 검색 파이프라인 4계층 구조

```mermaid
flowchart LR
    Q["한국어/영어 사용자 질문"] --> G["1. 한→영 용어사전 브릿지<br/>(services/glossary/lookup.py)"]
    G -->|"경로 A: 별칭 정확일치 (0.2ms)<br/>경로 B: 개념카드 의미 Top-3 (τ=0.35)<br/>경로 A': 부분일치 병합"| EXP{"확장 질의 생성?"}
    EXP -->|"Yes (본문 질의)"| L1["원문 질의 다리<br/>VEC(12) + FTS(12) → 선 RRF"]
    EXP -->|"Yes"| L2["확장 질의 다리<br/>VEC(12) + FTS(12) → 선 RRF"]
    EXP -->|"No (범위 밖 / 영문)"| L1
    L1 --> RRF["2. 계층적 RRF 최종 융합<br/>(services/retrieval/hybrid.py)"]
    L2 --> RRF
    RRF --> GATE{"3. 유사도 환각 게이트<br/>max_sim >= 0.25?"}
    GATE -->|"통과"| CTX["4. 상위 6개 청크 컨텍스트 조립<br/>(services/tutor/chain.py)"]
    GATE -->|"미달"| WARN["유사도 미달 공지 부착<br/>(일반 지식 위주 답변)"] --> CTX
```

#### ① 시드 기반 정밀 코퍼스 구축 ([concepts.py](../../backend/services/glossary/concepts.py), [wiki_crawler.py](../../backend/services/indexing/wiki_crawler.py), [loader.py](../../backend/services/indexing/loader.py))
* **초기 문제 해결**: 위키백과 카테고리 자동 순회(`depth=2`)는 `Stack`, `Queue`, `Binary search tree`, `Heapsort`에 도달하지 못하고, 금융·예술·인물 문서가 유입되는 **주제 오염**과 알파벳 편향을 일으켰습니다.
* **현재 설계**: 6개 CS 과목의 **206개 핵심 교과 개념 시드 목록(`CONCEPTS`)**을 직접 크롤링하여 **206문서 / 3,310청크**(문서당 평균 16.1청크)를 구축했고, 평가셋 커버리지를 **4/44 → 44/44(100%)**로 끌어올렸습니다.
* **청킹 전략**: `== Section ==` 정규식 경계 분할 + 최대 3,200자 상한 + `section_path` 메타 보존 + 200자 미만 및 참고문헌 섹션 제거.

#### ② 한→영 교차 언어 용어사전 브릿지 ([lookup.py](../../backend/services/glossary/lookup.py), [models.py](../../backend/db/models.py#L48-L74))
* **핵심 난제**: 코퍼스가 영문 위키백과이므로, 순수 한국어 질의는 `text-embedding-3-small(1024차원)`에서 유사도가 `0.27~0.35`로 떨어지고 Postgres FTS(어휘 검색)는 0건이 되는 문제가 있었습니다.
* **해결책**: 200개 한국어 개념카드(`제목 + 별칭 + 도입부`) 테이블(`concepts`)과 1,200개 정규화 표기(괄호 기본명 포함, 라틴·모호 기본명 필터링)를 사전 구축했습니다.
  * **경로 A(정확일치)**: 짧은 용어 질의(`큐`, `스레드` 등)를 0.2ms, 임베딩 비용 0으로 영문 정규 제목 변환.
  * **경로 B(의미 유사도 Top-3 + 기각 게이트 `τ=0.35`)**: 서술형 질의에 대해 상위 3개 영문 용어를 추출하되 `0.35` 미만인 범위 밖 질의는 **10/10 기각**하여 질의 오염을 차단.
  * **경로 A'(부분일치 병합)**: 우선권을 주지 않고 후보에만 병합하여 오답 가로채기 방지.

#### ③ 라틴 OR-FTS + 2단계 계층적 RRF 하이브리드 검색 ([hybrid.py](../../backend/services/retrieval/hybrid.py))
* **FTS 복구 (`fts_query`, [L30-L46](../../backend/services/retrieval/hybrid.py#L30-L46))**: 기존 `plainto_tsquery`가 모든 단어(한국어·불용어 포함)를 AND로 묶어 0건이 되던 결함을 고쳐, 라틴 용어만 최대 12개 추출해 `to_tsquery('english', 't1 | t2')`로 OR 검색합니다 (어휘 다리 41/45건 복구).
* **계층적 RRF ([L86-L97](../../backend/services/retrieval/hybrid.py#L86-L97))**: 원문 질의(벡터+FTS)와 확장 질의(벡터+FTS)를 4다리 일괄 RRF 하면 확장 질의가 투표권 2배를 차지해 서술형 정답을 밀어내는 현상이 발생합니다. **질의별로 먼저 RRF 선융합 후 두 결과를 동등하게 최종 RRF 융합**함으로써 **Recall@5를 0.667 → 0.844(+17.8pp)**로 향상시켰습니다.

#### ④ 이중 임계값 환각 게이트 ([config.py](../../backend/core/config.py#L57-L96))
* **용어사전 기각(`glossary_min_similarity = 0.35`)**과 **코퍼스 유사도 게이트(`min_similarity = 0.25`)**를 분포 측정 기반으로 분리 운영합니다.
* **실측 성과 (85건 질의 / 30건 골든셋)**: 검색 성공 구간(`0.256~0.725`)과 범위 밖 구간(`0.112~0.242`)이 `0.25`에서 완전 분리되어 성공 오발동 `0/60`, 범위 밖 탐지 `14/14`, 골든셋 종합 통과율 **86.7%(26/30)**를 달성했습니다.

---

### 1.2 현재 RAG 문서검색에서 남아 있는 4가지 구조적 한계 (LangGraph 도입 근거)

[운영기록.md](../../docs/운영기록.md#L1521-L1575)의 최신 실측이 증명한 한계이자, **정적 파이프라인(`chain.py`)에서 동적 그래프(`LangGraph`)로 전환해야 하는 명확한 이유**입니다.

| 한계점 | 실측 사례 및 원인 | LangGraph 도입 시 해결 방식 |
| :--- | :--- | :--- |
| **1. 반의어·서술형 검색 실패** | `alg-stack-lifo`("나중에 들어온 것이 먼저 나가는") → 임베딩이 먼저/나중을 구분 못 해 `Deque`, `Queue` 반환 | **조건부 질의 재작성(`rewrite_query`) 노드**: 저유사도 또는 개념 불일치 시 대립 개념(LIFO vs FIFO)·직무 키워드를 명시해 재검색 |
| **2. "자신 있게 틀린" 문서 미차단** | 본문 질의인데 오답 문서가 `max_sim 0.362~0.595`로 `0.25` 게이트 통과 (유사도 수치는 정답 여부를 모름) | **검색 품질 검증 조건부 엣지(`route_retrieval_quality`)**: 단순 스칼라 임계값 외에 재검색 루프 및 추후 LLM Grader 확장 경로 확보 |
| **3. 검색 전략과 학습자 프로파일 단절** | [chain.py](../../backend/services/tutor/chain.py)는 모든 유저에게 동일한 `top_k=6`, 동일한 검색 쿼리만 실행 | **사용자 수준별 조건부 엣지(`route_after_confirm`)**: 난이도 `1~2/5`는 정의 위주(`top_k=4`), `3/5`는 균형(`top_k=6`), `4~5/5`는 심화 트레이드오프(`top_k=8`)로 검색 범위·전략 차등 적용 |
| **4. 3단계 획일 프롬프트와 단발 진단** | [prompts.py](../../backend/services/tutor/prompts.py)가 `beginner`/`intermediate`/`advanced` 1줄만 주입하며 배경·직무·목적·약한영역 미반영 | **7단계 진단 노드 + 확인/재진단 루프 + 4요소(배경·난이도·목적·약한영역) 동적 System Message** 구성 |

---

## 2. LangGraph 상태 그래프 아키텍처 설계

구현 코드 위치: [backend/services/tutor/langgraph_tutor.py](../../backend/services/tutor/langgraph_tutor.py)

### 2.1 전체 노드(Nodes) 및 조건부 엣지(Conditional Edges) 흐름도

```mermaid
flowchart TD
    START(("START")) --> N1["Node 1: parse_intent<br/>질문자 챗봇 의도 파악 (5지선다)"]
    N1 --> N2["Node 2: parse_experience<br/>CS/개발 경험 파악 (4지선다)"]
    N2 --> N3["Node 3: parse_tech_domain<br/>경험 기술 영역 파악 (6지선다)"]
    N3 --> N4["Node 4: parse_self_level<br/>현재 이해·적용 수준 파악 (4지선다)"]
    N4 --> N5["Node 5: parse_goal<br/>학습 목표 파악 (5지선다)"]
    N5 --> N6["Node 6: parse_target_role<br/>체계적 목표 직무 파악 (6지선다)"]
    N6 --> N7["Node 7: parse_major<br/>전공 배경 파악 (4지선다)"]
    N7 --> N8["Node 8: synthesize_profile<br/>배경·난이도(1~5)·목적·약한영역 산출"]
    N8 --> N9["Node 9: confirm_profile<br/>진단 결과 확인 & '이 정보 기억하기'"]

    N9 -->|"조건부 엣지 1: 다시 진단하기 (retry_diagnosis)"| N1
    N9 -->|"조건부 엣지 1: 난이도 1~2/5 (beginner)"| S1["Node 10a: setup_beginner<br/>입문 System Msg · top_k=4 · basic_definition"]
    N9 -->|"조건부 엣지 1: 난이도 3/5 (intermediate)"| S2["Node 10b: setup_intermediate<br/>중급 System Msg · top_k=6 · balanced_application"]
    N9 -->|"조건부 엣지 1: 난이도 4~5/5 (advanced)"| S3["Node 10c: setup_advanced<br/>고급 System Msg · top_k=8 · deep_tradeoff"]

    S1 --> RET["Node 11: retrieve_docs<br/>기존 hybrid.search (용어사전 + 계층적 RRF)"]
    S2 --> RET
    S3 --> RET

    RET -->|"조건부 엣지 2: max_sim >= 0.25 (generate)"| GEN["Node 14: generate_answer<br/>맞춤 System Msg + 출처 인용 답변 생성"]
    RET -->|"조건부 엣지 2: 미달 & 첫 시도 (rewrite_query)"| RW["Node 12: rewrite_query<br/>과목·전략 힌트 반영 질의 재작성"]
    RW --> RET
    RET -->|"조건부 엣지 2: 재시도 후에도 미달 (fallback_notice)"| FB["Node 13: fallback_notice<br/>유사도 미달 공지 부착"]
    FB --> GEN

    GEN --> END(("END"))
```

---

## 3. 7단계 진단 노드 명세 (1번 의도 2가지 추가 반영)

| 단계 | LangGraph 노드 | 상태 필드 | 선택지 구성 |
| :---: | :--- | :--- | :--- |
| **1** | `parse_intent` | `intent_choice` | 1. CS 핵심 전반적인 기본기를 다지고 싶어요<br>2. IT업계 취업·이직을 생각 중이에요<br>3. 기술 면접 단골 질문 위주로 준비하고 싶어요<br>4. **[추가]** 실무 개발·프로젝트 문제 해결에 필요한 CS 원리를 익히고 싶어요<br>5. **[추가]** 전공 시험·자격증(정보처리기사 등)·코딩테스트 이론을 체계적으로 대비하고 싶어요 |
| **2** | `parse_experience` | `experience_choice` | 1. 처음 접하는 단계<br>2. 독학이나 강의로 기초 개념을 조금 배웠어요<br>3. 학교·부트캠프에서 전공과목을 배웠어요<br>4. 개발 프로젝트나 실무 경험이 있어요 |
| **3** | `parse_tech_domain` | `tech_domain_choice` | 1. 프로그래밍·기능 구현<br>2. 데이터베이스·서버·네트워크<br>3. 프론트엔드·앱 화면 개발<br>4. 테스트·배포·인프라<br>5. 기획·분석·협업 중심<br>6. 여러 영역을 조금씩 경험 |
| **4** | `parse_self_level` | `self_level_choice` | 1. 용어를 들어본 정도이며, 설명이나 적용이 어렵습니다.<br>2. 기본 개념은 이해하지만 간단한 문제에 적용하려면 도움이 필요합니다.<br>3. 자료를 참고하면 간단한 문제를 해결하고 개념을 설명할 수 있습니다.<br>4. 자료 없이도 기본 문제를 해결하고 여러 개념을 연결해 설명할 수 있습니다. |
| **5** | `parse_goal` | `goal_choice` | 1. 개발 실무에서 문제를 더 잘 해결하고 싶어요<br>2. 취업·이직을 위해 전공 지식을 체계적으로 정리하고 싶어요<br>3. 면접을 앞두고 있고 핵심 질문을 집중 대비하고 싶어요<br>4. 기초 개념부터 다시 탄탄하게 입문하고 싶어요<br>5. 특정 목표 없이 꾸준히 감을 유지하고 싶어요 |
| **6** | `parse_target_role` | `target_role_choice` | 1. 백엔드 개발자<br>2. 프론트엔드 개발자<br>3. 인프라·DevOps·클라우드 엔지니어<br>4. 데이터·AI 엔지니어<br>5. 모바일 앱 개발자<br>6. 아직 정해지지 않았어요 |
| **7** | `parse_major` | `major_choice` | 1. 컴퓨터공학·소프트웨어 전공<br>2. 데이터·AI·통계 전공<br>3. IT와 무관한 전공<br>4. 독학 |

### 3.1 진단 결과 4요소 산출 규칙 (`node_synthesize_profile`)

업로드된 **"혼터디 AI · 맞춤 문제 진단"** 화면의 결과 카드 구조에 맞춰 7단계 응답을 4가지 핵심 축으로 요약합니다 ([langgraph_tutor.py#L262-L337](../../backend/services/tutor/langgraph_tutor.py#L262-L337)):

1. **배경 (`background`)**: 컴공·SW / 데이터·AI·통계 → `전공자`, IT 무관 → `비전공자`, 독학 → `독학`
2. **난이도 (`difficulty`: 1/5 ~ 5/5)**:
   $$\text{Difficulty} = \text{clamp}_{1..5}\big(\text{round}(\text{수준 기본점} + \text{경험 보정} + \text{전공 보정} + \text{영역 보정})\big)$$
   * **검증 예시 (첨부 이미지 케이스)**: `경험 4(실무/프로젝트, +0.5)` + `영역 6(여러 영역 조금씩, -0.3)` + `수준 4(자료 없이 설명, 3.5)` + `전공 2(데이터·AI·통계, -0.5)` = `3.2` → **`3/5` (`intermediate`)** 산출!
3. **목적 (`purpose`)**: 목표(`goal`)와 의도(`intent`)를 결합해 `CS 기초 입문`, `취업·이직 준비`, `기술 면접 집중 대비`, `실무 문제 해결`, `시험·자격증 이론 대비`, `꾸준한 감 유지` 중 1개로 정규화.
4. **약한 영역 (`weak_areas`)**: 목표 직무의 필수 CS 과목(`ROLE_CORE_SUBJECTS`)에서 현재 경험한 기술 영역 과목(`DOMAIN_FAMILIAR_SUBJECTS`)을 제외한 **과목 차집합**으로 자동 추론. (고르게 경험한 전공자·수준 4는 `-` 표시)

---

## 4. 수준별 조건부 엣지 & 동적 System Message 설계

### 4.1 조건부 엣지 1: `route_after_confirm` ([langgraph_tutor.py#L350-L359](../../backend/services/tutor/langgraph_tutor.py#L350-L359))

| 조건 | 이동할 노드 | RAG 검색 파라미터 | 수준별 핵심 System Message 전략 |
| :--- | :--- | :--- | :--- |
| `profile_confirmed == False` | `parse_intent` (재진단) | — | "다시 진단하기" 클릭 시 1번부터 재수집 (최대 2회 루프 가드) |
| **난이도 `1~2/5`** (`beginner`) | `setup_beginner` | `top_k = 4`<br>`basic_definition` | 일상 비유 → 1문장 정의 → 쉬운 흐름 → 초간단 퀴즈, 수식·긴 코드 최소화 |
| **난이도 `3/5`** (`intermediate`) | `setup_intermediate` | `top_k = 6`<br>`balanced_application` | 핵심 요약 → 동작 원리 → 코드/비교표 + **목표 직무 연결** → 응용·면접 질문 |
| **난이도 `4~5/5`** (`advanced`) | `setup_advanced` | `top_k = 8`<br>`deep_tradeoff` | 기초 생략 → 메모리/커널/복잡도 심층 분석 → **설계 트레이드오프·장애사례** → 심화 꼬리질문 |

### 4.2 최종 종합 System Message 구조 ([build_personalized_system_message](../../backend/services/tutor/langgraph_tutor.py#L366-L407))

**배경 · 난이도 · 목적 · 약한 영역** 4가지를 모두 반영하여 아래와 같은 최종 `System Message`가 동적으로 조립됩니다:

```text
당신은 컴퓨터과학(CS) 맞춤형 RAG 튜터입니다. 아래의 근거 원칙을 반드시 지킵니다.
1. 답변은 반드시 제공된 [참고 자료]에 근거합니다. 자료에 없는 내용은 "자료에서 확인되지 않음"이라고 밝히고 일반 지식임을 명시합니다.
2. 사용한 자료는 문장 끝에 [1], [2] 형태로 출처 번호를 반드시 표기합니다.
3. 한국어로 답하되, 정착된 한국어 역어가 있는 용어는 영어를 병기하고(예: 교착 상태(deadlock)), 정착된 역어가 없는 용어는 한글 음차 대신 영어 원어를 그대로 씁니다(예: compulsory miss).
4. 과목({subject_label}) 범위 밖 질문이면 짧게 안내한 뒤 현재 학습 주제로 부드럽게 되돌립니다.

[학습자 진단 프로파일]
- 배경: {background} ({major_label})
- 난이도: {difficulty}/5 ({level_tier})
- 목적: {purpose} (학습 의도: {intent_label})
- 목표 직무: {target_role_label}
- 약한 영역: {weak_areas}

[수준별 튜터링 전략: {beginner | intermediate | advanced} 전용 블록 자동 삽입]
...

[목적 및 약한 영역 맞춤 지침]
- 목적 반영: {목적별 맞춤 지침 (예: 취업·이직 / 기술 면접 30초 요약 / 실무 트러블슈팅 등)}
- 약한 영역 지침: {취약 영역이 존재하면 선수 개념 보강 + 약점 점검 질문 필수 / 없으면 타 CS 영역과 유기적 연결}
```

---

## 5. 기존 프로젝트 적용 및 실행 방법

```bash
# 1. LangGraph 설치 (backend/.venv 환경)
cd backend
.venv/bin/pip install langgraph

# 2. 그래프 빌드 및 실행 예시
.venv/bin/python -c "
from db.postgres import SessionLocal
from services.tutor.langgraph_tutor import build_tutor_graph

db = SessionLocal()
graph = build_tutor_graph(db=db, use_llm=True)
result = graph.invoke({
    'user_id': 'u1',
    'subject': 'algorithms',
    'question': '퀵정렬과 병합정렬의 트레이드오프를 설명해줘',
    'intent_choice': 2,
    'experience_choice': 4,
    'tech_domain_choice': 6,
    'self_level_choice': 4,
    'goal_choice': 2,
    'target_role_choice': 4,
    'major_choice': 2,
    'profile_confirmed': True,
    'remember_profile': True,
})
print(result['profile_summary'])
print(result['system_message'])
"
```

---

## 6. 후속 설계 문서

§1.2의 한계를 해결하기 위한 아키텍처별 설계. 세 아키텍처의 비교와 도입 순서 권고는 Corrective RAG 문서 §9에 있다.

**세 문서는 2026-11-27 에 구현됐다**(각 문서 머리말의 「상태」 참조 — 미도입 하위 기능이
문서마다 다르다). 구현된 코드의 설명은 설계 문서가 아니라 [`implement.md`](./implement.md)
§4 파일 맵을 본다. 실측은 [`평가_2026-11-27.md`](./평가_2026-11-27.md).

- [Adaptive RAG 설계](LangGraph_Adaptive_RAG_설계.md): 질문 복잡도별 검색 전략 라우팅 (no_retrieval / single_lookup / iterative)
- [Self-RAG 설계](LangGraph_Self_RAG_설계.md): 관련성·환각·유용성 3단계 게이트와 LLM-as-Judge 평가 하네스
- [Corrective RAG 설계](LangGraph_Corrective_RAG_설계.md): 3단계 등급과 이중 `Send` 지식 정제
