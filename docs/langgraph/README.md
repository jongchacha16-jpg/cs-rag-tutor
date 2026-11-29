# langgraph — LangGraph 멀티에이전트 설계·구현·평가 문서

**기본 운영 경로는 여전히 `classic`(`RAG_ENGINE=classic`)이다.**
단, `backend/main.py` 는 `RAG_ENGINE=langgraph` 일 때만 `routers/agent.py`(`/agent/*`)를
조건부 마운트한다(`from routers import agent` 도 `if` 블록 안쪽에 격리되어 classic 배포가
`langgraph` 설치에 묶이지 않는다). `services/agent/`·`routers/agent.py` 및 아래 미추적 문서는
A/B 검증이 끝날 때까지 git 미추적 상태로 관리한다.

| 문서 | 역할 |
| --- | --- |
| `RAG_검색분석_및_LangGraph_설계.md` | 7단계 학습자 진단 + 수준별 조건부 엣지 설계 |
| `LangGraph_Corrective_RAG_설계.md` | 이중 `Send` Map-Reduce CRAG + `Overwrite([])` 설계 |
| `LangGraph_Adaptive_RAG_설계.md` | 규칙 우선 + LLM 보조 다중 도메인 라우팅 설계 |
| `LangGraph_Self_RAG_설계.md` | 결정론적 `THRESHOLDS` + `judge_error` 격리 설계 |
| `implement.md` | 통합 구현 명세, 파일 맵, 최적화 내역 및 실행 가이드 |
| `평가_2026-11-27.md` | 30항목 A/B 실측, 단계별 분해(§10), 구조 점검(§7) |
| `작업지시_2026-11-27.md` | §10 분해 기반 최적화 작업 지시 및 측정·소유 규약 |

관련 코드(미추적): `backend/services/agent/`, `backend/routers/agent.py`,
`backend/services/tutor/langgraph_tutor.py`, `backend/tests/test_agent_architecture.py`,
`backend/tests/test_langgraph_tutor.py`

## 왜 분리해 두는가

두 갈래 작업이 **같은 평가셋을 공유하면서 따로 진행**된다. 지금 운영 경로는
용어사전 + 하이브리드 융합 검색이고(`docs/운영기록.md`), 이쪽은 LangGraph 기반
자기교정 흐름이다. 섞어 두면 어느 쪽 수치인지 구분할 수 없다.

## 양쪽 평가를 이어가는 방법

**평가셋과 측정 도구는 공유한다.** 양쪽이 다른 평가셋을 쓰면 비교가 성립하지 않는다.

```bash
.venv/bin/python eval/golden_audit.py                       # 골든셋 건전성 검사 (비용 0)
.venv/bin/python eval/run_eval.py --engine classic          # 골든셋 60항목 (classic 기준선)
.venv/bin/python eval/run_eval.py --engine langgraph        # 골든셋 60항목 (langgraph)
.venv/bin/python eval/retrieval_eval.py                     # 종단 Recall@5
.venv/bin/python eval/glossary_eval.py --sweep              # 용어사전 라우팅 + τ 스윕
```

**구 30항목 기준선** (참고용 — 2026-11-27 골든셋이 **60항목**으로 확대되어 새 기준선 재측정 필요):

| 지표 | 값 | 비고 |
| --- | --- | --- |
| 종단 검색 Recall@5 | **0.903** (용어사전 OFF 0.694) | 2026-11-20 실측 |
| 구 30항목 골든셋 종합 (동일 조건 `intermediate`) | classic **0.900** vs langgraph **0.900** | 결함 `arch-cache-miss` 제외 29항목: 0.897 vs **0.931** |
| 구 30항목 지연 중위 / p95 | classic 4,805 / 6,909ms · langgraph 13,722 / 22,550ms | `평가_2026-11-27.md` §9·§10 참조 |
| 구 30항목 질의당 비용 | classic $0.001394 · langgraph $0.004767 (최적화 전) | ⓵~⓷ 적용 후 60항목 재측정 예정 |

비교할 때 **반드시 함께 볼 것**:

1. **지연과 비용** — LangGraph 자기교정은 루프를 돌므로 LLM 호출이 늘어난다.
   Recall 만 비교하면 공정하지 않다. `eval/run_eval.py` 가 지연 중위·p95 를 출력하고,
   비용은 Langfuse 에서 같은 시간 창으로 집계한다(운영기록에 방법이 있다).
2. **범위 밖 질의** — 재현율을 올리는 변경은 거의 항상 범위 밖 질의를 오염시킨다.
   이번 작업에서 그 거래 때문에 두 가지를 기각했다(운영기록 11-20 (6) 절).
3. **1회 실행의 비결정성** — 실행 간 1~3건이 뒤집힌다. **차이가 3건 이내면
   "개선됐다"고 말할 수 없다.** 검색 자체는 결정적임을 확인했고 LLM 생성이 비결정적이다.
4. **평가셋의 편중** — 골든셋이 algorithms 8 / software 3 으로 치우쳐 있고 평가가
   건드린 개념은 코퍼스의 26% 다. network·architecture·software 는 사실상 측정되지
   않았으므로 **그 과목에서의 우열은 이 평가셋으로 판단할 수 없다.**

## 합칠 때 확인할 것

연결하기로 결정하면 `backend/main.py`·`routers/` 에 붙이고, **현재 경로와 전환
스위치**를 둔다(`settings.glossary_expand` 와 같은 방식). 그래야 같은 코퍼스에서
A/B 로 재비교할 수 있다.
