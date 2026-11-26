# langgraph — 다른 세션에서 진행 중인 설계

**이 폴더는 현재 운영 코드가 아니다.** 라우터·`main.py` 에 연결돼 있지 않고
(`grep langgraph backend/main.py backend/routers/` 는 빈 결과), git 에도 추적되지
않는 상태로 작성됐다.

| 문서 | 줄 |
| --- | --- |
| `RAG_검색분석_및_LangGraph_설계.md` | 205 |
| `LangGraph_Corrective_RAG_설계.md` | 307 |
| `LangGraph_Adaptive_RAG_설계.md` | 244 |
| `LangGraph_Self_RAG_설계.md` | 234 |

관련 코드(미추적): `backend/services/tutor/langgraph_tutor.py`,
`backend/tests/test_langgraph_tutor.py`

## 왜 분리해 두는가

두 갈래 작업이 **같은 평가셋을 공유하면서 따로 진행**된다. 지금 운영 경로는
용어사전 + 하이브리드 융합 검색이고(`docs/운영기록.md`), 이쪽은 LangGraph 기반
자기교정 흐름이다. 섞어 두면 어느 쪽 수치인지 구분할 수 없다.

## 양쪽 평가를 이어가는 방법

**평가셋과 측정 도구는 공유한다.** 양쪽이 다른 평가셋을 쓰면 비교가 성립하지 않는다.

```bash
.venv/bin/python eval/run_eval.py               # 골든셋 30항목 (출처/키워드/범위 밖)
.venv/bin/python eval/retrieval_eval.py         # 종단 Recall@5
.venv/bin/python eval/glossary_eval.py --sweep  # 용어사전 라우팅 + τ 스윕
```

**현재 운영 경로의 기준선** (2026-11-20 실측, 비교 대상):

| 지표 | 값 |
| --- | --- |
| 종단 검색 Recall@5 | **0.903** (용어사전 OFF 0.694) |
| 골든셋 종합 | **0.900** (30항목) |
| 골든셋 출처 정확도 / 키워드 | 0.933 / 0.967 |
| 범위 밖 질의 기각 | 10/10 (용어사전) · 14/14 (유사도 게이트) |
| 질의 지연 중위 | 615~690ms |
| 질의당 비용 | 약 $0.0013 (골든셋 30항목 $0.025) |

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
