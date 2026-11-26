# CS RAG 튜터 아키텍처 완벽 가이드 (RAG 입문자용)

이 문서는 **CS RAG 튜터(`cs-rag-tutor`)** 프로젝트의 전체 구조와 코드 흐름을 RAG(검색 증강 생성) 입문자도 쉽게 이해할 수 있도록 상세히 해설한 아키텍처 가이드입니다.

---

## 1. RAG(Retrieval-Augmented Generation)란 무엇인가요?

일반적인 ChatGPT 같은 LLM(거대언어모델)에게 바로 질문하는 것을 **"기억력만 믿고 시험 문제를 푸는 학생"**에 비유한다면, **RAG(검색 증강 생성)**는 **"도서관에서 관련 전공 서적의 페이지를 먼저 찾아 펼쳐 놓고(Retrieval), 그 내용을 보면서 답안을 작성하는(Generation) 오픈북 시험"**입니다.

> [!IMPORTANT]
> **왜 그냥 LLM을 쓰지 않고 RAG를 쓸까요?**
> 1. **환각(Hallucination) 방지**: AI가 모르는 내용을 그럴듯하게 지어내지 않고, 검색된 `[참고 자료]`에 있는 내용만 바탕으로 답하게 강제할 수 있습니다.
> 2. **정확한 출처 표시**: 답변 문장 끝에 `[1]`, `[2]`처럼 어떤 위키백과 문서의 어느 섹션을 보고 답했는지 실제 출처 링크를 달아줄 수 있습니다.
> 3. **최신·전용 지식 반영**: 모델을 비싸게 재학습(Fine-tuning)시키지 않아도 데이터베이스에 문서만 추가하면 AI의 지식을 즉시 업데이트할 수 있습니다.

이 프로젝트는 크게 **두 가지 단계**로 나뉩니다:
1. **오프라인 준비 단계 (Indexing - 도서관 책 정리하기)**: 위키백과에서 CS 문서를 가져와 적당한 크기로 잘라서(Chunking) 숫자 좌표(Embedding)로 바꾼 뒤 데이터베이스에 넣어둡니다.
2. **온라인 대화 단계 (Retrieval & Generation - 오픈북 답변하기)**: 사용자의 질문과 가장 관련 깊은 문서 조각을 찾아내어(Hybrid Search), LLM에게 질문과 함께 건네주며 실시간으로 답변을 받아옵니다(SSE Streaming).

---

## 2. 전체 아키텍처 다이어그램

### 2.1 오프라인 인덱싱 & 온라인 질의응답 전체 흐름

```mermaid
flowchart TD
    subgraph Indexing["1단계: 오프라인 데이터 준비 (services/indexing/)"]
        A["위키백과 MediaWiki API"] -->|"카테고리 순회 크롤링"| B["wiki_crawler.py"]
        B -->|"섹션 단위 청킹 (최대 3,200자)"| C["embedder.py"]
        C -->|"텍스트 → 1024차원 벡터 변환 (Voyage / BGE-M3)"| D["loader.py"]
        D -->|"문서 및 청크 적재"| DB[("PostgreSQL + pgvector")]
    end

    subgraph Online["2단계: 실시간 질문 & 답변 (services/retrieval/ & tutor/)"]
        U["Flutter 앱 (chat_screen.dart)"] -->|"POST /rag/chat (질문 전송)"| R["FastAPI 라우터 (routers/rag.py)"]
        R -->|"stream_answer 호출"| CH["튜터 체인 (tutor/chain.py)"]
        CH -->|"1. 하이브리드 검색 요청"| HY["하이브리드 검색 (retrieval/hybrid.py)"]
        HY <-->|"벡터 유사도(HNSW) + 키워드(GIN) 검색 후 RRF 결합"| DB
        HY -->|"상위 6개(Top-K) 청크 반환"| CH
        CH -->|"2. 참고자료 + 대화내역 + 수준별 프롬프트 조립"| LLM["LLM 클라이언트 (core/llm.py)"]
        LLM -->|"3. 토큰 단위 실시간 스트리밍 (SSE)"| U
    end
```

### 2.2 사용자 질문 처리 시퀀스 (`POST /rag/chat`)

```mermaid
sequenceDiagram
    actor User as 학습자 (Flutter 앱)
    participant API as FastAPI (routers/rag.py)
    participant Chain as 튜터 체인 (tutor/chain.py)
    participant Hybrid as 검색기 (retrieval/hybrid.py)
    participant DB as PostgreSQL (pgvector)
    participant LLM as LLM API (core/llm.py)

    User->>API: 질문 전송 (user_id, subject, question)
    API->>Chain: stream_answer() 실행
    Chain->>DB: UserProfile 조회 (무료 일일 한도 5회 체크 & 과목 레벨 확인)
    Chain->>Hybrid: search(question, subject)
    Hybrid->>Hybrid: 질문을 1024차원 벡터로 임베딩 (embedder.py)
    Hybrid->>DB: 벡터 검색 Top-12 + 키워드(FTS) 검색 Top-12 조회
    DB-->>Hybrid: 검색 후보 반환
    Hybrid->>Hybrid: RRF 알고리즘으로 순위 결합 후 상위 6개 추출
    Hybrid-->>Chain: 상위 6개 청크(hits) 반환
    alt 최대 유사도 < 0.35 (min_similarity)
        Chain-->>User: SSE [notice] "관련 자료 유사도가 낮아 일반 지식 위주로 답합니다."
    end
    Chain-->>User: SSE [sources] 참고한 6개 문서 제목·섹션·URL 전송
    Chain->>LLM: aclient.messages.stream(시스템 프롬프트 + 대화이력 + 참고자료 + 질문)
    loop 토큰 생성 시마다
        LLM-->>Chain: 텍스트 조각 (delta)
        Chain-->>User: SSE [token] 실시간 글자 출력
    end
    Chain->>DB: 질문·답변 ChatTurn 저장 & 일일 사용량 +1
    Chain-->>User: SSE [done] 토큰 사용량(input/output) 전송
```

---

## 3. 디렉토리 구조 한눈에 보기

```text
cs-rag-tutor/
├── backend/                        # FastAPI 기반 백엔드 & RAG 본체
│   ├── main.py                     # FastAPI 앱 진입점 및 DB 초기화 연결
│   ├── core/
│   │   ├── config.py               # 환경변수(.env) 및 비용/검색 하이퍼파라미터 설정
│   │   └── llm.py                  # OpenAI 호환 LLM API 클라이언트 (동기/비동기 스트리밍)
│   ├── db/
│   │   ├── models.py               # SQLAlchemy ORM 테이블 정의 (Document, Chunk, UserProfile, ChatTurn)
│   │   └── postgres.py             # DB 연결 및 pgvector HNSW / GIN 인덱스 생성
│   ├── routers/
│   │   └── rag.py                  # /rag/* REST & SSE 엔드포인트 6종 정의
│   ├── services/
│   │   ├── indexing/               # [오프라인] 문서 수집·청킹·임베딩·적재
│   │   │   ├── subjects.py         # 6개 CS 과목 및 위키백과 카테고리 매핑
│   │   │   ├── wiki_crawler.py     # MediaWiki API 크롤링 & 섹션 단위 청킹
│   │   │   ├── embedder.py         # Voyage-3(API) / BGE-M3(로컬) 1024차원 임베딩
│   │   │   └── loader.py           # 크롤링 → 임베딩 → DB 저장 실행기
│   │   ├── retrieval/              # [온라인 검색]
│   │   │   └── hybrid.py           # 벡터 검색 + Full-Text 검색 + RRF 순위 융합
│   │   └── tutor/                  # [온라인 생성 & 학습 관리]
│   │       ├── prompts.py          # 수준별(초/중/고) 튜터·진단·커리큘럼 프롬프트
│   │       ├── chain.py            # 검색 → 프롬프트 조립 → SSE 스트리밍 RAG 체인
│   │       ├── diagnose.py         # 5문항 적응형 레벨 진단 (CAT 방식)
│   │       └── curriculum.py       # 수준·취약점 기반 4주 커리큘럼 생성
│   └── eval/
│       ├── golden_set.json         # 평가용 모범 질문·필수 키워드 세트
│       └── run_eval.py             # 정답 키워드 포함률 & 출처 첨부율 자동 채점기
└── app/                            # Flutter 멀티플랫폼 앱 (Web/macOS/Mobile)
    └── lib/
        ├── main.dart               # 앱 진입점
        ├── api.dart                # 백엔드 통신 및 SSE 스트림 파서
        └── screens/                # 과목 선택 → 레벨 진단 → 튜터 채팅 화면
```

---

## 4. 핵심 모듈별 코드 상세 해설

### 4.1 데이터베이스 계층 (`backend/db/`) — "지식 창고와 학생 기록장"

RAG를 구현하려면 잘게 쪼갠 문서 조각들과 그 문서의 '의미 좌표(벡터)'를 저장할 곳이 필요합니다. 이 프로젝트는 별도의 벡터 전용 DB를 따로 두지 않고, **PostgreSQL에 `pgvector` 확장**을 설치해 일반 관계형 데이터와 벡터 데이터를 한곳에서 관리합니다.

* **[models.py](file:///Users/chanjong/cs-rag-tutor/backend/db/models.py)**: 4개의 핵심 테이블을 정의합니다.
  * `Document` ([L10-L15](file:///Users/chanjong/cs-rag-tutor/backend/db/models.py#L10-L15)): 원본 위키백과 문서의 메타데이터(`title`, `subject`, `url`)를 저장합니다.
  * `Chunk` ([L18-L25](file:///Users/chanjong/cs-rag-tutor/backend/db/models.py#L18-L25)): **RAG의 핵심 테이블**입니다. 긴 문서를 섹션별로 자른 본문(`content`), 어디서 잘라왔는지 알려주는 경로(`section_path`, 예: `Quicksort > Algorithm`), 그리고 이 글을 실수 1,024개의 배열로 변환한 **`embedding: Vector(1024)`**를 저장합니다.
  * `UserProfile` ([L28-L34](file:///Users/chanjong/cs-rag-tutor/backend/db/models.py#L28-L34)): 학생의 무료/유료 등급(`tier`), 과목별 진단 레벨(`levels`), 하루 질문 횟수(`daily_used`)를 기록합니다.
  * `ChatTurn` ([L37-L45](file:///Users/chanjong/cs-rag-tutor/backend/db/models.py#L37-L45)): 학생과 AI가 주고받은 대화 내역(`role`, `content`)과 답변에 사용된 출처 목록(`sources`)을 저장합니다.
* **[postgres.py](file:///Users/chanjong/cs-rag-tutor/backend/db/postgres.py)**: 서버가 켜질 때(`init_db`) **검색 속도를 높여주는 두 개의 특수 색인(Index)**을 생성합니다 ([L20-L25](file:///Users/chanjong/cs-rag-tutor/backend/db/postgres.py#L20-L25)).
  * **HNSW 인덱스 (`chunks_embedding_hnsw`)**: 수만 개의 1,024차원 벡터 중에서 질문 벡터와 코사인 거리가 가장 가까운 벡터를 일일이 다 비교하지 않고도 수 밀리초 만에 찾아내는 그래프 기반 근사 최근접 이웃(ANN) 색인입니다.
  * **GIN 인덱스 (`chunks_fts`)**: 본문(`content`)의 단어들을 토큰화(`to_tsvector`)하여 특정 키워드가 들어간 문서를 즉시 찾아내는 역색인(Inverted Index)입니다.

---

### 4.2 오프라인 인덱싱 (`backend/services/indexing/`) — "교과서 수집 및 요약 카드 만들기"

책 한 권을 통째로 LLM에게 주면 입력 한도를 넘거나 비용이 너무 많이 듭니다. 그래서 문서를 **의미 있는 단위(Chunk)로 쪼개고 의미 좌표(Vector)를 붙이는 과정**이 필요한데, 이를 **인덱싱(Indexing)**이라고 부릅니다.

* **[subjects.py](file:///Users/chanjong/cs-rag-tutor/backend/services/indexing/subjects.py)**: 알고리즘(`algorithms`), 운영체제(`os`), 데이터베이스(`database`), 네트워크(`network`), 컴퓨터구조(`architecture`), 소프트웨어공학(`software`) 6개 과목과 수집할 영문 위키백과 상위 카테고리를 매핑합니다.
* **[wiki_crawler.py](file:///Users/chanjong/cs-rag-tutor/backend/services/indexing/wiki_crawler.py)**: 위키백과 공식 MediaWiki API로 카테고리를 2단계 깊이까지 순회하며 문서를 가져오고 **청킹(Chunking, 문서 쪼개기)**을 수행합니다.
  * **핵심 기법 — 섹션 경계 기반 청킹 ([chunk_by_section, L44-L62](file:///Users/chanjong/cs-rag-tutor/backend/services/indexing/wiki_crawler.py#L44-L62))**:
    무턱대고 500글자씩 자르면 문장이나 설명이 중간에 끊겨 맥락이 사라집니다. 그래서 위키백과의 소제목(`== Section ==`) 정규식 경계로 먼저 나눈 뒤, 한 섹션이 너무 길 때만 최대 `3,200자`(약 800 토큰) 단위로 나눕니다.
  * 이때 `section_path`에 `"문서 제목 > 대단원 > 소단원"` 경로를 함께 기록해 두어, 나중에 잘린 조각만 보더라도 어떤 주제의 하위 내용인지 정확히 알 수 있게 합니다. 또한 `References`, `External links`처럼 학습에 불필요한 섹션과 200자 미만의 너무 짧은 조각은 과감히 버려 검색 품질을 높입니다.
* **[embedder.py](file:///Users/chanjong/cs-rag-tutor/backend/services/indexing/embedder.py)**: **임베딩(Embedding)**을 수행합니다 ([L7-L19](file:///Users/chanjong/cs-rag-tutor/backend/services/indexing/embedder.py#L7-L19)).
  * **임베딩이란?** 컴퓨터는 글자의 뜻을 직접 이해하지 못하므로, 문장의 의미를 `[0.012, -0.045, ...]` 같은 **1,024개의 숫자 배열(벡터)**로 바꾸는 과정입니다. 뜻이 비슷한 문장끼리는 이 1,024차원 공간에서 서로 가까운 위치에 놓이게 됩니다.
  * 다국어 성능이 뛰어난 `voyage-3`(API) 또는 `BAAI/bge-m3`(로컬 모델)를 지원하므로, **영문 위키백과 원문을 저장해 두고 한국어로 질문해도 의미가 매칭**됩니다.
* **[loader.py](file:///Users/chanjong/cs-rag-tutor/backend/services/indexing/loader.py)**: 크롤러가 수집·청킹한 결과를 `embedder.py`로 벡터화하여 DB에 적재하는 파이프라인 실행 스크립트입니다 ([L10-L27](file:///Users/chanjong/cs-rag-tutor/backend/services/indexing/loader.py#L10-L27)).

---

### 4.3 하이브리드 검색 엔진 ([backend/services/retrieval/hybrid.py](file:///Users/chanjong/cs-rag-tutor/backend/services/retrieval/hybrid.py)) — "가장 정확한 근거 자료 찾기"

학생이 질문했을 때 DB에서 가장 알맞은 문서 조각 6개(`top_k=6`)를 찾아오는 파일입니다.

> [!TIP]
> **왜 벡터 검색만 쓰지 않고 '하이브리드 검색(Hybrid Search)'을 쓸까요?**
> * **벡터 검색(`VEC_SQL`, [L7-L13](file:///Users/chanjong/cs-rag-tutor/backend/services/retrieval/hybrid.py#L7-L13))**: 문맥과 의미가 비슷한 글을 잘 찾습니다(예: *"메모리가 부족할 때 디스크를 빌려 쓰는 기법"* → `Virtual memory` 검색). 하지만 `TCP`, `B+Tree`, `Dijkstra` 같은 **정확한 고유명사나 약어** 매칭에서는 가끔 엉뚱한 문서를 가져오기도 합니다.
> * **키워드 검색(`FTS_SQL`, [L14-L20](file:///Users/chanjong/cs-rag-tutor/backend/services/retrieval/hybrid.py#L14-L20))**: PostgreSQL의 Full-Text Search(`to_tsvector` / `plainto_tsquery`)를 사용해 **단어가 정확히 일치하는 문서**를 찾아냅니다.
> * 이 둘의 장점만 합친 것이 바로 **하이브리드 검색**입니다!

#### 🔍 [search()](file:///Users/chanjong/cs-rag-tutor/backend/services/retrieval/hybrid.py#L23-L37) 함수의 3단계 동작 원리
1. **질문 벡터화 ([L25](file:///Users/chanjong/cs-rag-tutor/backend/services/retrieval/hybrid.py#L25))**: 학생의 질문을 `input_type="query"`로 임베딩하여 1,024차원 벡터 `qv`를 얻습니다.
2. **2배수 후보 추출 ([L26-L27](file:///Users/chanjong/cs-rag-tutor/backend/services/retrieval/hybrid.py#L26-L27))**:
   * 최종 필요한 개수 `k`(6개)의 2배인 **12개(`k * 2`)씩** 벡터 검색(`vec`)과 키워드 검색(`fts`)에서 각각 상위 후보를 뽑아옵니다.
   * SQL에서 `c.embedding <=> CAST(:q AS vector)`는 pgvector의 **코사인 거리** 연산자이므로, `1 - 코사인 거리`를 계산해 `0 ~ 1` 사이의 **코사인 유사도 점수(`score`)**를 구합니다.
3. **RRF (Reciprocal Rank Fusion, 상호 순위 융합) ([L29-L36](file:///Users/chanjong/cs-rag-tutor/backend/services/retrieval/hybrid.py#L29-L36))**:
   * 벡터 유사도 점수(0~1)와 키워드 검색 점수(`ts_rank`)는 스케일이 달라서 단순 합산할 수 없습니다.
   * 따라서 **점수의 절대값 대신 '각 검색에서 몇 등을 했는가(`rank`)'만을 이용해 점수를 매기는 RRF 공식**을 사용합니다:
     $$\text{RRF}(d) = \sum_{m \in \{\text{vec}, \text{fts}\}} \frac{1}{60 + \text{rank}_m(d)}$$
   * 상수 `60`은 특정 검색 방식에서 1등을 한 문서 하나가 전체 결과를 독식하지 못하게 완충해 주는 표준 상수입니다. 벡터 검색과 키워드 검색 **양쪽 모두에서 상위권에 오른 문서 조각은 RRF 점수가 두 번 더해져 최종 순위 최상단으로 올라갑니다.**

---

### 4.4 RAG 튜터 체인 ([backend/services/tutor/chain.py](file:///Users/chanjong/cs-rag-tutor/backend/services/tutor/chain.py)) — "검색된 자료로 눈높이 수업하기"

검색된 자료(`Retrieval`)를 프롬프트에 끼워 넣어 LLM의 답변 생성(`Generation`)으로 연결하는 **RAG의 심장부**입니다.

#### 🔍 [stream_answer()](file:///Users/chanjong/cs-rag-tutor/backend/services/tutor/chain.py#L27-L63) 코드 한 줄씩 따라가기
1. **프로필 조회 및 일일 무료 쿼터 제어 ([get_profile L12-L19](file:///Users/chanjong/cs-rag-tutor/backend/services/tutor/chain.py#L12-L19), [L28-L32](file:///Users/chanjong/cs-rag-tutor/backend/services/tutor/chain.py#L28-L32))**:
   * 마지막 초기화로부터 하루(24시간)가 지났다면 `daily_used`를 0으로 리셋합니다.
   * 무료 티어(`free`) 사용자가 하루 5회(`settings.free_daily_quota`)를 모두 썼다면 `error` 이벤트를 보내고 즉시 종료합니다.
2. **근거 자료 검색 및 환각 방지 안전장치 ([L33-L35](file:///Users/chanjong/cs-rag-tutor/backend/services/tutor/chain.py#L33-L35))**:
   * `search(db, question, subject)`로 상위 6개 청크(`hits`)를 가져옵니다.
   * 만약 검색된 결과가 없거나 가장 높은 코사인 유사도(`sim`)가 `0.35`([settings.min_similarity](file:///Users/chanjong/cs-rag-tutor/backend/core/config.py#L25)) 미만이면, DB에 관련 지식이 부족하다고 판단해 프론트엔드에 `notice` 이벤트(*"관련 자료의 유사도가 낮아 일반 지식 위주로 답합니다."*)를 먼저 띄웁니다.
3. **수준별 시스템 프롬프트 & 오픈북 컨텍스트 조립 ([L37-L41](file:///Users/chanjong/cs-rag-tutor/backend/services/tutor/chain.py#L37-L41))**:
   * [prompts.py](file:///Users/chanjong/cs-rag-tutor/backend/services/tutor/prompts.py#L1-L15)의 `TUTOR_SYSTEM`에 학생의 수준(`beginner` / `intermediate` / `advanced`)에 맞는 설명 지침(`LEVEL_STYLE`)을 주입합니다.
   * `ChatTurn` 테이블에서 최근 6턴(`settings.history_turns`)의 이전 대화를 불러와 문맥을 유지합니다.
   * [format_context()](file:///Users/chanjong/cs-rag-tutor/backend/services/tutor/chain.py#L22-L24)를 통해 6개의 청크를 `[1] 문서제목 > 섹션경로 \n 본문내용` 형태로 번호 매겨 합친 뒤, 마지막 사용자 메시지에 `[참고 자료]`와 `[질문]`을 함께 담아 LLM에 넘깁니다 ([L41](file:///Users/chanjong/cs-rag-tutor/backend/services/tutor/chain.py#L41)).
4. **출처 전송 및 SSE 실시간 스트리밍 ([L43-L55](file:///Users/chanjong/cs-rag-tutor/backend/services/tutor/chain.py#L43-L55))**:
   * 답변 텍스트가 시작되기 전에 `sources` 이벤트로 참고 문서 6개의 제목, 섹션, URL을 먼저 클라이언트에 보냅니다.
   * 이어서 `aclient.messages.stream(...)`으로 LLM이 생성하는 글자 조각(`delta`)을 받을 때마다 `token` 이벤트로 실시간 전송합니다.
5. **대화 기록 저장 및 토큰 정산 ([L57-L63](file:///Users/chanjong/cs-rag-tutor/backend/services/tutor/chain.py#L57-L63))**:
   * 스트리밍이 완료되면 사용자의 질문과 AI의 최종 답변(`full`), 출처 목록(`sources`)을 DB에 저장하고, 사용한 입출력 토큰 수를 `done` 이벤트로 전송합니다.

---

### 4.5 적응형 진단 & 커리큘럼 (`backend/services/tutor/`)

단순 질의응답 챗봇을 넘어 '개인 맞춤형 튜터'가 되도록 해주는 두 파일입니다.

* **[diagnose.py](file:///Users/chanjong/cs-rag-tutor/backend/services/tutor/diagnose.py) (적응형 레벨 테스트)**:
  * 과목별로 총 5문제의 4지선다 객관식을 출제합니다.
  * 첫 문제는 `medium` 난이도로 시작하며([start, L22-L25](file:///Users/chanjong/cs-rag-tutor/backend/services/tutor/diagnose.py#L22-L25)), **정답을 맞히면 한 단계 높은 난이도(`hard`), 틀리면 한 단계 낮은 난이도(`easy`)** 문제를 실시간으로 생성해 출제합니다([submit, L37-L39](file:///Users/chanjong/cs-rag-tutor/backend/services/tutor/diagnose.py#L37-L39)).
  * 5문제가 끝나면 난이도별 가중치(`easy: 1점`, `medium: 2점`, `hard: 3점`, 만점 15점)를 합산하여 `0~5점: beginner`, `6~10점: intermediate`, `11~15점: advanced`로 레벨을 판정하고, 틀린 문제의 토픽(`weak`)을 모아 반환합니다([finish, L45-L49](file:///Users/chanjong/cs-rag-tutor/backend/services/tutor/diagnose.py#L45-L49)).
* **[curriculum.py](file:///Users/chanjong/cs-rag-tutor/backend/services/tutor/curriculum.py) (4주 커리큘럼 생성)**:
  * 진단된 레벨과 취약 토픽 목록을 바탕으로 주차별 학습 목표(`goal`), 세부 주제(`topics`), 자가 점검 질문(`check`)이 담긴 4주 학습 계획 JSON을 생성합니다.

---

### 4.6 LLM 어댑터 & 설정 (`backend/core/`)

* **[core/llm.py](file:///Users/chanjong/cs-rag-tutor/backend/core/llm.py)**: **어댑터 패턴으로 구현된 범용 LLM 클라이언트**입니다.
  * 초기 설계에서는 Anthropic Claude SDK(`client.messages.create`, `aclient.messages.stream`)를 기준으로 비즈니스 로직([chain.py](file:///Users/chanjong/cs-rag-tutor/backend/services/tutor/chain.py), [diagnose.py](file:///Users/chanjong/cs-rag-tutor/backend/services/tutor/diagnose.py), [curriculum.py](file:///Users/chanjong/cs-rag-tutor/backend/services/tutor/curriculum.py))을 작성했습니다.
  * 이후 OpenAI, Google Gemini, Groq 등 **OpenAI 호환 규격(`/chat/completions`)을 쓰는 어떤 모델로든 호출부 코드 수정 없이 갈아끼울 수 있도록**, 내부적으로는 `httpx`를 사용해 OpenAI 형식으로 통신하면서 외부 인터페이스는 기존 형태를 그대로 유지했습니다.
  * 특히 스트리밍 시 `stream_options: {"include_usage": True}`([L33](file:///Users/chanjong/cs-rag-tutor/backend/core/llm.py#L33))를 켜두어, 스트리밍 응답에서도 정확한 토큰 사용량(`input_tokens`, `output_tokens`)을 추적할 수 있습니다.
* **[core/config.py](file:///Users/chanjong/cs-rag-tutor/backend/core/config.py)**: Pydantic Settings를 통해 `.env` 환경변수를 읽어들입니다.
  * **비용 및 품질 통제 파라미터 ([L19-L25](file:///Users/chanjong/cs-rag-tutor/backend/core/config.py#L19-L25))**:
    * `free_daily_quota = 5`: 무료 유저 일일 질문 5회 제한
    * `free_max_tokens = 600` / `paid_max_tokens = 1500`: 등급별 최대 답변 길이 제한
    * `history_turns = 6`: 최근 6턴의 대화만 포함해 입력 토큰 비용 절감
    * `top_k = 6`: 하이브리드 검색에서 가져올 참고 자료 조각 수
    * `min_similarity = 0.35`: 참고 자료가 질문과 관련 있다고 인정할 최소 코사인 유사도

---

### 4.7 평가 시스템 (`backend/eval/`) 및 프론트엔드 (`app/lib/`)

* **[eval/run_eval.py](file:///Users/chanjong/cs-rag-tutor/backend/eval/run_eval.py) & [golden_set.json](file:///Users/chanjong/cs-rag-tutor/backend/eval/golden_set.json)**:
  * RAG 파이프라인에서 청킹 크기, 프롬프트, 또는 `top_k` 설정을 바꿨을 때 답변 품질이 좋아졌는지 나빠졌는지 숫자로 확인하기 위한 **자동 채점 스크립트**입니다.
  * 모범 질문(`q`)을 던져 답변에 필수 핵심 키워드(`must_include`)가 모두 들어있는지(**정답 포함률**)와 출처(`sources`)가 정상 첨부되었는지(**출처 첨부율**)를 자동으로 측정합니다.
* **[app/lib/api.dart](file:///Users/chanjong/cs-rag-tutor/app/lib/api.dart) & [screens/chat_screen.dart](file:///Users/chanjong/cs-rag-tutor/app/lib/screens/chat_screen.dart)**:
  * Flutter 웹/앱 클라이언트입니다. [api.dart](file:///Users/chanjong/cs-rag-tutor/app/lib/api.dart#L42-L67)의 `Api.chat()`이 백엔드의 SSE(`text/event-stream`) 응답을 줄 단위로 파싱하여 스트림으로 흘려보내면, [chat_screen.dart](file:///Users/chanjong/cs-rag-tutor/app/lib/screens/chat_screen.dart#L43-L55)에서 실시간으로 마크다운 말풍선을 업데이트하고 하단에 클릭 가능한 위키백과 출처 링크를 렌더링합니다.

---

## 5. 프레임워크 없이 직접 구현한 RAG(Framework-free)의 장단점 분석

보통 RAG 입문 예제들은 LangChain이나 LlamaIndex 같은 LLM 프레임워크를 사용합니다. 프레임워크를 쓰는 것을 **"만능 밀키트로 요리하는 것"**에 비유한다면, 이 프로젝트처럼 순수 Python과 SQL로 직접 구현하는 방식은 **"신선한 재료를 사서 직접 칼질하고 양념 비율을 맞춰 요리하는 것"**과 같습니다.

> [!NOTE]
> **이 프로젝트가 훌륭한 RAG 학습 교재인 이유**
> 외부 체인 프레임워크 없이 순수 Python과 SQL만으로 약 500줄 안에 실전 프로덕션 RAG의 4대 핵심 기법을 모두 투명하게 구현하고 있습니다:
> 1. **문맥을 보존하는 섹션 경계 기반 청킹** ([wiki_crawler.py](file:///Users/chanjong/cs-rag-tutor/backend/services/indexing/wiki_crawler.py#L44-L62))
> 2. **의미 검색(pgvector HNSW) + 키워드 검색(Postgres FTS)을 결합한 하이브리드 검색과 RRF 랭킹** ([hybrid.py](file:///Users/chanjong/cs-rag-tutor/backend/services/retrieval/hybrid.py#L23-L37))
> 3. **유사도 임계값(`min_similarity`)을 통한 환각 방지 안전장치 및 번호 매기기 출처 인용** ([chain.py](file:///Users/chanjong/cs-rag-tutor/backend/services/tutor/chain.py#L34-L45))
> 4. **학습자 수준별 동적 프롬프트 주입과 실시간 SSE 스트리밍** ([chain.py](file:///Users/chanjong/cs-rag-tutor/backend/services/tutor/chain.py#L37-L55))

---

### 5.1 프레임워크 없이 직접 구현했을 때의 장점 (Pros)

#### ① 내부 동작이 100% 투명해서 디버깅이 쉽습니다 (No Black-box)
* **프레임워크 사용 시**: 검색 결과가 이상하거나 LLM이 엉뚱한 답을 할 때, 프레임워크 내부 객체가 도대체 어떤 SQL을 날렸고 프롬프트를 어떻게 합쳤는지 찾으려면 라이브러리 소스 코드를 5~6단계나 파고들어야 합니다.
* **현재 프로젝트**:
  * 어떤 SQL로 검색하는지 궁금하면 [hybrid.py](file:///Users/chanjong/cs-rag-tutor/backend/services/retrieval/hybrid.py#L7-L20)의 `VEC_SQL`, `FTS_SQL` 10줄만 보면 바로 알 수 있습니다.
  * LLM에게 실제로 들어가는 문자열이 궁금하면 [chain.py](file:///Users/chanjong/cs-rag-tutor/backend/services/tutor/chain.py#L41)의 `f"[참고 자료]\n{format_context(hits)}\n\n[질문]\n{question}"` 한 줄에서 끝납니다.
  * 문제가 생겼을 때 **어디를 고쳐야 할지 1분 안에 찾을 수 있습니다.**

#### ② 내 서비스에 딱 맞는 세밀한 제어가 훨씬 쉽습니다
프레임워크는 '표준적인 흐름'에는 편하지만, 조금만 우리 서비스만의 독특한 규칙을 넣으려 하면 오히려 프레임워크와 싸워야 합니다.
* [chain.py](file:///Users/chanjong/cs-rag-tutor/backend/services/tutor/chain.py#L28-L63)의 흐름을 보면:
  1. 무료 유저 일일 5회 한도 체크 → 초과 시 `error` 이벤트 전송 후 즉시 중단
  2. 검색 결과의 최대 유사도가 `0.35` 미만이면 → `notice` 이벤트(*"유사도가 낮아 일반 지식 위주로 답합니다"*) 전송
  3. 답변 생성 전에 → `sources` 이벤트(출처 목록) 먼저 전송
  4. 글자 스트리밍(`token`) 완료 후 → DB 저장 및 `done` 이벤트(토큰 사용량) 전송
* 이처럼 **하나의 SSE 스트림 안에서 여러 종류의 커스텀 이벤트를 원하는 순서대로 쏴주는 로직**은 프레임워크의 고정된 체인(Chain) 구조를 쓰면 구현하기가 꽤 까다롭지만, 순수 Python 제너레이터(`yield`)로 짜면 30줄 만에 깔끔하게 구현됩니다.

#### ③ 가볍고 빠르며, 라이브러리 버전 충돌 지옥에서 자유롭습니다
* 거대 프레임워크를 설치하면 수십 개의 하위 패키지가 딸려 오고, 버전이 바뀔 때마다 함수 이름이 바뀌거나 기존 코드가 깨지는 일(Breaking Changes)이 빈번합니다.
* 반면 이 프로젝트의 [requirements.txt](file:///Users/chanjong/cs-rag-tutor/backend/requirements.txt)는 웹 서버(`fastapi`), DB(`sqlalchemy`, `pgvector`), HTTP 통신(`httpx`) 등 **절대 잘 변하지 않는 기본 라이브러리 10개 남짓**만 사용합니다. 서버 용량도 작고, 불필요한 중간 변환 오버헤드가 없어 실행 속도도 빠릅니다.

#### ④ RAG의 밑바닥 원리를 제대로 배울 수 있습니다
* 프레임워크의 고수준 함수 한 줄만 호출해 본 개발자는 RRF 수식이 뭔지, HNSW 인덱스가 어떻게 걸리는지 모른 채 넘어가기 쉽습니다.
* 이 코드는 청킹([wiki_crawler.py](file:///Users/chanjong/cs-rag-tutor/backend/services/indexing/wiki_crawler.py#L44-L62))부터 RRF 점수 계산([hybrid.py](file:///Users/chanjong/cs-rag-tutor/backend/services/retrieval/hybrid.py#L29-L36))까지 직접 수식과 SQL로 작성되어 있어, **RAG의 핵심 동작 원리를 체득하는 데 최고의 구조**입니다.

---

### 5.2 프레임워크 없이 직접 구현했을 때의 단점 (Cons)

#### ① 새로운 데이터 소스나 파서를 추가할 때 직접 다 짜야 합니다 ("바퀴의 재발명")
* **현재 상태**: 지금은 위키백과 API([wiki_crawler.py](file:///Users/chanjong/cs-rag-tutor/backend/services/indexing/wiki_crawler.py))만 다루기 때문에 정규식 몇 줄로 청킹이 끝났습니다.
* **확장 시 문제**: 만약 향후 **"전공 서적 PDF 파일, 워드 문서, 노션 페이지, 유튜브 자막도 다 넣자!"**라고 요구사항이 커지면, 각 파일 형식을 읽고 표나 이미지를 처리하는 파서(Loader)와 청킹 로직을 직접 구현해야 합니다. 반면 LangChain이나 LlamaIndex에는 수백 가지 문서 로더(`PyPDFLoader`, `NotionPageReader` 등)가 이미 만들어져 있어 바로 가져다 쓸 수 있습니다.

#### ② 모델이나 벡터 DB를 다른 종류로 교체할 때 손이 갑니다
* [core/llm.py](file:///Users/chanjong/cs-rag-tutor/backend/core/llm.py)에서 OpenAI 호환 API들을 하나로 묶어두긴 했지만, 만약 API 규격이 완전히 다른 모델이나 새로운 기능(예: Tool Calling, 구조화된 JSON 스키마 강제 등)을 쓰려면 HTTP 요청/응답 파싱 코드를 직접 수정해야 합니다.
* 마찬가지로 벡터 DB를 PostgreSQL(`pgvector`)에서 Pinecone이나 Qdrant로 바꾸려면 [hybrid.py](file:///Users/chanjong/cs-rag-tutor/backend/services/retrieval/hybrid.py)의 SQL을 해당 DB 전용 API 코드로 새로 작성해야 합니다.

#### ③ 모니터링(Langfuse 등)이나 부가 기능을 직접 심어야 합니다
* [계획서 RAG+Langfuse.md](file:///Users/chanjong/cs-rag-tutor/docs/계획서%20RAG+Langfuse.md#L84-L96)에 나와 있는 설계 고민이 바로 이 단점의 대표적인 예시입니다.
* 프레임워크를 쓰면 `CallbackHandler` 한 줄만 끼워 넣어도 *"검색에 몇 초 걸렸고, 프롬프트에 토큰이 몇 개 쓰였는지"* 자동으로 Langfuse에 기록됩니다.
* 하지만 직접 구현한 코드에서는 [core/llm.py](file:///Users/chanjong/cs-rag-tutor/backend/core/llm.py)의 `_Messages.create`와 `_AsyncStream.__aexit__`, 그리고 [hybrid.py](file:///Users/chanjong/cs-rag-tutor/backend/services/retrieval/hybrid.py)에 **개발자가 직접 시작/종료 추적 코드(Span)를 심어주어야 하며**, 스트리밍 도중 클라이언트가 연결을 끊었을 때 스팬이 누수되지 않도록 `finally` 처리도 직접 챙겨야 합니다.

#### ④ 고급 RAG 기법 도입 시 직접 구현 부담이 있습니다
* 향후 검색 품질을 더 높이기 위해 **Re-ranking**(검색된 후보를 교차 인코더 모델로 재정렬), **Multi-Query**(질문을 여러 각도로 변형해 검색), **Self-RAG**(답변 품질을 스스로 평가해 재검색) 같은 고급 기법을 도입하려 할 때, 프레임워크가 제공하는 기성품 모듈이 없으므로 로직을 직접 설계하고 코딩해야 합니다.

---

### 5.3 비교 요약표 및 결론

| 비교 항목 | LLM 프레임워크 사용 (LangChain 등) | 프레임워크 없이 직접 구현 (현재 프로젝트) |
| :--- | :--- | :--- |
| **초기 개발 속도** | 매우 빠름 (레고 블록 조립하듯 구현) | 기본 뼈대(HTTP, SQL, 청킹)를 직접 짜야 함 |
| **코드 이해도 & 디버깅** | 내부가 숨겨져 있어 에러 원인 파악이 어려움 | **모든 SQL과 프롬프트가 눈에 보여 디버깅이 매우 쉬움** |
| **맞춤형 기능 구현** | 프레임워크 구조에 맞지 않으면 우회하기 힘듦 | **원하는 비즈니스 로직(쿼터, 커스텀 SSE 등) 자유자재 구현** |
| **유지보수 안정성** | 잦은 라이브러리 업데이트로 코드가 깨지기 쉬움 | **표준 라이브러리 위주라 한 번 짜두면 고장 날 일이 거의 없음** |
| **다양한 문서(PDF 등) 확장** | 이미 만들어진 수백 개 플러그인 즉시 활용 가능 | 파일 포맷별 파서를 직접 붙이고 다듬어야 함 |
| **관측(Langfuse) 연동** | 플러그인 1~2줄로 자동 추적 | 각 함수(`llm.py`, `hybrid.py`)에 직접 추적 코드를 심어야 함 |

> [!TIP]
> **결론: 이 프로젝트의 아키텍처 선택은 적절했을까요?**
> **매우 영리하고 실용적인 선택입니다.** 이 프로젝트는 데이터 소스가 **위키백과 하나**로 명확하고, 검색 저장소도 **PostgreSQL(`pgvector`) 하나**로 고정되어 있으며, **SSE 스트리밍과 수준별 튜터링이라는 뚜렷한 맞춤 규칙**을 가지고 있습니다. 이런 상황에서 무거운 프레임워크를 쓰지 않고 약 500줄의 깔끔한 Python 코드로 직접 구현한 덕분에 **코드가 읽기 쉽고, 속도가 빠르며, 유지보수하기 좋은 아키텍처**가 완성되었습니다.

---

## 6. 프로젝트 탄생 배경과 아키텍처 비하인드 스토리

프로젝트 내 설계 문서들([PRD.md](file:///Users/chanjong/cs-rag-tutor/docs/archive/PRD.md), [계획서 RAG+Langfuse.md](file:///Users/chanjong/cs-rag-tutor/docs/계획서%20RAG+Langfuse.md), [핸드오프 클라우드세션.md](file:///Users/chanjong/cs-rag-tutor/docs/archive/핸드오프%20클라우드세션.md))과 남겨진 흔적 파일([core/anthropic.py](file:///Users/chanjong/cs-rag-tutor/backend/core/anthropic.py))을 살펴보면, **"왜 하필 이런 구조로 코드가 작성되었는가?"**에 대한 현실적인 협업·개발 배경 3가지가 그대로 드러납니다.

### 6.1 Flutter 앱 개발자와의 명확한 역할 분담 및 API 키 보안
* [PRD.md](file:///Users/chanjong/cs-rag-tutor/docs/archive/PRD.md#L11-L14)의 핵심 목표는 **"기존 스택인 Flutter 앱과 REST API로 연동 가능한 구조를 하루 안에 완성"**하는 것이었습니다.
* 만약 백엔드 서버 없이 **Flutter 앱 코드 안에 LLM API 키(`sk-...`)를 직접 넣어서 배포**한다면, 이는 손님들에게 나눠주는 도시락 상자 바닥에 비밀번호 없는 법인 신용카드 번호를 적어서 전국에 뿌리는 것과 같습니다.
  1. **앱 설치 파일 역공학(디컴파일)**: 웹 브라우저 개발자 도구(`F12`)나 모바일 앱 디컴파일 도구를 쓰면 앱 안에 적힌 문자열(`sk-`, `AIza`, `pa-`)이 단 몇 초 만에 그대로 추출됩니다.
  2. **네트워크 패킷 감청**: 코드 안에서 키를 아무리 암호화해 숨겨도, 앱이 LLM 서버로 요청을 보낼 때는 HTTP 헤더(`Authorization: Bearer ...`)에 진짜 키가 평문으로 실려 나가므로 프록시 툴이나 브라우저 `Network` 탭에서 즉시 노출됩니다.
  3. **요금 폭탄 및 쿼터 무력화**: 해커들의 자동화 봇에 키가 탈취되면 하룻밤 사이에 수백만 원의 과금이 발생할 수 있으며, 무료 유저 일일 5회 제한([chain.py#L29](file:///Users/chanjong/cs-rag-tutor/backend/services/tutor/chain.py#L29)) 같은 비즈니스 규칙도 완전히 무력화됩니다.
* 따라서 배포되는 Flutter 앱 설정([app/lib/config.dart](file:///Users/chanjong/cs-rag-tutor/app/lib/config.dart))에는 **오직 백엔드 서버 주소(`http://localhost:8000`)만 두고 비밀 키는 단 한 글자도 넣지 않았으며**, 진짜 API 키는 외부에서 접근할 수 없는 백엔드 서버의 `.env`([backend/core/config.py](file:///Users/chanjong/cs-rag-tutor/backend/core/config.py))에만 안전하게 보관하도록 분리했습니다.

### 6.2 "당일 만료되는 \$100 크레딧"에서 "범용 LLM 어댑터"로의 전환
현재 호출되지 않는 [core/anthropic.py](file:///Users/chanjong/cs-rag-tutor/backend/core/anthropic.py) 파일(11줄)에 이 프로젝트의 중요한 역사가 담겨 있습니다.

1. **최초 시작 ([PRD.md#L12](file:///Users/chanjong/cs-rag-tutor/docs/archive/PRD.md#L12))**:
   프로젝트 첫날의 목표는 **"오늘 만료되는 Anthropic(Claude) API 크레딧 \$100 내에서 MVP 구현"**이었습니다. 그래서 처음에는 공식 `anthropic` SDK를 쓰는 [core/anthropic.py](file:///Users/chanjong/cs-rag-tutor/backend/core/anthropic.py)를 만들고, 그에 맞춰 [chain.py](file:///Users/chanjong/cs-rag-tutor/backend/services/tutor/chain.py), [diagnose.py](file:///Users/chanjong/cs-rag-tutor/backend/services/tutor/diagnose.py), [curriculum.py](file:///Users/chanjong/cs-rag-tutor/backend/services/tutor/curriculum.py)를 전부 작성했습니다.
2. **환경 변화 ([계획서 RAG+Langfuse.md#L7](file:///Users/chanjong/cs-rag-tutor/docs/계획서%20RAG+Langfuse.md#L7))**:
   크레딧 만료 이후, 다른 협업자나 실행 환경에서 **무료 Gemini API, OpenAI API, 혹은 각자 보유한 다른 LLM API 키**로 프로젝트를 구동해야 하는 상황이 생겼습니다.
3. **해결책 ([core/llm.py](file:///Users/chanjong/cs-rag-tutor/backend/core/llm.py#L1-L6) 위장 어댑터의 탄생)**:
   이미 완성해 둔 RAG 체인 코드 6곳을 새로 다 뜯어고치면 기존 코드가 깨질 위험이 크므로, **겉모습은 Anthropic SDK(`client.messages.create`)인 척하면서 내부적으로는 OpenAI 호환 API로 통신하는 [core/llm.py](file:///Users/chanjong/cs-rag-tutor/backend/core/llm.py) 어댑터**를 직접 만든 것입니다.
   * 덕분에 **누가 어떤 LLM API(Gemini, OpenAI, Groq, OpenRouter 등)를 가져와서 붙이더라도 `.env`의 `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY` 세 줄만 바꾸면 서버 코드를 단 한 줄도 고치지 않고 바로 동작**하게 되었습니다.

### 6.3 두 개의 독립 프로젝트(`cs-rag-tutor` & `playlist-bot`) 동시 개발
* [PRD.md](file:///Users/chanjong/cs-rag-tutor/docs/archive/PRD.md#L7)와 [핸드오프 문서](file:///Users/chanjong/cs-rag-tutor/docs/archive/핸드오프%20클라우드세션.md#L22-L24)를 보면, 당시 **'동영상 재생목록 추천 봇(`playlist-bot`)'**과 이 **'CS RAG 튜터(`cs-rag-tutor`)'** 두 개의 서비스를 동시에 구축했습니다.
* 두 프로젝트가 바이트 단위로 동일한 [core/llm.py](file:///Users/chanjong/cs-rag-tutor/backend/core/llm.py) 파일 하나를 복사해서 공유하도록 설계했기 때문에, 무거운 외부 LLM 프레임워크에 의존하지 않고 **파일 하나만 복사해 넣으면 어느 백엔드에서든 즉시 LLM 호출과 스트리밍이 가능한 초경량 구조**를 선택하게 된 것입니다.

---

## 7. 현재 프로젝트에 LangChain 프레임워크를 도입한다면? (매핑 및 활용 가이드)

현재 프로젝트는 RAG의 각 단계가 역할별로 잘 분리되어 있어, 각 파일이 **LangChain의 어떤 부품(클래스)에 해당하는지 1:1로 대조**해 보면 향후 필요할 때 원하는 부분만 쉽게 LangChain으로 대체하거나 확장할 수 있습니다.

### 7.1 내 프로젝트 파일 vs LangChain 부품 1:1 매핑표

| 현재 프로젝트 파일 | 현재 직접 구현한 역할 | 대응하는 LangChain 모듈 |
| :--- | :--- | :--- |
| [wiki_crawler.py](file:///Users/chanjong/cs-rag-tutor/backend/services/indexing/wiki_crawler.py) | 위키백과 API 크롤링 + 정규식으로 섹션 단위 자르기 | `WikipediaLoader` + `RecursiveCharacterTextSplitter` |
| [embedder.py](file:///Users/chanjong/cs-rag-tutor/backend/services/indexing/embedder.py) | Voyage API / 로컬 BGE-M3로 1024차원 벡터 생성 | `VoyageAIEmbeddings` / `HuggingFaceEmbeddings` |
| [hybrid.py](file:///Users/chanjong/cs-rag-tutor/backend/services/retrieval/hybrid.py) | `VEC_SQL` + `FTS_SQL` 실행 후 RRF 수식(`1/(60+rank)`) 계산 | `PGVector` + `EnsembleRetriever` *(RRF 공식 내장)* |
| [core/llm.py](file:///Users/chanjong/cs-rag-tutor/backend/core/llm.py) | `httpx`로 직접 `/chat/completions` 호출 및 스트리밍 파싱 | `ChatOpenAI` *(또는 `ChatGoogleGenerativeAI`)* |
| [prompts.py](file:///Users/chanjong/cs-rag-tutor/backend/services/tutor/prompts.py) | 파이썬 `str.format()`으로 `{level_style}` 주입 | `ChatPromptTemplate.from_messages(...)` |
| [chain.py](file:///Users/chanjong/cs-rag-tutor/backend/services/tutor/chain.py) | 검색 → 프롬프트 조립 → 스트리밍 루프 연결 | **LCEL 파이프라인** (`prompt \| llm \| StrOutputParser()`) |
| [diagnose.py](file:///Users/chanjong/cs-rag-tutor/backend/services/tutor/diagnose.py) | 응답 텍스트에서 `{`와 `}` 위치를 찾아 `json.loads()` | `llm.with_structured_output()` *(Pydantic 스키마 강제)* |

---

### 7.2 코드 비교 예시 (현재 순수 Python vs LangChain 적용 시)

#### ① LLM 스트리밍 & Langfuse 자동 연동 ([core/llm.py](file:///Users/chanjong/cs-rag-tutor/backend/core/llm.py) + [chain.py](file:///Users/chanjong/cs-rag-tutor/backend/services/tutor/chain.py))
123줄의 [core/llm.py](file:///Users/chanjong/cs-rag-tutor/backend/core/llm.py)와 수동 스팬 계측 대신, LangChain의 `ChatOpenAI`와 `CallbackHandler`를 조합하면 아래와 같이 간결해집니다.

```python
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langfuse.callback import CallbackHandler

# 1. LLM 및 Langfuse 자동 추적기 준비 (.env의 LANGFUSE 키 자동 인식)
llm = ChatOpenAI(
    model=settings.llm_model,
    api_key=settings.llm_api_key,
    base_url=settings.llm_base_url,
    streaming=True,
)
langfuse_handler = CallbackHandler()

# 2. LCEL 체인 조립 (프롬프트 | LLM)
prompt = ChatPromptTemplate.from_messages([
    ("system", TUTOR_SYSTEM),
    ("placeholder", "{history}"),
    ("human", "[참고 자료]\n{context}\n\n[질문]\n{question}"),
])
tutor_chain = prompt | llm

# 3. chain.py 내부 스트리밍 루프 (토큰·비용·지연시간이 Langfuse에 자동 기록됨)
async for chunk in tutor_chain.astream(
    {
        "level_style": LEVEL_STYLE[level],
        "subject_label": SUBJECT_LABELS[subject],
        "history": messages,
        "context": format_context(hits),
        "question": question,
    },
    config={"callbacks": [langfuse_handler]},
):
    yield {"event": "token", "data": chunk.content}
```

#### ② 객관식 진단 문제 & 커리큘럼 JSON 파싱 안정화 ([diagnose.py](file:///Users/chanjong/cs-rag-tutor/backend/services/tutor/diagnose.py#L11-L19))
현재는 `txt[txt.find("{"):txt.rfind("}") + 1]`로 문자열을 직접 자르고 있지만, LangChain의 `with_structured_output`을 쓰면 LLM이 반드시 지정된 Pydantic 클래스 구조로만 응답하도록 강제할 수 있습니다.

```python
from pydantic import BaseModel

class QuizQuestion(BaseModel):
    question: str
    options: list[str]
    answer: int
    topic: str

# JSON 문법 오류 걱정 없이 즉시 파이썬 객체로 반환
structured_llm = llm.with_structured_output(QuizQuestion)
q = structured_llm.invoke(f"과목: {SUBJECT_LABELS[subject]}, 난이도: {difficulty}")
```

---

### 7.3 기존 코드를 유지하면서 LangChain을 부분 도입하는 3단계 추천 전략

이미 완성된 FastAPI + SSE 구조([routers/rag.py](file:///Users/chanjong/cs-rag-tutor/backend/routers/rag.py))와 PostgreSQL 하이브리드 검색([hybrid.py](file:///Users/chanjong/cs-rag-tutor/backend/services/retrieval/hybrid.py))을 다 허물고 새로 짤 필요 없이, **앞으로 기능을 확장할 때 아래 3곳에 부분 도입(하이브리드 활용)**하는 것이 가장 효율적입니다.

1. **위키백과 외에 PDF 교재·기출문제를 추가할 때 (`services/indexing/`)**:
   * [PRD.md#L264](file:///Users/chanjong/cs-rag-tutor/docs/archive/PRD.md#L264)의 멀티 소스 확장 단계에서 PDF나 마크다운 파서를 직접 만드는 대신, LangChain의 `PyPDFLoader`와 `RecursiveCharacterTextSplitter`로 문서를 쪼갠 뒤 기존 [loader.py](file:///Users/chanjong/cs-rag-tutor/backend/services/indexing/loader.py)를 통해 `chunks` 테이블에 적재합니다.
2. **진단([diagnose.py](file:///Users/chanjong/cs-rag-tutor/backend/services/tutor/diagnose.py)) 및 커리큘럼([curriculum.py](file:///Users/chanjong/cs-rag-tutor/backend/services/tutor/curriculum.py))의 JSON 안정성 확보**:
   * 스트리밍이 필요 없는 단발성 JSON 생성 함수들에 `with_structured_output()`을 도입해 파싱 에러를 원천 차단합니다.
3. **검색 고도화(Multi-Query, Re-ranking) 실험 시**:
   * 기본 하이브리드 검색 구축이 끝난 뒤 [eval/run_eval.py](file:///Users/chanjong/cs-rag-tutor/backend/eval/run_eval.py) 점수를 더 높이고 싶을 때, LangChain의 `MultiQueryRetriever`(질문 다각화)나 `ContextualCompressionRetriever`(Re-ranker)를 검색 앞단에 연결해 품질을 개선할 수 있습니다.
