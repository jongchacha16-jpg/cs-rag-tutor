# PRD: 동영상 재생목록 봇 & CS RAG 튜터

Sep 18, 2026 · @종차차

## Overview

두 개의 독립적인 LLM 기반 서비스를 Python FastAPI 백엔드 위에 동시에 구축한다. 하나는 멀티 플랫폼 동영상 재생목록을 태그 기반으로 관리·추천하는 봇이고, 다른 하나는 Wikipedia CS 문서를 기반으로 사용자 수준을 진단한 뒤 튜터형으로 대화하는 RAG 시스템이다.

**목표**

- 튜터를 메인, 영상을 모듈로 둔 공통 FastAPI 뼈대를 하루 안에 완성
- Anthropic API 크레딧($100, 오늘 만료) 내에서 MVP 구현
- Flutter 앱과 REST API로 연동 가능한 구조 확보
- Railway/Render 서버 배포까지 완료

## 사업성·수익성 분석

분석 결론은 "프로젝트 2 메인, 프로젝트 1 통합"이었으나, 사용자 결정으로 두 프로젝트를 독립 제품으로 유지한다. 프로젝트 1은 원래 스펙(모든 플랫폼, 사용자 태그, 재생목록)으로 복원하되 스크래핑은 제거하고 공식 oEmbed로 대체한다. 아래 평가는 참고용으로 남긴다.

### 프로젝트별 평가 (5점 만점)

| 항목 | 재생목록 봇 | CS 튜터 | 판단 근거 |
| --- | --- | --- | --- |
| 시장 규모 | 2 | 4 | 에드테크·코딩 교육은 명확한 지불 의사 존재, 재생목록 관리는 무료 대체재 다수 |
| 차별화 | 2 | 3 | 멀티플랫폼 재생목록은 YouTube·Plex·Raindrop과 겹침, 튜터는 진단→커리큘럼이 차별점 |
| 법적 리스크 | 1 | 4 | yt-dlp 스크래핑은 YouTube ToS 위반, 앱스토어 리젝 사유 |
| 수익화 경로 | 2 | 4 | 재생목록은 광고 외 전환 어려움, 튜터는 구독·B2B 명확 |
| 데이터 해자 | 2 | 4 | 학습 진도·오답 데이터는 축적될수록 개인화 정확도 상승 |
| 원가 구조 | 4 | 3 | 재생목록은 LLM 호출 적음, 튜터는 세션당 토큰 비용 관리 필요 |
| **합계** | **13 / 30** | **22 / 30** |  |

### 수익 모델

| 모델 | 대상 | 가격(안) | 비고 |
| --- | --- | --- | --- |
| Freemium 구독 | 개인 학습자 | 무료: 일 5문답 / 유료: 월 ₩9,900 | 전환율 3\~5% 목표 |
| 시험 대비 패키지 | 정보처리기사·코딩테스트 준비생 | ₩29,000 / 6주 | 국내 특화 차별점 |
| B2B 라이선스 | 부트캠프·대학 학과 | 좌석당 월 ₩5,000 | 진도 대시보드 제공 |
| 강의 영상 큐레이션 | 유료 구독자 | 구독 포함 | 프로젝트 1 기능을 여기에 흡수 |

### 유닛 이코노믹스 (근사치)

튜터 세션 1회 = 검색 컨텍스트 약 6k + 대화 히스토리 2k 입력, 1k 출력 토큰으로 가정한다. 모델 단가는 선택 모델별로 달라 확정값은 아니지만, 중급 모델 기준 세션당 원가 ₩30\~60 수준으로 추정된다. 유료 사용자가 월 60세션을 쓰면 원가 ₩1,800\~3,600, 구독료 ₩9,900 대비 마진 60% 이상이 나온다. 무료 티어는 일 5문답으로 제한해 원가를 월 ₩1,000 이하로 묶는다.

### 핵심 리스크와 대응

| 리스크 | 영향 | 대응 |
| --- | --- | --- |
| ChatGPT·Claude 무료 대체 | 높음 | 진단→커리큘럼→진도 추적을 제품 코어로, 단순 Q&A 탈피 |
| Wikipedia 단일 소스의 낮은 신뢰성 | 중간 | 공식 문서·교과서 요약·기출문제로 소스 확장, 출처 인용 강제 |
| YouTube ToS 위반 | 높음 | yt-dlp 제거, 공식 YouTube Data API v3만 사용, 임베드 재생 |
| LLM 원가 폭증 | 중간 | 프롬프트 캐싱, 검색 결과 캐시, 무료 티어 쿼터 |
| 환각으로 인한 오답 교육 | 높음 | 답변마다 출처 청크 표기, 신뢰도 낮으면 유보 응답 |

### 투자 판단

1. 프로젝트 2를 메인 제품으로, 프로젝트 1은 "과목별 추천 강의 영상" 탭으로 축소 통합한다.
2. 첫 3개월 KPI: 가입 500명, 유료 전환 3%, 세션당 원가 ₩60 이하.
3. 위 KPI 달성 시 B2B(부트캠프) 파일럿 1곳 확보를 다음 라운드 조건으로 둔다.

## 기술 구현 분석

결론: 아키텍처 골격은 타당하지만 현재 설계대로면 오늘 안에 완성이 불가능한 항목이 셋 있다. Wikipedia CS 전체 인덱싱, 벡터 DB 이중화, 임베딩 모델 미확정이다. 인덱싱 범위 축소, pgvector 단일화, 임베딩 모델 확정으로 하루 실행 범위에 맞춘다.

### 아키텍처 평가

| 영역 | 현재 설계 | 문제 | 수정 |
| --- | --- | --- | --- |
| 문서 소스 | Wikipedia CS 카테고리 전체 | 하위 카테고리 포함 수만 문서, 크롤링·임베딩에 며칠 소요 | 핵심 6과목 × 상위 2단계 카테고리, 약 2,000문서로 시작 |
| 임베딩 모델 | text-embedding-3-small or Claude 임베딩 | Anthropic은 임베딩 API를 제공하지 않아 Claude 크레딧으로 임베딩 불가 | Voyage voyage-3(다국어) 또는 오픈소스 bge-m3(로컬, 한국어 질문 대응) |
| 벡터 DB | ChromaDB(로컬) + pgvector(서버) | 인덱스 이중 관리, 로컬·서버 검색 결과 불일치 | pgvector 단일, HNSW 인덱스, 로컬은 Docker Postgres |
| 검색 방식 | 벡터 유사도 Top-K만 | 고유명사·약어(TCP, B+tree) 검색 취약 | 하이브리드: pgvector + Postgres full-text(BM25 근사) RRF 결합 |
| 청킹 | 500 tokens / 50 overlap 고정 | Wikipedia 섹션 경계 무시 → 문맥 단절 | 섹션 단위 분할 후 800 tokens 상한, 제목 경로를 청크 메타에 포함 |
| 레벨 진단 | 5문항 정답 수 합산 | 문항 난이도 미반영, 찍기 오차 큼 | 난이도별 문항 풀, 정답 시 상위 난이도 출제(간이 적응형) |
| LLM 호출 | 매 요청 전체 컨텍스트 전송 | 원가·지연 누적 | 시스템 프롬프트·과목 컨텍스트 프롬프트 캐싱, 히스토리 최근 6턴 유지 |
| 스트리밍 | 명시 없음 | Flutter에서 첫 토큰 대기 길어짐 | FastAPI SSE + Flutter `http` 스트림 파싱 |
| YouTube API | 쿼터 10,000/일 | search.list는 100 units → 하루 100회 검색뿐 | 채널·재생목록 ID 기반 playlistItems.list(1 unit) 사용, 검색 최소화 |
| 평가 체계 | 없음 | 튜터 답변 품질 회귀 확인 불가 | 과목별 30문항 골든셋, 정답 포함 여부·출처 일치율 자동 채점 |

### 병목과 대응

| 병목 | 증상 | 대응 |
| --- | --- | --- |
| 임베딩 적재 시간 | 2,000문서 × 평균 8청크 = 16,000 벡터, API 배치 시 약 20\~40분 | 비동기 배치 100개 단위, 실패 청크 재시도 큐 |
| pgvector 검색 지연 | 16k 벡터는 IVFFlat·HNSW 없이도 100ms 내, 100k 넘으면 급증 | HNSW(m=16, ef\_construction=64) 미리 생성 |
| Railway 콜드스타트 | 무료 티어 슬립 후 첫 요청 5\~10초 | Hobby 플랜 또는 외부 헬스체크 핑 |
| Claude 응답 지연 | 컨텍스트 8k 입력 시 첫 토큰 1\~2초 | 프롬프트 캐싱 + 스트리밍으로 체감 지연 축소 |
| Flutter 임베드 플레이어 | iOS WebView 자동재생 제한 | youtube\_player\_iframe 패키지, 사용자 탭 후 재생 |

### 코드 구조 수정

```
backend/
├── main.py
├── routers/
│   ├── rag.py           # /rag/*
│   └── videos.py        # /videos/*
├── services/
│   ├── indexing/
│   │   ├── wiki_crawler.py   # 카테고리 트리 순회, 섹션 단위 청킹
│   │   ├── embedder.py       # Voyage/bge-m3 배치 임베딩
│   │   └── loader.py         # pgvector 적재, HNSW 생성
│   ├── retrieval/
│   │   └── hybrid.py         # 벡터 + full-text RRF
│   ├── tutor/
│   │   ├── diagnose.py       # 적응형 진단
│   │   ├── curriculum.py     # 커리큘럼 생성
│   │   └── chain.py          # 프롬프트 캐싱 RAG 체인, SSE
│   └── videos/
│       ├── youtube.py        # playlistItems 기반 인덱싱
│       └── tagger.py         # LLM 태그 분류
├── eval/
│   └── golden_set.json       # 과목별 30문항
└── core/
    ├── config.py
    └── anthropic.py
```

### 오늘 실행 가능 범위

| 항목 | 오늘 | 이후 |
| --- | --- | --- |
| 인덱싱 | 6과목 × 2,000문서, 하이브리드 검색 | 카테고리 확장, 공식 문서 추가 |
| 진단 | 과목당 난이도별 5문항 × 3레벨 = 15문항 LLM 생성 | 문항 풀 100개, 정답률 기반 난이도 보정 |
| 튜터 | 캐싱·스트리밍·출처 인용 | 오답 리포트, 시험 모드 |
| 영상 | 채널 3개 인덱싱, 태그 분류, 답변 첨부 | 커리큘럼 재생목록, 진도 추적 |
| Flutter | 진단 → 채팅 → 영상 카드 단일 플로우 | 결제, 대시보드 |
| 배포 | Railway + Supabase, 수동 배포 | GitHub Actions |

### 재생목록 봇 구현 분석

결론: 인덱싱이 없어 오늘 가장 빨리 동작 확인이 되는 프로젝트다. 리스크는 세 곳에 몰려 있다. oEmbed 미지원 플랫폼, 자동 태그의 일관성, 영상 수가 적을 때 추천 품질이다.

#### 플랫폼 커버리지

| 플랫폼 | 방식 | 상태 | 비고 |
| --- | --- | --- | --- |
| YouTube | 공식 oEmbed | 안정 | 제목·작성자·썸네일·iframe 제공, 설명문 없음 |
| Vimeo | 공식 oEmbed | 안정 | 설명문 포함, 태그 품질 가장 좋음 |
| TikTok | 공식 oEmbed | 안정 | 썸네일 URL 만료 짧음 → 서버에서 재요청 필요 |
| Dailymotion | 공식 oEmbed | 안정 |  |
| SoundCloud | 공식 oEmbed | 안정 | 음악 재생목록 용도 |
| Twitch | noembed 폴백 | 불안정 | VOD·클립은 Helix API(무료, 앱 토큰) 개별 구현 필요 |
| 네이버TV·카카오TV | noembed 폴백 | 미확인 | 실패 시 URL만 저장, 제목은 사용자 입력으로 대체 |
| Bilibili | noembed 폴백 | 미확인 |  |

설명문이 없는 플랫폼(YouTube 포함)은 제목만으로 태그를 뽑아 품질이 떨어진다. YouTube는 Data API v3 `videos.list`(1 unit)로 설명·카테고리·채널 태그를 보강하면 하루 10,000편까지 가능하다 (구현됨, YOUTUBE\_API\_KEY 선택).

#### 태그 품질과 정규화

| 문제 | 증상 | 대응 |
| --- | --- | --- |
| 동의어 난립 | "요리"·"쿠킹"·"레시피"가 따로 생성 | 신규 태그 임베딩과 기존 태그 유사도 ≥ 0.9면 기존 태그로 병합 (P2 → P1 승격 권장) |
| 언어 혼용 | 영어 제목 → 영어 태그 | 프롬프트에 "한국어 태그만" 명시, 기존 태그 목록을 예시로 주입 (구현됨) |
| 지나친 세분화 | "2024년 브이로그" 같은 일회성 태그 | 프롬프트 규칙으로 날짜·고유명사 금지 (구현됨), 태그당 영상 1개면 주기적으로 병합 후보 표시 |
| 사용자·자동 태그 충돌 | 사용자가 지운 태그가 다음 영상에서 재생성 | tags.source가 user인 삭제 이력을 블랙리스트로 유지 |

#### 추천 정확도

| 상황 | 문제 | 대응 |
| --- | --- | --- |
| 영상 10개 미만 | 유사도 순위가 의미 없음 | 추천 대신 "태그 더 붙이기" 유도, 추천은 20개부터 노출 |
| 태그 2\~3개뿐인 영상 | 벡터가 제목 임베딩과 다름없음 | 태그 벡터 = 태그 임베딩 평균 + 제목 임베딩 0.3 가중 혼합 |
| 같은 채널 편중 | 추천 5개가 한 작성자 | 작성자당 최대 2개 다양성 필터 |
| 콜드스타트(신규 사용자) | 라이브러리 없음 | 공개 큐레이션 재생목록 시드 3개 제공 |

#### 병목과 대응

| 병목 | 증상 | 대응 |
| --- | --- | --- |
| oEmbed 응답 지연 | 등록 API가 2\~5초 걸림 | 등록은 URL만 저장 후 202 반환, 메타·태그는 백그라운드 태스크, status 필드로 폴링 (구현됨) |
| 동적 재생목록 조회 | 전 영상 스캔 O(N) | 영상 500개 넘으면 video\_tags 조인 쿼리로 전환, 결과 5분 캐시 |
| 썸네일 만료 | TikTok·일부 플랫폼 URL 만료 | 썸네일을 Supabase Storage에 복사 (저작권상 캐시 목적 소형 이미지만) |
| LLM 호출 실패 | JSON 파싱 오류로 태그 0개 | 실패 시 재시도 1회, 그래도 실패면 사용자 태그만 저장 (구현됨) |

#### 오늘 실행 가능 범위

| 항목 | 오늘 | 이후 |
| --- | --- | --- |
| 플랫폼 | YouTube·Vimeo·TikTok·Dailymotion·SoundCloud | Twitch Helix, 네이버·카카오 개별 파서 |
| 태그 | 자동 6개 + 사용자 태그, 기존 태그 재사용 | 동의어 병합, 블랙리스트 |
| 재생목록 | 태그 조건 any/all + 수동 추가 | 순서 드래그, 공유 링크 |
| 추천 | 영상·재생목록 기준 Top-K + 이유 | 다양성 필터, 제목 가중 혼합, 시청 이력 |
| Flutter | URL 붙여넣기 → 카드 → 재생목록 화면 | webview 재생, 오프라인 캐시 |

## 프로젝트 1: 멀티플랫폼 재생목록 봇 (독립 제품, 복원)

사용자가 어떤 플랫폼의 영상 URL이든 등록하면 LLM이 태그를 자동 부여하고, 태그 조합으로 동적 재생목록을 만들며, 태그 벡터 유사도로 다음 영상을 추천한다. 메타데이터는 각 플랫폼 공식 oEmbed(실패 시 noembed 폴백)로만 가져오고 스크래핑·다운로드는 하지 않는다.

### 사업성 분석 반영 사항

- yt-dlp 제거 → oEmbed 표준. 앱스토어 심사·ToS 리스크 해소.
- 수익화 여지가 약하다는 분석은 유지. MVP 단계에서는 무료로 운영하고 리텐션 데이터를 먼저 본다.

### 기능 요구사항

| 기능 | 설명 | 우선순위 |
| --- | --- | --- |
| 영상 등록 | URL 입력 → 플랫폼 감지 → oEmbed로 제목·작성자·썸네일·임베드 HTML | P0 |
| 자동 태그 | LLM이 제목·작성자·플랫폼으로 태그 최대 6개 생성, 기존 사용자 태그 재사용 우선 | P0 |
| 태그 관리 | 사용자 태그 추가·삭제, 태그 전체 목록 | P0 |
| 동적 재생목록 | 태그 조건(any/all)으로 자동 구성 + 수동 추가 영상 | P0 |
| 태그 추천 | 영상 기준·재생목록 기준 태그 벡터 유사도 Top-K | P0 |
| 추천 이유 | LLM 한 줄 이유(선택, 5개당 호출 1회) | P1 |
| 플랫폼 확장 | oEmbed 미지원 플랫폼(Twitch·네이버) 개별 API | P1 |
| 태그 정규화 | 동의어 태그 임베딩 유사도 0.9 이상 자동 병합 | P2 |

### 아키텍처

```
Flutter 앱 (webview_flutter로 embed_html 렌더)
    ↕ REST API
FastAPI /videos, /playlists 라우터
    ├── 파서: 플랫폼 감지 → 공식 oEmbed → noembed 폴백
    ├── 태그 엔진: LLM 자동 태그 + 사용자 태그 → 태그 집합 임베딩
    ├── 추천 엔진: pgvector 코사인 유사도 (영상 / 재생목록 기준)
    └── PostgreSQL + pgvector
```

### DB 스키마

| 테이블 | 주요 컬럼 |
| --- | --- |
| videos | id, user\_id, platform, url, title, author, thumbnail, embed\_html, tag\_vector(1024) |
| tags | id, user\_id, name, source(auto/user) |
| video\_tags | video\_id, tag\_id |
| playlists | id, user\_id, name, filter\_tags(JSON), match(any/all) |
| playlist\_videos | playlist\_id, video\_id, position |

### API 엔드포인트

| Method | Path | 설명 |
| --- | --- | --- |
| POST | /videos | URL 등록 → oEmbed 메타 + 자동 태그 |
| GET | /videos | user\_id, tag, platform 필터 |
| PATCH | /videos/{id}/tags | 태그 추가·삭제 |
| GET | /videos/{id}/recommend | 영상 기준 추천 (why=true로 이유 포함) |
| GET | /videos/tags/all | 사용자 태그 전체 |
| POST | /playlists | 태그 조건 동적 재생목록 생성 |
| GET | /playlists/{id} | 수동 + 동적 멤버 조회 |
| POST / DELETE | /playlists/{id}/items | 수동 추가·제거 |
| GET | /playlists/{id}/recommend | 재생목록 태그 합집합 기준 추천 |

## 프로젝트 2: CS RAG 튜터 (독립 제품)

단순 Q&A 챗봇이 아니라 "진단 → 개인 커리큘럼 → 튜터링 → 진도·오답 추적" 루프를 제품 코어로 삼는다. Wikipedia는 기초 소스로만 쓰고, 수익이 나는 시험 대비(정보처리기사·코딩테스트) 콘텐츠를 추가해 무료 범용 챗봇과 차별화한다.

### 수정 근거

- 범용 LLM 무료 Q&A와 경쟁하면 지불 의사가 생기지 않는다. 지불 근거는 "내 수준에 맞는 경로"와 "진도 데이터"다.
- Wikipedia만으로는 출처 신뢰도와 한국어 시험 대비 커버리지가 부족하다.
- 오답·질문 로그는 축적될수록 개인화 정확도가 오르는 데이터 해자가 된다.

### 기능 요구사항

| 기능 | 설명 | 우선순위 | 티어 |
| --- | --- | --- | --- |
| 레벨 진단 Q&A | 과목별 5문항 적응형 객관식 → 초급/중급/고급 | P0 | 무료 |
| 과목 선택·커리큘럼 | 레벨 확정 후 과목 선택 → 주차별 학습 경로 자동 생성 | P0 | 무료(1과목) |
| RAG 튜터 대화 | 벡터 검색 → 출처 청크 인용 → 수준별 설명 + 확인 질문 | P0 | 무료 일 5회 |
| 오답·진도 추적 | 세션별 이해도 점수, 취약 주제 리포트 | P0 | 유료 |
| 시험 대비 모드 | 정보처리기사·코딩테스트 기출 유형 문제 생성·해설 | P1 | 유료 |
| 강의 영상 첨부 | CS 강의 YouTube 채널 인덱싱 후 답변에 첨부 (프로젝트 1과 별개) | P1 | 유료 |
| 멀티 소스 인덱싱 | Wikipedia + 공식 문서(Python, PostgreSQL 등) + 오픈 교재 | P1 | — |
| B2B 대시보드 | 반 단위 진도·취약 주제 집계 | P2 | B2B |

### RAG 파이프라인

```
[오프라인 인덱싱]
Wikipedia CS 카테고리
    → 문서 청킹 (500 tokens, 50 overlap)
    → text-embedding-3-small 임베딩
    → ChromaDB (로컬) or Supabase pgvector (서버)

[온라인 추론]
사용자 질문
    → 질문 임베딩
    → 벡터 유사도 Top-K 검색
    → 컨텍스트 + 수준 + 과목 → Claude API
    → 튜터형 응답 스트리밍
```

위 파이프라인은 기술 구현 분석에 따라 다음과 같이 수정한다: 청킹은 섹션 단위 800 tokens 상한, 임베딩은 Voyage voyage-3 또는 bge-m3, 저장은 pgvector 단일(HNSW), 검색은 벡터 + full-text RRF 하이브리드, 생성은 프롬프트 캐싱 + SSE 스트리밍.

### 원가 통제 설계

- Claude 프롬프트 캐싱: 시스템 프롬프트 + 과목 컨텍스트를 캐시해 입력 토큰 원가 최대 90% 절감
- 검색 결과 캐시: 동일 주제 질문은 Top-K 청크를 Redis에 1시간 캐시
- 무료 티어 쿼터: 일 5문답, 출력 최대 600 토큰
- 유료 티어: 출력 최대 1,500 토큰, 스트리밍

### 레벨 진단 로직

| 점수 | 레벨 | 설명 |
| --- | --- | --- |
| 0-1 / 5 | 초급 | 기초 개념 위주 설명, 비유 많이 활용 |
| 2-3 / 5 | 중급 | 원리 + 예제 코드 포함 |
| 4-5 / 5 | 고급 | 심화 이론 + 논문/표준 참조 |

### API 엔드포인트

| Method | Path | 설명 |
| --- | --- | --- |
| POST | /rag/diagnose | 과목별 적응형 진단 시작 |
| POST | /rag/submit | 답변 제출 → 레벨·취약 주제 반환 |
| GET | /rag/subjects | 과목 목록 조회 |
| POST | /rag/curriculum | 레벨·과목 기반 커리큘럼 생성 |
| POST | /rag/chat | 튜터 대화 (스트리밍, 출처 청크 포함) |
| GET | /rag/progress | 진도·오답 리포트 |
| POST | /rag/exam | 시험 대비 문제 생성·채점 (유료) |
| GET | /rag/history | 대화 히스토리 |

## 공통 인프라

### FastAPI 백엔드 구조

```
backend/
├── main.py              # FastAPI 앱 진입점
├── routers/
│   ├── video.py         # /videos 라우터
│   └── rag.py           # /rag 라우터
├── services/
│   ├── youtube.py       # YouTube Data API 클라이언트
│   ├── recommender.py   # 태그 벡터 추천 엔진
│   ├── crawler.py       # Wikipedia 크롤러
│   └── rag_chain.py     # RAG 파이프라인
├── models/              # SQLAlchemy ORM 모델
├── db/
│   ├── postgres.py      # PostgreSQL 연결
│   └── vector.py        # ChromaDB / pgvector
└── core/
    ├── config.py        # 환경변수 (.env)
    └── anthropic.py     # Claude API 클라이언트
```

### 배포 스택

| 레이어 | 선택 | 이유 |
| --- | --- | --- |
| 백엔드 서버 | Railway | 무료 티어, Docker 자동 배포 |
| 관계형 DB | Supabase PostgreSQL | pgvector 내장, 무료 티어 |
| 벡터 DB | Supabase pgvector | 별도 서비스 불필요 |
| CI/CD | GitHub Actions | 푸시 → 자동 Railway 배포 |
| 모바일 | Flutter (Android/iOS) | 기존 스택 유지 |

### 환경변수 (.env)

```
ANTHROPIC_API_KEY=
DATABASE_URL=postgresql://...
YOUTUBE_API_KEY=
TWITCH_CLIENT_ID=
TWITCH_CLIENT_SECRET=
```

## 개발 마일스톤 (두 프로젝트 독립, 50 / 50)

| 단계 | 작업 | 산출물 | 크레딧 배분 |
| --- | --- | --- | --- |
| 1. 프로젝트 초기화 | FastAPI 앱, 폴더 구조, .env, Docker | 실행 가능한 서버 | $5 |
| 2. DB 연결 | Supabase PostgreSQL + pgvector, 마이그레이션 | 테이블 생성 완료 | $5 |
| 3. RAG 인덱싱 | 6과목 2,000문서 크롤링, 섹션 청킹, 임베딩 적재, HNSW·하이브리드 검색 | 벡터 검색 동작 | $20 |
| 4. 진단·커리큘럼 | 적응형 진단 5문항, 레벨 분류, 커리큘럼 생성 | /rag/diagnose, /rag/curriculum | $20 |
| 5. 튜터 체인 | 프롬프트 캐싱 적용 RAG 튜터, 출처 인용, 진도 기록 | /rag/chat 스트리밍 | $20 |
| 6. 재생목록 봇 | oEmbed 파서, LLM 자동 태그, 동적 재생목록, 태그 벡터 추천 | /videos, /playlists 전체 동작 | $20 |
| 7. Flutter 연동 | 진단 → 튜터 채팅 → 영상 첨부 UI | 앱에서 전체 루프 동작 | $5 |
| 8. 배포 | Railway + GitHub Actions, 환경변수 | 퍼블릭 URL | $5 |

## 기술 스택 요약

| 레이어 | 기술 |
| --- | --- |
| 모바일 | Flutter (Dart) |
| 백엔드 | Python 3.11 + FastAPI + Uvicorn |
| LLM | Claude Fable 5.1 (claude-fable-5-1) |
| 임베딩 | Voyage voyage-3 (API) 또는 bge-m3 (로컬) — Anthropic은 임베딩 API 미제공 |
| 관계형 DB | PostgreSQL (Supabase) |
| 벡터 DB | pgvector 단일 (Supabase, HNSW) + Postgres full-text 하이브리드 · 캐시: Upstash Redis |
| 영상 파싱 | YouTube Data API v3 (공식) |
| 문서 크롤링 | Wikipedia API + BeautifulSoup |
| 배포 | Railway + GitHub Actions |
| 패키지 관리 | uv (Python) + pub (Flutter) |

## 비기능 요구사항

| 항목 | 목표 |
| --- | --- |
| 응답 속도 | 튜터 첫 토큰 1.5초 이내(스트리밍), 추천 API 1초 이내 |
| 동시 접속 | MVP 10 concurrent → 3개월 후 100 |
| 보안 | API Key 환경변수, HTTPS 강제, JWT 인증, 무료 티어 레이트 리밋 |
| 원가 | 세션당 LLM 원가 ₩60 이하, 프롬프트 캐시 적중률 70% 이상 |
| 신뢰성 | 모든 튜터 답변에 출처 청크 ID 첨부, 유사도 임계값 미달 시 유보 응답 |
| 법적 준수 | 스크래핑 금지, YouTube API 쿼터·브랜딩 가이드 준수, 개인정보처리방침 |
| 사업 KPI | 3개월: 가입 500명, 유료 전환 3%, D7 리텐션 25% |

## Sources

- 아키텍처 및 스택: 대화 중 합의된 내용 기반
- Wikipedia API: <https://www.mediawiki.org/wiki/API:Main_page>
- [YouTube Data API v3: https://developers.google.com/youtube/v3](https://github.com/yt-dlp/yt-dlp)
- Supabase pgvector: <https://supabase.com/docs/guides/database/extensions/pgvector>
