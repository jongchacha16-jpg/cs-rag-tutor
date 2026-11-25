"""임베딩: Anthropic은 임베딩 API가 없으므로 Voyage(API) 또는 bge-m3(로컬)."""
import time

import httpx

from core import observability as obs
from core.config import settings

_local_model = None
VOYAGE_MODEL = "voyage-3"
LOCAL_MODEL = "BAAI/bge-m3"
OPENAI_MODEL = "text-embedding-3-small"
# db 모델의 Vector(1024) 와 반드시 일치해야 한다. voyage-3 와 bge-m3 는 기본이 1024 고,
# OpenAI text-embedding-3 계열은 dimensions 인자로 1024 로 줄인다.
EMBED_DIM = 1024
_BATCH = 100


def _embed_openai(texts: list[str], input_type: str,
                  model: str = OPENAI_MODEL) -> tuple[list[list[float]], int]:
    """(벡터, 과금 토큰 수). LLM 과 같은 키·엔드포인트를 쓴다.

    `input_type` 은 쓰지 않는다 — Voyage 는 document/query 를 구분해 임베딩하지만
    OpenAI 는 그 구분이 없고 같은 공간에 넣는다.
    """
    base = settings.llm_base_url.rstrip("/")
    headers = {"Authorization": f"Bearer {settings.llm_api_key}"}
    vecs: list[list[float]] = []
    tokens = 0
    with httpx.Client(timeout=120) as c:
        for i in range(0, len(texts), _BATCH):
            r = c.post(f"{base}/embeddings", headers=headers,
                       json={"model": model, "input": texts[i:i + _BATCH],
                             "dimensions": EMBED_DIM})
            r.raise_for_status()
            d = r.json()
            # 응답 순서를 보장하지 않으므로 index 로 정렬한다
            vecs += [e["embedding"] for e in sorted(d["data"], key=lambda x: x["index"])]
            tokens += (d.get("usage") or {}).get("total_tokens", 0) or 0
    return vecs, tokens


def _embed_voyage(texts: list[str], input_type: str) -> tuple[list[list[float]], int]:
    """(벡터, 과금 토큰 수). Voyage 는 배치 상한이 있어 100개씩 나눠 보낸다."""
    import voyageai
    vo = voyageai.Client(api_key=settings.voyage_api_key)
    vecs: list[list[float]] = []
    tokens = 0
    for i in range(0, len(texts), _BATCH):
        r = vo.embed(texts[i:i + _BATCH], model=VOYAGE_MODEL, input_type=input_type)
        vecs += r.embeddings
        tokens += getattr(r, "total_tokens", 0) or 0
    return vecs, tokens


def _embed_local(texts: list[str]) -> tuple[list[list[float]], int]:
    """(벡터, 0). 로컬 모델은 토큰 과금이 없다."""
    global _local_model
    if _local_model is None:
        from sentence_transformers import SentenceTransformer
        _local_model = SentenceTransformer(LOCAL_MODEL)
    return _local_model.encode(texts, normalize_embeddings=True, batch_size=32).tolist(), 0


def embed(texts: list[str], input_type: str = "document",
          model: str | None = None) -> list[list[float]]:
    """`model` 로 코퍼스 기본 모델을 덮어쓸 수 있다.

    용어사전은 코퍼스와 **다른 모델**을 쓴다(settings.glossary_embed_model). 카드가
    200건뿐이라 비싼 모델을 감당할 수 있고, 한국어 판별력 차이가 크다. openai
    제공자에서만 의미가 있고 voyage/local 은 기존 모델을 그대로 쓴다.
    """
    provider = settings.embed_provider
    model = model or {"voyage": VOYAGE_MODEL,
                      "openai": OPENAI_MODEL}.get(provider, LOCAL_MODEL)
    with obs.observe("embed", as_type="embedding", model=model,
                     input={"count": len(texts), "input_type": input_type}) as span:
        t0 = time.perf_counter()
        if provider == "voyage":
            vecs, tokens = _embed_voyage(texts, input_type)
        elif provider == "openai":
            vecs, tokens = _embed_openai(texts, input_type, model)
        else:
            vecs, tokens = _embed_local(texts)
        obs.safe_update(
            span,
            output={"count": len(vecs), "dim": len(vecs[0]) if vecs else 0},
            # 임베딩도 토큰 과금 대상이다. 인덱싱 비용 추정의 근거가 된다.
            usage_details={"input": tokens} if tokens else None,
            metadata={"provider": provider,
                      "batches": max(1, -(-len(texts) // _BATCH)) if provider != "local" else 1,
                      "elapsed_s": round(time.perf_counter() - t0, 3)})
        return vecs
