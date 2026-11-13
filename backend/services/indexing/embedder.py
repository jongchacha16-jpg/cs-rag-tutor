"""임베딩: Anthropic은 임베딩 API가 없으므로 Voyage(API) 또는 bge-m3(로컬)."""
import time

from core import observability as obs
from core.config import settings

_local_model = None
VOYAGE_MODEL = "voyage-3"
LOCAL_MODEL = "BAAI/bge-m3"
_BATCH = 100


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


def embed(texts: list[str], input_type: str = "document") -> list[list[float]]:
    provider = settings.embed_provider
    with obs.observe("embed", as_type="embedding",
                     model=VOYAGE_MODEL if provider == "voyage" else LOCAL_MODEL,
                     input={"count": len(texts), "input_type": input_type}) as span:
        t0 = time.perf_counter()
        vecs, tokens = (_embed_voyage(texts, input_type) if provider == "voyage"
                        else _embed_local(texts))
        obs.safe_update(
            span,
            output={"count": len(vecs), "dim": len(vecs[0]) if vecs else 0},
            # 임베딩도 토큰 과금 대상이다. 인덱싱 비용 추정의 근거가 된다.
            usage_details={"input": tokens} if tokens else None,
            metadata={"provider": provider,
                      "batches": max(1, -(-len(texts) // _BATCH)) if provider == "voyage" else 1,
                      "elapsed_s": round(time.perf_counter() - t0, 3)})
        return vecs
