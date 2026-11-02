"""임베딩: Anthropic은 임베딩 API가 없으므로 Voyage(API) 또는 bge-m3(로컬)."""
from core.config import settings

_local_model = None


def embed(texts: list[str], input_type: str = "document") -> list[list[float]]:
    if settings.embed_provider == "voyage":
        import voyageai
        vo = voyageai.Client(api_key=settings.voyage_api_key)
        out = []
        for i in range(0, len(texts), 100):
            out += vo.embed(texts[i:i + 100], model="voyage-3", input_type=input_type).embeddings
        return out
    global _local_model
    if _local_model is None:
        from sentence_transformers import SentenceTransformer
        _local_model = SentenceTransformer("BAAI/bge-m3")
    return _local_model.encode(texts, normalize_embeddings=True, batch_size=32).tolist()
