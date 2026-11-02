from anthropic import Anthropic, AsyncAnthropic
from core.config import settings

client = Anthropic(api_key=settings.anthropic_api_key)
aclient = AsyncAnthropic(api_key=settings.anthropic_api_key)
MODEL = settings.anthropic_model


def cached_system(text: str) -> list[dict]:
    """시스템 프롬프트를 프롬프트 캐싱 블록으로 감싼다 (1024토큰 이상일 때 캐시 적중)."""
    return [{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]
