"""테스트 부트스트랩 — core.config 가 import 되기 전에 실행된다.

`tests/` 안의 conftest 보다 먼저 로드되므로, Settings() 가 평가되기 전에
필수 환경변수를 채워 넣을 수 있다. 이것이 없으면 .env 가 없는 환경(신규 클론, CI)에서
`ValidationError: database_url Field required` 로 수집 단계부터 실패한다.
"""
import os

# DB 는 쓰지 않지만 Settings 의 필수 필드이므로 더미 값을 넣는다.
os.environ.setdefault("DATABASE_URL", "postgresql+psycopg://test:test@localhost:1/test")

# 로컬 .env 에 실제 키가 있어도 테스트가 외부로 트레이스를 보내지 않도록 강제로 비운다.
# (환경변수가 .env 보다 우선한다)
for _k in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_BASE_URL"):
    os.environ[_k] = ""
