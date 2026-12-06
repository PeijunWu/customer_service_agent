import os

os.environ["LOOPP_NO_DOTENV"] = "1"      # before app.config is imported: tests must not read real keys

import pytest  # noqa: E402

from app.bootstrap import setup_runtime  # noqa: E402
from app.config import Settings  # noqa: E402
from app.identity import send_code, verify_credentials  # noqa: E402
from app.runtime import rt  # noqa: E402

RIGHT_CODE = "<the issued code>"


# Set LOOPP_TEST_PG to a superuser URL (for example postgresql://postgres@127.0.0.1:5432/postgres) to run the whole
# suite against Postgres and pgvector instead of SQLite. Each test gets its own database, dropped at the end.
PG_ADMIN = os.environ.get("LOOPP_TEST_PG")
_created: list[str] = []


def db_url_for_test(tmp_path) -> str:
    if not PG_ADMIN:
        return f"sqlite+aiosqlite:///{tmp_path}/t.db"
    import uuid

    import psycopg

    name = "loopp_test_" + uuid.uuid4().hex[:12]
    with psycopg.connect(PG_ADMIN, autocommit=True) as conn:
        conn.execute(f'CREATE DATABASE "{name}"')
    _created.append(name)
    return PG_ADMIN.rsplit("/", 1)[0].replace("postgresql://", "postgresql+psycopg://", 1) + "/" + name


@pytest.fixture(scope="session", autouse=True)
def _drop_test_databases():
    yield
    if PG_ADMIN and _created:
        import psycopg

        with psycopg.connect(PG_ADMIN, autocommit=True) as conn:
            for name in _created:
                conn.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


def make_settings(tmp_path, **kw) -> Settings:
    return Settings(database_url=db_url_for_test(tmp_path), llm_mode="scripted", release_delay_ms=0, **kw)


@pytest.fixture
async def runtime(tmp_path):
    await setup_runtime(make_settings(tmp_path))
    yield rt
    await rt.engine.dispose()


class Convo:
    """Drives one session and records the events of each turn."""

    def __init__(self, session_id: str):
        self.sid, self.events = session_id, []

    async def send(self, payload) -> list[dict]:
        from app.agent.runner import run_turn

        if isinstance(payload, str):
            payload = {"type": "message", "text": payload}
        self.events = [e async for e in run_turn(self.sid, payload)]
        return self.events

    def types(self) -> list[str]:
        return [e["type"] for e in self.events]

    def one(self, type_: str) -> dict | None:
        return next((e["data"] for e in self.events if e["type"] == type_), None)

    def all(self, type_: str) -> list[dict]:
        return [e["data"] for e in self.events if e["type"] == type_]

    @property
    def reply(self) -> str | None:
        m = self.one("message.completed")
        return m["text"] if m else None

    async def confirm(self, approved: bool = True) -> list[dict]:
        """Answer the proposal the last turn put on screen."""
        return await self.send({"type": "confirm_action", "approved": approved, "proposal_id": self.one("action.proposed")["id"]})

    async def verify(self, email: str, code: str) -> str:
        """`code` is RIGHT_CODE to use the one-time code that was just issued, or any other string for a wrong one."""
        issued = await send_code(self.sid, email)
        status = await verify_credentials(self.sid, email, (issued or "") if code == RIGHT_CODE else code)
        await self.send({"type": "verification_result"})
        return status


@pytest.fixture
async def convo(runtime):
    return Convo(await runtime.sessions.create())
