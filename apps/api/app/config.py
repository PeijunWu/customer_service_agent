"""Application settings. Everything comes from environment variables or `.env`."""
import os
from pathlib import Path

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[3]

# Calibrated 2026-12-05 with `make calibrate` (20 answerable and 18 uncovered questions): the stand-in on shared words,
# bge-small on Homebrew PostgreSQL 18 with pgvector 0.8.7. The OpenAI model has not been calibrated.
DEFAULT_TAU_RETRIEVE = {"hash": 0.10, "local": 0.55}


class Settings(BaseSettings):
    # LOOPP_NO_DOTENV is set by the test suite, so tests never pick up real keys from a developer's .env.
    model_config = SettingsConfigDict(env_file=() if os.environ.get("LOOPP_NO_DOTENV") else (REPO_ROOT / ".env", ".env"),
                                      extra="ignore", env_ignore_empty=True)

    database_url: str = "sqlite+aiosqlite:///./loopp.db"
    db_schema: str = ""            # Postgres only: keep this app's tables in their own schema (used by the eval runs)
    # auto = live when a key is present, otherwise scripted
    llm_mode: str = "auto"
    anthropic_api_key: str = ""
    openai_api_key: str = ""
    agent_model: str = "claude-sonnet-5-5"
    fast_model: str = "claude-haiku-5-5"
    fallback_model: str = "gpt-5.6-luna"
    # gpt-5.6-luna refuses function tools on the chat completions endpoint unless reasoning is off. Empty = not sent
    # (for a backup model that does not take the parameter).
    fallback_reasoning_effort: str = "none"

    # Voice: cloud engines first, local engines as fallback (SPEECH_MODE=local skips the cloud).
    speech_mode: str = "auto"
    deepgram_api_key: str = ""
    stt_model: str = "flux-general-en"
    tts_model: str = "gpt-4o-mini-tts"
    tts_voice: str = "coral"
    speech_url: str = ""          # local speech service, e.g. http://127.0.0.1:8010
    voice_simulation: bool = False  # offer typed "speech" and tone playback when no engine exists
    voice_verification: bool = True   # in a voice call, identity can be spoken; the form stays available
    simulate_code_delivery: bool = True  # no mail system here: show the one-time code on screen in place of an inbox

    embedding_provider: str = "hash"  # hash | local (fastembed)
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    # Minimum similarity for a policy passage to count. Scores depend on the embedder, so the default does too
    # (see DEFAULT_TAU_RETRIEVE); set TAU_RETRIEVE to override, and use `make calibrate` after changing embedder.
    tau_retrieve: float = 0.10
    tau_ground: float = 0.6

    enable_debug_drawer: bool = True
    enable_chaos: bool = True
    # The support console lists every conversation on this server. On a shared or public demo, turn it off and keep
    # the inspector, which only ever shows a visitor their own conversation.
    enable_console: bool = True
    max_model_calls: int = 8
    tool_timeout_s: float = 8.0
    turn_deadline_s: float = 45.0
    breaker_threshold: int = 3        # consecutive failed primary-model calls before it is paused
    breaker_cooldown_s: float = 30.0
    max_turns_per_minute: int = 30    # per conversation
    daily_spend_cap_usd: float = 0.0  # 0 = no cap; estimated from pricing.yaml
    release_delay_ms: int = 12
    max_input_chars: int = 2000
    allowed_hosts: str = "localhost:8000,127.0.0.1:8000,localhost:3000,127.0.0.1:3000,testserver"

    policies_dir: Path = REPO_ROOT / "data" / "policies"
    seed_file: Path = REPO_ROOT / "data" / "seed" / "customers.yaml"
    pricing_file: Path = REPO_ROOT / "apps" / "api" / "pricing.yaml"

    @model_validator(mode="after")
    def _threshold_for_embedder(self):
        if "tau_retrieve" not in self.model_fields_set:
            self.tau_retrieve = DEFAULT_TAU_RETRIEVE.get(self.embedding_provider, 0.10)
        return self

    @property
    def scripted(self) -> bool:
        if self.llm_mode == "scripted":
            return True
        if self.llm_mode == "live":
            return False
        return not (self.anthropic_api_key or self.openai_api_key)
