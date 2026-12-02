from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True, slots=True)
class Settings:
    """Process-level configuration shared by every scenario."""

    checkpoint_path: Path
    workspace_root: Path
    openai_model: str
    use_llm: bool
    default_max_steps: int = 16
    model_timeout_seconds: float = 60.0
    model_base_url: str | None = None
    model_api_key_file: Path | None = None
    strict_model: bool = False
    memory_path: Path | None = None
    fallback_model: str | None = None
    light_model: str | None = None
    prompt_variant: str = "v1"

    def __post_init__(self) -> None:
        if not 2 <= self.default_max_steps <= 50:
            raise ValueError("default_max_steps must be between 2 and 50")
        if self.model_timeout_seconds <= 0:
            raise ValueError("model_timeout_seconds must be positive")

    @classmethod
    def from_env(cls) -> Settings:
        project_root = Path.cwd()
        checkpoint_path = Path(
            os.getenv("AGENT_CHECKPOINT_DB", project_root / "data" / "checkpoints.sqlite")
        ).expanduser()
        workspace_root = Path(
            os.getenv("AGENT_WORKSPACE", project_root / "data" / "workspace")
        ).expanduser()
        memory_path = Path(
            os.getenv("AGENT_MEMORY_DB", project_root / "data" / "agent_memory.sqlite")
        ).expanduser()
        api_key_file = Path(
            os.getenv("AGENT_API_KEY_FILE", project_root / "deepseek_api_key")
        ).expanduser()
        has_api_key = bool(
            os.getenv("DEEPSEEK_API_KEY")
            or os.getenv("OPENAI_API_KEY")
            or (api_key_file.is_file() and api_key_file.stat().st_size > 0)
        )
        return cls(
            checkpoint_path=checkpoint_path.resolve(),
            workspace_root=workspace_root.resolve(),
            openai_model=os.getenv("AGENT_MODEL", os.getenv("OPENAI_MODEL", "deepseek-flash")),
            use_llm=_env_bool("AGENT_USE_LLM", has_api_key),
            default_max_steps=int(os.getenv("AGENT_DEFAULT_MAX_STEPS", "16")),
            model_timeout_seconds=float(os.getenv("AGENT_MODEL_TIMEOUT_SECONDS", "60")),
            model_base_url=os.getenv(
                "AGENT_MODEL_BASE_URL",
                os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com"),
            ),
            model_api_key_file=api_key_file.resolve(),
            memory_path=memory_path.resolve(),
            fallback_model=os.getenv("AGENT_FALLBACK_MODEL") or None,
            light_model=os.getenv("AGENT_LIGHT_MODEL") or None,
            prompt_variant=os.getenv("AGENT_PROMPT_VARIANT", "v1"),
        )

    def load_model_api_key(self) -> str | None:
        if self.model_api_key_file and self.model_api_key_file.is_file():
            value = self.model_api_key_file.read_text(encoding="utf-8").strip()
            if value:
                return value
        for env_name in ("DEEPSEEK_API_KEY", "OPENAI_API_KEY"):
            value = os.getenv(env_name)
            if value and value.strip():
                return value.strip()
        return None

    def prepare_directories(self) -> None:
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        if self.memory_path is not None:
            self.memory_path.parent.mkdir(parents=True, exist_ok=True)
