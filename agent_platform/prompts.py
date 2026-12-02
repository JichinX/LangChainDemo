from __future__ import annotations

import hashlib
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PromptSelection:
    key: str
    version: str
    text: str
    digest: str

    def as_dict(self) -> dict[str, str]:
        return {
            "key": self.key,
            "version": self.version,
            "digest": self.digest,
        }


class PromptRegistry:
    """Small versioned prompt registry used for A/B metadata and regression."""

    def __init__(self, default_variant: str = "v1") -> None:
        self.default_variant = default_variant

    def select(
        self,
        key: str,
        *,
        v1: str,
        v2: str | None = None,
        variant: str | None = None,
    ) -> PromptSelection:
        selected_variant = variant or self.default_variant
        use_v2 = selected_variant == "v2" and v2 is not None
        text = v2 if use_v2 else v1
        version = "v2" if use_v2 else "v1"
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        return PromptSelection(
            key=key,
            version=version,
            text=text,
            digest=digest,
        )
