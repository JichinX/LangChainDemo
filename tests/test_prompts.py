from __future__ import annotations

from agent_platform.prompts import PromptRegistry


def test_prompt_registry_tracks_version_and_digest() -> None:
    registry = PromptRegistry("v2")
    selection = registry.select(
        "research.synthesize",
        v1="evidence first",
        v2="evidence first; expose gaps",
    )

    assert selection.version == "v2"
    assert selection.text == "evidence first; expose gaps"
    assert selection.digest
    assert selection.as_dict() == {
        "key": "research.synthesize",
        "version": "v2",
        "digest": selection.digest,
    }


def test_prompt_registry_falls_back_to_v1() -> None:
    selection = PromptRegistry("v2").select(
        "code_repair.propose",
        v1="minimal patch",
    )
    assert selection.version == "v1"
    assert selection.text == "minimal patch"
