from __future__ import annotations

from pathlib import Path

import pytest

from agent_platform.tools import safe_workspace_path, search_corpus, write_text_atomic


def test_workspace_path_blocks_escape(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="escapes"):
        safe_workspace_path(tmp_path, "../secret.txt")


def test_workspace_path_accepts_nested_file(tmp_path: Path) -> None:
    path = safe_workspace_path(tmp_path, "src/example.py")
    assert path == (tmp_path / "src" / "example.py").resolve()


def test_atomic_write_preserves_existing_permissions(tmp_path: Path) -> None:
    path = tmp_path / "source.py"
    path.write_text("old\n", encoding="utf-8")
    path.chmod(0o640)

    write_text_atomic(path, "new\n")

    assert path.read_text(encoding="utf-8") == "new\n"
    assert path.stat().st_mode & 0o777 == 0o640


def test_search_corpus_expands_checkpoint_aliases() -> None:
    results = search_corpus.invoke(
        {
            "query": "断点续跑依赖什么机制？",
            "sources": [
                {
                    "title": "LangGraph persistence",
                    "content": "Checkpointer 保存状态，Command(resume=value) 恢复中断。",
                }
            ],
        }
    )
    assert results and results[0]["title"] == "LangGraph persistence"
