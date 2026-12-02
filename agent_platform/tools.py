from __future__ import annotations

import asyncio
import difflib
import os
import re
import tempfile
from pathlib import Path

from langchain_core.tools import BaseTool, tool

from agent_platform.execution import inject_fault_once

_QUERY_ALIASES: dict[str, tuple[str, ...]] = {
    "断点": ("checkpoint", "恢复"),
    "续跑": ("resume", "恢复", "继续"),
    "人工审批": ("human-in-the-loop", "approval", "interrupt"),
    "副作用": ("side effect", "interrupt"),
}


def search_sources(
    query: str,
    sources: list[dict[str, str]],
) -> list[dict[str, str]]:
    """Search source documents with a small deterministic lexical score."""

    terms: set[str] = set()
    for token in re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]{2,}", query.casefold()):
        terms.add(token)
        if len(token) > 2 and re.fullmatch(r"[\u4e00-\u9fff]+", token):
            terms.update(token[index : index + 2] for index in range(len(token) - 1))
    normalized_query = query.casefold()
    for phrase, aliases in _QUERY_ALIASES.items():
        if phrase in normalized_query:
            terms.update(alias.casefold() for alias in aliases)
    ranked: list[tuple[float, dict[str, str]]] = []
    for source in sources:
        title = str(source.get("title", "untitled"))
        content = str(source.get("content", ""))
        haystack = f"{title}\n{content}".casefold()
        score = sum(1.0 for term in terms if term in haystack)
        if not terms:
            score = 0.1
        if score > 0:
            excerpt = content[:400].strip()
            ranked.append(
                (
                    score,
                    {
                        "title": title,
                        "excerpt": excerpt,
                        "url": str(source.get("url", "")),
                    },
                )
            )
    ranked.sort(key=lambda item: item[0], reverse=True)
    return [item for _, item in ranked[:5]]


@tool
def search_corpus(query: str, sources: list[dict[str, str]]) -> list[dict[str, str]]:
    """Search user-provided documents with a small deterministic lexical score."""

    return search_sources(query, sources)


def create_context_search_tool(
    sources: list[dict[str, str]],
) -> BaseTool:
    """Create a tool bound to the current request's source corpus."""

    @tool("search_corpus")
    async def context_search(query: str) -> list[dict[str, str]]:
        """Search the documents supplied for the current user task."""

        from agent_platform.retriever import build_corpus_retriever, retrieve_matches

        inject_fault_once("tool_error")
        retriever = build_corpus_retriever(sources)
        return await asyncio.to_thread(retrieve_matches, retriever, query)

    return context_search


@tool
def build_unified_diff(file_path: str, original: str, revised: str) -> str:
    """Create a reviewable unified diff for a single UTF-8 text file."""

    original_lines = original.splitlines(keepends=True)
    revised_lines = revised.splitlines(keepends=True)
    return "".join(
        difflib.unified_diff(
            original_lines,
            revised_lines,
            fromfile=f"a/{file_path}",
            tofile=f"b/{file_path}",
        )
    )


def safe_workspace_path(root: Path, relative_path: str) -> Path:
    """Resolve a file inside the configured workspace and reject path escapes."""

    candidate = (root / relative_path).resolve()
    resolved_root = root.resolve()
    if candidate != resolved_root and resolved_root not in candidate.parents:
        raise ValueError("file path escapes the configured workspace")
    return candidate


def write_text_atomic(path: Path, content: str) -> None:
    """Replace a text file atomically after its path has been validated."""

    path.parent.mkdir(parents=True, exist_ok=True)
    existing_mode = path.stat().st_mode & 0o777 if path.exists() else None
    descriptor, temp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        if existing_mode is not None:
            Path(temp_name).chmod(existing_mode)
        Path(temp_name).replace(path)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise
