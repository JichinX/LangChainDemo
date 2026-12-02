from __future__ import annotations

from agent_platform.retriever import build_corpus_retriever


def test_retriever_splits_documents_and_returns_metadata() -> None:
    content = "checkpoint state " * 120
    retriever = build_corpus_retriever(
        [
            {
                "title": "LangGraph persistence",
                "content": content,
                "url": "https://example.test/checkpoint",
            }
        ],
        chunk_size=200,
        chunk_overlap=20,
    )

    assert len(retriever.documents) > 1
    documents = retriever.invoke("checkpoint state")
    assert documents
    assert documents[0].metadata["title"] == "LangGraph persistence"
    assert documents[0].metadata["url"] == "https://example.test/checkpoint"
    assert documents[0].metadata["retrieval"] == "corpus_hybrid"
    assert "vector_score" in documents[0].metadata


def test_retriever_supports_lexical_mode() -> None:
    retriever = build_corpus_retriever(
        [{"title": "source", "content": "checkpoint state"}],
        mode="lexical",
    )
    documents = retriever.invoke("checkpoint")
    assert documents[0].metadata["retrieval"] == "corpus_lexical"
