from __future__ import annotations

import hashlib
import math
import re
from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from langchain_text_splitters import RecursiveCharacterTextSplitter

from agent_platform.tools import search_sources


class CorpusRetriever(BaseRetriever):
    """LangChain Retriever over an in-request document corpus."""

    documents: list[Document]
    k: int = 5

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        sources = [
            {
                "title": str(document.metadata.get("title", "untitled")),
                "content": document.page_content,
                "url": str(document.metadata.get("url", "")),
                "chunk": str(document.metadata.get("chunk", "")),
            }
            for document in self.documents
        ]
        matches = search_sources(query, sources)
        return [
            Document(
                page_content=match["excerpt"],
                metadata={
                    "title": match["title"],
                    "url": match["url"],
                    "retrieval": "corpus_lexical",
                },
            )
            for match in matches[: self.k]
        ]


class LocalHashEmbeddings(Embeddings):
    """Deterministic local embeddings for offline hybrid retrieval demos."""

    def __init__(self, dimensions: int = 256) -> None:
        self.dimensions = dimensions

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        tokens = re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]", text.casefold())
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(value * value for value in vector))
        if norm:
            vector = [value / norm for value in vector]
        return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class HybridCorpusRetriever(CorpusRetriever):
    """Lexical rank fused with deterministic hashing-vector cosine scores."""

    embeddings: Embeddings
    alpha: float = 0.6

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        sources = [
            {
                "title": str(document.metadata.get("title", "untitled")),
                "content": document.page_content,
                "url": str(document.metadata.get("url", "")),
            }
            for document in self.documents
        ]
        lexical = search_sources(query, sources)
        lexical_rank = {
            (match["title"], match["excerpt"]): index for index, match in enumerate(lexical)
        }
        document_vectors = self.embeddings.embed_documents(
            [document.page_content for document in self.documents]
        )
        query_vector = self.embeddings.embed_query(query)
        ranked: list[tuple[float, Document]] = []
        for document, vector in zip(self.documents, document_vectors, strict=True):
            key = (
                str(document.metadata.get("title", "untitled")),
                document.page_content[:400].strip(),
            )
            rank = lexical_rank.get(key)
            lexical_score = 1.0 / (rank + 1) if rank is not None else 0.0
            vector_score = sum(
                left * right for left, right in zip(query_vector, vector, strict=True)
            )
            score = self.alpha * lexical_score + (1 - self.alpha) * vector_score
            if score <= 0:
                continue
            ranked.append(
                (
                    score,
                    Document(
                        page_content=document.page_content,
                        metadata={
                            **document.metadata,
                            "retrieval": "corpus_hybrid",
                            "lexical_score": lexical_score,
                            "vector_score": vector_score,
                        },
                    ),
                )
            )
        ranked.sort(key=lambda item: item[0], reverse=True)
        return [document for _, document in ranked[: self.k]]


def build_corpus_retriever(
    sources: list[dict[str, Any]],
    *,
    chunk_size: int = 800,
    chunk_overlap: int = 80,
    mode: str = "hybrid",
) -> CorpusRetriever:
    documents = [
        Document(
            page_content=str(source.get("content", "")),
            metadata={
                "title": str(source.get("title", "untitled")),
                "url": str(source.get("url", "")),
                "source_index": index,
            },
        )
        for index, source in enumerate(sources)
    ]
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(documents)
    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk"] = index
    if mode == "lexical":
        return CorpusRetriever(documents=chunks, k=5)
    if mode != "hybrid":
        raise ValueError(f"unknown retrieval mode: {mode}")
    return HybridCorpusRetriever(
        documents=chunks,
        k=5,
        embeddings=LocalHashEmbeddings(),
        alpha=0.6,
    )


def retrieve_matches(retriever: CorpusRetriever, query: str) -> list[dict[str, str]]:
    documents = retriever.invoke(query)
    return [
        {
            "title": str(document.metadata.get("title", "")),
            "excerpt": document.page_content[:400].strip(),
            "url": str(document.metadata.get("url", "")),
            "retrieval": str(document.metadata.get("retrieval", "")),
        }
        for document in documents
    ]
