"""Abstract protocol for lexical and dense RAG retrieval backends."""

from typing import Protocol, runtime_checkable

from basa_evals.core.schema import CorpusDocument


@runtime_checkable
class RetrieverAdapter(Protocol):
    """Protocol for lexical and dense RAG retrievers evaluated in basa-evals."""

    retriever_id: str
    backend: str

    def index(self, documents: list[CorpusDocument]) -> None:
        """Index canonical knowledge-base documents prior to retrieval."""
        ...

    def retrieve(self, query: str, top_k: int = 10) -> list[str]:
        """Return up to top_k ordered doc_ids for a single query."""
        ...

    def retrieve_batch(self, queries: list[str], top_k: int = 10) -> list[list[str]]:
        """Return up to top_k ordered doc_ids per query, preserving batch order."""
        ...
