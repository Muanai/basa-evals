"""Retrieval adapters and execution harness for Tier 3.2 RAG evaluation."""

from basa_evals.retrieval.base import RetrieverAdapter
from basa_evals.retrieval.bm25 import BM25Retriever
from basa_evals.retrieval.hf_embedding import HuggingFaceEmbeddingRetriever
from basa_evals.retrieval.registry import RetrieverRegistry
from basa_evals.retrieval.runner import RetrievalRunner

__all__ = [
    "RetrieverAdapter",
    "BM25Retriever",
    "HuggingFaceEmbeddingRetriever",
    "RetrieverRegistry",
    "RetrievalRunner",
]
