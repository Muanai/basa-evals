"""Registry for lexical and dense RAG retrieval adapters."""

from collections.abc import Callable

from basa_evals.retrieval.base import RetrieverAdapter
from basa_evals.retrieval.bm25 import BM25Retriever


class RetrieverRegistry:
    """Registry managing built-in and lazy-loaded RAG retriever adapters."""

    def __init__(self) -> None:
        self._factories: dict[str, Callable[[], RetrieverAdapter]] = {}
        self._instances: dict[str, RetrieverAdapter] = {}

    def register(self, retriever: RetrieverAdapter) -> None:
        """Register an instantiated RetrieverAdapter."""
        if not isinstance(retriever, RetrieverAdapter):
            raise TypeError(f"Object {retriever} does not implement RetrieverAdapter protocol.")
        self._instances[retriever.retriever_id] = retriever

    def register_factory(
        self, retriever_id: str, factory: Callable[[], RetrieverAdapter]
    ) -> None:
        """Register a lazy constructor factory for a retriever adapter."""
        self._factories[retriever_id] = factory

    def register_defaults(self) -> None:
        """Register default lexical and Hugging Face dense retrievers."""
        self.register(BM25Retriever("bm25-lexical"))

        def create_e5_small() -> RetrieverAdapter:
            from basa_evals.retrieval.hf_embedding import HuggingFaceEmbeddingRetriever

            return HuggingFaceEmbeddingRetriever(
                retriever_id="multilingual-e5-small",
                model_name="intfloat/multilingual-e5-small",
                query_prefix="query: ",
                passage_prefix="passage: ",
            )

        def create_bge_m3() -> RetrieverAdapter:
            from basa_evals.retrieval.hf_embedding import HuggingFaceEmbeddingRetriever

            return HuggingFaceEmbeddingRetriever(
                retriever_id="bge-m3",
                model_name="BAAI/bge-m3",
            )

        self.register_factory("multilingual-e5-small", create_e5_small)
        self.register_factory("bge-m3", create_bge_m3)

    def get(self, retriever_id: str) -> RetrieverAdapter:
        """Resolve a retriever by ID, instantiating via factory if necessary."""
        if retriever_id in self._instances:
            return self._instances[retriever_id]

        if retriever_id in self._factories:
            instance = self._factories[retriever_id]()
            self._instances[retriever_id] = instance
            return instance

        raise KeyError(
            f"Retriever '{retriever_id}' not found in registry. "
            f"Available retrievers: {self.list_available()}"
        )

    def list_available(self) -> list[str]:
        """List all registered and lazy-factory retriever identifiers."""
        keys = set(self._instances.keys()) | set(self._factories.keys())
        return sorted(keys)
