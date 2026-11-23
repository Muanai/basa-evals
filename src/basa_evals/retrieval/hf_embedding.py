"""Hugging Face dense bi-encoder retriever reusing the optional [downstream] extra."""

import importlib
from typing import Any

from basa_evals.core.schema import CorpusDocument


def _mean_pool(last_hidden_state: Any, attention_mask: Any) -> Any:
    """Apply attention-masked mean pooling over token embeddings."""
    mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    summed = (last_hidden_state * mask_expanded).sum(dim=1)
    counts = mask_expanded.sum(dim=1).clamp(min=1e-9)
    return summed / counts


class HuggingFaceEmbeddingRetriever:
    """Dense bi-encoder cosine-similarity retriever backed by transformers and torch."""

    backend: str = "dense"

    def __init__(
        self,
        retriever_id: str,
        model_name: str,
        query_prefix: str = "",
        passage_prefix: str = "",
        batch_size: int = 32,
        device: str | None = None,
        max_length: int = 512,
    ) -> None:
        self.retriever_id = retriever_id
        self.model_name = model_name
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        self.batch_size = batch_size
        self.max_length = max_length

        try:
            transformers_mod: Any = importlib.import_module("transformers")
            torch_mod: Any = importlib.import_module("torch")
        except ImportError as e:
            raise ImportError(
                f"The 'transformers' and 'torch' libraries are required to use dense retriever "
                f"'{retriever_id}'. Install them with: pip install basa-evals[downstream]"
            ) from e

        self._torch: Any = torch_mod
        self._device: str = device or ("cuda" if torch_mod.cuda.is_available() else "cpu")
        self._tokenizer: Any = transformers_mod.AutoTokenizer.from_pretrained(model_name)
        self._model: Any = transformers_mod.AutoModel.from_pretrained(model_name).to(self._device)
        self._model.eval()

        self._doc_ids: list[str] = []
        self._doc_matrix: Any = None

    def _encode_texts(self, texts: list[str]) -> Any:
        """Encode and L2-normalize a list of texts in batches."""
        chunks: list[Any] = []
        with self._torch.no_grad():
            for start in range(0, len(texts), self.batch_size):
                batch_texts = texts[start : start + self.batch_size]
                encoded = self._tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                encoded_dev = {k: v.to(self._device) for k, v in encoded.items()}
                outputs = self._model(**encoded_dev)
                pooled = _mean_pool(outputs.last_hidden_state, encoded_dev["attention_mask"])
                normalized = self._torch.nn.functional.normalize(pooled, p=2, dim=-1)
                chunks.append(normalized)

        if len(chunks) == 1:
            return chunks[0]
        return self._torch.cat(chunks, dim=0)

    def index(self, documents: list[CorpusDocument]) -> None:
        """Encode and store L2-normalized passage embeddings for corpus documents."""
        if not documents:
            raise ValueError("Cannot index an empty corpus of documents.")

        self._doc_ids = [doc.doc_id for doc in documents]
        passages = [f"{self.passage_prefix}{doc.title}\n{doc.text}" for doc in documents]
        self._doc_matrix = self._encode_texts(passages)

    def retrieve(self, query: str, top_k: int = 10) -> list[str]:
        """Retrieve top_k doc_ids for a single query via cosine similarity."""
        return self.retrieve_batch([query], top_k=top_k)[0]

    def retrieve_batch(self, queries: list[str], top_k: int = 10) -> list[list[str]]:
        """Retrieve top_k doc_ids per query in batches using cosine similarity."""
        if self._doc_matrix is None:
            raise RuntimeError(
                f"Retriever '{self.retriever_id}' must be indexed via index() before retrieving."
            )
        if not queries or top_k <= 0:
            return [[] for _ in queries]

        prefixed = [f"{self.query_prefix}{q}" for q in queries]
        query_matrix = self._encode_texts(prefixed)
        scores_rows: list[list[float]] = (query_matrix @ self._doc_matrix.T).cpu().tolist()

        results: list[list[str]] = []
        for row_scores in scores_rows:
            scored = sorted(
                zip(row_scores, self._doc_ids, strict=True),
                key=lambda item: (-item[0], item[1]),
            )
            results.append([doc_id for _, doc_id in scored[:top_k]])
        return results
