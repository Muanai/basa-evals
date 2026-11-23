"""Pure-Python Okapi BM25 lexical retriever with zero external dependencies."""

import math
import re
from collections import Counter

from basa_evals.core.schema import CorpusDocument

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    """Extract case-folded alphanumeric tokens."""
    return _TOKEN_RE.findall(text.casefold())


class BM25Retriever:
    """Zero-dependency pure-Python Okapi BM25 retriever with Lucene IDF."""

    backend: str = "lexical"

    def __init__(
        self,
        retriever_id: str = "bm25-lexical",
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.retriever_id = retriever_id
        self.k1 = k1
        self.b = b
        self._doc_ids: list[str] = []
        self._doc_tfs: list[Counter[str]] = []
        self._doc_lengths: list[int] = []
        self._avgdl: float = 0.0
        self._idf: dict[str, float] = {}
        self._indexed: bool = False

    def index(self, documents: list[CorpusDocument]) -> None:
        """Build inverted document frequency statistics over formal KB documents."""
        if not documents:
            raise ValueError("Cannot index an empty corpus of documents.")

        self._doc_ids = [doc.doc_id for doc in documents]
        self._doc_tfs = []
        self._doc_lengths = []
        doc_freqs: Counter[str] = Counter()

        for doc in documents:
            tokens = _tokenize(f"{doc.title}\n{doc.text}")
            tf = Counter(tokens)
            self._doc_tfs.append(tf)
            self._doc_lengths.append(len(tokens))
            for term in tf:
                doc_freqs[term] += 1

        n_docs = len(documents)
        self._avgdl = sum(self._doc_lengths) / n_docs if n_docs > 0 else 0.0
        self._idf = {
            term: math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for term, df in doc_freqs.items()
        }
        self._indexed = True

    def retrieve(self, query: str, top_k: int = 10) -> list[str]:
        """Rank indexed documents for a single query, filtering zero-score hits."""
        if not self._indexed:
            raise RuntimeError(
                f"Retriever '{self.retriever_id}' must be indexed via index() before retrieve()."
            )
        if top_k <= 0:
            return []

        q_terms = _tokenize(query)
        if not q_terms:
            return []

        # Deduplicate query terms in presence checks; standard BM25 sums over unique terms
        # weighted by query occurrence if repeated, here Counter gives clean term weighting.
        q_counts = Counter(q_terms)
        avgdl = self._avgdl if self._avgdl > 0.0 else 1.0
        scored: list[tuple[float, str]] = []

        for doc_id, tf, dl in zip(self._doc_ids, self._doc_tfs, self._doc_lengths, strict=True):
            if dl == 0:
                continue
            score = 0.0
            norm = 1.0 - self.b + self.b * (dl / avgdl)
            for term, q_freq in q_counts.items():
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                denom = freq + self.k1 * norm
                score += q_freq * idf * ((freq * (self.k1 + 1.0)) / denom)
            if score > 0.0:
                scored.append((score, doc_id))

        scored.sort(key=lambda item: (-item[0], item[1]))
        return [doc_id for _, doc_id in scored[:top_k]]

    def retrieve_batch(self, queries: list[str], top_k: int = 10) -> list[list[str]]:
        """Rank indexed documents for a batch of queries."""
        if not self._indexed:
            raise RuntimeError(
                f"Retriever '{self.retriever_id}' must be indexed via retrieve_batch() after index()."
            )
        return [self.retrieve(q, top_k=top_k) for q in queries]
