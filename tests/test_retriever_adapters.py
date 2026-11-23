"""Unit tests for RetrieverAdapter protocol, BM25, HF dense embeddings, and registry."""

import builtins
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from basa_evals.core.schema import CorpusDocument
from basa_evals.retrieval.base import RetrieverAdapter
from basa_evals.retrieval.bm25 import BM25Retriever
from basa_evals.retrieval.hf_embedding import HuggingFaceEmbeddingRetriever
from basa_evals.retrieval.registry import RetrieverRegistry


def _sample_docs() -> list[CorpusDocument]:
    return [
        CorpusDocument(
            doc_id="doc-b",
            title="Reset Kata Sandi",
            text="Atur ulang kata sandi akun Anda melalui menu keamanan.",
            domain="account_policy",
        ),
        CorpusDocument(
            doc_id="doc-a",
            title="Biaya Pengiriman",
            text="Ongkos kirim pengembalian barang rusak ditanggung penjual.",
            domain="ecommerce",
        ),
        CorpusDocument(
            doc_id="doc-c",
            title="Pengaturan Keamanan",
            text="Atur ulang autentikasi dua faktor dan kata sandi cadangan.",
            domain="account_policy",
        ),
    ]


class _FakeTensor:
    """Minimal pure-Python stand-in for torch.Tensor supporting mocked inference tests."""

    def __init__(self, data: list[list[float]]) -> None:
        self.data = data

    def to(self, _device: str) -> "_FakeTensor":
        return self

    def unsqueeze(self, _dim: int) -> "_FakeTensor":
        return self

    def expand(self, _shape: Any) -> "_FakeTensor":
        return self

    def float(self) -> "_FakeTensor":
        return self

    def sum(self, dim: int = 0) -> Any:
        if dim == 1:
            return _FakeTensor([[sum(row)] for row in self.data])
        return self

    def clamp(self, min: builtins.float = 1e-9) -> "_FakeTensor":
        return _FakeTensor([[max(v, min) for v in row] for row in self.data])

    def cpu(self) -> "_FakeTensor":
        return self

    def tolist(self) -> list[list[builtins.float]]:
        return self.data

    def __matmul__(self, other: "_FakeTensor") -> "_FakeTensor":
        # self: (Q, D), other.T: (D, N) -> returns (Q, N)
        rows: list[list[builtins.float]] = []
        for q in self.data:
            rows.append([sum(qi * di for qi, di in zip(q, d, strict=True)) for d in other.data])
        return _FakeTensor(rows)

    @property
    def T(self) -> "_FakeTensor":
        return self


def test_bm25_ranking_and_deterministic_tie_breaking() -> None:
    retriever = BM25Retriever()
    assert isinstance(retriever, RetrieverAdapter)
    retriever.index(_sample_docs())

    res = retriever.retrieve("cara atur ulang kata sandi", top_k=3)
    assert res[0] == "doc-b"
    assert "doc-c" in res
    assert "doc-a" not in res  # shares zero query tokens -> filtered out

    # Identical score tie-break sorts deterministically by doc_id ascending
    tie_docs = [
        CorpusDocument(doc_id="d-z", title="Alpha", text="kata sandi", domain="d"),
        CorpusDocument(doc_id="d-a", title="Alpha", text="kata sandi", domain="d"),
    ]
    retriever.index(tie_docs)
    assert retriever.retrieve("kata sandi", top_k=2) == ["d-a", "d-z"]


def test_bm25_zero_overlap_and_empty_query() -> None:
    retriever = BM25Retriever()
    retriever.index(_sample_docs())
    assert retriever.retrieve("", top_k=5) == []
    assert retriever.retrieve("???", top_k=5) == []
    assert retriever.retrieve("xyzzyqwerty", top_k=5) == []
    assert retriever.retrieve_batch(["kata sandi", "???"], top_k=2)[1] == []


def test_bm25_unindexed_and_empty_corpus_guards() -> None:
    retriever = BM25Retriever()
    with pytest.raises(RuntimeError, match="indexed"):
        retriever.retrieve("kata sandi")
    with pytest.raises(RuntimeError, match="indexed"):
        retriever.retrieve_batch(["kata sandi"])
    with pytest.raises(ValueError, match="empty"):
        retriever.index([])


def test_hf_embedding_retriever_import_guard_and_mocked_inference() -> None:
    with patch.dict(sys.modules, {"transformers": None, "torch": None}):
        with pytest.raises(ImportError, match="basa-evals\\[downstream\\]"):
            HuggingFaceEmbeddingRetriever(
                retriever_id="e5",
                model_name="intfloat/multilingual-e5-small",
            )

    seen_texts: list[list[str]] = []

    class _FakeTokenizer:
        def __call__(
            self,
            texts: list[str],
            padding: bool = True,
            truncation: bool = True,
            max_length: int = 512,
            return_tensors: str = "pt",
        ) -> dict[str, Any]:
            seen_texts.append(list(texts))
            vecs: list[list[float]] = []
            for t in texts:
                if "sandi" in t.lower():
                    vecs.append([1.0, 0.0])
                elif "ongkos" in t.lower():
                    vecs.append([0.0, 1.0])
                else:
                    vecs.append([0.7071, 0.7071])
            return {"input_ids": _FakeTensor(vecs), "attention_mask": _FakeTensor([[1.0] for _ in texts])}

    class _FakeModel:
        def to(self, _device: str) -> "_FakeModel":
            return self

        def eval(self) -> "_FakeModel":
            return self

        def __call__(self, **kwargs: Any) -> SimpleNamespace:
            return SimpleNamespace(last_hidden_state=kwargs["input_ids"])

    def _fake_mean_pool(last_hidden_state: _FakeTensor, _attention_mask: _FakeTensor) -> _FakeTensor:
        return last_hidden_state

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False),
        no_grad=lambda: nullcontext(),
        nn=SimpleNamespace(functional=SimpleNamespace(normalize=lambda x, p=2, dim=-1: x)),
    )
    fake_transformers = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *_a, **_k: _FakeTokenizer()),
        AutoModel=SimpleNamespace(from_pretrained=lambda *_a, **_k: _FakeModel()),
    )

    with (
        patch.dict(sys.modules, {"transformers": fake_transformers, "torch": fake_torch}),
        patch("basa_evals.retrieval.hf_embedding._mean_pool", side_effect=_fake_mean_pool),
    ):
        retriever = HuggingFaceEmbeddingRetriever(
            retriever_id="multilingual-e5-small",
            model_name="intfloat/multilingual-e5-small",
            query_prefix="query: ",
            passage_prefix="passage: ",
        )
        assert isinstance(retriever, RetrieverAdapter)
        with pytest.raises(RuntimeError, match="indexed"):
            retriever.retrieve("reset kata sandi")
        with pytest.raises(ValueError, match="empty"):
            retriever.index([])

        retriever.index(_sample_docs())
        assert seen_texts[0][0].startswith("passage: Reset Kata Sandi")
        ranked = retriever.retrieve("reset kata sandi", top_k=2)
        assert seen_texts[1] == ["query: reset kata sandi"]
        assert ranked[0] == "doc-b"  # tie with doc-c on exact [1,0]/[0.707,0.707] or top score


def test_retriever_registry_defaults() -> None:
    reg = RetrieverRegistry()
    reg.register_defaults()
    avail = reg.list_available()
    assert "bm25-lexical" in avail
    assert "multilingual-e5-small" in avail
    assert "bge-m3" in avail
    assert isinstance(reg.get("bm25-lexical"), BM25Retriever)
    with pytest.raises(KeyError):
        reg.get("unknown-retriever")
