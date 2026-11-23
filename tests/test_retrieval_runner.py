"""Unit tests for RetrievalRunner and CP1252-safe Console/Markdown retrieval reporters."""

from io import BytesIO, TextIOWrapper

import pytest
from rich.console import Console

from basa_evals.adapters.identity import RawAdapter
from basa_evals.adapters.simple_regex import SimpleRegexBaseline
from basa_evals.core.loader import load_retrieval_suite
from basa_evals.core.schema import CorpusDocument, RetrievalQuery
from basa_evals.reporters.console import ConsoleReporter
from basa_evals.reporters.markdown import MarkdownReporter
from basa_evals.retrieval.bm25 import BM25Retriever
from basa_evals.retrieval.runner import RetrievalRunner


def test_retrieval_runner_conservation_law_and_invariants() -> None:
    cfg, docs, queries, corpus_path, queries_path = load_retrieval_suite("retrieval_faq")
    subset_queries = queries[:15] + queries[-10:]
    raw_sys = RawAdapter()
    regex_sys = SimpleRegexBaseline()
    retriever = BM25Retriever()

    report = RetrievalRunner.run_benchmark(
        documents=docs,
        queries=subset_queries,
        systems=[raw_sys, regex_sys],
        retriever=retriever,
        suite_name=cfg.name,
        top_k=cfg.top_k,
        corpus_path=corpus_path,
        queries_path=queries_path,
    )

    assert report.suite_name == "retrieval_faq"
    assert report.retriever_id == "bm25-lexical"
    assert report.corpus_size == 80
    assert report.query_count == len(subset_queries)
    assert len(report.corpus_sha256) == 64
    assert len(report.queries_sha256) == 64
    assert len(report.results) == 2

    raw_res = report.results[0]
    assert raw_res.system_id == "raw-identity"
    assert raw_res.delta_hit_at_1 == 0.0
    assert raw_res.delta_hit_at_3 == 0.0
    assert raw_res.delta_hit_at_5 == 0.0
    assert raw_res.delta_mrr_at_10 == 0.0
    assert raw_res.wins == 0
    assert raw_res.losses == 0
    assert raw_res.neutrals == len(subset_queries)
    assert raw_res.net_win_rate == 0.0

    for res in report.results:
        assert res.wins + res.losses + res.neutrals == len(subset_queries)
        assert len(res.sample_results) == len(subset_queries)
        assert "noisy_colloquial" in res.slice_breakdowns
        assert "negative_controls_rag" in res.slice_breakdowns
        for slice_sum in res.slice_breakdowns.values():
            assert slice_sum.wins + slice_sum.losses + slice_sum.neutrals == slice_sum.query_count


def test_retrieval_runner_invalid_qrel_raises() -> None:
    docs = [
        CorpusDocument(
            doc_id="doc-01",
            title="Reset Kata Sandi",
            text="Atur ulang kata sandi melalui menu keamanan.",
            domain="account_policy",
        )
    ]
    bad_query = RetrievalQuery(
        query_id="q-bad",
        dataset_version="v0.2.0",
        slice="noisy_colloquial",
        domain="account_policy",
        raw_query="gimana reset pw?",
        relevant_doc_ids=["missing-doc"],
        negative_control=False,
    )

    with pytest.raises(ValueError, match="missing-doc"):
        RetrievalRunner.run_benchmark(
            documents=docs,
            queries=[bad_query],
            systems=[RawAdapter()],
            retriever=BM25Retriever(),
        )


def test_retrieval_reporters_render_cp1252_safe() -> None:
    cfg, docs, queries, corpus_path, queries_path = load_retrieval_suite("retrieval_faq")
    subset_queries = queries[:10] + queries[-5:]
    report = RetrievalRunner.run_benchmark(
        documents=docs,
        queries=subset_queries,
        systems=[RawAdapter(), SimpleRegexBaseline()],
        retriever=BM25Retriever(),
        suite_name=cfg.name,
        top_k=cfg.top_k,
        corpus_path=corpus_path,
        queries_path=queries_path,
    )

    raw_bytes = BytesIO()
    cp1252_stream = TextIOWrapper(raw_bytes, encoding="cp1252", errors="strict")
    console = Console(file=cp1252_stream, no_color=True, width=180)
    ConsoleReporter(console=console).render_retrieval_benchmark(report)
    cp1252_stream.flush()
    rendered = raw_bytes.getvalue().decode("cp1252")

    assert "Tier 3.2: RAG Semantic Retrieval Benchmark" in rendered
    assert "Delta Hit@1" in rendered
    assert "Delta MRR@10" in rendered
    assert "noisy_colloquial" in rendered
    assert "negative_controls_rag" in rendered

    md = MarkdownReporter.render_retrieval_benchmark(report)
    assert "# RAG Retrieval Benchmark Report" in md
    assert "Corpus SHA-256" in md
    assert "Queries SHA-256" in md
    assert "noisy_colloquial" in md
    assert "negative_controls_rag" in md
