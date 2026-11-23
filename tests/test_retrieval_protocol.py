"""Protocol and Pydantic schema contract tests for RAG retrieval benchmarks."""

import pytest
from pydantic import ValidationError

from basa_evals.core.schema import (
    CorpusDocument,
    RetrievalBenchmarkReport,
    RetrievalMetrics,
    RetrievalQuery,
    RetrievalRunConfig,
    RetrievalSliceSummary,
    RetrievalTaskSummary,
    RunProvenance,
    SampleRetrievalResult,
    SystemRunConfig,
)


def test_retrieval_schema_contracts() -> None:
    doc = CorpusDocument(
        doc_id="doc-0001",
        title="Reset Kata Sandi",
        text="Pengguna dapat mereset kata sandi melalui menu Pengaturan Keamanan.",
        domain="account_policy",
    )
    query = RetrievalQuery(
        query_id="q-0001",
        dataset_version="v0.2.0",
        slice="negative_controls_rag",
        domain="saas_cloud",
        raw_query="Bagaimana cara mengatur PostgreSQL read replica?",
        relevant_doc_ids=[doc.doc_id],
        negative_control=True,
        protected_entities=["PostgreSQL"],
    )
    cfg = RetrievalRunConfig(
        name="retrieval_faq",
        corpus_path="downstream/rag_faq/corpus_v1.jsonl",
        queries_path="downstream/rag_faq/queries_v1.jsonl",
        systems=[SystemRunConfig(system_id="raw-identity", adapter="raw")],
    )
    raw_m = RetrievalMetrics(
        hit_at_1=0.5, hit_at_3=0.75, hit_at_5=1.0, mrr_at_10=0.67, query_count=4
    )
    norm_m = RetrievalMetrics(
        hit_at_1=0.75, hit_at_3=1.0, hit_at_5=1.0, mrr_at_10=0.88, query_count=4
    )
    sample_res = SampleRetrievalResult(
        query_id=query.query_id,
        slice_name=query.slice,
        raw_query=query.raw_query,
        pred_query=query.raw_query,
        relevant_doc_ids=[doc.doc_id],
        raw_top_k=["doc-0002", doc.doc_id],
        norm_top_k=[doc.doc_id, "doc-0002"],
        raw_rank=2,
        norm_rank=1,
        outcome="win",
    )
    slice_sum = RetrievalSliceSummary(
        slice_name="noisy_colloquial",
        query_count=4,
        raw_metrics=raw_m,
        norm_metrics=norm_m,
        delta_hit_at_1=0.25,
        delta_hit_at_3=0.25,
        delta_hit_at_5=0.0,
        delta_mrr_at_10=0.21,
        wins=1,
        losses=0,
        neutrals=3,
        net_win_rate=0.25,
    )
    summary = RetrievalTaskSummary(
        system_id="basa-default",
        retriever_id="bm25-lexical",
        query_count=4,
        corpus_size=80,
        top_k=10,
        raw_metrics=raw_m,
        norm_metrics=norm_m,
        delta_hit_at_1=0.25,
        delta_hit_at_3=0.25,
        delta_hit_at_5=0.0,
        delta_mrr_at_10=0.21,
        wins=1,
        losses=0,
        neutrals=3,
        net_win_rate=0.25,
        slice_breakdowns={"noisy_colloquial": slice_sum},
        sample_results=[sample_res],
    )
    report = RetrievalBenchmarkReport(
        run_id="run-rag-01",
        timestamp="2026-11-23T12:00:00Z",
        provenance=RunProvenance(
            git_commit="abc123",
            basa_evals_version="0.2.0",
            python_version="3.12.6",
            platform_system="Windows",
            platform_machine="AMD64",
        ),
        suite_name=cfg.name,
        retriever_id="bm25-lexical",
        corpus_size=80,
        query_count=4,
        top_k=cfg.top_k,
        systems=["basa-default"],
        corpus_sha256="a" * 64,
        queries_sha256="b" * 64,
        results=[summary],
    )
    assert report.retriever_id == "bm25-lexical"
    assert cfg.tier == "retrieval"
    assert cfg.default_retriever == "bm25-lexical"


def test_retrieval_query_validators_reject_invalid_controls_and_missing_entities() -> None:
    with pytest.raises(ValidationError, match="negative_control=True"):
        RetrievalQuery(
            query_id="bad-ctrl",
            dataset_version="v0.2.0",
            slice="negative_controls_rag",
            domain="saas_cloud",
            raw_query="Bagaimana status server Kafka saat ini?",
            relevant_doc_ids=["doc-0001"],
            negative_control=False,
        )

    with pytest.raises(ValidationError, match="protected entity"):
        RetrievalQuery(
            query_id="bad-ent",
            dataset_version="v0.2.0",
            slice="negative_controls_rag",
            domain="saas_cloud",
            raw_query="Bagaimana status server database saat ini?",
            relevant_doc_ids=["doc-0001"],
            negative_control=True,
            protected_entities=["PostgreSQL"],
        )

    with pytest.raises(ValidationError):
        RetrievalQuery(
            query_id="empty-qrels",
            dataset_version="v0.2.0",
            slice="noisy_colloquial",
            domain="fintech",
            raw_query="kenapa trf gagal?",
            relevant_doc_ids=[],
        )
