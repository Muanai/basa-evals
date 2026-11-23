"""Unit and invariant tests for pure-Python RAG retrieval metric calculators."""

import pytest

from basa_evals.metrics.retrieval import (
    compute_retrieval_metrics,
    compute_retrieval_outcome,
    compute_retrieval_summary,
    find_first_relevant_rank,
)


def test_compute_retrieval_metrics_closed_form() -> None:
    relevant = [{"d1"}, {"d2"}, {"d3"}, {"d4"}]
    rankings = [
        ["d1", "d9"],                          # rank 1 -> Hit@1/3/5=1, RR=1.0
        ["d9", "d8", "d2"],                    # rank 3 -> Hit@3/5=1, RR=1/3
        ["d9", "d8", "d7", "d6", "d3"],        # rank 5 -> Hit@5=1, RR=0.2
        ["d9", "d8", "d7", "d6", "d5", "d4"],  # rank 6 -> Hit@1/3/5=0, RR=1/6
    ]
    m = compute_retrieval_metrics(relevant, rankings, top_k=10)
    assert m.query_count == 4
    assert m.hit_at_1 == pytest.approx(0.25)
    assert m.hit_at_3 == pytest.approx(0.50)
    assert m.hit_at_5 == pytest.approx(0.75)
    assert m.mrr_at_10 == pytest.approx((1.0 + 1 / 3 + 0.2 + 1 / 6) / 4)
    assert 0.0 <= m.hit_at_1 <= m.hit_at_3 <= m.hit_at_5 <= 1.0
    assert m.hit_at_1 <= m.mrr_at_10 <= 1.0


def test_deduplication_and_top_k_cutoff() -> None:
    # Duplicate doc_ids must deduplicate preserving first occurrence before rank & top_k slice
    rank = find_first_relevant_rank(["d9", "d9", "d1", "d1"], {"d1"}, top_k=3)
    assert rank == 2
    miss = find_first_relevant_rank(["d9", "d9", "d8", "d1"], {"d1"}, top_k=2)
    assert miss is None


def test_empty_and_division_by_zero_safety() -> None:
    empty = compute_retrieval_metrics([], [], top_k=10)
    assert empty.query_count == 0
    assert empty.hit_at_1 == 0.0
    assert empty.hit_at_3 == 0.0
    assert empty.hit_at_5 == 0.0
    assert empty.mrr_at_10 == 0.0

    with pytest.raises(ValueError, match="Mismatch"):
        compute_retrieval_metrics([{"d1"}], [], top_k=10)


def test_outcome_partition_and_slice_breakdowns() -> None:
    assert compute_retrieval_outcome(None, 2) == "win"
    assert compute_retrieval_outcome(4, 1) == "win"
    assert compute_retrieval_outcome(2, None) == "loss"
    assert compute_retrieval_outcome(1, 3) == "loss"
    assert compute_retrieval_outcome(1, 1) == "neutral"
    assert compute_retrieval_outcome(None, None) == "neutral"

    summary = compute_retrieval_summary(
        system_id="basa-default",
        retriever_id="bm25-lexical",
        corpus_size=20,
        top_k=10,
        query_ids=["q1", "q2", "q3"],
        slice_names=["noisy_colloquial", "noisy_colloquial", "negative_controls_rag"],
        raw_queries=["gimana pw?", "ongkir brp?", "Apa itu SLA?"],
        pred_queries=["bagaimana kata sandi?", "ongkos kirim berapa?", "apa itu sla?"],
        relevant_doc_ids_list=[["d1"], ["d2"], ["d3"]],
        raw_rankings=[["d9", "d1"], ["d2"], ["d3"]],
        norm_rankings=[["d1", "d9"], ["d2"], ["d9", "d3"]],
    )
    assert summary.wins == 1
    assert summary.losses == 1
    assert summary.neutrals == 1
    assert summary.wins + summary.losses + summary.neutrals == 3
    assert summary.net_win_rate == pytest.approx(0.0)
    assert summary.slice_breakdowns["noisy_colloquial"].delta_hit_at_1 == pytest.approx(0.5)
    assert summary.slice_breakdowns["negative_controls_rag"].losses == 1
