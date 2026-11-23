"""Pure-Python ranked retrieval metrics and normalization outcome calculators."""

from typing import Literal

from basa_evals.core.schema import (
    RetrievalMetrics,
    RetrievalSliceSummary,
    RetrievalTaskSummary,
    SampleRetrievalResult,
)


def _dedupe_top_k(ranked_doc_ids: list[str], top_k: int) -> list[str]:
    """Deduplicate retrieved doc IDs preserving first-seen order and truncate to top_k."""
    if top_k <= 0:
        return []
    return list(dict.fromkeys(ranked_doc_ids))[:top_k]


def find_first_relevant_rank(
    ranked_doc_ids: list[str],
    relevant_doc_ids: set[str],
    top_k: int = 10,
) -> int | None:
    """Return 1-based rank of the highest-ranked relevant document within top_k, or None."""
    if not relevant_doc_ids:
        return None
    for idx, doc_id in enumerate(_dedupe_top_k(ranked_doc_ids, top_k), start=1):
        if doc_id in relevant_doc_ids:
            return idx
    return None


def compute_retrieval_metrics(
    relevant_sets: list[set[str]],
    rankings: list[list[str]],
    top_k: int = 10,
) -> RetrievalMetrics:
    """Compute Hit@1, Hit@3, Hit@5, and MRR@10 across queries."""
    if len(relevant_sets) != len(rankings):
        raise ValueError(
            f"Mismatch between relevant_sets ({len(relevant_sets)}) and rankings ({len(rankings)})."
        )

    n_queries = len(relevant_sets)
    if n_queries == 0:
        return RetrievalMetrics(
            hit_at_1=0.0,
            hit_at_3=0.0,
            hit_at_5=0.0,
            mrr_at_10=0.0,
            query_count=0,
        )

    hit_1 = 0
    hit_3 = 0
    hit_5 = 0
    rr_sum = 0.0
    mrr_cutoff = min(top_k, 10)

    for rel_set, ranked in zip(relevant_sets, rankings, strict=True):
        rank = find_first_relevant_rank(ranked, rel_set, top_k=top_k)
        if rank is not None:
            if rank <= 1:
                hit_1 += 1
            if rank <= 3:
                hit_3 += 1
            if rank <= 5:
                hit_5 += 1
            if rank <= mrr_cutoff:
                rr_sum += 1.0 / rank

    return RetrievalMetrics(
        hit_at_1=hit_1 / n_queries,
        hit_at_3=hit_3 / n_queries,
        hit_at_5=hit_5 / n_queries,
        mrr_at_10=rr_sum / n_queries,
        query_count=n_queries,
    )


def compute_retrieval_outcome(
    raw_rank: int | None,
    norm_rank: int | None,
) -> Literal["win", "loss", "neutral"]:
    """Partition a query into win, loss, or neutral based on exact integer rank movement."""
    if raw_rank == norm_rank:
        return "neutral"
    if raw_rank is None:
        return "win"
    if norm_rank is None:
        return "loss"
    return "win" if norm_rank < raw_rank else "loss"


def _compute_metrics_and_counts(
    relevant_sets: list[set[str]],
    raw_rankings: list[list[str]],
    norm_rankings: list[list[str]],
    outcomes: list[Literal["win", "loss", "neutral"]],
    top_k: int,
) -> tuple[RetrievalMetrics, RetrievalMetrics, int, int, int, float]:
    """Compute raw/norm RetrievalMetrics and outcome tallies over a query slice."""
    raw_metrics = compute_retrieval_metrics(relevant_sets, raw_rankings, top_k=top_k)
    norm_metrics = compute_retrieval_metrics(relevant_sets, norm_rankings, top_k=top_k)
    wins = sum(1 for o in outcomes if o == "win")
    losses = sum(1 for o in outcomes if o == "loss")
    neutrals = sum(1 for o in outcomes if o == "neutral")
    n = len(outcomes)
    net_win_rate = (wins - losses) / n if n > 0 else 0.0
    return raw_metrics, norm_metrics, wins, losses, neutrals, net_win_rate


def compute_retrieval_summary(
    system_id: str,
    retriever_id: str,
    corpus_size: int,
    top_k: int,
    query_ids: list[str],
    slice_names: list[str],
    raw_queries: list[str],
    pred_queries: list[str],
    relevant_doc_ids_list: list[list[str]],
    raw_rankings: list[list[str]],
    norm_rankings: list[list[str]],
) -> RetrievalTaskSummary:
    """Aggregate overall and per-slice retrieval metrics comparing raw vs normalized queries."""
    n_queries = len(query_ids)
    fields: tuple[list[str] | list[list[str]], ...] = (
        slice_names,
        raw_queries,
        pred_queries,
        relevant_doc_ids_list,
        raw_rankings,
        norm_rankings,
    )
    if any(len(seq) != n_queries for seq in fields):
        raise ValueError("All input sequences passed to compute_retrieval_summary must have equal length.")

    relevant_sets = [set(rel_ids) for rel_ids in relevant_doc_ids_list]
    sample_results: list[SampleRetrievalResult] = []
    outcomes: list[Literal["win", "loss", "neutral"]] = []
    slice_indices: dict[str, list[int]] = {}

    for idx, (q_id, s_name, raw_q, pred_q, rel_ids, rel_set, r_rank_list, n_rank_list) in enumerate(
        zip(
            query_ids,
            slice_names,
            raw_queries,
            pred_queries,
            relevant_doc_ids_list,
            relevant_sets,
            raw_rankings,
            norm_rankings,
            strict=True,
        )
    ):
        raw_top = _dedupe_top_k(r_rank_list, top_k)
        norm_top = _dedupe_top_k(n_rank_list, top_k)
        raw_rank = find_first_relevant_rank(raw_top, rel_set, top_k=top_k)
        norm_rank = find_first_relevant_rank(norm_top, rel_set, top_k=top_k)
        outcome = compute_retrieval_outcome(raw_rank, norm_rank)
        outcomes.append(outcome)
        slice_indices.setdefault(s_name, []).append(idx)

        sample_results.append(
            SampleRetrievalResult(
                query_id=q_id,
                slice_name=s_name,
                raw_query=raw_q,
                pred_query=pred_q,
                relevant_doc_ids=rel_ids,
                raw_top_k=raw_top,
                norm_top_k=norm_top,
                raw_rank=raw_rank,
                norm_rank=norm_rank,
                outcome=outcome,
            )
        )

    raw_metrics, norm_metrics, wins, losses, neutrals, net_win_rate = _compute_metrics_and_counts(
        relevant_sets, raw_rankings, norm_rankings, outcomes, top_k
    )

    slice_breakdowns: dict[str, RetrievalSliceSummary] = {}
    for s_name, idxs in slice_indices.items():
        s_rel = [relevant_sets[i] for i in idxs]
        s_raw = [raw_rankings[i] for i in idxs]
        s_norm = [norm_rankings[i] for i in idxs]
        s_out = [outcomes[i] for i in idxs]
        s_raw_m, s_norm_m, s_wins, s_losses, s_neutrals, s_nwr = _compute_metrics_and_counts(
            s_rel, s_raw, s_norm, s_out, top_k
        )
        slice_breakdowns[s_name] = RetrievalSliceSummary(
            slice_name=s_name,
            query_count=len(idxs),
            raw_metrics=s_raw_m,
            norm_metrics=s_norm_m,
            delta_hit_at_1=s_norm_m.hit_at_1 - s_raw_m.hit_at_1,
            delta_hit_at_3=s_norm_m.hit_at_3 - s_raw_m.hit_at_3,
            delta_hit_at_5=s_norm_m.hit_at_5 - s_raw_m.hit_at_5,
            delta_mrr_at_10=s_norm_m.mrr_at_10 - s_raw_m.mrr_at_10,
            wins=s_wins,
            losses=s_losses,
            neutrals=s_neutrals,
            net_win_rate=s_nwr,
        )

    return RetrievalTaskSummary(
        system_id=system_id,
        retriever_id=retriever_id,
        query_count=n_queries,
        corpus_size=corpus_size,
        top_k=top_k,
        raw_metrics=raw_metrics,
        norm_metrics=norm_metrics,
        delta_hit_at_1=norm_metrics.hit_at_1 - raw_metrics.hit_at_1,
        delta_hit_at_3=norm_metrics.hit_at_3 - raw_metrics.hit_at_3,
        delta_hit_at_5=norm_metrics.hit_at_5 - raw_metrics.hit_at_5,
        delta_mrr_at_10=norm_metrics.mrr_at_10 - raw_metrics.mrr_at_10,
        wins=wins,
        losses=losses,
        neutrals=neutrals,
        net_win_rate=net_win_rate,
        slice_breakdowns=slice_breakdowns,
        sample_results=sample_results,
    )
