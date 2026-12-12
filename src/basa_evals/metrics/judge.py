"""Pure-Python pairwise judge reconciliation and summary metric calculators."""

from typing import Literal

from basa_evals.core.schema import (
    JudgeSliceSummary,
    JudgeTaskSummary,
    SampleJudgeResult,
)


def reconcile_ab_verdicts(
    forward_winner: Literal["raw", "norm", "tie"],
    reverse_winner: Literal["raw", "norm", "tie"] | None,
) -> tuple[Literal["win", "loss", "tie"], bool]:
    """Reconcile forward `(raw, norm)` and reverse `(norm, raw)` verdicts.

    When position swapping is active (`reverse_winner is not None`), any
    disagreement between passes is conservatively reconciled to `tie` with
    `position_consistent=False`.
    """
    if reverse_winner is None:
        if forward_winner == "norm":
            return "win", True
        if forward_winner == "raw":
            return "loss", True
        return "tie", True

    if forward_winner != reverse_winner:
        return "tie", False
    if forward_winner == "norm":
        return "win", True
    if forward_winner == "raw":
        return "loss", True
    return "tie", True


def _aggregate_counts(
    results: list[SampleJudgeResult],
) -> tuple[int, int, int, int, float, float, float, float, float]:
    n = len(results)
    if n == 0:
        return 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 1.0

    wins = sum(1 for r in results if r.outcome == "win")
    losses = sum(1 for r in results if r.outcome == "loss")
    ties = sum(1 for r in results if r.outcome == "tie")
    consistent = sum(1 for r in results if r.position_consistent)

    return (
        n,
        wins,
        losses,
        ties,
        wins / n,
        losses / n,
        ties / n,
        (wins - losses) / n,
        consistent / n,
    )


def compute_judge_summary(
    system_id: str,
    judge_id: str,
    swap_positions: bool,
    sample_results: list[SampleJudgeResult],
) -> JudgeTaskSummary:
    """Aggregate pairwise judge outcomes overall and per dataset slice."""
    n, wins, losses, ties, win_rate, loss_rate, tie_rate, net_win_rate, pos_rate = (
        _aggregate_counts(sample_results)
    )

    by_slice: dict[str, list[SampleJudgeResult]] = {}
    for res in sample_results:
        by_slice.setdefault(res.slice_name, []).append(res)

    slice_breakdowns: dict[str, JudgeSliceSummary] = {}
    for slice_name, slice_items in sorted(by_slice.items()):
        sn, sw, sl, st, swr, slr, str_, snwr, spr = _aggregate_counts(slice_items)
        slice_breakdowns[slice_name] = JudgeSliceSummary(
            slice_name=slice_name,
            sample_count=sn,
            wins=sw,
            losses=sl,
            ties=st,
            win_rate=swr,
            loss_rate=slr,
            tie_rate=str_,
            net_win_rate=snwr,
            position_consistency_rate=spr,
        )

    return JudgeTaskSummary(
        system_id=system_id,
        judge_id=judge_id,
        sample_count=n,
        swap_positions=swap_positions,
        wins=wins,
        losses=losses,
        ties=ties,
        win_rate=win_rate,
        loss_rate=loss_rate,
        tie_rate=tie_rate,
        net_win_rate=net_win_rate,
        position_consistency_rate=pos_rate,
        slice_breakdowns=slice_breakdowns,
        sample_results=sample_results,
    )
