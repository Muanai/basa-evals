"""Tests for Tier 3.3 pairwise judge schemas and A/B reconciliation metrics."""

from basa_evals.core.schema import JudgeRunConfig, JudgeVerdict, SampleJudgeResult
from basa_evals.metrics.judge import compute_judge_summary, reconcile_ab_verdicts


def test_reconcile_ab_verdicts_truth_table() -> None:
    assert reconcile_ab_verdicts("norm", "norm") == ("win", True)
    assert reconcile_ab_verdicts("raw", "raw") == ("loss", True)
    assert reconcile_ab_verdicts("tie", "tie") == ("tie", True)
    assert reconcile_ab_verdicts("norm", "raw") == ("tie", False)
    assert reconcile_ab_verdicts("raw", "norm") == ("tie", False)
    assert reconcile_ab_verdicts("norm", "tie") == ("tie", False)
    assert reconcile_ab_verdicts("tie", "raw") == ("tie", False)
    assert reconcile_ab_verdicts("norm", None) == ("win", True)
    assert reconcile_ab_verdicts("raw", None) == ("loss", True)
    assert reconcile_ab_verdicts("tie", None) == ("tie", True)


def test_compute_judge_summary_partition_and_empty_safety() -> None:
    empty = compute_judge_summary("raw-identity", "mock-judge", True, [])
    assert empty.sample_count == 0
    assert empty.win_rate == 0.0
    assert empty.loss_rate == 0.0
    assert empty.tie_rate == 0.0
    assert empty.net_win_rate == 0.0
    assert empty.position_consistency_rate == 1.0
    assert empty.slice_breakdowns == {}

    results = [
        SampleJudgeResult(
            sample_id="s1",
            slice_name="slang_lexical",
            raw_text="gak tau",
            pred_text="tidak tahu",
            forward_winner="norm",
            reverse_winner="norm",
            outcome="win",
            position_consistent=True,
        ),
        SampleJudgeResult(
            sample_id="s2",
            slice_name="slang_lexical",
            raw_text="bgst",
            pred_text="bangsat",
            forward_winner="norm",
            reverse_winner="raw",
            outcome="tie",
            position_consistent=False,
        ),
        SampleJudgeResult(
            sample_id="s3",
            slice_name="negative_controls_kbbi",
            raw_text="lalu lintas",
            pred_text="kemudian lintas",
            forward_winner="raw",
            reverse_winner="raw",
            outcome="loss",
            position_consistent=True,
        ),
    ]
    summary = compute_judge_summary("basa-default", "mock-judge", True, results)
    assert summary.wins + summary.losses + summary.ties == 3
    assert summary.wins == 1
    assert summary.losses == 1
    assert summary.ties == 1
    assert summary.net_win_rate == 0.0
    assert abs(summary.position_consistency_rate - (2 / 3)) < 1e-9
    assert set(summary.slice_breakdowns.keys()) == {"negative_controls_kbbi", "slang_lexical"}
    assert summary.slice_breakdowns["slang_lexical"].wins == 1
    assert summary.slice_breakdowns["slang_lexical"].ties == 1
    assert summary.slice_breakdowns["negative_controls_kbbi"].losses == 1

    assert JudgeVerdict(winner="a", rationale="Cleaner.").winner == "a"
    cfg = JudgeRunConfig(name="judge_pilot", slices=[], systems=[])
    assert cfg.tier == "judge"
    assert cfg.swap_positions is True
    assert cfg.default_judge == "mock-judge"
