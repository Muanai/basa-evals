"""Execution runner for Tier 3.3 pairwise LLM-as-a-Judge evaluation."""

import platform
import sys
import uuid
from datetime import UTC, datetime
from typing import Literal

from basa_evals import __version__
from basa_evals.adapters.base import BasePreprocessor
from basa_evals.core.provenance import get_git_commit
from basa_evals.core.schema import (
    JudgeBenchmarkReport,
    JudgeTaskSummary,
    RunProvenance,
    Sample,
    SampleJudgeResult,
)
from basa_evals.llm.base import JudgeAdapter
from basa_evals.metrics.judge import compute_judge_summary, reconcile_ab_verdicts


def _map_forward(winner: Literal["a", "b", "tie"]) -> Literal["raw", "norm", "tie"]:
    if winner == "a":
        return "raw"
    if winner == "b":
        return "norm"
    return "tie"


def _map_reverse(winner: Literal["a", "b", "tie"]) -> Literal["raw", "norm", "tie"]:
    if winner == "a":
        return "norm"
    if winner == "b":
        return "raw"
    return "tie"


class JudgeRunner:
    """Orchestrates pairwise evaluation with identity short-circuiting and A/B swap debiasing."""

    def run_benchmark(
        self,
        samples: list[Sample],
        systems: list[BasePreprocessor],
        judge: JudgeAdapter,
        suite_name: str = "default",
        swap_positions: bool = True,
        dataset_hashes: dict[str, str] | None = None,
    ) -> JudgeBenchmarkReport:
        """Evaluate multiple normalizers against raw inputs under a JudgeAdapter."""
        run_id = str(uuid.uuid4())
        timestamp = datetime.now(UTC).isoformat()
        provenance = RunProvenance(
            git_commit=get_git_commit(),
            basa_evals_version=__version__,
            python_version=sys.version.split()[0],
            platform_system=platform.system(),
            platform_machine=platform.machine(),
        )

        raw_texts = [s.raw_input for s in samples]
        results: list[JudgeTaskSummary] = []

        for sys_adapter in systems:
            norm_texts = sys_adapter.process_batch(raw_texts)
            sample_results: list[SampleJudgeResult] = []

            for sample, raw_text, pred_text in zip(samples, raw_texts, norm_texts, strict=True):
                if pred_text == raw_text:
                    forward_winner: Literal["raw", "norm", "tie"] = "tie"
                    reverse_winner: Literal["raw", "norm", "tie"] | None = (
                        "tie" if swap_positions else None
                    )
                    outcome: Literal["win", "loss", "tie"] = "tie"
                    consistent = True
                    rationale = "Exact identity (no normalization changes)."
                else:
                    fwd_verdict = judge.judge_pair(
                        raw_text,
                        raw_text,
                        pred_text,
                        slice_name=sample.slice,
                        protected_entities=sample.metadata.protected_entities,
                    )
                    forward_winner = _map_forward(fwd_verdict.winner)
                    rationale = fwd_verdict.rationale

                    if swap_positions:
                        rev_verdict = judge.judge_pair(
                            raw_text,
                            pred_text,
                            raw_text,
                            slice_name=sample.slice,
                            protected_entities=sample.metadata.protected_entities,
                        )
                        reverse_winner = _map_reverse(rev_verdict.winner)
                    else:
                        reverse_winner = None

                    outcome, consistent = reconcile_ab_verdicts(forward_winner, reverse_winner)

                sample_results.append(
                    SampleJudgeResult(
                        sample_id=sample.id,
                        slice_name=sample.slice,
                        raw_text=raw_text,
                        pred_text=pred_text,
                        forward_winner=forward_winner,
                        reverse_winner=reverse_winner,
                        outcome=outcome,
                        position_consistent=consistent,
                        rationale=rationale,
                    )
                )

            results.append(
                compute_judge_summary(
                    system_id=sys_adapter.system_id,
                    judge_id=judge.judge_id,
                    swap_positions=swap_positions,
                    sample_results=sample_results,
                )
            )

        return JudgeBenchmarkReport(
            run_id=run_id,
            timestamp=timestamp,
            provenance=provenance,
            suite_name=suite_name,
            judge_id=judge.judge_id,
            sample_count=len(samples),
            swap_positions=swap_positions,
            systems=[s.system_id for s in systems],
            dataset_hashes=dataset_hashes or {},
            results=results,
        )
