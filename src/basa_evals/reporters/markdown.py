"""Markdown report generator with full provenance footers."""

from basa_evals.core.schema import (
    DownstreamBenchmarkReport,
    EvaluationReport,
    JudgeBenchmarkReport,
    RetrievalBenchmarkReport,
    TokenizerBenchmarkReport,
)


def format_val(val: float | None, as_pct: bool = True) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100:.1f}%" if as_pct else f"{val:.4f}"


def generate_markdown_report(report: EvaluationReport) -> str:
    """Generate Markdown representation of an EvaluationReport."""
    lines: list[str] = [
        f"# Evaluation Run: {report.run_name}",
        "",
        f"- **Run ID:** `{report.run_id}`",
        f"- **Timestamp:** `{report.timestamp}`",
        f"- **Dataset Version:** `{report.dataset_version}`",
        f"- **Git Commit:** `{report.git_commit or 'unknown'}`",
        f"- **Gate Mode:** `{report.gate_mode}`",
        f"- **Overall Gate Verdict:** `{'PASSED' if report.gate.passed else 'FAILED'}`",
        "",
        "## Leaderboard",
        "",
        "| System | Version | EM exact | EM casefold | CER | WER | ONER | UNER | Entity |",
        "|---|:---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for res in report.results:
        agg = res.aggregate
        lines.append(
            f"| `{res.system_id}` | `{res.system_version or 'in-repo'}` | "
            f"{format_val(agg['exact_match'].score)} | "
            f"{format_val(agg['exact_match_casefold'].score)} | "
            f"{format_val(agg['cer'].score, False)} | "
            f"{format_val(agg['wer'].score, False)} | "
            f"{format_val(agg['oner'].score)} | "
            f"{format_val(agg['uner'].score)} | "
            f"{format_val(agg['entity_preservation'].score)} |"
        )

    lines.extend(
        [
            "",
            "## Gate Evaluation",
            "",
            "| Slice | Criterion | Threshold | Observed | Eligible Tokens | Status | Reason |",
            "|---|:---:|---:|---:|---:|:---:|---|",
        ]
    )

    for check in report.gate.checks:
        status = "PASSED" if check.passed else "**FAILED**"
        obs = f"{check.observed:.4f}" if check.observed is not None else "N/A"
        thresh = f"{check.threshold:.4f}"
        elig = str(int(check.eligible)) if check.eligible is not None else "N/A"
        lines.append(
            f"| `{check.slice_name}` | `{check.criterion}` | {thresh} | {obs} | {elig} | {status} | {check.reason or '-'} |"
        )

    lines.extend(
        [
            "",
            "## Provenance & Dataset Hashes",
            "",
            "| Slice | Path | Rows | SHA-256 |",
            "|---|---|---:|---|",
        ]
    )

    for ds in report.datasets:
        lines.append(f"| `{ds.slice_name}` | `{ds.path}` | {ds.rows} | `{ds.sha256[:16]}...` |")

    lines.append("")
    return "\n".join(lines)


def generate_markdown_tokenizer_report(report: TokenizerBenchmarkReport) -> str:
    """Generate Markdown representation of a TokenizerBenchmarkReport."""
    lines: list[str] = [
        f"# Multi-Tokenizer Efficiency Benchmark Report: {report.suite_name}",
        "",
        f"- **Run ID:** `{report.run_id}`",
        f"- **Timestamp:** `{report.timestamp}`",
        f"- **Python Version:** `{report.provenance.python_version}`",
        f"- **Platform:** `{report.provenance.platform_system} ({report.provenance.platform_machine})`",
        f"- **Git Commit:** `{report.provenance.git_commit or 'unknown'}`",
        "",
        "## Cross-Model Efficiency Matrix",
        "",
        "| System | Tokenizer | Tokens (Pred / Raw) | Savings (%) | Macro CR | Raw SFI | Pred SFI | ΔSFI |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    for res in report.results:
        savings_pct = res.net_savings_rate * 100
        sign = "+" if savings_pct > 0 else ""
        dsfi_sign = "+" if res.mean_delta_sfi > 0 else ""
        lines.append(
            f"| `{res.system_id}` | `{res.tokenizer_id}` | "
            f"{res.total_pred_tokens} / {res.total_raw_tokens} | "
            f"{sign}{savings_pct:.1f}% | "
            f"{res.macro_compression_ratio:.3f}x | "
            f"{res.mean_raw_sfi:.2f} | "
            f"{res.mean_pred_sfi:.2f} | "
            f"{dsfi_sign}{res.mean_delta_sfi:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Phenomenological Slice Breakdown (Savings vs. Inflation)",
            "",
            "| System | Slice | Tokenizer | Tokens (Pred / Raw) | Savings (%) | ΔSFI | Winners / Losers / Neutral |",
            "|---|---|---|---:|---:|---:|:---:|",
        ]
    )

    for res in report.results:
        for slice_name, s_summary in sorted(res.slice_breakdowns.items()):
            s_pct = s_summary.net_savings_rate * 100
            s_sign = "+" if s_pct > 0 else ""
            lines.append(
                f"| `{res.system_id}` | `{slice_name}` | `{res.tokenizer_id}` | "
                f"{s_summary.total_pred_tokens} / {s_summary.total_raw_tokens} | "
                f"{s_sign}{s_pct:.1f}% | "
                f"{s_summary.delta_sfi:+.2f} | "
                f"{s_summary.compression_count}W / {s_summary.inflation_count}L / {s_summary.neutral_count}N |"
            )

    lines.append("")
    return "\n".join(lines)


def generate_markdown_downstream_report(report: DownstreamBenchmarkReport) -> str:
    """Generate Markdown representation of a DownstreamBenchmarkReport."""
    lines: list[str] = [
        f"# Downstream Task Benchmark Report: {report.suite_name}",
        "",
        f"- **Run ID:** `{report.run_id}`",
        f"- **Timestamp:** `{report.timestamp}`",
        f"- **Task:** `{report.task}`",
        f"- **Classifier:** `{report.classifier_id}`",
        f"- **Python Version:** `{report.provenance.python_version}`",
        f"- **Platform:** `{report.provenance.platform_system} ({report.provenance.platform_machine})`",
        f"- **Git Commit:** `{report.provenance.git_commit or 'unknown'}`",
        "",
        "## Performance Summary",
        "",
        "| System | Classifier | Raw Acc | Norm Acc | ΔAcc | Raw F1 | Norm F1 | ΔF1 | Wins / Losses / Neutral | Net Win Rate |",
        "|---|---|---:|---:|---:|---:|---:|---:|:---:|---:|",
    ]

    all_classes: list[str] = []

    for res in report.results:
        d_acc = res.delta_accuracy * 100
        d_f1 = res.delta_f1 * 100
        nwr = res.net_win_rate * 100

        lines.append(
            f"| `{res.system_id}` | `{res.classifier_id}` | "
            f"{res.raw_metrics.accuracy * 100:.2f}% | "
            f"{res.norm_metrics.accuracy * 100:.2f}% | "
            f"{d_acc:+.2f}% | "
            f"{res.raw_metrics.macro_f1 * 100:.2f}% | "
            f"{res.norm_metrics.macro_f1 * 100:.2f}% | "
            f"{d_f1:+.2f}% | "
            f"{res.wins}W / {res.losses}L / {res.neutrals}N | "
            f"{nwr:+.1f}% |"
        )

        for c in res.norm_metrics.per_class_f1:
            if c not in all_classes:
                all_classes.append(c)

    if all_classes:
        lines.extend(
            [
                "",
                "## Per-Class Macro F1 Breakdown",
                "",
            ]
        )
        sorted_classes = sorted(all_classes)
        header_cols = ["System", "Classifier"] + [f"{c.capitalize()} F1" for c in sorted_classes]
        lines.append("| " + " | ".join(header_cols) + " |")
        align_cols = ["---", "---"] + ["---:" for _ in sorted_classes]
        lines.append("| " + " | ".join(align_cols) + " |")

        for res in report.results:
            row_items = [f"`{res.system_id}`", f"`{res.classifier_id}`"]
            for c in sorted_classes:
                val = res.norm_metrics.per_class_f1.get(c, 0.0)
                row_items.append(f"{val * 100:.2f}%")
            lines.append("| " + " | ".join(row_items) + " |")

    lines.append("")
    return "\n".join(lines)


def generate_markdown_retrieval_report(report: RetrievalBenchmarkReport) -> str:
    """Generate Markdown representation of a RetrievalBenchmarkReport."""
    corpus_sha = f"{report.corpus_sha256[:16]}..." if report.corpus_sha256 else "in-memory"
    queries_sha = f"{report.queries_sha256[:16]}..." if report.queries_sha256 else "in-memory"
    lines: list[str] = [
        f"# RAG Retrieval Benchmark Report: {report.suite_name}",
        "",
        f"- **Run ID:** `{report.run_id}`",
        f"- **Timestamp:** `{report.timestamp}`",
        f"- **Retriever:** `{report.retriever_id}`",
        f"- **Corpus Docs / Queries / Top-K:** `{report.corpus_size} / {report.query_count} / {report.top_k}`",
        f"- **Corpus SHA-256:** `{corpus_sha}`",
        f"- **Queries SHA-256:** `{queries_sha}`",
        f"- **Python Version:** `{report.provenance.python_version}`",
        f"- **Platform:** `{report.provenance.platform_system} ({report.provenance.platform_machine})`",
        f"- **Git Commit:** `{report.provenance.git_commit or 'unknown'}`",
        "",
        "## Overall Retrieval Leaderboard",
        "",
        "| System | Retriever | Raw Hit@1 | Norm Hit@1 | ΔHit@1 | Raw Hit@5 | Norm Hit@5 | ΔHit@5 | Raw MRR@10 | Norm MRR@10 | ΔMRR@10 | Wins / Losses / Neutral | Net Win Rate |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|",
    ]

    for res in report.results:
        lines.append(
            f"| `{res.system_id}` | `{res.retriever_id}` | "
            f"{res.raw_metrics.hit_at_1 * 100:.2f}% | "
            f"{res.norm_metrics.hit_at_1 * 100:.2f}% | "
            f"{res.delta_hit_at_1 * 100:+.2f}% | "
            f"{res.raw_metrics.hit_at_5 * 100:.2f}% | "
            f"{res.norm_metrics.hit_at_5 * 100:.2f}% | "
            f"{res.delta_hit_at_5 * 100:+.2f}% | "
            f"{res.raw_metrics.mrr_at_10:.4f} | "
            f"{res.norm_metrics.mrr_at_10:.4f} | "
            f"{res.delta_mrr_at_10:+.4f} | "
            f"{res.wins}W / {res.losses}L / {res.neutrals}N | "
            f"{res.net_win_rate * 100:+.1f}% |"
        )

    lines.extend(
        [
            "",
            "## Slice Breakdown (Noisy Colloquial vs. Negative Controls)",
            "",
            "| System | Slice | Queries | Raw MRR@10 | Norm MRR@10 | ΔMRR@10 | ΔHit@1 | ΔHit@5 | Wins / Losses / Neutral |",
            "|---|---|---:|---:|---:|---:|---:|---:|:---:|",
        ]
    )

    for res in report.results:
        for slice_name, s_sum in sorted(res.slice_breakdowns.items()):
            lines.append(
                f"| `{res.system_id}` | `{slice_name}` | {s_sum.query_count} | "
                f"{s_sum.raw_metrics.mrr_at_10:.4f} | "
                f"{s_sum.norm_metrics.mrr_at_10:.4f} | "
                f"{s_sum.delta_mrr_at_10:+.4f} | "
                f"{s_sum.delta_hit_at_1 * 100:+.2f}% | "
                f"{s_sum.delta_hit_at_5 * 100:+.2f}% | "
                f"{s_sum.wins}W / {s_sum.losses}L / {s_sum.neutrals}N |"
            )

    lines.append("")
    return "\n".join(lines)


def generate_markdown_judge_report(report: JudgeBenchmarkReport) -> str:
    """Generate a Markdown Tier 3.3 pairwise LLM-as-a-Judge report."""
    lines: list[str] = [
        f"# Pairwise LLM-as-a-Judge Benchmark Report: {report.suite_name}",
        "",
        f"- **Run ID:** `{report.run_id}`",
        f"- **Timestamp:** `{report.timestamp}`",
        f"- **Judge:** `{report.judge_id}`",
        f"- **Samples / A-B Swap:** `{report.sample_count} / {report.swap_positions}`",
        f"- **Python Version:** `{report.provenance.python_version}`",
        f"- **Platform:** `{report.provenance.platform_system} ({report.provenance.platform_machine})`",
        f"- **Git Commit:** `{report.provenance.git_commit or 'unknown'}`",
        "",
        "## Overall Pairwise Judge Leaderboard",
        "",
        "| System | Judge | Samples | Wins | Losses | Ties | Win % | Net Win Rate | Pos Consistency |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for res in report.results:
        lines.append(
            f"| `{res.system_id}` | `{res.judge_id}` | {res.sample_count} | "
            f"{res.wins} | {res.losses} | {res.ties} | "
            f"{res.win_rate * 100:.1f}% | "
            f"{res.net_win_rate * 100:+.1f}% | "
            f"{res.position_consistency_rate * 100:.1f}% |"
        )

    lines.extend(
        [
            "",
            "## Slice Breakdown (Phenomenon Slices vs. Negative Controls)",
            "",
            "| System | Slice | Samples | Wins / Losses / Ties | Net Win Rate | Pos Consistency |",
            "|---|---|---:|:---:|---:|---:|",
        ]
    )

    for res in report.results:
        for slice_name, s_sum in sorted(res.slice_breakdowns.items()):
            lines.append(
                f"| `{res.system_id}` | `{slice_name}` | {s_sum.sample_count} | "
                f"{s_sum.wins}W / {s_sum.losses}L / {s_sum.ties}T | "
                f"{s_sum.net_win_rate * 100:+.1f}% | "
                f"{s_sum.position_consistency_rate * 100:.1f}% |"
            )

    lines.append("")
    return "\n".join(lines)


class MarkdownReporter:
    """Markdown report generator wrapper."""

    @staticmethod
    def render_report(report: EvaluationReport) -> str:
        """Render standard intrinsic evaluation report."""
        return generate_markdown_report(report)

    @staticmethod
    def render_tokenizer_benchmark(report: TokenizerBenchmarkReport) -> str:
        """Render multi-tokenizer benchmark report."""
        return generate_markdown_tokenizer_report(report)

    @staticmethod
    def render_downstream_benchmark(report: DownstreamBenchmarkReport) -> str:
        """Render downstream classification benchmark report."""
        return generate_markdown_downstream_report(report)

    @staticmethod
    def render_retrieval_benchmark(report: RetrievalBenchmarkReport) -> str:
        """Render RAG semantic retrieval benchmark report."""
        return generate_markdown_retrieval_report(report)

    @staticmethod
    def render_judge_benchmark(report: JudgeBenchmarkReport) -> str:
        """Render Tier 3.3 pairwise LLM-as-a-Judge benchmark report."""
        return generate_markdown_judge_report(report)
