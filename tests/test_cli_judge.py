"""Tests for Tier 3.3 load_judge_suite, judge_pilot.yaml, list-judges, and judge CLI."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from basa_evals.cli import app
from basa_evals.core.loader import load_judge_suite

runner = CliRunner()


def test_load_judge_suite_valid_and_negative_control_guard(tmp_path: Path) -> None:
    cfg, samples, hashes = load_judge_suite("judge_pilot")
    assert cfg.name == "judge_pilot"
    assert cfg.tier == "judge"
    assert len(samples) == 210
    neg_ratio = sum(1 for s in samples if s.negative_control) / len(samples)
    assert neg_ratio >= 0.20
    assert "negative_controls_kbbi" in hashes

    bad_yaml = tmp_path / "bad_judge.yaml"
    bad_yaml.write_text(
        "\n".join(
            [
                "name: bad_judge",
                "tier: judge",
                "dataset_version: v1.0.0",
                "slices:",
                '  - {path: "gold/slang_lexical_v1.jsonl", slice_name: slang_lexical}',
                "systems:",
                "  - {system_id: raw-identity, adapter: raw}",
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="negative"):
        load_judge_suite(bad_yaml)


def test_cli_list_judges(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    res_no_key = runner.invoke(app, ["list-judges"])
    assert res_no_key.exit_code == 0
    assert "mock-judge" in res_no_key.output
    assert "openai-judge" in res_no_key.output
    assert "OPENAI_API_KEY" in res_no_key.output

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    res_with_key = runner.invoke(app, ["list-judges"])
    assert res_with_key.exit_code == 0
    assert "Ready" in res_with_key.output


def test_cli_judge_mock_run_and_missing_key_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    res = runner.invoke(
        app,
        [
            "judge",
            "--suite",
            "judge_pilot",
            "--judge",
            "mock-judge",
            "--systems",
            "raw-identity,basa-default",
            "--limit",
            "10",
            "--output-dir",
            str(tmp_path),
        ],
    )
    assert res.exit_code == 0
    assert "raw-identity" in res.output
    assert "basa-default" in res.output
    json_files = list(tmp_path.glob("judge_report_*.json"))
    md_files = list(tmp_path.glob("judge_report_*.md"))
    assert len(json_files) == 1
    assert len(md_files) == 1
    assert "0.0%" in md_files[0].read_text(encoding="utf-8")

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    err_res = runner.invoke(
        app,
        [
            "judge",
            "--suite",
            "judge_pilot",
            "--judge",
            "openai-judge",
            "--systems",
            "raw-identity",
            "--limit",
            "2",
        ],
    )
    assert err_res.exit_code != 0
    assert "OPENAI_API_KEY" in err_res.output
