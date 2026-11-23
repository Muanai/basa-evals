"""CLI integration tests for RAG retrieval commands and extra-bracket escaping."""

import json
import sys
from pathlib import Path

import pytest
import yaml  # type: ignore[import-untyped]
from typer.testing import CliRunner

from basa_evals.cli import app

runner = CliRunner()


def test_cli_list_retrievers() -> None:
    result = runner.invoke(app, ["list-retrievers"])
    assert result.exit_code == 0
    assert "bm25-lexical" in result.output
    assert "multilingual-e5-small" in result.output
    assert "bge-m3" in result.output


def test_cli_retrieve_bm25_run(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        [
            "retrieve",
            "--suite",
            "retrieval_faq",
            "--systems",
            "raw-identity,simple-regex",
            "--retriever",
            "bm25-lexical",
            "--output-dir",
            str(tmp_path),
        ],
    )
    assert result.exit_code == 0
    assert "Tier 3.2: RAG Semantic Retrieval Benchmark" in result.output
    assert "raw-identity" in result.output
    assert "simple-regex" in result.output

    json_reports = list(tmp_path.glob("retrieval_report_*.json"))
    md_reports = list(tmp_path.glob("retrieval_report_*.md"))
    assert len(json_reports) == 1
    assert len(md_reports) == 1

    data = json.loads(json_reports[0].read_text(encoding="utf-8"))
    assert data["retriever_id"] == "bm25-lexical"
    assert data["corpus_size"] == 80
    assert data["query_count"] == 120
    assert data["systems"] == ["raw-identity", "simple-regex"]


def test_cli_list_commands_preserve_extra_brackets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "transformers", None)
    monkeypatch.setitem(sys.modules, "torch", None)

    tok_res = runner.invoke(app, ["list-tokenizers"])
    clf_res = runner.invoke(app, ["list-classifiers"])
    ret_res = runner.invoke(app, ["list-retrievers"])

    assert tok_res.exit_code == 0
    assert clf_res.exit_code == 0
    assert ret_res.exit_code == 0
    assert "basa-evals[tokenizers]" in tok_res.output
    assert "basa-evals[downstream]" in clf_res.output
    assert "basa-evals[downstream]" in ret_res.output


def test_downstream_smsa_suite_has_basa_concise() -> None:
    repo_root = Path(__file__).parent.parent
    root_yaml = repo_root / "configs/suites/downstream_smsa.yaml"
    pkg_yaml = repo_root / "src/basa_evals/configs/suites/downstream_smsa.yaml"
    assert root_yaml.read_bytes() == pkg_yaml.read_bytes()

    cfg = yaml.safe_load(root_yaml.read_text(encoding="utf-8"))
    sys_ids = [s["system_id"] for s in cfg["systems"]]
    assert "basa-concise" in sys_ids
