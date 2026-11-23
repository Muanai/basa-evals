"""Tests for provenance tracking, slice resolution, and suite loading."""

import json
from pathlib import Path

import pytest
import yaml  # type: ignore[import-untyped]

from basa_evals.core.loader import load_retrieval_suite, load_suite, resolve_slice
from basa_evals.core.provenance import compute_file_sha256, get_git_commit


def test_resolve_slice_package_data() -> None:
    resolved = resolve_slice("gold/slang_lexical_v1.jsonl")
    assert resolved.exists()
    assert resolved.is_file()


def test_load_pilot_suite() -> None:
    repo_root = Path(__file__).parent.parent
    suite_cfg, slices_data = load_suite(repo_root / "configs/suites/pilot_210.yaml")
    assert suite_cfg.name == "pilot_210"
    assert len(slices_data) == 7
    total_samples = sum(len(samples) for _, samples in slices_data)
    assert total_samples == 210


def test_provenance_sha() -> None:
    resolved = resolve_slice("gold/slang_lexical_v1.jsonl")
    h = compute_file_sha256(resolved)
    assert len(h) == 64
    assert isinstance(h, str)


def test_git_commit() -> None:
    commit = get_git_commit()
    # Inside git repo, this should return a 40-char sha string
    assert commit is not None
    assert len(commit) == 40


def test_load_retrieval_suite_validation_guards(tmp_path: Path) -> None:
    cfg, docs, queries, corpus_path, queries_path = load_retrieval_suite("retrieval_faq")
    assert cfg.name == "retrieval_faq"
    assert cfg.tier == "retrieval"
    assert len(docs) == 80
    assert len(queries) == 120
    assert corpus_path.exists()
    assert queries_path.exists()

    bad_corpus = tmp_path / "corpus.jsonl"
    bad_corpus.write_text(
        json.dumps(
            {
                "doc_id": "d1",
                "title": "Judul",
                "text": "Konten formal dokumen.",
                "domain": "ecommerce",
                "metadata": {"license": "CC-BY-4.0"},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    bad_qrels_file = tmp_path / "queries_bad_qrel.jsonl"
    bad_qrels_file.write_text(
        json.dumps(
            {
                "query_id": "q1",
                "dataset_version": "v0.2.0",
                "slice": "noisy_colloquial",
                "domain": "ecommerce",
                "raw_query": "gimana cara retur?",
                "relevant_doc_ids": ["missing-doc"],
                "negative_control": False,
                "protected_entities": [],
                "metadata": {"license": "CC-BY-4.0"},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    bad_suite_qrel = tmp_path / "bad_qrel_suite.yaml"
    bad_suite_qrel.write_text(
        yaml.safe_dump(
            {
                "name": "bad_qrel",
                "tier": "retrieval",
                "dataset_version": "v0.2.0",
                "corpus_path": str(bad_corpus),
                "queries_path": str(bad_qrels_file),
                "systems": [{"system_id": "raw-identity", "adapter": "raw"}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing-doc"):
        load_retrieval_suite(bad_suite_qrel)

    bad_ver_file = tmp_path / "queries_bad_ver.jsonl"
    bad_ver_file.write_text(
        json.dumps(
            {
                "query_id": "q1",
                "dataset_version": "v9.9.9",
                "slice": "noisy_colloquial",
                "domain": "ecommerce",
                "raw_query": "gimana cara retur?",
                "relevant_doc_ids": ["d1"],
                "negative_control": False,
                "protected_entities": [],
                "metadata": {"license": "CC-BY-4.0"},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    bad_suite_ver = tmp_path / "bad_ver_suite.yaml"
    bad_suite_ver.write_text(
        yaml.safe_dump(
            {
                "name": "bad_ver",
                "tier": "retrieval",
                "dataset_version": "v0.2.0",
                "corpus_path": str(bad_corpus),
                "queries_path": str(bad_ver_file),
                "systems": [{"system_id": "raw-identity", "adapter": "raw"}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="dataset_version"):
        load_retrieval_suite(bad_suite_ver)
