"""Integrity assertions for the Pilot-210 benchmark slices."""

import json
from pathlib import Path

from basa_evals.core.schema import CorpusDocument, RetrievalQuery, Sample


def test_pilot_210_integrity() -> None:
    repo_root = Path(__file__).parent.parent
    files = [
        repo_root / "data/gold/repetition_reduction_v1.jsonl",
        repo_root / "data/gold/slang_lexical_v1.jsonl",
        repo_root / "data/gold/abbreviation_phonetic_v1.jsonl",
        repo_root / "data/gold/typo_nonword_v1.jsonl",
        repo_root / "data/challenge/negative_controls_kbbi_v1.jsonl",
        repo_root / "data/challenge/negative_controls_code_switching_v1.jsonl",
        repo_root / "data/challenge/mixed_challenge_v1.jsonl",
    ]
    total = 0
    neg_count = 0
    ids: set[str] = set()

    for p in files:
        assert p.exists(), f"Missing file: {p}"
        pkg_copy = repo_root / "src/basa_evals" / p.relative_to(repo_root)
        assert pkg_copy.exists(), f"Missing packaged copy: {pkg_copy}"
        assert p.read_bytes() == pkg_copy.read_bytes(), f"Drift detected between {p} and {pkg_copy}"

        with open(p, encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]
            assert len(lines) == 30, f"{p.name} must have 30 lines, found {len(lines)}"
            for line in lines:
                s = Sample.model_validate(json.loads(line))
                assert s.id not in ids, f"Duplicate id: {s.id}"
                ids.add(s.id)
                total += 1
                if s.negative_control:
                    neg_count += 1

    assert total == 210
    assert neg_count == 60
    assert neg_count / 180 >= 0.20  # Gated population >= 20%
    assert neg_count / 210 >= 0.20  # Total population >= 20%


def test_smsa_test_slice_integrity() -> None:
    repo_root = Path(__file__).parent.parent
    p = repo_root / "data/downstream/smsa_test_v1.jsonl"
    pkg_copy = repo_root / "src/basa_evals/data/downstream/smsa_test_v1.jsonl"

    assert p.exists(), f"Missing dataset: {p}"
    assert pkg_copy.exists(), f"Missing package copy: {pkg_copy}"
    assert p.read_bytes() == pkg_copy.read_bytes(), "Drift between root and packaged slice"

    with open(p, encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    assert len(lines) == 150, f"Expected 150 rows, got {len(lines)}"

    class_counts: dict[str, int] = {}
    ids: set[str] = set()

    for line in lines:
        data = json.loads(line)
        sample = Sample.model_validate(data)
        assert sample.id not in ids, f"Duplicate id: {sample.id}"
        ids.add(sample.id)
        assert sample.gold_label is not None
        class_counts[sample.gold_label] = class_counts.get(sample.gold_label, 0) + 1

    assert class_counts.get("positive") == 50
    assert class_counts.get("neutral") == 50
    assert class_counts.get("negative") == 50


def test_rag_faq_dataset_integrity() -> None:
    repo_root = Path(__file__).parent.parent
    corpus_path = repo_root / "data/downstream/rag_faq/corpus_v1.jsonl"
    corpus_pkg = repo_root / "src/basa_evals/data/downstream/rag_faq/corpus_v1.jsonl"
    queries_path = repo_root / "data/downstream/rag_faq/queries_v1.jsonl"
    queries_pkg = repo_root / "src/basa_evals/data/downstream/rag_faq/queries_v1.jsonl"

    assert corpus_path.exists(), f"Missing corpus: {corpus_path}"
    assert corpus_pkg.exists(), f"Missing packaged corpus: {corpus_pkg}"
    assert corpus_path.read_bytes() == corpus_pkg.read_bytes(), "Drift in rag_faq corpus_v1.jsonl"

    assert queries_path.exists(), f"Missing queries: {queries_path}"
    assert queries_pkg.exists(), f"Missing packaged queries: {queries_pkg}"
    assert queries_path.read_bytes() == queries_pkg.read_bytes(), "Drift in rag_faq queries_v1.jsonl"

    doc_ids: set[str] = set()
    domain_counts: dict[str, int] = {}
    with open(corpus_path, encoding="utf-8") as f:
        corpus_lines = [line.strip() for line in f if line.strip()]
    assert len(corpus_lines) == 80, f"Expected 80 docs, got {len(corpus_lines)}"

    for line in corpus_lines:
        doc = CorpusDocument.model_validate(json.loads(line))
        assert doc.doc_id not in doc_ids, f"Duplicate doc_id: {doc.doc_id}"
        doc_ids.add(doc.doc_id)
        domain_counts[doc.domain] = domain_counts.get(doc.domain, 0) + 1
        assert doc.metadata.get("license") == "CC-BY-4.0"

    assert domain_counts == {
        "ecommerce": 20,
        "fintech": 20,
        "saas_cloud": 20,
        "account_policy": 20,
    }

    query_ids: set[str] = set()
    slice_counts: dict[str, int] = {}
    neg_controls = 0
    with open(queries_path, encoding="utf-8") as f:
        query_lines = [line.strip() for line in f if line.strip()]
    assert len(query_lines) == 120, f"Expected 120 queries, got {len(query_lines)}"

    for line in query_lines:
        q = RetrievalQuery.model_validate(json.loads(line))
        assert q.query_id not in query_ids, f"Duplicate query_id: {q.query_id}"
        query_ids.add(q.query_id)
        assert q.dataset_version == "v0.2.0"
        assert q.metadata.get("license") == "CC-BY-4.0"
        for rel_id in q.relevant_doc_ids:
            assert rel_id in doc_ids, f"Dangling relevant_doc_id '{rel_id}' in {q.query_id}"
        slice_counts[q.slice] = slice_counts.get(q.slice, 0) + 1
        if q.negative_control:
            neg_controls += 1

    assert slice_counts.get("noisy_colloquial") == 90
    assert slice_counts.get("negative_controls_rag") == 30
    assert neg_controls == 30
    assert neg_controls / len(query_lines) >= 0.20

