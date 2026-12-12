"""Suite and dataset loader with robust resource resolution."""

import importlib.resources
import json
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]

from basa_evals.core.provenance import compute_file_sha256
from basa_evals.core.schema import (
    CorpusDocument,
    JudgeRunConfig,
    RetrievalQuery,
    RetrievalRunConfig,
    RunConfig,
    Sample,
    SliceConfig,
)


def resolve_slice(path: str | Path) -> Path:
    """Resolve a slice path against filesystem, repository data, or packaged package data."""
    p = Path(path)
    if p.is_absolute() and p.exists() and p.is_file():
        return p

    # Check relative to current working directory
    if p.exists() and p.is_file():
        return p.resolve()

    # Check relative to "data" directory in CWD or repo root
    cwd_data = Path("data") / p
    if cwd_data.exists() and cwd_data.is_file():
        return cwd_data.resolve()

    # Check relative to module directory
    module_data = Path(__file__).parent.parent / "data" / p
    if module_data.exists() and module_data.is_file():
        return module_data.resolve()

    # Check via importlib.resources
    try:
        parts = p.parts
        res = importlib.resources.files("basa_evals.data").joinpath(*parts)
        candidate = Path(str(res))
        if candidate.exists() and candidate.is_file():
            return candidate.resolve()
    except Exception:
        pass

    raise FileNotFoundError(f"Could not resolve slice file: '{path}'")


def resolve_suite_path(suite_path: str | Path) -> Path:
    """Resolve a suite YAML path by direct file path or known suite name."""
    p = Path(suite_path)
    if p.is_file():
        return p.resolve()

    # If suite name without extension (e.g. 'pilot_210')
    name = p.stem
    candidates = [
        Path(f"configs/suites/{name}.yaml"),
        Path(f"configs/suites/{name}.yml"),
        Path(__file__).parent.parent / "configs" / "suites" / f"{name}.yaml",
    ]
    for c in candidates:
        if c.is_file():
            return c.resolve()

    # Package resources
    try:
        res = importlib.resources.files("basa_evals.configs.suites").joinpath(f"{name}.yaml")
        candidate = Path(str(res))
        if candidate.is_file():
            return candidate.resolve()
    except Exception:
        pass

    raise FileNotFoundError(f"Could not resolve suite configuration: '{suite_path}'")


def _load_slice_samples(slice_cfg: SliceConfig, dataset_version: str) -> tuple[Path, list[Sample]]:
    slice_file = resolve_slice(slice_cfg.path)
    samples: list[Sample] = []
    with open(slice_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            s = Sample.model_validate(json.loads(line))
            if s.dataset_version != dataset_version:
                raise ValueError(
                    f"Sample '{s.id}' in '{slice_file.name}' specifies dataset_version "
                    f"'{s.dataset_version}', expected '{dataset_version}'."
                )
            if s.slice != slice_cfg.slice_name:
                raise ValueError(
                    f"Sample '{s.id}' in '{slice_file.name}' declares slice '{s.slice}', "
                    f"expected '{slice_cfg.slice_name}'."
                )
            samples.append(s)
    return slice_file, samples


def load_suite(
    suite_path: str | Path,
) -> tuple[RunConfig, list[tuple[SliceConfig, list[Sample]]]]:
    """Load and validate a suite YAML and all its constituent dataset slices."""
    path = resolve_suite_path(suite_path)
    with open(path, encoding="utf-8") as f:
        raw_cfg: dict[str, Any] = yaml.safe_load(f)

    run_config = RunConfig.model_validate(raw_cfg)
    slices_data: list[tuple[SliceConfig, list[Sample]]] = []

    for slice_cfg in run_config.slices:
        _, samples = _load_slice_samples(slice_cfg, run_config.dataset_version)
        slices_data.append((slice_cfg, samples))

    return run_config, slices_data


def load_judge_suite(
    suite_path: str | Path,
) -> tuple[JudgeRunConfig, list[Sample], dict[str, str]]:
    """Load and validate a Tier 3.3 judge suite YAML and its slices."""
    path = resolve_suite_path(suite_path)
    with open(path, encoding="utf-8") as f:
        raw_cfg: dict[str, Any] = yaml.safe_load(f)

    judge_config = JudgeRunConfig.model_validate(raw_cfg)
    all_samples: list[Sample] = []
    dataset_hashes: dict[str, str] = {}

    for slice_cfg in judge_config.slices:
        slice_file, samples = _load_slice_samples(slice_cfg, judge_config.dataset_version)
        dataset_hashes[slice_cfg.slice_name] = compute_file_sha256(slice_file)
        all_samples.extend(samples)

    if not all_samples:
        raise ValueError(f"Judge suite '{judge_config.name}' loaded zero samples.")

    neg_ratio = sum(1 for s in all_samples if s.negative_control) / len(all_samples)
    if neg_ratio < 0.20:
        raise ValueError(
            f"Judge suite '{judge_config.name}' contains {neg_ratio * 100:.1f}% negative-control "
            f"samples, below the mandatory 20.0% minimum."
        )

    return judge_config, all_samples, dataset_hashes


def load_retrieval_suite(
    suite_path: str | Path,
) -> tuple[RetrievalRunConfig, list[CorpusDocument], list[RetrievalQuery], Path, Path]:
    """Load and validate a retrieval suite YAML, corpus JSONL, and queries JSONL."""
    path = resolve_suite_path(suite_path)
    with open(path, encoding="utf-8") as f:
        raw_cfg: dict[str, Any] = yaml.safe_load(f)

    run_config = RetrievalRunConfig.model_validate(raw_cfg)
    corpus_file = resolve_slice(run_config.corpus_path)
    queries_file = resolve_slice(run_config.queries_path)

    documents: list[CorpusDocument] = []
    doc_ids: set[str] = set()
    with open(corpus_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            doc = CorpusDocument.model_validate(json.loads(line))
            if doc.doc_id in doc_ids:
                raise ValueError(f"Duplicate doc_id '{doc.doc_id}' in '{corpus_file.name}'.")
            doc_ids.add(doc.doc_id)
            documents.append(doc)

    if not documents:
        raise ValueError(f"Retrieval corpus '{corpus_file.name}' cannot be empty.")

    queries: list[RetrievalQuery] = []
    query_ids: set[str] = set()
    with open(queries_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            q = RetrievalQuery.model_validate(json.loads(line))
            if q.query_id in query_ids:
                raise ValueError(f"Duplicate query_id '{q.query_id}' in '{queries_file.name}'.")
            if q.dataset_version != run_config.dataset_version:
                raise ValueError(
                    f"Query '{q.query_id}' in '{queries_file.name}' specifies dataset_version "
                    f"'{q.dataset_version}', expected '{run_config.dataset_version}'."
                )
            for rel_id in q.relevant_doc_ids:
                if rel_id not in doc_ids:
                    raise ValueError(
                        f"Query '{q.query_id}' references unknown relevant_doc_id '{rel_id}'."
                    )
            query_ids.add(q.query_id)
            queries.append(q)

    if not queries:
        raise ValueError(f"Retrieval queries file '{queries_file.name}' cannot be empty.")

    return run_config, documents, queries, corpus_file, queries_file
