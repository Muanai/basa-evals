"""Core Pydantic data contracts, validation rules, and schema definitions."""

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

NormalizationOp = Literal[
    "repetition_collapse",
    "vowel_expansion",
    "lexicon_lookup",
    "character_edit",
]

SINGLE_OP_SLICES = {
    "repetition_reduction": "repetition_collapse",
    "slang_lexical": "lexicon_lookup",
    "abbreviation_phonetic": "vowel_expansion",
    "typo_nonword": "character_edit",
}


class SampleMetadata(BaseModel):
    """Metadata attached to an evaluation sample."""

    protected_entities: list[str] = Field(default_factory=list)
    source: str = "curated_pilot_v2"
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    license: Literal["CC-BY-4.0"] = "CC-BY-4.0"
    extra: dict[str, Any] = Field(default_factory=dict)


class Sample(BaseModel):
    """A single evaluation benchmark item."""

    id: str = Field(..., description="Unique sample identifier (e.g. 'gold-slang-0001')")
    dataset_version: str = Field(..., description="Semantic dataset release version")
    slice: str = Field(..., description="Slice label matching file category")
    domain: str = Field(default="social_chat", description="Domain context")
    raw_input: str = Field(..., min_length=1, description="Raw input text")
    expected_output: str = Field(..., min_length=1, description="Canonical gold target")
    negative_control: bool = Field(
        default=False,
        description="True if expected_output must strictly equal raw_input",
    )
    task: str | None = Field(default=None, description="Optional downstream task identifier")
    gold_label: str | None = Field(
        default=None, description="Optional target label for downstream evaluation"
    )
    applied_ops: list[NormalizationOp] = Field(default_factory=list)
    metadata: SampleMetadata = Field(default_factory=SampleMetadata)

    @model_validator(mode="after")
    def verify_sample_invariants(self) -> "Sample":
        # 1. Negative control invariants
        if self.negative_control:
            if self.raw_input != self.expected_output:
                raise ValueError(
                    f"Sample '{self.id}' is marked negative_control=True but raw_input "
                    f"must be identical to expected_output."
                )
            if self.applied_ops:
                raise ValueError(
                    f"Sample '{self.id}' is marked negative_control=True but applied_ops "
                    f"must be empty (found {self.applied_ops})."
                )
        else:
            if not self.applied_ops and not self.slice.startswith("downstream"):
                raise ValueError(
                    f"Sample '{self.id}' is marked negative_control=False but applied_ops "
                    f"cannot be empty."
                )

        # 2. Slice taxonomy agreement
        if self.slice in SINGLE_OP_SLICES:
            if len(self.applied_ops) != 1:
                raise ValueError(
                    f"Slice '{self.slice}' requires exactly one applied operation in applied_ops, "
                    f"found {self.applied_ops}."
                )
            expected_op = SINGLE_OP_SLICES[self.slice]
            if self.applied_ops[0] != expected_op:
                raise ValueError(
                    f"Slice '{self.slice}' requires applied_op '{expected_op}', "
                    f"found '{self.applied_ops[0]}'."
                )
        elif self.slice == "mixed_challenge":
            if len(self.applied_ops) < 2:
                raise ValueError(
                    f"Slice 'mixed_challenge' requires at least 2 operations in applied_ops, "
                    f"found {len(self.applied_ops)}."
                )
        elif self.slice.startswith("negative_controls"):
            if not self.negative_control:
                raise ValueError(f"Slice '{self.slice}' must be marked negative_control=True.")

        # 3. Protected entities verification: must appear in raw_input
        raw_cf = self.raw_input.casefold()
        for entity in self.metadata.protected_entities:
            if entity.casefold() not in raw_cf:
                raise ValueError(
                    f"Sample '{self.id}' declares protected entity '{entity}' "
                    f"which is not present in raw_input '{self.raw_input}'."
                )

        return self


class Prediction(BaseModel):
    """Output produced by a System Under Test for a single sample."""

    sample_id: str
    system_id: str
    predicted_text: str


class MetricValue(BaseModel):
    """Calculated metric value with explicit numerator and denominator."""

    score: float | None = None
    numerator: float | None = None
    denominator: float | None = None
    sample_count: int = 0
    excluded_samples: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)


class SliceResult(BaseModel):
    """Evaluation metrics for a specific slice."""

    slice_name: str
    exploratory: bool
    sample_count: int
    metrics: dict[str, MetricValue]


class SystemResult(BaseModel):
    """Evaluation metrics for a system across all slices."""

    system_id: str
    system_version: str | None = None
    aggregate: dict[str, MetricValue]
    slices: dict[str, SliceResult]


class SliceGate(BaseModel):
    """Gate criteria for a single slice."""

    oner_max_errors: int | None = None
    uner_max_rate: float | None = None
    entity_preservation_min: float | None = None


class GateCriteria(BaseModel):
    """Suite-level gate configuration with scale rules."""

    oner_max_rate: float = 0.005
    oner_zero_tolerance_below: int = 500
    per_slice: dict[str, SliceGate] = Field(default_factory=dict)


class GateCheck(BaseModel):
    """Individual gate check outcome."""

    slice_name: str
    criterion: str
    threshold: float
    observed: float | None = None
    eligible: float | None = None
    passed: bool
    reason: str | None = None


class GateResult(BaseModel):
    """Overall gate verdict and individual check records."""

    passed: bool
    checks: list[GateCheck] = Field(default_factory=list)
    skipped_slices: list[str] = Field(default_factory=list)


class SliceConfig(BaseModel):
    """Configuration for a slice file within a suite."""

    path: str
    slice_name: str
    exploratory: bool = False


class SystemRunConfig(BaseModel):
    """Configuration for an evaluated SUT."""

    system_id: str
    adapter: str
    params: dict[str, Any] = Field(default_factory=dict)


class RunConfig(BaseModel):
    """Declarative specification for an evaluation run."""

    name: str
    description: str = ""
    tier: Literal["intrinsic", "tokenization", "downstream"] = "intrinsic"
    dataset_version: str = "v1.0.0"
    slices: list[SliceConfig]
    systems: list[SystemRunConfig]
    metrics: list[str] = Field(
        default_factory=lambda: [
            "exact_match",
            "exact_match_casefold",
            "cer",
            "wer",
            "oner",
            "uner",
            "entity_preservation",
        ]
    )
    gate: GateCriteria = Field(default_factory=GateCriteria)
    task: str | None = None
    default_classifier: str | None = None
    tokenizers: list[str] = Field(default_factory=list)


class DatasetProvenance(BaseModel):
    """Cryptographic and row-count provenance for an evaluated slice."""

    path: str
    slice_name: str
    sha256: str
    rows: int


class SystemProvenance(BaseModel):
    """Provenance details for a system evaluated in a run."""

    system_id: str
    adapter: str
    version: str | None
    params: dict[str, Any]


class EvaluationReport(BaseModel):
    """Complete, reproducible evaluation run artifact."""

    run_id: str
    timestamp: str
    run_name: str
    evals_version: str
    python_version: str
    git_commit: str | None
    dataset_version: str
    datasets: list[DatasetProvenance]
    systems: list[SystemProvenance]
    results: list[SystemResult]
    gate: GateResult
    gate_mode: Literal["enforced", "advisory"] = "enforced"


class RunProvenance(BaseModel):
    """Runtime and environmental provenance details."""

    git_commit: str | None = None
    basa_evals_version: str = "0.2.1"
    python_version: str
    platform_system: str
    platform_machine: str


class SampleTokenizerResult(BaseModel):
    """Tokenizer statistics for a single sample under a specific preprocessor and tokenizer."""

    sample_id: str
    slice_name: str
    tokenizer_id: str
    raw_tokens: int
    pred_tokens: int
    gold_tokens: int
    raw_sfi: float
    pred_sfi: float
    compression_ratio: float = Field(
        ..., description="Raw tokens / max(1, pred tokens). >1.0 indicates savings."
    )
    token_delta: int = Field(
        ..., description="Raw tokens - pred tokens. Positive indicates reduction."
    )


class SliceTokenizerSummary(BaseModel):
    """Aggregate tokenization metrics for a specific slice."""

    slice_name: str
    tokenizer_id: str
    total_samples: int
    total_raw_tokens: int
    total_pred_tokens: int
    total_gold_tokens: int
    corpus_compression_ratio: float
    net_savings_rate: float
    mean_raw_sfi: float
    mean_pred_sfi: float
    delta_sfi: float
    compression_count: int = Field(..., description="Samples where token_delta > 0")
    inflation_count: int = Field(..., description="Samples where token_delta < 0")
    neutral_count: int = Field(..., description="Samples where token_delta == 0")


class SystemTokenizerSummary(BaseModel):
    """Aggregate tokenization metrics for a preprocessor system across a tokenizer."""

    system_id: str
    tokenizer_id: str
    total_raw_tokens: int
    total_pred_tokens: int
    corpus_compression_ratio: float
    net_savings_rate: float
    macro_compression_ratio: float
    mean_raw_sfi: float
    mean_pred_sfi: float
    mean_delta_sfi: float
    slice_breakdowns: dict[str, SliceTokenizerSummary]


class TokenizerBenchmarkReport(BaseModel):
    """Full cross-system, cross-tokenizer benchmark evaluation report."""

    run_id: str
    timestamp: str
    provenance: RunProvenance
    suite_name: str
    systems: list[str]
    tokenizers: list[str]
    results: list[SystemTokenizerSummary]


class ClassificationMetrics(BaseModel):
    """Aggregate multi-class classification metrics."""

    macro_f1: float
    weighted_f1: float
    accuracy: float
    precision_macro: float
    recall_macro: float
    per_class_f1: dict[str, float]
    confusion_matrix: dict[str, dict[str, int]]
    sample_count: int


class SampleClassificationResult(BaseModel):
    """Per-sample classification outcome under normalization."""

    sample_id: str
    raw_text: str
    pred_text: str
    gold_label: str
    raw_pred_label: str
    norm_pred_label: str
    outcome: Literal["win", "loss", "neutral"]


class DownstreamTaskSummary(BaseModel):
    """Summary of downstream task performance for a single SUT and classifier model."""

    system_id: str
    classifier_id: str
    task: str
    sample_count: int
    raw_metrics: ClassificationMetrics
    norm_metrics: ClassificationMetrics
    delta_f1: float
    delta_accuracy: float
    wins: int
    losses: int
    neutrals: int
    net_win_rate: float
    sample_results: list[SampleClassificationResult] = Field(default_factory=list)


class DownstreamBenchmarkReport(BaseModel):
    """Full report of downstream task benchmark across evaluated systems."""

    run_id: str
    timestamp: str
    provenance: RunProvenance
    suite_name: str
    task: str
    classifier_id: str
    systems: list[str]
    results: list[DownstreamTaskSummary]


class CorpusDocument(BaseModel):
    """A canonical formal knowledge-base document chunk for RAG retrieval."""

    doc_id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    domain: str = Field(..., min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievalQuery(BaseModel):
    """A query item linked to one or more relevant corpus document IDs."""

    query_id: str = Field(..., min_length=1)
    dataset_version: str = Field(..., min_length=1)
    slice: str = Field(..., min_length=1)
    domain: str = Field(..., min_length=1)
    raw_query: str = Field(..., min_length=1)
    relevant_doc_ids: list[str] = Field(..., min_length=1)
    negative_control: bool = False
    protected_entities: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def verify_retrieval_query_invariants(self) -> "RetrievalQuery":
        if self.slice.startswith("negative_controls") and not self.negative_control:
            raise ValueError(
                f"Query '{self.query_id}' in slice '{self.slice}' must have negative_control=True."
            )
        raw_cf = self.raw_query.casefold()
        for entity in self.protected_entities:
            if entity.casefold() not in raw_cf:
                raise ValueError(
                    f"Query '{self.query_id}' declares protected entity '{entity}' "
                    f"absent from raw_query '{self.raw_query}'."
                )
        return self


class RetrievalMetrics(BaseModel):
    """Aggregate ranked retrieval metrics across a query set."""

    hit_at_1: float
    hit_at_3: float
    hit_at_5: float
    mrr_at_10: float
    query_count: int


class SampleRetrievalResult(BaseModel):
    """Per-query ranking outcome comparing raw vs normalized query execution."""

    query_id: str
    slice_name: str
    raw_query: str
    pred_query: str
    relevant_doc_ids: list[str]
    raw_top_k: list[str]
    norm_top_k: list[str]
    raw_rank: int | None
    norm_rank: int | None
    outcome: Literal["win", "loss", "neutral"]


class RetrievalSliceSummary(BaseModel):
    """Per-slice retrieval summary isolating colloquial gains vs clean-query safety."""

    slice_name: str
    query_count: int
    raw_metrics: RetrievalMetrics
    norm_metrics: RetrievalMetrics
    delta_hit_at_1: float
    delta_hit_at_3: float
    delta_hit_at_5: float
    delta_mrr_at_10: float
    wins: int
    losses: int
    neutrals: int
    net_win_rate: float


class RetrievalTaskSummary(BaseModel):
    """Aggregate retrieval evaluation summary for one SUT and retriever backend."""

    system_id: str
    retriever_id: str
    query_count: int
    corpus_size: int
    top_k: int
    raw_metrics: RetrievalMetrics
    norm_metrics: RetrievalMetrics
    delta_hit_at_1: float
    delta_hit_at_3: float
    delta_hit_at_5: float
    delta_mrr_at_10: float
    wins: int
    losses: int
    neutrals: int
    net_win_rate: float
    slice_breakdowns: dict[str, RetrievalSliceSummary] = Field(default_factory=dict)
    sample_results: list[SampleRetrievalResult] = Field(default_factory=list)


class RetrievalBenchmarkReport(BaseModel):
    """Complete, reproducible Tier 3.2 retrieval benchmark artifact."""

    run_id: str
    timestamp: str
    provenance: RunProvenance
    suite_name: str
    retriever_id: str
    corpus_size: int
    query_count: int
    top_k: int
    systems: list[str]
    corpus_sha256: str
    queries_sha256: str
    results: list[RetrievalTaskSummary]


class RetrievalRunConfig(BaseModel):
    """Declarative YAML specification for a retrieval evaluation suite."""

    name: str
    description: str = ""
    tier: Literal["retrieval"] = "retrieval"
    dataset_version: str = "v0.2.0"
    corpus_path: str
    queries_path: str
    default_retriever: str = "bm25-lexical"
    top_k: int = Field(default=10, ge=1)
    systems: list[SystemRunConfig]


class JudgeVerdict(BaseModel):
    """Single pairwise comparison verdict returned by a JudgeAdapter."""

    winner: Literal["a", "b", "tie"]
    rationale: str = ""


class SampleJudgeResult(BaseModel):
    """Per-sample pairwise judgment record after A/B position reconciliation."""

    sample_id: str
    slice_name: str
    raw_text: str
    pred_text: str
    forward_winner: Literal["raw", "norm", "tie"]
    reverse_winner: Literal["raw", "norm", "tie"] | None = None
    outcome: Literal["win", "loss", "tie"]
    position_consistent: bool
    rationale: str = ""


class JudgeSliceSummary(BaseModel):
    """Per-slice Tier 3.3 pairwise judge summary."""

    slice_name: str
    sample_count: int
    wins: int
    losses: int
    ties: int
    win_rate: float
    loss_rate: float
    tie_rate: float
    net_win_rate: float
    position_consistency_rate: float


class JudgeTaskSummary(BaseModel):
    """Aggregate Tier 3.3 pairwise judge summary for one SUT and judge."""

    system_id: str
    judge_id: str
    sample_count: int
    swap_positions: bool
    wins: int
    losses: int
    ties: int
    win_rate: float
    loss_rate: float
    tie_rate: float
    net_win_rate: float
    position_consistency_rate: float
    slice_breakdowns: dict[str, JudgeSliceSummary] = Field(default_factory=dict)
    sample_results: list[SampleJudgeResult] = Field(default_factory=list)


class JudgeBenchmarkReport(BaseModel):
    """Complete reproducible Tier 3.3 LLM-as-a-Judge benchmark artifact."""

    run_id: str
    timestamp: str
    provenance: RunProvenance
    suite_name: str
    judge_id: str
    sample_count: int
    swap_positions: bool
    systems: list[str]
    dataset_hashes: dict[str, str] = Field(default_factory=dict)
    results: list[JudgeTaskSummary]


class JudgeRunConfig(BaseModel):
    """Declarative YAML specification for a Tier 3.3 judge evaluation suite."""

    name: str
    description: str = ""
    tier: Literal["judge"] = "judge"
    dataset_version: str = "v1.0.0"
    default_judge: str = "mock-judge"
    swap_positions: bool = True
    slices: list[SliceConfig]
    systems: list[SystemRunConfig]


