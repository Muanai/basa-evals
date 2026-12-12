"""Deterministic, zero-dependency offline heuristic judge for Tier 3.3 CI tests."""

import re

from basa_evals.core.schema import JudgeVerdict

_REPEAT_RUN_RE = re.compile(r"([a-zA-Z])\1{2,}")
_WORD_RE = re.compile(r"[A-Za-z0-9']+")
_INFORMAL_TOKENS: frozenset[str] = frozenset(
    {
        "yg",
        "gk",
        "ga",
        "gak",
        "bgt",
        "bngttt",
        "udh",
        "gw",
        "gua",
        "tp",
        "dr",
        "dg",
        "dgn",
        "krn",
        "utk",
        "kl",
        "klo",
        "blm",
        "bs",
        "bsa",
        "skrg",
        "kmrn",
        "lg",
        "knp",
        "gmn",
        "sblm",
        "stlh",
        "msh",
        "tdk",
        "org",
    }
)


def _score_candidate(
    raw_text: str,
    candidate: str,
    slice_name: str,
    protected_entities: list[str] | None,
) -> float:
    score = 0.0
    cand_cf = candidate.casefold()
    raw_cf = raw_text.casefold()

    for entity in protected_entities or ():
        if entity.casefold() not in cand_cf:
            score -= 10.0

    if slice_name.startswith("negative_controls") and cand_cf != raw_cf:
        score -= 5.0

    repeat_runs = _REPEAT_RUN_RE.findall(candidate)
    score -= 2.0 * len(repeat_runs)

    cand_words = [w.lower() for w in _WORD_RE.findall(candidate)]
    raw_words = [w.lower() for w in _WORD_RE.findall(raw_text)]
    informal_hits = sum(1 for w in cand_words if w in _INFORMAL_TOKENS)
    score -= 1.5 * informal_hits

    raw_nonrep_chars = sum(len(w) for w in raw_words)
    cand_chars = sum(len(w) for w in cand_words)
    if len(cand_words) < len(raw_words):
        score -= 3.0
    elif (
        slice_name != "repetition_reduction"
        and not _REPEAT_RUN_RE.search(raw_text)
        and raw_nonrep_chars > 0
        and cand_chars < 0.78 * raw_nonrep_chars
    ):
        score -= 3.0

    return score


class MockJudge:
    """Symmetric offline heuristic pairwise judge for deterministic evaluation."""

    def __init__(self, judge_id: str = "mock-judge") -> None:
        self._judge_id = judge_id

    @property
    def judge_id(self) -> str:
        """Unique judge identifier."""
        return self._judge_id

    def judge_pair(
        self,
        raw_text: str,
        candidate_a: str,
        candidate_b: str,
        *,
        slice_name: str = "",
        protected_entities: list[str] | None = None,
    ) -> JudgeVerdict:
        """Score both candidates symmetrically without network calls."""
        score_a = _score_candidate(raw_text, candidate_a, slice_name, protected_entities)
        score_b = _score_candidate(raw_text, candidate_b, slice_name, protected_entities)

        if abs(score_a - score_b) < 1e-9:
            return JudgeVerdict(
                winner="tie",
                rationale=f"Equivalent heuristic score ({score_a:.1f} vs {score_b:.1f}).",
            )
        if score_a > score_b:
            return JudgeVerdict(
                winner="a",
                rationale=f"Candidate A scored higher ({score_a:.1f} vs {score_b:.1f}).",
            )
        return JudgeVerdict(
            winner="b",
            rationale=f"Candidate B scored higher ({score_b:.1f} vs {score_a:.1f}).",
        )
