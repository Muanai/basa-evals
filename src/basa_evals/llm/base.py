"""Protocol definition for Tier 3.3 pairwise judges."""

from typing import Protocol, runtime_checkable

from basa_evals.core.schema import JudgeVerdict


@runtime_checkable
class JudgeAdapter(Protocol):
    """Protocol for pairwise normalization quality judges."""

    @property
    def judge_id(self) -> str:
        """Unique identifier of the judge backend."""
        ...

    def judge_pair(
        self,
        raw_text: str,
        candidate_a: str,
        candidate_b: str,
        *,
        slice_name: str = "",
        protected_entities: list[str] | None = None,
    ) -> JudgeVerdict:
        """Compare candidate_a vs candidate_b for normalizing raw_text."""
        ...
