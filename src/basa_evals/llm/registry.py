"""Registry for Tier 3.3 pairwise judge backends."""

from collections.abc import Callable
from typing import Any

from basa_evals.llm.base import JudgeAdapter
from basa_evals.llm.mock import MockJudge


class JudgeRegistry:
    """Registry supporting lazy factory resolution for LLM judges."""

    def __init__(self) -> None:
        self._instances: dict[str, JudgeAdapter] = {}
        self._factories: dict[str, Callable[..., JudgeAdapter]] = {}

    def register(self, judge: JudgeAdapter) -> None:
        """Register an initialized JudgeAdapter instance."""
        self._instances[judge.judge_id] = judge

    def register_factory(self, judge_id: str, factory: Callable[..., JudgeAdapter]) -> None:
        """Register a lazy factory under judge_id."""
        self._factories[judge_id] = factory

    def register_defaults(self) -> None:
        """Register default offline mock and OpenAI-compatible judges."""
        self.register(MockJudge("mock-judge"))

        def _create_openai_judge(**kwargs: Any) -> JudgeAdapter:
            from basa_evals.llm.openai_judge import OpenAICompatibleJudge

            return OpenAICompatibleJudge(**kwargs)

        self.register_factory("openai-judge", _create_openai_judge)

    def get(self, judge_id: str, **kwargs: Any) -> JudgeAdapter:
        """Resolve a judge by ID, forwarding optional configuration overrides to factories."""
        if not kwargs and judge_id in self._instances:
            return self._instances[judge_id]

        if judge_id in self._factories:
            instance = self._factories[judge_id](**kwargs)
            if not kwargs:
                self._instances[judge_id] = instance
            return instance

        raise KeyError(
            f"Judge '{judge_id}' not found in registry. "
            f"Available judges: {self.list_available()}"
        )

    def list_available(self) -> list[str]:
        """List registered judge identifiers in sorted order."""
        return sorted(set(self._instances.keys()) | set(self._factories.keys()))
