"""Tests for JudgeAdapter, MockJudge, OpenAICompatibleJudge, JudgeRunner, and reporters."""

from io import BytesIO, TextIOWrapper

import pytest
from rich.console import Console

from basa_evals.adapters.identity import RawAdapter
from basa_evals.core.schema import JudgeVerdict, Sample
from basa_evals.llm.base import JudgeAdapter
from basa_evals.llm.client import LLMClientError
from basa_evals.llm.mock import MockJudge
from basa_evals.llm.openai_judge import OpenAICompatibleJudge
from basa_evals.llm.registry import JudgeRegistry
from basa_evals.llm.runner import JudgeRunner
from basa_evals.reporters.console import ConsoleReporter
from basa_evals.reporters.markdown import MarkdownReporter


def test_mock_judge_symmetry_and_rubric() -> None:
    judge = MockJudge()
    assert isinstance(judge, JudgeAdapter)
    assert judge.judge_id == "mock-judge"

    v1 = judge.judge_pair("bagusss bgt", "bagusss bgt", "bagus sekali", slice_name="repetition_reduction")
    v2 = judge.judge_pair("bagusss bgt", "bagus sekali", "bagusss bgt", slice_name="repetition_reduction")
    assert v1.winner == "b"
    assert v2.winner == "a"

    # Negative-control mutation is penalized heavily
    v_neg = judge.judge_pair(
        "lalu lintas lancar",
        "lalu lintas lancar",
        "kemudian lintas lancar",
        slice_name="negative_controls_kbbi",
    )
    assert v_neg.winner == "a"

    # Dropping protected entity is penalized heavily
    v_ent = judge.judge_pair(
        "kunjungi www.indonesia.go.id segera",
        "kunjungi www.indonesia.go.id segera",
        "kunjungi saya.indonesia.go.id segera",
        slice_name="slang_lexical",
        protected_entities=["www.indonesia.go.id"],
    )
    assert v_ent.winner == "a"


def test_openai_compatible_judge_parsing_and_validation() -> None:
    class StubClient:
        model = "gpt-4o-mini"

        def chat(self, messages: list[dict[str, str]], **kwargs: object) -> str:
            return '```json\n{"winner": "B", "rationale": "Normalizes slang cleanly."}\n```'

    judge = OpenAICompatibleJudge(client=StubClient())  # type: ignore[arg-type]
    verdict = judge.judge_pair("gk tau", "gk tau", "tidak tahu")
    assert verdict.winner == "b"
    assert verdict.rationale == "Normalizes slang cleanly."

    class BadWinnerClient:
        model = "gpt-4o-mini"

        def chat(self, messages: list[dict[str, str]], **kwargs: object) -> str:
            return '{"winner": "invalid", "rationale": "oops"}'

    bad_judge = OpenAICompatibleJudge(client=BadWinnerClient())  # type: ignore[arg-type]
    with pytest.raises(LLMClientError):
        bad_judge.judge_pair("a", "a", "b")


def test_judge_registry_defaults() -> None:
    reg = JudgeRegistry()
    reg.register_defaults()
    assert reg.list_available() == ["mock-judge", "openai-judge"]
    assert reg.get("mock-judge").judge_id == "mock-judge"


def test_judge_runner_short_circuit_and_position_bias() -> None:
    class BiasedFirstSlotJudge:
        judge_id = "biased-spy"

        def __init__(self) -> None:
            self.calls = 0

        def judge_pair(
            self,
            raw_text: str,
            candidate_a: str,
            candidate_b: str,
            *,
            slice_name: str = "",
            protected_entities: list[str] | None = None,
        ) -> JudgeVerdict:
            self.calls += 1
            return JudgeVerdict(winner="a", rationale="Always picks A.")

    class LowerUpperAdapter:
        @property
        def system_id(self) -> str:
            return "upper-mutator"

        @property
        def version(self) -> str | None:
            return "1.0"

        def process(self, text: str) -> str:
            return text.upper() if text == "gk tau" else text

        def process_batch(self, texts: list[str]) -> list[str]:
            return [self.process(t) for t in texts]

    samples = [
        Sample(
            id="s1",
            dataset_version="v1.0.0",
            slice="slang_lexical",
            raw_input="gk tau",
            expected_output="tidak tahu",
            applied_ops=["lexicon_lookup"],
        ),
        Sample(
            id="s2",
            dataset_version="v1.0.0",
            slice="negative_controls_kbbi",
            raw_input="Laporan selesai.",
            expected_output="Laporan selesai.",
            negative_control=True,
        ),
    ]

    spy = BiasedFirstSlotJudge()
    runner = JudgeRunner()
    report = runner.run_benchmark(
        samples=samples,
        systems=[RawAdapter(), LowerUpperAdapter()],
        judge=spy,
        suite_name="test_judge",
        swap_positions=True,
    )

    # RawAdapter makes 0 judge calls; LowerUpperAdapter skips s2 (unchanged) and swaps s1 (2 calls)
    assert spy.calls == 2
    raw_sum, mut_sum = report.results
    assert raw_sum.wins == 0
    assert raw_sum.losses == 0
    assert raw_sum.ties == 2
    assert raw_sum.net_win_rate == 0.0
    assert raw_sum.position_consistency_rate == 1.0

    # s1 had forward='raw', reverse='norm' -> disagreement -> reconciled to tie (position_consistent=False)
    assert mut_sum.ties == 2
    assert mut_sum.sample_results[0].outcome == "tie"
    assert mut_sum.sample_results[0].position_consistent is False
    assert mut_sum.sample_results[1].position_consistent is True
    assert mut_sum.position_consistency_rate == 0.5


def test_judge_reporters_render_cp1252_safe() -> None:
    samples = [
        Sample(
            id="s1",
            dataset_version="v1.0.0",
            slice="repetition_reduction",
            raw_input="bagusss bgt",
            expected_output="bagus banget",
            applied_ops=["repetition_collapse"],
        ),
        Sample(
            id="s2",
            dataset_version="v1.0.0",
            slice="negative_controls_kbbi",
            raw_input="Data resmi.",
            expected_output="Data resmi.",
            negative_control=True,
        ),
    ]
    report = JudgeRunner().run_benchmark(
        samples=samples,
        systems=[RawAdapter()],
        judge=MockJudge(),
        suite_name="cp1252_suite",
    )

    raw_bytes = BytesIO()
    cp1252_stream = TextIOWrapper(raw_bytes, encoding="cp1252", errors="strict")
    console = Console(file=cp1252_stream, force_terminal=False, width=120)
    ConsoleReporter(console=console).render_judge_benchmark(report)
    cp1252_stream.flush()
    rendered_console = raw_bytes.getvalue().decode("cp1252")
    assert "raw-identity" in rendered_console

    md = MarkdownReporter.render_judge_benchmark(report)
    assert "# Pairwise LLM-as-a-Judge Benchmark Report" in md
    assert "`raw-identity`" in md
