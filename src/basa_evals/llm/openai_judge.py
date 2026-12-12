"""OpenAI-compatible LLM-as-a-Judge pairwise evaluator."""

from basa_evals.core.schema import JudgeVerdict
from basa_evals.llm.client import LLMClientError, OpenAICompatibleClient, extract_json_object

_JUDGE_SYSTEM_PROMPT = (
    "You are an expert Indonesian NLP evaluator judging text normalization quality.\n"
    "Compare Candidate A and Candidate B as normalized versions of the Original Input.\n"
    "Evaluation rubric (in priority order):\n"
    "1. Meaning & Entity Preservation: URLs, @handles, #hashtags, proper nouns, brand names, "
    "numbers, and English technical loanwords must remain intact.\n"
    "2. No Over-Normalization: Clean formal Indonesian words must NOT be distorted, "
    "translated, or aggressively stemmed.\n"
    "3. Fluency & Clarity for AI Systems: Informal slang, phonetic abbreviations, "
    "elongated repetitions, and typos should be normalized into clear standard Indonesian.\n"
    "Respond ONLY with a valid JSON object matching: "
    '{"winner": "a" | "b" | "tie", "rationale": "<one concise sentence>"}.'
)


class OpenAICompatibleJudge:
    """Pairwise LLM-as-a-Judge backed by OpenAICompatibleClient."""

    def __init__(
        self,
        judge_id: str | None = None,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        allow_empty_key: bool = False,
        client: OpenAICompatibleClient | None = None,
    ) -> None:
        self._client = client or OpenAICompatibleClient(
            model=model,
            base_url=base_url,
            api_key=api_key,
            api_key_env=api_key_env,
            allow_empty_key=allow_empty_key,
        )
        self._judge_id = judge_id or f"openai-judge:{self._client.model}"

    @property
    def judge_id(self) -> str:
        """Identifier of the configured LLM judge."""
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
        """Compare candidate_a vs candidate_b using structured JSON judging."""
        entities_note = (
            ", ".join(protected_entities) if protected_entities else "None explicitly listed"
        )
        slice_info = f"Slice context: {slice_name}\n" if slice_name else ""
        user_prompt = (
            f"{slice_info}"
            f"Protected entities: {entities_note}\n"
            f"Original Input: {raw_text}\n"
            f"Candidate A: {candidate_a}\n"
            f"Candidate B: {candidate_b}\n"
        )
        raw_reply = self._client.chat(
            [
                {"role": "system", "content": _JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
        )
        data = extract_json_object(raw_reply)
        raw_winner = str(data.get("winner", "")).strip().lower()
        if raw_winner not in ("a", "b", "tie"):
            raise LLMClientError(
                f"Invalid judge 'winner' value '{raw_winner}' in response: {data}"
            )
        rationale = str(data.get("rationale", "")).strip()
        if raw_winner == "a":
            return JudgeVerdict(winner="a", rationale=rationale)
        if raw_winner == "b":
            return JudgeVerdict(winner="b", rationale=rationale)
        return JudgeVerdict(winner="tie", rationale=rationale)
