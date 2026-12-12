"""Zero-shot LLM normalizer adapter implementing BasePreprocessor."""

import re
from typing import Literal

from basa_evals.llm.client import OpenAICompatibleClient

_MOCK_REPLACEMENTS: dict[str, str] = {
    "aku": "aku",
    "gak": "tidak",
    "ga": "tidak",
    "gk": "tidak",
    "tau": "tahu",
    "yg": "yang",
    "dg": "dengan",
    "utk": "untuk",
    "gw": "saya",
    "udh": "sudah",
    "bgt": "sekali",
}

_FORMAL_INSTRUCTION = (
    "Normalize informal Indonesian text into standard KBBI Indonesian (formal mode). "
    "Expand slang, phonetic abbreviations, elongated character repetitions, and clear typos. "
    "Strictly preserve URLs, @handles, #hashtags, proper nouns, brand names, numbers, and "
    "English technical loanwords. Leave clean formal text unchanged. Return ONLY the "
    "normalized text without quotes or explanations."
)

_CONCISE_INSTRUCTION = (
    "Normalize informal Indonesian text into concise standard Indonesian (concise mode), "
    "preferring single-word canonical forms over multi-word expansions when possible. "
    "Expand slang, phonetic abbreviations, elongated character repetitions, and clear typos. "
    "Strictly preserve URLs, @handles, #hashtags, proper nouns, brand names, numbers, and "
    "English technical loanwords. Leave clean formal text unchanged. Return ONLY the "
    "normalized text without quotes or explanations."
)

_TOKEN_RE = re.compile(r"\b([A-Za-z]+)\b")


def _match_case(original: str, target: str) -> str:
    if original.isupper():
        return target.upper()
    if original.istitle():
        return target.capitalize()
    return target


class LLMAdapter:
    """Zero-shot LLM normalizer baseline conforming to BasePreprocessor."""

    def __init__(
        self,
        system_id: str = "llm-zero-shot",
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        allow_empty_key: bool = False,
        mode: Literal["formal", "concise"] = "formal",
        mock: bool = False,
        client: OpenAICompatibleClient | None = None,
    ) -> None:
        if mode not in ("formal", "concise"):
            raise ValueError(f"Unsupported LLMAdapter mode '{mode}'. Expected 'formal' or 'concise'.")

        self._system_id = system_id
        self.model = model
        self.mode = mode
        self.mock = mock
        self._client: OpenAICompatibleClient | None = client

        if not mock and self._client is None:
            self._client = OpenAICompatibleClient(
                model=model,
                base_url=base_url,
                api_key=api_key,
                api_key_env=api_key_env,
                allow_empty_key=allow_empty_key,
            )

    @property
    def system_id(self) -> str:
        """Unique identifier of the SUT instance."""
        return self._system_id

    @property
    def version(self) -> str | None:
        """Underlying model identifier (or mock prefix in offline mode)."""
        if self.mock:
            return f"mock:{self.model}"
        if self._client is not None:
            return self._client.model
        return self.model

    def _mock_normalize(self, text: str) -> str:
        def _sub(match: re.Match[str]) -> str:
            tok = match.group(1)
            repl = _MOCK_REPLACEMENTS.get(tok.lower())
            if repl is None:
                return tok
            return _match_case(tok, repl)

        return _TOKEN_RE.sub(_sub, text)

    def process(self, text: str) -> str:
        """Normalize a single text via zero-shot LLM prompting or offline stub."""
        if not text.strip():
            return text

        if self.mock:
            return self._mock_normalize(text)

        assert self._client is not None
        instruction = _CONCISE_INSTRUCTION if self.mode == "concise" else _FORMAL_INSTRUCTION
        raw = self._client.chat(
            [
                {"role": "system", "content": instruction},
                {"role": "user", "content": text},
            ],
            temperature=0.0,
        )
        cleaned = raw.strip().strip('"').strip("'").strip()
        return cleaned if cleaned else text

    def process_batch(self, texts: list[str]) -> list[str]:
        """Process a batch of texts preserving exact order and length."""
        return [self.process(t) for t in texts]
