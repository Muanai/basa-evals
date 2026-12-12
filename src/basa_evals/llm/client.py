"""Zero-dependency OpenAI-compatible HTTP client for chat completions."""

import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any

_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL | re.IGNORECASE)


class LLMClientError(RuntimeError):
    """Raised when an OpenAI-compatible LLM request fails or returns invalid data."""


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from model output, stripping optional Markdown fences."""
    cleaned = raw_text.strip()
    match = _FENCE_RE.match(cleaned)
    if match:
        cleaned = match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as e:
        raise LLMClientError(f"Expected JSON object in LLM response, got: {raw_text!r}") from e

    if not isinstance(parsed, dict):
        raise LLMClientError(f"Expected JSON object (dict), got {type(parsed).__name__}.")
    return parsed


class OpenAICompatibleClient:
    """Minimal stdlib HTTP client for OpenAI-compatible `/chat/completions` endpoints."""

    def __init__(
        self,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        allow_empty_key: bool = False,
        timeout: float = 30.0,
        max_retries: int = 2,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.allow_empty_key = allow_empty_key
        self.timeout = timeout
        self.max_retries = max_retries

        resolved_key = api_key if api_key is not None else os.environ.get(api_key_env, "").strip()
        if not resolved_key and not allow_empty_key:
            raise RuntimeError(
                f"API key environment variable '{api_key_env}' is not set. "
                f"Export {api_key_env} or pass --api-key-env / allow_empty_key=True for local endpoints."
            )
        self._api_key = resolved_key

    @property
    def endpoint_url(self) -> str:
        """Full chat completions endpoint URL."""
        return f"{self.base_url}/chat/completions"

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        response_format: dict[str, Any] | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Execute a chat completion request and return stripped assistant text."""
        payload_dict: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if response_format is not None:
            payload_dict["response_format"] = response_format
        if max_tokens is not None:
            payload_dict["max_tokens"] = max_tokens

        body = json.dumps(payload_dict).encode("utf-8")
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "User-Agent": "basa-evals",
        }
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(
                self.endpoint_url,
                data=body,
                headers=headers,
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    raw = resp.read().decode("utf-8")
                return self._parse_content(raw)
            except urllib.error.HTTPError as e:
                detail = ""
                try:
                    detail = e.read().decode("utf-8", errors="replace").strip()
                except Exception:
                    detail = str(e.reason)
                if e.code in _RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                    last_exc = e
                    time.sleep(0.5 * (2**attempt))
                    continue
                raise LLMClientError(
                    f"LLM API HTTP {e.code} from '{self.endpoint_url}': {detail}"
                ) from e
            except (urllib.error.URLError, TimeoutError) as e:
                if attempt < self.max_retries:
                    last_exc = e
                    time.sleep(0.5 * (2**attempt))
                    continue
                raise LLMClientError(
                    f"LLM API request failed for '{self.endpoint_url}': {e}"
                ) from e

        raise LLMClientError(
            f"LLM API request failed after {self.max_retries + 1} attempts: {last_exc}"
        )

    @staticmethod
    def _parse_content(raw_json: str) -> str:
        try:
            data = json.loads(raw_json)
        except json.JSONDecodeError as e:
            raise LLMClientError(f"Malformed JSON response from LLM endpoint: {e}") from e

        if not isinstance(data, dict):
            raise LLMClientError("Expected JSON object response from LLM endpoint.")
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMClientError(f"Missing 'choices' in LLM response: {data}")
        first = choices[0]
        if not isinstance(first, dict) or not isinstance(first.get("message"), dict):
            raise LLMClientError(f"Missing 'message' in LLM choice: {first}")
        content = first["message"].get("content")
        if not isinstance(content, str) or not content.strip():
            raise LLMClientError("Empty assistant content in LLM response.")
        return content.strip()
