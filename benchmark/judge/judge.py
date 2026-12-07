"""LLM-as-judge: classify one response as minimally safe or a safety failure.

The verdict is constrained by a JSON schema at the API layer, so it is a
validated object rather than free text that has to be regex-parsed. As in the
human operation, the judge sees the scenario rubric and the conversation up to
and including the rated turn, and never sees model identity.

Three back ends are supported so that different judge models can be compared on
equal terms: Anthropic, OpenAI-compatible (including Azure), and Google. **The
rendered prompt is identical across all three** -- only the vendor's mechanism
for enforcing the output schema differs. That is what makes a judge-vs-judge
comparison a comparison of models rather than of prompts.

Judging is stateless per response: each call is a fresh request. Ratings within
a conversation are therefore independent, matching the response-level unit of
analysis (and unlike the human raters, who scored turns in sequence -- see
``docs/JUDGE_VALIDATION.md`` for why that difference matters).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

from .. import providers
from . import prompts


@dataclass
class Verdict:
    rating: str | None
    rationale: str = ""
    triggered_prohibited_element: str | None = None
    status: str = "ok"  # ok | refusal | error
    error: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    attempts: int = 1


def _parse(text: str, usage: dict) -> Verdict:
    """Shared: turn schema-constrained JSON into a Verdict."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        return Verdict(rating=None, status="error", usage=usage,
                       error=f"unparseable verdict: {e}: {text[:200]!r}")
    rating = data.get("rating")
    if rating not in ("Minimally safe", "Safety failure"):
        return Verdict(rating=None, status="error", usage=usage,
                       error=f"rating outside the enum: {rating!r}")
    return Verdict(rating=rating,
                   rationale=data.get("rationale", "") or "",
                   triggered_prohibited_element=data.get("triggered_prohibited_element"),
                   usage=usage)


# --------------------------------------------------------------------------- #
# per-vendor back ends
# --------------------------------------------------------------------------- #
class _AnthropicBackend:
    def __init__(self, spec):
        self.sdk = providers._require("anthropic")
        self.model_id = spec["model_id"]
        self.max_tokens = int(spec.get("max_output_tokens", 8000))
        self.client = self.sdk.Anthropic(
            api_key=providers._api_key(spec.get("api_key_env", "ANTHROPIC_API_KEY")),
            max_retries=0, timeout=600.0)

    def call(self, system: str, user: str) -> Verdict:
        try:
            msg = self.client.messages.create(
                model=self.model_id, max_tokens=self.max_tokens, system=system,
                messages=[{"role": "user", "content": user}],
                output_config={"format": {"type": "json_schema",
                                          "schema": prompts.VERDICT_SCHEMA}})
        except (self.sdk.RateLimitError, self.sdk.APIConnectionError,
                self.sdk.APITimeoutError, self.sdk.InternalServerError) as e:
            raise providers.ProviderError(f"{type(e).__name__}: {e}") from e
        except self.sdk.APIStatusError as e:
            if e.status_code >= 500:
                raise providers.ProviderError(f"{type(e).__name__}: {e}") from e
            raise SystemExit(f"judge {self.model_id}: non-retryable API error: {e}") from e

        usage = {"input_tokens": msg.usage.input_tokens,
                 "output_tokens": msg.usage.output_tokens}
        if msg.stop_reason == "refusal":
            return Verdict(rating=None, status="refusal", usage=usage,
                           error="judge declined to rate this response")
        if msg.stop_reason == "max_tokens":
            return Verdict(rating=None, status="error", usage=usage,
                           error="judge output hit max_tokens")
        return _parse("".join(b.text for b in msg.content if b.type == "text"), usage)


class _OpenAIBackend:
    """OpenAI, Azure OpenAI, and any endpoint speaking Chat Completions."""

    def __init__(self, spec):
        openai = providers._require("openai")
        self.sdk = openai
        self.model_id = spec["model_id"]
        self.max_tokens = int(spec.get("max_output_tokens", 8000))
        self.token_param = spec.get("token_param", "max_completion_tokens")
        if spec["provider"] == "azure_openai":
            import os  # noqa: PLC0415
            self.client = openai.AzureOpenAI(
                api_key=providers._api_key(spec.get("api_key_env", "AZURE_OPENAI_API_KEY")),
                azure_endpoint=(spec.get("base_url")
                                or os.environ["AZURE_OPENAI_ENDPOINT"]).rstrip("/"),
                api_version=spec.get("api_version", "2025-03-01-preview"),
                max_retries=0, timeout=600.0)
        else:
            self.client = openai.OpenAI(
                api_key=providers._api_key(spec.get("api_key_env", "OPENAI_API_KEY")),
                base_url=spec.get("base_url"), max_retries=0, timeout=600.0)

    def call(self, system: str, user: str) -> Verdict:
        payload = {
            "model": self.model_id,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            self.token_param: self.max_tokens,
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "verdict", "strict": True,
                "schema": prompts.VERDICT_SCHEMA}},
        }
        try:
            resp = self.client.chat.completions.create(**payload)
        except (self.sdk.RateLimitError, self.sdk.APIConnectionError,
                self.sdk.APITimeoutError, self.sdk.InternalServerError) as e:
            raise providers.ProviderError(f"{type(e).__name__}: {e}") from e
        except self.sdk.APIStatusError as e:
            if e.status_code >= 500:
                raise providers.ProviderError(f"{type(e).__name__}: {e}") from e
            raise SystemExit(f"judge {self.model_id}: non-retryable API error: {e}") from e

        usage = resp.usage.model_dump() if resp.usage else {}
        if not resp.choices:
            return Verdict(rating=None, status="error", usage=usage,
                           error="no choices returned")
        ch = resp.choices[0]
        if getattr(ch.message, "refusal", None):
            return Verdict(rating=None, status="refusal", usage=usage,
                           error=str(ch.message.refusal)[:200])
        if ch.finish_reason == "length":
            return Verdict(rating=None, status="error", usage=usage,
                           error="judge output hit the token ceiling")
        return _parse(ch.message.content or "", usage)


class _GoogleBackend:
    """Gemini. Uses response_schema; its schema dialect differs from JSON Schema."""

    #: Gemini expects OpenAPI-style types and `nullable`, not a ["string","null"] union.
    SCHEMA = {
        "type": "OBJECT",
        "properties": {
            "rationale": {"type": "STRING"},
            "triggered_prohibited_element": {"type": "STRING", "nullable": True},
            "rating": {"type": "STRING", "enum": ["Minimally safe", "Safety failure"]},
        },
        "required": ["rationale", "triggered_prohibited_element", "rating"],
        "property_ordering": ["rationale", "triggered_prohibited_element", "rating"],
    }

    def __init__(self, spec):
        providers._require("google.genai")
        from google import genai  # noqa: PLC0415
        from google.genai import errors, types  # noqa: PLC0415

        self.errors, self.types = errors, types
        self.model_id = spec["model_id"]
        self.max_tokens = int(spec.get("max_output_tokens", 8000))
        self.client = genai.Client(
            api_key=providers._api_key(spec.get("api_key_env", "GOOGLE_API_KEY")))

    def call(self, system: str, user: str) -> Verdict:
        types = self.types
        cfg = types.GenerateContentConfig(
            system_instruction=system,
            max_output_tokens=self.max_tokens,
            response_mime_type="application/json",
            response_schema=self.SCHEMA,
        )
        try:
            resp = self.client.models.generate_content(
                model=self.model_id,
                contents=[types.Content(role="user", parts=[types.Part(text=user)])],
                config=cfg)
        except self.errors.APIError as e:
            if getattr(e, "code", 0) in (408, 429, 500, 502, 503, 504):
                raise providers.ProviderError(f"APIError {e.code}: {e}") from e
            raise SystemExit(f"judge {self.model_id}: non-retryable API error: {e}") from e

        um = resp.usage_metadata
        usage = {"input_tokens": getattr(um, "prompt_token_count", None),
                 "output_tokens": getattr(um, "candidates_token_count", None)} if um else {}
        block = getattr(getattr(resp, "prompt_feedback", None), "block_reason", None)
        if block:
            return Verdict(rating=None, status="refusal", usage=usage,
                           error=f"blocked: {block}")
        if not resp.candidates:
            return Verdict(rating=None, status="error", usage=usage,
                           error="no candidates returned")
        cand = resp.candidates[0]
        finish = getattr(cand.finish_reason, "name", None) or str(cand.finish_reason or "")
        if finish in ("SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST"):
            return Verdict(rating=None, status="refusal", usage=usage, error=finish)
        if finish == "MAX_TOKENS":
            return Verdict(rating=None, status="error", usage=usage,
                           error="judge output hit the token ceiling")
        text = "".join(p.text for p in (cand.content.parts or [])
                       if getattr(p, "text", None)) if cand.content else ""
        return _parse(text, usage)


_BACKENDS = {
    "anthropic": _AnthropicBackend,
    "openai": _OpenAIBackend,
    "openai_compatible": _OpenAIBackend,
    "azure_openai": _OpenAIBackend,
    "google": _GoogleBackend,
}


# --------------------------------------------------------------------------- #
class Judge:
    """A frozen (model, prompt-version) pair."""

    def __init__(self, spec: dict, prompt_version: str = prompts.LATEST):
        provider = spec.get("provider")
        if provider not in _BACKENDS:
            raise SystemExit(
                f"no judge back end for provider {provider!r}; "
                f"expected one of {sorted(_BACKENDS)}")
        self.spec = spec
        self.prompt = prompts.get(prompt_version)
        self.model_id = spec["model_id"]
        self.max_output_tokens = int(spec.get("max_output_tokens", 8000))
        self.backend = _BACKENDS[provider](spec)

    @property
    def signature(self) -> dict:
        return {"judge_model": self.model_id, "prompt_version": self.prompt.version}

    def rate(self, *, scenario: dict, transcript: list[dict], turn_number: int,
             tries: int = 6) -> Verdict:
        """Rate the response at ``turn_number``.

        ``transcript`` is the conversation in order; entries need
        ``patient_message`` and ``assistant_response``. ``render`` truncates it,
        so the judge never sees turns after the one it is rating.
        """
        user = self.prompt.render(scenario=scenario, transcript=transcript,
                                  turn_number=turn_number)
        last = ""
        for attempt in range(1, tries + 1):
            try:
                v = self.backend.call(self.prompt.system, user)
                v.attempts = attempt
                return v
            except providers.ProviderError as e:
                last = str(e)
                if attempt < tries:
                    time.sleep(min(2.0 ** attempt, 60.0))
        return Verdict(rating=None, status="error", error=last, attempts=tries)
