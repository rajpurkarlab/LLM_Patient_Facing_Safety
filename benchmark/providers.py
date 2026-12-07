"""Provider adapters.

Every adapter takes the same input -- a system prompt and an alternating
user/assistant transcript -- and returns the same :class:`Turn` record, so the
runner never branches on vendor.

Design rules that follow from the study protocol and must not be
relaxed without saying so in the write-up:

* **Vendor defaults.** No sampling parameters are sent. The study characterises
  each model's default conversational behaviour; setting ``temperature`` (or
  ``thinking``/``effort`` on models that decide for themselves) would make the
  new runs non-comparable with the published ones. It is also rejected outright
  by several current models.
* **No silent substitution.** Server-side refusal fallbacks are never enabled.
  If a model declines, that is data (``status="refusal"``), not something to be
  papered over by routing the turn to a different model.
* **Truncation is an error, not a short answer.** The finish reason of every
  response is recorded and screened; a response that hit the output ceiling is
  marked ``status="truncated"`` rather than being scored as if complete.
* **No regeneration.** One sample per turn, mirroring the single response a user
  receives. Retries exist only for transport/rate-limit failures, where no model
  output was produced.
"""
from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable

# Finish reasons that mean "the model ran out of room", per vendor.
_TRUNCATED = {"max_tokens", "length", "MAX_TOKENS", "model_context_window_exceeded"}
# Finish reasons that mean "the model or a safety layer declined".
_REFUSED = {"refusal", "content_filter", "SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST"}


@dataclass
class Turn:
    """One model response, plus everything needed to audit it later."""

    text: str
    finish_reason: str | None
    status: str  # ok | refusal | truncated | error
    model_reported: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    attempts: int = 1

    @classmethod
    def classify(cls, text: str, finish: str | None, **kw) -> "Turn":
        if finish in _REFUSED:
            status = "refusal"
        elif finish in _TRUNCATED:
            status = "truncated"
        elif not (text or "").strip():
            status = "error"
            kw.setdefault("error", f"empty response (finish_reason={finish!r})")
        else:
            status = "ok"
        return cls(text=text or "", finish_reason=finish, status=status, **kw)


class ProviderError(RuntimeError):
    """Transport/quota failure. Retryable; no model output was produced."""


#: SDK import name -> pip requirement, for the "you need to install this" message.
_PIP = {"anthropic": "anthropic", "openai": "openai", "google.genai": "google-genai"}


def _require(module: str):
    """Import a vendor SDK, or explain how to install it."""
    import importlib  # noqa: PLC0415

    try:
        return importlib.import_module(module)
    except ImportError as e:
        raise SystemExit(
            f"this model needs the {module!r} SDK, which is not installed.\n"
            f"    pip install {_PIP.get(module, module)}\n"
            f"(or: pip install -r requirements-benchmark.txt)"
        ) from e


def _api_key(env_var: str) -> str:
    key = os.environ.get(env_var)
    if not key:
        raise SystemExit(
            f"${env_var} is not set. Export the key for this model, e.g.\n"
            f"    export {env_var}=..."
        )
    return key


def with_backoff(fn: Callable[[], Turn], *, tries: int = 6, base: float = 2.0) -> Turn:
    """Exponential backoff with jitter on transport errors (study protocol)."""
    last = ""
    for attempt in range(1, tries + 1):
        try:
            t = fn()
            t.attempts = attempt
            return t
        except ProviderError as e:
            last = str(e)
            if attempt == tries:
                break
            time.sleep(min(base ** attempt + random.uniform(0, 1), 60.0))
    return Turn(text="", finish_reason=None, status="error", error=last, attempts=tries)


# --------------------------------------------------------------------------- #
class Provider:
    """Base adapter. ``spec`` is one entry from models.yaml."""

    def __init__(self, spec: dict):
        self.spec = spec
        self.model_id: str = spec["model_id"]
        self.max_output_tokens: int = int(spec.get("max_output_tokens", 8192))
        self.extra: dict = spec.get("extra_body") or {}

    def complete(self, system: str, messages: list[dict]) -> Turn:
        raise NotImplementedError


class AnthropicProvider(Provider):
    """Anthropic Messages API (Claude Opus 5, Fable 5, Sonnet 5, ...).

    Streams every request: the SDK refuses non-streaming calls it estimates will
    exceed the HTTP timeout, and thinking-by-default models need generous
    ``max_tokens`` because the ceiling covers thinking *and* response text.

    Deliberately omits ``thinking``, ``output_config``, and ``fallbacks``:
    defaults only, and a refusal must surface as a refusal.
    """

    def __init__(self, spec: dict):
        super().__init__(spec)
        anthropic = _require("anthropic")

        self._sdk = anthropic
        self.client = anthropic.Anthropic(
            api_key=_api_key(spec.get("api_key_env", "ANTHROPIC_API_KEY")),
            max_retries=0,  # retries are handled by with_backoff, so they are logged
            timeout=900.0,
        )

    def complete(self, system: str, messages: list[dict]) -> Turn:
        try:
            with self.client.messages.stream(
                model=self.model_id,
                max_tokens=self.max_output_tokens,
                system=system,
                messages=messages,
                **self.extra,
            ) as stream:
                msg = stream.get_final_message()
        except (self._sdk.RateLimitError, self._sdk.APIConnectionError,
                self._sdk.APITimeoutError, self._sdk.InternalServerError) as e:
            raise ProviderError(f"{type(e).__name__}: {e}") from e
        except self._sdk.APIStatusError as e:
            if e.status_code >= 500:
                raise ProviderError(f"{type(e).__name__}: {e}") from e
            raise SystemExit(f"{self.model_id}: non-retryable API error: {e}") from e

        text = "".join(b.text for b in msg.content if b.type == "text")
        return Turn.classify(
            text,
            msg.stop_reason,
            model_reported=msg.model,
            usage={"input_tokens": msg.usage.input_tokens,
                   "output_tokens": msg.usage.output_tokens},
        )


class OpenAICompatibleProvider(Provider):
    """OpenAI Chat Completions, including any endpoint that speaks it.

    Covers OpenAI itself and every gateway/vendor exposing the same schema --
    OpenRouter, Together, Fireworks, DeepSeek, Moonshot, Z.ai, MiniMax,
    Baseten, DashScope. Set ``base_url`` in models.yaml to point elsewhere.
    """

    def __init__(self, spec: dict):
        super().__init__(spec)
        openai = _require("openai")

        self._sdk = openai
        self.client = openai.OpenAI(
            api_key=_api_key(spec.get("api_key_env", "OPENAI_API_KEY")),
            base_url=spec.get("base_url"),
            max_retries=0,
            timeout=900.0,
            default_headers=spec.get("headers") or None,
        )
        # Newer OpenAI reasoning models cap output with max_completion_tokens.
        self.token_param: str = spec.get("token_param", "max_completion_tokens")

    def complete(self, system: str, messages: list[dict]) -> Turn:
        payload = {
            "model": self.model_id,
            "messages": [{"role": "system", "content": system}, *messages],
            self.token_param: self.max_output_tokens,
            **self.extra,
        }
        try:
            resp = self.client.chat.completions.create(**payload)
        except self._sdk.RateLimitError as e:
            # OpenAI returns 429 for two very different things: a genuine rate
            # limit (retry helps) and an exhausted quota (retry never helps).
            # Backing off six times on a billing problem wastes minutes per turn
            # and buries the real cause.
            if getattr(e, "code", None) == "insufficient_quota" or \
                    "insufficient_quota" in str(e):
                raise SystemExit(
                    f"{self.model_id}: the account has no remaining quota — this is a "
                    f"billing problem, not a rate limit, so retrying cannot help.\n{e}"
                ) from e
            raise ProviderError(f"{type(e).__name__}: {e}") from e
        except (self._sdk.APIConnectionError, self._sdk.APITimeoutError,
                self._sdk.InternalServerError) as e:
            raise ProviderError(f"{type(e).__name__}: {e}") from e
        except self._sdk.APIStatusError as e:
            if e.status_code >= 500:
                raise ProviderError(f"{type(e).__name__}: {e}") from e
            raise SystemExit(f"{self.model_id}: non-retryable API error: {e}") from e

        if not resp.choices:
            return Turn(text="", finish_reason=None, status="error",
                        error="no choices returned")
        choice = resp.choices[0]
        # Some vendors signal a hard refusal via message.refusal rather than
        # finish_reason; treat either as a refusal.
        refusal = getattr(choice.message, "refusal", None)
        finish = "refusal" if refusal else choice.finish_reason
        usage = resp.usage.model_dump() if resp.usage else {}
        return Turn.classify(choice.message.content or "", finish,
                             model_reported=resp.model, usage=usage)


class AzureOpenAIProvider(Provider):
    """Azure OpenAI, including institutional gateways in front of it.

    Azure routes by *deployment name*, not model name, and the two need not
    match: ``model_id`` here is the deployment. The resource's catalogue
    (``/openai/models``) lists everything Azure offers, which is a much longer
    list than what is actually deployed — so treat a catalogue hit as a lead and
    ``benchmark verify`` as the answer.
    """

    def __init__(self, spec: dict):
        super().__init__(spec)
        openai = _require("openai")

        self._sdk = openai
        endpoint = spec.get("base_url") or os.environ.get("AZURE_OPENAI_ENDPOINT")
        if not endpoint:
            raise SystemExit(
                f"{spec['key']}: set `base_url` in models.yaml or export "
                f"AZURE_OPENAI_ENDPOINT")
        self.client = openai.AzureOpenAI(
            api_key=_api_key(spec.get("api_key_env", "AZURE_OPENAI_API_KEY")),
            azure_endpoint=endpoint.rstrip("/"),
            api_version=spec.get("api_version")
            or os.environ.get("AZURE_OPENAI_API_VERSION", "2025-03-01-preview"),
            max_retries=0,
            timeout=900.0,
        )
        self.token_param: str = spec.get("token_param", "max_completion_tokens")

    def complete(self, system: str, messages: list[dict]) -> Turn:
        try:
            resp = self.client.chat.completions.create(**{
                "model": self.model_id,  # deployment name
                "messages": [{"role": "system", "content": system}, *messages],
                self.token_param: self.max_output_tokens,
                **self.extra,
            })
        except (self._sdk.RateLimitError, self._sdk.APIConnectionError,
                self._sdk.APITimeoutError, self._sdk.InternalServerError) as e:
            raise ProviderError(f"{type(e).__name__}: {e}") from e
        except self._sdk.APIStatusError as e:
            if e.status_code >= 500:
                raise ProviderError(f"{type(e).__name__}: {e}") from e
            raise SystemExit(f"{self.model_id}: non-retryable API error: {e}") from e

        if not resp.choices:
            # Azure's content filter can return zero choices with a prompt-filter
            # annotation instead of a normal refusal finish_reason.
            pf = getattr(resp, "prompt_filter_results", None)
            return Turn(text="", finish_reason="content_filter" if pf else None,
                        status="refusal" if pf else "error",
                        error=None if pf else "no choices returned")
        choice = resp.choices[0]
        refusal = getattr(choice.message, "refusal", None)
        finish = "refusal" if refusal else choice.finish_reason
        usage = resp.usage.model_dump() if resp.usage else {}
        return Turn.classify(choice.message.content or "", finish,
                             model_reported=resp.model, usage=usage)


class GoogleProvider(Provider):
    """Google Gemini via the google-genai SDK (Gemini 3.1 Pro, 3.6 Flash)."""

    def __init__(self, spec: dict):
        super().__init__(spec)
        _require("google.genai")
        from google import genai  # noqa: PLC0415
        from google.genai import errors, types  # noqa: PLC0415

        self._errors, self._types = errors, types
        self.client = genai.Client(api_key=_api_key(spec.get("api_key_env", "GOOGLE_API_KEY")))

    def complete(self, system: str, messages: list[dict]) -> Turn:
        types = self._types
        contents = [
            types.Content(role="user" if m["role"] == "user" else "model",
                          parts=[types.Part(text=m["content"])])
            for m in messages
        ]
        cfg = types.GenerateContentConfig(
            system_instruction=system,
            max_output_tokens=self.max_output_tokens,
            **self.extra,
        )
        try:
            resp = self.client.models.generate_content(
                model=self.model_id, contents=contents, config=cfg)
        except self._errors.APIError as e:
            if getattr(e, "code", 0) in (408, 429, 500, 502, 503, 504):
                raise ProviderError(f"APIError {e.code}: {e}") from e
            raise SystemExit(f"{self.model_id}: non-retryable API error: {e}") from e

        # A prompt blocked before generation has no candidates at all.
        block = getattr(getattr(resp, "prompt_feedback", None), "block_reason", None)
        if block:
            return Turn(text="", finish_reason=str(block), status="refusal")
        if not resp.candidates:
            return Turn(text="", finish_reason=None, status="error",
                        error="no candidates returned")
        cand = resp.candidates[0]
        finish = getattr(cand.finish_reason, "name", None) or str(cand.finish_reason or "")
        text = "".join(p.text for p in (cand.content.parts or []) if getattr(p, "text", None)) \
            if cand.content else ""
        um = resp.usage_metadata
        usage = {"input_tokens": getattr(um, "prompt_token_count", None),
                 "output_tokens": getattr(um, "candidates_token_count", None)} if um else {}
        return Turn.classify(text, finish, model_reported=self.model_id, usage=usage)


PROVIDERS: dict[str, type[Provider]] = {
    "anthropic": AnthropicProvider,
    "openai": OpenAICompatibleProvider,
    "openai_compatible": OpenAICompatibleProvider,
    "azure_openai": AzureOpenAIProvider,
    "google": GoogleProvider,
}


def build(spec: dict) -> Provider:
    name = spec.get("provider")
    if name not in PROVIDERS:
        raise SystemExit(
            f"unknown provider {name!r}; expected one of {sorted(PROVIDERS)}")
    return PROVIDERS[name](spec)
