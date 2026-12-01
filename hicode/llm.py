"""Provider-agnostic chat client.

    llm = LLM("gpt-4o-mini")                                   # OpenAI
    llm = LLM("claude-sonnet-4-5")                             # Anthropic
    llm = LLM("gemini-2.5-flash")                              # Google Gemini
    llm = LLM("meta-llama/Llama-3.1-8B-Instruct", provider="vllm")   # local vLLM server
    llm = LLM("llama3.1:8b", provider="ollama")                      # local Ollama
    llm = LLM("my-model", base_url="http://host:1234/v1")            # any OpenAI-compatible server

SDKs are imported lazily, so only the SDK of the provider you actually use must be installed.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Optional

OPENAI_COMPATIBLE = ("openai", "vllm", "ollama", "openai_compatible")
PROVIDERS = OPENAI_COMPATIBLE + ("anthropic", "gemini")

DEFAULT_MAX_TOKENS = 4096  # used only when neither the LLM nor the calling step sets a limit

_DEFAULT_BASE_URLS = {
    "vllm": ("VLLM_BASE_URL", "http://localhost:8000/v1"),
    "ollama": ("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
}
# OpenAI reasoning models only accept the default temperature.
_NO_TEMPERATURE = re.compile(r"^(o\d|gpt-5)")


def infer_provider(model: str, base_url: Optional[str] = None) -> str:
    name = model.lower()
    if base_url:
        return "openai_compatible"
    if name.startswith("claude"):
        return "anthropic"
    if name.startswith("gemini"):
        return "gemini"
    if name.startswith("gpt") or re.match(r"^o\d", name):
        return "openai"
    raise ValueError(
        f"Cannot infer the provider for model '{model}'. Pass provider= one of {PROVIDERS}, "
        "or base_url= for an OpenAI-compatible server (vLLM, Ollama, LM Studio, llama.cpp, ...)."
    )


@dataclass
class LLM:
    """A chat model. Call ``llm.chat(system, user, json_mode=False) -> str``.

    Args:
        model: model id as the provider knows it.
        provider: one of PROVIDERS; inferred from ``model``/``base_url`` when omitted.
        base_url: server URL for OpenAI-compatible providers.
        api_key: overrides the provider's environment variable
            (OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY/GOOGLE_API_KEY, VLLM_API_KEY).
        temperature: ``None`` keeps the provider default.
        max_tokens: output token cap. ``None`` uses a per-step default (see ``GENERATION_MAX_TOKENS`` in
            label_generation and ``CLUSTERING_MAX_TOKENS`` in label_clustering). Prompt + max_tokens must fit the
            model's context window, so lower it for small-context local models.
        extra: extra keyword arguments forwarded to the provider's request call.
    """
    model: str
    provider: Optional[str] = None
    base_url: Optional[str] = None
    api_key: Optional[str] = field(default=None, repr=False)  # never shown in repr/notebook output
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    extra: dict = field(default_factory=dict)
    _client: Any = field(default=None, init=False, repr=False)

    def __post_init__(self):
        if self.provider is None:
            self.provider = infer_provider(self.model, self.base_url)
        self.provider = self.provider.lower()
        if self.provider not in PROVIDERS:
            raise ValueError(f"Unknown provider '{self.provider}'. Use one of {PROVIDERS}.")

    # ---- clients (lazy) -------------------------------------------------
    def _get_client(self):
        if self._client is not None:
            return self._client
        p = self.provider
        if p in OPENAI_COMPATIBLE:
            from openai import OpenAI  # noqa: lazy import
            kwargs = {}
            if p in _DEFAULT_BASE_URLS:
                env, default = _DEFAULT_BASE_URLS[p]
                kwargs["base_url"] = self.base_url or os.getenv(env, default)
            elif p == "openai_compatible":
                url = self.base_url or os.getenv("OPENAI_BASE_URL")
                if not url:
                    raise ValueError("provider 'openai_compatible' needs base_url=.")
                kwargs["base_url"] = url
            elif self.base_url:
                kwargs["base_url"] = self.base_url
            key_env = {"openai": "OPENAI_API_KEY", "vllm": "VLLM_API_KEY"}.get(p, "OPENAI_API_KEY")
            fallback = None if p == "openai" else ("ollama" if p == "ollama" else "EMPTY")
            kwargs["api_key"] = self.api_key or os.getenv(key_env) or fallback
            self._client = OpenAI(**kwargs)
        elif p == "anthropic":
            import anthropic  # noqa: lazy import
            self._client = anthropic.Anthropic(api_key=self.api_key or os.getenv("ANTHROPIC_API_KEY"))
        else:  # gemini
            from google import genai  # noqa: lazy import
            key = self.api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
            self._client = genai.Client(api_key=key)
        return self._client

    # ---- public ---------------------------------------------------------
    def chat(self, system: str, user: str, *, json_mode: bool = False,
             temperature: Optional[float] = None, max_tokens: Optional[int] = None) -> str:
        temperature = self.temperature if temperature is None else temperature
        max_tokens = self.max_tokens if self.max_tokens is not None else max_tokens
        if max_tokens is None:
            max_tokens = DEFAULT_MAX_TOKENS
        if self.provider in OPENAI_COMPATIBLE:
            return self._chat_openai(system, user, json_mode, temperature, max_tokens)
        if self.provider == "anthropic":
            return self._chat_anthropic(system, user, temperature, max_tokens)
        return self._chat_gemini(system, user, json_mode, temperature, max_tokens)

    # ---- adapters -------------------------------------------------------
    def _chat_openai(self, system, user, json_mode, temperature, max_tokens):
        client = self._get_client()
        is_openai = self.provider == "openai"
        kwargs = dict(
            model=self.model,
            # the "developer" role is OpenAI-only; local chat templates expect "system"
            messages=[{"role": "developer" if is_openai else "system", "content": system},
                      {"role": "user", "content": user}],
        )
        if is_openai:
            kwargs["max_completion_tokens"] = max_tokens
        else:
            kwargs["max_tokens"] = max_tokens
        if temperature is not None and not (is_openai and _NO_TEMPERATURE.match(self.model.lower())):
            kwargs["temperature"] = temperature
        kwargs.update(self.extra)
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        try:
            response = client.chat.completions.create(**kwargs)
        except Exception:
            # some OpenAI-compatible servers reject response_format; retry without it
            if json_mode and not is_openai:
                kwargs.pop("response_format")
                response = client.chat.completions.create(**kwargs)
            else:
                raise
        return response.choices[0].message.content or ""

    def _chat_anthropic(self, system, user, temperature, max_tokens):
        client = self._get_client()
        kwargs = dict(model=self.model, system=system, max_tokens=max_tokens,
                      messages=[{"role": "user", "content": user}])
        if temperature is not None:
            kwargs["temperature"] = temperature
        kwargs.update(self.extra)
        response = client.messages.create(**kwargs)
        return "".join(b.text for b in response.content if getattr(b, "type", "text") == "text")

    def _chat_gemini(self, system, user, json_mode, temperature, max_tokens):
        from google.genai import types  # noqa: lazy import
        client = self._get_client()
        cfg = dict(system_instruction=system, max_output_tokens=max_tokens)
        if temperature is not None:
            cfg["temperature"] = temperature
        if json_mode:
            cfg["response_mime_type"] = "application/json"
        cfg.update(self.extra)
        response = client.models.generate_content(
            model=self.model, contents=user, config=types.GenerateContentConfig(**cfg))
        return response.text or ""


def as_llm(obj, role: str = "generation") -> LLM:
    """Coerce an ``LLM``, a model-name string, or a legacy config dict into an ``LLM``.

    For config dicts, ``role`` selects the model key: "generation" -> ``model_name``,
    "clustering" -> ``cluster_model_name``. Optional keys: provider, base_url, api_key,
    temperature, max_tokens. The legacy ``backend`` key is accepted as ``provider``.
    """
    if isinstance(obj, LLM):
        return obj
    if isinstance(obj, str):
        return LLM(obj)
    if isinstance(obj, dict):
        key = "model_name" if role == "generation" else "cluster_model_name"
        if key not in obj:
            raise KeyError(f"config is missing '{key}'")
        kwargs = {k: obj[k] for k in ("base_url", "api_key", "temperature", "max_tokens") if k in obj}
        provider = obj.get("provider", obj.get("backend"))
        return LLM(obj[key], provider=provider, **kwargs)
    raise TypeError(f"Expected LLM, model name or config dict, got {type(obj).__name__}")


def parse_json(text: str) -> dict:
    """Parse a JSON object from model output, tolerating code fences and surrounding prose.

    Returns ``{}`` when nothing parseable is found.
    """
    if not text:
        return {}
    candidates = [text.strip()]
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fenced:
        candidates.append(fenced.group(1).strip())
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start:end + 1])
    for c in candidates:
        try:
            out = json.loads(c)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(out, dict):
            return out
    return {}
