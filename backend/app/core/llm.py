"""LLM providers: Claude (default, claude-haiku-5-5) or Gemini (LLM_PROVIDER=gemini).

Both implement the same `LLM` protocol. Claude structured outputs use tool use with a forced tool choice;
Gemini uses JSON output constrained by the same JSON schema. Every call is a LangSmith llm run with token
usage and cost (core/pricing.py) and adds to the spend meter used by the ingestion budget cap.
Long, repeated system prompts are sent with Anthropic prompt caching.
"""
from __future__ import annotations

import json
from functools import lru_cache
from typing import Any, Protocol

from . import pricing
from .config import get_settings
from .tracing import generation


class LLM(Protocol):
    answer_model: str
    extraction_model: str

    def complete(self, system: str, user: str, *, max_tokens: int = 2000, model: str | None = None,
                 name: str = "complete") -> str: ...

    def structured(self, system: str, user: str, *, tool_name: str, schema: dict[str, Any],
                   max_tokens: int = 4000, model: str | None = None) -> dict[str, Any]: ...


class OutputTruncated(RuntimeError):
    """The model ran out of output tokens part-way through the tool call, so the result is incomplete.

    Raised with whatever was parsed, which may be empty. Silently returning that partial dict is how an empty
    answer reaches the user looking like a successful one, so callers must decide what to do with it.
    """

    def __init__(self, tool_name: str, partial: dict, max_tokens: int):
        super().__init__(f"{tool_name} was cut off after {max_tokens} output tokens")
        self.tool_name, self.partial, self.max_tokens = tool_name, partial, max_tokens


class StructuredOutputMissing(RuntimeError):
    def __init__(self, tool_name: str, stop_reason: str | None, text: str):
        super().__init__(f"the model did not return {tool_name} (stop_reason={stop_reason})")
        self.text = text


def temperature_for(step: str, answer_temperature: float, default: float = 0.0) -> float:
    """Gemini only: deciding calls run at temperature 0, the written answer at ANSWER_TEMPERATURE.
    Claude's Messages API (version 2026-10-21) no longer accepts temperature/top_p/top_k on any model, so for Claude
    reproducibility comes from caching the deciding calls instead (core/decisions.py)."""
    return answer_temperature if step == "answer" else default


class ClaudeLLM:
    def __init__(self, api_key: str, answer_model: str, extraction_model: str, max_retries: int = 5,
                 force_tool_choice: bool = True):
        import anthropic
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        if not answer_model:
            raise RuntimeError("CLAUDE_MODEL is not set")
        self._c = anthropic.Anthropic(api_key=api_key, max_retries=max_retries)
        self.answer_model, self.extraction_model = answer_model, extraction_model or answer_model
        self._force_tool_choice = force_tool_choice
        self._forced_ok: dict[str, bool] = {}  # model -> accepts a forced tool_choice

    def _create(self, name: str, **kw):
        system = kw.pop("system", None)
        if system:  # prompt caching: the extraction and answer system prompts repeat on every call
            kw["system"] = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
        with generation(name, kw["model"], max_tokens=kw.get("max_tokens")) as gen:
            resp = self._c.messages.create(**kw)
            try:
                u = resp.usage
                cw, cr = (getattr(u, "cache_creation_input_tokens", 0) or 0), (getattr(u, "cache_read_input_tokens", 0) or 0)
                # cache writes bill at 1.25x and cache reads at 0.1x of the input price
                billed_in = round(u.input_tokens + 1.25 * cw + 0.1 * cr)
                pricing.record(kw["model"], u.input_tokens + cw + cr, u.output_tokens, step=name,
                               billed_input_tokens=billed_in)
                gen.update(usage_details={"input": billed_in, "output": u.output_tokens},
                           output={"stop_reason": resp.stop_reason})
            except Exception:
                pass
            return resp

    def complete(self, system, user, *, max_tokens=2000, model=None, name="complete"):
        resp = self._create(name, model=model or self.answer_model, max_tokens=max_tokens, system=system,
                            messages=[{"role": "user", "content": user}])
        return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()

    def structured(self, system, user, *, tool_name, schema, max_tokens=4000, model=None):
        """Schema-validated output via tool use. Forces the tool where the model allows it; some models (Sonnet 5.5
        among them) reject a forced tool_choice, so for those the tool is offered with tool_choice=auto and an
        explicit instruction. The rejection is remembered per model, but only for this process, so each restart
        spends one failed request to rediscover it: set FORCE_TOOL_CHOICE=0 to skip the attempt altogether."""
        import anthropic
        model = model or self.extraction_model
        tool = {"name": tool_name, "description": f"Record the {tool_name} result.", "input_schema": schema}
        kw = dict(model=model, max_tokens=max_tokens, messages=[{"role": "user", "content": user}], tools=[tool])
        resp = None
        if self._force_tool_choice and self._forced_ok.get(model, True):
            try:
                resp = self._create(tool_name, system=system, tool_choice={"type": "tool", "name": tool_name}, **kw)
            except anthropic.BadRequestError as exc:
                if "tool_choice" not in str(exc):
                    raise
                self._forced_ok[model] = False
        if resp is None:
            resp = self._create(tool_name, system=f"{system}\n\nRespond only by calling the `{tool_name}` tool.",
                                tool_choice={"type": "auto"}, **kw)
        for b in resp.content:
            if getattr(b, "type", "") == "tool_use" and b.name == tool_name:
                data = dict(b.input)
                if resp.stop_reason == "max_tokens":
                    raise OutputTruncated(tool_name, data, max_tokens)
                return data
        text = "".join(getattr(b, "text", "") for b in resp.content).strip()
        raise StructuredOutputMissing(tool_name, resp.stop_reason, text)

    def count_tokens(self, system: str, user: str, *, model: str | None = None, tool_name: str | None = None,
                     schema: dict | None = None) -> int:
        """Exact input tokens of a request (Anthropic's count_tokens endpoint: free, no generation)."""
        kw: dict[str, Any] = dict(model=model or self.answer_model, system=system,
                                  messages=[{"role": "user", "content": user}])
        if tool_name and schema:
            kw["tools"] = [{"name": tool_name, "description": f"Record the {tool_name} result.", "input_schema": schema}]
        return int(self._c.messages.count_tokens(**kw).input_tokens)

    def ping(self) -> bool:
        try:
            self._c.models.list(limit=1)
            return True
        except Exception:
            return False


class GeminiLLM:
    """Gemini via the google-genai SDK. Same contract as ClaudeLLM: structured() returns a dict matching the
    schema or raises OutputTruncated / StructuredOutputMissing."""

    def __init__(self, api_key: str, answer_model: str, extraction_model: str, max_retries: int = 5,
                 answer_temperature: float = 0.2):
        from google import genai
        from google.genai import types
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        if not answer_model:
            raise RuntimeError("GEMINI_MODEL is not set")
        self._types = types
        self._c = genai.Client(api_key=api_key, http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(attempts=max_retries)))
        self.answer_model, self.extraction_model = answer_model, extraction_model or answer_model
        self.answer_temperature = answer_temperature

    def _generate(self, name: str, model: str, system: str, user: str, max_tokens: int, schema: dict | None = None):
        cfg = dict(system_instruction=system, max_output_tokens=max_tokens,
                   temperature=temperature_for(name, self.answer_temperature))
        if schema is not None:
            cfg.update(response_mime_type="application/json", response_json_schema=schema)
        with generation(name, model, max_tokens=max_tokens) as gen:
            resp = self._c.models.generate_content(model=model, contents=user,
                                                   config=self._types.GenerateContentConfig(**cfg))
            try:
                u = resp.usage_metadata
                tin = u.prompt_token_count or 0
                tout = (u.candidates_token_count or 0) + (getattr(u, "thoughts_token_count", 0) or 0)
                pricing.record(model, tin, tout, step=name)
                gen.update(usage_details={"input": tin, "output": tout}, output={"finish_reason": _finish(resp)})
            except Exception:
                pass
            return resp

    def count_tokens(self, system: str, user: str, *, model: str | None = None, tool_name: str | None = None,
                     schema: dict | None = None) -> int:
        resp = self._c.models.count_tokens(model=model or self.answer_model, contents=f"{system}\n\n{user}")
        return int(resp.total_tokens)

    def complete(self, system, user, *, max_tokens=2000, model=None, name="complete"):
        resp = self._generate(name, model or self.answer_model, system, user, max_tokens)
        return (resp.text or "").strip()

    def structured(self, system, user, *, tool_name, schema, max_tokens=4000, model=None):
        resp = self._generate(tool_name, model or self.extraction_model, system, user, max_tokens, schema)
        text = (resp.text or "").strip()
        try:
            data = json.loads(text) if text else None
        except ValueError:
            data = None
        if _finish(resp) == "MAX_TOKENS":
            raise OutputTruncated(tool_name, data if isinstance(data, dict) else {}, max_tokens)
        if not isinstance(data, dict):
            raise StructuredOutputMissing(tool_name, _finish(resp), text)
        return data

    def ping(self) -> bool:
        try:
            next(iter(self._c.models.list(config={"page_size": 1})), None)
            return True
        except Exception:
            return False


def _finish(resp) -> str | None:
    try:
        r = resp.candidates[0].finish_reason
        return getattr(r, "name", None) or str(r)
    except Exception:
        return None


def build_llm(s) -> LLM:
    if s.llm_provider == "gemini":
        return GeminiLLM(s.gemini_api_key.get_secret_value(), s.answer_model, s.extraction_model,
                         answer_temperature=s.answer_temperature)
    return ClaudeLLM(s.anthropic_api_key.get_secret_value(), s.claude_model, s.extraction_model,
                     force_tool_choice=s.force_tool_choice)


@lru_cache
def get_llm() -> LLM:
    return build_llm(get_settings())
