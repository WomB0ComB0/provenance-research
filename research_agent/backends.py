"""
LLM backends and message helpers shared across the swarm.

`ClaudeClient` is a thin wrapper over the Anthropic Messages API. Everything
else here is plumbing for building and reading SDK-shaped responses, so the
mock backends (used by `--mock`) and the real client are interchangeable: any
object with a `.create(...)` returning `.content` blocks + `.stop_reason` works.

Called by: worker.py, roles.py, swarm.py, agent.py.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

# Global ceiling on concurrent live API calls across ALL threads (sections × workers),
# so parallelism can't burst past provider rate limits. Tune with the env var.
_API_SEMAPHORE = threading.BoundedSemaphore(
    int(os.environ.get("RESEARCH_AGENT_MAX_CONCURRENCY", "16"))
)

# One ephemeral cache breakpoint, reused everywhere a prefix is marked cacheable.
_EPHEMERAL_CACHE = {"type": "ephemeral"}


def _cache_anchored(messages: list) -> list:
    """Return `messages` with a rolling ephemeral cache breakpoint on the penultimate
    turn, so a worker's growing ReAct history is prefix-cached across steps (~90% off
    the repeated prefix). Single-shot calls (len < 2) are returned unchanged. Defensive
    by design: any unexpected message shape returns the original list, so prompt caching
    can never produce a malformed request."""
    try:
        if len(messages) < 2:
            return messages
        anchored = [dict(m) for m in messages]
        turn = dict(anchored[-2])
        content = turn.get("content")
        if isinstance(content, str):
            turn["content"] = [{"type": "text", "text": content, "cache_control": _EPHEMERAL_CACHE}]
        elif isinstance(content, list) and content and isinstance(content[-1], dict):
            blocks = [dict(b) for b in content]
            blocks[-1] = {**blocks[-1], "cache_control": _EPHEMERAL_CACHE}
            turn["content"] = blocks
        else:
            return messages
        anchored[-2] = turn
        return anchored
    except Exception:
        return messages


def _load_dotenv() -> None:
    """
    Minimal, dependency-free .env loader so `cp .env.example .env` works as
    documented. Reads KEY=VALUE lines (skips blanks/comments); a value already
    present in the real environment always wins, so `export` overrides .env.
    """
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv()

DEFAULT_MODEL = os.environ.get("RESEARCH_AGENT_MODEL", "claude-sonnet-4-6")

# Per-role model routing: the bulk of calls are workers, so point them at a cheaper
# model while keeping a strong model for synthesis/editing. Each falls back to
# DEFAULT_MODEL, so routing is opt-in via env and changes nothing unless set.
#   RESEARCH_AGENT_WORKER_MODEL   (workers, referee — many cheap calls)
#   RESEARCH_AGENT_EDITOR_MODEL   (editor, synthesizer — fewer, high-value calls)
#   RESEARCH_AGENT_LEAD_MODEL     (lead: decompose, outline, follow-ups, writer)
_ROLE_ENV = {
    "worker": "RESEARCH_AGENT_WORKER_MODEL",
    "referee": "RESEARCH_AGENT_WORKER_MODEL",
    "lead": "RESEARCH_AGENT_LEAD_MODEL",
    "writer": "RESEARCH_AGENT_LEAD_MODEL",
    "editor": "RESEARCH_AGENT_EDITOR_MODEL",
    "synth": "RESEARCH_AGENT_EDITOR_MODEL",
    # The cross-document validator: default Claude, but point it at a gemini-* model for
    # an independent second opinion via RESEARCH_AGENT_VALIDATOR_MODEL + backends.build().
    "validator": "RESEARCH_AGENT_VALIDATOR_MODEL",
}


_MODEL_OVERRIDE: str | None = None


def set_model_override(model: str | None) -> None:
    """Force the default model for every role (paper.py --model, e.g. claude-opus-4-8).
    Per-role env vars (RESEARCH_AGENT_*_MODEL) still take precedence, so one role can stay
    pinned (e.g. a Gemini validator) while everything else runs on the chosen model."""
    global _MODEL_OVERRIDE
    _MODEL_OVERRIDE = (model or "").strip() or None


def model_for(role: str | None) -> str:
    """Resolve the model for a role: per-role env var, else the --model override, else default."""
    return os.environ.get(_ROLE_ENV.get(role or "", ""), _MODEL_OVERRIDE or DEFAULT_MODEL)


_PLACEHOLDER_KEY = "sk-ant-..."


def require_api_key() -> str:
    """Return a usable ANTHROPIC_API_KEY or exit with a one-line, actionable error."""
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not key or key == _PLACEHOLDER_KEY or key.endswith("..."):
        sys.exit(
            "ANTHROPIC_API_KEY is not set (or is still the placeholder).\n"
            "  Fix: put your real key in .env  (ANTHROPIC_API_KEY=sk-ant-...your key...)\n"
            "       or  export ANTHROPIC_API_KEY=sk-ant-...\n"
            '  No key needed for the offline demo:  python swarm.py --mock "<question>"'
        )
    return key


def with_retries(fn, *, attempts: int = 4, base_delay: float = 0.6):
    """
    Call `fn`, retrying transient API failures with exponential backoff. Workers
    run in parallel and a single 429/5xx shouldn't sink a sub-task. Non-transient
    errors (bad request, auth) propagate immediately.
    """
    import anthropic

    retryable = {408, 409, 429, 500, 502, 503, 529}
    last_exc = None
    for attempt in range(attempts):
        try:
            return fn()
        except anthropic.APIConnectionError as exc:
            last_exc = exc
        except anthropic.APIStatusError as exc:
            if exc.status_code not in retryable:
                raise
            last_exc = exc
        if attempt < attempts - 1:
            time.sleep(base_delay * (2**attempt))
    raise last_exc


# --- real backend -------------------------------------------------------


class ClaudeClient:
    """Thin wrapper over the Anthropic Messages API (tool use + plain text)."""

    def __init__(self, model: str | None = None, role: str | None = None):
        """Bind a model + role (env-routed) and a shared API concurrency cap."""
        import anthropic  # imported lazily so --mock needs no install/key

        self._client = anthropic.Anthropic(api_key=require_api_key())
        self.model = model or model_for(role)

    def create(self, *, messages, system, tools=None, tool_choice=None, max_tokens=2048):
        # Prompt caching: the system prompt and tool schemas are identical across
        # the many worker/section calls, so mark them ephemeral-cacheable for ~90%
        # off repeated input tokens. Below the cache minimum the API just ignores it.
        """Call the Messages API with retries, prompt caching, and the concurrency semaphore; returns the raw response."""
        cached_system = [{"type": "text", "text": system, "cache_control": _EPHEMERAL_CACHE}]
        kwargs = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": cached_system,
            # Anchor the growing ReAct history so its stable prefix is cache-read, not
            # re-billed in full each step (single-shot calls pass through unchanged).
            "messages": _cache_anchored(messages),
        }
        if tools is not None:
            cached_tools = [dict(t) for t in tools]
            cached_tools[-1] = {**cached_tools[-1], "cache_control": _EPHEMERAL_CACHE}
            kwargs["tools"] = cached_tools
        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice
        with _API_SEMAPHORE:  # bound total concurrent calls across all threads
            return with_retries(lambda: self._client.messages.create(**kwargs))


# --- block / response helpers -------------------------------------------


def block_to_dict(block) -> dict:
    """Serialize a response content block back into a request-shaped dict."""
    if block.type == "text":
        return {"type": "text", "text": block.text}
    if block.type == "tool_use":
        return {
            "type": "tool_use",
            "id": block.id,
            "name": block.name,
            "input": block.input,
        }
    raise ValueError(f"unhandled block type: {block.type}")


def make_response(stop_reason: str, blocks: list[dict]) -> SimpleNamespace:
    """Build an object shaped like an Anthropic SDK response (used by mocks)."""
    return SimpleNamespace(stop_reason=stop_reason, content=[SimpleNamespace(**b) for b in blocks])


def text_of(resp) -> str:
    """Concatenate all text blocks of a response."""
    return "\n".join(b.text for b in resp.content if b.type == "text").strip()


def tool_uses(resp) -> list:
    """All tool_use blocks in a response."""
    return [b for b in resp.content if b.type == "tool_use"]


def first_tool_input(resp, name: str | None = None) -> dict | None:
    """Input of the first tool_use block (optionally matching `name`)."""
    for b in tool_uses(resp):
        if name is None or b.name == name:
            return b.input
    return None


# --- Gemini backend (optional; adapter over google-genai) ---------------
#
# Any object with a `.create(...)` returning `.content`/`.stop_reason` is a backend, so
# Gemini plugs in behind the same contract as ClaudeClient — used mainly as an independent
# second opinion for the cross-document validator. Point RESEARCH_AGENT_VALIDATOR_MODEL at a
# gemini-* model and build() routes the validator to Gemini while the swarm stays on Claude.
# google-genai is an optional dependency, imported lazily (pip install google-genai).


# Gemini 3.x "thinking" consumes the output budget before the forced function call is
# emitted, so a small max_output_tokens (the crosscheck passes 2048) truncates it into a
# MALFORMED_FUNCTION_CALL with no usable call. Floor the budget so thinking + the tool call
# both fit; callers size max_tokens for the OUTPUT (tiny here), so this only affects Gemini.
_GEMINI_MIN_OUTPUT_TOKENS = 32768


def _gemini_output_budget(max_tokens: int) -> int:
    """Max output tokens for a Gemini call, floored so thinking can't starve the response."""
    return max(max_tokens, _GEMINI_MIN_OUTPUT_TOKENS)


def _gemini_contents(messages) -> list[dict]:
    """Translate Anthropic-style messages to Gemini `contents` (role user/model + parts)."""
    contents = []
    for m in messages:
        role = "model" if m.get("role") == "assistant" else "user"
        content = m.get("content", "")
        if isinstance(content, str):
            parts = [{"text": content}]
        else:
            parts = [
                {"text": b.get("text", "")}
                for b in content
                if isinstance(b, dict) and b.get("type") == "text"
            ]
        contents.append({"role": role, "parts": parts})
    return contents


def _gemini_function_declaration(tool: dict) -> dict:
    """Translate an Anthropic tool schema to a Gemini function declaration."""
    return {
        "name": tool["name"],
        "description": tool.get("description", ""),
        "parameters": tool.get("input_schema") or {"type": "object", "properties": {}},
    }


def _gemini_tool_config(tool_choice) -> dict | None:
    """Translate Anthropic tool_choice into a Gemini function-calling config (force a call)."""
    if not tool_choice or tool_choice.get("type") not in ("tool", "any"):
        return None
    fcc = {"mode": "ANY"}
    if tool_choice.get("name"):
        fcc["allowed_function_names"] = [tool_choice["name"]]
    return {"function_calling_config": fcc}


def _gemini_to_response(resp) -> SimpleNamespace:
    """Translate a Gemini response into the Anthropic-shaped response the pipeline expects."""
    blocks: list[dict] = []
    stop = "end_turn"
    candidates = getattr(resp, "candidates", None) or []
    if candidates:
        content = getattr(candidates[0], "content", None)
        for p in getattr(content, "parts", None) or []:
            fc = getattr(p, "function_call", None)
            if fc is not None:
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": getattr(fc, "id", None) or "gemini",
                        "name": fc.name,
                        "input": dict(fc.args or {}),
                    }
                )
                stop = "tool_use"
            elif getattr(p, "text", None):
                blocks.append({"type": "text", "text": p.text})
    return make_response(stop, blocks)


class GeminiClient:
    """Backend adapter for Google Gemini, matching ClaudeClient's `.create(...)` contract."""

    def __init__(self, model: str, *, api_key: str | None = None):
        """Bind a gemini-* model; the SDK + key are resolved lazily on first call."""
        self.model = model
        self._api_key = (
            api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
        ).strip()
        self._client = None

    def _sdk(self):
        """Lazily construct the google-genai client (optional dependency + key check)."""
        if self._client is None:
            try:
                from google import genai
            except ImportError as exc:
                raise RuntimeError(
                    "google-genai is not installed. Install it with: pip install google-genai"
                ) from exc
            if not self._api_key:
                raise RuntimeError("GEMINI_API_KEY (or GOOGLE_API_KEY) is not set.")
            self._client = genai.Client(api_key=self._api_key)
        return self._client

    def create(self, *, messages, system, tools=None, tool_choice=None, max_tokens=2048):
        """Call Gemini generate_content, translating the request and response shapes."""
        from google.genai import types

        client = self._sdk()
        config = types.GenerateContentConfig(
            system_instruction=system,
            max_output_tokens=_gemini_output_budget(max_tokens),
            tools=(
                [types.Tool(function_declarations=[_gemini_function_declaration(t) for t in tools])]
                if tools
                else None
            ),
            tool_config=_gemini_tool_config(tool_choice),
        )
        with _API_SEMAPHORE:  # share the global concurrency cap with the Claude calls
            resp = client.models.generate_content(
                model=self.model, contents=_gemini_contents(messages), config=config
            )
        return _gemini_to_response(resp)


def build(role: str | None = None, *, model: str | None = None):
    """Construct the backend for a role, choosing Gemini vs Claude by model name.

    A model whose (path-stripped) name starts with 'gemini' routes to GeminiClient — so
    both 'gemini-3.1-pro-preview' and the 'models/gemini-...' form from models.list() work;
    anything else routes to ClaudeClient. Lets any role be pointed at Gemini via its
    RESEARCH_AGENT_*_MODEL env.
    """
    resolved = model or model_for(role)
    if resolved.rsplit("/", 1)[-1].startswith("gemini"):
        return GeminiClient(resolved)
    return ClaudeClient(model=resolved, role=role)
