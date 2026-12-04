"""The model server, with the safety the project requires around every call.

* Settings come from kdb.toml only (base_url, model, context, api_key_env, reasoning_effort), so the
  code runs unchanged against any OpenAI-compatible server. Extra keys this module reads:
    max_retries   how often the client retries a 429 or 5xx, honouring Retry-After (default 8)
    min_interval  seconds between two requests, to stay under a rate limit (default 0; use 3.2
                  for OpenRouter's 20 requests per minute on free models)
    output_mode   "tool" (default) or "prompted", for a model without tool calling
* guarded_run estimates the prompt's tokens before sending it and refuses one that does not fit,
  then compares the estimate with the tokens the server reports. A server that silently cut the
  prompt reports far fewer; that is raised as Truncated.
"""

from __future__ import annotations

import asyncio
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path

from kdb_tools import config, guard
from pydantic_ai.messages import ModelResponse

TRUNCATION_TOLERANCE = 0.5  # the server reports fewer than half the estimated tokens: it cut the prompt


class Truncated(RuntimeError):
    pass


@dataclass
class Server:
    cfg: config.Config
    max_retries: int = 8
    min_interval: float = 0.0
    output_mode: str = "tool"

    @property
    def context(self) -> int:
        return self.cfg.context

    def settings(self) -> dict:
        return config.settings_from(self.cfg)


def load(toml: Path) -> Server:
    cfg = config.load(toml)
    raw = tomllib.loads(Path(toml).read_text())
    return Server(cfg, int(raw.get("max_retries", 8)), float(raw.get("min_interval", 0.0)),
                  str(raw.get("output_mode", "tool")))


_last = [0.0]


def model_from(server: Server):
    """A Pydantic AI model for the server, with retries on rate limits and an optional pause between requests."""
    try:
        import httpx2 as httpx  # the HTTP client of openai 3
    except ImportError:
        import httpx
    from openai import AsyncOpenAI
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    async def pace(request):
        if server.min_interval > 0:
            wait = _last[0] + server.min_interval - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
            _last[0] = time.monotonic()

    http = httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=30.0), event_hooks={"request": [pace]})
    client = AsyncOpenAI(base_url=server.cfg.base_url, api_key=server.cfg.api_key, max_retries=server.max_retries,
                         http_client=http)
    return OpenAIChatModel(server.cfg.model, provider=OpenAIProvider(openai_client=client))


def output_spec(output_type, server: Server | None):
    """The output type, wrapped for a model that cannot call tools when kdb.toml says so."""
    if server is not None and server.output_mode == "prompted":
        from pydantic_ai import PromptedOutput
        return PromptedOutput(output_type)
    return output_type


def estimate(*texts: str) -> int:
    return sum(guard.estimate(t) for t in texts if t)


def check_usage(result, sent_estimate: int) -> None:
    """Raise Truncated when the first request of a run reports far fewer input tokens than were sent."""
    for m in result.all_messages():
        if isinstance(m, ModelResponse) and m.usage and m.usage.input_tokens:
            if m.usage.input_tokens < sent_estimate * TRUNCATION_TOLERANCE:
                raise Truncated(f"the server read {m.usage.input_tokens} prompt tokens of about {sent_estimate} sent; "
                                "it cut the prompt. Lower pages per chunk or raise the server's context.")
            return


def guarded_run(agent, prompt: str, context: int, instructions: str = "", **kwargs):
    """agent.run_sync with the size check before and the truncation check after."""
    guard.check(instructions + "\n" + prompt, context)
    result = agent.run_sync(prompt, **kwargs)
    check_usage(result, estimate(instructions, prompt))
    return result
