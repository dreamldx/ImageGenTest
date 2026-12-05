"""Provider-agnostic client for OpenAI-compatible chat-completion APIs
(OpenRouter, Venice.ai, ...), including the tool-calling loop.

A `Provider` bundles everything that differs between them (base URL, API
key, default model, provider-specific request fields); the request/response
handling and `run_with_tools` loop are shared.
"""

import json
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

import httpx

from requestlog import log_request


def format_error(exc: BaseException) -> str:
    """Describe `exc` for the model: the type name plus message, since many
    exceptions (timeouts, ``KeyError``, ...) have an empty or cryptic
    ``str()``."""
    message = str(exc).strip()
    return f"{type(exc).__name__}: {message}" if message else type(exc).__name__


@dataclass(frozen=True)
class Provider:
    name: str
    base_url: str
    api_key: Optional[str]
    api_key_env: str
    default_model: str
    # Model used for a request that includes images (`default_model` may be
    # text-only). None: images aren't sent to the model.
    vision_model: Optional[str] = None
    # Merged into every request body (e.g. Venice's `venice_parameters`).
    extra_body: dict[str, Any] = field(default_factory=dict)

    @property
    def chat_completions_url(self) -> str:
        return f"{self.base_url}/chat/completions"

    def headers(self) -> dict[str, str]:
        if not self.api_key:
            raise RuntimeError(f"{self.api_key_env} is not set in the environment (.env)")
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }


def request_body(
    provider: Provider,
    messages: list[dict[str, Any]],
    *,
    model: Optional[str],
    temperature: float,
    tools: Optional[list[dict[str, Any]]] = None,
    **extra: Any,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model or provider.default_model,
        "messages": messages,
        "temperature": temperature,
        **provider.extra_body,
        **extra,
    }
    if tools:
        body["tools"] = tools
    return body


def extract_message(data: dict[str, Any]) -> dict[str, Any]:
    return data["choices"][0]["message"]


def chat_completion(
    provider: Provider,
    messages: list[dict[str, Any]],
    *,
    model: Optional[str] = None,
    temperature: float = 0.7,
    tools: Optional[list[dict[str, Any]]] = None,
    **extra_arguments: Any,
) -> dict[str, Any]:
    """Call the provider's chat-completions endpoint, returning the raw JSON."""
    body = request_body(provider, messages, model=model, temperature=temperature, tools=tools, **extra_arguments)
    with log_request("llm", provider.name, body["model"]):
        response = httpx.post(
            provider.chat_completions_url,
            headers=provider.headers(),
            json=body,
            timeout=60.0,
        )
        response.raise_for_status()
    return response.json()


async def chat_completion_async(
    provider: Provider,
    messages: list[dict[str, Any]],
    *,
    model: Optional[str] = None,
    temperature: float = 0.7,
    tools: Optional[list[dict[str, Any]]] = None,
    **extra_arguments: Any,
) -> dict[str, Any]:
    """Async version of :func:`chat_completion`."""
    body = request_body(provider, messages, model=model, temperature=temperature, tools=tools, **extra_arguments)
    with log_request("llm", provider.name, body["model"]):
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                provider.chat_completions_url,
                headers=provider.headers(),
                json=body,
            )
        response.raise_for_status()
    return response.json()


async def run_with_tools(
    provider: Provider,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]],
    tool_handlers: dict[str, Callable[[dict[str, Any]], Awaitable[Any]]],
    model: Optional[str] = None,
    temperature: float = 0.7,
    max_turns: int = 50,
    max_consecutive_errors: int = 2,
    on_message: Optional[Callable[[dict[str, Any]], Awaitable[None]]] = None,
) -> dict[str, Any]:
    """Run a chat-completion loop that lets the model call the given tools.

    Repeatedly sends ``messages`` to the model; whenever it responds with
    tool calls, each one is dispatched to ``tool_handlers`` by function name
    and the (JSON-serialized) result is fed back as a ``tool`` message, until
    the model returns a plain answer, ``max_turns`` is exhausted, or
    ``max_consecutive_errors`` tool calls in a row have failed (a result
    with an ``error`` key). In the last two cases the model is asked one
    final time, with no tools offered, to answer — i.e. report to the user.

    ``messages`` (the caller-supplied history) is never passed to
    ``on_message`` — only the assistant and tool messages this call
    generates are, each right when it's appended to the conversation, so a
    caller can persist chat history incrementally (and still have it be
    accurate if a later turn fails).

    Returns the final assistant message dict (with at least a ``content``
    key).
    """
    conversation = list(messages)
    message: dict[str, Any] = {}
    consecutive_errors = 0

    for _ in range(max_turns):
        if consecutive_errors >= max_consecutive_errors:
            break
        data = await chat_completion_async(
            provider, conversation, model=model, temperature=temperature, tools=tools
        )
        message = extract_message(data)
        conversation.append(message)
        if on_message is not None:
            await on_message(message)

        tool_calls = message.get("tool_calls")
        if not tool_calls:
            return message

        for tool_call in tool_calls:
            function = tool_call["function"]
            name = function["name"]
            handler = tool_handlers.get(name)
            result: Any
            try:
                try:
                    arguments = json.loads(function.get("arguments") or "{}")
                except ValueError as exc:
                    raise ValueError(f"Tool arguments are not valid JSON: {exc}") from exc
                if handler is None:
                    result = {"error": f"Unknown tool: {name}"}
                else:
                    result = await handler(arguments)
            except Exception as exc:  # noqa: BLE001 - surface the failure back to the LLM
                result = {"error": format_error(exc)}
            if isinstance(result, dict) and "error" in result:
                consecutive_errors += 1
            else:
                consecutive_errors = 0

            tool_message = {
                "role": "tool",
                "tool_call_id": tool_call["id"],
                "content": json.dumps(result, ensure_ascii=False),
            }
            conversation.append(tool_message)
            if on_message is not None:
                await on_message(tool_message)

    # Out of turns, or tools keep failing, while the model still wanted to
    # call tools: its last message has no text. Ask once more with no tools
    # offered, so it has to answer (typically to report what failed) instead
    # of the caller getting an empty reply. The note is transient: it goes
    # to the model but is never persisted.
    if consecutive_errors >= max_consecutive_errors:
        conversation.append(
            {
                "role": "user",
                "content": (
                    "[System note: the last tool calls failed repeatedly. Do not call "
                    "any more tools. Tell the user briefly what went wrong, in their "
                    "language, and ask how they want to proceed.]"
                ),
            }
        )
    data = await chat_completion_async(
        provider, conversation, model=model, temperature=temperature
    )
    message = extract_message(data)
    if on_message is not None:
        await on_message(message)
    return message
