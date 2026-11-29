"""Unified LLM wrapper supporting Gemini and Groq with structured output and tool calling."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
from typing import Any, Optional, Type

from dotenv import load_dotenv
from google import genai as google_genai
from google.genai import types as genai_types
from openai import AsyncOpenAI, OpenAI
from pydantic import BaseModel

load_dotenv()

logger = logging.getLogger(__name__)

MODEL = os.getenv("GEMINI_MODEL", "gemini-4-neon")
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
GROQ_FALLBACK_MODELS = (
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
)
GROQ_MODEL = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
SUPPORTED_PROVIDERS = ("gemini", "groq")

_EXPIRED_OR_INVALID_KEYS: set[tuple[str, str]] = set()
_UNAVAILABLE_GROQ_MODELS: set[tuple[str, str]] = set()


class _ProviderCallError(Exception):
    """Internal wrapper distinguishing remote provider API errors from local tool errors."""

    def __init__(self, provider: str, api_key: str, original_exc: Exception) -> None:
        super().__init__(str(original_exc))
        self.provider = provider
        self.api_key = api_key
        self.original_exc = original_exc


class _ModelNotFoundError(Exception):
    """Internal wrapper for 404 / inaccessible model errors on round 0."""

    def __init__(self, model_name: str, original_exc: Exception) -> None:
        super().__init__(str(original_exc))
        self.model_name = model_name
        self.original_exc = original_exc


def _gemini_api_key() -> Optional[str]:
    return (
        os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
    ).strip() or None


def _groq_api_key() -> Optional[str]:
    return (
        os.getenv("GROQ_API_KEY")
        or os.getenv("GORQ_KEY")
        or os.getenv("gorq_key")
        or ""
    ).strip() or None


def _provider_api_key(provider: str) -> Optional[str]:
    if provider == "gemini":
        return _gemini_api_key()
    if provider == "groq":
        return _groq_api_key()
    return None


def _gemini_model(model: Optional[str] = None) -> str:
    return (model or os.getenv("GEMINI_MODEL", "")).strip() or MODEL


def _groq_model(model: Optional[str] = None) -> str:
    return (model or os.getenv("GROQ_MODEL", "")).strip() or DEFAULT_GROQ_MODEL


def _is_model_not_found_error(exc: Exception) -> bool:
    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if status_code == 404:
        return True
    msg = str(exc).lower()
    return (
        "model_not_found" in msg
        or "does not exist or you do not have access" in msg
        or "error code: 404" in msg
    )


def _groq_model_candidates(api_key: str, explicit_model: Optional[str] = None) -> list[str]:
    if explicit_model:
        return [explicit_model.strip()]
    ordered: list[str] = []
    for candidate in (_groq_model(), *GROQ_FALLBACK_MODELS):
        if candidate and candidate not in ordered:
            ordered.append(candidate)
    healthy = [m for m in ordered if (api_key, m) not in _UNAVAILABLE_GROQ_MODELS]
    flagged = [m for m in ordered if m not in healthy]
    return healthy + flagged


def _is_invalid_key_error(exc: Exception) -> bool:
    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if status_code in (401, 403):
        return True
    msg = str(exc).lower()
    markers = (
        "api_key_invalid",
        "api key expired",
        "api key not valid",
        "invalid_api_key",
        "invalid api key",
        "expired api key",
        "unauthenticated",
        "permission_denied",
    )
    return any(marker in msg for marker in markers)


def _mark_key_unavailable(provider: str, api_key: str, exc: Exception) -> None:
    if api_key and _is_invalid_key_error(exc):
        _EXPIRED_OR_INVALID_KEYS.add((provider, api_key))


def _resolve_provider_candidates(provider: Optional[str] = None) -> list[str]:
    raw = provider if provider is not None else os.getenv("LLM_PROVIDER", "auto")
    selected = (raw or "auto").strip().lower() or "auto"
    if selected in SUPPORTED_PROVIDERS:
        return [selected]
    if selected != "auto":
        raise ValueError(
            f"Unsupported LLM_PROVIDER: {selected!r}. Expected 'auto', 'gemini', or 'groq'."
        )

    configured = [p for p in SUPPORTED_PROVIDERS if _provider_api_key(p)]
    if not configured:
        return ["gemini"]

    healthy = [
        p
        for p in configured
        if (p, _provider_api_key(p) or "") not in _EXPIRED_OR_INVALID_KEYS
    ]
    flagged = [p for p in configured if p not in healthy]
    return healthy + flagged


def _append_schema_instruction(
    system_instruction: str,
    schema: Optional[Type[BaseModel]],
    tools: Optional[list[dict]],
) -> str:
    if schema and not tools:
        schema_json = json.dumps(schema.model_json_schema())
        return (
            f"{system_instruction}\n\n"
            f"Output must be valid JSON matching this schema: {schema_json}. "
            "Return ONLY the JSON object."
        )
    return system_instruction


def _parse_response_text(
    raw_text: Optional[str],
    schema: Optional[Type[BaseModel]],
) -> Any:
    text = (raw_text or "").strip()
    if text.startswith("```"):
        text = (
            text.removeprefix("```json")
            .removeprefix("```JSON")
            .removeprefix("```")
            .removesuffix("```")
            .strip()
        )
    if schema:
        try:
            return schema.model_validate_json(text)
        except Exception as exc:
            raise ValueError(f"{schema.__name__} parsing failed: {exc}\nRaw: {text}") from exc
    return text


def _parse_tool_arguments(raw_args: Any, tool_name: str) -> dict[str, Any]:
    if raw_args is None or raw_args == "":
        return {}
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON arguments for tool '{tool_name}': {exc}"
            ) from exc
        if parsed is None:
            return {}
        if not isinstance(parsed, dict):
            raise ValueError(
                f"Tool '{tool_name}' arguments must be a JSON object, got {type(parsed).__name__}"
            )
        return parsed
    return dict(raw_args)


def _execute_tool_sync(
    tool_executor: dict[str, Any],
    name: str,
    args: dict[str, Any],
    tool_trace: Optional[list[dict[str, Any]]],
) -> Any:
    fn = tool_executor.get(name)
    if fn is None:
        raise ValueError(f"Model called unknown tool: {name}")
    try:
        res = fn(**args)
    except Exception as exc:
        if tool_trace is not None:
            tool_trace.append({"tool": name, "args": args, "error": str(exc)})
        raise
    if tool_trace is not None:
        tool_trace.append({"tool": name, "args": args, "result": res})
    return res


async def _execute_tool_async(
    tool_executor: dict[str, Any],
    name: str,
    args: dict[str, Any],
    tool_trace: Optional[list[dict[str, Any]]],
) -> Any:
    fn = tool_executor.get(name)
    if fn is None:
        raise ValueError(f"Model called unknown tool: {name}")
    try:
        if inspect.iscoroutinefunction(fn):
            res = await fn(**args)
        else:
            res = await asyncio.to_thread(fn, **args)
    except Exception as exc:
        if tool_trace is not None:
            tool_trace.append({"tool": name, "args": args, "error": str(exc)})
        raise
    if tool_trace is not None:
        tool_trace.append({"tool": name, "args": args, "result": res})
    return res


def _build_tool_declarations(tool_schemas: list[dict]) -> list[genai_types.Tool]:
    """Convert plain-dict schemas into Gemini Tool objects."""
    func_decls = [
        genai_types.FunctionDeclaration(
            name=s["name"],
            description=s["description"],
            parameters=s["parameters"],
        )
        for s in tool_schemas
    ]
    return [genai_types.Tool(function_declarations=func_decls)]


def _extract_function_calls(response: Any) -> list[Any]:
    """Return all function_call objects from the first candidate's parts."""
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return []
    content = getattr(candidates[0], "content", None)
    parts = getattr(content, "parts", None) or []
    return [p.function_call for p in parts if getattr(p, "function_call", None)]


def _build_tool_response_content(
    results: list[tuple[str, Any]],
) -> genai_types.Content:
    """Wrap tool results as a Gemini user-role Content message."""
    return genai_types.Content(
        role="user",
        parts=[
            genai_types.Part.from_function_response(
                name=name, response={"result": result}
            )
            for name, result in results
        ],
    )


def _to_contents(
    history: Optional[list[Any]], user_prompt: str
) -> list[genai_types.Content]:
    contents: list[genai_types.Content] = []
    for msg in history or []:
        text = msg.content if hasattr(msg, "content") else str(msg)
        if not text:
            continue
        msg_type = getattr(msg, "type", None)
        role = "model" if msg_type == "ai" else "user"
        contents.append(
            genai_types.Content(
                role=role, parts=[genai_types.Part.from_text(text=str(text))]
            )
        )
    contents.append(
        genai_types.Content(
            role="user", parts=[genai_types.Part.from_text(text=user_prompt)]
        )
    )
    return contents


def _prepare_gemini_request(
    system_instruction: str,
    user_prompt: str,
    *,
    history: Optional[list[Any]] = None,
    schema: Optional[Type[BaseModel]] = None,
    tools: Optional[list[dict]] = None,
    thinking_budget: Optional[int] = None,
    model: Optional[str] = None,
) -> tuple[google_genai.Client, str, list[genai_types.Content], genai_types.GenerateContentConfig, Optional[str]]:
    api_key = _gemini_api_key()
    client = google_genai.Client(api_key=api_key)

    config_kwargs: dict[str, Any] = {
        "system_instruction": _append_schema_instruction(system_instruction, schema, tools),
        "temperature": 0.1,
    }

    if thinking_budget:
        config_kwargs["thinking_config"] = genai_types.ThinkingConfig(
            thinking_budget=thinking_budget
        )
        config_kwargs["temperature"] = 0.7

    if tools:
        config_kwargs["tools"] = _build_tool_declarations(tools)

    config = genai_types.GenerateContentConfig(**config_kwargs)
    contents = _to_contents(history, user_prompt)
    return client, _gemini_model(model), contents, config, api_key


def _generate_gemini(
    system_instruction: str,
    *,
    user_prompt: str,
    history: Optional[list[Any]] = None,
    schema: Optional[Type[BaseModel]] = None,
    tools: Optional[list[dict]] = None,
    tool_executor: Optional[dict[str, Any]] = None,
    tool_trace: Optional[list[dict[str, Any]]] = None,
    thinking_budget: Optional[int] = None,
    max_tool_rounds: int = 5,
    model: Optional[str] = None,
) -> Any:
    client, model_name, contents, config, api_key = _prepare_gemini_request(
        system_instruction,
        user_prompt,
        history=history,
        schema=schema,
        tools=tools,
        thinking_budget=thinking_budget,
        model=model,
    )

    response = None
    for round_idx in range(max_tool_rounds + 1):
        try:
            response = client.models.generate_content(
                model=model_name, contents=contents, config=config
            )
        except Exception as exc:
            if round_idx == 0:
                raise _ProviderCallError("gemini", api_key or "", exc) from exc
            raise
        calls = _extract_function_calls(response)
        if calls and tool_executor and round_idx < max_tool_rounds:
            results = []
            for fc in calls:
                args = dict(getattr(fc, "args", None) or {})
                res = _execute_tool_sync(tool_executor, fc.name, args, tool_trace)
                results.append((fc.name, res))
            contents.append(response.candidates[0].content)
            contents.append(_build_tool_response_content(results))
            continue
        break

    return _parse_response_text(getattr(response, "text", None), schema)


async def _agenerate_gemini(
    system_instruction: str,
    *,
    user_prompt: str,
    history: Optional[list[Any]] = None,
    schema: Optional[Type[BaseModel]] = None,
    tools: Optional[list[dict]] = None,
    tool_executor: Optional[dict[str, Any]] = None,
    tool_trace: Optional[list[dict[str, Any]]] = None,
    thinking_budget: Optional[int] = None,
    max_tool_rounds: int = 5,
    model: Optional[str] = None,
) -> Any:
    client, model_name, contents, config, api_key = _prepare_gemini_request(
        system_instruction,
        user_prompt,
        history=history,
        schema=schema,
        tools=tools,
        thinking_budget=thinking_budget,
        model=model,
    )

    response = None
    for round_idx in range(max_tool_rounds + 1):
        try:
            response = await client.aio.models.generate_content(
                model=model_name, contents=contents, config=config
            )
        except Exception as exc:
            if round_idx == 0:
                raise _ProviderCallError("gemini", api_key or "", exc) from exc
            raise
        calls = _extract_function_calls(response)
        if calls and tool_executor and round_idx < max_tool_rounds:
            results = []
            for fc in calls:
                args = dict(getattr(fc, "args", None) or {})
                res = await _execute_tool_async(tool_executor, fc.name, args, tool_trace)
                results.append((fc.name, res))
            contents.append(response.candidates[0].content)
            contents.append(_build_tool_response_content(results))
            continue
        break

    return _parse_response_text(getattr(response, "text", None), schema)


def _build_openai_tools(tool_schemas: list[dict]) -> list[dict[str, Any]]:
    """Convert plain-dict schemas into OpenAI/Groq tool definitions."""
    return [
        {
            "type": "function",
            "function": {
                "name": s["name"],
                "description": s["description"],
                "parameters": s["parameters"],
            },
        }
        for s in tool_schemas
    ]


def _to_openai_messages(
    system_instruction: str,
    history: Optional[list[Any]],
    user_prompt: str,
    *,
    schema: Optional[Type[BaseModel]] = None,
    tools: Optional[list[dict]] = None,
) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    sys_text = _append_schema_instruction(system_instruction, schema, tools)
    if sys_text:
        messages.append({"role": "system", "content": sys_text})

    for msg in history or []:
        text = msg.content if hasattr(msg, "content") else str(msg)
        if not text:
            continue
        msg_type = getattr(msg, "type", None)
        if msg_type == "ai":
            role = "assistant"
        elif msg_type == "system":
            role = "system"
        else:
            role = "user"
        messages.append({"role": role, "content": str(text)})

    messages.append({"role": "user", "content": user_prompt})
    return messages


def _prepare_groq_request(
    system_instruction: str,
    user_prompt: str,
    *,
    history: Optional[list[Any]] = None,
    schema: Optional[Type[BaseModel]] = None,
    tools: Optional[list[dict]] = None,
    model: Optional[str] = None,
) -> tuple[str, str, list[dict[str, Any]], dict[str, Any]]:
    api_key = _groq_api_key()
    if not api_key:
        raise RuntimeError("Groq API key not configured. Set GROQ_API_KEY.")

    base_url = os.getenv("GROQ_BASE_URL", "").strip() or GROQ_BASE_URL
    messages = _to_openai_messages(
        system_instruction,
        history,
        user_prompt,
        schema=schema,
        tools=tools,
    )
    request_kwargs: dict[str, Any] = {
        "model": _groq_model(model),
        "messages": messages,
        "temperature": 0.1,
    }
    if tools:
        request_kwargs["tools"] = _build_openai_tools(tools)
        request_kwargs["tool_choice"] = "auto"
    elif schema:
        request_kwargs["response_format"] = {"type": "json_object"}

    return api_key, base_url, messages, request_kwargs


def _extract_openai_message(response: Any) -> tuple[Any, list[Any], Optional[str]]:
    choices = getattr(response, "choices", None) or []
    if not choices:
        return None, [], None
    message = getattr(choices[0], "message", None)
    calls = list(getattr(message, "tool_calls", None) or [])
    content = getattr(message, "content", None)
    return message, calls, content


def _extract_openai_tool_call(
    tc: Any,
    round_idx: int,
    idx: int,
) -> tuple[str, str, dict[str, Any], str]:
    tc_id = getattr(tc, "id", None) or f"call_{round_idx}_{idx}"
    fn_obj = getattr(tc, "function", None)
    name = getattr(fn_obj, "name", None) or getattr(tc, "name", None) or ""
    raw_args = getattr(fn_obj, "arguments", None)
    args = _parse_tool_arguments(raw_args, name)
    serialized_args = raw_args if isinstance(raw_args, str) and raw_args else json.dumps(args)
    return tc_id, name, args, serialized_args


def _append_openai_tool_round(
    messages: list[dict[str, Any]],
    message: Any,
    tool_calls_payload: list[dict[str, Any]],
    results: list[tuple[str, str, Any]],
) -> None:
    messages.append(
        {
            "role": "assistant",
            "content": getattr(message, "content", None) or "",
            "tool_calls": tool_calls_payload,
        }
    )
    for tc_id, name, res in results:
        messages.append(
            {
                "role": "tool",
                "tool_call_id": tc_id,
                "name": name,
                "content": res if isinstance(res, str) else json.dumps(res, default=str),
            }
        )


def _close_sync_client(client: Any) -> None:
    close_fn = getattr(client, "close", None)
    if callable(close_fn):
        close_fn()


async def _close_async_client(client: Any) -> None:
    close_fn = getattr(client, "close", None)
    if callable(close_fn):
        res = close_fn()
        if inspect.isawaitable(res):
            await res


def _run_groq_rounds_sync(
    client: Any,
    api_key: str,
    messages: list[dict[str, Any]],
    request_kwargs: dict[str, Any],
    *,
    schema: Optional[Type[BaseModel]],
    tool_executor: Optional[dict[str, Any]],
    tool_trace: Optional[list[dict[str, Any]]],
    max_tool_rounds: int,
) -> Any:
    content: Optional[str] = None
    for round_idx in range(max_tool_rounds + 1):
        try:
            response = client.chat.completions.create(**request_kwargs)
        except Exception as exc:
            if round_idx == 0:
                if _is_model_not_found_error(exc):
                    raise _ModelNotFoundError(request_kwargs["model"], exc) from exc
                raise _ProviderCallError("groq", api_key, exc) from exc
            raise
        message, calls, content = _extract_openai_message(response)
        if calls and tool_executor and round_idx < max_tool_rounds:
            tool_calls_payload: list[dict[str, Any]] = []
            results: list[tuple[str, str, Any]] = []
            for idx, tc in enumerate(calls):
                tc_id, name, args, serialized_args = _extract_openai_tool_call(
                    tc, round_idx, idx
                )
                res = _execute_tool_sync(tool_executor, name, args, tool_trace)
                tool_calls_payload.append(
                    {
                        "id": tc_id,
                        "type": "function",
                        "function": {"name": name, "arguments": serialized_args},
                    }
                )
                results.append((tc_id, name, res))
            _append_openai_tool_round(messages, message, tool_calls_payload, results)
            continue
        break
    return _parse_response_text(content, schema)


async def _run_groq_rounds_async(
    client: Any,
    api_key: str,
    messages: list[dict[str, Any]],
    request_kwargs: dict[str, Any],
    *,
    schema: Optional[Type[BaseModel]],
    tool_executor: Optional[dict[str, Any]],
    tool_trace: Optional[list[dict[str, Any]]],
    max_tool_rounds: int,
) -> Any:
    content: Optional[str] = None
    for round_idx in range(max_tool_rounds + 1):
        try:
            response = await client.chat.completions.create(**request_kwargs)
        except Exception as exc:
            if round_idx == 0:
                if _is_model_not_found_error(exc):
                    raise _ModelNotFoundError(request_kwargs["model"], exc) from exc
                raise _ProviderCallError("groq", api_key, exc) from exc
            raise
        message, calls, content = _extract_openai_message(response)
        if calls and tool_executor and round_idx < max_tool_rounds:
            tool_calls_payload: list[dict[str, Any]] = []
            results: list[tuple[str, str, Any]] = []
            for idx, tc in enumerate(calls):
                tc_id, name, args, serialized_args = _extract_openai_tool_call(
                    tc, round_idx, idx
                )
                res = await _execute_tool_async(tool_executor, name, args, tool_trace)
                tool_calls_payload.append(
                    {
                        "id": tc_id,
                        "type": "function",
                        "function": {"name": name, "arguments": serialized_args},
                    }
                )
                results.append((tc_id, name, res))
            _append_openai_tool_round(messages, message, tool_calls_payload, results)
            continue
        break
    return _parse_response_text(content, schema)


def _generate_groq(
    system_instruction: str,
    *,
    user_prompt: str,
    history: Optional[list[Any]] = None,
    schema: Optional[Type[BaseModel]] = None,
    tools: Optional[list[dict]] = None,
    tool_executor: Optional[dict[str, Any]] = None,
    tool_trace: Optional[list[dict[str, Any]]] = None,
    max_tool_rounds: int = 5,
    model: Optional[str] = None,
) -> Any:
    api_key, base_url, base_messages, request_kwargs = _prepare_groq_request(
        system_instruction,
        user_prompt,
        history=history,
        schema=schema,
        tools=tools,
        model=model,
    )
    model_candidates = _groq_model_candidates(api_key, model)
    client = OpenAI(api_key=api_key, base_url=base_url)
    try:
        for model_idx, model_name in enumerate(model_candidates):
            messages = list(base_messages)
            attempt_kwargs = {**request_kwargs, "model": model_name, "messages": messages}
            try:
                return _run_groq_rounds_sync(
                    client,
                    api_key,
                    messages,
                    attempt_kwargs,
                    schema=schema,
                    tool_executor=tool_executor,
                    tool_trace=tool_trace,
                    max_tool_rounds=max_tool_rounds,
                )
            except _ModelNotFoundError as err:
                _UNAVAILABLE_GROQ_MODELS.add((api_key, model_name))
                if model_idx + 1 < len(model_candidates):
                    logger.warning(
                        "Groq model '%s' unavailable (%s); trying '%s'.",
                        model_name,
                        err.original_exc,
                        model_candidates[model_idx + 1],
                    )
                    continue
                raise _ProviderCallError("groq", api_key, err.original_exc) from err.original_exc
    finally:
        _close_sync_client(client)


async def _agenerate_groq(
    system_instruction: str,
    *,
    user_prompt: str,
    history: Optional[list[Any]] = None,
    schema: Optional[Type[BaseModel]] = None,
    tools: Optional[list[dict]] = None,
    tool_executor: Optional[dict[str, Any]] = None,
    tool_trace: Optional[list[dict[str, Any]]] = None,
    max_tool_rounds: int = 5,
    model: Optional[str] = None,
) -> Any:
    api_key, base_url, base_messages, request_kwargs = _prepare_groq_request(
        system_instruction,
        user_prompt,
        history=history,
        schema=schema,
        tools=tools,
        model=model,
    )
    model_candidates = _groq_model_candidates(api_key, model)
    client = AsyncOpenAI(api_key=api_key, base_url=base_url)
    try:
        for model_idx, model_name in enumerate(model_candidates):
            messages = list(base_messages)
            attempt_kwargs = {**request_kwargs, "model": model_name, "messages": messages}
            try:
                return await _run_groq_rounds_async(
                    client,
                    api_key,
                    messages,
                    attempt_kwargs,
                    schema=schema,
                    tool_executor=tool_executor,
                    tool_trace=tool_trace,
                    max_tool_rounds=max_tool_rounds,
                )
            except _ModelNotFoundError as err:
                _UNAVAILABLE_GROQ_MODELS.add((api_key, model_name))
                if model_idx + 1 < len(model_candidates):
                    logger.warning(
                        "Groq model '%s' unavailable (%s); trying '%s'.",
                        model_name,
                        err.original_exc,
                        model_candidates[model_idx + 1],
                    )
                    continue
                raise _ProviderCallError("groq", api_key, err.original_exc) from err.original_exc
    finally:
        await _close_async_client(client)


def generate(
    system_instruction: str,
    *,
    user_prompt: str,
    history: Optional[list[Any]] = None,
    schema: Optional[Type[BaseModel]] = None,
    tools: Optional[list[dict]] = None,
    tool_executor: Optional[dict[str, Any]] = None,
    tool_trace: Optional[list[dict[str, Any]]] = None,
    thinking_budget: Optional[int] = None,
    max_tool_rounds: int = 5,
    provider: Optional[str] = None,
    model: Optional[str] = None,
) -> Any:
    """Call the configured LLM provider (Gemini or Groq) synchronously."""
    candidates = _resolve_provider_candidates(provider)
    for idx, candidate in enumerate(candidates):
        try:
            if candidate == "gemini":
                return _generate_gemini(
                    system_instruction,
                    user_prompt=user_prompt,
                    history=history,
                    schema=schema,
                    tools=tools,
                    tool_executor=tool_executor,
                    tool_trace=tool_trace,
                    thinking_budget=thinking_budget,
                    max_tool_rounds=max_tool_rounds,
                    model=model,
                )
            return _generate_groq(
                system_instruction,
                user_prompt=user_prompt,
                history=history,
                schema=schema,
                tools=tools,
                tool_executor=tool_executor,
                tool_trace=tool_trace,
                max_tool_rounds=max_tool_rounds,
                model=model,
            )
        except _ProviderCallError as err:
            _mark_key_unavailable(err.provider, err.api_key, err.original_exc)
            if idx + 1 < len(candidates):
                logger.warning(
                    "LLM provider '%s' failed (%s); falling back to '%s'.",
                    err.provider,
                    err.original_exc,
                    candidates[idx + 1],
                )
                continue
            raise err.original_exc from None


async def agenerate(
    system_instruction: str,
    *,
    user_prompt: str,
    history: Optional[list[Any]] = None,
    schema: Optional[Type[BaseModel]] = None,
    tools: Optional[list[dict]] = None,
    tool_executor: Optional[dict[str, Any]] = None,
    tool_trace: Optional[list[dict[str, Any]]] = None,
    thinking_budget: Optional[int] = None,
    max_tool_rounds: int = 5,
    provider: Optional[str] = None,
    model: Optional[str] = None,
) -> Any:
    """Call the configured LLM provider (Gemini or Groq) asynchronously."""
    candidates = _resolve_provider_candidates(provider)
    for idx, candidate in enumerate(candidates):
        try:
            if candidate == "gemini":
                return await _agenerate_gemini(
                    system_instruction,
                    user_prompt=user_prompt,
                    history=history,
                    schema=schema,
                    tools=tools,
                    tool_executor=tool_executor,
                    tool_trace=tool_trace,
                    thinking_budget=thinking_budget,
                    max_tool_rounds=max_tool_rounds,
                    model=model,
                )
            return await _agenerate_groq(
                system_instruction,
                user_prompt=user_prompt,
                history=history,
                schema=schema,
                tools=tools,
                tool_executor=tool_executor,
                tool_trace=tool_trace,
                max_tool_rounds=max_tool_rounds,
                model=model,
            )
        except _ProviderCallError as err:
            _mark_key_unavailable(err.provider, err.api_key, err.original_exc)
            if idx + 1 < len(candidates):
                logger.warning(
                    "LLM provider '%s' failed (%s); falling back to '%s'.",
                    err.provider,
                    err.original_exc,
                    candidates[idx + 1],
                )
                continue
            raise err.original_exc from None
