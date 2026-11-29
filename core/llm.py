"""Thin wrapper around Gemini that supports structured output AND function calling."""

from __future__ import annotations

import asyncio
import inspect
import json
import os
from typing import Any, Optional, Type

from dotenv import load_dotenv
from google import genai as google_genai
from google.genai import types as genai_types
from pydantic import BaseModel

load_dotenv()

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")


def _build_tool_declarations(tool_schemas: list[dict]) -> list[genai_types.Tool]:
    """Convert our plain-dict schemas into Gemini Tool objects."""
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


def _resolve_tool(
    tool_executor: dict[str, Any], fc: Any
) -> tuple[Any, dict[str, Any]]:
    """Look up a tool callable by name and extract its keyword arguments."""
    fn = tool_executor.get(fc.name)
    if fn is None:
        raise ValueError(f"Model called unknown tool: {fc.name}")
    return fn, dict(getattr(fc, "args", None) or {})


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


def _prepare_request(
    system_instruction: str,
    user_prompt: str,
    *,
    history: Optional[list[Any]] = None,
    schema: Optional[Type[BaseModel]] = None,
    tools: Optional[list[dict]] = None,
    thinking_budget: Optional[int] = None,
) -> tuple[google_genai.Client, list[genai_types.Content], genai_types.GenerateContentConfig]:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    client = google_genai.Client(api_key=api_key)

    config_kwargs: dict[str, Any] = {
        "system_instruction": system_instruction,
        "temperature": 0.1,
    }

    if thinking_budget:
        config_kwargs["thinking_config"] = genai_types.ThinkingConfig(
            thinking_budget=thinking_budget
        )
        config_kwargs["temperature"] = 0.7

    if tools:
        config_kwargs["tools"] = _build_tool_declarations(tools)

    if schema and not tools:
        schema_json = json.dumps(schema.model_json_schema())
        config_kwargs["system_instruction"] += (
            f"\n\nOutput must be valid JSON matching this schema: {schema_json}. "
            "Return ONLY the JSON object."
        )

    config = genai_types.GenerateContentConfig(**config_kwargs)
    contents = _to_contents(history, user_prompt)
    return client, contents, config


def _parse_response(response: Any, schema: Optional[Type[BaseModel]]) -> Any:
    raw_text = (getattr(response, "text", None) or "").strip()
    if raw_text.startswith("```"):
        raw_text = (
            raw_text.removeprefix("```json")
            .removeprefix("```")
            .removesuffix("```")
            .strip()
        )
    if schema:
        try:
            return schema.model_validate_json(raw_text)
        except Exception as e:
            raise ValueError(f"{schema.__name__} parsing failed: {e}\nRaw: {raw_text}")
    return raw_text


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
) -> Any:
    """Call Gemini synchronously."""
    client, contents, config = _prepare_request(
        system_instruction,
        user_prompt,
        history=history,
        schema=schema,
        tools=tools,
        thinking_budget=thinking_budget,
    )

    for round_idx in range(max_tool_rounds + 1):
        response = client.models.generate_content(
            model=MODEL, contents=contents, config=config
        )
        calls = _extract_function_calls(response)
        if calls and tool_executor and round_idx < max_tool_rounds:
            results = []
            for fc in calls:
                fn, args = _resolve_tool(tool_executor, fc)
                try:
                    res = fn(**args)
                except Exception as exc:
                    if tool_trace is not None:
                        tool_trace.append({"tool": fc.name, "args": args, "error": str(exc)})
                    raise
                if tool_trace is not None:
                    tool_trace.append({"tool": fc.name, "args": args, "result": res})
                results.append((fc.name, res))
            contents.append(response.candidates[0].content)
            contents.append(_build_tool_response_content(results))
            continue
        break

    return _parse_response(response, schema)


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
) -> Any:
    """Call Gemini asynchronously."""
    client, contents, config = _prepare_request(
        system_instruction,
        user_prompt,
        history=history,
        schema=schema,
        tools=tools,
        thinking_budget=thinking_budget,
    )

    for round_idx in range(max_tool_rounds + 1):
        response = await client.aio.models.generate_content(
            model=MODEL, contents=contents, config=config
        )
        calls = _extract_function_calls(response)
        if calls and tool_executor and round_idx < max_tool_rounds:
            results = []
            for fc in calls:
                fn, args = _resolve_tool(tool_executor, fc)
                try:
                    if inspect.iscoroutinefunction(fn):
                        res = await fn(**args)
                    else:
                        res = await asyncio.to_thread(fn, **args)
                except Exception as exc:
                    if tool_trace is not None:
                        tool_trace.append({"tool": fc.name, "args": args, "error": str(exc)})
                    raise
                if tool_trace is not None:
                    tool_trace.append({"tool": fc.name, "args": args, "result": res})
                results.append((fc.name, res))
            contents.append(response.candidates[0].content)
            contents.append(_build_tool_response_content(results))
            continue
        break

    return _parse_response(response, schema)
