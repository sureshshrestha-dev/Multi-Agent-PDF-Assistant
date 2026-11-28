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

MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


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


def _prepare_request(
    system_instruction: str,
    user_prompt: str,
    *,
    schema: Optional[Type[BaseModel]] = None,
    tools: Optional[list[dict]] = None,
    thinking_budget: Optional[int] = None,
) -> tuple[google_genai.Client, list[genai_types.Content], genai_types.GenerateContentConfig]:
    client = google_genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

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
    contents = [
        genai_types.Content(
            role="user", parts=[genai_types.Part.from_text(text=user_prompt)]
        )
    ]
    return client, contents, config


def _parse_response(response: Any, schema: Optional[Type[BaseModel]]) -> Any:
    raw_text = response.text.strip().replace("```json", "").replace("```", "").strip()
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
    schema: Optional[Type[BaseModel]] = None,
    tools: Optional[list[dict]] = None,
    tool_executor: Optional[dict[str, Any]] = None,
    thinking_budget: Optional[int] = None,
    max_tool_rounds: int = 5,
) -> Any:
    """Call Gemini synchronously."""
    client, contents, config = _prepare_request(
        system_instruction,
        user_prompt,
        schema=schema,
        tools=tools,
        thinking_budget=thinking_budget,
    )

    for _ in range(max_tool_rounds + 1):
        response = client.models.generate_content(
            model=MODEL, contents=contents, config=config
        )
        part = response.candidates[0].content.parts[0]
        if part.function_call and tool_executor:
            fc = part.function_call
            fn = tool_executor.get(fc.name)
            if fn is None:
                raise ValueError(f"Model called unknown tool: {fc.name}")
            result = fn(**dict(fc.args))
            contents.append(response.candidates[0].content)
            contents.append(
                genai_types.Content(
                    role="user",
                    parts=[
                        genai_types.Part.from_function_response(
                            name=fc.name, response={"result": result}
                        )
                    ],
                )
            )
            continue
        break

    return _parse_response(response, schema)


async def agenerate(
    system_instruction: str,
    *,
    user_prompt: str,
    schema: Optional[Type[BaseModel]] = None,
    tools: Optional[list[dict]] = None,
    tool_executor: Optional[dict[str, Any]] = None,
    thinking_budget: Optional[int] = None,
    max_tool_rounds: int = 5,
) -> Any:
    """Call Gemini asynchronously."""
    client, contents, config = _prepare_request(
        system_instruction,
        user_prompt,
        schema=schema,
        tools=tools,
        thinking_budget=thinking_budget,
    )

    for _ in range(max_tool_rounds + 1):
        response = await client.aio.models.generate_content(
            model=MODEL, contents=contents, config=config
        )
        part = response.candidates[0].content.parts[0]
        if part.function_call and tool_executor:
            fc = part.function_call
            fn = tool_executor.get(fc.name)
            if fn is None:
                raise ValueError(f"Model called unknown tool: {fc.name}")
            if inspect.iscoroutinefunction(fn):
                result = await fn(**dict(fc.args))
            else:
                result = await asyncio.to_thread(fn, **dict(fc.args))
            contents.append(response.candidates[0].content)
            contents.append(
                genai_types.Content(
                    role="user",
                    parts=[
                        genai_types.Part.from_function_response(
                            name=fc.name, response={"result": result}
                        )
                    ],
                )
            )
            continue
        break

    return _parse_response(response, schema)
