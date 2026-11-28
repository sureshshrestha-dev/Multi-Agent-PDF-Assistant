"""Thin wrapper around Gemini that supports structured output AND function calling."""

from __future__ import annotations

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
    func_decls = []
    for s in tool_schemas:
        func_decls.append(
            genai_types.FunctionDeclaration(
                name=s["name"],
                description=s["description"],
                parameters=s["parameters"],
            )
        )
    return [genai_types.Tool(function_declarations=func_decls)]


def generate(
    system_instruction: str,
    user_prompt: str,
    *,
    schema: Optional[Type[BaseModel]] = None,
    tools: Optional[list[dict]] = None,
    tool_executor: Optional[dict[str, Any]] = None,
    thinking_budget: Optional[int] = None,
    max_tool_rounds: int = 5,
) -> Any:
    """
    Call Gemini synchronously.

    Args:
        system_instruction: System prompt.
        user_prompt: User message.
        schema: If set, parse the final text reply into this Pydantic model.
        tools: List of tool-schema dicts to enable function calling.
        tool_executor: Map of tool_name → callable. The callable receives
                       the args dict the model returns and must return a
                       JSON-serialisable result.
        thinking_budget: Enable thinking mode with this token budget.
        max_tool_rounds: Safety cap on tool-call loops.

    Returns:
        A Pydantic model instance (if schema), or the raw text string.
    """
    client = google_genai.Client(
        api_key=os.environ.get("GEMINI_API_KEY"),
    )

    # ---- config ----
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
        # Structured output via prompt injection (no tools mode)
        schema_json = json.dumps(schema.model_json_schema())
        config_kwargs["system_instruction"] += (
            f"\n\nOutput must be valid JSON matching this schema: {schema_json}. "
            "Return ONLY the JSON object."
        )

    config = genai_types.GenerateContentConfig(**config_kwargs)

    # ---- initial request ----
    contents = [genai_types.Content(role="user", parts=[genai_types.Part.from_text(user_prompt)])]

    for _ in range(max_tool_rounds + 1):
        response = client.models.generate_content(
            model=MODEL, contents=contents, config=config,
        )

        # Check if model wants to call a tool
        part = response.candidates[0].content.parts[0]
        if part.function_call and tool_executor:
            fc = part.function_call
            fn = tool_executor.get(fc.name)
            if fn is None:
                raise ValueError(f"Model called unknown tool: {fc.name}")

            # Execute the tool
            result = fn(**dict(fc.args))

            # Append model's function_call + our function_response to the conversation
            contents.append(response.candidates[0].content)
            contents.append(
                genai_types.Content(
                    role="user",
                    parts=[
                        genai_types.Part.from_function_response(
                            name=fc.name,
                            response={"result": result},
                        )
                    ],
                )
            )
            continue  # let the model process the tool result

        # No function call → final text answer
        break

    raw_text = response.text.strip().replace("```json", "").replace("```", "").strip()

    if schema:
        try:
            return schema.model_validate_json(raw_text)
        except Exception as e:
            raise ValueError(f"{schema.__name__} parsing failed: {e}\nRaw: {raw_text}")

    return raw_text

