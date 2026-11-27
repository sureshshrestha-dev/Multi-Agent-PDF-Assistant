from typing import Any, Optional, Type

from pydantic import BaseModel


class AgentNode:
    def __init__(
        self,
        engine,
        name: str,
        instructions: str,
        tools: Optional[list[str]] = None,
        use_thinking: bool = False,
    ):
        self.engine = engine
        self.name = name
        self.instructions = instructions
        self.tools = tools or []
        self.use_thinking = use_thinking

    async def run(
        self,
        user_prompt: str,
        response_model: Optional[Type[BaseModel]] = None,
        extra_context: str = "",
    ) -> Any:
        """Executes the LLM call, optionally passing extra tools/context."""
        system_prompt = self.instructions
        if self.tools:
            system_prompt += f"\n\nYou have access to the following tools: {', '.join(self.tools)}"
        if extra_context:
            system_prompt += f"\n\nContext:\n{extra_context}"

        return await self.engine.call(
            system_instruction=system_prompt,
            user_prompt=user_prompt,
            response_model=response_model,
            use_thinking=self.use_thinking,
        )
