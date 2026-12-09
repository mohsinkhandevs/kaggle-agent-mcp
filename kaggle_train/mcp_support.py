import asyncio
from collections.abc import Callable
from typing import ParamSpec, TypeVar

from mcp.server.mcpserver.exceptions import ToolError

from .runner import TrainingError


P = ParamSpec("P")
T = TypeVar("T")


async def call_tool(operation: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs) -> T:
    try:
        return await asyncio.to_thread(operation, *args, **kwargs)
    except (TrainingError, OSError) as error:
        raise ToolError(str(error)) from None
