"""
Framework-specific trace converters for LangGraph, OpenAI Swarm, and Amazon Bedrock.

Each converter transforms framework-native message formats into Ragas message objects
(HumanMessage, AIMessage, ToolMessage) used by the evaluation pipeline.
"""

import json
import logging
from typing import Any, Dict, List, Optional, Union

from ragas.messages import AIMessage, HumanMessage, ToolCall, ToolMessage

logger = logging.getLogger(__name__)


def convert_langgraph_messages(
    messages: List[Any],
    include_metadata: bool = False,
) -> List[Union[HumanMessage, AIMessage, ToolMessage]]:
    """Convert LangChain/LangGraph messages to Ragas message format.

    Args:
        messages: List of LangChain message objects (HumanMessage, AIMessage,
            SystemMessage, ToolMessage).
        include_metadata: Whether to include message metadata in converted messages.

    Returns:
        List of Ragas message objects suitable for MultiTurnSample.

    Example:
        >>> from langchain_core.messages import HumanMessage as LCHuman
        >>> lc_messages = [LCHuman(content="What is 2+2?")]
        >>> ragas_msgs = convert_langgraph_messages(lc_messages)
        >>> assert ragas_msgs[0].content == "What is 2+2?"
    """
    from ragas.integrations.langgraph import convert_to_ragas_messages

    return convert_to_ragas_messages(messages, metadata=include_metadata)


def convert_swarm_messages(
    messages: List[Dict[str, Any]],
) -> List[Union[HumanMessage, AIMessage, ToolMessage]]:
    """Convert OpenAI Swarm message dicts to Ragas message format.

    Args:
        messages: List of dicts with keys 'role', 'content', and optionally
            'tool_calls' (for assistant messages).

    Returns:
        List of Ragas message objects.

    Example:
        >>> msgs = [
        ...     {"role": "user", "content": "Hello"},
        ...     {"role": "assistant", "content": "Hi there!", "tool_calls": []},
        ... ]
        >>> ragas_msgs = convert_swarm_messages(msgs)
    """
    from ragas.integrations.swarm import convert_to_ragas_messages

    return convert_to_ragas_messages(messages)


def convert_bedrock_traces(
    traces: List[Dict[str, Any]],
) -> List[Union[HumanMessage, AIMessage, ToolMessage]]:
    """Convert Amazon Bedrock agent traces to Ragas message format.

    Args:
        traces: List of Bedrock orchestration trace dicts from agent invocation.

    Returns:
        List of Ragas message objects.

    Example:
        >>> bedrock_traces = [{"orchestrationTrace": {...}}]
        >>> ragas_msgs = convert_bedrock_traces(bedrock_traces)
    """
    from ragas.integrations.amazon_bedrock import convert_to_ragas_messages

    return convert_to_ragas_messages(traces)


def convert_raw_messages(
    messages: List[Dict[str, Any]],
) -> List[Union[HumanMessage, AIMessage, ToolMessage]]:
    """Convert generic message dicts to Ragas message format.

    Use this when agent traces are already in a simple dict format with 'role'
    and 'content' keys rather than a specific framework format.

    Args:
        messages: List of dicts with 'role' ('user', 'assistant', 'tool'),
            'content' (str), and optionally 'tool_calls' (list of dicts with
            'name' and 'arguments' keys).

    Returns:
        List of Ragas message objects.

    Raises:
        ValueError: If an unknown role is encountered.
    """
    ragas_messages: List[Union[HumanMessage, AIMessage, ToolMessage]] = []

    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")

        if role == "user":
            ragas_messages.append(HumanMessage(content=content))

        elif role == "assistant":
            tool_calls = None
            raw_tool_calls = msg.get("tool_calls")
            if raw_tool_calls:
                tool_calls = []
                for tc in raw_tool_calls:
                    args = tc.get("arguments", tc.get("args", {}))
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except json.JSONDecodeError:
                            args = {"raw": args}
                    tool_calls.append(ToolCall(name=tc["name"], args=args))
            ragas_messages.append(AIMessage(content=content, tool_calls=tool_calls))

        elif role == "tool":
            ragas_messages.append(ToolMessage(content=content))

        else:
            logger.warning("Skipping message with unknown role: %s", role)

    return ragas_messages
