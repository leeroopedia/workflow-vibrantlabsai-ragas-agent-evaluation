"""Tests for trace converters."""

import pytest

from ragas.messages import AIMessage, HumanMessage, ToolCall, ToolMessage

from src.traces.converters import convert_raw_messages


class TestConvertRawMessages:
    def test_basic_user_message(self) -> None:
        messages = [{"role": "user", "content": "Hello"}]
        result = convert_raw_messages(messages)
        assert len(result) == 1
        assert isinstance(result[0], HumanMessage)
        assert result[0].content == "Hello"

    def test_assistant_message_without_tools(self) -> None:
        messages = [{"role": "assistant", "content": "Hi there!"}]
        result = convert_raw_messages(messages)
        assert len(result) == 1
        assert isinstance(result[0], AIMessage)
        assert result[0].content == "Hi there!"
        assert result[0].tool_calls is None

    def test_assistant_message_with_tool_calls(self) -> None:
        messages = [
            {
                "role": "assistant",
                "content": "Let me calculate.",
                "tool_calls": [
                    {"name": "add", "args": {"a": 1, "b": 2}},
                ],
            }
        ]
        result = convert_raw_messages(messages)
        assert len(result) == 1
        ai_msg = result[0]
        assert isinstance(ai_msg, AIMessage)
        assert ai_msg.tool_calls is not None
        assert len(ai_msg.tool_calls) == 1
        assert ai_msg.tool_calls[0].name == "add"
        assert ai_msg.tool_calls[0].args == {"a": 1, "b": 2}

    def test_tool_message(self) -> None:
        messages = [{"role": "tool", "content": "42"}]
        result = convert_raw_messages(messages)
        assert len(result) == 1
        assert isinstance(result[0], ToolMessage)
        assert result[0].content == "42"

    def test_full_conversation(self) -> None:
        messages = [
            {"role": "user", "content": "What is 2+2?"},
            {
                "role": "assistant",
                "content": "Calculating.",
                "tool_calls": [{"name": "add", "args": {"a": 2, "b": 2}}],
            },
            {"role": "tool", "content": "4"},
            {"role": "assistant", "content": "2 + 2 = 4"},
        ]
        result = convert_raw_messages(messages)
        assert len(result) == 4
        assert isinstance(result[0], HumanMessage)
        assert isinstance(result[1], AIMessage)
        assert isinstance(result[2], ToolMessage)
        assert isinstance(result[3], AIMessage)

    def test_string_arguments_are_parsed(self) -> None:
        messages = [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"name": "search", "arguments": '{"query": "hello"}'},
                ],
            }
        ]
        result = convert_raw_messages(messages)
        ai_msg = result[0]
        assert isinstance(ai_msg, AIMessage)
        assert ai_msg.tool_calls[0].args == {"query": "hello"}

    def test_unknown_role_skipped(self) -> None:
        messages = [
            {"role": "system", "content": "You are a bot."},
            {"role": "user", "content": "Hi"},
        ]
        result = convert_raw_messages(messages)
        assert len(result) == 1
        assert isinstance(result[0], HumanMessage)
