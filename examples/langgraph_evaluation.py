#!/usr/bin/env python3
"""
LangGraph agent evaluation example.

Demonstrates evaluating an agent built with LangGraph by converting
LangChain messages to Ragas format and running agent-specific metrics.

Requirements:
    pip install langchain-core langchain-openai

Usage:
    python examples/langgraph_evaluation.py

Note:
    This example requires an OpenAI API key for the AgentGoalAccuracy metric.
    Set OPENAI_API_KEY in your environment before running.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> None:
    # Import LangChain message types (requires langchain-core)
    try:
        from langchain_core.messages import (
            AIMessage as LCAIMessage,
            HumanMessage as LCHumanMessage,
            ToolMessage as LCToolMessage,
        )
    except ImportError:
        print("This example requires langchain-core. Install with:")
        print("  pip install langchain-core")
        sys.exit(1)

    from ragas.messages import ToolCall

    from src.traces.converters import convert_langgraph_messages
    from src.samples.builder import MultiTurnSampleBuilder, build_evaluation_dataset
    from src.metrics.selector import get_agent_metrics
    from src.evaluation.runner import run_agent_evaluation
    from src.analysis.reporter import AnalysisReporter

    # =========================================================================
    # Step 1: Simulate LangGraph agent output (LangChain message format)
    # =========================================================================
    langgraph_messages = [
        LCHumanMessage(content="Look up the weather in San Francisco"),
        LCAIMessage(
            content="I'll check the weather for you.",
            additional_kwargs={
                "tool_calls": [
                    {
                        "id": "call_abc123",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "San Francisco"}',
                        },
                    }
                ]
            },
        ),
        LCToolMessage(
            content='{"temperature": 65, "condition": "foggy"}',
            tool_call_id="call_abc123",
        ),
        LCAIMessage(
            content="The weather in San Francisco is 65°F and foggy.",
        ),
    ]

    # =========================================================================
    # Step 2: Convert to Ragas format and build samples
    # =========================================================================
    ragas_messages = convert_langgraph_messages(langgraph_messages)

    builder = MultiTurnSampleBuilder()
    sample = (
        builder
        .set_messages(ragas_messages)
        .set_reference("Weather in San Francisco: 65°F, foggy")
        .set_reference_tool_calls([
            ToolCall(name="get_weather", args={"city": "San Francisco"}),
        ])
        .build()
    )

    dataset = build_evaluation_dataset([sample])

    # =========================================================================
    # Step 3: Evaluate with tool call metrics
    # =========================================================================
    metrics = get_agent_metrics(["tool_call_accuracy", "tool_call_f1"])
    result = run_agent_evaluation(dataset, metrics)

    reporter = AnalysisReporter(result)
    reporter.print_summary()
    print("\nPer-sample results:")
    print(reporter.dataframe.to_string(index=False))


if __name__ == "__main__":
    main()
