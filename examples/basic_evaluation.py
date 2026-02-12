#!/usr/bin/env python3
"""
Basic agent evaluation example.

Demonstrates building multi-turn samples manually and running tool call
evaluation without requiring an LLM judge.

Usage:
    python examples/basic_evaluation.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ragas.messages import AIMessage, HumanMessage, ToolCall, ToolMessage

from src.samples.builder import MultiTurnSampleBuilder, build_evaluation_dataset
from src.metrics.selector import get_agent_metrics
from src.evaluation.runner import run_agent_evaluation
from src.analysis.reporter import AnalysisReporter


def main() -> None:
    # =========================================================================
    # Step 1: Build multi-turn samples from agent conversation traces
    # =========================================================================
    builder = MultiTurnSampleBuilder()

    # Sample 1: Agent correctly uses the "add" tool
    sample1 = (
        builder.reset()
        .set_messages([
            HumanMessage(content="What is 15 + 27?"),
            AIMessage(
                content="I'll calculate that.",
                tool_calls=[ToolCall(name="add", args={"a": 15, "b": 27})],
            ),
            ToolMessage(content="42"),
            AIMessage(content="15 + 27 = 42"),
        ])
        .set_reference("The answer is 42")
        .set_reference_tool_calls([
            ToolCall(name="add", args={"a": 15, "b": 27}),
        ])
        .build()
    )

    # Sample 2: Agent uses correct tools in a multi-step calculation
    sample2 = (
        builder.reset()
        .set_messages([
            HumanMessage(content="What is (10 * 3) - 5?"),
            AIMessage(
                content="Let me break this down.",
                tool_calls=[ToolCall(name="multiply", args={"a": 10, "b": 3})],
            ),
            ToolMessage(content="30"),
            AIMessage(
                content="Now subtracting 5.",
                tool_calls=[ToolCall(name="subtract", args={"a": 30, "b": 5})],
            ),
            ToolMessage(content="25"),
            AIMessage(content="(10 * 3) - 5 = 25"),
        ])
        .set_reference("The answer is 25")
        .set_reference_tool_calls([
            ToolCall(name="multiply", args={"a": 10, "b": 3}),
            ToolCall(name="subtract", args={"a": 30, "b": 5}),
        ])
        .build()
    )

    # Sample 3: Agent uses wrong tool (should fail evaluation)
    sample3 = (
        builder.reset()
        .set_messages([
            HumanMessage(content="What is 50 / 2?"),
            AIMessage(
                content="Let me subtract that.",
                tool_calls=[ToolCall(name="subtract", args={"a": 50, "b": 2})],
            ),
            ToolMessage(content="48"),
            AIMessage(content="50 / 2 = 48"),
        ])
        .set_reference("The answer is 25")
        .set_reference_tool_calls([
            ToolCall(name="divide", args={"a": 50, "b": 2}),
        ])
        .build()
    )

    # =========================================================================
    # Step 2: Build evaluation dataset
    # =========================================================================
    dataset = build_evaluation_dataset([sample1, sample2, sample3])
    print(f"Created dataset with {len(dataset)} samples")

    # =========================================================================
    # Step 3: Select metrics (tool-call metrics don't require an LLM)
    # =========================================================================
    metrics = get_agent_metrics(["tool_call_accuracy", "tool_call_f1"])
    print(f"Selected metrics: {[m.name for m in metrics]}")

    # =========================================================================
    # Step 4: Run evaluation
    # =========================================================================
    result = run_agent_evaluation(dataset, metrics)

    # =========================================================================
    # Step 5: Analyze results
    # =========================================================================
    reporter = AnalysisReporter(result)
    reporter.print_summary()

    # Show per-sample results
    df = reporter.dataframe
    print("\nPer-sample scores:")
    print(df.to_string(index=False))

    # Show failures
    failures = reporter.get_failures("tool_call_accuracy", threshold=0.5)
    if len(failures) > 0:
        print(f"\nFound {len(failures)} samples with tool_call_accuracy < 0.5")


if __name__ == "__main__":
    main()
