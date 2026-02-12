"""
Metric selection and configuration for agent evaluation.

Provides helper functions to select and configure agent-specific metrics
(ToolCallAccuracy, ToolCallF1, AgentGoalAccuracy, TopicAdherenceScore)
based on evaluation requirements.
"""

import logging
from typing import Any, Dict, List, Literal, Optional, Sequence

from ragas.metrics import (
    AgentGoalAccuracyWithReference,
    AgentGoalAccuracyWithoutReference,
    ToolCallAccuracy,
)
from ragas.metrics._tool_call_f1 import ToolCallF1
from ragas.metrics._topic_adherence import TopicAdherenceScore
from ragas.metrics.base import Metric

logger = logging.getLogger(__name__)

# Registry of available agent metrics with their descriptions
AGENT_METRICS_REGISTRY: Dict[str, Dict[str, Any]] = {
    "tool_call_accuracy": {
        "class": ToolCallAccuracy,
        "description": "Measures whether the agent called the right tools with correct "
        "arguments in the right order using sequence alignment.",
        "requires": ["user_input", "reference_tool_calls"],
        "requires_llm": False,
    },
    "tool_call_f1": {
        "class": ToolCallF1,
        "description": "Computes F1 between expected and actual tool call sets "
        "(order-independent).",
        "requires": ["user_input", "reference_tool_calls"],
        "requires_llm": False,
    },
    "agent_goal_accuracy_with_reference": {
        "class": AgentGoalAccuracyWithReference,
        "description": "Uses an LLM judge to assess whether the agent achieved its "
        "intended goal, comparing against a provided reference.",
        "requires": ["user_input", "reference"],
        "requires_llm": True,
    },
    "agent_goal_accuracy_without_reference": {
        "class": AgentGoalAccuracyWithoutReference,
        "description": "Uses an LLM judge to infer the agent's goal from the "
        "conversation and assess completion.",
        "requires": ["user_input"],
        "requires_llm": True,
    },
    "topic_adherence": {
        "class": TopicAdherenceScore,
        "description": "Measures whether the agent stayed within defined topic "
        "boundaries during the conversation.",
        "requires": ["user_input", "reference_topics"],
        "requires_llm": True,
    },
}


def get_agent_metrics(
    metric_names: Sequence[str],
    tool_call_strict_order: bool = True,
    topic_adherence_mode: Literal["precision", "recall", "f1"] = "f1",
) -> List[Metric]:
    """Select and configure agent metrics by name.

    Args:
        metric_names: Names of metrics to include. Valid names:
            'tool_call_accuracy', 'tool_call_f1',
            'agent_goal_accuracy_with_reference',
            'agent_goal_accuracy_without_reference', 'topic_adherence'.
        tool_call_strict_order: For ToolCallAccuracy, whether tool call
            order must match exactly.
        topic_adherence_mode: Scoring mode for TopicAdherenceScore.

    Returns:
        List of configured Metric instances.

    Raises:
        ValueError: If an unknown metric name is provided.

    Example:
        >>> metrics = get_agent_metrics(["tool_call_accuracy", "tool_call_f1"])
        >>> result = evaluate(dataset, metrics=metrics)
    """
    metrics: List[Metric] = []

    for name in metric_names:
        if name not in AGENT_METRICS_REGISTRY:
            available = ", ".join(sorted(AGENT_METRICS_REGISTRY.keys()))
            raise ValueError(
                f"Unknown agent metric '{name}'. Available: {available}"
            )

        entry = AGENT_METRICS_REGISTRY[name]
        metric_cls = entry["class"]

        if name == "tool_call_accuracy":
            metric = metric_cls(strict_order=tool_call_strict_order)
        elif name == "topic_adherence":
            metric = metric_cls(mode=topic_adherence_mode)
        else:
            metric = metric_cls()

        metrics.append(metric)
        logger.info("Selected metric: %s", name)

    return metrics


def get_default_agent_metrics(
    has_reference: bool = True,
    has_reference_tool_calls: bool = True,
    has_reference_topics: bool = False,
) -> List[Metric]:
    """Get a recommended set of agent metrics based on available reference data.

    Automatically selects appropriate metrics based on what reference data
    is provided in the evaluation dataset.

    Args:
        has_reference: Whether samples have a 'reference' field (expected outcome).
        has_reference_tool_calls: Whether samples have 'reference_tool_calls'.
        has_reference_topics: Whether samples have 'reference_topics'.

    Returns:
        List of configured Metric instances matching the available data.

    Example:
        >>> metrics = get_default_agent_metrics(
        ...     has_reference=True,
        ...     has_reference_tool_calls=True,
        ... )
    """
    names: List[str] = []

    if has_reference_tool_calls:
        names.extend(["tool_call_accuracy", "tool_call_f1"])

    if has_reference:
        names.append("agent_goal_accuracy_with_reference")
    else:
        names.append("agent_goal_accuracy_without_reference")

    if has_reference_topics:
        names.append("topic_adherence")

    logger.info("Auto-selected metrics: %s", names)
    return get_agent_metrics(names)
