"""Tests for metric selection utilities."""

import pytest

from src.metrics.selector import (
    AGENT_METRICS_REGISTRY,
    get_agent_metrics,
    get_default_agent_metrics,
)


class TestGetAgentMetrics:
    def test_single_metric(self) -> None:
        metrics = get_agent_metrics(["tool_call_accuracy"])
        assert len(metrics) == 1
        assert metrics[0].name == "tool_call_accuracy"

    def test_multiple_metrics(self) -> None:
        metrics = get_agent_metrics(["tool_call_accuracy", "tool_call_f1"])
        assert len(metrics) == 2
        names = {m.name for m in metrics}
        assert "tool_call_accuracy" in names
        assert "tool_call_f1" in names

    def test_unknown_metric_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown agent metric"):
            get_agent_metrics(["nonexistent_metric"])

    def test_all_registry_metrics_instantiate(self) -> None:
        for name in AGENT_METRICS_REGISTRY:
            metrics = get_agent_metrics([name])
            assert len(metrics) == 1


class TestGetDefaultAgentMetrics:
    def test_with_tool_calls_and_reference(self) -> None:
        metrics = get_default_agent_metrics(
            has_reference=True,
            has_reference_tool_calls=True,
        )
        names = {m.name for m in metrics}
        assert "tool_call_accuracy" in names
        assert "tool_call_f1" in names
        assert "agent_goal_accuracy" in names

    def test_without_reference(self) -> None:
        metrics = get_default_agent_metrics(
            has_reference=False,
            has_reference_tool_calls=False,
        )
        names = {m.name for m in metrics}
        assert "agent_goal_accuracy" in names

    def test_with_topics(self) -> None:
        metrics = get_default_agent_metrics(
            has_reference=True,
            has_reference_tool_calls=False,
            has_reference_topics=True,
        )
        names = {m.name for m in metrics}
        assert "topic_adherence_score" in names
