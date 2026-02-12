"""Tests for MultiTurnSampleBuilder and dataset building."""

import pytest

from ragas.dataset_schema import EvaluationDataset, MultiTurnSample
from ragas.messages import AIMessage, HumanMessage, ToolCall, ToolMessage

from src.samples.builder import MultiTurnSampleBuilder, build_evaluation_dataset


class TestMultiTurnSampleBuilder:
    def test_basic_build(self) -> None:
        builder = MultiTurnSampleBuilder()
        sample = (
            builder
            .set_messages([HumanMessage(content="Hello")])
            .build()
        )
        assert isinstance(sample, MultiTurnSample)
        assert len(sample.user_input) == 1

    def test_build_with_all_fields(self) -> None:
        builder = MultiTurnSampleBuilder()
        sample = (
            builder
            .set_messages([
                HumanMessage(content="Calculate 2+2"),
                AIMessage(
                    content="Calculating.",
                    tool_calls=[ToolCall(name="add", args={"a": 2, "b": 2})],
                ),
                ToolMessage(content="4"),
            ])
            .set_reference("The answer is 4")
            .set_reference_tool_calls([ToolCall(name="add", args={"a": 2, "b": 2})])
            .set_reference_topics(["math", "arithmetic"])
            .set_rubrics({"correctness": "Answer must be numerically correct"})
            .build()
        )
        assert sample.reference == "The answer is 4"
        assert sample.reference_tool_calls is not None
        assert len(sample.reference_tool_calls) == 1
        assert sample.reference_topics == ["math", "arithmetic"]
        assert "correctness" in sample.rubrics

    def test_build_without_messages_raises(self) -> None:
        builder = MultiTurnSampleBuilder()
        with pytest.raises(ValueError, match="Messages must be set"):
            builder.build()

    def test_reset(self) -> None:
        builder = MultiTurnSampleBuilder()
        builder.set_messages([HumanMessage(content="Hi")]).set_reference("ref")
        builder.reset()
        with pytest.raises(ValueError):
            builder.build()


class TestBuildEvaluationDataset:
    def test_creates_dataset(self) -> None:
        samples = [
            MultiTurnSample(
                user_input=[HumanMessage(content="Hello")],
                reference="Hi",
            ),
        ]
        dataset = build_evaluation_dataset(samples)
        assert isinstance(dataset, EvaluationDataset)
