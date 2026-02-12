"""
Builder utilities for constructing MultiTurnSample objects and EvaluationDatasets.

Provides a fluent builder API for creating multi-turn evaluation samples from
agent traces, reference data, and expected outcomes.
"""

import logging
from typing import Any, Dict, List, Optional, Sequence, Union

from ragas.dataset_schema import EvaluationDataset, MultiTurnSample
from ragas.messages import AIMessage, HumanMessage, ToolCall, ToolMessage

logger = logging.getLogger(__name__)


class MultiTurnSampleBuilder:
    """Fluent builder for constructing MultiTurnSample objects.

    Example:
        >>> builder = MultiTurnSampleBuilder()
        >>> sample = (
        ...     builder
        ...     .set_messages(ragas_messages)
        ...     .set_reference("The answer is 4")
        ...     .set_reference_tool_calls([ToolCall(name="add", args={"a": 2, "b": 2})])
        ...     .build()
        ... )
    """

    def __init__(self) -> None:
        self._messages: List[Union[HumanMessage, AIMessage, ToolMessage]] = []
        self._reference: Optional[str] = None
        self._reference_tool_calls: Optional[List[ToolCall]] = None
        self._rubrics: Optional[Dict[str, str]] = None
        self._reference_topics: Optional[List[str]] = None

    def set_messages(
        self, messages: List[Union[HumanMessage, AIMessage, ToolMessage]]
    ) -> "MultiTurnSampleBuilder":
        """Set the conversation message history.

        Args:
            messages: Ordered list of Ragas message objects representing the
                full multi-turn conversation.
        """
        self._messages = messages
        return self

    def set_reference(self, reference: str) -> "MultiTurnSampleBuilder":
        """Set the expected outcome or reference answer.

        Args:
            reference: The expected final outcome of the agent interaction.
        """
        self._reference = reference
        return self

    def set_reference_tool_calls(
        self, tool_calls: List[ToolCall]
    ) -> "MultiTurnSampleBuilder":
        """Set the expected tool call sequence.

        Args:
            tool_calls: List of ToolCall objects representing the expected
                tool invocations in order.
        """
        self._reference_tool_calls = tool_calls
        return self

    def set_rubrics(self, rubrics: Dict[str, str]) -> "MultiTurnSampleBuilder":
        """Set evaluation rubrics for the sample.

        Args:
            rubrics: Mapping of criterion names to descriptions.
        """
        self._rubrics = rubrics
        return self

    def set_reference_topics(
        self, topics: List[str]
    ) -> "MultiTurnSampleBuilder":
        """Set the expected topics the agent should stay within.

        Args:
            topics: List of topic strings that define the expected
                conversation scope.
        """
        self._reference_topics = topics
        return self

    def build(self) -> MultiTurnSample:
        """Construct a validated MultiTurnSample.

        Returns:
            A MultiTurnSample instance with all configured fields.

        Raises:
            ValueError: If no messages have been set.
        """
        if not self._messages:
            raise ValueError("Messages must be set before building a sample.")

        return MultiTurnSample(
            user_input=self._messages,
            reference=self._reference,
            reference_tool_calls=self._reference_tool_calls,
            rubrics=self._rubrics,
            reference_topics=self._reference_topics,
        )

    def reset(self) -> "MultiTurnSampleBuilder":
        """Reset all fields for building a new sample."""
        self._messages = []
        self._reference = None
        self._reference_tool_calls = None
        self._rubrics = None
        self._reference_topics = None
        return self


def build_evaluation_dataset(
    samples: Sequence[MultiTurnSample],
) -> EvaluationDataset:
    """Create an EvaluationDataset from a list of MultiTurnSample objects.

    Args:
        samples: Sequence of pre-built MultiTurnSample instances.

    Returns:
        EvaluationDataset ready to be passed to evaluate().

    Example:
        >>> samples = [sample1, sample2, sample3]
        >>> dataset = build_evaluation_dataset(samples)
        >>> result = evaluate(dataset, metrics=[...])
    """
    sample_dicts = []
    for sample in samples:
        d: Dict[str, Any] = {"user_input": sample.user_input}
        if sample.reference is not None:
            d["reference"] = sample.reference
        if sample.reference_tool_calls is not None:
            d["reference_tool_calls"] = sample.reference_tool_calls
        if sample.rubrics is not None:
            d["rubrics"] = sample.rubrics
        if sample.reference_topics is not None:
            d["reference_topics"] = sample.reference_topics
        sample_dicts.append(d)

    dataset = EvaluationDataset.from_list(sample_dicts)
    logger.info("Built EvaluationDataset with %d multi-turn samples", len(samples))
    return dataset
