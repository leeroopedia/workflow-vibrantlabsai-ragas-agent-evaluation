"""
Evaluation runner that orchestrates agent evaluation using Ragas.

Wraps the ragas.evaluate() function with agent-specific defaults and
configuration for multi-turn sample evaluation.
"""

import logging
from typing import Any, Dict, List, Optional, Sequence

from ragas import evaluate
from ragas.dataset_schema import EvaluationDataset, EvaluationResult
from ragas.metrics.base import Metric
from ragas.run_config import RunConfig

logger = logging.getLogger(__name__)


def run_agent_evaluation(
    dataset: EvaluationDataset,
    metrics: Sequence[Metric],
    llm: Optional[Any] = None,
    embeddings: Optional[Any] = None,
    run_config: Optional[RunConfig] = None,
    raise_exceptions: bool = False,
    show_progress: bool = True,
    batch_size: Optional[int] = None,
) -> EvaluationResult:
    """Run agent evaluation on a multi-turn dataset with selected metrics.

    This is the main evaluation entry point. It wraps ragas.evaluate() with
    sensible defaults for agent evaluation scenarios.

    Args:
        dataset: EvaluationDataset containing MultiTurnSample instances.
        metrics: List of agent metrics (ToolCallAccuracy, ToolCallF1,
            AgentGoalAccuracy, TopicAdherenceScore, etc.).
        llm: LLM instance for metrics that require it (e.g., AgentGoalAccuracy).
            If None, ragas will auto-create one using the default provider.
        embeddings: Embedding model for metrics that require it.
        run_config: Configuration for timeouts, retries, and concurrency.
            Defaults to RunConfig(timeout=180, max_retries=10, max_workers=16).
        raise_exceptions: Whether to raise exceptions on metric failures
            instead of returning NaN scores.
        show_progress: Whether to show a progress bar during evaluation.
        batch_size: Optional batch size for batched execution.

    Returns:
        EvaluationResult containing per-sample scores for each metric,
        aggregated means, and optional cost tracking.

    Example:
        >>> from src.samples import build_evaluation_dataset
        >>> from src.metrics import get_agent_metrics
        >>> dataset = build_evaluation_dataset(samples)
        >>> metrics = get_agent_metrics(["tool_call_accuracy", "tool_call_f1"])
        >>> result = run_agent_evaluation(dataset, metrics)
        >>> print(result)  # Shows aggregated scores
        >>> df = result.to_pandas()  # Per-sample breakdown
    """
    if run_config is None:
        run_config = RunConfig(
            timeout=180,
            max_retries=10,
            max_workers=16,
        )

    metric_names = [m.name for m in metrics]
    logger.info(
        "Starting agent evaluation with %d samples and metrics: %s",
        len(dataset),
        metric_names,
    )

    result = evaluate(
        dataset=dataset,
        metrics=list(metrics),
        llm=llm,
        embeddings=embeddings,
        run_config=run_config,
        raise_exceptions=raise_exceptions,
        show_progress=show_progress,
        batch_size=batch_size,
    )

    logger.info("Evaluation complete. Results: %s", result)
    return result
