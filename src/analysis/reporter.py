"""
Analysis and reporting utilities for agent evaluation results.

Provides structured analysis of EvaluationResult including per-metric
summaries, failure pattern identification, and comparison across runs.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from ragas.dataset_schema import EvaluationResult

logger = logging.getLogger(__name__)


class AnalysisReporter:
    """Analyze and report on agent evaluation results.

    Provides methods for extracting insights from EvaluationResult objects,
    including summary statistics, failure analysis, and metric-level breakdowns.

    Args:
        result: EvaluationResult from run_agent_evaluation().

    Example:
        >>> reporter = AnalysisReporter(result)
        >>> summary = reporter.summary()
        >>> failures = reporter.get_failures("tool_call_accuracy", threshold=0.5)
    """

    def __init__(self, result: EvaluationResult) -> None:
        self.result = result
        self._df: Optional[pd.DataFrame] = None

    @property
    def dataframe(self) -> pd.DataFrame:
        """Get the evaluation results as a DataFrame (cached)."""
        if self._df is None:
            self._df = self.result.to_pandas()
        return self._df

    def summary(self) -> Dict[str, Dict[str, float]]:
        """Get summary statistics for each metric.

        Returns:
            Dict mapping metric names to stats (mean, median, std, min, max).

        Example:
            >>> summary = reporter.summary()
            >>> print(summary["tool_call_accuracy"]["mean"])
            0.85
        """
        df = self.dataframe
        metric_columns = self._get_metric_columns()
        summary: Dict[str, Dict[str, float]] = {}

        for col in metric_columns:
            values = df[col].dropna()
            if len(values) == 0:
                summary[col] = {
                    "mean": float("nan"),
                    "median": float("nan"),
                    "std": float("nan"),
                    "min": float("nan"),
                    "max": float("nan"),
                    "count": 0,
                }
            else:
                summary[col] = {
                    "mean": float(np.mean(values)),
                    "median": float(np.median(values)),
                    "std": float(np.std(values)),
                    "min": float(np.min(values)),
                    "max": float(np.max(values)),
                    "count": len(values),
                }

        return summary

    def get_failures(
        self,
        metric_name: str,
        threshold: float = 0.5,
    ) -> pd.DataFrame:
        """Get samples that scored below a threshold for a given metric.

        Args:
            metric_name: Name of the metric column.
            threshold: Score threshold below which samples are considered failures.

        Returns:
            DataFrame of failing samples with all columns.
        """
        df = self.dataframe
        if metric_name not in df.columns:
            raise ValueError(
                f"Metric '{metric_name}' not found. "
                f"Available: {self._get_metric_columns()}"
            )
        return df[df[metric_name] < threshold]

    def get_perfect_scores(self, metric_name: str) -> pd.DataFrame:
        """Get samples that scored perfectly (1.0) for a given metric.

        Args:
            metric_name: Name of the metric column.

        Returns:
            DataFrame of perfect-scoring samples.
        """
        df = self.dataframe
        if metric_name not in df.columns:
            raise ValueError(f"Metric '{metric_name}' not found.")
        return df[df[metric_name] >= 1.0]

    def metric_correlation(self) -> pd.DataFrame:
        """Compute correlation matrix between all metric scores.

        Returns:
            Correlation matrix as a DataFrame.
        """
        metric_cols = self._get_metric_columns()
        return self.dataframe[metric_cols].corr()

    def print_summary(self) -> None:
        """Print a formatted summary of evaluation results to the console."""
        summary = self.summary()

        print("\n" + "=" * 60)
        print("  Agent Evaluation Results")
        print("=" * 60)

        for metric_name, stats in summary.items():
            print(f"\n  {metric_name}:")
            print(f"    Mean:   {stats['mean']:.4f}")
            print(f"    Median: {stats['median']:.4f}")
            print(f"    Std:    {stats['std']:.4f}")
            print(f"    Min:    {stats['min']:.4f}")
            print(f"    Max:    {stats['max']:.4f}")
            print(f"    Count:  {int(stats['count'])}")

        print("\n" + "=" * 60)

    def _get_metric_columns(self) -> List[str]:
        """Identify metric score columns in the DataFrame."""
        df = self.dataframe
        non_metric_cols = {"user_input", "reference", "reference_tool_calls",
                          "rubrics", "reference_topics"}
        return [
            col for col in df.columns
            if col not in non_metric_cols and df[col].dtype in ["float64", "float32", "int64"]
        ]
