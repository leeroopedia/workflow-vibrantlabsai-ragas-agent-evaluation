#!/usr/bin/env python3
"""
Run agent evaluation using Ragas agent-specific metrics.

Usage:
    python scripts/evaluate_agent.py --config config/default.yaml
    python scripts/evaluate_agent.py --samples data/traces.json --metrics tool_call_accuracy tool_call_f1
    python scripts/evaluate_agent.py --help

This script orchestrates the full agent evaluation pipeline:
  1. Load agent traces from a JSON file
  2. Convert traces to Ragas MultiTurnSample format
  3. Select and configure agent metrics
  4. Run evaluation
  5. Print results and optionally save to CSV
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.traces.converters import convert_raw_messages
from src.samples.builder import MultiTurnSampleBuilder, build_evaluation_dataset
from src.metrics.selector import get_agent_metrics, get_default_agent_metrics
from src.evaluation.runner import run_agent_evaluation
from src.analysis.reporter import AnalysisReporter
from ragas.messages import ToolCall
from ragas.run_config import RunConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict[str, Any]:
    """Load evaluation configuration from YAML file."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def load_samples(samples_path: str, framework: str = "raw") -> List[Dict[str, Any]]:
    """Load agent trace samples from a JSON file.

    Expected JSON format:
    [
        {
            "messages": [
                {"role": "user", "content": "..."},
                {"role": "assistant", "content": "...", "tool_calls": [...]},
                {"role": "tool", "content": "..."},
                ...
            ],
            "reference": "expected outcome text",
            "reference_tool_calls": [
                {"name": "tool_name", "args": {"key": "value"}}
            ],
            "reference_topics": ["topic1", "topic2"]
        }
    ]
    """
    with open(samples_path) as f:
        return json.load(f)


def build_samples(
    raw_samples: List[Dict[str, Any]],
    framework: str = "raw",
) -> List[Any]:
    """Convert raw sample dicts to MultiTurnSample objects."""
    from src.traces.converters import (
        convert_langgraph_messages,
        convert_swarm_messages,
        convert_bedrock_traces,
        convert_raw_messages,
    )

    converter_map = {
        "raw": convert_raw_messages,
        "langgraph": convert_langgraph_messages,
        "swarm": convert_swarm_messages,
        "bedrock": convert_bedrock_traces,
    }

    converter = converter_map.get(framework)
    if converter is None:
        raise ValueError(
            f"Unknown framework '{framework}'. "
            f"Available: {', '.join(converter_map.keys())}"
        )

    samples = []
    builder = MultiTurnSampleBuilder()

    for raw in raw_samples:
        messages = converter(raw["messages"])
        builder.reset().set_messages(messages)

        if "reference" in raw:
            builder.set_reference(raw["reference"])

        if "reference_tool_calls" in raw:
            tool_calls = [
                ToolCall(name=tc["name"], args=tc.get("args", {}))
                for tc in raw["reference_tool_calls"]
            ]
            builder.set_reference_tool_calls(tool_calls)

        if "reference_topics" in raw:
            builder.set_reference_topics(raw["reference_topics"])

        if "rubrics" in raw:
            builder.set_rubrics(raw["rubrics"])

        samples.append(builder.build())

    return samples


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--samples",
        type=str,
        default=None,
        help="Path to JSON file containing agent trace samples.",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        type=str,
        default=None,
        help="Metric names to evaluate (e.g., tool_call_accuracy tool_call_f1).",
    )
    parser.add_argument(
        "--framework",
        type=str,
        choices=["raw", "langgraph", "swarm", "bedrock"],
        default="raw",
        help="Agent framework for trace conversion (default: raw).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save results CSV file.",
    )
    parser.add_argument(
        "--strict-order",
        action="store_true",
        default=True,
        help="Enforce strict tool call ordering for ToolCallAccuracy.",
    )
    parser.add_argument(
        "--no-strict-order",
        action="store_false",
        dest="strict_order",
        help="Allow flexible tool call ordering for ToolCallAccuracy.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Load configuration
    config: Dict[str, Any] = {}
    if args.config:
        config = load_config(args.config)
        logger.info("Loaded config from %s", args.config)

    # Determine samples path
    samples_path = args.samples or (config.get("data", {}).get("samples_file"))
    if not samples_path:
        logger.error(
            "No samples file specified. Use --samples or set data.samples_file in config."
        )
        sys.exit(1)

    # Determine framework
    framework = args.framework or config.get("data", {}).get("framework", "raw")

    # Load and build samples
    logger.info("Loading samples from %s (framework: %s)", samples_path, framework)
    raw_samples = load_samples(samples_path, framework)
    multi_turn_samples = build_samples(raw_samples, framework)
    logger.info("Built %d multi-turn samples", len(multi_turn_samples))

    # Build evaluation dataset
    dataset = build_evaluation_dataset(multi_turn_samples)

    # Select metrics
    metric_names = args.metrics or config.get("metrics", [])
    if metric_names:
        metrics = get_agent_metrics(
            metric_names,
            tool_call_strict_order=args.strict_order,
        )
    else:
        # Auto-detect based on available reference data
        sample = multi_turn_samples[0]
        metrics = get_default_agent_metrics(
            has_reference=sample.reference is not None,
            has_reference_tool_calls=sample.reference_tool_calls is not None,
            has_reference_topics=sample.reference_topics is not None,
        )

    # Configure RunConfig
    rc = config.get("run_config", {})
    run_config = RunConfig(
        timeout=rc.get("timeout", 180),
        max_retries=rc.get("max_retries", 10),
        max_workers=rc.get("max_workers", 16),
    )

    # Run evaluation
    eval_config = config.get("evaluation", {})
    result = run_agent_evaluation(
        dataset=dataset,
        metrics=metrics,
        run_config=run_config,
        raise_exceptions=eval_config.get("raise_exceptions", False),
        show_progress=eval_config.get("show_progress", True),
    )

    # Analyze and report
    reporter = AnalysisReporter(result)
    reporter.print_summary()

    # Save results if output path specified
    output_path = args.output
    if output_path:
        df = reporter.dataframe
        df.to_csv(output_path, index=False)
        logger.info("Results saved to %s", output_path)

    logger.info("Agent evaluation completed successfully.")


if __name__ == "__main__":
    main()
