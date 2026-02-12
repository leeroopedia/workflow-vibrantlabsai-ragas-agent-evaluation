#!/usr/bin/env python3
"""
List all available agent evaluation metrics with descriptions.

Usage:
    python scripts/list_metrics.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.metrics.selector import AGENT_METRICS_REGISTRY


def main() -> None:
    print("\nAvailable Agent Evaluation Metrics")
    print("=" * 60)

    for name, info in AGENT_METRICS_REGISTRY.items():
        print(f"\n  {name}")
        print(f"    {info['description']}")
        print(f"    Required fields: {', '.join(info['requires'])}")
        print(f"    Requires LLM:    {info['requires_llm']}")

    print("\n" + "=" * 60)
    print("\nUsage: pass metric names to --metrics flag:")
    print("  python scripts/evaluate_agent.py --metrics tool_call_accuracy tool_call_f1")
    print()


if __name__ == "__main__":
    main()
