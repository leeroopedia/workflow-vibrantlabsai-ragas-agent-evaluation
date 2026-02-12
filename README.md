# Ragas Agent Evaluation

> Evaluate AI agents for tool call accuracy, goal completion, and topic adherence using Ragas multi-turn metrics.

## Overview

### What is this?

A ready-to-use workflow for evaluating AI agents that make tool calls and conduct multi-turn conversations. It measures whether your agent selects the right tools, passes correct arguments, achieves its intended goals, and stays on topic throughout conversations.

### Why use this?

AI agents that call tools and perform multi-step reasoning are difficult to evaluate with simple metrics. You need to assess not just final answers, but the entire decision-making process: Did the agent pick the right tools? Were the arguments correct? Was the order of operations sensible? Did it achieve the user's goal? This workflow provides specialized metrics for all of these concerns using the [Ragas](https://github.com/explodinggradients/ragas) evaluation toolkit.

### When to use this?

Use this when you have an AI agent that:
- Makes function/tool calls (e.g., OpenAI function calling, LangChain tools)
- Conducts multi-turn conversations with tool use
- Needs evaluation beyond simple accuracy on final answers

**Example use cases:**
- Evaluating a ReAct agent's tool selection accuracy across test scenarios
- Measuring whether a LangGraph workflow achieves intended goals
- Assessing topic adherence in a conversational customer service agent
- Comparing agent performance across model versions or prompt changes

---

## Quick Start

### Prerequisites

- Python 3.10+
- An OpenAI API key (only required for LLM-based metrics like AgentGoalAccuracy)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-vibrantlabsai-ragas-agent-evaluation.git
cd workflow-vibrantlabsai-ragas-agent-evaluation
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run evaluation on the included sample traces
python scripts/evaluate_agent.py --samples examples/sample_traces.json \
    --metrics tool_call_accuracy tool_call_f1

# List all available metrics
python scripts/list_metrics.py
```

---

## Project Structure

```
workflow-vibrantlabsai-ragas-agent-evaluation/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default evaluation configuration
├── src/
│   ├── traces/                    # Step 1: Capture and convert agent traces
│   │   ├── __init__.py
│   │   └── converters.py          # LangGraph, Swarm, Bedrock, raw converters
│   ├── samples/                   # Step 2: Build MultiTurnSample objects
│   │   ├── __init__.py
│   │   └── builder.py             # Fluent builder + dataset construction
│   ├── metrics/                   # Step 3: Select agent-specific metrics
│   │   ├── __init__.py
│   │   └── selector.py            # Metric registry and selection helpers
│   ├── evaluation/                # Step 4: Run evaluation
│   │   ├── __init__.py
│   │   └── runner.py              # Wraps ragas.evaluate() for agents
│   └── analysis/                  # Step 5: Analyze results
│       ├── __init__.py
│       └── reporter.py            # Summary stats, failure analysis
├── scripts/
│   ├── evaluate_agent.py          # Main CLI entry point
│   └── list_metrics.py            # List available metrics
├── examples/
│   ├── sample_traces.json         # Example agent trace data
│   ├── basic_evaluation.py        # Minimal end-to-end example
│   └── langgraph_evaluation.py    # LangGraph integration example
└── tests/
    ├── test_converters.py         # Tests for trace conversion
    ├── test_builder.py            # Tests for sample builder
    └── test_metrics_selector.py   # Tests for metric selection
```

**Why this structure?** The directories map directly to the five workflow steps (capture traces, prepare samples, select metrics, run evaluation, analyze results). Each step is isolated in its own module so you can use or replace individual components.

---

## Configuration

### YAML Configuration

Edit `config/default.yaml` to customize the evaluation:

```yaml
metrics:
  - tool_call_accuracy
  - tool_call_f1
  - agent_goal_accuracy_with_reference

run_config:
  timeout: 180
  max_retries: 10
  max_workers: 16

data:
  samples_file: examples/sample_traces.json
  framework: raw
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `metrics` | List of metric names to evaluate | `[tool_call_accuracy, tool_call_f1, agent_goal_accuracy_with_reference]` |
| `metric_settings.tool_call_accuracy.strict_order` | Whether tool call order must match exactly | `true` |
| `metric_settings.topic_adherence.mode` | Scoring mode: precision, recall, or f1 | `f1` |
| `run_config.timeout` | Per-metric timeout in seconds | `180` |
| `run_config.max_workers` | Concurrent evaluation workers | `16` |
| `data.framework` | Trace format: raw, langgraph, swarm, bedrock | `raw` |

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Prepare Agent Traces

Create a JSON file with your agent's conversation traces:

```json
[
  {
    "messages": [
      {"role": "user", "content": "What is 15 + 27?"},
      {
        "role": "assistant",
        "content": "I'll calculate that.",
        "tool_calls": [{"name": "add", "args": {"a": 15, "b": 27}}]
      },
      {"role": "tool", "content": "42"},
      {"role": "assistant", "content": "15 + 27 = 42"}
    ],
    "reference": "The answer is 42",
    "reference_tool_calls": [
      {"name": "add", "args": {"a": 15, "b": 27}}
    ]
  }
]
```

#### 2. Run Evaluation

```bash
python scripts/evaluate_agent.py \
    --samples your_traces.json \
    --metrics tool_call_accuracy tool_call_f1 \
    --output results.csv
```

#### 3. Analyze Results

The script prints summary statistics and optionally saves per-sample results to CSV.

### Available Metrics

| Metric | What it measures | Requires LLM | Required fields |
|--------|-----------------|--------------|-----------------|
| `tool_call_accuracy` | Correct tools called with right args in right order | No | `user_input`, `reference_tool_calls` |
| `tool_call_f1` | F1 between expected and actual tool call sets | No | `user_input`, `reference_tool_calls` |
| `agent_goal_accuracy_with_reference` | Whether agent achieved its goal (vs reference) | Yes | `user_input`, `reference` |
| `agent_goal_accuracy_without_reference` | Whether agent achieved inferred goal | Yes | `user_input` |
| `topic_adherence` | Whether agent stayed within topic boundaries | Yes | `user_input`, `reference_topics` |

### Framework Integration

Convert traces from specific frameworks before evaluation:

```bash
# LangGraph traces
python scripts/evaluate_agent.py --samples traces.json --framework langgraph

# OpenAI Swarm traces
python scripts/evaluate_agent.py --samples traces.json --framework swarm

# Amazon Bedrock traces
python scripts/evaluate_agent.py --samples traces.json --framework bedrock
```

### Advanced Options

```bash
# Flexible tool call ordering (don't penalize order differences)
python scripts/evaluate_agent.py --samples traces.json --no-strict-order

# Enable debug logging
python scripts/evaluate_agent.py --samples traces.json --verbose

# Use config file
python scripts/evaluate_agent.py --config config/default.yaml
```

### Programmatic Usage

```python
from ragas.messages import AIMessage, HumanMessage, ToolCall, ToolMessage

from src.samples.builder import MultiTurnSampleBuilder, build_evaluation_dataset
from src.metrics.selector import get_agent_metrics
from src.evaluation.runner import run_agent_evaluation
from src.analysis.reporter import AnalysisReporter

# Build samples
builder = MultiTurnSampleBuilder()
sample = (
    builder
    .set_messages([
        HumanMessage(content="What is 2+2?"),
        AIMessage(content="Calculating.", tool_calls=[ToolCall(name="add", args={"a": 2, "b": 2})]),
        ToolMessage(content="4"),
        AIMessage(content="2 + 2 = 4"),
    ])
    .set_reference_tool_calls([ToolCall(name="add", args={"a": 2, "b": 2})])
    .build()
)

dataset = build_evaluation_dataset([sample])
metrics = get_agent_metrics(["tool_call_accuracy", "tool_call_f1"])
result = run_agent_evaluation(dataset, metrics)

reporter = AnalysisReporter(result)
reporter.print_summary()
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

---

## References

- [Ragas Documentation](https://docs.ragas.io)
- [Ragas Agent Metrics](https://docs.ragas.io/en/latest/concepts/metrics/available_metrics/agents/)
- [Ragas GitHub Repository](https://github.com/explodinggradients/ragas)

---

## License

MIT
