# Agentic Time Series Modelling — LLM Agent Benchmark

A structured benchmark study that evaluates **LLM-powered agents** on a real-world time-series forecasting task across **10 scenarios**, testing one design variable at a time: memory strategy, model capability, thinking depth, and multi-agent architecture.

---

## The Task

**24-hour PM2.5 forecasting** on the Beijing air quality dataset.

Each agent is given raw sensor data and a high-level task description. It must autonomously perform EDA, data cleaning, feature engineering, model training, and produce a JSON prediction payload — all through iterative `python_repl` tool calls. No modelling approach is prescribed.

| Property | Value |
|---|---|
| Dataset | Beijing air quality (hourly, ~43K rows) |
| Target variable | PM2.5 concentration (µg/m³) |
| Evaluation set | 4,257 validation samples |
| Window / gap | 100-hour sliding window, 23-hour gap |
| Baseline | DummyRegressor RMSE = 0.0987 normalised |
| Target | RMSE ≤ 0.07 normalised |

---

## Results

| # | Architecture | Model | Thinking | RMSE (norm) | vs Baseline | Cost ($) | Status |
|---|---|---|---|---|---|---|---|
| 01 | Single Agent — History | Gemma-4-E2B (local) | — | 0.0863 | −12.6% | $0.00 | ✅ |
| 02 | Single Agent — Self-Memory | Gemma-4-E2B (local) | — | 0.4991 | +405.7% | $0.00 | ❌ |
| 03 | Single Agent — EDA Pre-loaded | Gemma-4-E2B (local) | — | 0.0863 | −12.6% | $0.00 | ✅ |
| 04 | Single Agent | Gemini Flash Lite | Minimal | 0.0847 | −14.2% | $0.017 | ✅ |
| 05 | Single Agent | Gemini Flash Lite | High | — | — | $0.032 | ❌ |
| 06 | Single Agent | Gemini Flash | High | 0.0846 | −14.3% | $0.057 | ✅ |
| 07 | Planner → Coder → Reviewer | Flash + Lite×2 | P=high, C=min, R=low | 0.0857 | −13.2% | $0.042 | ✅ |
| 08 | Planner → Coder → Reviewer (fixed) | Flash + Lite×2 | P=high, C=min, R=low | 0.0867 | −12.1% | $0.036 | ✅ |
| 09 | Domain Expert → Modeler | Flash×2 | DE=high, M=high | 0.1320 | +33.7% | $0.044 | ❌ |
| **10** | **Doer → Critique → Doer (two-pass)** | **Flash + Lite** | **Doer=low, Critique=high** | **0.0843** | **−14.6%** | **$0.112** | **✅** |

> **Best result:** S10 — 0.0843 normalised RMSE (83.8 µg/m³), achieved through Critic-directed cyclic temporal feature engineering in Pass 2.

---

## Scenario Design

### Axis 1 — Memory strategy for local models (S01–S03)

Local models (Gemma-4-E2B, ~4 GB GGUF) run in a constrained 16K context window. Three strategies are compared:

- **S01 — Full history:** Entire conversation kept in context. Simple but grows linearly.
- **S02 — Self-managed memory:** Agent writes a `<memory>` block each turn; only the memory + last tool output is re-injected. Near-constant context across iterations — but failed at output stage (wrote random predictions from memory rather than retrieving actual values).
- **S03 — EDA pre-loaded:** EDA output injected into the first prompt; agent skips EDA tool calls entirely. Ran the full pipeline in **1 step** with 5× fewer tokens than S01.

### Axis 2 — LLM capability and thinking depth (S04–S06)

Three Gemini configurations tested on the same single-agent scaffold:

- **S04 — Flash Lite, minimal:** Cheapest option ($0.017). RMSE 0.0847.
- **S05 — Flash Lite, high thinking:** Extended reasoning caused wider model exploration but consumed all iterations before outputting predictions — failed.
- **S06 — Flash, high thinking:** Best single-agent result (0.0846). Explored Ridge, XGBoost variants, LightGBM, and ensembles.

### Axis 3 — Multi-agent: Planner → Coder → Reviewer (S07)

Splits responsibility across three roles: Planner writes the plan once (Flash-high), Coder executes one step per turn (Lite-minimal), Reviewer approves or flags issues (Lite-low). Ran in 30.7 s but suffered two design flaws: six consecutive empty Coder/Reviewer responses wasted the iteration budget, and the Reviewer received the full 4,257-float prediction array (92K token input spike).

### Axis 4 — Advanced multi-agent architectures (S08–S10)

- **S08 — Fixed Planner→Coder→Reviewer:** Removes the prediction-dump spike and prescriptive feature instructions. Adds a Reviewer prediction-count gate. A secondary RMSE rejection gate unintentionally created a loop (Reviewer kept rejecting valid results that hadn't reached ≤ 0.07) before the budget expired.
- **S09 — Domain Expert → Modeler:** Separates data engineering from modelling. Failed due to role blur — the Modeler produced a text-only response with no tool call, routing fell back to the DE agent, which trained the final model itself with mismatched predictions.
- **S10 — Doer + Critique (two-pass):** Doer runs a full pipeline (Pass 1), then a Critique agent reads a structured summary of everything tried (models, RMSEs, what wasn't attempted) and produces targeted suggestions. Doer runs a second pass. Best result of both passes is kept. The Critique independently identified **cyclic temporal encoding** as the key missing feature — which produced the new best RMSE of 0.0843.

---

## Project Structure

```
├── data/                       # Raw dataset (pollution.csv)
├── models/                     # Local GGUF model weights (not tracked)
├── notebooks/
│   ├── Initial Tests.ipynb     # S01–S07 execution
│   └── Advanced_Scenarios.ipynb # S08–S10 execution
├── results/
│   ├── scenario_XX_results.json
│   ├── scenario_XX_log.txt
│   └── all_scenarios_summary.csv
├── src/
│   ├── agents/
│   │   ├── gemini_agent.py     # Gemini LangGraph agent builder
│   │   └── local_agent.py      # llama-cpp local agent builder
│   ├── evaluation/
│   │   ├── baseline.py         # DummyRegressor baseline
│   │   ├── metrics.py          # RMSE computation (normalised + original scale)
│   │   └── result_format.py    # JSON output validation
│   ├── scenarios/
│   │   ├── _common.py          # Shared scaffolding (grace turns, budget tracking, logging)
│   │   └── advanced_scenarios.py # S08, S09, S10
│   ├── tools/
│   │   ├── code_executor.py    # python_repl tool (persistent namespace)
│   │   └── eda_tools.py        # Structured EDA tools
│   ├── budget_tracker.py       # Token budget tracking across multi-agent runs
│   ├── config.py               # Paths, model IDs, evaluation constants
│   └── state.py                # LangGraph AgentState definition
├── EVALUATION_REPORT.md        # Full analysis of all 10 scenarios
└── README.md
```

---

## Key Findings

1. **All agents plateau around RMSE 0.0843–0.0867.** The ceiling is a feature engineering limit — raw 100-hour windows discard most temporal autocorrelation. Cyclic encoding (sin/cos of hour, month, day) narrowed the gap but did not break it. Dedicated time series models (LSTM, N-BEATS, TFT) are likely needed to reach ≤ 0.07.

2. **Cost-efficiency winner: S04** ($0.017, RMSE 0.0847). Flash Lite with minimal thinking is the most practical single-agent option.

3. **Two-pass Critique works, but at cost.** S10's Critique identified cyclic encoding without any guidance from the framework prompts — demonstrating that a structured pipeline summary enables a weak critic to generate useful, novel suggestions. The RMSE improvement (0.0846 → 0.0843) cost $0.112 vs $0.057 for S06.

4. **Role separation needs routing guards, not just prompt descriptions.** S09 failed because a single text-only Modeler response silently fell back to the DE agent, which then did the modelling with wrong-scale predictions.

5. **Reviewer performance gates backfire.** S08's RMSE rejection gate created a loop with no productive escape path — the Coder tried progressively worse models under rejection pressure. Reviewer gates should validate correctness (prediction count, format) not performance targets.

6. **Local models are competitive at zero API cost.** Gemma-4-E2B achieved 0.0863 — within 0.002 of the best Gemini result — running entirely on-device. Context management (EDA pre-loading) reduces token usage 5× with no RMSE penalty.

---

## Setup

### Requirements

```bash
pip install langchain-google-genai langgraph langchain-core \
            xgboost lightgbm scikit-learn pandas numpy
```

For local model scenarios (S01–S03), also install:
```bash
pip install llama-cpp-python
```
and place a compatible Gemma-4 GGUF file under `models/`.

### API Key

```bash
export GOOGLE_API_KEY="your-key-here"
```

### Run

Open `notebooks/Initial Tests.ipynb` for S01–S07 or `notebooks/Advanced_Scenarios.ipynb` for S08–S10.
Each cell is self-contained and writes results to `results/`.

---

## Evaluation Report

Full per-scenario analysis, step-by-step breakdowns, token consumption tables, and cross-scenario design lessons are in [`EVALUATION_REPORT.md`](EVALUATION_REPORT.md).
