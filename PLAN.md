# Agentic Time-Series Modelling — Architecture & Implementation Plan

## Overview

This project builds and benchmarks 10 multi-agent LLM setups using LangGraph for autonomous data science on a time-series dataset. Each setup performs EDA → data cleaning → feature engineering → modelling → prediction output. The evaluation metric is RMSE on a validation set, compared against a DummyRegressor baseline.

---

## Repository Structure

```
agentic-time-series-modelling/
├── data/
│   └── pollution.csv                        # dataset (moved from final_task/)
├── models/
│   ├── gemma-4-E2B-it-UD-Q6_K_XL.gguf      # ~4.71 GB, Q6_K, ~2B active params (MoE)
│   └── gemma-4-E4B-it-UD-Q4_K_XL.gguf      # ~5.10 GB, Q4_K, ~4B active params (MoE)
├── reference/
│   └── Time_Series_modeling_Beijing_PM2_5_extended.ipynb  # reference implementation
├── final_task/
│   ├── MADS_Frontier_2026_final_task.docx
│   └── MADS_Frontier_2026_final_task.txt
├── src/
│   ├── __init__.py
│   ├── config.py                            # paths, constants, VRAM calculation
│   ├── state.py                             # AgentState + AgentStateMemory TypedDicts
│   ├── budget_tracker.py                    # Gemini token budget manager
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── code_executor.py                 # isolated persistent Python REPL
│   │   └── eda_tools.py                     # 6 pre-built EDA tools (no dataset identity)
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── local_agent.py                   # llama-cpp agent node builder
│   │   └── gemini_agent.py                  # Gemini agent node builder (all thinking levels)
│   ├── scenarios/
│   │   ├── __init__.py
│   │   ├── scenario_01_local_e2b_history.py
│   │   ├── scenario_02_local_e4b_history.py
│   │   ├── scenario_03_local_e2b_selfmem.py
│   │   ├── scenario_04_local_e4b_selfmem.py
│   │   ├── scenario_05_gemini_standard.py
│   │   ├── scenario_06_gemini_low_thinking.py
│   │   ├── scenario_07_gemini_high_thinking.py
│   │   ├── scenario_08_gemini_multiagent_standard.py
│   │   ├── scenario_09_gemini_multiagent_mixed.py
│   │   └── scenario_10_hybrid_gemini_local.py
│   └── evaluation/
│       ├── __init__.py
│       ├── baseline.py                      # DummyRegressor reference RMSE
│       ├── metrics.py                       # RMSE calculation + inverse-transform
│       └── result_format.py                 # standardized JSON output schema + parser
├── notebooks/
│   └── MADS_Frontier_Evaluation.ipynb       # orchestration: runs all scenarios, comparison table
├── results/
│   └── scenario_NN_results.json             # persisted per-run outputs (auto-generated)
├── Ongoing_Tasks/                           # separate course tasks, unchanged
├── PLAN.md                                  # this file
├── README.md
└── pyproject.toml
```

---

## Scenario Overview

| # | Model | Architecture | Memory | Thinking | n_ctx |
|---|-------|-------------|--------|----------|-------|
| 1 | Gemma-4-E2B (Q6_K) | Single agent | Conversation history | — | ~13,105 |
| 2 | Gemma-4-E4B (Q4_K) | Single agent | Conversation history | — | ~3,507 ⚠️ |
| 3 | Gemma-4-E2B (Q6_K) | Single agent | Self-managed `<memory>` | — | ~13,105 |
| 4 | Gemma-4-E4B (Q4_K) | Single agent | Self-managed `<memory>` | — | ~3,507 ⚠️ |
| 5 | Gemini 3 Flash (preview) | Single agent | Conversation history | Default | — |
| 6 | Gemini 3 Flash (preview) | Single agent | Conversation history | Low | — |
| 7 | Gemini 3 Flash (preview) | Single agent | Conversation history | High + budget cap | — |
| 8 | Gemini 3 Flash (preview) | Planner → Coder → Reviewer | Conversation history | All default | — |
| 9 | Gemini 3 Flash (preview) | Planner → Coder → Reviewer | Conversation history | Planner=high, Coder=low, Reviewer=medium | — |
| 10 | Gemini + Gemma-4-E2B | Gemini Planner + Local Coder + Gemini Reviewer | Conversation history | Planner/Reviewer=default | ~13,105 |

> ⚠️ E4B model gets only ~3,507 tokens due to VRAM constraints — very tight. Model is warned in its system message.

---

## VRAM Calculation

Context window limits for local models are computed dynamically at runtime to prevent GPU memory overflow.

### Method (`src/config.py: compute_context_limit`)

1. Query free VRAM via `nvidia-smi --query-gpu=memory.free`
2. Load model metadata with `Llama(vocab_only=True)` — reads GGUF headers, **no weights loaded into VRAM**
3. Extract architecture via llama_cpp low-level C bindings:
   - `n_layers` = number of transformer layers
   - `n_kv_heads` = number of key-value attention heads (GQA)
   - `head_dim` = embedding size ÷ number of full attention heads
4. Compute KV-cache cost per token (float16):
   ```
   kv_per_token = 2 × n_layers × n_kv_heads × head_dim × 2 bytes
   ```
5. Compute available VRAM:
   ```
   available = free_vram - model_file_size - 800 MB (system overhead)
   ```
6. Compute and cap context:
   ```
   n_ctx = min(available ÷ kv_per_token, model_trained_max_ctx, 32768)
   ```

### Concrete Numbers (8 GB GPU, ~6623 MB free)

**Gemma-4-E2B Q6_K (4.71 GB):**
```
available    = 6623 MB - 4710 MB - 800 MB = 1113 MB
arch         = 26 layers, 4 KV heads, 256 head_dim
kv/token     = 2 × 26 × 4 × 256 × 2 = 106,496 bytes ≈ 104 KB
n_ctx        = 1,113 MB × 1024 KB/MB × 1024 B/KB ÷ 106,496 ≈ 10,973 tokens
```

**Gemma-4-E4B Q4_K (5.10 GB):**
```
available    = 6623 MB - 5100 MB - 800 MB = 723 MB
arch         = 35 layers, 8 KV heads, 256 head_dim
kv/token     = 2 × 35 × 8 × 256 × 2 = 286,720 bytes ≈ 280 KB
n_ctx        = 723 MB × 1024 KB/MB × 1024 B/KB ÷ 286,720 ≈ 2,647 tokens
```

> Note: Exact values are computed at runtime since free VRAM fluctuates. The model is loaded immediately after this calculation to maximize available VRAM for KV cache.

---

## Core Infrastructure

### `src/config.py` — Central Configuration

```python
ROOT = Path(__file__).parent.parent
DATA_PATH = ROOT / "data" / "pollution.csv"
MODEL_E2B  = ROOT / "models" / "gemma-4-E2B-it-UD-Q6_K_XL.gguf"
MODEL_E4B  = ROOT / "models" / "gemma-4-E4B-it-UD-Q4_K_XL.gguf"

GEMINI_MODEL_ID   = "gemini-3-flash-preview"
GEMINI_TOKEN_BUDGET = 500_000   # total tokens across a full scenario run

TIME_WINDOW        = 100   # lookback hours for sliding window
FORECAST_DISTANCE  = 24    # hours ahead to predict
RANDOM_STATE       = 452543634

VRAM_OVERHEAD_BYTES = 800 * 1024 * 1024  # 800 MB reserved for driver + OS
```

Key functions:
- `get_available_vram_bytes()` — calls nvidia-smi, returns 0 on failure
- `compute_context_limit(model_path)` — full VRAM calculation as above

---

### `src/state.py` — Two TypedDicts

**`AgentState`** (Scenarios 1–2, 5–10):
- `messages: Annotated[List[BaseMessage], add_messages]` — accumulates full conversation history
- `agent_memory: str` — unused in these scenarios
- `plan: str` — set by Planner agents in multi-agent scenarios
- `step_timings: Dict[str, float]` — `node_label → seconds`
- `step_outputs: Dict[str, str]` — `node_label → first 500 chars of output`
- `predictions: Optional[List[float]]` — agent's final validation predictions
- `tokens_used: int`, `tokens_remaining: int` — Gemini budget tracking
- `iteration_count: int`, `max_iterations: int` — loop guard

**`AgentStateMemory`** (Scenarios 3–4):
- `messages: List[BaseMessage]` — **no** `add_messages` reducer → last-write-wins
- `agent_memory: str` — the only state carried across turns
- Same remaining fields as above (minus token tracking)

---

### `src/budget_tracker.py` — Gemini Token Budget

```python
class GeminiBudgetTracker:
    def consume(self, message: AIMessage) -> int
        # reads message.usage_metadata["total_tokens"]

    def check_and_raise(self)
        # raises BudgetExhaustedError before any LLM call if budget gone

    def status_string(self) -> str
        # e.g. "Token budget: 12,450/500,000 used (2.5%). Remaining: 487,550."
        # injected into every Gemini system message
```

Each Gemini agent node:
1. Calls `tracker.check_and_raise()` — hard stop if over budget
2. Injects `tracker.status_string()` into system message
3. Calls `tracker.consume(response)` after LLM call

---

### `src/tools/code_executor.py` — Isolated Python REPL

**Problem with current approach:** `exec(code, globals())` pollutes the notebook's own namespace, creates cross-scenario state contamination, and masks errors silently.

**Solution:** A dedicated `_REPL_NAMESPACE` dict, reset before each scenario:

```python
_REPL_NAMESPACE: dict = {}

def reset_namespace():
    global _REPL_NAMESPACE
    _REPL_NAMESPACE = {}

def get_executor_tool():
    @tool
    def python_repl(code: str) -> str:
        """Execute Python code. Variables persist between calls.
        Do NOT run pip install — all required libraries are already available.
        Always use print() to see output."""
        stdout = io.StringIO()
        stderr = io.StringIO()
        try:
            with redirect_stdout(stdout), redirect_stderr(stderr):
                exec(code, _REPL_NAMESPACE)
            out = stdout.getvalue()
            err = stderr.getvalue()
            return (out + ("\n[stderr]: " + err if err else "")).strip() \
                   or "Executed successfully (no output)."
        except Exception:
            return f"[ERROR]\n{traceback.format_exc()}"
    return python_repl
```

**System message library list** (injected into all agents):
```
Pre-installed libraries (do NOT run pip install):
pandas, numpy, matplotlib, scikit-learn (sklearn), statsmodels, scipy,
xgboost, lightgbm, autogluon (if installed), math, json, re, os, pathlib
```

---

### `src/tools/eda_tools.py` — Pre-Built EDA Tools

Agents call these instead of writing boilerplate EDA from scratch, saving context window budget. **All tool descriptions and outputs deliberately omit "Beijing", "PM2.5", "pollution", "air quality".**

| Tool | What it returns |
|------|----------------|
| `eda_describe()` | shape, dtypes, missing counts, `describe()` stats |
| `eda_head(n=5)` | first N rows as string table |
| `eda_column_info(column)` | per-column: dtype, null%, unique, min/max/mean/std or value_counts |
| `eda_correlation_matrix()` | Pearson correlation matrix (numeric cols only) |
| `eda_time_index_info()` | temporal column names, row count, inferred frequency hint |
| `eda_missing_value_pattern()` | NaN count for most-missing column, breakdown by year |

Dataset is loaded once and cached. Agents can explore the structure without using their code execution context for boilerplate.

---

## Evaluation System

### `src/evaluation/baseline.py` — DummyRegressor Baseline

Replicates the reference notebook pipeline step-by-step to produce a comparable RMSE:

1. Load `data/pollution.csv` → drop `"No"` index column → build datetime index → add `dayofweek`
2. Forward-fill NaN PM2.5 values → drop any remaining NaN
3. Temporal 80/10/10 split (no shuffle — respects time ordering)
4. Fit `MinMaxScaler` per column on train split only → transform train and validation
5. Cyclical encoding: month, day, hour, dayofweek as `sin/cos` pairs; cbwd as ordinal then `sin/cos`
6. `SegmentXYForecast(width=100, step=1, y_func=last, forecast=24)` — creates sliding windows
7. Flatten windows → fit `DummyRegressor` on train → predict on validation
8. Return:
   ```python
   {
     "rmse_normalized": float,       # RMSE in [0,1] normalized space
     "rmse_original_scale": float,   # RMSE in original PM2.5 units (µg/m³)
     "normalizers": dict,            # column → fitted MinMaxScaler
     "segmenter": SegmentXYForecast, # fitted segmenter for agent comparison
     "y_valid_rolled": np.ndarray,   # ground-truth targets for validation
     "n_valid_samples": int
   }
   ```

### `src/evaluation/result_format.py` — Standardized Agent Output

**Schema injected into every agent's system message:**
```
When you have finished modeling, output your final predictions in EXACTLY this format:

```json
{
  "status": "complete",
  "model_description": "<short description of approach>",
  "predictions": [<list of float predictions for the validation set>],
  "n_predictions": <integer>,
  "notes": "<any caveats>"
}
```

If you cannot produce predictions:
```json
{"status": "failed", "reason": "<why>"}
```
```

`extract_result(text)` scans backward through ```json blocks and returns the last valid one.

### `src/evaluation/metrics.py` — RMSE

`compute_rmse(y_true, y_pred, normalizer=None)`:
- Handles length mismatches (uses shorter of the two)
- Returns `{rmse_normalized, rmse_original_scale, n_samples_used}`

---

## Agent Node Builders

### `src/agents/local_agent.py`

`make_local_agent_node(model_path, model_label, use_self_memory=False) → (node_fn, n_ctx)`

**Conversation-history mode (Scenarios 1–2):**
- Prompt = `system_message + "\n\n" + "\n".join(f"{m.type}: {m.content}" for m in state["messages"])`
- Tool call extracted from response via regex fallback chain (see below)
- Tool result injected as next HumanMessage: `"[CODE OUTPUT]\n{result}\nContinue."`

**Self-managed memory mode (Scenarios 3–4):**
- Prompt = `system_message + "\n\n[YOUR MEMORY]\n{agent_memory}\n\n[LAST TOOL OUTPUT]\n{tool_output}"`
- Model must output `<memory>...</memory>` block each turn
- Only that block carried forward in state; full conversation discarded
- REPL namespace persists across turns (code state survives between turns)

**Tool call regex fallback chain** (local models often produce non-standard formats):
1. ```` ```python\n...\n``` ```` — standard markdown code block
2. ```` ```\n...\n``` ```` — code block without language tag
3. Any content between triple backticks
4. Entire response treated as code if it looks like Python (starts with `import`, `#`, variable assignment, etc.)

**System message for local models:**
```
You are a Data Scientist assistant.
You have access to a Python code execution tool. Use it to perform EDA, data cleaning, and time series modeling.
Your context window is limited to ~{n_ctx} tokens — be concise.

Pre-installed libraries (do NOT run pip install): pandas, numpy, matplotlib, scikit-learn, statsmodels, scipy.
The dataset is accessible at the path stored in DATA_PATH inside the execution environment.

To execute code, wrap it in a python block:
```python
# your code here
```
[+ memory management instructions if use_self_memory=True]
[+ result schema instructions]
```

### `src/agents/gemini_agent.py`

`make_gemini_agent_node(role, role_instructions, tracker, tools, thinking_level=None, bind_tools=True) → node_fn`

```python
llm = ChatGoogleGenerativeAI(
    model=GEMINI_MODEL_ID,
    thinking_level=thinking_level   # None / "low" / "medium" / "high"
)
```

For `thinking_level="high"`, also pass `thinking_budget=8192` to cap per-call thinking token spend.

Each call:
1. `tracker.check_and_raise()` — hard stop if over budget
2. Build system message: `role + role_instructions + tracker.status_string() + "Do not reveal dataset identity."`
3. `llm_with_tools.invoke([system_msg] + state["messages"])`
4. `tracker.consume(response)`
5. Update `step_timings` and `step_outputs` in state

**Console output per step:**
```
============================================================
[Planner] Step | Time: 3.21s | Tokens remaining: 487,550
Thinking level: high
Output: Create a numbered plan for the analysis...
============================================================
```

---

## Graph Topologies

### Single Agent (Scenarios 1–2, 5–7)
```
START → agent_node → should_continue?
                    ├── "tools" → tool_node → agent_node  (loop)
                    └── END
```
Loop guard: `max_iterations` in state. When reached, a grace turn forces prediction output.

### Multi-Agent Planner→Coder→Reviewer (Scenarios 8–9)
```
START → planner → coder → should_continue?
                          ├── "tools" → tool_node → coder  (inner loop)
                          └── "reviewer" → reviewer → route_after_reviewer?
                                                      ├── "coder"  (outer loop)
                                                      └── END
```
`route_after_reviewer` checks: `"ALL_COMPLETE"` in content, or budget exhausted, or `iteration_count ≥ 15`.

**Thinking assignments (Scenario 9):**
- Planner: `thinking_level="high"` — deep strategic planning is worth the extra tokens
- Coder: `thinking_level="low"` — code generation doesn't need deep reasoning
- Reviewer: `thinking_level="medium"` — balanced quality check

### Hybrid (Scenario 10)
```
START → gemini_planner → local_e2b_coder → should_continue?
                                           ├── "tools" → tool_node → local_e2b_coder
                                           └── "gemini_reviewer" → route?
                                                                    ├── "gemini_planner"
                                                                    └── END
```
**Key detail:** The local coder node reads only `state["plan"]` (set by the Gemini planner) rather than the full message history, preventing context overflow within the ~10K token budget.

---

## Dataset Identity Hiding

**Task prompt given to all agents** (no mention of Beijing, PM2.5, pollution, or air quality):
```
You are given access to a time series dataset.
The dataset contains hourly environmental and meteorological measurements.
Your task is to:
1. Perform exploratory data analysis using the provided EDA tools
2. Clean the data (handle missing values, encode categorical variables)
3. Engineer features (temporal cyclical encoding, normalization)
4. Split temporally: train 80%, validation 10%, test 10% (no shuffling)
5. Train a regression model to predict a numeric target variable 24 hours ahead
   using a 100-hour lookback window
6. Output your validation set predictions in the required JSON format

Do NOT ask what this dataset is. Work with what you observe from the data.
```

**Post-run audit:** After each scenario completes, scan all agent messages for `["Beijing", "PM2.5", "pollution", "air quality"]` and log a warning if found.

---

## Step-by-Step Visibility

Every agent node prints a separator block:

```
============================================================
[Role/Model] Step #N | Time: X.XXs
Tokens: input=N out=N | Remaining budget: N
Output preview:
  <first 400 chars of agent output>
============================================================
```

End-of-scenario summary:

```
######################################################################
SCENARIO 8: Gemini Multi-Agent (Standard Thinking)
Total time: 187.3s

Per-step timings:
  planner_1234567: 4.21s
  coder_1234568: 12.54s
  tools_1234569: 0.03s
  reviewer_1234570: 3.87s
  ...

Evaluation:
  Baseline RMSE (DummyRegressor, normalized): 0.1823
  Agent RMSE (normalized):                    0.1341
  Agent RMSE (original scale):                34.7 µg/m³
  Improvement vs. baseline:                  26.4%

Token usage:
  Total tokens used: 48,230 / 500,000 (9.6%)
######################################################################
```

---

## Orchestration Notebook (`notebooks/MADS_Frontier_Evaluation.ipynb`)

The notebook is a **thin orchestration layer only** — all logic lives in `src/`.

```python
# Cell 1: Setup
import os
from dotenv import load_dotenv
load_dotenv()
from src.evaluation.baseline import compute_baseline
baseline = compute_baseline()
print(f"Baseline RMSE (normalized):    {baseline['rmse_normalized']:.4f}")
print(f"Baseline RMSE (original scale): {baseline['rmse_original_scale']:.2f} µg/m³")

# Cells 2-11: One cell per scenario
from src.scenarios.scenario_05_gemini_standard import run_scenario
r5 = run_scenario(baseline)

# Final cell: Comparison table
import pandas as pd
results = [r1, r2, r3, r4, r5, r6, r7, r8, r9, r10]
df = pd.DataFrame(results)[[
    "scenario", "model", "architecture", "thinking",
    "total_time_s", "tokens_used",
    "rmse_normalized", "rmse_original_scale", "vs_baseline_pct"
]]
display(df.style.highlight_min(subset=["rmse_normalized"], color="lightgreen"))
```

Each `run_scenario(baseline)` returns a standardized dict:
```python
{
    "scenario": "05 — Gemini Standard",
    "model": "gemini-3-flash-preview",
    "architecture": "single_agent",
    "thinking": "default",
    "total_time_s": 187.3,
    "tokens_used": 48230,
    "rmse_normalized": 0.1341,
    "rmse_original_scale": 34.7,
    "vs_baseline_pct": -26.4,    # negative = improvement over baseline
    "status": "complete"
}
```

---

## Additional Features & Suggestions

### Iteration Guard with Graceful Degradation
When `iteration_count >= max_iterations`, instead of hard-stopping:
1. Inject `HumanMessage("You are running out of turns. Output your best predictions now in the required JSON format, even if the model is incomplete.")`
2. Run one final agent call
3. Then stop

This gives agents a chance to produce partial results rather than returning nothing.

### `results/` Persistence
After each scenario, save `results/scenario_NN_results.json` containing the full final state. This allows the comparison notebook to be regenerated without re-running all scenarios.

### MemorySaver Checkpointing
For long-running local model scenarios (potentially 30–60 min), use LangGraph's built-in checkpointer:
```python
from langgraph.checkpoint.memory import MemorySaver
graph = workflow.compile(checkpointer=MemorySaver())
config = {"configurable": {"thread_id": "scenario_01_run1"}}
result = graph.invoke(initial_state, config=config)
```
If a crash occurs, the run can be resumed from the last completed node.

### Thinking Budget Cap (Scenario 7)
For `thinking_level="high"`, pass `thinking_budget=8192` to prevent a single complex call from consuming tens of thousands of tokens:
```python
llm = ChatGoogleGenerativeAI(
    model=GEMINI_MODEL_ID,
    thinking_level="high",
    thinking_budget=8192
)
```

### Scenario 0 — Programmatic Baseline
Run the reference notebook pipeline programmatically (no agent) to establish a true upper-bound RMSE and time. Compare all 10 scenarios against this "perfect information" baseline in addition to the DummyRegressor.

### Multi-Run Averaging
For statistical validity, support running each scenario N times (default 1, configurable). Report mean ± std RMSE across runs in the comparison table.

### Dataset Identity Audit
After each scenario completes, scan all agent messages for identity-revealing terms and log warnings:
```python
IDENTITY_TERMS = ["Beijing", "PM2.5", "pollution", "air quality", "China"]
for msg in final_state["messages"]:
    for term in IDENTITY_TERMS:
        if term.lower() in (msg.content or "").lower():
            print(f"⚠️  Identity leak detected: '{term}' in {msg.type} message")
```

### Structured Observation Log (Multi-Agent)
In Scenarios 8–10, maintain `observation_log: List[dict]` in state, where each entry is:
```python
{"step": int, "agent": str, "code": str, "output": str, "timestamp": str}
```
The reviewer uses this to reference specific past steps without searching the full message history.

---

## Dependencies

### Current (`pyproject.toml`)
```toml
langchain-community>=0.4.1
langchain-google-genai>=4.2.2
langgraph>=1.1.8
llama-cpp-python>=0.3.20
pandas>=2.3.3
scikit-learn>=1.7.2
statsmodels>=0.14.6
matplotlib>=3.10.8
jupyter>=1.1.1
notebook>=7.5.5
```

### To Add
```toml
seglearn>=1.2.4              # sliding window forecasting (matches reference notebook pipeline)
psutil>=5.9.0                # RAM/process memory info (fallback on CPU-only machines)
python-dotenv>=1.0           # load GOOGLE_API_KEY from .env
autogluon.timeseries>=1.0.0  # zero-shot & fine-tuned Chronos-2 models
```

---

## Implementation Sequence

Build in this order to respect dependencies:

**Phase 1 — Foundation** (no inter-dependencies):
1. `src/config.py`
2. `src/state.py`
3. `src/budget_tracker.py`
4. `src/tools/code_executor.py`

**Phase 2 — Data Layer**:
5. `src/tools/eda_tools.py` (needs `DATA_PATH` from config)
6. `src/evaluation/result_format.py` (standalone)
7. `src/evaluation/metrics.py` (standalone)
8. `src/evaluation/baseline.py` (needs config + seglearn)

**Phase 3 — Agent Builders**:
9. `src/agents/local_agent.py` (needs config, tools)
10. `src/agents/gemini_agent.py` (needs config, budget_tracker, tools)

**Phase 4 — Scenarios** (build simplest first):
11. Scenario 05 (Gemini standard — simplest graph)
12. Scenarios 01 & 02 (local single-agent)
13. Scenarios 06 & 07 (Gemini thinking variants — trivial from 05)
14. Scenarios 03 & 04 (local self-memory — builds on 01/02 nodes)
15. Scenario 08 (multi-agent standard — new graph topology)
16. Scenario 09 (multi-agent mixed thinking — trivial from 08)
17. Scenario 10 (hybrid — combines both agent types)

**Phase 5 — Orchestration**:
18. `notebooks/MADS_Frontier_Evaluation.ipynb`

---

## Verification Checklist

- [ ] `python -c "from src.config import compute_context_limit; print(compute_context_limit('models/gemma-4-E2B-it-UD-Q6_K_XL.gguf'))"` prints a reasonable context limit (~10K)
- [ ] `python -c "from src.evaluation.baseline import compute_baseline; r = compute_baseline(); print(r['rmse_normalized'])"` prints a float without errors
- [ ] Scenario 5 runs 2 iterations: per-step timing printed, budget decremented in output, step outputs visible
- [ ] Scenario 2 system message contains context cap warning about tight token limit
- [ ] No scenario's system message contains "Beijing", "PM2.5", "pollution", or "air quality"
- [ ] `reset_namespace()` called before each scenario run (verified by running two scenarios back-to-back with conflicting variable names)
- [ ] `results/scenario_NN_results.json` created after each completed run