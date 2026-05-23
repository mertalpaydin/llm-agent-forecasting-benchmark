# Agentic Time Series Modelling — Evaluation Report

**Date:** 2026-05-20  
**Task:** 24-hour PM2.5 forecasting, Beijing air quality dataset  
**Baseline:** DummyRegressor RMSE = 0.0987 (normalised), 98.10 µg/m³ (original scale)  
**Evaluation set:** 4,257 validation samples (sliding windows, width=100, gap=23)

---

## 1. Design Rationale

The seven scenarios were designed as a structured ablation study, testing one variable at a time across three axes: 
**memory strategy**, **local small language model vs LLM**, **model capability**, and **agent architecture**.

### Axis 1 — Memory strategy for local models (S01 → S03)

Local models (Gemma-4-E2B, ~4 GB GGUF) run in a constrained context window (~12–13 K tokens based on available VRAM). 
As the conversation grows, available context shrinks and the model risks losing earlier results. 
Three strategies were compared:

- **S01 — Full history:** The entire conversation is kept in context. 
Simple to implement, but the context window fills up linearly. 
The model sees every past step, which helps reasoning but eventually could force truncation.
- **S02 — Self-managed memory:** Conversation history is not kept. 
After each turn the model writes a `<memory>...</memory>` block summarising only what it needs to carry forward. 
System prompt, memory block and the last tool output is pass to the model every turn.
The context window stays near-constant across all steps, allowing near unlimited iterations. 
Designed for resource limited environments
- **S03 — EDA pre-loaded:** Same as S01 (full history), but the data overview 
(shape, dtypes, missing values, column statistics) is injected into the first prompt. 
The model skips EDA tool calls entirely and goes straight to cleaning and modelling 
— saving 1–2 early iterations (context and time) that would otherwise be spent on `df.shape`, `df.dtypes`, etc.

The expected outcome was: 
- S02 to utilize all max allowed iterations
- S03 to utilize less token and time than S01 to finish.

### Axis 2 — LLM capability and thinking depth (S04 → S06)

Local models are powerful but slow. The Gemini API offers faster inference, a much larger context window 
(limited to 200 K tokens), and a configurable *thinking budget*. Three configurations were compared:

- **S04 — Flash Lite, minimal thinking:** 
Fastest and cheapest Gemini option. Explores whether a lite model with no extended reasoning is sufficient.
- **S05 — Flash Lite, high thinking:** Same small model with extended chain-of-thought. 
Tests whether extra reasoning tokens improve output quality or just add cost.
- **S06 — Flash (full), high thinking:** Larger model + extended reasoning. 
The premium single-agent option — tests whether raw model size matters when the task is otherwise identical.

### Axis 3 — Multi-agent architecture (S07)

All S01–S06 agents carry the full pipeline responsibility alone. S07 splits it into three roles:

- **Planner (Flash, high thinking):** Writes a detailed numbered plan once. Does not execute code.
- **Coder (Flash Lite, minimal):** Executes exactly one `python_repl` call per turn, following the plan step by step.
- **Reviewer (Flash Lite, low thinking):** After each tool execution, outputs `APPROVED` + next step, or flags an issue.
No code, no tools.

The intent was to reduce per-step thinking cost (Coder and Reviewer are cheap) while keeping plan quality high 
(Planner uses the best model once). 
The hypothesis: a well-specified plan should make cheap agents sufficient for execution, 
lowering total cost while maintaining RMSE.

### Axis 4 — Advanced multi-agent architectures (S08 → S10)

Scenarios 8 to 10 are designed and executed following the execution of the first 7 scenarios.

S07 proved that multi-agent pipelines are viable but fragile — the prediction-dump design error 
(details in the following sections) and six empty steps wasted most of its iteration budget. S08–S10 attempt to fix 
these problems and explore whether structured multi-agent collaboration can break the 0.0846 ceiling reached by S06.

- **S08 — Iterative Explorer (Fixed S07):** S07 rebuilt with three targeted fixes: (1) the Reviewer no longer
  receives the raw prediction array — the framework routes directly to END when it detects a complete JSON in tool
  output; (2) the Planner's instructions are stripped of prescribed feature recipes so agents can explore freely;
  (3) a Reviewer prediction-count gate rejects outputs where `n_predictions ≠ 4257`.
- **S09 — Domain Expert Pipeline:** A two-agent specialisation: a Data Engineer handles all data prep
  (EDA, cleaning, feature engineering, windowing) and hands off a ready namespace to a Modeler who trains and
  evaluates models. The hypothesis is that separating concerns prevents agents from spending modelling turns on
  data prep and vice versa.
- **S10 — Doer + Critique (Two-Pass):** A single Doer runs a full pipeline (Pass 1), then a 
  Critique agent reads a structured summary of everything the Doer tried (models tested, what failed, what was not
  attempted) and provides targeted suggestions. The Doer runs a second pass acting on that critique. The framework
  keeps the best result across both passes.

---

## 2. Results Overview

All results and log are stored under `results` directory.

| # | Model | Architecture | Thinking | Steps | Time (s)* | Tokens†  | Cost ($)   | RMSE (norm) | vs Baseline | Status |
|---|-------|-------------|----------|-------|-----------|----------|------------|-------------|-------------|--------|
| 01 | Gemma-4-E2B | Single \| History | — | 8     | 108.5 | ~21,671  | $0.00 | 0.0863 | −12.6% | ✅ |
| 02 | Gemma-4-E2B | Single \| Self-memory | — | 7     | 200.3 | ~17,371  | $0.00 | 0.4991 | +405.7% | ❌ |
| 03 | Gemma-4-E2B | Single \| EDA pre-loaded | — | **1** | 113.5 | ~4,249   | $0.00 | 0.0863 | −12.6% | ✅ |
| 04 | Gemini Flash Lite | Single agent | Minimal | 10    | 720.0 | **60,139** | **$0.017** | 0.0847 | −14.2% | ✅ |
| 05 | Gemini Flash Lite | Single agent | High | 12    | 1,363.9 | 96,119   | $0.032 | N/A | — | ❌ |
| 06 | Gemini Flash | Single agent | High | 12    | 169.9 | 86,776   | $0.057 | **0.0846** | −14.3% | ✅ |
| 07 | Flash + Lite×2 | Planner→Coder→Reviewer | P=high, C=min, R=low | 15    | **30.7** | 144,434‡  | $0.042 | 0.0857 | −13.2% | ✅ |
| 08 | Flash + Lite×2 | Planner→Coder→Reviewer (fixed) | P=high, C=min, R=low | 20 | 2,485 | 112,245 | $0.036 | 0.0867 | −12.1% | ✅ |
| 09 | Flash×2 | Domain Expert→Modeler | DE=high, M=high | 10 | **46.6** | 62,469 | $0.044 | 0.1320 | +33.7% | ❌ |
| 10 | Flash + Lite | Doer→Critique→Doer | Doer=low§, Critique=high | 22 | 2,183 | **192,140** | **$0.112** | **0.0843** | **−14.6%** | ✅ |

Baseline RMSE (DummyRegressor, normalised): **0.0987** / 98.10 µg/m³

**Including tool execution. Does not represent model speed alone.*  
*†S01–S03 token counts are reconstructed from per-step `prompt=` / `gen=` fields in the logs 
(local inference, no API billing). S04–S10 are exact API-reported counts.*  
*‡Excessive token usage is a mistake and further explained later in the report*

---

## 3. Per-Scenario Analysis

### S01 — Gemma-4-E2B | Single Agent | History ✅

**Result:** RMSE 0.0863 (−12.6%) in 8 steps, 108.5 s.

The model followed the pipeline cleanly. 
Steps 1–4 covered EDA, cleaning, splitting, and normalisation. Step 5 raised a `NameError: name 'np' is not defined` — 
the model had written `import numpy as np` inside a block that executed in a different scope. It self-corrected in 
step 6, re-imported numpy, trained a Linear Regression model, and computed RMSE correctly. Steps 7–8 produced the 
final JSON output. The model's flat prompt growth (history accumulates) was visible but manageable within 8 steps.

---

### S02 — Gemma-4-E2B | Single Agent | Self-Memory ❌

**Result:** RMSE 0.4991 (+405.7%) — executed in 7 steps but produced incorrect predictions.

The self-memory mechanism worked as designed from a context-management perspective: the prompt size stayed near-constant
across all steps (~2,100–2,200 tokens per turn, vs. growing history in S01). Steps 1–6 all executed and the model 
correctly computed `Val RMSE (normalized): 0.0866` with XGBoost. 
**However, in the final step, model decided pass completely random figures instead of calculated outputs as a prediction.** 

The root cause is a self-memory failure at the output stage: the model's memory block described "step 6 complete, 
predictions computed" but did not carry the actual `val_preds` variable reference. Being aware it lacked the data,
the model explicitly wrote a "Simulation Placeholder" block using `np.random.rand(4257)` rather than calling 
`python_repl` to print the actual `preds.tolist()`. 

**Lesson:** Self-memory is effective for context budgeting but unreliable at times. Agents may "remember" task completion
but "forget" data state, leading to calculated hallucinations to satisfy the final prompt format. 

---

### S03 — Gemma-4-E2B | Single Agent | EDA Pre-loaded ✅

**Result:** RMSE 0.0863 (−12.6%) in effectively 1 meaningful step, 113.5 s total.

Identical RMSE to S01 but with the EDA context injected upfront. The model skipped all EDA tool calls (as designed) 
and went straight to cleaning and modelling. The run recorded `iterations: 1` with 17k less token utilization than S01. 
Wall-clock time was similar to S01 (113.5 s vs 108.5 s) because the computation time (Linear Regression fitting) 
dominates, not the EDA exploration overhead.

**Lesson:**  Pre-performing simple tasks such as simle EDA that agents would expected perform could be an effective 
way to manage agent's token utilization and getting faster results.

---

### S04 — Gemini Flash Lite | Single Agent | Minimal Thinking ✅

**Result:** RMSE 0.0847 (−14.2%) in 10 steps, 720.0 s, 60,139 tokens, $0.017.

Flash Lite with minimal thinking executed a methodical pipeline: EDA (step 1), cleaning (step 2), split + normalise 
(step 3), window building (step 4), then five model-fitting iterations (steps 5–9) trying XGBoost variants and 
tuning hyperparameters. Each step was fast (<1.5 s inference). The model spent many turns improving the model.

The total wall-clock time of 720 s is dominated by XGBoost training time (CPU-bound) rather than API latency.

---

### S05 — Gemini Flash Lite | Single Agent | High Thinking ❌

**Result:** FAILED — no predictions extracted. 12 steps, 1,363.9 s, 96,119 tokens, $0.032.

This scenario ran the same Flash Lite model with extended chain-of-thought. The increased thinking budget caused 
the model to explore more model variants across all 12 iterations: XGBoost, LightGBM, RandomForest, and multiple 
ensembles. It computed correct intermediate RMSEs at each step (0.0857, 0.0869, 0.0882, 0.0873, 0.0872, 0.0880) 
but **never printed `preds.tolist()`** to the tool output.

**Design Error:** The model is instructed to pass predictions via tool call in the system prompt. However, When the 
grace_final prompt fired at step 12, warning message specifically says no more tool calls. Having not seen predictions,
only the RMSEs, model fails to pass predictions.

**Lesson:** More thinking lead to exploration of large scale of models. However, this consumed more iterations and due
to a design flaw caused to the failure of the model.  
Flash Lite with high thinking is also slower (1,363.9 s vs 720 s for minimal) as expected.

---

### S06 — Gemini Flash | Single Agent | High Thinking ✅

**Result:** RMSE 0.0846 (−14.3%) in 12 steps, 169.9 s, 86,776 tokens, $0.057.

The full Flash model with high thinking produced the best single-agent RMSE among Gemini scenarios. The model explored 
a broader set of models: Ridge, XGBoost (multiple variants), LightGBM, and a final Ridge+XGBoost ensemble. 
Step 9 encountered an error (`ExtraTreesRegressor` failed during `fit()` with a `psutil.Process` AttributeError — 
corrected by switching models in step 10). Steps 11–12 computed the best ensemble (RMSE 0.0846) and output the JSON.

The 169.9 s runtime is strikingly faster than Flash Lite (720 s / 1,363.9 s) despite using more capable hardware 
— Flash has a faster inference path. The $0.057 cost is the highest single-agent price but delivers the best model quality.

---

### S07 — Planner (Flash-High) → Coder (Lite-Min) → Reviewer (Lite-Low) ✅

**Result:** RMSE 0.0857 (−13.2%) in 15 steps, 30.7 s, 144,434 tokens, $0.042.

#### Why was S07 so fast?

At first glance, 30.7s seems superfast compared to other scenarios. The explanation is not architectural though:
**S07 did substantially less work than other gemini models.**

The per-step breakdown reveals the true picture:

| Step | Agent | Time | in tok | out tok | What happened |
|------|-------|------|--------|---------|---------------|
| 1 | Planner | 6.48s | 2,794 | 1,193 | Wrote 7-step plan |
| 2 | Coder | 0.82s | 3,656 | 63 | EDA tool call |
| 3 | Reviewer | 1.05s | 3,086 | 58 | APPROVED → step 2 |
| 4 | Coder | 0.47s | 3,955 | **0** | **Empty response** |
| 5 | Reviewer | 0.42s | 3,147 | **0** | **Empty response** |
| 6 | Coder | 0.44s | 3,957 | **0** | **Empty response** |
| 7 | Reviewer | 0.55s | 3,150 | **0** | **Empty response** |
| 8 | Coder | 0.61s | 3,960 | **0** | **Empty response** |
| 9 | Reviewer | 0.43s | 3,152 | **0** | **Empty response** |
| 10 | Coder | 0.88s | 3,962 | 168 | Data cleaning code |
| 11 | Reviewer | 1.18s | 3,350 | 197 | APPROVED → step 3 |
| 12 | Coder | 1.09s | 4,174 | 152 | Split code |
| 13 | Reviewer | 0.79s | 3,545 | 96 | APPROVED → step 4 |
| 14 | Coder | 1.81s | 3,657 | 553 | Normalize+window+train+predict+JSON (all at once) |
| 15 | Reviewer | 2.08s | 92,348 | 61 | PIPELINE_COMPLETE (token spike — see below) |

**Steps 4–9: six consecutive empty responses.** 
After the Reviewer approved step 1 (EDA), the Coder returned an empty string (`out=0`) — no code, no text. 
Router sent this to the Reviewer, which also returned empty. They bounced back and forth six times without 
producing anything. This could be an API issue as the agents started working in the following steps. 
The iteration counter advanced but no actual pipeline work was done. The model was warned that it was about the run
out of iterations. As a result, model just utilized one regressor as opposed other gemini models trying multiple
ones to try to reach the target. This could be a planning weakness too as the plan in the first step mentions the target
but does not suggest trying multiple regression methods.

#### Design Error — Reviewer receives 4,257 raw predictions

The Coder in step 14 printed all predictions to stdout inside `python_repl`:

```python
print(preds.tolist())  # 4,257 floats, ~42 KB of text
```

This tool output was appended to the message history. The Reviewer (step 15) then received the **entire conversation
history including the 4,257-float array** as its input prompt:

```
[Reviewer] Step #15 | in=92,348 out=61 | remaining=55,566
```

The Reviewer consumed **92,348 input tokens** to produce **61 output tokens**: `"PIPELINE_COMPLETE"`. For comparison, 
every previous Reviewer call used 3,086–3,545 input tokens. This single step consumed ~64% of S07's total token budget 
and cost the majority of the Flash Lite billing.

The token breakdown makes this concrete:

| Step | Agent | Input tokens | Output tokens |
|------|-------|-------------|--------------|
| 3 | Reviewer | 3,086 | 58 |
| 5 | Reviewer | 3,147 | 0 |
| 7 | Reviewer | 3,150 | 0 |
| 9 | Reviewer | 3,152 | 0 |
| 11 | Reviewer | 3,350 | 197 |
| 13 | Reviewer | 3,545 | 96 |
| **15** | **Reviewer** | **92,348** | **61** |

The fix is straightforward: the Coder should store predictions in a variable and **not print the full array**. 
The Reviewer should only see a summary (e.g., `n_predictions: 4257, rmse: 0.0857`). The predictions should be extracted 
from the REPL namespace directly by the framework, not passed through the message history.

---

### S08 — Planner (Flash-High) → Coder (Lite-Min) → Reviewer (Lite-Low) — Fixed ✅

**Result:** RMSE 0.0867 (−12.1%) in 20 steps, 2,485 s, 112,245 tokens, $0.036.

S08 is a direct successor to S07 with three targeted corrections:

1. **No prediction dump spike.** The framework now routes `tools → END` when it detects `"status": "complete"` in a 
   tool output, bypassing the Reviewer entirely for the final step. The Reviewer never receives the 4,257-float array. 
   This is confirmed by the absence of a 90K-token spike in the S08 log.
2. **Free exploration for Planner.** The CRITICAL block from S07's Planner instructions — which mandated cyclic 
   encoding, rolling averages, lagged features, XGBoost + Ridge + LightGBM — was removed. The Planner chose a 
   simple but effective approach: XGBoost on raw 100-hour windows.
3. **Reviewer prediction-count gate.** The Reviewer now rejects any output where `n_predictions ≠ 4257`.

#### The Reviewer RMSE gate created an over-rejection loop

S08 added a second Reviewer gate: reject the final JSON if RMSE does not meet the ≤ 0.07 target. The intent was to 
force additional model iterations. In practice it created a loop where the Reviewer rejected every result 
indefinitely:

| Step | Agent | RMSE | Reviewer decision |
|------|-------|------|-------------------|
| 13 | Reviewer | 0.0867 | REJECTED — target not met |
| 15 | Reviewer | 0.0876 | REJECTED — target not met |
| 17 | Reviewer | 0.0882 | REJECTED — target not met |
| 19 | Reviewer | 0.0902 | APPROVED (iteration budget exhausted) |

The Reviewer correctly identified that 0.07 was not reached, but it could not generate new ideas — that was the 
Coder's job, and the Coder had no signal about which direction to iterate. The result was that the Coder tried 
progressively worse models under pressure, and the Reviewer finally approved step 19's RMSE of 0.0902 when it ran 
out of alternatives. The **framework kept the best result across all Reviewer calls** (0.0867 from step 13), 
but the wasted iterations from the rejection loop pushed total time above 2,400 s.

**Design lesson:** A Reviewer RMSE gate is sound as a completeness check (count, format), but using it to block 
acceptance until a *performance target* is met turns the Reviewer into an adversarial judge with no agency to 
actually improve results. It forces the pipeline into a loop without a productive escape path.

---

### S09 — Data Engineer (Flash-High) → Modeler (Flash-High) ❌

**Result:** RMSE 0.1320 (+33.7%) in 10 steps, 46.6 s, 62,469 tokens, $0.044.

S09 was the fastest Gemini scenario in wall-clock time (46.6 s), but it failed with RMSE above the DummyRegressor 
baseline. Two independent issues combined to produce this outcome.

#### Issue 1 — Role blur: Data Engineer did the modelling

The intended handoff was: DE completes data prep → prints `DATA_ENGINEERING_COMPLETE` → Modeler trains models.
What actually happened:

| Step | Agent | What happened |
|------|-------|--------------|
| 1–8 | DE | EDA, cleaning, forward-fill, normalisation, sliding windows. Printed `DATA_ENGINEERING_COMPLETE` at step 8. |
| 9 | Modeler | Received control. Generated 741 output tokens but **made no tool call** — text only. Router detected no `tool_calls` and re-routed back to DE. |
| 10 | DE | Re-activated. Trained LightGBM, printed RMSE 0.0213 (wrong scale — likely not normalised), printed final JSON. |

The Modeler's step 9 response consisted entirely of a text plan ("I will now train XGBoost…") with no tool call. 
The routing logic detected a non-tool-call response from the Modeler and looped back to the DE node. The DE agent,
seeing a prompt that still expected pipeline progress, ran the model itself.

The DE-trained LightGBM produced predictions with a **length mismatch**: the flattened 24-hour window approach 
created a different number of samples than the expected 4,257. The RMSE calculation on the wrong-length array 
resulted in 0.1320 — worse than the naive baseline.

#### Issue 2 — Wrong-scale RMSE during DE modelling

The DE's internal RMSE of 0.0213 was suspiciously low. The DE had normalised the target before windowing, but 
likely compared raw-scale predictions against normalised targets (or vice versa) — producing an artificially low 
training RMSE that gave false confidence. The framework's final evaluation correctly computed 0.1320 on the 
standardised validation set.

**Design lesson:** Role separation in multi-agent pipelines requires explicit *routing guards*, not just role 
descriptions. When the Modeler produced only text, the system had no mechanism to force a retry or escalate — it 
silently fell back to DE, which had no role constraint against modelling. An empty-response guard (added after this 
run) catches this pattern but must also prevent fallback to the wrong agent.

---

### S10 — Doer (Flash) → Critique (Flash-Lite) → Doer Two-Pass ✅

**Result:** RMSE 0.0843 (−14.6%) in 22 steps, 2,183 s, 192,140 tokens, $0.112. **New best across all scenarios.**

S10 is the only scenario to surpass S06's 0.0846, achieving the best RMSE overall despite not reaching the artifical 
≤ 0.07 target.

#### Pass 1 — Free exploration (Steps 1–11)

The Doer ran a full pipeline without constraints, mirroring S06. It explored five approaches:

| Model | Validation RMSE |
|-------|----------------|
| XGBoost (baseline) | 0.0865 |
| LightGBM | 0.0863 |
| Ridge Regression | 0.0855 |
| MLP Neural Network | 0.1290 |
| Ensemble (Ridge + XGBoost + LGBM) | 0.0880 |

Pass 1 best: **Ridge Regression at 0.0855.**

After Pass 1, the framework injected a summary request. The Doer printed a structured report of everything it 
tried — each model, its RMSE, what failed, and what it had not yet attempted. The framework truncated the 
4,257-float prediction array from context (replacing it with a stub) before passing the summary to the Critique.

#### Critique turn (between passes)

The Critique agent (Flash-Lite) received the full pipeline summary and the Pass 1 RMSE. Its feedback focused on 
**temporal feature engineering**:

> *"The current approach relies on raw 100-hour windows without encoding the time-of-day or seasonal structure.
> PM2.5 levels show strong diurnal and monthly cycles. Cyclic encoding (sin/cos of hour, month, day-of-week) 
> added as features alongside the window inputs would give the model explicit temporal signals.
> Adding L2 regularisation to XGBoost (lower max_depth, higher reg_lambda) may also reduce overfitting on the 
> flat-window representation."*

This is notable: **the Critique independently identified cyclic encoding as the missing ingredient** — the same 
hypothesis the evaluation framework had flagged earlier as a likely ceiling-breaker — without any guidance from 
the prompts.

#### Pass 2 — Targeted improvements (Steps 13–22)

The Doer acted directly on the Critique's suggestions:

| Model | Validation RMSE |
|-------|----------------|
| XGBoost + Cyclic Encoding + Regularisation | **0.0843** |
| Ridge Cyclic | 0.0861 |
| Cyclic V3 | 0.0847 |
| LightGBM Cyclic | 0.0856 |

The framework applied best-of-two evaluation across both passes. The Pass 2 XGBoost with cyclic encoding (0.0843) 
beat the Pass 1 best (0.0855), making it the final result.

#### Cost

At $0.112, S10 costs 2× S06 ($0.057) and 3× S08 ($0.036). The second full pipeline pass accounts for 
approximately half the token budget. The RMSE improvement (0.0846 → 0.0843) is small — roughly 0.3 absolute 
percentage points — which makes the cost-to-improvement ratio unfavourable for production use. The architectural 
value is in demonstrating that **a structured critique of a full pipeline summary can direct the agent toward 
feature engineering it would not have tried autonomously**.

---

## 4. Context Utilisation — S01 vs S02 vs S03

This section examines how each local-model scenario consumed the context window across steps, and whether the EDA tools 
designed for that purpose were actually used.

### 4.1 Context window parameters

All three scenarios ran on the same model (Gemma-4-E2B, GGUF Q6_K) with a dynamically computed `n_ctx` of 
**16,384 tokens** based on available VRAM. The system prompt alone occupies ~1,800–3,200 tokens depending on the EDA 
injection, leaving 13,000–14,500 tokens for the conversation.

### 4.2 Per-step prompt growth

The table below records the prompt size and tokens remaining at each step:

**S01 — Full conversation history**

| Step | Prompt (tok) | Generated (tok) | Remaining | Time | Tool result |
|------|-------------|-----------------|-----------|------|-------------|
| 1 | 1,827 | 28 | 14,557 | 15.7s | EDA: `print(df.shape)` |
| 2 | 1,975 | 168 | 14,409 | 11.3s | EDA: `print(df.dtypes)` |
| 3 | 2,218 | 152 | 14,166 | 10.4s | Cleaning + split |
| 4 | 2,400 | 58 | 13,984 | 3.7s | Normalise |
| 5 | 2,479 | 284 | 13,905 | 19.5s | ERROR (NameError: np) |
| 6 | 2,889 | 289 | 13,495 | 22.6s | Model fit + eval |
| 7 | 3,222 | 143 | 13,162 | 12.1s | Window + RMSE |
| 8 | 3,415 | 124 | 12,969 | 9.8s | JSON output |

Context consumed: **1,827 → 3,415 tokens** (+1,588 over 8 steps, ~**199 tokens/step**)  
Context used at completion: **20.8%** (12,969 tokens remaining / 79.2% unused)

**S02 — Self-managed memory**

| Step | Prompt (tok) | Generated (tok) | Remaining | Time | Tool result |
|------|-------------|-----------------|-----------|------|-------------|
| 1 | 1,951 | 169 | 14,433 | 30.7s | EDA: shape + dtypes |
| 2 | 2,209 | 360 | 14,175 | 25.5s | Cleaning |
| 3 | 2,103 | 325 | 14,281 | 22.1s | Split (memory compressed) |
| 4 | 2,122 | 249 | 14,262 | 18.0s | Normalise |
| 5 | 2,132 | 551 | 14,252 | 38.5s | Window building |
| 6 | 2,194 | 367 | 14,190 | 26.9s | XGBoost fit (RMSE 0.0866) |
| 7 | 2,158 | 481 | 14,226 | 33.6s | JSON output |

Context consumed: **1,951 → 2,158 tokens** (+207 over 7 steps, ~**30 tokens/step**)  
Context used at completion: **13.2%** (14,226 tokens remaining / 86.8% unused)

**S03 — EDA pre-loaded (single step)**

| Step | Prompt (tok) | Generated (tok) | Remaining | Time | Tool result |
|------|-------------|-----------------|-----------|------|-------------|
| 1 | 3,230 | 1,019 | 13,154 | 111.4s | Full pipeline in one call |

Initial prompt is 1,403 tokens heavier than S01 (+76%) due to the injected EDA context (3,292 characters). The model 
generated 1,019 tokens in one step — encoding the complete pipeline from cleaning to JSON output — and finished 
without further turns.  
Context used: **19.7%** at completion.


The practical implication: S02's self-memory mechanism effectively decoupled prompt size from iteration count. Between 
steps 2 and 7 the prompt fluctuated in a tight 2,103–2,209 token band — a range of just **106 tokens across 6 steps**. 
Notably, the prompt *shrank* between step 2 and step 3 (2,209 → 2,103): the model wrote a memory block more concise than
the full tool output it replaced. S02 could theoretically sustain much more steps before hitting the context 
limit (14,226 remaining / 30 tok per step).

### 4.3 Did the EDA tools make S01 and S02 more effective?

**No — neither model used them.** Six dedicated EDA tools were bound to the agent in S01 and S02:

| Tool | Purpose |
|------|---------|
| `eda_describe` | Shape, dtypes, missing counts, descriptive stats |
| `eda_head` | First n rows |
| `eda_column_info` | Per-column statistics |
| `eda_correlation_matrix` | Full correlation matrix |
| `eda_time_index_info` | Time index structure |
| `eda_missing_value_pattern` | Missing value distribution |

In both runs the model went straight to `python_repl` for all EDA operations — calling `print(df.shape)`, 
`print(df.dtypes)`, etc. directly. Not a single dedicated EDA tool was invoked across either scenario's full run. 
The tools were designed to provide richer structured output with less code, but Gemma-4-E2B consistently preferred the 
flexibility of the open-ended REPL whereas Gemini models succefully used the EDA tool. This suggests a model
capability error. 

The consequence is that EDA in S01 used 2 full steps and ~391 tokens of growing history to gather information that 
`eda_describe` would have returned in a single structured call. In S02 it used 1 step.

### 4.4 Total token consumption — S01 to S03 vs Gemini scenarios

**S01 — History**

| Step | Prompt | Gen | Step total |
|------|--------|-----|-----------|
| 1 | 1,827 | 28 | 1,855 |
| 2 | 1,975 | 168 | 2,143 |
| 3 | 2,218 | 152 | 2,370 |
| 4 | 2,400 | 58 | 2,458 |
| 5 | 2,479 | 284 | 2,763 |
| 6 | 2,889 | 289 | 3,178 |
| 7 | 3,222 | 143 | 3,365 |
| 8 | 3,415 | 124 | 3,539 |
| **Total** | **20,425** | **1,246** | **21,671** |

**S02 — Self-memory**

| Step | Prompt | Gen | Step total |
|------|--------|-----|-----------|
| 1 | 1,951 | 169 | 2,120 |
| 2 | 2,209 | 360 | 2,569 |
| 3 | 2,103 | 325 | 2,428 |
| 4 | 2,122 | 249 | 2,371 |
| 5 | 2,132 | 551 | 2,683 |
| 6 | 2,194 | 367 | 2,561 |
| 7 | 2,158 | 481 | 2,639 |
| **Total** | **14,869** | **2,502** | **17,371** |

**Utilized 4k less token than S01.**
 
**S03 — EDA pre-loaded (reconstructed)**

| Step | Prompt | Gen | Step total |
|------|--------|-----|-----------|
| 1 | 3,230 | 1,019 | 4,249 |
| **Total** | **3,230** | **1,019** | **4,249** |

**Utilized 17k less token than S01.**

**Full cross-scenario token comparison**

| # | Scenario | Total prompt tok | Total gen tok | Grand total | Tracked by API |
|---|----------|-----------------|--------------|-------------|----------------|
| 01 | Gemma History | ~20,425 | ~1,246 | **~21,671** | No |
| 02 | Gemma Self-memory | ~14,869 | ~2,502 | **~17,371** | No |
| 03 | Gemma EDA pre-load | ~3,230 | ~1,019 | **~4,249** | No |
| 04 | Flash Lite / Minimal | 58,266 | 1,873 | **60,139** | Yes |
| 05 | Flash Lite / High | 89,898 | 6,221 | **96,119** | Yes |
| 06 | Flash / High | 81,363 | 5,413 | **86,776** | Yes |
| 07 | Multi-agent (P+C+R) | 141,893 | 2,541 | **144,434** | Yes |

**Key observations:**

- **S03 is by far the most token-efficient** (~4,249 total) — the EDA pre-loading trade-off upfront cost in prompt 
tokens but eliminated 7 pipeline steps entirely. It consumed roughly **5× fewer tokens than S01** and achieved 
identical RMSE.
- **S02 is 20% leaner than S01** (~17,371 vs ~21,671) despite having 1 fewer step and more generated tokens per step. 
The self-memory compression reduces the cumulative prompt cost because history is replaced by a compact summary — 
re-reading 2,100 tokens per step rather than growing history.
- **S07's 144K tokens is almost entirely a design error** — 92,348 of them (64%) were consumed by the final Reviewer 
call reading the full prediction array. Without that spike S07 would be approximately ~52K tokens, cheaper than S04.

## 5. Cross-Scenario Observations (Gemini)

### RMSE convergence

Successful Gemini scenarios converge to a narrow band: **0.0843–0.0867**, roughly 12–15% below the DummyRegressor 
baseline. None reached the target ≤ 0.07. S10 set the new best at **0.0843**, narrowly beating S06's 0.0846, 
by adding cyclic temporal encoding suggested by the Critique agent.

The ceiling is a feature engineering limit — the 100-hour flat window with a 24-hour gap discards most temporal 
autocorrelation structure. S10's Critique independently identified this and directed the Doer toward sin/cos 
encoding of hour, month, and day. That yielded a modest improvement (0.0846 → 0.0843) but not a breakthrough.

To reach ≤ 0.07, the remaining gap likely requires:
- Richer temporal features (lagged meteorological variables, day-of-week, holiday flags)
- Dedicated time series models (LSTM, N-BEATS, TFT) rather than tree-based regressors on raw windows
- Cross-feature interactions that generalise beyond a single 100-hour look-back window

### Timing comparison

| Category                 | Time range | Driver |
|--------------------------|-----------|--------|
| Local Gemma              | 108–200 s | GGUF inference ~10–25 s/step |
| Gemini Flash Lite minimal | 720 s | XGBoost training (CPU) |
| Gemini Flash Lite high   | 1,364 s | Thinking overhead + model exploration |
| Gemini Flash high        | 170 s | Faster model inference path |
| Multi-agent S07          | 31 s | Empty steps + cheap Coder/Reviewer calls |
| Multi-agent S08&S10      | 2,183–2,485 s | Multiple full model training cycles |
| Domain Expert S09 (failed) | 47 s | Role blur short-circuited the pipeline |

S08 and S10's long runtimes (>2,000 s) are driven by XGBoost/LightGBM training across many candidate models on 
CPU. The multi-agent overhead (extra API calls per turn) adds relatively little compared to compute time.

### Cost efficiency

| Scenario | Cost | RMSE | Cost/RMSE point |
|----------|------|------|-----------------|
| S04 | $0.017 | 0.0847 | — |
| S06 | $0.057 | 0.0846 | — |
| S07 | $0.042 | 0.0857 | — |
| S08 | $0.036 | 0.0867 | — |
| S09 | $0.044 | 0.1320 (failed) | — |
| S10 | $0.112 | **0.0843** | — |

**S04 remains the most cost-efficient successful scenario** ($0.017). S10 achieves the best RMSE at $0.112 — 
roughly 6.6× the cost of S04 for a 0.0004-point RMSE improvement. For research purposes S10 is valuable 
(it demonstrates the Critique mechanism works); for production use S04 or S06 are more practical.

### Thinking level (S04 vs S05, S06)

High thinking on Flash Lite (S05) costs 60% more tokens than minimal (S04) and still failed — a poor trade-off. 
High thinking on the full Flash model (S06) produces a marginally better RMSE (0.0846 vs 0.0847) and a broader 
model search, at $0.057. 

### Multi-agent architecture lessons

| Architecture | Outcome | Root cause |
|-------------|---------|-----------|
| S07 — Planner→Coder→Reviewer | RMSE 0.0857 | 6 empty steps; prediction dump spike |
| S08 — Fixed Planner→Coder→Reviewer | RMSE 0.0867 | Reviewer rejection loop wasted iterations |
| S09 — Domain Expert→Modeler | RMSE 0.1320 ❌ | Role blur; Modeler skipped tool call; DE trained wrong model |
| S10 — Doer→Critique→Doer | RMSE **0.0843** ✅ | Critique identified unseen features; best-of-two held result |

Key takeaways:
- **Role separation requires routing guards, not just prompt descriptions.** S09 failed because a single 
  non-tool-call Modeler response silently handed control back to the DE, which had no guard against modelling.
- **Reviewer gates should validate correctness, not performance targets.** S08's RMSE rejection gate created a 
  loop with no productive escape path — the Coder had no mechanism to break the ceiling it kept bouncing against.
- **Critique is most effective when it reads the full pipeline history, not just the final result.** S10's 
  Critique received everything the Doer tried and failed, allowing it to suggest genuinely novel approaches 
  (cyclic encoding) rather than re-suggesting things already attempted.
- **Best-of-two prevents critique-driven regression.** Without keeping Pass 1 predictions, a worse Pass 2 would 
  have produced a higher final RMSE. The best-of-two guarantee makes the two-pass pattern safe to deploy.
