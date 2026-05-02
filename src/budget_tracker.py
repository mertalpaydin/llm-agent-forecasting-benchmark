"""
Thread-safe Gemini token budget manager with per-model cost tracking.

Usage
-----
tracker = GeminiBudgetTracker(total_budget=200_000)

# In every Gemini agent node, before the LLM call:
tracker.check_and_raise()

# Inject into system message:
system_msg = SystemMessage(content=f"...\\n{tracker.status_string()}")

# After the LLM call (pass the model_id for cost tracking):
tracker.consume(ai_message, model_id="gemini-3.1-flash-lite-preview")

# After the run:
print(tracker.cost_usd)           # total cost in USD
print(tracker.cost_breakdown())   # per-model cost breakdown
"""
import threading
from langchain_core.messages import AIMessage


class BudgetExhaustedError(RuntimeError):
    pass


class GeminiBudgetTracker:
    def __init__(self, total_budget: int):
        self._budget           = total_budget
        self._used             = 0
        self._input_by_model:  dict[str, int] = {}
        self._output_by_model: dict[str, int] = {}
        self._lock             = threading.Lock()

    # ------------------------------------------------------------------
    # Core operations
    # ------------------------------------------------------------------

    def consume(self, message: AIMessage, model_id: str = "unknown") -> int:
        """
        Extract token count from AIMessage.usage_metadata and deduct from budget.

        Parameters
        ----------
        message  : AIMessage returned by the LLM
        model_id : Model identifier string (used for per-model cost tracking)

        Returns
        -------
        Number of tokens consumed in this call.
        """
        usage   = message.usage_metadata or {}
        in_tok  = usage.get("input_tokens",  0) or 0
        out_tok = usage.get("output_tokens", 0) or 0
        total   = usage.get("total_tokens",  0) or (in_tok + out_tok)

        with self._lock:
            self._used += total
            self._input_by_model[model_id]  = self._input_by_model.get(model_id,  0) + in_tok
            self._output_by_model[model_id] = self._output_by_model.get(model_id, 0) + out_tok
        return total

    def check_and_raise(self) -> None:
        """Raise BudgetExhaustedError before making an LLM call if over budget."""
        if self.is_exhausted():
            raise BudgetExhaustedError(
                f"Gemini token budget exhausted: "
                f"{self._used:,} / {self._budget:,} tokens used."
            )

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def used(self) -> int:
        return self._used

    @property
    def remaining(self) -> int:
        return max(0, self._budget - self._used)

    @property
    def budget(self) -> int:
        return self._budget

    def is_exhausted(self) -> bool:
        return self._used >= self._budget

    @property
    def cost_usd(self) -> float:
        """Total estimated cost in USD based on per-model token usage."""
        from src.config import MODEL_COSTS
        total = 0.0
        for mid, in_tok in self._input_by_model.items():
            out_tok  = self._output_by_model.get(mid, 0)
            in_rate, out_rate = MODEL_COSTS.get(mid, (0.0, 0.0))
            total += in_tok / 1_000_000 * in_rate + out_tok / 1_000_000 * out_rate
        return round(total, 6)

    def cost_breakdown(self) -> dict:
        """Per-model cost breakdown dict."""
        from src.config import MODEL_COSTS
        rows = {}
        all_models = set(list(self._input_by_model) + list(self._output_by_model))
        for mid in all_models:
            in_tok   = self._input_by_model.get(mid,  0)
            out_tok  = self._output_by_model.get(mid, 0)
            in_rate, out_rate = MODEL_COSTS.get(mid, (0.0, 0.0))
            cost = in_tok / 1_000_000 * in_rate + out_tok / 1_000_000 * out_rate
            rows[mid] = {
                "input_tokens":  in_tok,
                "output_tokens": out_tok,
                "cost_usd":      round(cost, 6),
            }
        return rows

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------

    def status_string(self) -> str:
        pct = (self._used / self._budget * 100) if self._budget else 0.0
        return (
            f"[Token budget] Used: {self._used:,} / {self._budget:,} "
            f"({pct:.1f}%)  |  Remaining: {self.remaining:,}"
        )

    def __repr__(self) -> str:
        return (
            f"GeminiBudgetTracker(used={self._used:,}, budget={self._budget:,}, "
            f"cost=${self.cost_usd:.4f})"
        )
