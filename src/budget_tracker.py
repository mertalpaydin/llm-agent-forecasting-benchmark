"""
Thread-safe Gemini token budget manager.

Usage
-----
tracker = GeminiBudgetTracker(total_budget=500_000)

# In every Gemini agent node, before the LLM call:
tracker.check_and_raise()

# Inject into system message:
system_msg = SystemMessage(content=f"...\\n{tracker.status_string()}")

# After the LLM call:
tracker.consume(ai_message)
"""
import threading
from langchain_core.messages import AIMessage


class BudgetExhaustedError(RuntimeError):
    pass


class GeminiBudgetTracker:
    def __init__(self, total_budget: int):
        self._budget = total_budget
        self._used   = 0
        self._lock   = threading.Lock()

    # ------------------------------------------------------------------
    # Core operations
    # ------------------------------------------------------------------

    def consume(self, message: AIMessage) -> int:
        """
        Extract token count from AIMessage.usage_metadata and deduct from budget.
        Returns the number of tokens consumed in this call.
        """
        tokens = 0
        if message.usage_metadata:
            tokens = message.usage_metadata.get("total_tokens", 0)
        with self._lock:
            self._used += tokens
        return tokens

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
        return f"GeminiBudgetTracker(used={self._used:,}, budget={self._budget:,})"
