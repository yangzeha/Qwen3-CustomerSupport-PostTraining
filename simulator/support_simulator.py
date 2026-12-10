"""Small adapter around the frozen local order-tool implementation."""
from final_t5.evaluate import run_call
from v2.tools import validate_call, execute, render_answer


class SupportEnvironment:
    """Read-only deterministic simulation; cancel is recorded, never external."""
    def __init__(self, orders):
        self.orders = orders

    def step(self, call):
        is_refusal = isinstance(call, dict) and call.get("tool") == "refuse_request"
        valid, reason = validate_call(call) if not is_refusal else (True, "ok")
        if not valid:
            return {"ok": False, "error": reason}, None
        observation, answer = run_call(call, self.orders)
        return observation, answer


__all__ = ["SupportEnvironment", "validate_call", "execute", "render_answer"]
