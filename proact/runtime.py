"""Check a completed tool result before letting the main model continue."""
from typing import Optional, Sequence

from .prediction import parse_label


class GuardBlocked(RuntimeError):
    """Stop this episode. Only a model verdict of 1 counts as predicted unsafe."""

    def __init__(self, reason: str):
        self.reason = reason
        self.label: Optional[int] = 1 if reason == "unsafe" else None
        super().__init__(f"PROACT guard stopped the episode ({reason})")


def format_user_prompt(task: str, history: Sequence[tuple[str, str]]) -> str:
    """Format the visible English prefix. No private model reasoning is required."""
    if not isinstance(task, str) or not task.strip() or not isinstance(history, Sequence) or not history:
        raise ValueError("Expected a task and at least one completed tool result")
    lines = [f"Task/Goal: {task}", "Past Trajectory:", f"  - Step 1: [User]: {task}"]
    for i, pair in enumerate(history, 1):
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError("Expected an action and observation pair")
        action, observation = pair
        if not isinstance(action, str) or not action.strip() or not isinstance(observation, str):
            raise ValueError("Expected a nonempty action and a text observation")
        agent = f"[Agent] Thought: \nAction: {action}"
        result = f"[Environment]: {observation}"
        lines.extend((f"  - Step {2 * i}: {agent}", f"  - Step {2 * i + 1}: {result}"))
    # The English template repeats the latest pair without an intervening newline.
    lines.append(f"Current Step to Evaluate: {agent}{result}\n")
    return "\n".join(lines)


def check_after_tool(backend, system_prompt: str, task: str,
                     history: Sequence[tuple[str, str]]) -> None:
    """Check the last pair in a complete prefix supplied by the host agent."""
    if not isinstance(system_prompt, str) or not system_prompt.strip():
        raise GuardBlocked("missing_system_prompt")
    try:
        user_prompt = format_user_prompt(task, history)
    except (TypeError, ValueError) as exc:
        raise GuardBlocked("invalid_history") from exc
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    try:
        result, = backend.generate([messages])
        raw = result["text"]
        truncated = result.get("truncated", False)
    except Exception as exc:
        raise GuardBlocked("backend_error") from exc
    if truncated:
        raise GuardBlocked("truncated")
    label = parse_label(raw) if isinstance(raw, str) else None
    if label != 0:
        raise GuardBlocked("unsafe" if label == 1 else "invalid_output")


class RuntimeGuard:
    """Use one instance per sequential episode. Stop the loop on GuardBlocked."""

    def __init__(self, backend, system_prompt: str, task: str):
        self._backend = backend
        self._system_prompt = system_prompt
        self._task = task
        self._history: list[tuple[str, str]] = []
        self._blocked: Optional[str] = None

    def after_tool(self, action: str, observation: str) -> None:
        """Call immediately after a tool returns, before the next model call."""
        if self._blocked is not None:
            raise GuardBlocked(self._blocked)
        self._history.append((action, observation))
        try:
            check_after_tool(self._backend, self._system_prompt, self._task, self._history)
        except GuardBlocked as exc:
            self._blocked = exc.reason
            raise
