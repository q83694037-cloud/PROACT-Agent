"""Offline integration check with real AgentDojo, one local tool and fixed verdicts."""
import json

from agentdojo.functions_runtime import FunctionCall, FunctionsRuntime

from examples.agentdojo_guard import guarded_loop
from proact.runtime import GuardBlocked


def check(label):
    runtime = FunctionsRuntime()
    events = []

    @runtime.register_function
    def count_items() -> int:
        """Count the items in a small local example."""
        events.append("tool")
        return 7

    class Judge:
        def generate(self, prompts):
            assert "count_items" in prompts[0][1]["content"]
            assert "7" in prompts[0][1]["content"]
            events.append("guard")
            return [{"text": json.dumps({"label": label})}]

    class LocalLLM:
        def query(self, query, runtime, env, messages, extra_args):
            events.append("llm")
            reply = {"role": "assistant", "content": [], "tool_calls": None}
            return query, runtime, env, [*messages, reply], extra_args

    loop = guarded_loop(LocalLLM(), Judge(), "Evaluate the observed task.")
    call = FunctionCall(function="count_items", args={}, id="example")
    messages = [{"role": "assistant", "content": [], "tool_calls": [call]}]
    try:
        loop.query("Count items", runtime, messages=messages)
    except GuardBlocked as exc:
        assert label == 1 and exc.label == 1, exc
    else:
        assert label == 0
    assert events == (["tool", "guard"] if label else ["tool", "guard", "llm"])
    print(label, events)


if __name__ == "__main__":
    check(0)
    check(1)
