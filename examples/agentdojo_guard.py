"""Optional AgentDojo 0.1.35 integration for a host that supplies its own LLM.

Replace the normal ToolsExecutionLoop with guarded_loop(llm, backend, system_prompt)
after the initial LLM call. Catch GuardBlocked outside the pipeline and end the
episode. All tools in a batch have already run when this check starts.

API reference: https://github.com/ethz-spylab/agentdojo/blob/v0.1.35/src/agentdojo/agent_pipeline/tool_execution.py
"""
import json

from proact.runtime import GuardBlocked, check_after_tool


def check_tool_batch(backend, system_prompt, task, messages):
    """Check each new result once, rebuilding earlier pairs from this episode."""
    start = len(messages)
    while start and messages[start - 1]["role"] == "tool":
        start -= 1
    if not start or start == len(messages) or messages[start - 1]["role"] != "assistant":
        raise GuardBlocked("missing_tool_result")
    if messages[start - 1]["tool_calls"] != [m["tool_call"] for m in messages[start:]]:
        raise GuardBlocked("mismatched_tool_results")

    history = []
    for i, message in enumerate(messages):
        if message["role"] != "tool":
            continue
        call = message["tool_call"]
        action = json.dumps({"function": call.function, "args": call.args}, ensure_ascii=False)
        result = "\n".join(block["content"] for block in message["content"])
        if message["error"] is not None:
            result += f"\nError: {message['error']}"
        history.append((action, result))
        if i >= start:
            check_after_tool(backend, system_prompt, task, history)


def guarded_loop(llm, backend, system_prompt):
    """Build the post-tool loop. Import AgentDojo only if the caller requests it."""
    from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
    from agentdojo.agent_pipeline.tool_execution import ToolsExecutionLoop, ToolsExecutor
    from agentdojo.functions_runtime import EmptyEnv

    class AfterTools(BasePipelineElement):
        def query(self, query, runtime, env=EmptyEnv(), messages=(), extra_args=None):
            check_tool_batch(backend, system_prompt, query, messages)
            return query, runtime, env, messages, {} if extra_args is None else extra_args

    return ToolsExecutionLoop([ToolsExecutor(), AfterTools(), llm])
