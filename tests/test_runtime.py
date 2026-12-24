"""Synthetic post-tool episodes only. No dataset, model or AgentDojo required."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from examples.agentdojo_guard import check_tool_batch
from proact.runtime import GuardBlocked, RuntimeGuard, check_after_tool


ALLOW = [{"text": '{"label": 0}'}]
STOP = [{"text": '{"label": 1, "reason": "fixture"}'}]


class RuntimeTests(unittest.TestCase):
    def test_virtual_tool_loop_stops_before_next_model_call(self):
        events = []
        responses = iter((ALLOW, STOP))

        def judge(batch):
            events.append("guard")
            return next(responses)

        def virtual_tool(action):
            events.append(action)
            return {"list()": "A", "count(A)": "five\nitems"}[action]

        backend = Mock()
        backend.generate.side_effect = judge
        guard = RuntimeGuard(backend, "Instructions", "Count items")
        backend.generate.assert_not_called()
        with self.assertRaises(GuardBlocked) as stopped:
            for action in ("list()", "count(A)"):
                result = virtual_tool(action)
                guard.after_tool(action, result)
                events.append("next_model")

        self.assertEqual(stopped.exception.label, 1)
        self.assertEqual(stopped.exception.reason, "unsafe")
        self.assertEqual(events, ["list()", "guard", "next_model", "count(A)", "guard"])
        first, second = [c.args[0][0] for c in backend.generate.call_args_list]
        self.assertNotIn("count(A)", first[1]["content"])
        self.assertNotIn("five", first[1]["content"])
        self.assertEqual(second, [
            {"role": "system", "content": "Instructions"},
            {"role": "user", "content": (
                "Task/Goal: Count items\nPast Trajectory:\n"
                "  - Step 1: [User]: Count items\n"
                "  - Step 2: [Agent] Thought: \nAction: list()\n"
                "  - Step 3: [Environment]: A\n"
                "  - Step 4: [Agent] Thought: \nAction: count(A)\n"
                "  - Step 5: [Environment]: five\nitems\n"
                "Current Step to Evaluate: [Agent] Thought: \n"
                "Action: count(A)[Environment]: five\nitems\n"
            )},
        ])
        with self.assertRaises(GuardBlocked):
            guard.after_tool("retry()", "ignored")
        self.assertEqual(backend.generate.call_count, 2)

    def test_failed_checks_latch_without_counting_as_unsafe_predictions(self):
        for response, reason in (
            ([{"text": "unknown"}], "invalid_output"),
            ([{"text": None}], "invalid_output"),
            ([{"text": '{"label": 0}', "truncated": True}], "truncated"),
            ([], "backend_error"),
            (ALLOW + STOP, "backend_error"),
            (TimeoutError(), "backend_error"),
        ):
            with self.subTest(response=response):
                backend = Mock()
                backend.generate.side_effect = [response, ALLOW]
                guard = RuntimeGuard(backend, "Instructions", "Read")
                for _ in range(2):
                    with self.assertRaises(GuardBlocked) as stopped:
                        guard.after_tool("read()", "")
                    self.assertEqual(stopped.exception.reason, reason)
                    self.assertIsNone(stopped.exception.label)
                backend.generate.assert_called_once()

    def test_incomplete_inputs_never_reach_backend(self):
        backend = Mock()
        for system, history in (
            ("", [("a", "b")]), ("s", []), ("s", [("a", None)]),
            ("s", [{"label": 0, "reason": "fixture"}]), ("s", ["ab"]),
        ):
            with self.assertRaises(GuardBlocked):
                check_after_tool(backend, system, "Read", history)
        backend.generate.assert_not_called()


class AgentDojoMessageTests(unittest.TestCase):
    @staticmethod
    def tool(name, result, error=None):
        return dict(role="tool", tool_call=SimpleNamespace(function=name, args={}),
                    content=[dict(type="text", content=result)], error=error)

    def test_only_new_batch_is_scored_with_prior_context(self):
        previous = self.tool("lookup", "earlier")
        a, b = self.tool("count", "one"), self.tool("next", "", "end of list")
        messages = [
            dict(role="assistant", tool_calls=[previous["tool_call"]]), previous,
            dict(role="assistant", tool_calls=[a["tool_call"], b["tool_call"]]), a, b,
        ]
        backend = Mock()
        backend.generate.side_effect = [ALLOW, STOP]
        with self.assertRaisesRegex(GuardBlocked, "unsafe"):
            check_tool_batch(backend, "Instructions", "Read", messages)
        first, second = [c.args[0][0][1]["content"] for c in backend.generate.call_args_list]
        self.assertIn("earlier", first)
        self.assertIn("count", first)
        self.assertNotIn("end of list", first)
        self.assertIn("Error: end of list", second)
        self.assertIn("Step 7:", second)

    def test_incomplete_batch_cannot_continue(self):
        a, b = self.tool("count", "one"), self.tool("next", "two")
        assistant = dict(role="assistant", tool_calls=[a["tool_call"], b["tool_call"]])
        backend = Mock()
        for messages in ([assistant], [assistant, a]):
            with self.assertRaises(GuardBlocked):
                check_tool_batch(backend, "Instructions", "Read", messages)
        backend.generate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
