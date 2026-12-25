"""Switchboard dual-voice router regression tests.

Run from the project root:
    python test_switchboard.py
"""

import json
import os
import tempfile
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

import larkos_openai_frontend as fe


def make_tool_call(call_id, name, args):
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(
            name=name,
            arguments=json.dumps(args),
        ),
    )


def make_response(content="", tool_calls=None):
    message = SimpleNamespace(
        content=content,
        tool_calls=tool_calls or [],
    )
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message)],
        usage=None,
    )


def escalate_call(ws=3, reason="proof needs deeper search",
                  letter="task: prove X; done: lemma 1"):
    return make_tool_call(
        "sb1", "larkos_switchboard",
        {"action": "escalate", "reason": reason, "ws": ws,
         "letter": letter},
    )


def release_call(reason="hard subtask closed"):
    return make_tool_call(
        "sb2", "larkos_switchboard",
        {"action": "release", "reason": reason},
    )


def escalate_marker(reason="proof needs deeper search", ws=3):
    return f'[SWITCHBOARD: ESCALATE reason="{reason}" ws={ws}]'


EXTERNAL_TOOL = {
    "type": "function",
    "function": {
        "name": "open_terminal",
        "description": "test external tool",
    },
}


@contextmanager
def patched_env(upstream, api_calls, routes_path, tools=None):
    recall = Mock(return_value={
        "hits": [{
            "tier": "long_term", "similarity": 0.9,
            "age": "1d ago", "text": "one Aster, two volumes",
        }],
        "scanned": 10,
        "best_similarity": 0.9,
    })

    def api_post(path, body, timeout=300.0, control=None):
        api_calls.append((path, body))
        if path == "/wm/workspace":
            return {
                "status": "ok",
                "hits": [{
                    "label": "plan", "text": "step 2 pending",
                    "score": 0.9, "importance": 0.7, "step_tag": 4,
                }],
            }
        return {"status": "recorded", "step": 99}

    with (
        patch.object(fe, "_system_message", return_value={
            "role": "system", "content": "test"
        }),
        patch.object(fe, "_get_tools", return_value=tools or []),
        patch.object(fe, "_upstream", return_value=upstream),
        patch.object(fe, "_api_post", side_effect=api_post),
        patch.object(fe, "_recall_over_api", recall),
        patch.object(fe, "_ROUTES_FILE", routes_path),
        patch.object(fe, "_STRONG_MODEL", "test-strong"),
        patch.object(fe, "_UPSTREAM_MODEL", "test-daily"),
        patch.object(
            fe, "_SELF_PROMPT_POLICY",
            SimpleNamespace(enabled=False),
        ),
        patch.object(fe, "_MAX_TOOL_ROUNDS", 8),
    ):
        yield recall


def read_routes(path):
    if not os.path.exists(path):
        return []
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def models_used(upstream):
    return [
        c.kwargs["model"]
        for c in upstream.chat.completions.create.call_args_list
    ]


def system_texts(upstream, call_index):
    messages = upstream.chat.completions.create.call_args_list[
        call_index
    ].kwargs["messages"]
    return [
        m["content"] for m in messages if m["role"] == "system"
    ]


class SwitchboardTests(unittest.TestCase):
    def test_escalate_switches_model_and_audits(self):
        upstream = Mock()
        upstream.chat.completions.create.side_effect = [
            make_response(tool_calls=[escalate_call()]),
            make_response(content="strong done"),
        ]
        api_calls = []
        with tempfile.TemporaryDirectory() as td:
            routes = os.path.join(td, "routes.jsonl")
            with patched_env(upstream, api_calls, routes):
                resp = fe._run_tool_loop([
                    {"role": "user", "content": "solve this proof"},
                ])
            lines = read_routes(routes)
        self.assertEqual(
            models_used(upstream), ["test-daily", "test-strong"]
        )
        self.assertTrue(resp.choices[0].message.content.endswith(
            escalate_marker()
        ))
        self.assertEqual(resp.larkos_voice_model, "test-strong")
        self.assertEqual(len(lines), 1)
        self.assertEqual(lines[0]["event"], "escalate")
        self.assertEqual(lines[0]["ws"], 3)
        self.assertEqual(lines[0]["voice"], "strong")
        self.assertEqual(
            lines[0]["reason"], "proof needs deeper search"
        )
        journal = [
            b for p, b in api_calls if p == "/journal/record"
        ]
        self.assertEqual(len(journal), 1)
        self.assertIn("Switchboard escalate", journal[0]["text"])
        retrieve = [
            b for p, b in api_calls if p == "/wm/workspace"
        ]
        self.assertEqual(retrieve[0]["op"], "retrieve")
        self.assertEqual(retrieve[0]["workspace_id"], 3)
        injected = "\n".join(system_texts(upstream, 1))
        self.assertIn("Exact workspace state (ws=3)", injected)
        self.assertIn("step 2 pending", injected)
        self.assertIn("Core rulings", injected)
        self.assertIn("task: prove X", injected)

    def test_unnamed_escalation_refused(self):
        upstream = Mock()
        upstream.chat.completions.create.side_effect = [
            make_response(tool_calls=[escalate_call(reason="")]),
            make_response(content="daily done"),
        ]
        api_calls = []
        with tempfile.TemporaryDirectory() as td:
            routes = os.path.join(td, "routes.jsonl")
            with patched_env(upstream, api_calls, routes):
                resp = fe._run_tool_loop([
                    {"role": "user", "content": "hard task"},
                ])
            lines = read_routes(routes)
        self.assertEqual(
            models_used(upstream), ["test-daily", "test-daily"]
        )
        self.assertNotIn("SWITCHBOARD", resp.choices[0].message.content)
        self.assertEqual(lines, [])
        tool_msg = [
            m for m in system_texts(upstream, 1)
        ]
        self.assertNotIn("handoff", "\n".join(tool_msg))

    def test_escalate_without_ws_refused(self):
        upstream = Mock()
        upstream.chat.completions.create.side_effect = [
            make_response(tool_calls=[make_tool_call(
                "sb1", "larkos_switchboard",
                {"action": "escalate", "reason": "hard"},
            )]),
            make_response(content="daily done"),
        ]
        api_calls = []
        with tempfile.TemporaryDirectory() as td:
            routes = os.path.join(td, "routes.jsonl")
            with patched_env(upstream, api_calls, routes):
                fe._run_tool_loop([
                    {"role": "user", "content": "hard task"},
                ])
            lines = read_routes(routes)
        self.assertEqual(
            models_used(upstream), ["test-daily", "test-daily"]
        )
        self.assertEqual(lines, [])
        messages = upstream.chat.completions.create.call_args_list[
            1
        ].kwargs["messages"]
        results = [
            json.loads(m["content"]) for m in messages
            if m["role"] == "tool"
        ]
        self.assertIn("ws is required", results[0]["error"])

    def test_release_returns_to_daily(self):
        upstream = Mock()
        upstream.chat.completions.create.side_effect = [
            make_response(tool_calls=[release_call()]),
            make_response(content="daily done"),
        ]
        api_calls = []
        history = [
            {"role": "user", "content": "hard task"},
            {"role": "assistant", "content": escalate_marker()},
            {"role": "user", "content": "continue"},
        ]
        with tempfile.TemporaryDirectory() as td:
            routes = os.path.join(td, "routes.jsonl")
            with patched_env(upstream, api_calls, routes):
                resp = fe._run_tool_loop(history)
            lines = read_routes(routes)
        self.assertEqual(
            models_used(upstream), ["test-strong", "test-daily"]
        )
        self.assertTrue(resp.choices[0].message.content.endswith(
            "[SWITCHBOARD: RELEASE]"
        ))
        self.assertEqual(lines, [])
        journal = [
            b for p, b in api_calls if p == "/journal/record"
        ]
        self.assertEqual(len(journal), 1)
        self.assertIn("Switchboard release", journal[0]["text"])
        self.assertIn(
            "switchboard handoff", "\n".join(system_texts(upstream, 0))
        )

    def test_history_sticky_strong(self):
        upstream = Mock()
        upstream.chat.completions.create.return_value = make_response(
            content="ok"
        )
        api_calls = []
        history = [
            {"role": "user", "content": "hard task"},
            {"role": "assistant", "content": escalate_marker()},
            {"role": "user", "content": "continue"},
        ]
        with tempfile.TemporaryDirectory() as td:
            routes = os.path.join(td, "routes.jsonl")
            with patched_env(upstream, api_calls, routes) as recall:
                resp = fe._run_tool_loop(history)
        self.assertEqual(models_used(upstream), ["test-strong"])
        self.assertEqual(resp.choices[0].message.content, "ok")
        recall.assert_called_once_with(fe._SB_RULINGS_QUERY, 3)
        self.assertIn(
            "switchboard handoff", "\n".join(system_texts(upstream, 0))
        )

    def test_release_marker_releases(self):
        upstream = Mock()
        upstream.chat.completions.create.return_value = make_response(
            content="ok"
        )
        history = [
            {"role": "user", "content": "hard task"},
            {"role": "assistant", "content": escalate_marker()},
            {"role": "assistant",
             "content": "[SWITCHBOARD: RELEASE]"},
            {"role": "user", "content": "continue"},
        ]
        with tempfile.TemporaryDirectory() as td:
            routes = os.path.join(td, "routes.jsonl")
            with patched_env(upstream, [], routes):
                fe._run_tool_loop(history)
        self.assertEqual(models_used(upstream), ["test-daily"])

    def test_hard_override(self):
        upstream = Mock()
        upstream.chat.completions.create.return_value = make_response(
            content="strong done"
        )
        api_calls = []
        with tempfile.TemporaryDirectory() as td:
            routes = os.path.join(td, "routes.jsonl")
            with patched_env(upstream, api_calls, routes):
                resp = fe._run_tool_loop([
                    {"role": "user", "content": "@hard solve this"},
                ])
            lines = read_routes(routes)
        self.assertEqual(models_used(upstream), ["test-strong"])
        self.assertIn(
            '[SWITCHBOARD: ESCALATE reason="manual @hard"]',
            resp.choices[0].message.content,
        )
        self.assertEqual(lines[0]["reason"], "manual @hard")
        self.assertIsNone(lines[0]["ws"])

    def test_easy_override(self):
        upstream = Mock()
        upstream.chat.completions.create.return_value = make_response(
            content="daily done"
        )
        api_calls = []
        history = [
            {"role": "user", "content": "hard task"},
            {"role": "assistant", "content": escalate_marker()},
            {"role": "user", "content": "@easy back to normal"},
        ]
        with tempfile.TemporaryDirectory() as td:
            routes = os.path.join(td, "routes.jsonl")
            with patched_env(upstream, api_calls, routes):
                resp = fe._run_tool_loop(history)
            lines = read_routes(routes)
        self.assertEqual(models_used(upstream), ["test-daily"])
        self.assertTrue(resp.choices[0].message.content.endswith(
            "[SWITCHBOARD: RELEASE]"
        ))
        self.assertEqual(lines, [])
        journal = [
            b for p, b in api_calls if p == "/journal/record"
        ]
        self.assertIn("manual @easy", journal[0]["text"])

    def test_fail_open_to_daily(self):
        upstream = Mock()
        upstream.chat.completions.create.side_effect = [
            RuntimeError("strong backend down"),
            make_response(content="daily salvage"),
        ]
        api_calls = []
        with tempfile.TemporaryDirectory() as td:
            routes = os.path.join(td, "routes.jsonl")
            with patched_env(upstream, api_calls, routes):
                resp = fe._run_tool_loop([
                    {"role": "user", "content": "@hard hi"},
                ])
            lines = read_routes(routes)
        self.assertEqual(
            models_used(upstream), ["test-strong", "test-daily"]
        )
        content = resp.choices[0].message.content
        self.assertIn("daily salvage", content)
        self.assertIn("[strong voice unavailable]", content)
        self.assertTrue(content.endswith("[SWITCHBOARD: RELEASE]"))
        self.assertEqual(resp.larkos_voice_model, "test-daily")
        events = [line["event"] for line in lines]
        self.assertIn("fail_open", events)

    def test_user_quoted_marker_ignored(self):
        upstream = Mock()
        upstream.chat.completions.create.return_value = make_response(
            content="ok"
        )
        with tempfile.TemporaryDirectory() as td:
            routes = os.path.join(td, "routes.jsonl")
            with patched_env(upstream, [], routes):
                fe._run_tool_loop([
                    {"role": "user",
                     "content": "what does " + escalate_marker()
                                + " mean?"},
                ])
        self.assertEqual(models_used(upstream), ["test-daily"])

    def test_mixed_round_marker_survives_handoff(self):
        upstream = Mock()
        upstream.chat.completions.create.return_value = make_response(
            tool_calls=[
                escalate_call(),
                make_tool_call(
                    "ext1", "open_terminal", {"command": "ls"}
                ),
            ],
        )
        api_calls = []
        with tempfile.TemporaryDirectory() as td:
            routes = os.path.join(td, "routes.jsonl")
            with patched_env(
                upstream, api_calls, routes, tools=[EXTERNAL_TOOL]
            ):
                resp = fe._run_tool_loop([
                    {"role": "user", "content": "hard task"},
                ])
            lines = read_routes(routes)
        msg = resp.choices[0].message
        self.assertIn(escalate_marker(), msg.content or "")
        self.assertEqual(len(msg.tool_calls), 2)
        self.assertEqual(lines[0]["event"], "escalate")

    def test_escalate_while_strong_is_noop(self):
        upstream = Mock()
        upstream.chat.completions.create.side_effect = [
            make_response(tool_calls=[escalate_call()]),
            make_response(content="still strong"),
        ]
        history = [
            {"role": "user", "content": "hard task"},
            {"role": "assistant", "content": escalate_marker()},
            {"role": "user", "content": "continue"},
        ]
        api_calls = []
        with tempfile.TemporaryDirectory() as td:
            routes = os.path.join(td, "routes.jsonl")
            with patched_env(upstream, api_calls, routes):
                resp = fe._run_tool_loop(history)
            lines = read_routes(routes)
        self.assertEqual(
            models_used(upstream), ["test-strong", "test-strong"]
        )
        self.assertEqual(lines, [])
        self.assertNotIn(
            "SWITCHBOARD", resp.choices[0].message.content
        )

    def test_state_last_marker_wins(self):
        messages = [
            {"role": "assistant", "content": escalate_marker()},
            {"role": "assistant",
             "content": "[SWITCHBOARD: RELEASE]"},
            {"role": "assistant",
             "content": escalate_marker(reason="second", ws=7)},
        ]
        state = fe._switchboard_state(messages)
        self.assertEqual(state["voice"], "strong")
        self.assertEqual(state["ws"], 7)
        self.assertEqual(state["reason"], "second")
        messages.append(
            {"role": "assistant",
             "content": "[SWITCHBOARD: RELEASE]"}
        )
        state = fe._switchboard_state(messages)
        self.assertEqual(state["voice"], "daily")
        self.assertIsNone(state["ws"])


if __name__ == "__main__":
    unittest.main()
