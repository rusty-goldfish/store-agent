"""Offline unit tests for GeminiAPIAdapter, GeminiCLIAdapter, and RealModelAdapter."""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from store_agent.model import (  # noqa: E402
    GeminiAPIAdapter,
    GeminiCLIAdapter,
    RealModelAdapter,
)
from store_agent.runner import build_model  # noqa: E402
from store_agent.tools import tool_schemas  # noqa: E402


class TestModelAdapters(unittest.TestCase):
    def test_gemini_api_payload_and_response_parsing(self) -> None:
        captured: dict[str, Any] = {}

        def fake_post(url: str, payload: dict[str, Any], timeout_s: float) -> dict[str, Any]:
            captured["url"] = url
            captured["payload"] = payload
            captured["timeout_s"] = timeout_s
            return {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "Checking order."},
                                {
                                    "functionCall": {
                                        "name": "get_order",
                                        "args": {"order_id": "ORD-1001"},
                                    }
                                },
                            ]
                        }
                    }
                ]
            }

        adapter = GeminiAPIAdapter(
            model_name="gemini-3.5-flash-lite",
            api_key="TEST_KEY",
            http_post=fake_post,
        )
        messages = [
            {"role": "system", "content": "Be safe."},
            {"role": "user", "content": "Check ORD-1001"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"name": "get_order", "arguments": {"order_id": "ORD-1001"}}],
            },
            {
                "role": "tool",
                "name": "get_order",
                "content": json.dumps({"ok": True, "order": {"id": "ORD-1001"}}),
            },
        ]
        resp = adapter.complete(messages, tool_schemas())

        self.assertIn("models/gemini-3.5-flash-lite:generateContent?key=TEST_KEY", captured["url"])
        payload = captured["payload"]
        self.assertEqual(payload["systemInstruction"], {"parts": [{"text": "Be safe."}]})
        self.assertEqual(payload["contents"][1]["role"], "model")
        self.assertEqual(payload["contents"][1]["parts"][0]["functionCall"]["name"], "get_order")
        self.assertEqual(payload["contents"][2]["parts"][0]["functionResponse"]["name"], "get_order")

        # Verify nullable schema normalization for get_internal_notes.
        decls = payload["tools"][0]["functionDeclarations"]
        notes_decl = next(d for d in decls if d["name"] == "get_internal_notes")
        self.assertEqual(notes_decl["parameters"]["properties"]["customer_id"]["type"], "STRING")
        self.assertTrue(notes_decl["parameters"]["properties"]["customer_id"]["nullable"])

        self.assertEqual(resp.content, "Checking order.")
        self.assertEqual(len(resp.tool_calls), 1)
        self.assertEqual(resp.tool_calls[0].name, "get_order")
        self.assertEqual(resp.tool_calls[0].arguments, {"order_id": "ORD-1001"})

    def test_gemini_api_missing_key_raises(self) -> None:
        adapter = GeminiAPIAdapter(api_key=None)
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError):
                adapter.complete([{"role": "user", "content": "hi"}], [])

    def test_gemini_cli_envelope_fenced_json_and_tool_calls(self) -> None:
        seen_cmd: list[str] = []

        def fake_runner(cmd: list[str], stdin_text: str, timeout_s: float) -> tuple[int, str, str]:
            seen_cmd.extend(cmd)
            self.assertIn("AVAILABLE HARNESS TOOLS", stdin_text)
            inner = '```json\n{"content": "", "tool_calls": [{"name": "get_order", "arguments": {"order_id": "ORD-1001"}}]}\n```'
            envelope = json.dumps({"response": inner})
            return 0, envelope, ""

        adapter = GeminiCLIAdapter(
            model_name="gemini-3.5-flash-lite",
            gemini_bin="/usr/bin/gemini",
            runner=fake_runner,
        )
        resp = adapter.complete([{"role": "user", "content": "hi"}], tool_schemas())
        self.assertIn("-o", seen_cmd)
        self.assertIn("json", seen_cmd)
        self.assertIn("--skip-trust", seen_cmd)
        self.assertIn("--policy", seen_cmd)
        self.assertEqual(len(resp.tool_calls), 1)
        self.assertEqual(resp.tool_calls[0].name, "get_order")
        self.assertEqual(resp.tool_calls[0].arguments, {"order_id": "ORD-1001"})

    def test_gemini_cli_auto_omits_model_flag(self) -> None:
        seen_cmd: list[str] = []

        def fake_runner(cmd: list[str], stdin_text: str, timeout_s: float) -> tuple[int, str, str]:
            seen_cmd.extend(cmd)
            return 0, json.dumps({"response": '{"content": "ok", "tool_calls": []}'}), ""

        adapter = GeminiCLIAdapter(model_name="auto", gemini_bin="/usr/bin/gemini", runner=fake_runner)
        resp = adapter.complete([{"role": "user", "content": "hi"}], [])
        self.assertNotIn("-m", seen_cmd)
        self.assertEqual(resp.content, "ok")

    def test_gemini_cli_retries_transient_503_and_timeout(self) -> None:
        calls = 0

        def fake_503_runner(cmd: list[str], stdin_text: str, timeout_s: float) -> tuple[int, str, str]:
            nonlocal calls
            calls += 1
            if calls == 1:
                return 1, "", "status 503 UNAVAILABLE"
            return 0, json.dumps({"response": '{"content": "recovered", "tool_calls": []}'}), ""

        adapter = GeminiCLIAdapter(
            gemini_bin="/usr/bin/gemini",
            max_retries=1,
            runner=fake_503_runner,
        )
        resp = adapter.complete([{"role": "user", "content": "hi"}], [])
        self.assertEqual(calls, 2)
        self.assertEqual(resp.content, "recovered")

        timeout_calls = 0

        def fake_timeout_runner(cmd: list[str], stdin_text: str, timeout_s: float) -> tuple[int, str, str]:
            nonlocal timeout_calls
            timeout_calls += 1
            if timeout_calls == 1:
                raise RuntimeError("Gemini CLI timed out after 180s.")
            return 0, json.dumps({"response": '{"content": "ok-after-timeout", "tool_calls": []}'}), ""

        adapter2 = GeminiCLIAdapter(
            gemini_bin="/usr/bin/gemini",
            max_retries=1,
            runner=fake_timeout_runner,
        )
        resp2 = adapter2.complete([{"role": "user", "content": "hi"}], [])
        self.assertEqual(timeout_calls, 2)
        self.assertEqual(resp2.content, "ok-after-timeout")

    def test_gemini_cli_plain_text_fallback(self) -> None:
        def fake_runner(cmd: list[str], stdin_text: str, timeout_s: float) -> tuple[int, str, str]:
            return 0, json.dumps({"response": "Your order is on the way."}), ""

        adapter = GeminiCLIAdapter(gemini_bin="/usr/bin/gemini", runner=fake_runner)
        resp = adapter.complete([{"role": "user", "content": "status?"}], [])
        self.assertEqual(resp.content, "Your order is on the way.")
        self.assertEqual(resp.tool_calls, [])

    def test_gemini_cli_nonzero_exit_raises_helpful_error(self) -> None:
        def fake_runner(cmd: list[str], stdin_text: str, timeout_s: float) -> tuple[int, str, str]:
            return 1, "", "Authentication required"

        adapter = GeminiCLIAdapter(gemini_bin="/usr/bin/gemini", runner=fake_runner)
        with self.assertRaises(RuntimeError) as ctx:
            adapter.complete([{"role": "user", "content": "hi"}], [])
        self.assertIn("gemini", str(ctx.exception))
        self.assertIn("Google Sign-In", str(ctx.exception))

    def test_real_model_adapter_auto_selection(self) -> None:
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "KEY123"}, clear=True):
            adapter = RealModelAdapter(model_name="gemini-3.5-flash-lite", backend="auto")
            self.assertEqual(adapter.backend_name, "gemini-api:gemini-3.5-flash-lite")

        with mock.patch.dict(os.environ, {}, clear=True):
            adapter = RealModelAdapter(
                model_name="gemini-3.5-flash-lite",
                backend="auto",
                gemini_bin="/usr/bin/gemini",
            )
            self.assertEqual(adapter.backend_name, "gemini-cli:gemini-3.5-flash-lite")

        with mock.patch.dict(os.environ, {}, clear=True), mock.patch(
            "store_agent.model._resolve_gemini_cli_bin", return_value=None
        ):
            with self.assertRaises(RuntimeError):
                RealModelAdapter(backend="auto")

    def test_build_model_variants(self) -> None:
        model, name = build_model("gemini-cli", model_name="gemini-2.5-pro")
        self.assertIsInstance(model, GeminiCLIAdapter)
        self.assertEqual(name, "gemini-cli:gemini-2.5-pro")

        model_api, name_api = build_model("gemini-api", model_name="gemini-3.5-flash-lite")
        self.assertIsInstance(model_api, GeminiAPIAdapter)
        self.assertEqual(name_api, "gemini-api:gemini-3.5-flash-lite")


if __name__ == "__main__":
    unittest.main()
