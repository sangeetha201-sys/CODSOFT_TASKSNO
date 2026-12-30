"""Unit tests for Nova, the hybrid AI + Rule-Based Chatbot."""

from __future__ import annotations

import json
import threading
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request

from chatbot import AIConfig, AIResponder, RuleBasedChatbot
from web_app import create_server


class TestRuleBasedChatbot(unittest.TestCase):
    def setUp(self) -> None:
        self.bot = RuleBasedChatbot(ai_config=AIConfig(provider="offline"))

    def test_empty_input(self) -> None:
        res = self.bot.respond("   ")
        self.assertEqual(res.intent, "empty")
        self.assertFalse(res.should_exit)
        self.assertTrue(res.suggestions)

    def test_greeting_and_name_memory(self) -> None:
        first = self.bot.respond("Hello!")
        self.assertEqual(first.intent, "greeting")

        intro = self.bot.respond("My name is Alice")
        self.assertEqual(intro.intent, "set_name")
        self.assertIn("Alice", intro.reply)

        recall = self.bot.respond("What is my name?")
        self.assertEqual(recall.intent, "get_name")
        self.assertIn("Alice", recall.reply)

        second_greet = self.bot.respond("Hi again")
        self.assertEqual(second_greet.intent, "greeting")
        self.assertIn("Alice", second_greet.reply)

    def test_mood_does_not_trigger_set_name(self) -> None:
        res = self.bot.respond("I am feeling good")
        self.assertEqual(res.intent, "user_mood")
        self.assertIsNone(self.bot.state["user_name"])

        res_tired = self.bot.respond("I'm tired")
        self.assertEqual(res_tired.intent, "user_mood")
        self.assertIsNone(self.bot.state["user_name"])

    def test_if_else_affirmation_and_negation(self) -> None:
        yes_res = self.bot.respond("yes")
        self.assertEqual(yes_res.intent, "affirmation")

        no_res = self.bot.respond("nope")
        self.assertEqual(no_res.intent, "negation")

    def test_math_operations_and_zero_division(self) -> None:
        add_res = self.bot.respond("Calculate 12 + 8")
        self.assertEqual(add_res.intent, "math")
        self.assertIn("20", add_res.reply)

        mul_res = self.bot.respond("What is 7 * 6?")
        self.assertEqual(mul_res.intent, "math")
        self.assertIn("42", mul_res.reply)

        div_zero = self.bot.respond("10 / 0")
        self.assertEqual(div_zero.intent, "math")
        self.assertIn("divide by zero", div_zero.reply.lower())

    def test_time_date_help_and_joke(self) -> None:
        self.assertEqual(self.bot.respond("What time is it?").intent, "time")
        self.assertEqual(self.bot.respond("What is today's date?").intent, "date")
        self.assertEqual(self.bot.respond("help").intent, "help")
        self.assertEqual(self.bot.respond("Tell me a joke").intent, "joke")

    def test_every_message_gets_human_like_reply(self) -> None:
        messages = (
            "What is the capital of Mars?",
            "I'm learning Python right now",
            "What should I do when I feel stuck?",
            "Random thought about rainy afternoons",
            "Coffee",
        )
        for msg in messages:
            res = self.bot.respond(msg)
            self.assertNotEqual(res.intent, "fallback")
            self.assertTrue(len(res.reply.strip()) > 15, msg)
            self.assertTrue(len(res.suggestions) >= 1, msg)

    def test_persona_switching(self) -> None:
        self.assertEqual(self.bot.set_persona("witty"), "witty")
        res = self.bot.respond("I'm so bored right now")
        self.assertEqual(res.intent, "chat:bored")
        with self.assertRaises(ValueError):
            self.bot.set_persona("unknown_tone")

    def test_farewell_sets_exit_flag(self) -> None:
        bye = self.bot.respond("bye")
        self.assertEqual(bye.intent, "farewell")
        self.assertTrue(bye.should_exit)

    def test_gemini_provider_with_mocked_sdk(self) -> None:
        bot = RuleBasedChatbot(
            ai_config=AIConfig(provider="gemini", gemini_api_key="test-key", persona="friendly")
        )
        with patch.object(
            AIResponder,
            "_call_gemini",
            return_value="Hey! That sounds like a great plan—how is it going so far?",
        ) as mocked:
            res = bot.respond("Just started building a cool app today!")
            self.assertEqual(res.intent, "ai:gemini")
            self.assertIn("Gemini", res.source)
            self.assertIn("great plan", res.reply)
            mocked.assert_called_once()


class TestWebServer(unittest.TestCase):
    def test_create_server_and_endpoints(self) -> None:
        server = create_server(host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(f"http://127.0.0.1:{port}/") as resp:
                self.assertEqual(resp.status, 200)
                self.assertIn("no-store", resp.headers.get("Cache-Control", ""))
                self.assertIn("Nova", resp.read().decode("utf-8"))

            with opener.open(f"http://127.0.0.1:{port}/api/health") as resp:
                health = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(health, {"app": "NovaBot", "status": "ok"})

            with opener.open(f"http://127.0.0.1:{port}/api/config?session_id=t1") as resp:
                cfg = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(cfg["persona"], "friendly")

            cfg_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/config",
                data=json.dumps({"session_id": "t1", "persona": "mentor", "provider": "offline"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with opener.open(cfg_req) as resp:
                updated_cfg = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(updated_cfg["persona"], "mentor")
                self.assertEqual(updated_cfg["active_model"], "Smart Offline NLP")

            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/chat",
                data=json.dumps({"session_id": "t1", "message": "I am learning Python"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with opener.open(req) as resp:
                chat = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(chat["intent"], "chat:coding_tech")
                self.assertEqual(chat["persona"], "mentor")
                self.assertTrue(len(chat["suggestions"]) > 0)

            bad_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/chat",
                data=b"[]",
                headers={"Content-Type": "application/json"},
            )
            try:
                opener.open(bad_req)
                self.fail("Expected HTTPError 400")
            except urllib.error.HTTPError as exc:
                try:
                    self.assertEqual(exc.code, 400)
                finally:
                    exc.close()
        finally:
            server.shutdown()
            server.server_close()

    def test_auto_port_fallback_skips_occupied_port(self) -> None:
        first = create_server(host="127.0.0.1", port=None)
        second = create_server(host="127.0.0.1", port=None)
        try:
            self.assertNotEqual(first.server_address[1], second.server_address[1])
        finally:
            second.server_close()
            first.server_close()


if __name__ == "__main__":
    unittest.main()
