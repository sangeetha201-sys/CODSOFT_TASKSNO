"""Zero-dependency web server for the interactive AI + Rule-Based Chatbot."""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import sys
import threading
from urllib.parse import parse_qs, urlparse
import uuid

from chatbot import AIConfig, PERSONAS, RuleBasedChatbot

DEFAULT_PORT = 8050
MAX_BODY_BYTES = 1_048_576
TEMPLATE_PATH = Path(__file__).parent / "templates" / "index.html"
_SESSIONS: dict[str, RuleBasedChatbot] = {}
_SESSIONS_LOCK = threading.Lock()


class RuleBotHTTPServer(ThreadingHTTPServer):
    """HTTP server that avoids silent port collisions on Windows."""

    allow_reuse_address = False

    def server_bind(self) -> None:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def _get_bot(session_id: str) -> RuleBasedChatbot:
    with _SESSIONS_LOCK:
        bot = _SESSIONS.get(session_id)
        if bot is None:
            bot = RuleBasedChatbot()
            _SESSIONS[session_id] = bot
        return bot


def _session_config_summary(bot: RuleBasedChatbot) -> dict[str, object]:
    cfg = bot.ai_config
    return {
        "provider": cfg.provider,
        "persona": cfg.persona,
        "gemini_model": cfg.gemini_model,
        "ollama_model": cfg.ollama_model,
        "ollama_url": cfg.ollama_url,
        "active_model": bot.active_model_label(),
        "has_gemini_key": bool(bot.ai_responder.resolve_gemini_key(cfg)),
        "gemini_sdk_installed": bot.ai_responder.gemini_sdk_available(),
        "personas": [
            {"id": key, "label": info["label"]} for key, info in PERSONAS.items()
        ],
    }


def create_server(host: str = "127.0.0.1", port: int | None = None) -> RuleBotHTTPServer:
    """Create a server bound to `port`, or auto-select a free port starting at DEFAULT_PORT."""
    if port is not None:
        return RuleBotHTTPServer((host, port), ChatbotHandler)

    for candidate in range(DEFAULT_PORT, DEFAULT_PORT + 25):
        try:
            return RuleBotHTTPServer((host, candidate), ChatbotHandler)
        except OSError:
            continue

    return RuleBotHTTPServer((host, 0), ChatbotHandler)


class ChatbotHandler(BaseHTTPRequestHandler):
    """Serves the interactive chat UI and handles JSON chat/config requests."""

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            html = TEMPLATE_PATH.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self._send_no_cache_headers()
            self.end_headers()
            self.wfile.write(html)
            return

        if parsed.path == "/api/health":
            self._send_json(200, {"app": "NovaBot", "status": "ok"})
            return

        if parsed.path == "/api/config":
            query = parse_qs(parsed.query)
            session_id = (query.get("session_id") or [""])[0] or str(uuid.uuid4())
            bot = _get_bot(session_id)
            data = _session_config_summary(bot)
            data["session_id"] = session_id
            self._send_json(200, data)
            return

        self.send_error(404, "Not Found")

    def do_POST(self) -> None:
        if self.path == "/api/chat":
            payload, err = self._read_json_object()
            if err is not None:
                self._send_json(400, {"error": err})
                return
            assert payload is not None

            message = str(payload.get("message", ""))
            session_id = str(payload.get("session_id") or uuid.uuid4())
            bot = _get_bot(session_id)

            try:
                result = bot.respond(message)
            except RuntimeError as exc:
                self._send_json(502, {"error": str(exc)})
                return

            self._send_json(
                200,
                {
                    "session_id": session_id,
                    "reply": result.reply,
                    "intent": result.intent,
                    "source": result.source,
                    "suggestions": list(result.suggestions),
                    "should_exit": result.should_exit,
                    "turn_count": bot.state["turn_count"],
                    "user_name": bot.state["user_name"],
                    "persona": bot.ai_config.persona,
                    "active_model": bot.active_model_label(),
                },
            )
            return

        if self.path == "/api/config":
            payload, err = self._read_json_object()
            if err is not None:
                self._send_json(400, {"error": err})
                return
            assert payload is not None

            session_id = str(payload.get("session_id") or uuid.uuid4())
            bot = _get_bot(session_id)
            cfg: AIConfig = bot.ai_config

            if "persona" in payload and payload["persona"] is not None:
                try:
                    bot.set_persona(str(payload["persona"]))
                except ValueError as exc:
                    self._send_json(400, {"error": str(exc)})
                    return

            if "provider" in payload and payload["provider"] is not None:
                provider = str(payload["provider"]).strip().lower()
                if provider not in ("auto", "gemini", "ollama", "offline"):
                    self._send_json(400, {"error": f"Unsupported provider: {provider}"})
                    return
                if provider != cfg.provider:
                    bot.state["gemini_interaction_id"] = None
                cfg.provider = provider

            if "gemini_model" in payload and payload["gemini_model"]:
                cfg.gemini_model = str(payload["gemini_model"]).strip()

            if payload.get("clear_gemini_key"):
                cfg.gemini_api_key = ""
                bot.state["gemini_interaction_id"] = None
            elif "gemini_api_key" in payload and str(payload["gemini_api_key"]).strip():
                cfg.gemini_api_key = str(payload["gemini_api_key"]).strip()
                bot.state["gemini_interaction_id"] = None

            if "ollama_model" in payload and payload["ollama_model"]:
                cfg.ollama_model = str(payload["ollama_model"]).strip()

            if "ollama_url" in payload and payload["ollama_url"]:
                cfg.ollama_url = str(payload["ollama_url"]).strip()

            data = _session_config_summary(bot)
            data["session_id"] = session_id
            self._send_json(200, data)
            return

        if self.path == "/api/reset":
            raw_length = self.headers.get("Content-Length", "0")
            try:
                length = int(raw_length)
            except ValueError:
                self._send_json(400, {"error": "Invalid Content-Length header"})
                return

            if length > 0:
                payload, err = self._read_json_object()
                if err is not None:
                    self._send_json(400, {"error": err})
                    return
            else:
                payload = {}

            session_id = str((payload or {}).get("session_id") or "")
            if session_id:
                with _SESSIONS_LOCK:
                    old_bot = _SESSIONS.pop(session_id, None)
                    if old_bot is not None:
                        # Preserve the user's chosen AI config/persona across New Chat resets.
                        _SESSIONS[session_id] = RuleBasedChatbot(ai_config=old_bot.ai_config)
            self._send_json(200, {"status": "reset"})
            return

        self.send_error(404, "Not Found")

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def _read_json_object(self) -> tuple[dict[str, object] | None, str | None]:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return None, "Invalid Content-Length header"

        if length < 0 or length > MAX_BODY_BYTES:
            return None, "Request body size out of range"

        raw_body = self.rfile.read(length)
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None, "Invalid JSON payload"

        if not isinstance(payload, dict):
            return None, "JSON payload must be an object"

        return payload, None

    def _send_no_cache_headers(self) -> None:
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")

    def _send_json(self, status: int, data: dict[str, object]) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._send_no_cache_headers()
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the Nova AI Chatbot web UI server.")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface to bind.")
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help=f"Port to listen on (defaults to first free port from {DEFAULT_PORT}).",
    )
    args = parser.parse_args()

    try:
        server = create_server(host=args.host, port=args.port)
    except OSError as exc:
        print(
            f"Error: Could not bind to {args.host}:{args.port} ({exc}). "
            "Try running without --port to auto-select a free port.",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc

    bound_host, bound_port = server.server_address[:2]
    print(f"Nova AI Chatbot Web UI running at http://{bound_host}:{bound_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Nova AI Chatbot Web UI.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
