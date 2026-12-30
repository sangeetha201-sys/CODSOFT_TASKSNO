"""AI model backends (Google Gemini, local Ollama, and offline NLP) for human-like replies."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import urllib.error
import urllib.request

from .conversational import PERSONAS, SmartConversationalEngine

DEFAULT_GEMINI_MODEL = "gemini-helium"
DEFAULT_OLLAMA_MODEL = "llama3.2"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"


@dataclass
class AIConfig:
    """Runtime AI provider configuration for a chat session."""

    provider: str = "auto"  # auto | gemini | ollama | offline
    gemini_model: str = DEFAULT_GEMINI_MODEL
    gemini_api_key: str = ""
    ollama_model: str = DEFAULT_OLLAMA_MODEL
    ollama_url: str = DEFAULT_OLLAMA_URL
    persona: str = "friendly"


class AIResponder:
    """Dispatches messages to Gemini, Ollama, or the offline conversational engine."""

    def __init__(self) -> None:
        self._offline = SmartConversationalEngine()

    @staticmethod
    def resolve_gemini_key(config: AIConfig) -> str:
        return (
            config.gemini_api_key.strip()
            or os.environ.get("GEMINI_API_KEY", "").strip()
            or os.environ.get("GOOGLE_API_KEY", "").strip()
        )

    @staticmethod
    def gemini_sdk_available() -> bool:
        try:
            from google import genai  # noqa: F401
        except ImportError:
            return False
        return True

    def active_backend_label(self, config: AIConfig) -> str:
        if config.provider == "offline":
            return "Smart Offline NLP"
        if config.provider == "ollama":
            return f"Ollama ({config.ollama_model})"
        if config.provider == "gemini":
            return f"Gemini ({config.gemini_model})"
        # auto
        if self.resolve_gemini_key(config) and self.gemini_sdk_available():
            return f"Gemini ({config.gemini_model})"
        return "Smart Offline NLP"

    @staticmethod
    def build_system_instruction(config: AIConfig, state: dict[str, object]) -> str:
        persona_info = PERSONAS.get(config.persona, PERSONAS["friendly"])
        base = persona_info["system_prompt"]
        user_name = state.get("user_name")
        if isinstance(user_name, str) and user_name:
            base += f" The user's name is {user_name}; use it naturally when appropriate."
        return (
            f"{base} Always reply naturally like a human conversational partner—never "
            "sound robotic or say you couldn't understand unless something is genuinely unreadable."
        )

    def generate(
        self,
        user_input: str,
        *,
        config: AIConfig,
        state: dict[str, object],
        history: list[dict[str, str]],
    ) -> tuple[str, str, str, tuple[str, ...]]:
        """Return `(reply, intent, source_label, suggestions)`."""
        provider = config.provider
        has_gemini = bool(self.resolve_gemini_key(config)) and self.gemini_sdk_available()

        if provider == "gemini" or (provider == "auto" and has_gemini):
            try:
                reply = self._call_gemini(user_input, config=config, state=state)
                return (
                    reply,
                    "ai:gemini",
                    f"Gemini ({config.gemini_model})",
                    ("Tell me more", "Ask me a question", "Change the topic"),
                )
            except Exception as exc:  # noqa: BLE001
                if provider == "gemini":
                    raise RuntimeError(f"Gemini error: {exc}") from exc
                # In auto mode, fall back seamlessly to offline human-like NLP.

        if provider == "ollama":
            try:
                reply = self._call_ollama(user_input, config=config, state=state, history=history)
                return (
                    reply,
                    "ai:ollama",
                    f"Ollama ({config.ollama_model})",
                    ("Tell me more", "Ask me a question", "Give me an example"),
                )
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(f"Ollama error: {exc}") from exc

        reply, intent, suggestions = self._offline.reply(
            user_input,
            persona=config.persona,
            state=state,
        )
        return reply, intent, "Smart Offline NLP", suggestions

    def _call_gemini(
        self,
        user_input: str,
        *,
        config: AIConfig,
        state: dict[str, object],
    ) -> str:
        from google import genai

        api_key = self.resolve_gemini_key(config)
        if not api_key:
            raise ValueError("Missing GEMINI_API_KEY")

        client = genai.Client(api_key=api_key)
        kwargs: dict[str, object] = {
            "model": config.gemini_model or DEFAULT_GEMINI_MODEL,
            "input": user_input,
            "system_instruction": self.build_system_instruction(config, state),
        }
        prev_id = state.get("gemini_interaction_id")
        if isinstance(prev_id, str) and prev_id:
            kwargs["previous_interaction_id"] = prev_id

        interaction = client.interactions.create(**kwargs)
        interaction_id = getattr(interaction, "id", None)
        if isinstance(interaction_id, str) and interaction_id:
            state["gemini_interaction_id"] = interaction_id

        text = getattr(interaction, "output_text", None)
        if isinstance(text, str) and text.strip():
            return text.strip()
        raise ValueError("Gemini returned an empty response")

    def _call_ollama(
        self,
        user_input: str,
        *,
        config: AIConfig,
        state: dict[str, object],
        history: list[dict[str, str]],
    ) -> str:
        base_url = (config.ollama_url or DEFAULT_OLLAMA_URL).rstrip("/")
        messages: list[dict[str, str]] = [
            {"role": "system", "content": self.build_system_instruction(config, state)}
        ]
        for turn in history[-10:]:
            messages.append({"role": turn["role"], "content": turn["content"]})
        messages.append({"role": "user", "content": user_input})

        body = json.dumps(
            {
                "model": config.ollama_model or DEFAULT_OLLAMA_MODEL,
                "messages": messages,
                "stream": False,
            }
        ).encode("utf-8")

        req = urllib.request.Request(
            f"{base_url}/api/chat",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        message = data.get("message") or {}
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            return content.strip()
        raise ValueError("Ollama returned an empty response")
