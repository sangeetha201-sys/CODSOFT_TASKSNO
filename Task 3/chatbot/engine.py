"""Core hybrid conversational chatbot engine (rules + AI + offline NLP)."""

from __future__ import annotations

from dataclasses import dataclass, field
import re

from .ai_provider import AIConfig, AIResponder
from .conversational import PERSONAS
from .rules import Rule, build_rules

# Rules handled locally even when an external LLM is active, because they rely on
# local clock, exact arithmetic, or local session state.
_LOCAL_UTILITY_INTENTS = frozenset({"farewell", "set_name", "get_name", "math", "time", "date"})


@dataclass(frozen=True)
class ChatResponse:
    """Structured response produced by the chatbot for each user turn."""

    reply: str
    intent: str
    should_exit: bool = False
    source: str = "rule-engine"
    suggestions: tuple[str, ...] = field(default_factory=tuple)


class RuleBasedChatbot:
    """Interactive chatbot combining rule-based precision with human-like AI replies."""

    def __init__(
        self,
        rules: list[Rule] | None = None,
        ai_config: AIConfig | None = None,
        ai_responder: AIResponder | None = None,
    ) -> None:
        self.rules: list[Rule] = rules if rules is not None else build_rules()
        self.ai_config: AIConfig = ai_config if ai_config is not None else AIConfig()
        self.ai_responder: AIResponder = ai_responder if ai_responder is not None else AIResponder()
        self.history: list[dict[str, str]] = []
        self.state: dict[str, object] = {
            "user_name": None,
            "turn_count": 0,
            "last_topic": None,
            "gemini_interaction_id": None,
        }

    @staticmethod
    def preprocess(text: str) -> str:
        """Normalize whitespace while preserving punctuation needed for math/questions."""
        return re.sub(r"\s+", " ", text.strip())

    @staticmethod
    def tokenize(text: str) -> list[str]:
        """Split normalized text into lowercase word tokens (basic NLP step)."""
        return re.findall(r"[a-zA-Z0-9']+", text.lower())

    def set_persona(self, persona: str) -> str:
        key = persona.strip().lower()
        if key not in PERSONAS:
            raise ValueError(f"Unknown persona '{persona}'. Choose from: {', '.join(PERSONAS)}")
        self.ai_config.persona = key
        return key

    def active_model_label(self) -> str:
        return self.ai_responder.active_backend_label(self.ai_config)

    def respond(self, user_input: str) -> ChatResponse:
        """Respond to every user message using utility rules, AI models, and human-like NLP."""
        cleaned = self.preprocess(user_input)

        if not cleaned:
            return ChatResponse(
                reply="Hey, looks like an empty message slipped through—what's on your mind?",
                intent="empty",
                source="rule-engine",
                suggestions=("How are you?", "Tell me a fun fact", "Ask me a question"),
            )

        self.state["turn_count"] = int(self.state.get("turn_count", 0)) + 1
        tokens = self.tokenize(cleaned)

        use_external_ai = (
            self.ai_config.provider == "ollama"
            or self.ai_config.provider == "gemini"
            or (
                self.ai_config.provider == "auto"
                and bool(self.ai_responder.resolve_gemini_key(self.ai_config))
                and self.ai_responder.gemini_sdk_available()
            )
        )

        # Single-word conversational cues (when not delegating full chat to external LLM).
        if not use_external_ai:
            if tokens in (["yes"], ["yeah"], ["yep"], ["ok"], ["okay"], ["sure"]):
                return self._record_turn(
                    cleaned,
                    ChatResponse(
                        reply="Awesome! Go ahead—I'm all ears. What would you like to dive into next?",
                        intent="affirmation",
                        source="rule-engine",
                        suggestions=("Tell me a fun fact", "Ask me a question", "Let's talk tech"),
                    ),
                )
            if tokens in (["no"], ["nope"], ["nah"]):
                return self._record_turn(
                    cleaned,
                    ChatResponse(
                        reply="Totally fair! No pressure at all—just let me know whatever you feel like talking about instead.",
                        intent="negation",
                        source="rule-engine",
                        suggestions=("Tell me a joke", "Ask me something", "How is your day?"),
                    ),
                )

        # Run predefined rules (utility rules always run; social rules run locally when offline).
        for rule in self.rules:
            if use_external_ai and rule.intent not in _LOCAL_UTILITY_INTENTS:
                continue
            for pattern in rule.patterns:
                match = pattern.search(cleaned)
                if match:
                    reply = rule.handler(cleaned, match, self.state)
                    if reply is None:
                        continue
                    suggestions = self._suggestions_for_rule(rule.intent)
                    return self._record_turn(
                        cleaned,
                        ChatResponse(
                            reply=reply,
                            intent=rule.intent,
                            should_exit=(rule.intent == "farewell"),
                            source="rule-engine",
                            suggestions=suggestions,
                        ),
                    )

        # Route remaining messages (or open-ended human conversation) to AI / Offline NLP.
        reply, intent, source, suggestions = self.ai_responder.generate(
            cleaned,
            config=self.ai_config,
            state=self.state,
            history=self.history,
        )
        return self._record_turn(
            cleaned,
            ChatResponse(
                reply=reply,
                intent=intent,
                source=source,
                suggestions=suggestions,
            ),
        )

    def _record_turn(self, user_text: str, response: ChatResponse) -> ChatResponse:
        self.history.append({"role": "user", "content": user_text})
        self.history.append({"role": "assistant", "content": response.reply})
        if len(self.history) > 40:
            self.history = self.history[-40:]
        return response

    @staticmethod
    def _suggestions_for_rule(intent: str) -> tuple[str, ...]:
        mapping: dict[str, tuple[str, ...]] = {
            "greeting": ("How's your day going?", "Tell me a fun fact", "Ask me a question"),
            "set_name": ("What is my name?", "How are you?", "Ask me a question"),
            "get_name": ("Tell me a joke", "What time is it?", "Let's chat"),
            "how_are_you": ("I'm feeling great!", "I'm a bit tired today", "Tell me a fun fact"),
            "user_mood": ("Tell me a joke", "Ask me a question", "Give me advice"),
            "math": ("Calculate 144 / 12", "Tell me a fun fact", "Let's talk coding"),
            "time": ("What is today's date?", "How's your day?", "Tell me a joke"),
            "date": ("What time is it?", "Give me a fun fact", "Ask me a question"),
            "joke": ("Tell me a fun fact", "That was funny!", "Ask me something"),
            "thanks": ("Anytime! What else?", "Tell me a fun fact", "Ask me a question"),
            "help": ("My name is Alex", "Tell me a fun fact", "I'm learning Python"),
            "identity": ("How do AI chatbots work?", "Ask me a question", "Tell me a joke"),
            "farewell": ("Hi again!",),
        }
        return mapping.get(intent, ("Tell me more", "Ask me a question", "Tell me a fun fact"))
