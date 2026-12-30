"""Predefined rules and pattern-matching definitions for the chatbot.

Combines regex pattern matching with explicit if-else / handler logic so learners
can inspect how rule-based NLP systems map user intents to responses.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import random
import re
from typing import Callable, Pattern


@dataclass(frozen=True)
class Rule:
    """Represents a single intent rule with compiled regex patterns."""

    intent: str
    patterns: tuple[Pattern[str], ...]
    handler: Callable[[str, re.Match[str], dict[str, object]], str | None]
    description: str


_NON_NAME_WORDS = frozenset(
    {
        "a", "an", "the", "so", "very", "really", "just", "quite", "too", "not",
        "good", "great", "fine", "happy", "awesome", "bad", "sad", "tired",
        "stressed", "down", "bored", "hungry", "thirsty", "busy", "free",
        "ready", "here", "back", "home", "sick", "ill", "well", "sorry", "ok",
        "okay", "sure", "curious", "excited", "nervous", "worried", "scared",
        "afraid", "angry", "mad", "upset", "lonely", "lost", "stuck", "confused",
        "done", "finished", "new", "late", "early", "right", "wrong", "human",
        "feeling", "doing", "going", "learning", "working", "studying", "trying",
    }
)


JOKES = (
    "Why do programmers prefer dark mode? Because light attracts bugs.",
    "Why did the regex cross the road? To match the other side.",
    "There are 10 types of people: those who understand binary, and those who don't.",
)

HELP_TEXT = (
    "Here is what I can respond to:\n"
    "  - Greetings (hi, hello, hey, good morning)\n"
    "  - Introductions (my name is Alice, what is my name)\n"
    "  - Time & date (what time is it, today's date)\n"
    "  - Simple math (calculate 12 + 8, what is 15 * 3)\n"
    "  - Mood & small talk (how are you, tell me a joke)\n"
    "  - Farewell (bye, exit, quit)"
)


def _handle_greeting(_: str, __: re.Match[str], state: dict[str, object]) -> str:
    name = state.get("user_name")
    if isinstance(name, str) and name:
        return f"Hello again, {name}! How can I help you today?"
    return random.choice(
        [
            "Hello! I'm a rule-based chatbot. Type 'help' to see what I can do.",
            "Hi there! How can I assist you today?",
            "Hey! Ask me a question or say 'help' for ideas.",
        ]
    )


def _handle_set_name(text: str, match: re.Match[str], state: dict[str, object]) -> str | None:
    raw_name = match.group("name").strip().strip(".,!?")
    parts = raw_name.split()
    if not parts:
        return None

    # For "I am X" / "I'm X" (without "my name is" / "call me"), avoid mistaking
    # adjectives, moods, or "-ing" verbs for a person's name.
    matched_prefix = match.group(0).lower()
    if not ("my name is" in matched_prefix or "call me" in matched_prefix):
        if any(p.lower() in _NON_NAME_WORDS or p.lower().endswith(("ing", "ed")) for p in parts):
            return None

    clean_name = " ".join(part.capitalize() for part in parts)
    state["user_name"] = clean_name
    return f"Nice to meet you, {clean_name}! I'll remember your name during this chat."


def _handle_get_name(_: str, __: re.Match[str], state: dict[str, object]) -> str:
    name = state.get("user_name")
    if isinstance(name, str) and name:
        return f"Your name is {name}."
    return "You haven't told me your name yet. Say 'my name is ...' so I can remember it."


def _handle_how_are_you(_: str, __: re.Match[str], ___: dict[str, object]) -> str:
    return "I'm running smoothly—all my rules are ready! How are you doing?"


def _handle_user_mood(text: str, _: re.Match[str], __: dict[str, object]) -> str:
    lowered = text.lower()
    if any(word in lowered for word in ("good", "great", "fine", "happy", "awesome")):
        return "Glad to hear that! What would you like to talk about?"
    if any(word in lowered for word in ("bad", "sad", "tired", "stressed", "down")):
        return "I'm sorry to hear that. I hope things look up soon—let me know if a joke would help!"
    return "Thanks for sharing! Let me know how I can help."


def _handle_time(_: str, __: re.Match[str], ___: dict[str, object]) -> str:
    now = datetime.now()
    return f"The current local time is {now.strftime('%I:%M %p').lstrip('0')}."


def _handle_date(_: str, __: re.Match[str], ___: dict[str, object]) -> str:
    today = datetime.now()
    return f"Today is {today.strftime('%A, %B %d, %Y')}."


def _handle_math(_: str, match: re.Match[str], __: dict[str, object]) -> str:
    left = float(match.group("left"))
    op = match.group("op")
    right = float(match.group("right"))

    if op == "+":
        result = left + right
    elif op == "-":
        result = left - right
    elif op in ("*", "x"):
        result = left * right
    elif op == "/":
        if right == 0:
            return "I can't divide by zero."
        result = left / right
    else:
        return "I only support +, -, *, and / for now."

    formatted = int(result) if result.is_integer() else round(result, 4)
    return f"The result of {match.group('left')} {op} {match.group('right')} is {formatted}."


def _handle_joke(_: str, __: re.Match[str], ___: dict[str, object]) -> str:
    return random.choice(JOKES)


def _handle_thanks(_: str, __: re.Match[str], state: dict[str, object]) -> str:
    name = state.get("user_name")
    if isinstance(name, str) and name:
        return f"You're very welcome, {name}!"
    return "You're welcome! Happy to help."


def _handle_help(_: str, __: re.Match[str], ___: dict[str, object]) -> str:
    return HELP_TEXT


def _handle_identity(_: str, __: re.Match[str], ___: dict[str, object]) -> str:
    return (
        "I am RuleBot, a deterministic rule-based chatbot built with Python. "
        "I use text normalization, if-else branches, and regex patterns to respond."
    )


def _handle_farewell(_: str, __: re.Match[str], state: dict[str, object]) -> str:
    name = state.get("user_name")
    if isinstance(name, str) and name:
        return f"Goodbye, {name}! Have a great day."
    return "Goodbye! Thanks for chatting."


def build_rules() -> list[Rule]:
    """Build the ordered list of pattern-matching rules."""
    flags = re.IGNORECASE
    return [
        Rule(
            intent="farewell",
            patterns=(
                re.compile(r"^(?:bye|goodbye|see ya|exit|quit)\b", flags),
                re.compile(r"\b(?:have a good day|talk to you later)\b", flags),
            ),
            handler=_handle_farewell,
            description="Ends the conversation politely.",
        ),
        Rule(
            intent="help",
            patterns=(
                re.compile(r"^(?:help|\?)$", flags),
                re.compile(r"\b(?:what can you do|commands|capabilities)\b", flags),
            ),
            handler=_handle_help,
            description="Lists supported intents and example prompts.",
        ),
        Rule(
            intent="identity",
            patterns=(
                re.compile(r"\b(?:who are you|what are you|your name)\b", flags),
            ),
            handler=_handle_identity,
            description="Explains what the chatbot is.",
        ),
        Rule(
            intent="user_mood",
            patterns=(
                re.compile(
                    r"\b(?:i feel|i am feeling|i'm feeling|i am|i'm|doing)\s+"
                    r"(?:good|great|fine|happy|awesome|bad|sad|tired|stressed|down)\b",
                    flags,
                ),
            ),
            handler=_handle_user_mood,
            description="Responds empathetically to stated user mood.",
        ),
        Rule(
            intent="set_name",
            patterns=(
                re.compile(
                    r"\b(?:my name is|call me)\s+(?P<name>[a-zA-Z]+(?:\s+(?!and\b|but\b)[a-zA-Z]+)?)\b",
                    flags,
                ),
                re.compile(
                    r"^(?:(?:hi|hello|hey)[,!\s]+)?(?:i am|i'm)\s+(?P<name>[a-zA-Z]+(?:\s+[a-zA-Z]+)?)\s*[.!]?$",
                    flags,
                ),
            ),
            handler=_handle_set_name,
            description="Stores the user's name in conversation state.",
        ),
        Rule(
            intent="get_name",
            patterns=(
                re.compile(r"\b(?:what is my name|what's my name|do you know my name)\b", flags),
            ),
            handler=_handle_get_name,
            description="Recalls the stored user name.",
        ),
        Rule(
            intent="greeting",
            patterns=(
                re.compile(r"^(?:hi|hello|hey|howdy|yo)\b", flags),
                re.compile(r"\b(?:good morning|good afternoon|good evening)\b", flags),
            ),
            handler=_handle_greeting,
            description="Responds to user greetings.",
        ),
        Rule(
            intent="how_are_you",
            patterns=(
                re.compile(r"\b(?:how are you|how's it going|how do you do)\b", flags),
            ),
            handler=_handle_how_are_you,
            description="Replies to small-talk status questions.",
        ),
        Rule(
            intent="math",
            patterns=(
                re.compile(
                    r"(?:calculate|compute|what is|what's|solve)?\s*"
                    r"(?P<left>-?\d+(?:\.\d+)?)\s*(?P<op>[+\-*/x])\s*(?P<right>-?\d+(?:\.\d+)?)",
                    flags,
                ),
            ),
            handler=_handle_math,
            description="Evaluates simple two-number arithmetic expressions.",
        ),
        Rule(
            intent="time",
            patterns=(
                re.compile(r"\b(?:what time|current time|time is it)\b", flags),
            ),
            handler=_handle_time,
            description="Reports the current local time.",
        ),
        Rule(
            intent="date",
            patterns=(
                re.compile(r"\b(?:what date|today's date|what day is it|current date)\b", flags),
            ),
            handler=_handle_date,
            description="Reports today's date.",
        ),
        Rule(
            intent="joke",
            patterns=(
                re.compile(r"\b(?:tell me a joke|joke|make me laugh)\b", flags),
            ),
            handler=_handle_joke,
            description="Shares a programming joke.",
        ),
        Rule(
            intent="thanks",
            patterns=(
                re.compile(r"\b(?:thank you|thanks|thx|appreciate it)\b", flags),
            ),
            handler=_handle_thanks,
            description="Responds to expressions of gratitude.",
        ),
    ]
