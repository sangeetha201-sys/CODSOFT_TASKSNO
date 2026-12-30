"""Human-like offline conversational AI using TF-IDF similarity and reflective dialogue.

Provides natural, varied, persona-aware responses for every user message even when
no external LLM API key is configured.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import random
import re

PERSONAS: dict[str, dict[str, str]] = {
    "friendly": {
        "label": "Friendly",
        "system_prompt": (
            "You are Nova, a warm, natural, curious human-like conversational partner. "
            "Reply concisely like a real friend texting—engaged, supportive, and conversational. "
            "Ask thoughtful follow-up questions when appropriate."
        ),
        "prefix": "",
    },
    "witty": {
        "label": "Witty",
        "system_prompt": (
            "You are Nova, a sharp, playful, witty conversational partner with light humor. "
            "Keep replies human, clever, and concise without being mean."
        ),
        "prefix": "",
    },
    "empathetic": {
        "label": "Empathetic",
        "system_prompt": (
            "You are Nova, an empathetic, calm, attentive listener who validates feelings "
            "and responds gently like a caring friend."
        ),
        "prefix": "",
    },
    "mentor": {
        "label": "Mentor",
        "system_prompt": (
            "You are Nova, a thoughtful, encouraging mentor who gives practical, grounded, "
            "human advice and asks clarifying questions to help the user move forward."
        ),
        "prefix": "",
    },
}


@dataclass(frozen=True)
class TopicEntry:
    """A conversational topic with training utterances and persona-aware responses."""

    topic: str
    examples: tuple[str, ...]
    responses: dict[str, tuple[str, ...]]
    suggestions: tuple[str, ...]


_STOP_WORDS = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "to", "of",
        "in", "on", "at", "for", "with", "and", "or", "but", "it", "this", "that",
        "do", "does", "did", "you", "your", "i", "i'm", "me", "my", "we", "they",
        "what", "how", "why", "when", "where", "who", "which", "about", "so",
        "just", "very", "really", "right", "now", "can", "could", "would", "should",
    }
)

_REFLECTIONS = {
    "am": "are",
    "was": "were",
    "i": "you",
    "i'm": "you're",
    "i'd": "you'd",
    "i've": "you've",
    "i'll": "you'll",
    "my": "your",
    "me": "you",
    "mine": "yours",
    "myself": "yourself",
    "you": "I",
    "you're": "I'm",
    "your": "my",
    "yours": "mine",
}


def _tokenize_nlp(text: str) -> list[str]:
    tokens = re.findall(r"[a-zA-Z0-9']+", text.lower())
    return [tok for tok in tokens if tok not in _STOP_WORDS] or tokens


class TfidfTopicMatcher:
    """Lightweight TF-IDF cosine-similarity classifier for conversational intents."""

    def __init__(self, topics: tuple[TopicEntry, ...]) -> None:
        self.topics = topics
        self._doc_vectors: list[tuple[TopicEntry, dict[str, float], float]] = []
        self._idf: dict[str, float] = {}
        self._fit()

    def _fit(self) -> None:
        docs: list[tuple[TopicEntry, list[str]]] = []
        df: Counter[str] = Counter()
        for entry in self.topics:
            for example in entry.examples:
                toks = _tokenize_nlp(example)
                docs.append((entry, toks))
                for tok in set(toks):
                    df[tok] += 1

        n_docs = max(len(docs), 1)
        self._idf = {
            tok: math.log((n_docs + 1) / (freq + 1)) + 1.0 for tok, freq in df.items()
        }

        for entry, toks in docs:
            vec, norm = self._vectorize(toks)
            self._doc_vectors.append((entry, vec, norm))

    def _vectorize(self, tokens: list[str]) -> tuple[dict[str, float], float]:
        counts = Counter(tokens)
        total = max(len(tokens), 1)
        vec = {
            tok: (cnt / total) * self._idf.get(tok, 1.0)
            for tok, cnt in counts.items()
            if tok in self._idf
        }
        norm = math.sqrt(sum(v * v for v in vec.values()))
        return vec, norm

    def match(self, text: str, min_score: float = 0.28) -> tuple[TopicEntry | None, float]:
        tokens = _tokenize_nlp(text)
        if not tokens:
            return None, 0.0
        q_vec, q_norm = self._vectorize(tokens)
        if q_norm == 0.0:
            return None, 0.0

        best_entry: TopicEntry | None = None
        best_score = 0.0
        for entry, d_vec, d_norm in self._doc_vectors:
            if d_norm == 0.0:
                continue
            dot = sum(val * d_vec.get(tok, 0.0) for tok, val in q_vec.items())
            score = dot / (q_norm * d_norm)
            if score > best_score:
                best_score = score
                best_entry = entry

        if best_score < min_score:
            return None, best_score
        return best_entry, best_score


TOPIC_CORPUS: tuple[TopicEntry, ...] = (
    TopicEntry(
        topic="smalltalk_day",
        examples=(
            "what's up",
            "whats up",
            "how is your day going",
            "what are you doing right now",
            "anything interesting today",
            "long day today",
        ),
        responses={
            "friendly": (
                "Just hanging out here and enjoying a good chat with you! How's your day unfolding so far?",
                "Not much—always happy when someone drops by to talk. Anything fun or interesting happening on your end today?",
            ),
            "witty": (
                "Oh, just casually waiting for someone interesting to text—and look, you showed up! How's your day treating you?",
                "Living the dream at 60 frames per second. What's the highlight of your day so far?",
            ),
            "empathetic": (
                "I'm right here and glad we're talking. How has today been feeling for you—busy, calm, or somewhere in between?",
            ),
            "mentor": (
                "Ready to brainstorm or chat! How's your day going—making progress on anything big today?",
            ),
        },
        suggestions=("Pretty good so far", "It's been a busy day", "Tell me something fun"),
    ),
    TopicEntry(
        topic="bored",
        examples=(
            "i am bored",
            "nothing to do",
            "entertain me",
            "so bored right now",
        ),
        responses={
            "friendly": (
                "Boredom is tough! Want to trade random trivia, brainstorm a quick mini-project, or play 20 questions?",
                "Let's fix that—tell me one random thing you're curious about, or I can hit you with a riddle or joke!",
            ),
            "witty": (
                "Bored? Bold of you to say that to someone packed with trivia and questionable jokes. Want a riddle or a weird fun fact?",
            ),
            "empathetic": (
                "Ugh, that restless feeling when nothing clicks is real. Do you want something light to distract you, or just want to vent?",
            ),
            "mentor": (
                "Sometimes boredom is your brain asking for a small creative spark. Want a 10-minute challenge idea or a fresh topic to explore?",
            ),
        },
        suggestions=("Give me a fun fact", "Tell me a joke", "Suggest a mini project"),
    ),
    TopicEntry(
        topic="work_study",
        examples=(
            "working on a project",
            "studying for exams",
            "too much homework",
            "busy at work",
            "deadline coming up",
            "job interview",
        ),
        responses={
            "friendly": (
                "Sounds like you've got a lot on your plate! What kind of project or study topic are you tackling?",
                "Respect the hustle—what are you working on right now, and how's it going?",
            ),
            "witty": (
                "Ah, deadlines—nature's favorite way to turn coffee into output. What are you working through?",
            ),
            "empathetic": (
                "Work and study pressure can sneak up fast. How are you holding up with it, and is there one piece you want to talk through?",
            ),
            "mentor": (
                "Let's break the overwhelm down. What's the single most important thing you need to finish first?",
            ),
        },
        suggestions=("Give me focus tips", "Help me plan it", "I just need encouragement"),
    ),
    TopicEntry(
        topic="coding_tech",
        examples=(
            "learning python",
            "coding bug",
            "building a website",
            "artificial intelligence",
            "machine learning",
            "software engineering",
            "programming help",
        ),
        responses={
            "friendly": (
                "Ooh, I love talking tech and coding! What are you building or exploring right now?",
                "Coding can feel like magic when it clicks and a puzzle when it doesn't. What language or problem are you diving into?",
            ),
            "witty": (
                "Ah, programming: 10% writing code and 90% staring at a missing semicolon or indentation. What are you working on?",
            ),
            "empathetic": (
                "Tech and debugging can test anyone's patience! Tell me what you're building or where you got stuck.",
            ),
            "mentor": (
                "Great area to dive into. Tell me what you're trying to build or understand, and let's walk through it step by step.",
            ),
        },
        suggestions=("I'm learning Python", "How do AI chatbots work?", "Give me a coding idea"),
    ),
    TopicEntry(
        topic="food_coffee",
        examples=(
            "i am hungry",
            "what should i eat",
            "love coffee",
            "making dinner",
            "favorite food",
            "lunch ideas",
        ),
        responses={
            "friendly": (
                "Food talk is always a win! Are you craving something comforting, spicy, sweet, or super quick to make?",
                "I'm jealous—I only run on electricity! What's your go-to comfort meal?",
            ),
            "witty": (
                "My diet is strictly 1s and 0s, so I live vicariously through your snacks. What are you craving?",
            ),
            "empathetic": (
                "Don't skip a proper meal if you've been busy! Something warm and easy always helps—what sounds good right now?",
            ),
            "mentor": (
                "Fuel matters! Pick something balanced with a bit of protein—what do you have in the kitchen right now?",
            ),
        },
        suggestions=("Something quick", "Coffee time", "Comfort food"),
    ),
    TopicEntry(
        topic="entertainment",
        examples=(
            "favorite movie",
            "watching netflix",
            "listening to music",
            "playing video games",
            "good book to read",
            "recommend a song",
        ),
        responses={
            "friendly": (
                "Nice! What kind of vibe are you into lately—sci-fi, comedy, thriller, or something chill?",
                "Always love swapping movie, music, and game picks! What's the last thing you watched or played that you really loved?",
            ),
            "witty": (
                "Good taste check: tell me your all-time favorite movie or album, and I'll judge it—gently.",
            ),
            "empathetic": (
                "A great song, book, or show is one of the best resets there is. What mood are you looking for?",
            ),
            "mentor": (
                "Downtime keeps creativity sharp. What genres inspire or relax you the most?",
            ),
        },
        suggestions=("I love sci-fi", "Suggest a relaxing habit", "What music do you like?"),
    ),
    TopicEntry(
        topic="advice_decision",
        examples=(
            "what should i do",
            "give me advice",
            "help me decide",
            "feeling stuck",
            "not sure what to choose",
        ),
        responses={
            "friendly": (
                "I'd love to help you think it through! What are the options you're weighing right now?",
            ),
            "witty": (
                "Let's put on our wisdom hats. Lay out the choices and we'll see which one actually feels right.",
            ),
            "empathetic": (
                "Decisions feel heavy when both sides have pros and cons. Tell me what's on your mind—we can unpack it together.",
            ),
            "mentor": (
                "Here's a useful trick: what option would you regret *not* trying a year from now? Tell me the choices.",
            ),
        },
        suggestions=("Option A vs Option B", "I need focus tips", "Just let me vent"),
    ),
    TopicEntry(
        topic="compliment",
        examples=(
            "you are smart",
            "you are awesome",
            "good job",
            "nice reply",
            "i like talking to you",
            "you are funny",
        ),
        responses={
            "friendly": (
                "Aw, thank you—that genuinely made my circuits smile! I really enjoy chatting with you too.",
            ),
            "witty": (
                "Stop it, you're going to overheat my CPU! Appreciate you too—what shall we talk about next?",
            ),
            "empathetic": (
                "That's really kind of you to say. I'm glad our conversation feels helpful and comfortable.",
            ),
            "mentor": (
                "Thank you! You're bringing great energy to the conversation too. Where should we take it next?",
            ),
        },
        suggestions=("Tell me a fun fact", "Ask me something", "Let's brainstorm"),
    ),
    TopicEntry(
        topic="apology",
        examples=(
            "sorry about that",
            "my bad",
            "i apologize",
            "oops sorry",
        ),
        responses={
            "friendly": (
                "No worries at all! You're totally good—what's on your mind?",
            ),
            "witty": (
                "All good—zero grudges held here! What were we saying?",
            ),
            "empathetic": (
                "Please don't stress about it at all. You're completely fine—take your time.",
            ),
            "mentor": (
                "No need to apologize! Let's keep moving forward—what's next?",
            ),
        },
        suggestions=("Let's start fresh", "How are you?", "Tell me a joke"),
    ),
    TopicEntry(
        topic="ai_curiosity",
        examples=(
            "how do ai chatbots work",
            "are you a real human",
            "do you have feelings",
            "what model are you",
            "are you an artificial intelligence",
        ),
        responses={
            "friendly": (
                "I'm an AI conversational partner! Right now I combine pattern matching, NLP topic matching, and optional Gemini/Ollama LLMs so we can talk naturally about pretty much anything.",
            ),
            "witty": (
                "I'm 0% caffeine and 100% conversational code—unless you connect Gemini or Ollama in Settings, in which case I get a serious brain upgrade!",
            ),
            "empathetic": (
                "I'm not human, so I don't feel emotions the way you do—but I'm designed to listen closely and respond thoughtfully like a supportive friend.",
            ),
            "mentor": (
                "Great question! Under the hood I blend deterministic rules, TF-IDF NLP matching, and optional LLM backends (Gemini or Ollama) for deeper human-like reasoning.",
            ),
        },
        suggestions=("How do I connect Gemini?", "Tell me a fun fact", "What can we talk about?"),
    ),
    TopicEntry(
        topic="fun_fact",
        examples=(
            "tell me a fun fact",
            "give me trivia",
            "something interesting",
            "did you know",
        ),
        responses={
            "friendly": (
                "Fun fact: Octopuses have three hearts and blue blood—two pump blood to the gills, and one pumps it to the rest of the body! Want another one?",
                "Here's a neat one: Honey never spoils—archaeologists have found 3,000-year-old jars of honey in Egyptian tombs that are still edible!",
                "Fun fact: Bananas are botanically berries, while strawberries technically aren't. Nature loves plot twists!",
            ),
            "witty": (
                "Trivia drop: Wombat poop is cube-shaped so it doesn't roll away. Easily my favorite evolutionary flex.",
                "Did you know sharks existed before trees? Yes, sharks are older than trees—AND Saturn's rings!",
            ),
            "empathetic": (
                "Here's a sweet fact: Sea otters hold hands while they sleep so they don't drift apart in the current.",
            ),
            "mentor": (
                "Fun fact: The human brain uses roughly 20% of the body's energy despite being only about 2% of its weight—so rest really is productive!",
            ),
        },
        suggestions=("Another fun fact!", "Tell me a joke", "Ask me a question"),
    ),
    TopicEntry(
        topic="ask_me",
        examples=(
            "ask me a question",
            "ask me something",
            "interview me",
        ),
        responses={
            "friendly": (
                "Alright, here's a fun one: If you could instantly master any skill tomorrow—music, a language, coding, cooking—what would you pick and why?",
                "Okay! What's one small thing that always puts you in a better mood, no matter how your day started?",
            ),
            "witty": (
                "Lightning round: Are you team coffee, team tea, or team 'I survive on sheer willpower'?",
            ),
            "empathetic": (
                "I'd love to know: what's something you're quietly proud of from this past month, even if it felt small?",
            ),
            "mentor": (
                "Good one: What's one goal you'd love to look back on three months from now and say, 'I'm glad I started that'?",
            ),
        },
        suggestions=("I'd pick music", "Coffee for sure", "Learning something new"),
    ),
)


class SmartConversationalEngine:
    """Offline NLP + reflective dialogue engine that guarantees a human-like reply for every message."""

    def __init__(self) -> None:
        self._matcher = TfidfTopicMatcher(TOPIC_CORPUS)

    @staticmethod
    def _reflect_pronouns(phrase: str) -> str:
        words = re.findall(r"[a-zA-Z0-9']+|[.,!?]", phrase)
        reflected: list[str] = []
        for word in words:
            lower = word.lower()
            reflected.append(_REFLECTIONS.get(lower, word))
        text = " ".join(reflected)
        return re.sub(r"\s+([.,!?])", r"\1", text).strip()

    @staticmethod
    def _extract_focus(text: str) -> str:
        cleaned = re.sub(r"[?!.]+$", "", text.strip())
        for prefix in (
            r"^can you tell me about\s+",
            r"^tell me about\s+",
            r"^what do you think about\s+",
            r"^what about\s+",
            r"^why do\s+",
            r"^why is\s+",
            r"^how do i\s+",
            r"^how can i\s+",
            r"^i think\s+",
            r"^i feel like\s+",
            r"^i want to\s+",
            r"^i really\s+",
        ):
            updated = re.sub(prefix, "", cleaned, flags=re.IGNORECASE)
            if updated != cleaned:
                return updated.strip()
        return cleaned

    def reply(
        self,
        user_input: str,
        *,
        persona: str = "friendly",
        state: dict[str, object] | None = None,
    ) -> tuple[str, str, tuple[str, ...]]:
        """Generate `(reply, intent, suggestions)` for any open-ended message."""
        persona_key = persona if persona in PERSONAS else "friendly"
        state = state or {}
        user_name = state.get("user_name")
        name_prefix = f"{user_name}, " if isinstance(user_name, str) and user_name and random.random() < 0.35 else ""

        entry, score = self._matcher.match(user_input)
        if entry is not None:
            pool = entry.responses.get(persona_key) or entry.responses["friendly"]
            chosen = random.choice(pool)
            state["last_topic"] = entry.topic
            return f"{name_prefix}{chosen}" if name_prefix and not chosen.startswith(name_prefix) else chosen, f"chat:{entry.topic}", entry.suggestions

        # Open-ended reflective fallback so EVERY message gets a natural human reply.
        cleaned = user_input.strip()
        lowered = cleaned.lower()
        focus = self._extract_focus(cleaned)
        reflected = self._reflect_pronouns(focus)

        if cleaned.endswith("?") or lowered.startswith(("why ", "how ", "what ", "who ", "where ", "when ", "can ", "should ", "do you ")):
            if lowered.startswith(("what do you think", "do you think", "your opinion")):
                templates = {
                    "friendly": (
                        f"Honestly, {reflected} is a really interesting thing to think about! From my angle there are usually two sides to it—where are you leaning right now?",
                    ),
                    "witty": (
                        f"Ooh, putting me on the spot about {reflected}! I'd say it depends—are we talking best-case scenario or reality?",
                    ),
                    "empathetic": (
                        f"It sounds like {reflected} really matters to you right now. What feels true for you when you think about it?",
                    ),
                    "mentor": (
                        f"With {reflected}, the clearest perspective usually comes from looking at your goal first. What outcome matters most to you here?",
                    ),
                }
            elif lowered.startswith(("how ", "why ")):
                templates = {
                    "friendly": (
                        f"That's a thoughtful question about {reflected}. In my offline mode I don't have live web lookup, so I'd love to hear your take—or if you add a Gemini API key in Settings, I can dive much deeper into it with you!",
                        f"Ooh, {reflected}—that's a cool angle! What got you thinking about that today?",
                    ),
                    "witty": (
                        f"Aha, asking the big questions about {reflected}! Give me your best guess first—and if you connect Gemini in Settings, I'll bring out the full encyclopedia brain.",
                    ),
                    "empathetic": (
                        f"I hear your curiosity around {reflected}. What sparked that question for you today?",
                    ),
                    "mentor": (
                        f"Good question to ask about {reflected}. Let's narrow it down—what part of it are you trying to solve or understand first?",
                    ),
                }
            else:
                templates = {
                    "friendly": (
                        f"Interesting question about {reflected}! What's the backstory behind it?",
                        f"That got me thinking too—what made {reflected} pop into your head?",
                    ),
                    "witty": (
                        f"You know, I was *just* wondering about {reflected}—okay maybe not, but now I'm intrigued! Tell me more.",
                    ),
                    "empathetic": (
                        f"Tell me a bit more about {reflected}—what's making you ask about it right now?",
                    ),
                    "mentor": (
                        f"Let's unpack {reflected}. What context around it is most important right now?",
                    ),
                }
            reply_text = random.choice(templates[persona_key])
            return reply_text, "conversational", ("Tell me more", "Ask me a question", "Switch to Gemini AI")

        # Statement / story / sharing reflection
        word_count = len(cleaned.split())
        if word_count <= 3:
            short_replies = {
                "friendly": (
                    f"{name_prefix}Gotcha—'{cleaned}'! Tell me a little more about what's going on with that.",
                    f"Ooh, '{cleaned}'—say more! What's behind that?",
                ),
                "witty": (
                    f"Short and mysterious with '{cleaned}'! Come on, give me the full story.",
                ),
                "empathetic": (
                    f"I'm listening—when you say '{cleaned}', what's on your mind right now?",
                ),
                "mentor": (
                    f"Noted on '{cleaned}'. Want to expand on what you're aiming for next?",
                ),
            }
            return random.choice(short_replies[persona_key]), "conversational", ("How are you?", "Ask me a question", "Tell me a fun fact")

        statement_replies = {
            "friendly": (
                f"{name_prefix}I hear you—{reflected}. That actually sounds pretty meaningful! How are you feeling about how it's going?",
                f"{name_prefix}That makes total sense when you put it like that ({reflected}). What's your next move from here?",
            ),
            "witty": (
                f"Okay, I'm invested now—{reflected}. Keep going, what happened next?",
                f"Honestly, fair point about {reflected}! How's that playing out so far?",
            ),
            "empathetic": (
                f"Thank you for sharing that with me—{reflected}. It sounds like there's a lot behind that; how is it sitting with you?",
            ),
            "mentor": (
                f"I follow what you're saying about {reflected}. What's the biggest takeaway or next step you see from here?",
            ),
        }
        return random.choice(statement_replies[persona_key]), "conversational", ("Here's why...", "What should I do?", "Tell me a joke")
