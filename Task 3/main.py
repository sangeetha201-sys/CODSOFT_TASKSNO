"""Command-line interface for Nova, the interactive AI + Rule-Based Chatbot."""

from __future__ import annotations

import argparse

from chatbot import AIConfig, PERSONAS, RuleBasedChatbot


def run_interactive(
    bot: RuleBasedChatbot,
    show_intent: bool = False,
) -> None:
    """Start an interactive terminal conversation loop with live commands."""
    print(
        f"Nova AI initialized ({bot.active_model_label()}, persona={bot.ai_config.persona}).\n"
        "Commands: /persona <friendly|witty|empathetic|mentor>, /model, /stats, /reset, or 'exit'.\n"
    )

    while True:
        user_name = bot.state.get("user_name")
        prompt_label = f"{user_name}: " if isinstance(user_name, str) and user_name else "You: "
        try:
            user_input = input(prompt_label)
        except (EOFError, KeyboardInterrupt):
            print("\nNova: Catch you later!")
            break

        stripped = user_input.strip()
        if stripped.startswith("/"):
            parts = stripped.split(maxsplit=1)
            cmd = parts[0].lower()
            arg = parts[1].strip() if len(parts) > 1 else ""
            if cmd == "/persona":
                if not arg:
                    print(f"Available personas: {', '.join(PERSONAS)}")
                else:
                    try:
                        chosen = bot.set_persona(arg)
                        print(f"Nova: Switched persona to '{chosen}'.")
                    except ValueError as exc:
                        print(f"Nova: {exc}")
                continue
            if cmd == "/model":
                print(f"Active AI backend: {bot.active_model_label()}")
                continue
            if cmd == "/stats":
                print(
                    f"Turns: {bot.state['turn_count']}, "
                    f"Name: {bot.state.get('user_name') or 'unknown'}, "
                    f"Last topic: {bot.state.get('last_topic') or 'none'}"
                )
                continue
            if cmd == "/reset":
                bot = RuleBasedChatbot(ai_config=bot.ai_config)
                print("Nova: Fresh conversation started!")
                continue

        try:
            response = bot.respond(user_input)
        except RuntimeError as exc:
            print(f"Nova [error]: {exc}")
            continue

        if show_intent:
            print(f"Nova [{response.source} · {response.intent}]: {response.reply}")
        else:
            print(f"Nova: {response.reply}")

        if response.should_exit:
            break


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Nova, the interactive AI chatbot.")
    parser.add_argument(
        "--once",
        type=str,
        help="Send a single message and print the response without entering interactive mode.",
    )
    parser.add_argument(
        "--show-intent",
        action="store_true",
        help="Display the AI source and matched intent alongside each reply.",
    )
    parser.add_argument(
        "--persona",
        choices=list(PERSONAS.keys()),
        default="friendly",
        help="Conversational tone/persona.",
    )
    parser.add_argument(
        "--provider",
        choices=["auto", "gemini", "ollama", "offline"],
        default="auto",
        help="AI backend provider.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional Gemini or Ollama model name override.",
    )
    args = parser.parse_args()

    cfg = AIConfig(provider=args.provider, persona=args.persona)
    if args.model:
        if args.provider == "ollama":
            cfg.ollama_model = args.model
        else:
            cfg.gemini_model = args.model

    bot = RuleBasedChatbot(ai_config=cfg)

    if args.once is not None:
        response = bot.respond(args.once)
        if args.show_intent:
            print(f"[{response.source} · {response.intent}] {response.reply}")
        else:
            print(response.reply)
        return

    run_interactive(bot, show_intent=args.show_intent)


if __name__ == "__main__":
    main()
