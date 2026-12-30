"""Interactive CLI and launcher for Tic-Tac-Toe AI."""

from __future__ import annotations

import argparse
import sys

from tictactoe import EMPTY, PLAYER_O, PLAYER_X, AIPlayer, TicTacToeGame
from tictactoe.ai import Algorithm, Difficulty
from tictactoe.game import other_player


def prompt_choice(prompt: str, valid: tuple[str, ...], default: str) -> str:
    """Prompt the user until a valid choice is entered (or return default on empty)."""
    valid_lower = {v.lower(): v for v in valid}
    while True:
        raw = input(f"{prompt} [{'/'.join(valid)}] (default: {default}): ").strip()
        if not raw:
            return default
        if raw.lower() in valid_lower:
            return valid_lower[raw.lower()]
        print(f"Please enter one of: {', '.join(valid)}")


def prompt_human_move(game: TicTacToeGame) -> int:
    """Ask the human player for a 1-9 square number and return the 0-based index."""
    available = {m + 1 for m in game.available_moves()}
    while True:
        raw = input(f"Your move ({game.current_player}) [1-9, or 'q' to quit]: ").strip()
        if raw.lower() in ("q", "quit", "exit"):
            raise KeyboardInterrupt
        if not raw.isdigit():
            print("Enter a number from 1 to 9.")
            continue
        cell = int(raw)
        if cell not in available:
            print(f"Square {cell} is not available. Choose from: {sorted(available)}")
            continue
        return cell - 1


def play_cli(
    algorithm: Algorithm = "alphabeta",
    difficulty: Difficulty = "unbeatable",
    explain: bool = False,
) -> None:
    """Run an interactive human-vs-AI Tic-Tac-Toe loop in the terminal."""
    print("=" * 48)
    print("  TIC-TAC-TOE AI  (Minimax & Alpha-Beta Pruning)")
    print("=" * 48)
    print("Board positions:")
    print(" 1 | 2 | 3 \n---+---+---\n 4 | 5 | 6 \n---+---+---\n 7 | 8 | 9 ")
    print()

    while True:
        human_mark = prompt_choice("Choose your mark", (PLAYER_X, PLAYER_O), PLAYER_X)
        ai_mark = other_player(human_mark)
        first = prompt_choice("Who goes first?", ("human", "ai"), "human")
        starting_player = human_mark if first == "human" else ai_mark

        game = TicTacToeGame(current_player=starting_player)
        ai = AIPlayer(mark=ai_mark, algorithm=algorithm, difficulty=difficulty)

        print(
            f"\nStarting game: You={human_mark}, AI={ai_mark} "
            f"(algorithm={algorithm}, difficulty={difficulty})\n"
        )

        try:
            while not game.is_game_over():
                print(game.format_board(show_indices=True))
                print()

                if game.current_player == human_mark:
                    move = prompt_human_move(game)
                    game.make_move(move, human_mark)
                else:
                    analysis = ai.choose_move(game)
                    game.make_move(analysis.best_move, ai_mark)
                    print(f"AI ({ai_mark}) plays square {analysis.best_move + 1}.")
                    if explain:
                        scores_str = ", ".join(
                            f"{pos + 1}:{score:+d}" for pos, score in sorted(analysis.move_scores.items())
                        )
                        print(
                            f"  [Search stats] algo={analysis.stats.algorithm}, "
                            f"nodes={analysis.stats.nodes_evaluated}, "
                            f"pruned={analysis.stats.pruned_branches}, "
                            f"depth={analysis.stats.max_depth_reached}, "
                            f"time={analysis.stats.elapsed_ms:.3f}ms"
                        )
                        print(f"  [Move scores]  {scores_str}")
                    print()
        except KeyboardInterrupt:
            print("\nGame aborted. Goodbye!")
            return

        print(game.format_board(show_indices=False))
        print()
        winner = game.check_winner()
        if winner == human_mark:
            print("Result: You win!")
        elif winner == ai_mark:
            print("Result: AI wins!")
        else:
            print("Result: Draw!")

        again = prompt_choice("\nPlay again?", ("y", "n"), "n")
        if again.lower() != "y":
            print("Thanks for playing!")
            break


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tic-Tac-Toe AI (Minimax & Alpha-Beta Pruning)")
    parser.add_argument(
        "--algorithm",
        choices=("alphabeta", "minimax"),
        default="alphabeta",
        help="Search algorithm used by the AI (default: alphabeta)",
    )
    parser.add_argument(
        "--difficulty",
        choices=("unbeatable", "medium", "easy"),
        default="unbeatable",
        help="AI difficulty level (default: unbeatable)",
    )
    parser.add_argument(
        "--explain",
        action="store_true",
        help="Display Minimax/Alpha-Beta node counts, pruning stats, and move scores",
    )
    parser.add_argument(
        "--web",
        action="store_true",
        help="Launch the interactive browser UI instead of terminal mode",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port for --web server mode (default: 8000)",
    )
    args = parser.parse_args(argv)

    if args.web:
        from server import run_server

        run_server(port=args.port)
        return 0

    play_cli(algorithm=args.algorithm, difficulty=args.difficulty, explain=args.explain)
    return 0


if __name__ == "__main__":
    sys.exit(main())
