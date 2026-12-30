"""Zero-dependency HTTP server for the Tic-Tac-Toe AI web interface."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from tictactoe import EMPTY, PLAYER_O, PLAYER_X, AIPlayer, TicTacToeGame
from tictactoe.ai import Algorithm, Difficulty

WEB_DIR = Path(__file__).resolve().parent / "web"


def handle_ai_move_payload(payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Validate an /api/move JSON payload and compute the AI response."""
    board = payload.get("board")
    ai_mark = payload.get("aiMark", PLAYER_O)
    algorithm: Algorithm = payload.get("algorithm", "alphabeta")
    difficulty: Difficulty = payload.get("difficulty", "unbeatable")

    if not isinstance(board, list) or len(board) != 9:
        return HTTPStatus.BAD_REQUEST, {"error": "board must be a 9-element list."}

    normalized_board = [EMPTY if (cell is None or cell == "") else cell for cell in board]
    try:
        game = TicTacToeGame(board=normalized_board, current_player=ai_mark)
        ai = AIPlayer(mark=ai_mark, algorithm=algorithm, difficulty=difficulty)
    except ValueError as exc:
        return HTTPStatus.BAD_REQUEST, {"error": str(exc)}

    winner = game.check_winner()
    if winner is not None or game.is_draw():
        return HTTPStatus.OK, {
            "board": game.board,
            "winner": winner,
            "winningLine": list(game.winning_line()) if game.winning_line() else None,
            "isDraw": game.is_draw(),
            "isGameOver": True,
            "move": None,
        }

    analysis = ai.choose_move(game)
    game.make_move(analysis.best_move, ai_mark)
    winner = game.check_winner()
    win_line = game.winning_line()

    return HTTPStatus.OK, {
        "move": analysis.best_move,
        "bestScore": analysis.best_score,
        "moveScores": {str(k): v for k, v in analysis.move_scores.items()},
        "board": game.board,
        "winner": winner,
        "winningLine": list(win_line) if win_line else None,
        "isDraw": game.is_draw(),
        "isGameOver": game.is_game_over(),
        "stats": {
            "algorithm": analysis.stats.algorithm,
            "nodesEvaluated": analysis.stats.nodes_evaluated,
            "prunedBranches": analysis.stats.pruned_branches,
            "maxDepthReached": analysis.stats.max_depth_reached,
            "elapsedMs": analysis.stats.elapsed_ms,
        },
    }


def handle_compare_payload(payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Run both Minimax and Alpha-Beta on the same board to compare search efficiency."""
    board = payload.get("board")
    ai_mark = payload.get("aiMark", PLAYER_O)

    if not isinstance(board, list) or len(board) != 9:
        return HTTPStatus.BAD_REQUEST, {"error": "board must be a 9-element list."}

    normalized_board = [EMPTY if (cell is None or cell == "") else cell for cell in board]
    try:
        game = TicTacToeGame(board=normalized_board, current_player=ai_mark)
        if game.is_game_over():
            return HTTPStatus.BAD_REQUEST, {"error": "Cannot compare algorithms on a finished board."}
        mm_ai = AIPlayer(mark=ai_mark, algorithm="minimax", difficulty="unbeatable")
        ab_ai = AIPlayer(mark=ai_mark, algorithm="alphabeta", difficulty="unbeatable")
    except ValueError as exc:
        return HTTPStatus.BAD_REQUEST, {"error": str(exc)}

    mm = mm_ai.analyze_moves(game)
    ab = ab_ai.analyze_moves(game)
    reduction_pct = 0.0
    if mm.stats.nodes_evaluated > 0:
        reduction_pct = round(
            (1 - ab.stats.nodes_evaluated / mm.stats.nodes_evaluated) * 100, 1
        )

    return HTTPStatus.OK, {
        "minimax": {
            "bestMove": mm.best_move,
            "bestScore": mm.best_score,
            "nodesEvaluated": mm.stats.nodes_evaluated,
            "elapsedMs": mm.stats.elapsed_ms,
        },
        "alphabeta": {
            "bestMove": ab.best_move,
            "bestScore": ab.best_score,
            "nodesEvaluated": ab.stats.nodes_evaluated,
            "prunedBranches": ab.stats.pruned_branches,
            "elapsedMs": ab.stats.elapsed_ms,
        },
        "nodeReductionPercent": reduction_pct,
    }


class TicTacToeHandler(SimpleHTTPRequestHandler):
    """Serves static frontend assets and JSON AI endpoints."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, directory=str(WEB_DIR), **kwargs)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Keep terminal clean unless debugging.
        return

    def _send_json(self, status: int, body: dict[str, Any]) -> None:
        raw = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/api/health":
            self._send_json(HTTPStatus.OK, {"status": "ok", "players": [PLAYER_X, PLAYER_O]})
            return
        super().do_GET()

    def do_POST(self) -> None:  # noqa: N802
        if self.path not in ("/api/move", "/api/compare"):
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown API endpoint."})
            return

        content_length = int(self.headers.get("Content-Length", "0"))
        try:
            raw_body = self.rfile.read(content_length)
            payload = json.loads(raw_body.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body."})
            return

        if not isinstance(payload, dict):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "JSON payload must be an object."})
            return

        if self.path == "/api/move":
            status, result = handle_ai_move_payload(payload)
        else:
            status, result = handle_compare_payload(payload)
        self._send_json(status, result)


def run_server(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Start the local Tic-Tac-Toe AI web server."""
    server = ThreadingHTTPServer((host, port), TicTacToeHandler)
    print(f"Tic-Tac-Toe AI Web UI running at http://{host}:{port}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    run_server()
