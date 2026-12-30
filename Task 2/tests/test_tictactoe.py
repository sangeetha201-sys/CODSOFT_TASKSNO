"""Comprehensive tests for Tic-Tac-Toe game rules, Minimax, Alpha-Beta Pruning, and API handlers."""

from __future__ import annotations

import unittest

from server import handle_ai_move_payload, handle_compare_payload
from tictactoe import EMPTY, PLAYER_O, PLAYER_X, AIPlayer, TicTacToeGame


class TestTicTacToeGame(unittest.TestCase):
    def test_initial_board_and_valid_moves(self) -> None:
        game = TicTacToeGame()
        self.assertEqual(game.current_player, PLAYER_X)
        self.assertEqual(game.available_moves(), list(range(9)))
        self.assertFalse(game.is_game_over())
        self.assertIsNone(game.check_winner())

    def test_row_col_diagonal_wins(self) -> None:
        # Row win
        g1 = TicTacToeGame(board=[PLAYER_X, PLAYER_X, PLAYER_X, EMPTY, PLAYER_O, EMPTY, PLAYER_O, EMPTY, EMPTY])
        self.assertEqual(g1.check_winner(), PLAYER_X)
        self.assertEqual(g1.winning_line(), (0, 1, 2))
        self.assertTrue(g1.is_game_over())

        # Column win
        g2 = TicTacToeGame(board=[EMPTY, PLAYER_O, EMPTY, PLAYER_X, PLAYER_O, EMPTY, PLAYER_X, PLAYER_O, PLAYER_X])
        self.assertEqual(g2.check_winner(), PLAYER_O)
        self.assertEqual(g2.winning_line(), (1, 4, 7))

        # Diagonal win
        g3 = TicTacToeGame(board=[PLAYER_X, PLAYER_O, EMPTY, EMPTY, PLAYER_X, PLAYER_O, EMPTY, EMPTY, PLAYER_X])
        self.assertEqual(g3.check_winner(), PLAYER_X)
        self.assertEqual(g3.winning_line(), (0, 4, 8))

    def test_draw_detection(self) -> None:
        draw_board = [
            PLAYER_X, PLAYER_O, PLAYER_X,
            PLAYER_X, PLAYER_O, PLAYER_O,
            PLAYER_O, PLAYER_X, PLAYER_X,
        ]
        game = TicTacToeGame(board=draw_board)
        self.assertIsNone(game.check_winner())
        self.assertTrue(game.is_draw())
        self.assertTrue(game.is_game_over())

    def test_invalid_moves_raise(self) -> None:
        game = TicTacToeGame()
        game.make_move(0, PLAYER_X)
        with self.assertRaises(ValueError):
            game.make_move(0, PLAYER_O)  # Occupied
        with self.assertRaises(ValueError):
            game.make_move(9, PLAYER_O)  # Out of bounds
        with self.assertRaises(ValueError):
            game.make_move(1, PLAYER_X)  # Wrong player turn


class TestAIPlayer(unittest.TestCase):
    def test_takes_immediate_win(self) -> None:
        board = [
            PLAYER_O, PLAYER_O, EMPTY,
            PLAYER_X, PLAYER_X, EMPTY,
            EMPTY, EMPTY, EMPTY,
        ]
        game = TicTacToeGame(board=board, current_player=PLAYER_O)
        for algo in ("minimax", "alphabeta"):
            ai = AIPlayer(mark=PLAYER_O, algorithm=algo)
            analysis = ai.choose_move(game)
            self.assertEqual(analysis.best_move, 2)
            self.assertGreater(analysis.best_score, 0)

    def test_blocks_opponent_immediate_win(self) -> None:
        board = [
            PLAYER_X, PLAYER_X, EMPTY,
            EMPTY, PLAYER_O, EMPTY,
            EMPTY, EMPTY, EMPTY,
        ]
        game = TicTacToeGame(board=board, current_player=PLAYER_O)
        for algo in ("minimax", "alphabeta"):
            ai = AIPlayer(mark=PLAYER_O, algorithm=algo)
            analysis = ai.choose_move(game)
            self.assertEqual(analysis.best_move, 2)

    def test_prefers_faster_win_over_slower_win(self) -> None:
        # AI ('X') can win immediately at index 2 (depth 1 -> score +9),
        # even though other branches also lead to eventual wins (lower score).
        board = [
            PLAYER_X, PLAYER_X, EMPTY,
            PLAYER_O, PLAYER_X, PLAYER_O,
            PLAYER_O, EMPTY, EMPTY,
        ]
        game = TicTacToeGame(board=board, current_player=PLAYER_X)
        ai = AIPlayer(mark=PLAYER_X, algorithm="alphabeta")
        analysis = ai.choose_move(game)
        self.assertEqual(analysis.best_move, 2)
        self.assertEqual(analysis.best_score, 9)

    def test_alphabeta_matches_minimax_score_and_prunes_nodes(self) -> None:
        # Board after one human move in corner
        board = [
            PLAYER_X, EMPTY, EMPTY,
            EMPTY, EMPTY, EMPTY,
            EMPTY, EMPTY, EMPTY,
        ]
        game = TicTacToeGame(board=board, current_player=PLAYER_O)
        mm = AIPlayer(mark=PLAYER_O, algorithm="minimax").analyze_moves(game)
        ab = AIPlayer(mark=PLAYER_O, algorithm="alphabeta").analyze_moves(game)

        self.assertEqual(mm.best_score, ab.best_score)
        self.assertLess(ab.stats.nodes_evaluated, mm.stats.nodes_evaluated)
        self.assertGreater(ab.stats.pruned_branches, 0)

    def _assert_unbeatable_against_all_human_lines(
        self, ai_mark: str, ai_first: bool, algorithm: str
    ) -> None:
        """Exhaustively traverse every possible human move sequence against the AI."""
        human_mark = PLAYER_O if ai_mark == PLAYER_X else PLAYER_X
        ai = AIPlayer(mark=ai_mark, algorithm=algorithm, difficulty="unbeatable")
        move_cache: dict[tuple[str, ...], int] = {}
        terminal_counts = {"ai_win": 0, "draw": 0, "human_win": 0}

        def explore(game: TicTacToeGame) -> None:
            winner = game.check_winner()
            if winner == ai_mark:
                terminal_counts["ai_win"] += 1
                return
            if winner == human_mark:
                terminal_counts["human_win"] += 1
                return
            if game.is_draw():
                terminal_counts["draw"] += 1
                return

            if game.current_player == ai_mark:
                key = tuple(game.board)
                if key not in move_cache:
                    move_cache[key] = ai.choose_move(game).best_move
                nxt = game.clone()
                nxt.make_move(move_cache[key], ai_mark)
                explore(nxt)
            else:
                for idx in game.available_moves():
                    nxt = game.clone()
                    nxt.make_move(idx, human_mark)
                    explore(nxt)

        start_player = ai_mark if ai_first else human_mark
        explore(TicTacToeGame(current_player=start_player))

        self.assertEqual(
            terminal_counts["human_win"],
            0,
            f"AI ({algorithm}, mark={ai_mark}, first={ai_first}) lost in {terminal_counts}",
        )
        self.assertGreater(terminal_counts["ai_win"] + terminal_counts["draw"], 0)

    def test_exhaustive_unbeatability_alphabeta(self) -> None:
        self._assert_unbeatable_against_all_human_lines(PLAYER_X, ai_first=True, algorithm="alphabeta")
        self._assert_unbeatable_against_all_human_lines(PLAYER_O, ai_first=False, algorithm="alphabeta")

    def test_exhaustive_unbeatability_minimax(self) -> None:
        self._assert_unbeatable_against_all_human_lines(PLAYER_X, ai_first=True, algorithm="minimax")
        self._assert_unbeatable_against_all_human_lines(PLAYER_O, ai_first=False, algorithm="minimax")


class TestServerAPI(unittest.TestCase):
    def test_api_move_valid(self) -> None:
        status, body = handle_ai_move_payload(
            {
                "board": [PLAYER_X, " ", " ", " ", " ", " ", " ", " ", " "],
                "aiMark": PLAYER_O,
                "algorithm": "alphabeta",
                "difficulty": "unbeatable",
            }
        )
        self.assertEqual(status, 200)
        self.assertEqual(body["move"], 4)  # Optimal center response to corner opening
        self.assertFalse(body["isGameOver"])
        self.assertIn("stats", body)
        self.assertGreater(body["stats"]["nodesEvaluated"], 0)

    def test_api_compare(self) -> None:
        status, body = handle_compare_payload(
            {
                "board": [PLAYER_X, " ", " ", " ", " ", " ", " ", " ", " "],
                "aiMark": PLAYER_O,
            }
        )
        self.assertEqual(status, 200)
        self.assertGreater(body["minimax"]["nodesEvaluated"], body["alphabeta"]["nodesEvaluated"])
        self.assertGreater(body["nodeReductionPercent"], 0)

    def test_api_rejects_bad_board(self) -> None:
        status, body = handle_ai_move_payload({"board": ["X", "O"], "aiMark": "O"})
        self.assertEqual(status, 400)
        self.assertIn("error", body)


if __name__ == "__main__":
    unittest.main()
