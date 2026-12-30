"""Minimax and Alpha-Beta Pruning AI agent for Tic-Tac-Toe."""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field
from typing import Literal, Optional

from .game import EMPTY, TicTacToeGame, other_player

Algorithm = Literal["alphabeta", "minimax"]
Difficulty = Literal["unbeatable", "medium", "easy"]


@dataclass
class SearchStats:
    """Telemetry collected during a game-tree search."""

    algorithm: Algorithm
    nodes_evaluated: int = 0
    pruned_branches: int = 0
    max_depth_reached: int = 0
    elapsed_ms: float = 0.0


@dataclass
class MoveAnalysis:
    """Detailed evaluation of a candidate move and the overall search result."""

    best_move: int
    best_score: int
    move_scores: dict[int, int] = field(default_factory=dict)
    stats: SearchStats = field(default_factory=lambda: SearchStats(algorithm="alphabeta"))


class AIPlayer:
    """Unbeatable (or configurable difficulty) AI agent using Minimax / Alpha-Beta Pruning."""

    def __init__(
        self,
        mark: str,
        algorithm: Algorithm = "alphabeta",
        difficulty: Difficulty = "unbeatable",
        rng: Optional[random.Random] = None,
    ) -> None:
        if mark not in ("X", "O"):
            raise ValueError(f"AI mark must be 'X' or 'O', got {mark!r}")
        if algorithm not in ("alphabeta", "minimax"):
            raise ValueError(f"Unsupported algorithm: {algorithm!r}")
        if difficulty not in ("unbeatable", "medium", "easy"):
            raise ValueError(f"Unsupported difficulty: {difficulty!r}")
        self.mark = mark
        self.opponent_mark = other_player(mark)
        self.algorithm: Algorithm = algorithm
        self.difficulty: Difficulty = difficulty
        self._rng = rng or random.Random()

    def choose_move(self, game: TicTacToeGame) -> MoveAnalysis:
        """Select the AI's move and return full search telemetry."""
        available = game.available_moves()
        if not available:
            raise ValueError("No available moves on the board.")
        if game.is_game_over():
            raise ValueError("Game is already over.")

        if self.difficulty == "easy":
            chosen = self._rng.choice(available)
            return MoveAnalysis(
                best_move=chosen,
                best_score=0,
                move_scores={m: 0 for m in available},
                stats=SearchStats(algorithm=self.algorithm, nodes_evaluated=len(available)),
            )

        # Medium plays optimally 60% of the time and chooses a random valid move otherwise,
        # while still taking immediate winning moves or blocking immediate losses.
        if self.difficulty == "medium" and self._rng.random() < 0.4:
            tactical = self._find_immediate_tactic(game)
            chosen = tactical if tactical is not None else self._rng.choice(available)
            return MoveAnalysis(
                best_move=chosen,
                best_score=0,
                move_scores={m: 0 for m in available},
                stats=SearchStats(algorithm=self.algorithm, nodes_evaluated=len(available)),
            )

        return self.analyze_moves(game)

    def _find_immediate_tactic(self, game: TicTacToeGame) -> Optional[int]:
        """Win immediately if possible, or block an opponent's immediate win."""
        for target_mark in (self.mark, self.opponent_mark):
            for idx in game.available_moves():
                probe = game.clone()
                probe.board[idx] = target_mark
                if probe.check_winner() == target_mark:
                    return idx
        return None

    def analyze_moves(self, game: TicTacToeGame) -> MoveAnalysis:
        """Evaluate every legal move using Minimax (with or without Alpha-Beta Pruning)."""
        available = game.available_moves()
        if not available:
            raise ValueError("No available moves to analyze.")

        start_time = time.perf_counter()
        stats = SearchStats(algorithm=self.algorithm)
        work_board = game.clone()

        # Fast opening symmetry optimization when board is completely empty:
        # still compute scores if analyzing, or run full search (9! / pruned is ~1-15ms in Python).
        # Keeping full search ensures accurate per-cell move_scores and node counts for education.
        move_scores: dict[int, int] = {}
        best_score = -math.inf
        best_move = available[0]
        alpha = -math.inf
        beta = math.inf

        for idx in available:
            work_board.board[idx] = self.mark
            work_board.current_player = self.opponent_mark

            if self.algorithm == "alphabeta":
                score = self._minimax_alphabeta(
                    work_board,
                    depth=1,
                    is_maximizing=False,
                    alpha=alpha,
                    beta=beta,
                    stats=stats,
                )
            else:
                score = self._minimax(
                    work_board,
                    depth=1,
                    is_maximizing=False,
                    stats=stats,
                )

            work_board.board[idx] = EMPTY
            work_board.current_player = self.mark

            move_scores[idx] = score
            if score > best_score:
                best_score = score
                best_move = idx

            if self.algorithm == "alphabeta":
                alpha = max(alpha, best_score)

        stats.elapsed_ms = round((time.perf_counter() - start_time) * 1000, 3)
        return MoveAnalysis(
            best_move=best_move,
            best_score=int(best_score),
            move_scores=move_scores,
            stats=stats,
        )

    def _terminal_score(self, game: TicTacToeGame, depth: int) -> Optional[int]:
        """Return depth-adjusted utility if game is over, else None."""
        winner = game.check_winner()
        if winner == self.mark:
            return 10 - depth
        if winner == self.opponent_mark:
            return depth - 10
        if EMPTY not in game.board:
            return 0
        return None

    def _minimax(
        self,
        game: TicTacToeGame,
        depth: int,
        is_maximizing: bool,
        stats: SearchStats,
    ) -> int:
        """Standard Minimax search without pruning."""
        stats.nodes_evaluated += 1
        if depth > stats.max_depth_reached:
            stats.max_depth_reached = depth

        terminal = self._terminal_score(game, depth)
        if terminal is not None:
            return terminal

        mark = self.mark if is_maximizing else self.opponent_mark
        best = -math.inf if is_maximizing else math.inf

        for idx in game.available_moves():
            game.board[idx] = mark
            score = self._minimax(game, depth + 1, not is_maximizing, stats)
            game.board[idx] = EMPTY
            best = max(best, score) if is_maximizing else min(best, score)

        return int(best)

    def _minimax_alphabeta(
        self,
        game: TicTacToeGame,
        depth: int,
        is_maximizing: bool,
        alpha: float,
        beta: float,
        stats: SearchStats,
    ) -> int:
        """Minimax search with Alpha-Beta Pruning."""
        stats.nodes_evaluated += 1
        if depth > stats.max_depth_reached:
            stats.max_depth_reached = depth

        terminal = self._terminal_score(game, depth)
        if terminal is not None:
            return terminal

        moves = game.available_moves()
        if is_maximizing:
            best = -math.inf
            for i, idx in enumerate(moves):
                game.board[idx] = self.mark
                score = self._minimax_alphabeta(game, depth + 1, False, alpha, beta, stats)
                game.board[idx] = EMPTY
                best = max(best, score)
                alpha = max(alpha, best)
                if beta <= alpha:
                    stats.pruned_branches += len(moves) - i - 1
                    break
            return int(best)

        best = math.inf
        for i, idx in enumerate(moves):
            game.board[idx] = self.opponent_mark
            score = self._minimax_alphabeta(game, depth + 1, True, alpha, beta, stats)
            game.board[idx] = EMPTY
            best = min(best, score)
            beta = min(beta, best)
            if beta <= alpha:
                stats.pruned_branches += len(moves) - i - 1
                break
        return int(best)


def get_best_move(
    board: list[str],
    ai_mark: str,
    algorithm: Algorithm = "alphabeta",
    difficulty: Difficulty = "unbeatable",
) -> MoveAnalysis:
    """Convenience helper to compute the best move from a 9-element board list."""
    game = TicTacToeGame(board=board.copy(), current_player=ai_mark)
    ai = AIPlayer(mark=ai_mark, algorithm=algorithm, difficulty=difficulty)
    return ai.choose_move(game)
