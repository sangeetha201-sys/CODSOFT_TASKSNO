"""Core Tic-Tac-Toe game state, rules, and win/draw detection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

EMPTY = " "
PLAYER_X = "X"
PLAYER_O = "O"

WINNING_LINES: tuple[tuple[int, int, int], ...] = (
    (0, 1, 2),  # Top row
    (3, 4, 5),  # Middle row
    (6, 7, 8),  # Bottom row
    (0, 3, 6),  # Left column
    (1, 4, 7),  # Middle column
    (2, 5, 8),  # Right column
    (0, 4, 8),  # Main diagonal
    (2, 4, 6),  # Anti-diagonal
)


def other_player(player: str) -> str:
    """Return the opposing mark ('X' <-> 'O')."""
    if player == PLAYER_X:
        return PLAYER_O
    if player == PLAYER_O:
        return PLAYER_X
    raise ValueError(f"Invalid player mark: {player!r}")


@dataclass
class TicTacToeGame:
    """Represents a 3x3 Tic-Tac-Toe board and enforces game rules."""

    board: list[str] = field(default_factory=lambda: [EMPTY] * 9)
    current_player: str = PLAYER_X

    def __post_init__(self) -> None:
        if len(self.board) != 9:
            raise ValueError("Board must contain exactly 9 cells.")
        for cell in self.board:
            if cell not in (EMPTY, PLAYER_X, PLAYER_O):
                raise ValueError(f"Invalid cell value: {cell!r}")
        if self.current_player not in (PLAYER_X, PLAYER_O):
            raise ValueError(f"Invalid current_player: {self.current_player!r}")

    def clone(self) -> TicTacToeGame:
        """Return a deep copy of the current game state."""
        return TicTacToeGame(board=self.board.copy(), current_player=self.current_player)

    def available_moves(self) -> list[int]:
        """Return indices (0-8) of all unoccupied cells."""
        return [idx for idx, cell in enumerate(self.board) if cell == EMPTY]

    def is_valid_move(self, index: int) -> bool:
        """Return True if index is within [0, 8] and currently empty."""
        return 0 <= index < 9 and self.board[index] == EMPTY

    def make_move(self, index: int, player: Optional[str] = None) -> None:
        """Place a mark on the board and advance turn to the other player."""
        if self.is_game_over():
            raise ValueError("Cannot make a move after the game is over.")
        mark = player or self.current_player
        if mark != self.current_player:
            raise ValueError(f"It is {self.current_player}'s turn, not {mark}'s.")
        if not self.is_valid_move(index):
            raise ValueError(f"Cell {index} is invalid or already occupied.")
        self.board[index] = mark
        self.current_player = other_player(mark)

    def undo_move(self, index: int) -> None:
        """Revert a cell back to EMPTY and restore turn to the mark that was there."""
        if not 0 <= index < 9:
            raise ValueError(f"Cell {index} is out of bounds.")
        mark = self.board[index]
        if mark == EMPTY:
            raise ValueError(f"Cell {index} is already empty.")
        self.board[index] = EMPTY
        self.current_player = mark

    def check_winner(self) -> Optional[str]:
        """Return 'X' or 'O' if either player has three in a row, else None."""
        for a, b, c in WINNING_LINES:
            if self.board[a] != EMPTY and self.board[a] == self.board[b] == self.board[c]:
                return self.board[a]
        return None

    def winning_line(self) -> Optional[tuple[int, int, int]]:
        """Return the winning 3-index tuple if a player has won, else None."""
        for line in WINNING_LINES:
            a, b, c = line
            if self.board[a] != EMPTY and self.board[a] == self.board[b] == self.board[c]:
                return line
        return None

    def is_draw(self) -> bool:
        """Return True if the board is full and there is no winner."""
        return self.check_winner() is None and EMPTY not in self.board

    def is_game_over(self) -> bool:
        """Return True when the game has a winner or ended in a draw."""
        return self.check_winner() is not None or EMPTY not in self.board

    def format_board(self, show_indices: bool = False) -> str:
        """Render the board as a readable ASCII grid."""
        rows: list[str] = []
        for r in range(3):
            cells: list[str] = []
            for c in range(3):
                idx = r * 3 + c
                val = self.board[idx]
                if val == EMPTY and show_indices:
                    cells.append(str(idx + 1))
                else:
                    cells.append(val)
            rows.append(" " + " | ".join(cells) + " ")
        return "\n---+---+---\n".join(rows)
