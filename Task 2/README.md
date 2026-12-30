# Tic-Tac-Toe AI (Minimax & Alpha-Beta Pruning)

An unbeatable Tic-Tac-Toe AI agent built in Python (zero external dependencies) with both an interactive terminal interface and a local web UI featuring live search telemetry.

## Project Structure

```text
.
├── main.py                  # CLI entry point & --web launcher
├── server.py                # Zero-dependency HTTP server & JSON API
├── tictactoe/
│   ├── __init__.py
│   ├── game.py              # Board state, rules, win/draw checks
│   └── ai.py                # Minimax & Alpha-Beta Pruning AI agent
├── web/
│   ├── index.html           # Interactive browser UI
│   ├── style.css            # Styling
│   └── app.js               # Frontend state & telemetry rendering
└── tests/
    └── test_tictactoe.py    # Unit tests & exhaustive game-tree unbeatability proof
```

## How the AI Works

### 1. Minimax Algorithm
Tic-Tac-Toe is a deterministic, two-player, zero-sum game with perfect information. The AI (`MAX`) assumes the human (`MIN`) also plays optimally:
- **AI Win:** `+10 - depth` (prefers winning in fewer moves)
- **Human Win:** `depth - 10` (delays defeat as long as possible)
- **Draw:** `0`

### 2. Alpha-Beta Pruning
Alpha-Beta Pruning tracks two bounds along the search tree:
- **$\alpha$ (alpha):** best score `MAX` can guarantee so far
- **$\beta$ (beta):** best score `MIN` can guarantee so far

Whenever $\beta \le \alpha$, the remaining siblings in that subtree cannot affect the final decision and are pruned, producing the exact same optimal move while exploring dramatically fewer states.

## Running the Project

### Option 1: Web UI (Recommended)
Launch the local server:
```powershell
python main.py --web
```
Then open `http://127.0.0.1:8000` in your browser.
- Switch between **Alpha-Beta Pruning** and **Standard Minimax**
- Overlay candidate move utility scores directly onto empty squares
- Click **Compare Minimax vs. Alpha-Beta** on any board state to inspect node reduction

### Option 2: Terminal CLI
Play in the terminal:
```powershell
python main.py
```
Enable search telemetry in the terminal with `--explain`:
```powershell
python main.py --explain --algorithm alphabeta
```
Optional flags:
- `--algorithm {alphabeta,minimax}`
- `--difficulty {unbeatable,medium,easy}`
- `--explain`
- `--web --port 8000`

## Running Tests

Run the full test suite (including the exhaustive game-tree verification proving 0 AI losses across all legal human move sequences):

```powershell
python -m unittest discover -s tests -v
```
