const WINNING_LINES = [
  [0, 1, 2],
  [3, 4, 5],
  [6, 7, 8],
  [0, 3, 6],
  [1, 4, 7],
  [2, 5, 8],
  [0, 4, 8],
  [2, 4, 6],
];

const state = {
  board: Array(9).fill(" "),
  humanMark: "X",
  aiMark: "O",
  firstTurn: "human",
  algorithm: "alphabeta",
  difficulty: "unbeatable",
  isGameOver: false,
  isBusy: false,
  winningLine: null,
  moveScores: {},
  scores: { human: 0, draws: 0, ai: 0 },
};

const boardEl = document.getElementById("board");
const statusEl = document.getElementById("status-banner");
const newGameBtn = document.getElementById("new-game-btn");
const compareBtn = document.getElementById("compare-btn");
const humanMarkSelect = document.getElementById("human-mark");
const firstTurnSelect = document.getElementById("first-turn");
const algorithmSelect = document.getElementById("algorithm");
const difficultySelect = document.getElementById("difficulty");
const showScoresCheckbox = document.getElementById("show-scores");
const compareCard = document.getElementById("compare-card");
const compareSummary = document.getElementById("compare-summary");

function checkLocalResult(board) {
  for (const line of WINNING_LINES) {
    const [a, b, c] = line;
    if (board[a] !== " " && board[a] === board[b] && board[a] === board[c]) {
      return { winner: board[a], winningLine: line, isDraw: false };
    }
  }
  const isDraw = !board.includes(" ");
  return { winner: null, winningLine: null, isDraw };
}

function updateScoreboard() {
  document.getElementById("score-human").textContent = state.scores.human;
  document.getElementById("score-draws").textContent = state.scores.draws;
  document.getElementById("score-ai").textContent = state.scores.ai;
}

function updateStats(stats, bestScore) {
  if (!stats) {
    document.getElementById("stat-algo").textContent = "—";
    document.getElementById("stat-nodes").textContent = "—";
    document.getElementById("stat-pruned").textContent = "—";
    document.getElementById("stat-depth").textContent = "—";
    document.getElementById("stat-score").textContent = "—";
    document.getElementById("stat-time").textContent = "—";
    return;
  }
  document.getElementById("stat-algo").textContent =
    stats.algorithm === "alphabeta" ? "Alpha-Beta Pruning" : "Minimax";
  document.getElementById("stat-nodes").textContent = stats.nodesEvaluated;
  document.getElementById("stat-pruned").textContent = stats.prunedBranches;
  document.getElementById("stat-depth").textContent = stats.maxDepthReached;
  document.getElementById("stat-score").textContent =
    bestScore > 0 ? `+${bestScore}` : `${bestScore}`;
  document.getElementById("stat-time").textContent = `${stats.elapsedMs} ms`;
}

function renderBoard() {
  boardEl.innerHTML = "";
  const showScores = showScoresCheckbox.checked;

  for (let i = 0; i < 9; i++) {
    const cellBtn = document.createElement("button");
    cellBtn.type = "button";
    cellBtn.className = "cell";
    cellBtn.setAttribute("aria-label", `Square ${i + 1}`);

    const val = state.board[i];
    if (val !== " ") {
      cellBtn.textContent = val;
      cellBtn.classList.add(`mark-${val}`);
      cellBtn.disabled = true;
    } else if (state.isGameOver || state.isBusy) {
      cellBtn.disabled = true;
    }

    if (state.winningLine && state.winningLine.includes(i)) {
      cellBtn.classList.add("winning");
    }

    if (showScores && val === " " && Object.prototype.hasOwnProperty.call(state.moveScores, String(i))) {
      const scoreBadge = document.createElement("span");
      scoreBadge.className = "cell-score";
      const s = state.moveScores[String(i)];
      scoreBadge.textContent = s > 0 ? `+${s}` : `${s}`;
      cellBtn.appendChild(scoreBadge);
    }

    cellBtn.addEventListener("click", () => handleHumanClick(i));
    boardEl.appendChild(cellBtn);
  }

  compareBtn.disabled = state.isGameOver || state.isBusy;
}

function finishGame(winner, winningLine, isDraw) {
  state.isGameOver = true;
  state.winningLine = winningLine;

  if (winner === state.humanMark) {
    state.scores.human += 1;
    statusEl.textContent = `You win! (${winner})`;
  } else if (winner === state.aiMark) {
    state.scores.ai += 1;
    statusEl.textContent = `AI wins! (${winner})`;
  } else if (isDraw) {
    state.scores.draws += 1;
    statusEl.textContent = "Draw! Optimal play leads to a tie.";
  }

  updateScoreboard();
  renderBoard();
}

async function requestAiMove() {
  state.isBusy = true;
  statusEl.textContent = `AI (${state.aiMark}) is thinking...`;
  renderBoard();

  try {
    const response = await fetch("/api/move", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        board: state.board,
        aiMark: state.aiMark,
        algorithm: state.algorithm,
        difficulty: state.difficulty,
      }),
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || "Failed to compute AI move.");
    }

    state.board = data.board;
    state.moveScores = data.moveScores || {};
    updateStats(data.stats, data.bestScore);

    if (data.isGameOver) {
      finishGame(data.winner, data.winningLine, data.isDraw);
    } else {
      statusEl.textContent = `Your turn (${state.humanMark})`;
    }
  } catch (err) {
    statusEl.textContent = `Error: ${err.message}`;
  } finally {
    state.isBusy = false;
    renderBoard();
  }
}

async function handleHumanClick(index) {
  if (state.isGameOver || state.isBusy || state.board[index] !== " ") {
    return;
  }

  state.board[index] = state.humanMark;
  state.moveScores = {};
  compareCard.classList.add("hidden");

  const result = checkLocalResult(state.board);
  if (result.winner || result.isDraw) {
    finishGame(result.winner, result.winningLine, result.isDraw);
    return;
  }

  await requestAiMove();
}

async function handleCompare() {
  if (state.isGameOver || state.isBusy) return;

  try {
    const response = await fetch("/api/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        board: state.board,
        aiMark: state.aiMark,
      }),
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || "Comparison failed.");
    }

    compareCard.classList.remove("hidden");
    compareSummary.innerHTML =
      `From the current board for AI (<strong>${state.aiMark}</strong>):<br>` +
      `• <strong>Minimax:</strong> ${data.minimax.nodesEvaluated} nodes (${data.minimax.elapsedMs} ms), best square ${data.minimax.bestMove + 1}<br>` +
      `• <strong>Alpha-Beta:</strong> ${data.alphabeta.nodesEvaluated} nodes, ${data.alphabeta.prunedBranches} pruned (${data.alphabeta.elapsedMs} ms), best square ${data.alphabeta.bestMove + 1}<br>` +
      `• <strong>Search Reduction:</strong> ${data.nodeReductionPercent}% fewer nodes evaluated.`;
  } catch (err) {
    compareCard.classList.remove("hidden");
    compareSummary.textContent = `Comparison error: ${err.message}`;
  }
}

async function startNewGame() {
  state.humanMark = humanMarkSelect.value;
  state.aiMark = state.humanMark === "X" ? "O" : "X";
  state.firstTurn = firstTurnSelect.value;
  state.algorithm = algorithmSelect.value;
  state.difficulty = difficultySelect.value;
  state.board = Array(9).fill(" ");
  state.isGameOver = false;
  state.isBusy = false;
  state.winningLine = null;
  state.moveScores = {};
  compareCard.classList.add("hidden");
  updateStats(null, 0);

  if (state.firstTurn === "ai") {
    await requestAiMove();
  } else {
    statusEl.textContent = `Your turn (${state.humanMark})`;
    renderBoard();
  }
}

newGameBtn.addEventListener("click", startNewGame);
compareBtn.addEventListener("click", handleCompare);
humanMarkSelect.addEventListener("change", startNewGame);
firstTurnSelect.addEventListener("change", startNewGame);
algorithmSelect.addEventListener("change", () => {
  state.algorithm = algorithmSelect.value;
});
difficultySelect.addEventListener("change", () => {
  state.difficulty = difficultySelect.value;
});
showScoresCheckbox.addEventListener("change", renderBoard);

startNewGame();
