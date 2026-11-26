"use strict";

const byId = id => document.getElementById(id);
const board = byId("replay-board");
const match = byId("replay-match");
const gamePicker = byId("replay-game");
const view = byId("replay-view");
const sequence = byId("replay-sequence");
const play = byId("replay-play");
const previous = byId("replay-prev");
const next = byId("replay-next");
const speed = byId("replay-speed");
const moves = byId("replay-moves");
const locator = new URLSearchParams(location.search);
const boardCells = Array.from({ length: 90 }, () => {
  const cell = document.createElement("div");
  cell.className = "board-cell";
  cell.setAttribute("aria-hidden", "true");
  return cell;
});
board.replaceChildren(...boardCells);

const names = [
  { R: "车", N: "马", B: "相", A: "仕", C: "炮", P: "兵", K: "帅" },
  { R: "车", N: "马", B: "象", A: "士", C: "炮", P: "卒", K: "将" },
];
const colorName = side => side === 0 ? "红方" : "黑方";
const coord = square => `${"abcdefghi"[square % 9]}${Math.floor(square / 9)}`;
const result = score => {
  const selfPlay = currentReport?.kind === "selfplay";
  return ({ 1: selfPlay ? "模型 A 胜" : "模型胜", 0.5: "和棋", 0: selfPlay ? "模型 B 胜" : "模型负" })[score] || "未正常完赛";
};
const engineName = players => {
  const opponent = players?.b || "";
  return opponent.split(/[\\/]/).at(-1).replace(/^uci:/, "").replace(/\.example\.json$/, "")
    .replace(/\.json$/, "") || "对手";
};
const pieceName = (kind, side) => names[side]?.[kind?.toUpperCase()] || "暗子";
const put = (id, text) => { byId(id).textContent = text; };

let reports = [];
let currentReport = null;
let replay = null;
let ply = 0;
let selectedMove = null;
let generation = 0;
let timer = null;
let loading = false;

function playerName(side, useEngineName = false) {
  const isA = side === replay.a_color;
  if (currentReport.kind === "selfplay") return isA ? "模型 A" : "模型 B";
  return isA ? "模型" : useEngineName ? currentReport.engine : "引擎";
}

async function get(path, params) {
  const suffix = params ? `?${new URLSearchParams(params)}` : "";
  const response = await fetch(`/api/replay/${path}${suffix}`, { signal: AbortSignal.timeout(12000) });
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.json();
}

function status(text, kind = "idle") {
  put("replay-status", text);
  byId("replay-status").dataset.state = kind;
}

function boardNote(text) {
  const note = byId("replay-board-note");
  note.hidden = !text;
  note.textContent = text || "";
}

function piece(kind, side, hidden = false) {
  const token = document.createElement("span");
  token.className = hidden ? "board-piece is-dark" : "board-piece";
  token.dataset.side = side === 0 ? "red" : "black";
  token.textContent = hidden ? "暗" : pieceName(kind, side);
  return token;
}

function renderBoard(frame) {
  const flipped = replay.viewer === 1;
  board.dataset.flipped = String(flipped);
  const move = frame.last_move;
  boardCells.forEach((cell, index) => {
    const fromRed = (9 - Math.floor(index / 9)) * 9 + index % 9;
    const square = flipped ? 89 - fromRed : fromRed;
    const code = frame.board[square];
    if (cell.dataset.kind !== code) {
      cell.dataset.kind = code;
      if (code === ".") cell.replaceChildren();
      else cell.replaceChildren(piece(code, code === code.toUpperCase() ? 0 : 1, code.toUpperCase() === "X"));
    }
    cell.classList.toggle("is-origin", move?.origin === square);
    cell.classList.toggle("is-destination", move?.destination === square);
  });
  board.setAttribute("aria-label", `第 ${frame.ply} 步，${colorName(replay.viewer)}在下方`);
}

function renderCaptures(frame) {
  const viewer = replay.viewer;
  const render = (id, side) => {
    const tray = byId(id);
    const captures = frame.captures[side === 0 ? "red" : "black"];
    const markers = captures.map(record => piece(record.identity, 1 - side, record.identity == null));
    tray.replaceChildren(...markers);
    if (!markers.length) tray.textContent = "暂无";
  };
  put("replay-own-label", `${colorName(viewer)}已吃`);
  put("replay-opponent-label", `${colorName(1 - viewer)}已吃`);
  render("replay-own-captures", viewer);
  render("replay-opponent-captures", 1 - viewer);
}

function paintControls() {
  const total = replay ? replay.frames.length - 1 : 0;
  const blocked = loading || !replay;
  sequence.max = total;
  sequence.value = ply;
  sequence.disabled = blocked || !total;
  play.disabled = blocked || !total;
  previous.disabled = blocked || ply <= 0;
  next.disabled = blocked || ply >= total;
  play.textContent = timer === null ? "播放" : "暂停";
  play.setAttribute("aria-pressed", String(timer !== null));
}

function renderPly() {
  paintControls();
  if (!replay) return;
  const frame = replay.frames[ply];
  const move = frame.last_move;
  const who = move ? playerName(move.actor, true) : "";
  const moveText = move ? `${who}（${colorName(move.actor)}） ${coord(move.origin)} → ${coord(move.destination)}` : "开局布阵";
  renderBoard(frame);
  renderCaptures(frame);
  put("replay-ply", `${ply} / ${replay.frames.length - 1} 步`);
  put("replay-action", moveText);
  put("replay-reveal", move?.revealed_mover ? `翻出${pieceName(move.revealed_mover, move.actor)}` : "—");
  put("replay-capture", move?.captured
    ? `吃${pieceName(move.captured_identity, 1 - move.actor)}`
    : "—");
  put("replay-wdl", ply === replay.frames.length - 1
    ? result(replay.score) : `${colorName(frame.turn)}走棋`);
  if (selectedMove) selectedMove.removeAttribute("aria-current");
  selectedMove = ply > 0 ? moves.children[ply - 1]?.firstElementChild : null;
  if (selectedMove) {
    selectedMove.setAttribute("aria-current", "step");
    const listBounds = moves.getBoundingClientRect();
    const item = selectedMove.getBoundingClientRect();
    if (item.top < listBounds.top) moves.scrollTop += item.top - listBounds.top;
    if (item.bottom > listBounds.bottom) moves.scrollTop += item.bottom - listBounds.bottom;
  }
}

function pause() {
  if (timer !== null) clearInterval(timer);
  timer = null;
  paintControls();
}

function togglePlayback() {
  if (loading || !replay || replay.frames.length < 2) return;
  if (timer !== null) {
    pause();
    return;
  }
  if (ply === replay.frames.length - 1) ply = 0;
  timer = setInterval(() => {
    ply++;
    if (ply >= replay.frames.length - 1) pause();
    renderPly();
  }, 900 / Number(speed.value));
  renderPly();
}

function seek(target) {
  if (!replay || loading) return;
  pause();
  ply = Math.max(0, Math.min(target, replay.frames.length - 1));
  renderPly();
}

function renderMoveList() {
  moves.replaceChildren(...replay.frames.slice(1).map(frame => {
    const move = frame.last_move;
    const item = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    const player = playerName(move.actor);
    const label = document.createElement("span");
    label.textContent = `${frame.ply}. ${player}`;
    const token = document.createElement("span");
    token.textContent = `${coord(move.origin)} → ${coord(move.destination)}`;
    button.append(label, token);
    button.dataset.side = move.actor === 0 ? "red" : "black";
    button.addEventListener("click", () => seek(frame.ply));
    item.append(button);
    return item;
  }));
  moves.scrollTop = 0;
}

function encodeSelection() {
  const params = new URLSearchParams({
    report: currentReport.path, game: gamePicker.value, view: view.value,
  });
  history.replaceState(null, "", `/replay?${params}`);
}

async function loadGame(id, start = 0) {
  const action = ++generation;
  pause();
  loading = true;
  paintControls();
  status("正在读取棋局");
  try {
    const game = await get("game", { report: currentReport.path, game: id, view: view.value });
    if (action !== generation) return;
    replay = game;
    ply = Math.min(start, replay.frames.length - 1);
    renderMoveList();
    const a = colorName(replay.a_color)[0];
    const b = colorName(1 - replay.a_color)[0];
    put("replay-model", currentReport.kind === "selfplay"
      ? `同一检查点补打 · 模型 A 执${a} · 模型 B 执${b}`
      : `模型执${a} · 对阵 ${currentReport.engine}`);
    put("replay-result", result(replay.score));
    boardNote("");
    status("棋谱已载入", "running");
    encodeSelection();
  } catch {
    if (action !== generation) return;
    replay = null;
    ply = 0;
    moves.replaceChildren();
    status("棋谱读取失败", "error");
    boardNote("无法还原这盘棋。可以选择另一盘，或重新选择当前棋局。");
  } finally {
    if (action === generation) {
      loading = false;
      renderPly();
    }
  }
}

async function loadMatch(path, preferredGame = null) {
  const action = ++generation;
  pause();
  loading = true;
  paintControls();
  gamePicker.disabled = true;
  status("正在读取对局列表");
  currentReport = reports.find(report => report.path === path);
  const selfPlay = currentReport.kind === "selfplay";
  view.options[0].textContent = selfPlay ? "模型 A 视角" : "模型视角";
  view.options[1].textContent = selfPlay ? "模型 B 视角" : "引擎视角";
  put("replay-snapshot", Number.isInteger(currentReport.iteration)
    ? `第 ${currentReport.iteration} 轮检查点` : "轮次未记录");
  try {
    const listing = await get("games", { report: path });
    if (action !== generation) return;
    const games = [...listing.games].sort((a, b) =>
      (a.score == null) - (b.score == null) || b.plies - a.plies || a.game - b.game);
    gamePicker.replaceChildren(...games.map(item => new Option(
      `第 ${item.game + 1} 局 · ${selfPlay ? "模型 A" : "模型"}执${colorName(item.a_color)[0]} · ${item.plies} 步 · ${result(item.score)}`,
      String(item.game),
    )));
    if (!games.length) throw new Error("empty match");
    gamePicker.value = games.some(item => String(item.game) === preferredGame) ? preferredGame : String(games[0].game);
    gamePicker.disabled = false;
    view.disabled = false;
    await loadGame(gamePicker.value);
  } catch {
    if (action !== generation) return;
    replay = null;
    ply = 0;
    loading = false;
    moves.replaceChildren();
    boardNote("这个评测报告暂时无法打开。");
    status("暂无可播放棋局", "error");
    renderPly();
  }
}

async function initialize() {
  status("正在读取评测报告");
  try {
    const listing = await get("reports");
    reports = (listing.reports || []).map(info => ({
      ...info, engine: info.kind === "selfplay" ? "模型自博弈" : engineName(info.players),
    }))
      .sort((a, b) => (b.iteration ?? -1) - (a.iteration ?? -1)
        || (b.longest_plies || 0) - (a.longest_plies || 0) || a.engine.localeCompare(b.engine));
    if (!reports.length) {
      status("暂无评测报告");
      boardNote("评测报告写入后可在这里播放。");
      return;
    }
    const groups = [["selfplay", "模型自博弈"], ["external", "公开引擎实战"]].flatMap(([kind, label]) => {
      const items = reports.filter(report => report.kind === kind);
      if (!items.length) return [];
      const group = document.createElement("optgroup");
      group.label = label;
      group.append(...items.map(report => new Option(
        `${Number.isInteger(report.iteration) ? `第 ${report.iteration} 轮` : "旧评测"} · ${report.engine}`,
        report.path,
      )));
      return [group];
    });
    match.replaceChildren(...groups);
    const preferred = locator.get("report");
    const preferredKind = locator.get("kind") === "selfplay" ? "selfplay" : "external";
    match.value = reports.find(report => report.path === preferred)?.path
      || reports.find(report => report.kind === preferredKind)?.path || reports[0].path;
    view.value = locator.get("view") === "b" ? "b" : "a";
    match.disabled = false;
    await loadMatch(match.value, locator.get("game"));
  } catch {
    status("暂时无法读取评测报告", "error");
    boardNote("可以刷新页面再试。");
  }
}

match.addEventListener("change", () => loadMatch(match.value));
gamePicker.addEventListener("change", () => loadGame(gamePicker.value));
view.addEventListener("change", () => {
  if (currentReport && !gamePicker.disabled) loadGame(gamePicker.value, ply);
});
sequence.addEventListener("input", () => seek(Number(sequence.value)));
play.addEventListener("click", togglePlayback);
previous.addEventListener("click", () => seek(ply - 1));
next.addEventListener("click", () => seek(ply + 1));
speed.addEventListener("change", () => {
  if (timer !== null) {
    pause();
    togglePlayback();
  }
});
document.addEventListener("keydown", event => {
  if (!replay || loading || event.altKey || event.ctrlKey || event.metaKey
      || event.target.closest("input, select, button, a")) return;
  const jumps = { ArrowLeft: ply - 1, ArrowRight: ply + 1, Home: 0, End: replay.frames.length - 1 };
  if (event.key === " ") togglePlayback();
  else if (event.key in jumps) seek(jumps[event.key]);
  else return;
  event.preventDefault();
});
initialize();
