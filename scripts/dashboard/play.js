"use strict";

const byId = id => document.getElementById(id);
const page = byId("play-main");
const board = byId("play-board");
const kindPick = byId("play-kind");
const modelPick = byId("play-model");
const modePick = byId("play-mode");
const simsPick = byId("play-sims");
const sidePick = byId("play-side");
const dealInput = byId("play-deal");
const moveList = byId("play-moves");
const truthToggle = byId("play-truth");
const autoSuggest = byId("play-auto");
const buttons = {
  new: byId("play-new"), refresh: byId("play-refresh"), undo: byId("play-undo"),
  hint: byId("play-hint"), resign: byId("play-resign"), suggest: byId("play-suggest"),
};
const names = [
  { R: "车", N: "马", B: "相", A: "仕", C: "炮", P: "兵", K: "帅" },
  { R: "车", N: "马", B: "象", A: "士", C: "炮", P: "卒", K: "将" },
];
const KINDS = ["R", "N", "B", "A", "C", "P"];
const pieceName = (kind, side) => names[side]?.[kind?.toUpperCase()] || "暗";
const coord = square => `${"abcdefghi"[square % 9]}${Math.floor(square / 9)}`;
const moveText = action => `${coord(Math.floor(action / 90))}→${coord(action % 90)}`;
const pct = value => `${Math.round(value * 100)}%`;
const SETTINGS_KEY = "jieqi-play-settings";

const cells = Array.from({ length: 90 }, () => {
  const cell = document.createElement("button");
  cell.type = "button";
  cell.className = "board-cell";
  cell.tabIndex = -1;
  return cell;
});
board.replaceChildren(...cells);

let state = null;
let selected = null;
let busy = false;
let hint = null;
let hosted = true;
let ready = false;

const real = () => state?.kind === "real";
const myTurn = () => state && !state.finished && state.turn === state.human;
const opponentName = () => real() ? "对手" : "AI";

function status(text, kind = "idle") {
  byId("play-status").textContent = text;
  byId("play-status").dataset.state = kind;
}

function note(text) {
  const element = byId("play-board-note");
  element.textContent = text || "";
  element.hidden = !text;
}

async function api(path, body) {
  const response = await fetch(path.slice(1), body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json", "X-Jieqi-Request": "1" }, body: JSON.stringify(body),
  });
  if (response.status === 401 || (response.redirected && new URL(response.url).pathname === "/login")) {
    location.replace("/login?next=" + encodeURIComponent(location.pathname));
    throw new Error("登录已过期");
  }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
  return data;
}

function token(kind, side, dark = false, wasDark = false) {
  const element = document.createElement("span");
  element.className = "board-piece" + (dark ? " is-dark" : "") + (wasDark ? " was-dark" : "");
  element.dataset.side = side === 0 ? "red" : "black";
  element.textContent = dark ? "暗" : pieceName(kind, side);
  return element;
}

const squareOf = index => {
  const fromRed = (9 - Math.floor(index / 9)) * 9 + index % 9;
  return state?.human === 1 ? 89 - fromRed : fromRed;
};
// squareOf 的反函数：格子号 → 它画在第几个格子里（执黑时整盘镜像）
const indexOf = square => {
  const fromRed = state?.human === 1 ? 89 - square : square;
  return (9 - Math.floor(fromRed / 9)) * 9 + fromRed % 9;
};

function legalFrom(square) {
  return (state?.legal || []).filter(action => Math.floor(action / 90) === square).map(action => action % 90);
}

function highlighted() {
  if (real()) return state?.suggestion && myTurn() ? state.suggestion.action : undefined;
  return hint?.moves?.[0]?.action;
}

/* ---------- 棋子层 ----------
   棋子元素是常驻的，一次 paint 只改变了的那几个。原来每次 paint 都 replaceChildren 重做 32 个棋子，
   每个新元素都会重放一遍入场动画：整盘一起翻，根本看不出是哪个子走了，还白白合成 32 层（卡的就是这个）。
   走子：把元素挂到目标格，再用 Web Animations 从偏移量滑回 0。全程只动 transform / opacity，不碰 left/top，
   布局不会重算。格子是正方的，位移按格数算，量一次格子大小就够，不用逐个 getBoundingClientRect。*/
const REDUCED = matchMedia("(prefers-reduced-motion: reduce)");
const pieceEls = new Map();            // 格子号 → 棋子元素
const settled = animation => animation.finished.catch(() => {});
let shownKey = "";                     // 现在画的是哪一局
let shownPly = 0;                      // 已经演到第几个半回合
let animating = 0;                     // 正在演的走子动画数
let shownMove = null;                  // 角标画的是哪一步（跟着正在演的那步走，不抢在前面）
let previewed = null;                  // 没等服务器就先走的那一步 {origin, destination, before}
let animQueue = Promise.resolve();

function faceAt(square) {
  if (!state) return null;
  const truth = state.truth && truthToggle.checked;
  const seen = state.board[square];
  const code = truth ? state.truth[square] : seen;
  if (code === ".") return null;
  return { code, dark: code.toUpperCase() === "X", wasDark: !!truth && seen.toUpperCase() === "X" };
}

const faceKey = face => face.code + (face.wasDark ? "+" : "");

function dress(element, face) {
  const side = face.code === face.code.toUpperCase() ? 0 : 1;
  element.className = "board-piece" + (face.dark ? " is-dark" : "") + (face.wasDark ? " was-dark" : "");
  element.dataset.side = side === 0 ? "red" : "black";
  element.dataset.face = faceKey(face);
  element.textContent = face.dark ? "暗" : pieceName(face.code, side);
  return element;
}

function wipeBoard() {
  shownMove = null;
  previewed = null;
  pieceEls.forEach(element => element.remove());
  pieceEls.clear();
  board.querySelectorAll(".board-piece, .board-ripple").forEach(element => element.remove());
  trail(null);
}

// 把棋子摆成 state 的样子：只增删改变了的，没动的元素原地不动
function syncPieces() {
  const dealing = pieceEls.size === 0 && !REDUCED.matches;
  let order = 0;
  for (let square = 0; square < 90; square++) {
    const face = faceAt(square);
    const element = pieceEls.get(square);
    if (!face) {
      if (element) { element.remove(); pieceEls.delete(square); }
      continue;
    }
    if (element) {
      if (element.dataset.face !== faceKey(face)) dress(element, face);
      continue;
    }
    const born = dress(document.createElement("span"), face);
    cells[indexOf(square)].append(born);
    pieceEls.set(square, born);
    if (dealing) born.animate(                   // 开局发牌：一枚一枚落下来
      [{ opacity: 0, transform: "translateY(-18%) scale(.55)" }, { opacity: 1, transform: "none" }],
      { duration: 420, delay: 14 * order++, easing: "cubic-bezier(.2,.9,.3,1.25)", fill: "backwards" });
  }
}

// 刚走过的那一步：起点画个空心圈，拉一条线到终点，留到下一步再换
function trail(fromIndex, toIndex) {
  const group = byId("board-trail");
  if (!group) return;
  if (fromIndex === null) { group.classList.remove("on"); return; }
  const cx = index => 50 + 100 * (index % 9), cy = index => 50 + 100 * Math.floor(index / 9);
  const line = byId("board-trail-line"), ring = byId("board-trail-ring");
  const x1 = cx(fromIndex), y1 = cy(fromIndex), x2 = cx(toIndex), y2 = cy(toIndex);
  const length = Math.hypot(x2 - x1, y2 - y1);
  line.setAttribute("d", `M${x1} ${y1}L${x2} ${y2}`);
  line.style.strokeDasharray = length;
  ring.setAttribute("cx", x1);
  ring.setAttribute("cy", y1);
  group.classList.add("on");
  if (REDUCED.matches) return;
  line.animate([{ strokeDashoffset: length, opacity: .85 }, { strokeDashoffset: 0, opacity: .85, offset: .6 }, { strokeDashoffset: 0, opacity: .4 }],
    { duration: 620, easing: "cubic-bezier(.3,.9,.25,1)" });
  ring.animate([{ transform: "scale(.25)", opacity: 0 }, { transform: "scale(1)", opacity: .55 }],
    { duration: 340, easing: "cubic-bezier(.2,.9,.3,1.25)" });
}

// 落子：终点荡开一圈
function ripple(index) {
  if (REDUCED.matches) return;
  const dot = document.createElement("i");
  dot.className = "board-ripple";
  cells[index].append(dot);
  settled(dot.animate([{ transform: "scale(.4)", opacity: .6 }, { transform: "scale(1.2)", opacity: 0 }],
    { duration: 520, easing: "cubic-bezier(.2,.7,.3,1)" })).then(() => dot.remove());
}

// 搬子：被吃的先亮真身（知道的话）再缩掉，走的子从起点滑过来，落点荡一圈
// identity 为 null 表示还不知道吃的是什么（点完就走、服务器还没答复的那种）
async function slideMove(element, origin, destination, identity) {
  const from = indexOf(origin), to = indexOf(destination);
  const box = cells[0].getBoundingClientRect();  // 一步量一次，动画里不再读布局
  const dx = (from % 9 - to % 9) * box.width;
  const dy = (Math.floor(from / 9) - Math.floor(to / 9)) * box.height;
  const span = Math.hypot(from % 9 - to % 9, Math.floor(from / 9) - Math.floor(to / 9));
  const duration = Math.round(Math.min(430, 190 + span * 34));

  const eaten = pieceEls.get(destination);
  if (eaten) {
    pieceEls.delete(destination);
    if (identity) dress(eaten, { code: identity, dark: false, wasDark: false });
    eaten.dataset.anim = "gone";
    settled(eaten.animate([
      { opacity: 1, transform: "none" },
      { opacity: 1, transform: "none", offset: .55 },
      { opacity: 0, transform: "scale(.45) rotate(14deg)" },
    ], { duration: duration + 240, easing: "cubic-bezier(.4,0,.7,.4)" })).then(() => eaten.remove());
  }

  pieceEls.delete(origin);
  pieceEls.set(destination, element);
  cells[to].append(element);
  element.dataset.anim = "move";
  trail(from, to);
  await settled(element.animate([
    { transform: `translate(${dx}px, ${dy}px)` },
    { transform: `translate(${dx * .5}px, ${dy * .5}px) scale(1.12)`, offset: .45 },
    { transform: "none" },
  ], { duration, easing: "cubic-bezier(.34,.86,.26,1)" }));
  delete element.dataset.anim;
  ripple(to);
}

/* 点完就走，不等服务器（2026-11-29 用户：“点击以后还是会停一秒棋子才会走”）。
   那一秒是真在等网络：请求要先过 auth_request（后端探本机那台在不在线，实测中位 426 ms），
   再经隧道转给对弈服务，一来一回将近一秒。但这一步的起点终点是你自己定的，不用问服务器；
   不确定的只有翻出什么，那一下等答复再翻——正好是揭棋的样子。
   本地 state 跟着改一份，syncPieces 才不会把子摆回原位；服务器不认这步就 undoPreview 摆回去。*/
function previewMove(origin, destination) {
  const element = pieceEls.get(origin);
  if (!element || !state || REDUCED.matches) return;
  const board = state.board.split("");
  board[destination] = board[origin];
  board[origin] = ".";
  previewed = { origin, destination, before: state };
  state = { ...state, board: board.join(""), legal: [] };
  shownMove = { origin, destination };
  queueAnim(() => slideMove(element, origin, destination, null));
}

function undoPreview() {
  if (!previewed) return;
  state = previewed.before;
  previewed = null;
  shownMove = state?.moves.at(-1) || null;
  trail(null);
}

// 演一步：搬子（抢跑过就跳过）→ 暗子落了地才翻开（揭棋的规矩）
async function playMove(move) {
  const jumped = previewed?.origin === move.origin && previewed?.destination === move.destination;
  previewed = null;
  const element = pieceEls.get(jumped ? move.destination : move.origin);
  if (!element) return;                          // 和棋盘对不上就不演，交给 syncPieces 直接摆好
  shownMove = move;
  markCells();                                   // 角标跟着这一步走
  if (!jumped) await slideMove(element, move.origin, move.destination, move.captured_identity);

  const face = faceAt(move.destination);
  if (!face) return;
  if (!move.revealed || face.dark) { if (element.dataset.face !== faceKey(face)) dress(element, face); return; }
  element.dataset.anim = "flip";                 // 翻面：转到侧面时换脸，看着就是一枚子翻过来
  const close = element.animate([{ transform: "perspective(640px) rotateY(0)" }, { transform: "perspective(640px) rotateY(86deg) scale(1.08)" }],
    { duration: 150, easing: "cubic-bezier(.5,0,.9,.5)", fill: "forwards" });
  await settled(close);
  dress(element, face);
  const open = element.animate([{ transform: "perspective(640px) rotateY(-86deg) scale(1.08)" }, { transform: "perspective(640px) rotateY(0)" }],
    { duration: 220, easing: "cubic-bezier(.22,.9,.3,1.1)" });
  close.cancel();
  element.classList.add("is-fresh");
  setTimeout(() => element.classList.remove("is-fresh"), 900);
  await settled(open);
  delete element.dataset.anim;
}

// 一步一步排队演，演完对一遍棋盘。抢跑那步还没等到答复时不动角标（它指的那步还没进 moves）
function queueAnim(run) {
  animating += 1;
  animQueue = animQueue.then(run).catch(() => {}).then(() => {
    animating -= 1;
    if (animating) return;
    if (!previewed) shownMove = state?.moves.at(-1) || null;
    syncPieces();
    markCells();
  });
}

// 格子上的标记：可走的子、选中、能落子的点、刚走过的两格、提示
function markCells() {
  const last = shownMove;
  const movable = new Set(), targets = new Set();
  for (const action of state?.legal || []) {
    const origin = Math.floor(action / 90);
    movable.add(origin);
    if (origin === selected) targets.add(action % 90);
  }
  const hinted = highlighted();
  const hintFrom = hinted === undefined ? -1 : Math.floor(hinted / 90);
  const hintTo = hinted === undefined ? -1 : hinted % 90;
  const locked = busy || !state || state.finished;
  cells.forEach((cell, index) => {
    const square = squareOf(index);
    cell.dataset.square = square;
    cell.classList.toggle("is-origin", last?.origin === square);
    cell.classList.toggle("is-destination", last?.destination === square);
    cell.classList.toggle("is-selected", selected === square);
    cell.classList.toggle("is-target", targets.has(square));
    cell.classList.toggle("is-movable", !busy && movable.has(square));
    cell.classList.toggle("is-hint", square === hintFrom || square === hintTo);
    cell.disabled = locked;
    cell.setAttribute("aria-label", `${coord(square)} ${cell.textContent || "空"}`);
  });
}

function renderBoard() {
  board.dataset.flipped = String(state?.human === 1);
  const key = state ? `${state.id}/${state.deal}/${state.human}` : "";
  if (key !== shownKey) { wipeBoard(); shownKey = key; shownPly = 0; }
  const last = state?.moves.at(-1);
  const ply = last ? last.ply : 0;
  if (ply < shownPly) { shownPly = ply; trail(null); }       // 悔棋：直接跳回去，不倒着演
  if (ply > shownPly) {
    const stepwise = ply === shownPly + 1 && pieceEls.size > 0 && !REDUCED.matches;
    shownPly = ply;
    if (stepwise) queueAnim(() => playMove(last));
  }
  if (!animating) { shownMove = last || null; syncPieces(); }  // 正在演的时候棋子和角标归动画管
  markCells();
}

function captureTray(id, side) {
  const records = state ? state.captures[side === 0 ? "red" : "black"] : [];
  const tray = byId(id);
  const key = records.map(record => record.identity ?? "X").join("");
  if (tray.dataset.key === key) return;        // 没变就不动，别每次 paint 都重做一托盘棋子
  tray.dataset.key = key;
  tray.replaceChildren(...records.map(record => token(record.identity, 1 - side, record.identity == null)));
}

function resultText() {
  if (!state) return "—";
  if (!state.finished) {
    if (previewed) return real() ? "正在记这一步" : "AI 思考中";   // 子已经走了，在等服务器答复
    if (myTurn()) return real() ? "轮到我" : "轮到你走";
    return real() ? "轮到对手（请输入对手着法）" : "AI 思考中";
  }
  if (state.reason === "resigned") return "你认输了";
  return { 1: "你赢了", 0.5: "和棋", 0: "你输了" }[state.score] || "已结束";
}

function currentEval() {
  if (real() && state.suggestion && myTurn()) return state.suggestion;
  return state?.moves.slice().reverse().find(move => move.eval)?.eval || null;
}

function renderEval() {
  const evaluation = currentEval();
  const bar = (id, value) => { byId(id).style.flexGrow = String(value); };
  byId("play-eval-note").textContent = real()
    ? "轮到你时，AI 从你这一方能看到的信息出发估计（不知道任何没翻开的暗子）。"
    : "AI 走棋前，从它自己能看到的局面估计（按你的视角显示胜/和/负）。";
  if (!evaluation) {
    bar("play-bar-win", 1); bar("play-bar-draw", 1); bar("play-bar-loss", 1);
    byId("play-eval-text").textContent = "—";
    return;
  }
  // WDL is stored from the side the network evaluated; show it from the user's side.
  const mine = evaluation.side === state.human
    ? evaluation : { win: evaluation.loss, draw: evaluation.draw, loss: evaluation.win };
  bar("play-bar-win", mine.win); bar("play-bar-draw", mine.draw); bar("play-bar-loss", mine.loss);
  byId("play-eval-text").textContent =
    `我方胜 ${pct(mine.win)} · 和 ${pct(mine.draw)} · 负 ${pct(mine.loss)}（用时 ${evaluation.seconds ?? "—"} 秒）`;
}

function describe(move) {
  const side = move.actor;
  const parts = [`${coord(move.origin)}→${coord(move.destination)}`];
  if (move.revealed) parts.push(`翻${pieceName(move.revealed, side)}`);
  if (move.captured) parts.push(`吃${move.captured_identity ? pieceName(move.captured_identity, 1 - side) : "暗子"}`);
  return parts.join(" ");
}

function moveLabel(move) {
  let what = describe(move);
  if (real() && move.eval && move.eval.action !== undefined) {
    what += move.eval.action === move.origin * 90 + move.destination ? "（同 AI）" : `（AI 推荐 ${moveText(move.eval.action)}）`;
  }
  return [`${move.ply}. ${move.actor === state.human ? "我" : opponentName()}`, what, move.actor === 0 ? "red" : "black"];
}

function moveRow(move, key) {
  const [whoText, whatText, side] = moveLabel(move);
  const item = document.createElement("li");
  item.dataset.key = key;
  const row = document.createElement("div");
  row.className = "play-move";
  row.dataset.side = side;
  const who = document.createElement("span");
  who.textContent = whoText;
  const what = document.createElement("span");
  what.textContent = whatText;
  row.append(who, what);
  item.append(row);
  return item;
}

// 只动变了的那几行。整列重建的话，每一行的入场动画会在每次 paint 重放一遍（整张单子一起闪）
function renderMoves() {
  if (!state || !state.moves.length) {
    moveList.innerHTML = `<li class="list-empty">${state ? "等待第一步" : "尚未开局"}</li>`;
    return;
  }
  const keys = state.moves.map(move => moveLabel(move).join("|"));
  while (moveList.children.length > keys.length) moveList.lastElementChild.remove();
  let changed = false;
  keys.forEach((key, index) => {
    const old = moveList.children[index];
    if (old && old.dataset.key === key) return;
    const row = moveRow(state.moves[index], key);
    if (old) old.replaceWith(row); else moveList.append(row);
    changed = true;
  });
  if (changed) moveList.scrollTop = moveList.scrollHeight;
}

function suggestionText() {
  if (real()) {
    const suggestion = state.suggestion;
    if (!suggestion || !myTurn()) return "";
    const policy = suggestion.moves.map(move => `${moveText(move.action)} ${pct(move.probability)}`).join("，");
    return `AI 推荐：${moveText(suggestion.action)}　（直接策略前三：${policy}）`;
  }
  return hint?.moves ? "提示：" + hint.moves.map(move => `${moveText(move.action)} ${pct(move.probability)}`).join("，") : "";
}

// 下完一盘报一笔给管理面板（/status/ 上看谁下了多少盘、什么配置、输赢）。
// 只在托管模式下报：本机单独跑 play_server 时没有附魔台后端。失败就算了，不打扰下棋。
let reported = null;

function reportGame() {
  const key = state && state.finished ? String(state.id ?? state.deal ?? "") + ":" + state.moves.length : null;
  if (!hosted || !key || key === reported) return;
  reported = key;
  fetch("/board/api/jieqi/report", {
    method: "POST", credentials: "same-origin",
    headers: { "Content-Type": "application/json", "X-Board": "1" },
    body: JSON.stringify({
      kind: state.kind, mode: state.mode, simulations: state.simulations, human: state.human,
      score: state.score, reason: state.reason, plies: state.moves.length,
    }),
  }).catch(() => {});
}

function paint() {
  page.dataset.kind = state ? state.kind : kindPick.value;
  renderBoard();
  captureTray("play-own-captures", state?.human ?? 0);
  captureTray("play-opponent-captures", state ? 1 - state.human : 1);
  byId("play-opponent-caption").textContent = `${opponentName()}已吃`;
  renderEval();
  renderMoves();
  const result = byId("play-result");
  result.textContent = resultText();
  result.classList.toggle("is-thinking", !!(busy && state && !state.finished));
  byId("play-counters").textContent = state
    ? `${state.in_check ? "将军！ · " : ""}无吃子 ${state.no_capture_plies} 半回合（80 判和）` : "";
  byId("play-hint-text").textContent = state ? suggestionText() : "";
  const playing = state && !state.finished;
  buttons.undo.textContent = real() ? "撤销上一步" : "悔棋";
  buttons.undo.disabled = busy || !state || (real() ? !state.moves.length
    : !state.moves.some(move => move.actor === state.human));
  buttons.hint.disabled = busy || !playing || !myTurn();
  buttons.suggest.disabled = busy || !playing || !myTurn();
  buttons.resign.disabled = busy || !playing;
  buttons.new.disabled = busy || (hosted ? !ready : !modelPick.value);
  truthToggle.disabled = !state?.truth;
  byId("play-deal-field").hidden = kindPick.value === "real";
  note(state ? (state.finished ? resultText() : "") : "点“新开一局”开始对弈");
  reportGame();
}

function describeModel(info) {
  if (!info) return "";
  const parts = [];
  if (info.algorithm) parts.push(info.algorithm === "distill" ? "蒸馏" : info.algorithm === "selfplay" ? "自博弈 RL" : info.algorithm);
  if (info.step != null) parts.push(`第 ${info.step.toLocaleString()} 步`);
  parts.push(`${(info.parameters / 1e6).toFixed(1)}M 参数（${info.width}×${info.layers}）`);
  return parts.join(" · ");
}

async function aiTurn() {
  if (!state || state.finished || state.turn === state.human || real()) return;
  busy = true;
  paint();
  status("AI 思考中…", "running");
  try {
    state = await api("/api/ai", { id: state.id });
    status(state.finished ? "对局结束" : "轮到你走");
  } catch (error) {
    status(`AI 走子失败：${error.message}`, "error");
  } finally {
    busy = false;
    paint();
  }
}

async function suggest() {
  if (!real() || !myTurn() || state.suggestion) return;
  busy = true;
  paint();
  status("AI 计算推荐中…", "running");
  try {
    state = await api("/api/suggest", { id: state.id });
    status("轮到我：可以按推荐走，也可以点自己实际走的那步");
  } catch (error) {
    status(`推荐失败：${error.message}`, "error");
  } finally {
    busy = false;
    paint();
  }
}

// Ask the user which piece a dark piece turned out to be. Resolves to a kind letter, or null when cancelled.
function pickPiece(title, side, pool) {
  const picker = byId("play-picker");
  byId("play-picker-title").textContent = title;
  return new Promise(resolve => {
    const finish = value => {
      picker.hidden = true;
      byId("play-picker-cancel").onclick = null;
      resolve(value);
    };
    byId("play-picker-options").replaceChildren(...KINDS.filter(kind => pool[kind] > 0).map(kind => {
      const button = document.createElement("button");
      button.type = "button";
      const count = document.createElement("small");
      count.textContent = `剩 ${pool[kind]}`;
      button.append(token(kind, side), count);
      button.onclick = () => finish(kind);
      return button;
    }));
    byId("play-picker-cancel").onclick = () => finish(null);
    picker.hidden = false;
  });
}

async function play(action) {
  selected = null;
  hint = null;
  if (real()) {
    const origin = Math.floor(action / 90);
    const destination = action % 90;
    const actor = state.turn;
    const colors = ["red", "black"];
    const body = { id: state.id, action };
    busy = true;
    paint();
    if ("Xx".includes(state.board[origin])) {
      body.reveal = await pickPiece(`${actor === state.human ? "我" : "对手"}翻开的暗子是什么？`,
        actor, state.pools[colors[actor]]);
      if (!body.reveal) { busy = false; paint(); return; }
    }
    if ("Xx".includes(state.board[destination]) && actor === state.human) {
      body.captured = await pickPiece("我吃掉的暗子是什么？", 1 - actor, state.pools[colors[1 - actor]]);
      if (!body.captured) { busy = false; paint(); return; }
    }
    previewMove(origin, destination);              // 先走给人看，再去问服务器
    paint();
    try {
      state = await api("/api/enter", body);
      status(state.finished ? "对局结束" : myTurn() ? "轮到我" : "轮到对手：在棋盘上点对手实际走的那步");
    } catch (error) {
      undoPreview();
      status(`输入失败：${error.message}`, "error");
    }
    busy = false;
    paint();
    if (autoSuggest.checked) await suggest();
    return;
  }
  busy = true;
  previewMove(Math.floor(action / 90), action % 90);   // 先走给人看，再去问服务器
  status("AI 思考中…", "running");
  paint();
  try {
    state = await api("/api/move", { id: state.id, action });
  } catch (error) {
    undoPreview();                                     // 这步没被接受，摆回去
    status(`走子失败：${error.message}`, "error");
    busy = false;
    paint();
    return;
  }
  busy = false;
  await aiTurn();
}

board.addEventListener("click", event => {
  const cell = event.target.closest(".board-cell");
  if (!cell || busy || !state || state.finished || (!real() && !myTurn())) return;
  const square = Number(cell.dataset.square);
  if (selected !== null && legalFrom(selected).includes(square)) {
    play(selected * 90 + square);
    return;
  }
  selected = legalFrom(square).length ? (selected === square ? null : square) : null;
  paint();
});

function saveSettings() {
  const settings = {
    kind: kindPick.value, sims: simsPick.value,
    side: sidePick.value, auto: autoSuggest.checked,
  };
  if (!hosted) Object.assign(settings, { model: modelPick.value, mode: modePick.value });
  localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings));
}

async function loadSettings() {
  const saved = JSON.parse(localStorage.getItem(SETTINGS_KEY) || "{}");
  try {
    const data = await api("/api/models");
    hosted = data.hosted;
    page.dataset.hosted = String(hosted);
    document.querySelectorAll("[data-local-only]").forEach(element => { element.hidden = hosted; });
    if (hosted) {
      ready = data.ready;
      byId("play-apps").hidden = false;
      kindPick.value = "ai";
      simsPick.replaceChildren(...data.simulations.map(count => new Option(count, count)));
      saved.sims = data.simulations.includes(Number(saved.sims)) ? saved.sims : String(data.simulations[0]);
      byId("play-resource-note").hidden = false;
      simsPick.setAttribute("aria-describedby", "play-resource-note");
      status(ready ? "" : "对弈服务暂不可用，请稍后刷新页面");
    } else if (!data.models.length) {
      modelPick.replaceChildren(new Option("模型目录里还没有 .pt 文件", ""));
      status("把检查点（.pt）放进模型目录后点“刷新模型”");
    } else {
      const previous = modelPick.value || saved.model;
      modelPick.replaceChildren(...data.models.map(item => new Option(
        `${item.name}（${item.size_mb} MB，${new Date(item.modified * 1000).toLocaleString()}）`, item.id)));
      if (data.models.some(item => item.id === previous)) modelPick.value = previous;
      status(`找到 ${data.models.length} 个模型 · 设备 ${data.device}`);
    }
  } catch (error) {
    status(`连接对弈服务失败：${error.message}`, "error");
  }
  if (saved.kind) kindPick.value = saved.kind;
  if (!hosted && saved.mode) modePick.value = saved.mode;
  if (saved.sims) simsPick.value = saved.sims;
  if (saved.side) sidePick.value = saved.side;
  if (saved.auto !== undefined) autoSuggest.checked = saved.auto;
  simsPick.disabled = !hosted && modePick.value !== "fast";
  paint();
}

buttons.refresh.addEventListener("click", loadSettings);
modePick.addEventListener("change", () => { simsPick.disabled = modePick.value !== "fast"; saveSettings(); });
[kindPick, modelPick, simsPick, sidePick, autoSuggest].forEach(element => element.addEventListener("change", () => {
  saveSettings();
  paint();
}));
truthToggle.addEventListener("change", paint);

buttons.new.addEventListener("click", async () => {
  saveSettings();
  const human = sidePick.value === "random" ? Math.round(Math.random()) : Number(sidePick.value);
  busy = true;
  selected = null;
  hint = null;
  reported = null;
  truthToggle.checked = true;
  status("正在开局…", "running");
  paint();
  try {
    const settings = {
      kind: kindPick.value, simulations: Number(simsPick.value),
      human, deal: dealInput.value.trim() || null,
    };
    if (!hosted) Object.assign(settings, { model: modelPick.value, mode: modePick.value });
    state = await api("/api/new", settings);
    if (!hosted) {
      const label = modelPick.selectedOptions[0].text.split("（")[0];
      byId("play-model-label").textContent = real() ? `实战辅助 · ${label}` : `${label} · 布局 ${state.deal}`;
      byId("play-model-info").textContent = describeModel(state.model_info);
    }
    status(real()
      ? (human === 0 ? "我执红先走。双方的每一步都在棋盘上点出来，翻子/吃暗子时选出是什么子" : "我执黑：先在棋盘上点出对手（红方）的第一步")
      : (human === 0 ? "你执红先走" : "你执黑，AI 先走"));
  } catch (error) {
    status(`开局失败：${error.message}`, "error");
  } finally {
    busy = false;
    paint();
  }
  if (real()) {
    if (autoSuggest.checked) await suggest();
  } else {
    await aiTurn();
  }
});

buttons.undo.addEventListener("click", async () => {
  busy = true;
  try {
    state = await api("/api/undo", { id: state.id });
    selected = null;
    hint = null;
    status(real() ? "已撤销上一步" : "已悔棋");
  } catch (error) {
    status(`撤销失败：${error.message}`, "error");
  } finally {
    busy = false;
    paint();
  }
});

buttons.suggest.addEventListener("click", suggest);

buttons.hint.addEventListener("click", async () => {
  try {
    hint = (await api("/api/hint", { id: state.id })).hint;
  } catch (error) {
    status(`提示失败：${error.message}`, "error");
  }
  paint();
});

buttons.resign.addEventListener("click", async () => {
  if (!confirm("确定认输？")) return;
  state = await api("/api/resign", { id: state.id });
  paint();
});

loadSettings();
