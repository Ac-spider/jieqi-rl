"use strict";

const byId = id => document.getElementById(id);
const absent = "暂无";
const finite = Number.isFinite;
const integer = new Intl.NumberFormat("zh-CN", { maximumFractionDigits: 0 });
const decimal = new Intl.NumberFormat("zh-CN", { maximumFractionDigits: 2 });
const clock = new Intl.DateTimeFormat("zh-CN", {
  timeZone: "Asia/Singapore", hour: "2-digit", minute: "2-digit", second: "2-digit", hourCycle: "h23",
});
const number = value => finite(value) ? integer.format(value) : "—";
const fixed = (value, digits = 2) => finite(value) ? value.toFixed(digits) : "—";
const percent = value => finite(value) ? `${fixed(value * 100, 1)}%` : "—";
const seconds = value => finite(value) ? `${fixed(value, 1)} 秒` : "—";
const gib = value => finite(value) ? fixed(value / 1024, 1) : "—";
const timestamp = value => finite(value) ? clock.format(new Date(value * 1000)) : absent;
const ratio = (count, total) => finite(count) && total > 0 ? count / total : null;
const gamesPerHour = (row, duration) => row[duration] > 0 ? row.games * 3600 / row[duration] : null;
const localGamesPerHour = row => row.sampling_seconds > 0
  ? (row.games - (row.external_actor_games ?? 0)) * 3600 / row.sampling_seconds : null;

const statuses = {
  healthy: ["运行中", "running"],
  warning: ["运行有告警", "stale"],
  starting: ["正在启动", "idle"],
  stalled: ["进度停滞", "stale"],
  crashed: ["训练已退出", "error"],
  completed: ["训练已完成", "idle"],
  unverified: ["进程状态未核实", "stale"],
};
const warnings = {
  source_unreachable: "无法连接数据源，正在重试。",
  stale_connection: "数据源刷新超时，页面保留上次成功采集的数据。",
  local_connection: "网页服务连接中断，正在重试。",
  nonfinite_metrics: "最新轮次含非有限数值，请查看训练日志。",
  malformed_metrics_after_latest_record: "最近的训练指标记录格式异常。",
  console_failure: "训练控制台报告了运行错误。",
  missing_pid_file: "未找到训练进程记录。",
  invalid_pid_file: "训练进程记录无法读取。",
  launcher_exited: "训练进程已退出。",
  launcher_zombie: "训练进程已结束，等待系统回收。",
  launcher_identity_mismatch: "记录的进程与此训练任务不符。",
  no_recent_committed_iteration: "超过预期时间未写入新的已完成轮次。",
  sustained_throughput_drop: "整轮吞吐连续低于同阶段基线。",
  sustained_low_policy_entropy: "策略持续呈现低熵与极高单步概率。",
  sustained_wdl_overconfidence: "赛果头持续出现高置信误判和较大校准误差。",
  sustained_low_optimizer_coverage: "PPO 持续只处理少量样本，并出现较大的裁剪比例或 KL。",
};

function put(id, text) {
  const node = byId(id);
  if (node.textContent !== text) node.textContent = text;
}

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function details(id, items) {
  byId(id).replaceChildren(...items.map(([label, value, metric]) => {
    const pair = element("div");
    const term = element("dt");
    if (metric) {
      const button = element("button", label, "metric-link");
      button.type = "button";
      button.setAttribute("aria-label", `查看${label}的逐轮趋势`);
      button.addEventListener("click", () => openMetric(metric));
      term.append(button);
    } else {
      term.textContent = label;
    }
    pair.append(term, element("dd", value));
    return pair;
  }));
}

function table(id, rows, columns, placeholder, group = false) {
  const body = byId(id);
  if (rows.length === 0) {
    const row = element("tr");
    const cell = element("td", placeholder, "empty-cell");
    cell.colSpan = columns;
    row.append(cell);
    body.replaceChildren(row);
    return;
  }
  body.replaceChildren(...rows.map((values, rowIndex) => {
    const row = element("tr");
    const groupStart = group && values[0] !== rows[rowIndex - 1]?.[0];
    if (groupStart) row.className = "checkpoint-group";
    values.forEach((value, index) => {
      const cell = element(index === 0 ? "th" : "td");
      if (value instanceof Node) cell.append(value);
      else cell.textContent = value;
      if (index === 0) {
        cell.scope = "row";
        if (group && !groupStart) cell.replaceChildren(element("span", value, "visually-hidden"));
      }
      row.append(cell);
    });
    return row;
  }));
}

class RoundChart {
  constructor(id, series, scale, { discrete = false, empty = "等待首轮训练日志" } = {}) {
    this.discrete = discrete;
    this.empty = empty;
    this.rows = [];
    this.active = null;
    this.host = byId(`${id}-chart`);
    this.canvas = element("canvas");
    this.canvas.tabIndex = 0;
    this.canvas.setAttribute("aria-labelledby", `${id}-summary`);
    this.host.replaceChildren(this.canvas);
    this.summary = byId(`${id}-summary`);
    const colors = getComputedStyle(document.documentElement);
    this.gridColor = colors.getPropertyValue("--chart-grid").trim() || "#e1dfd8";
    this.textColor = colors.getPropertyValue("--chart-label").trim() || "#5b594f";
    this.legend = byId(`${id}-legend`);
    this.setSeries(series, scale);
    new ResizeObserver(() => this.draw()).observe(this.host);
    this.canvas.addEventListener("pointermove", event => {
      if (this.points?.length) {
        this.active = this.points.reduce((best, point, index) =>
          Math.abs(point - event.offsetX) < Math.abs(this.points[best] - event.offsetX) ? index : best, 0);
        this.draw();
      }
    });
    this.canvas.addEventListener("pointerleave", () => { this.active = null; this.draw(); });
    this.canvas.addEventListener("blur", () => {
      this.active = null;
      this.describe(this.rows.at(-1));
      this.draw();
    });
    this.canvas.addEventListener("keydown", event => {
      if (this.rows.length && ["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) {
        event.preventDefault();
        const last = this.rows.length - 1;
        const current = this.active ?? last;
        if (event.key === "Home") this.active = 0;
        else if (event.key === "End") this.active = last;
        else this.active = Math.max(0, Math.min(last, current + (event.key === "ArrowLeft" ? -1 : 1)));
        this.describe(this.rows[this.active]);
        this.draw();
      }
    });
  }

  setSeries(series, scale) {
    this.series = series;
    this.scale = scale;
    this.active = null;
    this.legend.replaceChildren(...series.map(({ name, color }) => {
      const item = element("li");
      const line = element("span");
      line.style.backgroundColor = color;
      line.setAttribute("aria-hidden", "true");
      item.append(line, document.createTextNode(name));
      return item;
    }));
  }

  describe(row) {
    this.summary.textContent = row
      ? `第 ${row.iteration} 轮，${this.series.map(entry =>
        `${entry.name} ${finite(entry.value(row)) ? this.scale.format(entry.value(row)) : absent}`).join("，")}`
      : this.empty;
  }

  update(rows) {
    this.rows = rows;
    this.active = this.active != null && this.active < rows.length ? this.active : null;
    this.describe(rows[this.active ?? rows.length - 1]);
    this.draw();
  }

  draw() {
    const width = this.host.clientWidth;
    const height = this.host.clientHeight;
    if (!width || !height) return;
    const dpr = window.devicePixelRatio || 1;
    this.canvas.width = Math.round(width * dpr);
    this.canvas.height = Math.round(height * dpr);
    const ctx = this.canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.font = "11px system-ui";
    ctx.fillStyle = this.textColor;
    if (!this.rows.some(row => this.series.some(entry => finite(entry.value(row))))) {
      ctx.textAlign = "center";
      ctx.fillText(this.empty, width / 2, height / 2);
      this.points = [];
      return;
    }
    const left = 43, right = width - 15, top = 18, bottom = height - 29;
    const first = this.rows[0].iteration;
    const last = this.rows.at(-1).iteration;
    const max = this.scale.max(this.rows);
    const min = this.scale.min?.(this.rows) ?? 0;
    const x = row => last === first ? (left + right) / 2
      : left + (row.iteration - first) * (right - left) / (last - first);
    const y = value => bottom - (value - min) * (bottom - top) / (max - min);
    this.points = this.rows.map(x);
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let step = 0; step <= 4; step++) {
      const value = min + (max - min) * step / 4;
      ctx.strokeStyle = this.gridColor;
      ctx.beginPath();
      ctx.moveTo(left, y(value));
      ctx.lineTo(right, y(value));
      ctx.stroke();
      ctx.fillText(this.scale.tick(value), left - 8, y(value));
    }
    ctx.textAlign = "center";
    const maxTicks = Math.max(2, Math.floor((right - left) / 56));
    const fields = this.discrete ? this.rows.map(row => row.iteration) : null;
    const count = fields?.length ?? (last - first + 1);
    const ticks = Math.min(count, maxTicks);
    const labels = Array.from({ length: ticks }, (_, step) => {
      const index = ticks > 1 ? Math.round(step * (count - 1) / (ticks - 1)) : 0;
      return fields ? fields[index] : first + index;
    });
    labels.forEach(iteration => ctx.fillText(`${iteration}`, x({ iteration }), bottom + 15));
    this.series.forEach(({ color, value }) => {
      ctx.strokeStyle = color;
      ctx.fillStyle = color;
      ctx.lineWidth = 2;
      ctx.lineJoin = "round";
      ctx.beginPath();
      let continuous = false;
      this.rows.forEach(row => {
        const v = value(row);
        if (!finite(v)) { continuous = false; return; }
        if (continuous) ctx.lineTo(x(row), y(v));
        else ctx.moveTo(x(row), y(v));
        continuous = true;
      });
      ctx.stroke();
      if (this.rows.length <= 24) this.rows.forEach(row => {
        if (!finite(value(row))) return;
        ctx.beginPath();
        ctx.arc(x(row), y(value(row)), 2.6, 0, 2 * Math.PI);
        ctx.fill();
      });
    });
    if (this.active != null) this.drawCursor(ctx, width, top, bottom, x, y, this.rows[this.active]);
  }

  drawCursor(ctx, width, top, bottom, x, y, row) {
    ctx.strokeStyle = this.textColor;
    ctx.setLineDash([3, 4]);
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x(row), top);
    ctx.lineTo(x(row), bottom);
    ctx.stroke();
    ctx.setLineDash([]);
    const labels = [`第 ${row.iteration} 轮`];
    this.series.forEach(({ name, color, value }) => {
      const v = value(row);
      if (!finite(v)) return;
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(x(row), y(v), 4, 0, 2 * Math.PI);
      ctx.fill();
      labels.push(`${name}  ${this.scale.format(v)}`);
    });
    const boxWidth = Math.max(...labels.map(label => ctx.measureText(label).width)) + 20;
    const boxX = x(row) + boxWidth + 10 < width ? x(row) + 8 : Math.max(0, x(row) - boxWidth - 8);
    ctx.fillStyle = "#24243b";
    ctx.fillRect(boxX, top, boxWidth, labels.length * 19 + 9);
    ctx.fillStyle = "#fff";
    ctx.textAlign = "left";
    labels.forEach((label, index) => ctx.fillText(label, boxX + 10, top + 14 + index * 19));
  }
}

const throughput = new RoundChart("throughput", [
  { name: "整轮", color: "#4e4c93", value: row => gamesPerHour(row, "iteration_seconds") },
  { name: "学习节点采样", color: "#24745f", value: localGamesPerHour },
], {
  max: rows => Math.max(20000, Math.ceil(Math.max(...rows.flatMap(row => [
    localGamesPerHour(row) || 0, gamesPerHour(row, "iteration_seconds") || 0,
  ])) / 20000) * 20000),
  tick: value => `${decimal.format(value / 10000)}万`,
  format: value => `${number(value)} 局/小时`,
});
const strategy = new RoundChart("strategy", [
  { name: "归一化策略熵", color: "#4e4c93", value: row => row.policy_diagnostics?.all?.policy_normalized_entropy },
  { name: "最高动作概率", color: "#b36b31", value: row => row.policy_diagnostics?.all?.policy_top_probability },
  { name: "近确定性比例", color: "#24745f", value: row => row.policy_diagnostics?.all?.policy_near_deterministic_rate },
], { max: () => 1, tick: value => `${Math.round(value * 100)}%`, format: percent });

const colors = { blue: "#4e4c93", green: "#24745f", amber: "#a16527", red: "#a14149" };
const percentScale = { max: () => 1, tick: value => `${Math.round(value * 100)}%`, format: percent };
const pliesScale = {
  max: rows => Math.max(40, Math.ceil(Math.max(...rows.flatMap(row =>
    [row.mean_game_plies || 0, row.game_diagnostics?.p95_game_plies || 0])) / 40) * 40),
  tick: number, format: value => `${decimal.format(value)} 半回合`,
};
const lengthSeries = [
  { name: "平均局长", color: colors.blue, value: row => row.mean_game_plies },
  { name: "P50", color: colors.green, value: row => row.game_diagnostics?.p50_game_plies },
  { name: "P95", color: colors.amber, value: row => row.game_diagnostics?.p95_game_plies },
];
const trainingLength = [...lengthSeries, {
  name: "P99", color: colors.red, value: row => row.game_diagnostics?.p99_game_plies,
}];
const drawBoundarySeries = [
  { name: "无吃子", color: colors.amber, value: row => ratio(row.game_diagnostics?.draw_at_no_capture_limit, row.games) },
  { name: "重复局面", color: colors.blue, value: row => ratio(row.game_diagnostics?.draw_at_repeated_position, row.games) },
];
const outcomeSeries = [
  { name: "胜率", color: colors.green, value: row => ratio(row.wins, row.games) },
  { name: "和棋率", color: colors.amber, value: row => ratio(row.draws, row.games) },
  { name: "负率", color: colors.red, value: row => ratio(row.losses, row.games) },
];
const gameLength = new RoundChart("game-length", trainingLength, {
  ...pliesScale, max: rows => Math.max(pliesScale.max(rows),
    Math.ceil(Math.max(...rows.map(row => row.game_diagnostics?.p99_game_plies || 0)) / 40) * 40),
});
const drawBoundaries = new RoundChart("draw-boundary", [
  { name: "全部和棋", color: colors.green, value: row => ratio(row.draws, row.games) },
  ...drawBoundarySeries,
], percentScale);
const externalChartOptions = { discrete: true, empty: "暂无可比较的检查点数据" };
const externalResults = new RoundChart("external-results", outcomeSeries, percentScale, externalChartOptions);
const externalLength = new RoundChart("external-length", lengthSeries, pliesScale, externalChartOptions);
const externalDraws = new RoundChart("external-draw", [
  ...drawBoundarySeries,
  { name: "同时触及", color: colors.green, value: row => ratio(row.game_diagnostics?.draw_at_both_boundaries, row.games) },
], {
  ...percentScale,
  max: rows => {
    const maximum = Math.max(...rows.flatMap(row => [
      ratio(row.game_diagnostics?.draw_at_no_capture_limit, row.games) || 0,
      ratio(row.game_diagnostics?.draw_at_repeated_position, row.games) || 0,
    ]));
    return [0.2, 0.4, 0.6, 0.8, 1].find(candidate => candidate >= maximum) ?? 1;
  },
}, {
  discrete: true, empty: "暂无已记录的和棋边界数据",
});

const palette = [colors.blue, colors.green, colors.amber, colors.red, "#2d6687"];
const field = path => {
  const keys = path.split(".");
  return row => keys.reduce((entry, key) => entry?.[key], row);
};
const isAlphaZero = row => row.algorithm === "alphazero" || (row.algorithm == null && row.alphazero != null);
const isPpo = row => row.algorithm === "ppo" || (row.algorithm == null && !isAlphaZero(row));
const algorithmField = (algorithm, path) => {
  const read = field(path);
  return row => algorithm(row) ? read(row) : null;
};
const line = (name, input, index = 0) => ({
  name, value: typeof input === "function" ? input : field(input), color: palette[index % palette.length],
});
const lines = pairs => pairs.map(([name, input], index) => line(name, input, index));
const scaleFor = (series, unit) => {
  const format = {
    pct: percent, sec: seconds, count: number, plies: value => `${decimal.format(value)} 半回合`,
    gib: value => `${fixed(value, 1)} GiB`, score: value => fixed(value, 4),
  }[unit];
  const tick = unit === "pct" ? percent
    : ["count", "plies", "sec"].includes(unit) ? value => decimal.format(value)
      : value => Number(value.toPrecision(3)).toString();
  if (unit === "pct") return { ...percentScale, format, tick: value => `${Math.round(value * 100)}%` };
  const bounds = rows => {
    const values = rows.flatMap(row => series.map(entry => entry.value(row))).filter(finite);
    const bottom = Math.min(0, ...values);
    const top = Math.max(0, ...values);
    const range = top - bottom || 1;
    const power = 10 ** Math.floor(Math.log10(range / 4));
    const step = [1, 2, 2.5, 5, 10].find(value => value * power >= range / 4) * power;
    return [Math.floor(bottom / step) * step, Math.ceil(top / step) * step || step];
  };
  return { min: rows => bounds(rows)[0], max: rows => bounds(rows)[1], format, tick };
};
const measure = (id, label, unit, series, note = "") => ({
  id, label, series, scale: scaleFor(series, unit), note,
});
const metrics = (id, label, unit, pairs, note) => measure(id, label, unit, lines(pairs), note);
const shareOfGames = key => row => ratio(row[key], row.games);
const leadConversion = row => {
  const game = row.game_diagnostics || {};
  return ratio(game.material_lead_wins, game.material_lead_wins + game.material_lead_draws + game.material_lead_losses);
};
const stages = [["开局", "opening"], ["中局", "middle"], ["后期", "late"]];
const policyMetric = (id, label, fieldName, unit = "pct") =>
  metrics(id, label, unit, stages.map(([stage, key]) => [stage, `policy_diagnostics.${key}.${fieldName}`]));
const memoryMiB = (fieldName, index) => row => {
  const values = row[fieldName] || [];
  const mib = index == null ? Math.max(...values.filter(finite)) : values[index];
  return finite(mib) ? mib / 1024 : null;
};
const catalog = {
  game: [
    metrics("wdl", "红胜、和棋、黑胜比例", "pct", [
      ["红胜", shareOfGames("red_wins")], ["和棋", shareOfGames("draws")], ["黑胜", shareOfGames("black_wins")],
    ]),
    measure("length", "平均局长、P50 / P95 / P99", "plies", trainingLength),
    measure("draw-boundaries", "无吃子 / 重复局面和棋", "pct", [
      line("全部和棋", shareOfGames("draws"), 1), ...drawBoundarySeries,
    ], "分母是全部训练对局。两种边界可同时出现。"),
    metrics("conversion", "可见子力领先一车后的胜率", "pct", [["领先转胜", leadConversion]]),
    metrics("league", "对历史快照与搜索对手得分率", "pct", [
      ["历史快照", "league_score"], ["搜索对手", "search_opponent_score"],
    ], "某轮没有与对应对手交手时，曲线保留空缺。"),
    metrics("game-count", "每轮对局数量与对手组成", "count", [
      ["完成对局", "games"], ["当前策略", "self_play_games"],
      ["历史快照", "historical_opponent_games"], ["搜索对手", "search_opponent_games"],
    ]),
    metrics("draw-lead", "和棋终局平均子力差", "score", [["平均子力差（兵）", "mean_draw_lead"]]),
  ],
  timing: [
    metrics("round-time", "整轮、采样、参数更新、存档耗时", "sec", [
      ["整轮", "iteration_seconds"], ["自博弈采样", "sampling_seconds"],
      ["参数更新", "optimizer_seconds"], ["保存检查点", "checkpoint_seconds"],
    ]),
    metrics("rollout-time", "单卡采样阶段耗时", "sec", [
      ["观察编码", "rollout_phase_mean_seconds.observe"], ["网络推理", "rollout_phase_mean_seconds.policy"],
      ["裁判走子", "rollout_phase_mean_seconds.move"], ["局面搜索", "rollout_phase_mean_seconds.search"],
      ["训练目标", "rollout_phase_mean_seconds.targets"],
    ], "各曲线是每轮在各卡上所花时间的均值。"),
    metrics("pack-time", "训练张量准备耗时", "sec", [["最慢卡张量准备", "rollout_pack_seconds"]]),
    metrics("plies-rate", "半回合吞吐", "count", [
      ["整轮半回合/秒", "plies_per_second"], ["采样半回合/秒", "sampling_plies_per_second"],
    ], "采样阶段速率按本轮收集的全部半回合折算，含外部 Actor 对局。"),
  ],
  optimizer: [
    metrics("calibration", "赛果校准误差与高置信误判", "pct", [
      ["校准误差（ECE）", "rules_wdl_diagnostics.true_wdl_ece"],
      ["高置信误判率", "rules_wdl_diagnostics.true_wdl_confident_wrong_rate"],
    ]),
    metrics("wdl-loss", "真实赛果 Brier / NLL", "score", [
      ["Brier", "rules_wdl_diagnostics.true_wdl_brier"], ["NLL", "rules_wdl_diagnostics.true_wdl_nll"],
    ]),
    metrics("kl", "PPO KL 与目标 KL", "score", [
      ["PPO KL", algorithmField(isPpo, "kl")], ["目标 KL", algorithmField(isPpo, "optimizer_settings.target_kl")],
    ]),
    metrics("clips", "梯度裁剪率与 PPO 样本裁剪比", "pct", [
      ["梯度裁剪率", "grad_clipped_fraction"], ["PPO 样本裁剪比", algorithmField(isPpo, "clip_fraction")],
    ]),
    metrics("coverage", "训练样本使用率", "pct", [["实际使用比例", "optimizer_sample_fraction"]]),
    metrics("samples", "采样决策与样本使用次数", "count", [
      ["学习方决策", "learner_decisions"], ["优化使用次数", "optimizer_samples"],
    ]),
    metrics("grad-norm", "梯度范数与峰值", "score", [["梯度范数", "grad_norm"], ["梯度范数峰值", "grad_norm_max"]]),
    metrics("optimizer-batch", "实际优化批量", "count", [
      ["最小全局批量", "min_optimizer_batch"], ["梯度峰值时的全局批量", "peak_grad_batch"],
      ["名义上限", "optimizer_settings.nominal_global_batch"],
    ]),
    metrics("value-gap", "PPO 训练效用与赛果估值差", "score", [
      ["平均绝对差", algorithmField(isPpo, "rules_wdl_diagnostics.shaped_true_value_mean_abs_gap")],
      ["平均有符号差", algorithmField(isPpo, "rules_wdl_diagnostics.shaped_true_value_mean_gap")],
    ]),
    metrics("losses", "PPO 策略与价值损失", "score", [
      ["策略损失", algorithmField(isPpo, "policy_loss")], ["训练效用损失", algorithmField(isPpo, "value_loss")],
      ["真实赛果损失", algorithmField(isPpo, "outcome_loss")],
    ]),
    metrics("az-losses", "AlphaZero 策略、赛果与动作 Q 损失", "score", [
      ["策略交叉熵", algorithmField(isAlphaZero, "policy_loss")],
      ["真实赛果交叉熵", algorithmField(isAlphaZero, "outcome_loss")],
      ["动作 Q 损失", algorithmField(isAlphaZero, "action_q_loss")],
    ]),
    metrics("az-target-kl", "搜索目标与网络策略 KL", "score", [
      ["KL（搜索目标到网络策略）", "az_target_kl"],
    ], "按同一优化批次和样本权重计算。"),
    metrics("critic-aux-losses", "Critic 辅助损失", "score", [
      ["战术 BCE", "critic_tactical_loss"], ["短期子力 Smooth L1", "critic_material_loss"],
    ]),
    metrics("critic-tactical-rates", "战术辅助标签的实际发生率", "pct", [
      ["当前走法立即获胜", row => row.critic_tactical_positive_rates?.[0]],
      ["对手下一着立即获胜", row => row.critic_tactical_positive_rates?.[1]],
      ["五个半回合内丢已亮大子", row => row.critic_tactical_positive_rates?.[2]],
    ]),
    metrics("critic-aux-labels", "Critic 辅助标签量", "count", [
      ["战术标签数", "critic_tactical_labels"], ["短期子力标签数", "critic_material_labels"],
    ]),
    metrics("value-explained", "训练价值解释方差", "score", [["解释方差", "value_explained_variance"]]),
  ],
  policy: [
    policyMetric("stage-entropy", "分阶段归一化熵", "policy_normalized_entropy"),
    policyMetric("stage-top", "分阶段最高动作概率", "policy_top_probability"),
    policyMetric("stage-near", "分阶段近确定动作占比", "policy_near_deterministic_rate"),
    policyMetric("stage-low", "分阶段低熵占比", "policy_low_entropy_rate"),
    policyMetric("stage-forced", "分阶段唯一合法动作比例", "policy_forced_fraction"),
    policyMetric("stage-legal", "分阶段平均合法动作数", "policy_mean_legal_moves", "count"),
  ],
  search: [
    metrics("az-simulations", "平均单根模拟数与配置预算", "count", [
      ["平均模拟数", row => row.alphazero?.searched_decisions > 0 ? row.alphazero.simulations_per_root : null],
      ["基础预算", "alphazero.base_simulations"], ["最大预算", "alphazero.max_simulations"],
    ], "平均数以实际执行搜索的根节点为分母。"),
    metrics("az-roots", "已搜索、战术证明与唯一合法着", "count", [
      ["已搜索", "alphazero.searched_decisions"], ["战术证明", "alphazero.proved_decisions"],
      ["唯一合法着", "alphazero.forced_decisions"],
    ], "每个根节点计入其中一类。"),
    metrics("az-inference", "搜索网络评估与缓存命中", "count", [
      ["网络评估局面", "alphazero.network_positions"], ["缓存命中", "alphazero.cache_hits"],
    ]),
    metrics("az-actor", "接收的外部 Actor 对局与分片", "count", [
      ["对局", "external_actor_games"], ["分片", "external_actor_shards"],
    ], "只统计该轮接收的分片。"),
    metrics("az-reanalysis", "重分析替换与历史策略样本", "count", [
      ["已替换搜索目标", "alphazero.reanalyzed"], ["历史策略样本", "alphazero.historical_policy"],
    ]),
    metrics("az-candidate-coverage", "Gumbel 候选覆盖率与访问分配", "pct", [
      ["合法着覆盖率", "alphazero.paired_layout_quality.legal_candidate_coverage"],
      ["最高访问占比", "alphazero.mean_top_visit_share"],
    ], "访问占比受逐轮淘汰和预算分配影响。"),
    metrics("az-paired-worlds", "Gumbel 候选数与共享暗子布局", "count", [
      ["候选数", "alphazero.paired_layout_quality.mean_candidates"],
      ["首轮共享布局", "alphazero.paired_layout_quality.mean_initial_paired_worlds"],
      ["决赛累计共享布局", "alphazero.paired_layout_quality.mean_finalist_paired_worlds"],
    ]),
    metrics("az-paired-delta", "决赛候选在共享布局上的 Q 差", "score", [
      ["选中着与另一决赛着的平均 Q 差", "alphazero.paired_layout_quality.mean_winner_paired_delta"],
      ["局内 Q 差的平均标准差", "alphazero.paired_layout_quality.mean_winner_paired_delta_std"],
    ]),
    metrics("az-cutoff-reversal", "淘汰线两半样本排序反转率", "pct", [
      ["排序反转率", "alphazero.paired_layout_quality.cutoff_split_reversal_rate"],
    ], "衡量共享布局上的排序稳定性。"),
  ],
  hardware: [
    metrics("memory", "单卡最大显存峰值", "gib", [
      ["已分配峰值", memoryMiB("accelerator_peak_allocated_mib_by_rank")],
      ["保留峰值", memoryMiB("accelerator_peak_reserved_mib_by_rank")],
    ], "来自每轮训练日志，设备区的温度和 AICore 是实时采样。"),
    ...Array.from({ length: 8 }, (_, index) => metrics(`npu-${index}`, `NPU ${index} 显存峰值`, "gib", [
      ["已分配峰值", memoryMiB("accelerator_peak_allocated_mib_by_rank", index)],
      ["保留峰值", memoryMiB("accelerator_peak_reserved_mib_by_rank", index)],
    ])),
  ],
};
const firstMetric = catalog.game[0];
const metricChart = new RoundChart("metric-trend", firstMetric.series, firstMetric.scale, {
  empty: "所选范围暂无该指标的记录",
});
let activeMetric = firstMetric.id;

let envelope = null;
let displayedUpdate;
let disconnected = false;
let request = null;
let statusTag = null;
let uiRevision = null;

function historyRows() {
  const scope = byId("history-window").value;
  const rows = envelope?.data?.history || [];
  return scope === "all" ? rows : rows.slice(-Number(scope));
}

function renderTrends() {
  const rows = historyRows();
  throughput.update(rows);
  strategy.update(rows);
  gameLength.update(rows);
  drawBoundaries.update(rows);
  renderMetric();
}

function renderMetric(preferred = byId("metric-picker").value) {
  const category = byId("metric-category").value;
  const options = catalog[category] || catalog.game;
  const picker = byId("metric-picker");
  const choice = options.find(item => item.id === preferred) || options[0];
  if (picker.options[0]?.value !== options[0].id) {
    picker.replaceChildren(...options.map(item => new Option(item.label, item.id)));
  }
  picker.disabled = false;
  picker.value = choice.id;
  if (choice.id !== activeMetric) {
    metricChart.setSeries(choice.series, choice.scale);
    activeMetric = choice.id;
  }
  put("metric-note", choice.note);
  metricChart.update(historyRows());
}

function openMetric(id) {
  const category = Object.keys(catalog).find(key => catalog[key].some(item => item.id === id));
  if (!category) return;
  byId("metric-category").value = category;
  renderMetric(id);
  byId("metric-picker").focus();
}

function renderRoundDetails() {
  const rows = envelope?.data?.history || [];
  const picker = byId("round-picker");
  const selection = picker.value;
  if (picker.options.length !== rows.length + 1 || picker.options[1]?.value !== String(rows.at(-1)?.iteration)) {
    picker.replaceChildren(new Option("最新已完成轮次", "latest"),
      ...rows.slice().reverse().map(row => new Option(`第 ${row.iteration} 轮`, String(row.iteration))));
    picker.value = rows.some(row => String(row.iteration) === selection) ? selection : "latest";
  }
  const latest = rows.at(-1);
  const row = rows.find(entry => String(entry.iteration) === picker.value) || latest;
  put("round-title", row ? `第 ${row.iteration} 轮详情` : "轮次详情");
  renderTraining(row || envelope?.data?.health?.metrics || {});
}

function renderConnection() {
  const data = envelope?.data;
  const health = data?.health;
  const interval = envelope?.refresh_interval;
  const old = interval && envelope.updated_at && Date.now() / 1000 - envelope.updated_at > interval + 20;
  const connection = disconnected ? "local_connection" : envelope?.error || (old ? "stale_connection" : null);
  const [text, state] = connection
    ? (envelope?.data ? ["数据暂未刷新", "stale"] : ["连接失败", "error"])
    : statuses[health?.health] || ["正在连接", "idle"];
  put("status-pill", text);
  byId("status-pill").dataset.state = state;
  put("status-time", envelope?.updated_at ? `最近连接 ${timestamp(envelope.updated_at)}` : "等待数据");
  const notes = [connection ? warnings[connection] : interval ? `每 ${interval} 秒采集 · UTC+8` : "连接数据源"];
  const job = data?.inspire_job;
  if (job?.status) {
    notes.push(`Inspire 作业 ${job.status}${finite(job.gpus) ? `，${number(job.gpus)} 卡` : ""}`);
  }
  const actors = data?.actor_pool;
  if (finite(actors?.running_gpus)) {
    const limit = finite(actors.max_gpus) ? `，上限 ${number(actors.max_gpus)} 卡` : "";
    const sampled = finite(actors.sampled_at) ? `（${timestamp(actors.sampled_at)}）` : "";
    notes.push(`外部 Actor 运行 ${number(actors.running_gpus)} 卡${limit}${sampled}`);
  }
  put("status-note", notes.join(" · "));
  const found = [...(connection ? [connection] : []), ...(health?.warnings || [])];
  byId("warning-list").replaceChildren(...(found.length
    ? found.map(code => element("li", warnings[code] || code))
    : [element("li", health ? "当前无告警" : "等待健康检查结果", "quiet")]));
}

function renderTraining(row) {
  const game = row.game_diagnostics || {};
  const value = row.rules_wdl_diagnostics || {};
  const phase = row.rollout_phase_mean_seconds || {};
  const az = row.alphazero || {};
  const rootSelection = { gumbel: "Gumbel", puct: "PUCT" }[az.root_selection];
  const actorCounts = [row.external_actor_games, row.external_actor_shards];
  const count = [row.red_wins, row.draws, row.black_wins];
  ["red", "draw", "black"].forEach((side, index) => {
    const share = ratio(count[index], row.games);
    byId(`wdl-${side}-bar`).style.width = `${(share || 0) * 100}%`;
    put(`wdl-${side}`, finite(share) ? `${number(count[index])} · ${percent(share)}` : "—");
  });
  const resultText = count.every(finite) ? `红胜 ${number(count[0])}，和棋 ${number(count[1])}，黑胜 ${number(count[2])}` : "暂无赛果";
  byId("wdl-chart").setAttribute("aria-label", resultText);
  const lead = [game.material_lead_wins, game.material_lead_draws, game.material_lead_losses];
  details("game-details", [
    ["完成对局", number(row.games), "game-count"],
    ["平均局长", finite(row.mean_game_plies) ? `${fixed(row.mean_game_plies, 0)} 半回合` : "—", "length"],
    ["局长 P50 / P95 / P99", [game.p50_game_plies, game.p95_game_plies, game.p99_game_plies].map(number).join(" / "), "length"],
    ["可见子力领先一车后胜率", percent(ratio(lead[0], lead.reduce((a, b) => a + b, 0))), "conversion"],
    ["无吃子 / 重复局面和棋", [game.draw_at_no_capture_limit, game.draw_at_repeated_position].map(number).join(" / "), "draw-boundaries"],
    ["对历史快照得分率", percent(row.league_score), "league"],
    ["对搜索对手得分率", percent(row.search_opponent_score), "league"],
    ...(isAlphaZero(row) && actorCounts.some(finite)
      ? [["接收的外部 Actor 对局 / 分片", actorCounts.map(number).join(" / "), "az-actor"]] : []),
  ]);
  details("rollout-details", [
    ["自博弈采样", seconds(row.sampling_seconds), "round-time"],
    ["参数更新", seconds(row.optimizer_seconds), "round-time"],
    ["保存检查点", seconds(row.checkpoint_seconds), "round-time"],
    ["单卡平均 · 网络推理", seconds(phase.policy), "rollout-time"],
    ["单卡平均 · 裁判走子", seconds(phase.move), "rollout-time"],
    ["单卡平均 · 搜索", seconds(phase.search), "rollout-time"],
  ]);
  details("training-details", [
    ["赛果校准误差（ECE）", percent(value.true_wdl_ece), "calibration"],
    ["高置信误判率", percent(value.true_wdl_confident_wrong_rate), "calibration"],
    ["赛果 Brier / NLL", `${fixed(value.true_wdl_brier, 3)} / ${fixed(value.true_wdl_nll, 3)}`, "wdl-loss"],
    ["训练样本使用率", percent(row.optimizer_sample_fraction), "coverage"],
    ["梯度裁剪触发率", percent(row.grad_clipped_fraction), "clips"],
    ...(isPpo(row) && finite(row.iteration) ? [
      ["PPO KL", fixed(row.kl, 4), "kl"],
      ["PPO 样本裁剪比", percent(row.clip_fraction), "clips"],
      ["训练效用与赛果估值差", fixed(value.shaped_true_value_mean_abs_gap, 3), "value-gap"],
    ] : []),
    ...(isAlphaZero(row) ? [
      ["训练算法", rootSelection ? `AlphaZero · ${rootSelection}` : "AlphaZero"],
      ["平均单根模拟数", az.searched_decisions > 0 ? fixed(az.simulations_per_root, 1) : "—", "az-simulations"],
      ["已搜索 / 战术证明 / 唯一合法着",
        [az.searched_decisions, az.proved_decisions, az.forced_decisions].map(number).join(" / "), "az-roots"],
      ["网络评估局面 / 缓存命中", [az.network_positions, az.cache_hits].map(number).join(" / "), "az-inference"],
      ["动作 Q 损失 / 监督行数", `${fixed(row.action_q_loss, 4)} / ${number(row.action_q_rows)}`, "az-losses"],
      ["重分析替换 / 历史策略样本", [az.reanalyzed, az.historical_policy].map(number).join(" / "), "az-reanalysis"],
    ] : []),
  ]);
  table("policy-rows", stages.flatMap(([label, key]) => {
    const stat = row.policy_diagnostics?.[key];
    return stat ? [[label, ...["policy_normalized_entropy", "policy_top_probability",
      "policy_near_deterministic_rate", "policy_low_entropy_rate"].map(name => percent(stat[name]))]] : [];
  }), 5, "首轮结束后显示分阶段数据");
}

function renderDevices(data, row) {
  const peaks = row.accelerator_peak_allocated_mib_by_rank || [];
  const reserved = row.accelerator_peak_reserved_mib_by_rank || [];
  const live = data.devices || [];
  const byCard = new Map(live.map(device => [device.index, device]));
  peaks.forEach((_, index) => {
    if (!byCard.has(index)) byCard.set(index, { index });
  });
  table("device-rows", Array.from(byCard.values()).sort((a, b) => a.index - b.index).map(device => [
    `NPU ${device.index}` + (device.health && device.health !== "OK" ? ` · ${device.health}` : ""),
    finite(device.utilization_percent) ? `${number(device.utilization_percent)}%` : "—",
    finite(device.hbm_used_mib) ? `${gib(device.hbm_used_mib)} / ${gib(device.hbm_total_mib)}` : "—",
    finite(device.temperature_c) ? `${number(device.temperature_c)}°C` : "—",
    finite(peaks[device.index]) ? `${gib(peaks[device.index])} / ${gib(reserved[device.index])}` : "—",
  ]), 5, "暂无设备遥测");
  put("device-time", live.length ? `硬件采样 ${timestamp(data.device_sampled_at)}` : "暂无实时硬件采样");
}

function engineName(report) {
  return report.players.b?.split(/[\\/]/).at(-1)?.replace(/\.example\.json$/, "")
    || report.path.split("/").at(-1).replace(/\.json$/, "");
}

function evaluationProtocol(report) {
  const mode = report.players.a?.split(":")[0];
  const settings = ["pairs", "seed", "movetime_ms", "grace_ms", "max_plies", "device"];
  if (mode === "search") settings.push("candidates", "worlds", "depth");
  return JSON.stringify([mode, ...settings.map(key => report.settings[key])]);
}

function histogramQuantile(histogram, count, q) {
  const position = (count - 1) * q;
  const lower = Math.floor(position);
  let lo;
  let visited = 0;
  for (const [plies, frequency] of histogram) {
    visited += frequency;
    if (lo === undefined && visited > lower) lo = plies;
    if (visited > Math.ceil(position)) return lo + (plies - lo) * (position - lower);
  }
  return null;
}

function drawCount(summary, key) {
  const diagnostics = summary.game_diagnostics;
  return diagnostics?.draws_with_known_terminal_board === summary.wdl_a.draws ? diagnostics[key] : null;
}

function combineEvaluations(iteration, reports) {
  const sum = values => values.every(finite) ? values.reduce((total, value) => total + value, 0) : null;
  const games = sum(reports.map(report => report.summary.completed_games));
  const counts = key => sum(reports.map(report => report.summary.wdl_a[key]));
  const drawsAt = key => sum(reports.map(report => drawCount(report.summary, key)));
  const diagnostics = reports.map(report => report.summary.game_diagnostics || {});
  const diagnostic = key => sum(diagnostics.map(entry => entry[key]));
  const histogram = diagnostics.flatMap(entry => entry.game_plies_histogram || []).sort((a, b) => a[0] - b[0]);
  const plies = diagnostic("plies_known_games") === games ? sum(diagnostics.map(entry =>
    entry.plies_known_games > 0 ? entry.mean_game_plies * entry.plies_known_games : 0)) : null;
  const fullHistogram = games > 0 && histogram.reduce((total, [, frequency]) => total + frequency, 0) === games;
  return {
    iteration, games, wins: counts("wins"), draws: counts("draws"), losses: counts("losses"),
    mean_game_plies: ratio(plies, games),
    game_diagnostics: {
      p50_game_plies: fullHistogram ? histogramQuantile(histogram, games, 0.5) : null,
      p95_game_plies: fullHistogram ? histogramQuantile(histogram, games, 0.95) : null,
      draw_at_no_capture_limit: drawsAt("draw_at_no_capture_limit"),
      draw_at_repeated_position: drawsAt("draw_at_repeated_position"),
      draw_at_both_boundaries: drawsAt("draw_at_both_boundaries"),
    },
  };
}

function renderOpponents() {
  const legacyIteration = envelope?.evaluation_iteration;
  const reports = (envelope?.data?.evaluations || []).map(report => ({
    ...report, iteration: report.checkpoint_iteration ?? legacyIteration, engine: engineName(report),
  }));
  const engines = [...new Set(reports.map(report => report.engine))].sort();
  const filter = byId("opponent-engine");
  const selected = filter.value || "all";
  if (JSON.stringify([...filter.options].map(option => option.value)) !== JSON.stringify(["all", ...engines])) {
    filter.replaceChildren(new Option("全部引擎", "all"), ...engines.map(engine => new Option(engine, engine)));
  }
  filter.value = engines.includes(selected) ? selected : "all";
  const visibleReports = reports.filter(report => filter.value === "all" || report.engine === filter.value);
  const complete = visibleReports.filter(({ iteration, summary }) =>
    finite(iteration) && summary.scheduled_pairs > 0 && summary.completed_pairs === summary.scheduled_pairs);
  const reference = complete[0];
  const cohort = reference ? complete.filter(report => evaluationProtocol(report) === evaluationProtocol(reference)) : [];
  const byIteration = new Map();
  for (const report of cohort) {
    if (!byIteration.has(report.iteration)) byIteration.set(report.iteration, new Map());
    const byEngine = byIteration.get(report.iteration);
    if (!byEngine.has(report.engine)) byEngine.set(report.engine, report);
  }
  const compared = new Set(cohort.map(report => report.engine));
  const points = [...byIteration].sort(([a], [b]) => a - b)
    .filter(([, byEngine]) => byEngine.size === compared.size)
    .map(([iteration, byEngine]) => combineEvaluations(iteration, [...byEngine.values()]));
  externalResults.update(points);
  externalLength.update(points);
  externalDraws.update(points);
  put("external-sample-note", reference
    ? `图中 ${compared.size} 个引擎 · 每个 ${number(reference.settings.pairs)} 对换先 · 每步 ${number(reference.settings.movetime_ms)} ms · ${points.length} 个可比较检查点`
    : "等待完成同一评测设置下的配对对局");

  const distinctReports = new Map();
  // Prefer a completed report for the same checkpoint and engine. An incomplete rerun
  // remains visible only while there is no completed report for that slot.
  const completedOrder = [...complete, ...visibleReports];
  for (const report of completedOrder) {
    const key = JSON.stringify([report.iteration ?? report.path, report.engine]);
    if (!distinctReports.has(key)) distinctReports.set(key, report);
  }
  const displayed = [...distinctReports.values()].sort((a, b) =>
    (b.iteration ?? -1) - (a.iteration ?? -1) || a.engine.localeCompare(b.engine));
  const reportIterations = [...new Set(displayed.map(report => report.iteration).filter(finite))];
  put("external-report-note", reportIterations.length
    ? `已评测检查点：第 ${reportIterations.join("、")} 轮 · ${displayed.length} 份引擎结果` : "");
  table("opponent-rows", displayed.map(report => {
    const summary = report.summary;
    const wdl = summary.wdl_a || {};
    const diagnostic = summary.game_diagnostics || {};
    const faults = Object.values(summary.technical_by_player || {}).flatMap(Object.values)
      .filter(finite).reduce((sum, count) => sum + count, 0);
    const replay = element("a", report.engine, "replay-link");
    replay.href = `/replay?${new URLSearchParams({ report: report.path })}`;
    replay.setAttribute("aria-label", `查看第 ${report.iteration ?? "未知"} 轮对阵 ${report.engine} 的棋谱`);
    return [
      finite(report.iteration) ? `第 ${report.iteration} 轮` : "未知", replay,
      number(summary.completed_games), [wdl.wins, wdl.draws, wdl.losses].map(number).join(" / "),
      percent(summary.score_a_complete_pairs), fixed(diagnostic.mean_game_plies, 1),
      number(drawCount(summary, "draw_at_no_capture_limit")),
      number(drawCount(summary, "draw_at_repeated_position")), number(faults),
    ];
  }), 9, "暂无已完成的公开引擎评测", true);
}

function renderSnapshot() {
  const data = envelope.data || {};
  const health = data.health || {};
  const row = data.history?.at(-1) || health.metrics || {};
  const iteration = health.latest_iteration;
  const target = health.target_iterations;
  const progress = byId("progress-bar");
  progress.max = target || 1;
  progress.value = target ? (iteration || 0) : 0;
  put("run-label", `${envelope.source} / ${envelope.run}`);
  put("kpi-round", number(iteration));
  put("kpi-round-note", target ? `目标 ${number(target)} 轮` : "目标轮数未知");
  put("kpi-games-hour", number(gamesPerHour(row, "iteration_seconds")));
  const sampling = localGamesPerHour(row);
  put("kpi-throughput-note", finite(sampling) ? `学习节点采样 ${number(sampling)} 局/小时` : "按整轮耗时折算");
  put("kpi-draws", percent(ratio(row.draws, row.games)));
  const peak = Math.max(...(row.accelerator_peak_allocated_mib_by_rank || []).filter(finite));
  put("kpi-memory", gib(peak));
  const metricsTime = finite(health.metrics_age_seconds) ? envelope.updated_at - health.metrics_age_seconds : null;
  put("latest-round-time", `轮次写入 ${timestamp(metricsTime)}`);
  renderTrends();
  renderRoundDetails();
  renderDevices(data, row);
  renderOpponents();
}

async function refresh(path = "/api/status", method = "GET") {
  if (request) {
    if (method === "GET") return request;
    await request;
  }
  request = (async () => {
    try {
      const headers = method === "GET" && statusTag ? { "If-None-Match": statusTag } : {};
      const response = await fetch(path, { method, headers, signal: AbortSignal.timeout(6000) });
      if (response.status === 304) {
        disconnected = false;
        renderConnection();
        return;
      }
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      envelope = await response.json();
      if (envelope.ui_revision && uiRevision && envelope.ui_revision !== uiRevision) {
        window.location.reload();
        return;
      }
      uiRevision = envelope.ui_revision ?? uiRevision;
      if (method === "GET") statusTag = response.headers.get("ETag");
      disconnected = false;
      if (envelope.updated_at !== displayedUpdate) {
        renderSnapshot();
        displayedUpdate = envelope.updated_at;
      }
    } catch (error) {
      disconnected = true;
      console.warn(error);
    }
    renderConnection();
  })();
  try { await request; } finally { request = null; }
}

byId("history-window").addEventListener("change", renderTrends);
byId("metric-category").append(new Option("搜索与 Actor", "search"));
byId("metric-category").addEventListener("change", () => renderMetric());
byId("metric-picker").addEventListener("change", () => renderMetric());
byId("round-picker").addEventListener("change", renderRoundDetails);
byId("opponent-engine").addEventListener("change", renderOpponents);
byId("refresh-button").addEventListener("click", async event => {
  const button = event.currentTarget;
  button.disabled = true;
  try {
    const previous = envelope?.updated_at;
    await refresh("/api/refresh", "POST");
    const deadline = Date.now() + 26000;
    while (Date.now() < deadline && envelope?.updated_at === previous && !disconnected) {
      await new Promise(resolve => setTimeout(resolve, 1500));
      await refresh();
    }
  } finally {
    button.disabled = false;
  }
});
refresh();
setInterval(() => { if (!document.hidden && !request) refresh(); }, 3000);
document.addEventListener("visibilitychange", () => { if (!document.hidden && !request) refresh(); });
