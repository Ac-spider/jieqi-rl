# 揭棋强化学习

项目用规则裁判产生自博弈数据，训练 **101,722,630 参数**的策略—价值 Transformer。PPO 只对当前策略亲自采样的动作更新。训练效用可以叠加两种子力信号，见[奖励设计](#奖励设计)。独立的真实赛果头只学棋规判定的胜和负，用于正式搜索和联赛搜索对手。外部揭棋引擎是独立评测对手。

## 本地运行

需要 Python 3.11+、PyTorch、Git 和一个支持 C++20 的编译器。在项目根目录执行：

```text
python -m pip install -e ".[test]"
python scripts/bootstrap_referee.py
python -m pytest -q
```

构建脚本依次寻找 `g++`、`clang++`。机器上都没有时，先执行 `python -m pip install ziglang`，脚本会改用 pip 装好的 Zig 工具链，Windows 上不必另装 MinGW。也可以用 `--cxx` 或环境变量 `CXX` 指定编译命令，例如 `--cxx "zig c++"`。

裁判复用固定版本的 [jqe](https://github.com/devinokeefe/jieqi)，启动脚本只构建规则库。默认构建目录是 `.deps/`，Windows 和 Linux 可共享同一源码检出。选择的是 jqe 所实现的规则，包括吃暗子身份仅吃子方可见、将死或困毙判负、重复局面按长将长捉规则裁决，以及连续 80 个半回合未吃子判和。 [规则来源](https://github.com/devinokeefe/jieqi/blob/331a6e612a038c4a04cf980f7b9482910fd50078/RULES.md)

用缩小版网络验证采样、更新和存档：

```text
python -m jieqi_rl.train --out runs/smoke --smoke-model --iterations 1 --games-per-rank 2 --batch 64 --epochs 1 --snapshot-every 1
python -m jieqi_rl.evaluation --a direct:runs/smoke/last.pt --b random --pairs 2 --movetime-ms 1000
```

## 模型与联赛

- 棋盘 90 个格子 token、一个全局 token、八个历史 token。历史编码器读最近 64 个半回合，主干 14 层、宽度 768、12 个注意力头。策略头给起终点对打分并屏蔽非法走法。两个价值头共用主干，分别预测 PPO 使用的训练效用分布和棋规判定的胜和负分布。
- 局面和历史按观察者投影。裁判保留真实暗子和随机种子。搜索只从观测约束下的候选布局不放回采样，同一根局面的候选着法共享采样布局，模拟中的双方按各自观测走子。首版采样未纳入对手历史行为的似然。搜索深度以试走候选之后的半回合数计，默认 `1`，使非终局叶节点回到根玩家走棋。
- 搜索对每个根局面只重放一次公开历史，其余采样布局在它上面直接重发暗子身份，不再逐个重放。
- 每轮按局冻结对手，汇集完整对局，再用同一玩家连续决策计算 GAE，进行 PPO 更新。每个观察在采样时编码一次，完整轮次的训练张量一次组装和传到设备，更新时在设备上按索引抽取小批次。
- 采样和 PPO 直接在合法动作上归一化。联赛搜索只传回合法着法的分数，叶节点只计算真实赛果价值。DDP 按各进程真实样本数加权，并把每步损失、KL 与梯度检查汇总到同一次额外通信。
- `--active-games-per-rank` 指定同时行棋的局数。每局结束后从本轮预先分配的棋局补位，直到用完 `--games-per-rank` 的配额。本轮所有棋局都走到终局，再一起更新策略。
- 快照池定期加入最近权重，每个进程每轮最多载入一个近期与一个旧快照。每局从当前策略、这两个历史快照及近期快照的搜索模式中抽选对手。`--prioritized` 根据实战得分提高较难击败的历史策略的抽样权重。对每个快照的战绩每轮乘 0.9 衰减，权重跟随学习方当前的强弱，不被很早以前的对局拖住。

## 奖励设计

对局只有终局才分胜负。随机走子时一半以上的对局是和棋（700 局里 54%），大多是连续 80 个半回合没吃子，平均一局约 340 个半回合。只用胜、和、负，一半以上的对局对价值头是同一个标签，信用还要回传很远。AlphaZero 同样只用胜、和、负，但它的策略目标来自搜索，和棋再多也有东西可学。这里是 PPO，没有这一层，所以加了两个子力信号。子力按车 9、炮 4.5、马 4、士象 2、兵 1 计。

- **和棋分级** `--draw-margin κ`。和棋按终局真实子力差折算，领先或落后 `|s|` 分时（10 分封顶），训练效用目标将 `κ·|s|/10` 分给胜或负，其余分给和。随机对弈的和棋里，78% 的终局子力差不小于 2 分，22% 不小于一个车。实际胜负仍用原标签。当 `κ < 1` 且 `-1 < d < 1` 时，每种和棋的效用都严格介于负和胜之间。只有和棋效用 `d = 0` 时，一般仍为零和。搜索价值头的和棋标签始终由实际规则判定，`--outcome-weight` 控制这一头的训练权重。
- **子力塑形** `--shaping β`。子力势 `Φ` 是走子方按可见信息估计的子力领先。明子按面值，暗子按该方未露面身份的平均值，再除以单方满子力 48。优势估计在价值基线上加 `β·Φ`，等价于同一玩家相邻两次决策之间发放 `β·(Φ(后) − Φ(前))` 的奖励，终局势为 0。整局额外奖励合计 `−β·Φ(首个观察)`，只由这名玩家第一次走子前的观察决定。完整回报的期望目标因此保持一致。`λ = 1` 时，GAE 是终局效用减去含势的基线。`λ < 1` 时，中间子力变化会影响优势估计与策略更新。
- **退火** `--material-iterations N`。`κ` 和 `β` 都从第 1 轮线性降到第 `N + 1` 轮的 0，之后就是纯终局训练。`N = 0` 表示不衰减。
- **和棋效用** `--draw-reward d`，默认 `0`。标量价值是 `P(胜) − P(负) + d·P(和)`。把 `d` 设成小的负数（例如 `-0.05`），双方都会略微回避和棋。价值头的训练目标不受影响。

只用终局胜、和、负训练时，使用 `--shaping 0 --draw-margin 0 --draw-reward 0`。联赛战绩、日志里的胜和负和评测始终按真实规则计。

### 小规模对照

缩小版网络（宽 32、2 层）在单张 RTX 4060 上训练 40 轮，每轮 32 局，前 30 轮退火，每种设置两个随机种子。训练完用 `sample:` 选手按真实规则打 50 对换先布局（100 局），表中是前者的得分率和按布局对自助法得到的 95% 区间。

```text
python scripts/reward_ablation.py --out runs/ablation --device cuda --arms plain shaped both
```

复现时使用新目录。脚本只复用同一实验设置下生成的检查点和完整对局报告。

| 对局 | 种子 1 | 种子 2 |
|---|---|---|
| 只塑形 对 只用胜和负 | 0.730 [0.680, 0.780] | 0.600 [0.545, 0.660] |
| 塑形加和棋分级 对 只用胜和负 | 0.695 [0.640, 0.750] | 0.635 [0.590, 0.680] |
| 塑形加和棋分级 对 只塑形 | 0.520 [0.460, 0.580] | 0.535 [0.475, 0.595] |
| 只用胜和负 对 随机走子 | 0.815 | 0.820 |
| 只塑形 对 随机走子 | 0.865 | 0.740 |
| 塑形加和棋分级 对 随机走子 | 0.810 | 0.805 |

能确定的是：带子力信号的两种设置在互相对局里都明显胜过只用胜和负的设置。不能确定的是：和棋分级在塑形之上有没有额外收益，两个种子的区间都跨过 0.5；对随机走子，三种设置也分不出高下。训练过程中的差别更清楚一些：价值头的解释方差在第 11–20 轮分别是 −0.34（只用胜和负）、−0.18（只塑形）、+0.11（加和棋分级），最后 10 轮的平均局长是 240、172、173 个半回合。

这个实验也暴露了和棋多的真正原因。加了子力信号的模型学会了吃子，但不会把优势变成将死：和棋终局的平均子力差从 5–6 分涨到 7–9 分，接近一个车，分出胜负的对局却一直只占三到四成。奖励设计解决的是"和棋对局里学不到东西"，解决不了"占优却赢不下来"，后者要靠更长的训练，或者像 AlphaZero 那样让搜索提供策略目标。这是很小的模型和很短的训练，只说明早期的学习速度，完整模型上的效果需要在昇腾上实测。

## 训练日志

每轮在终端输出一行 JSON，同时追加到运行目录的 `metrics.jsonl`。除损失、熵和 KL 外，比较有用的几项：

| 字段 | 含义 |
|---|---|
| `red_wins` `draws` `black_wins` `mean_game_plies` | 本轮对局结果和平均长度 |
| `mean_draw_lead` | 和棋终局的平均子力差（分）。越大说明和棋里一边倒的越多 |
| `league_score` | 学习方对历史快照（不含搜索对手）的得分率，没有这类对局时为空 |
| `value_explained_variance` | 价值头在走子当时解释了多少终局方差。小于等于 0 说明价值头还不如常数 |
| `clip_fraction` `grad_norm` | 被 PPO 裁剪的样本比例、裁剪前的梯度范数 |
| `shaping` `draw_margin` | 本轮的塑形权重 `β` 和和棋分级权重 `κ` |
| `sampling_seconds` `iteration_seconds` | 采样耗时和整轮耗时 |
| `rollout_phase_mean_seconds` `rollout_pack_seconds` | 每卡平均观察、策略、搜索、裁判和标签用时，以及最慢进程的 PPO 张量准备耗时 |
| `outcome_loss` `checkpoint_seconds` | 真实赛果头的交叉熵和本轮存档耗时 |
| `policy_diagnostics` | 全局及开局（0–39）、中局（40–119）、后期（120+ 半回合）的归一化策略熵、最大动作概率、低熵和近确定性比例。只有一个合法动作的局面单独统计。 |
| `rules_wdl_diagnostics` | 采样时真实赛果头对实际终局的 NLL、Brier 分数、校准误差、高置信误判率，以及两种价值估计的差距。 |
| `game_diagnostics` | 局长 P50/P95/P99、曾有可观测子力优势至少相当于一辆车后实际胜和负的次数，以及和棋结束时触及无吃子或重复局面边界的次数。两种边界信号可能重合。 |
| `optimizer_sample_fraction` `grad_norm_max` `grad_clipped_fraction` | 实际使用的样本比例、裁剪前梯度范数峰值和触发梯度裁剪的比例。 |

## 昇腾八卡

由 node5 的已安装环境提供匹配的 PyTorch、`torch_npu`、CANN 和驱动。启动前在该机器构建 Linux 原生裁判。正式命令示例使用完整模型，每卡一个 DDP 进程。先用较少对局检查目标环境的 BF16 前后向、HCCL 通信和采样速度，再调整 `--games-per-rank`、`--inference-batch` 与 `--batch`。

```text
torchrun --standalone --nproc-per-node=8 -m jieqi_rl.train --device npu --bf16 --out runs/league --iterations 100 --search-fraction 0
```

`last.pt` 是可恢复的训练状态。使用同一运行目录与种子，加 `--resume`，把 `--iterations` 设置为想达到的总轮数。对弈搜索完成配对评估后，可以在恢复时启用 `--search-fraction 0.1`。模型与规则的 CPU 路径可本地验证，昇腾端的实测吞吐需要在目标设备上取得。

`python scripts/monitor_training.py RUN_DIR --expected-iterations 100` 读取当前进程、指标和最近日志，输出健康状态及趋势。`--reference-model` 使用约 2,600 万参数的八层同构网络，可以在另一块设备上同步训练，随后冻结检查点作为固定对手。

需要在 CUDA 或 CPU 机器评测旧的昇腾检查点时，可先在昇腾端运行 `python scripts/export_policy.py SOURCE.pt PORTABLE.pt --source-npu`，导出 CPU 权重用于对打。可恢复训练的原文件保留优化器状态。

裁判调用大部分时间持有 GIL，线程池实测没有加速，所以对局在单线程里顺序推进，原来的 `--workers` 参数已去掉。

## 配对评测

同一套暗子布局打两盘，交换先后手。JSON 报告包含胜和负、按布局对计算的区间、超时及协议错误和出招延迟。技术失败作为异常单列，配对得分基于双方均正常完成的布局对。评测种子应固定并保留一批最终留出种子。模型选手在开赛前先做一次推理预热，设备初始化不计入第一步的用时。

模型选手有三种：`direct:` 每步取概率最大的着法，`sample:` 按策略概率采样（也就是 PPO 实际训练的策略），`search:` 用搜索。训练早期的模型用 `direct:` 互相对弈，九成左右会磨成和棋，比较强弱时用 `sample:` 或 `search:`。

```text
python -m jieqi_rl.evaluation --a search:runs/league/last.pt --b direct:runs/league/last.pt --pairs 64 --seed 220401 --movetime-ms 1000 --candidates 8 --worlds 16 --depth 1 --out runs/league/search-vs-direct.json
```

`configs/` 提供 [jqe](https://github.com/devinokeefe/jieqi)、[AB-JChess](https://github.com/lxsgx23/AB-JChess/releases) 和 [Pikafish 揭棋旧分支](https://github.com/official-pikafish/Pikafish/tree/jieqi_old) 的 UCI 配置示例。根据需要提供相应可执行文件和权重，使用 `--b uci:configs/jqe.example.json`。例如在 Linux 或 WSL 编译已检出的 jqe：

```bash
mkdir -p .deps/jqe/engine/build
g++ -std=c++20 -O2 -DNDEBUG -march=native -pthread .deps/jqe/engine/src/*.cpp -o .deps/jqe/engine/build/jqe
```

这三份示例已在 WSL x86-64 中完成真实 UCI 对战。node5 是 aarch64，外部引擎需要该架构的可执行文件，或在单独的 x86-64 机器评测。训练所用的原生规则库是另一构建目标。
