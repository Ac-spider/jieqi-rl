# 揭棋强化学习

项目用规则裁判产生自博弈数据，以终局胜、和、负训练 **101,524,995 参数**的策略—价值 Transformer。PPO 只对当前策略亲自采样的动作更新。搜索可用于正式对弈，也可作为冻结联赛对手。外部揭棋引擎是独立评测对手。

## 本地运行

需要 Python 3.11+、PyTorch、Git 和支持 C++20 的 `g++`。在项目根目录执行：

```text
python -m pip install -e ".[test]"
python scripts/bootstrap_referee.py
python -m pytest -q
```

裁判复用固定版本的 [jqe](https://github.com/devinokeefe/jieqi)，启动脚本只构建规则库。默认构建目录是 `.deps/`，Windows 和 Linux 可共享同一源码检出。选择的是 jqe 所实现的规则，包括吃暗子身份仅吃子方可见、将死或困毙判负、重复局面按长将长捉规则裁决，以及连续 80 个半回合未吃子判和。 [规则来源](https://github.com/devinokeefe/jieqi/blob/331a6e612a038c4a04cf980f7b9482910fd50078/RULES.md)

用缩小版网络验证采样、更新和存档：

```text
python -m jieqi_rl.train --out runs/smoke --smoke-model --iterations 1 --games-per-rank 2 --batch 64 --epochs 1 --snapshot-every 1
python -m jieqi_rl.evaluation --a direct:runs/smoke/last.pt --b random --pairs 2 --movetime-ms 1000
```

## 模型与联赛

- 棋盘 90 个格子 token、一个全局 token、八个历史 token。历史编码器读最近 64 个半回合，主干 14 层、宽度 768、12 个注意力头。策略头给起终点对打分并屏蔽非法走法，价值头输出当前玩家的胜和负概率。
- 局面和历史按观察者投影。裁判保留真实暗子和随机种子。搜索只从观测约束下的候选布局不放回采样，同一根局面的候选着法共享采样布局，模拟中的双方按各自观测走子。首版采样未纳入对手历史行为的似然。搜索深度以试走候选之后的半回合数计，默认 `1`，使非终局叶节点回到根玩家走棋。
- 每轮按局冻结对手，汇集完整对局，再用同一玩家连续决策计算 GAE，进行 PPO 更新。快照池定期加入最近权重，每个进程每轮最多载入一个近期与一个旧快照。每局从当前策略、这两个历史快照及近期快照的搜索模式中抽选对手。`--prioritized` 根据实战得分提高较难击败的历史策略的抽样权重。

## 昇腾八卡

由 node5 的已安装环境提供匹配的 PyTorch、`torch_npu`、CANN 和驱动。启动前在该机器构建 Linux 原生裁判。正式命令示例使用完整模型，每卡一个 DDP 进程。先用较少对局检查目标环境的 BF16 前后向、HCCL 通信和采样速度，再调整 `--games-per-rank`、`--workers`、`--inference-batch` 与 `--batch`。

```text
torchrun --standalone --nproc-per-node=8 -m jieqi_rl.train --device npu --bf16 --out runs/league --iterations 100 --search-fraction 0
```

`last.pt` 是可恢复的训练状态。使用同一运行目录与种子，加 `--resume`，把 `--iterations` 设置为想达到的总轮数。对弈搜索完成配对评估后，可以在恢复时启用 `--search-fraction 0.1`。终端逐轮输出自博弈、历史对手和搜索对手的局数，以及采样时间、学习方决策数和 PPO 统计量。模型与规则的 CPU 路径可本地验证，昇腾端的实测吞吐需要在目标设备上取得。

## 配对评测

同一套暗子布局打两盘，交换先后手。JSON 报告包含胜和负、按布局对计算的区间、超时及协议错误和出招延迟。技术失败作为异常单列，配对得分基于双方均正常完成的布局对。评测种子应固定并保留一批最终留出种子。

```text
python -m jieqi_rl.evaluation --a search:runs/league/last.pt --b direct:runs/league/last.pt --pairs 64 --seed 220401 --movetime-ms 1000 --candidates 8 --worlds 16 --depth 1 --out runs/league/search-vs-direct.json
```

`configs/` 提供 [jqe](https://github.com/devinokeefe/jieqi)、[AB-JChess](https://github.com/lxsgx23/AB-JChess/releases) 和 [Pikafish 揭棋旧分支](https://github.com/official-pikafish/Pikafish/tree/jieqi_old) 的 UCI 配置示例。根据需要提供相应可执行文件和权重，使用 `--b uci:configs/jqe.example.json`。例如在 Linux 或 WSL 编译已检出的 jqe：

```bash
mkdir -p .deps/jqe/engine/build
g++ -std=c++20 -O2 -DNDEBUG -march=native -pthread .deps/jqe/engine/src/*.cpp -o .deps/jqe/engine/build/jqe
```

这三份示例已在 WSL x86-64 中完成真实 UCI 对战。node5 是 aarch64，外部引擎需要该架构的可执行文件，或在单独的 x86-64 机器评测。训练所用的原生规则库是另一构建目标。
