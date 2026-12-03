# 揭棋强化学习

揭棋（暗子象棋）的自对弈强化学习。棋盘上的暗子身份对双方隐藏，被吃掉的暗子只有吃子方知道，所以这是一个不完全信息博弈。

网络是只读取当前玩家观测的策略—价值 Transformer，价值头输出胜、和、负三类。整体流程：

1. **蒸馏起步**：用开源引擎 [jqe](https://github.com/devinokeefe/jieqi) 的搜索结果训练初始网络。
2. **自对弈**：C++ 原生自对弈引擎在观测允许的暗子布局上采样，做信息集上的 Gumbel / PUCT 搜索，网络推理由 Python 端合批完成。
3. **学习**：学习器读取最近的自对弈分片，用搜索得到的策略和价值目标更新网络。自对弈进程定期载入学习器的新权重。
4. **评测**：网络之间、网络与 UCI 引擎之间，都在相同牌面上换先后手成对对局。

## 安装

需要 Python 3.11+、PyTorch、Git 和支持 C++20 的编译器。

```text
python -m pip install -e ".[test]"
python scripts/bootstrap_referee.py
python scripts/build_selfplay.py
python -m pytest -q
```

裁判规则来自固定版本的 jqe，构建产物在 `.deps/`。机器上没有 `g++` 或 `clang++` 时，先装 `pip install ziglang`，构建脚本会改用 Zig。

## 主要模块

| 模块 | 作用 |
|---|---|
| `jieqi_rl/model.py` | 策略—价值网络 |
| `jieqi_rl/jqe_data.py`、`distill.py` | 生成 jqe 蒸馏数据，训练初始网络 |
| `jieqi_rl/selfplay.py`、`native/` | 原生自对弈引擎和批量推理服务 |
| `jieqi_rl/learner.py` | 读自对弈分片训练网络 |
| `jieqi_rl/net_arena.py` | 两个检查点在相同牌面上成对对局 |
| `jieqi_rl/time_arena.py`、`evaluation.py` | 与 UCI 引擎按思考时间对局 |
| `scripts/go_exploit_archive.py` | 从已有对局建立起点局面库，自对弈可以从这些局面开局 |
| `scripts/play_server.py` | 本机网页对弈 |

各入口的参数用 `python -m jieqi_rl.<模块> --help` 查看。

## 本机对弈

把检查点放进一个目录，然后运行：

```text
python -m scripts.play_server --models runs/play-models
```

打开页面后，可以和模型对下，也可以把别处的真实对局逐步录进去，让模型按你能看到的信息给出推荐着法。

## 评测

```text
python -m jieqi_rl.net_arena --a A.pt --b B.pt --simulations 384 --pairs 100 --out a-vs-b.json
```

每副牌面下两盘，双方交换先后手，报告给出得分率和按牌面对计算的置信区间。`configs/` 里有 jqe、AB-JChess、Pikafish 揭棋分支的 UCI 配置示例，对应的可执行文件和权重需要自己准备。

## 致谢

规则实现和蒸馏所用的引擎来自 [jqe](https://github.com/devinokeefe/jieqi)。评测对手包括 [AB-JChess](https://github.com/lxsgx23/AB-JChess/releases) 和 [Pikafish 揭棋旧分支](https://github.com/official-pikafish/Pikafish/tree/jieqi_old)。
