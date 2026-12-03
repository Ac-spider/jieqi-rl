"""Where does the self-play value bias come from, and how much of the value target is reveal luck?

On recent self-play shards, per mover colour and game phase, the mean of
- the game result (mover's view), the search root value, the current lambda training target,
- the network's outcome and shaped heads (W - L),
and their bias against the result. Then, for consecutive plies t, t+1 of one game:
- zero-sum consistency: root_value[t] + root_value[t+1] (0 for an unbiased search),
- luck: -root_value[t+1] - Q_t(played move), split by chance moves (flipping a dark piece or capturing one)
  and plain moves. Its spread at chance moves is the reveal noise a luck-corrected target would remove.

  python scripts/value_calibration.py --checkpoint last.pt --shards DIR --draw-fractions draw.json --out out.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random

import numpy as np
import torch

from jieqi_rl import distill
from jieqi_rl.fast_search import FastGame, _library_path, _load_library
from jieqi_rl.jqe_arena import load_model
from jieqi_rl.learner import (ValueTargets, build_selfplay_value_targets, chance_moves as board_chance,
                              improved_root_value, load_selfplay, selfplay_batch)


def chance_moves(seed: int, actions) -> np.ndarray:
    """Per ply: the move flips a dark piece or captures one."""
    game, flags = FastGame(seed), []
    for action in actions:
        public = game.public_board
        flags.append(public[action // 90] in "Xx" or public[action % 90] in "Xx")
        game.step(int(action))
    game.close()
    return np.array(flags, dtype=bool)


def summary(values: np.ndarray) -> dict:
    return dict(n=int(len(values)), mean=round(float(values.mean()), 4), std=round(float(values.std()), 4)) \
        if len(values) else dict(n=0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--shards", required=True)
    parser.add_argument("--draw-fractions", required=True)
    parser.add_argument("--files", type=int, default=120)
    parser.add_argument("--rows-per-file", type=int, default=400)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _load_library(_library_path())
    model = load_model(args.checkpoint, device)
    draws = json.loads(open(args.draw_fractions, encoding="utf-8").read())
    targets = ValueTargets("lambda", 0.25, 8, 0.92, False, draws)
    variants = {"improved": ValueTargets("lambda", 0.25, 8, 0.92, False, draws, root_value="improved"),
                "luck": ValueTargets("lambda", 0.25, 8, 0.92, False, draws, root_value="improved",
                                     luck_correction=True)}
    paths = sorted(glob.glob(f"{args.shards}/*/shard-*.npz"), key=os.path.getmtime)[-400:]
    rng = random.Random(20261128)
    cols = {key: [] for key in ("black", "ply", "result", "root", "improved_root", "target", "improved", "luck",
                             "net", "shaped", "full", "capped")}
    agree = []
    pairs = {key: [] for key in ("sum", "improved_sum", "luck", "improved_luck", "chance", "ply")}
    for path in rng.sample(paths, min(args.files, len(paths))):
        arrays = load_selfplay(path, targets)
        with np.load(path) as data:
            action_q = data["action_q"].astype(np.float32)
        legal, offsets = arrays["legal"], arrays["legal_offsets"]
        improved = improved_root_value(arrays)
        extra = {name: build_selfplay_value_targets(arrays, config) for name, config in variants.items()}
        board_flags = board_chance(arrays)
        game, ply, root = arrays["game"], arrays["ply"].astype(np.int64), arrays["root_value"].astype(np.float32)
        # Consecutive plies of one game, both stored.
        index = {(int(g), int(p)): row for row, (g, p) in enumerate(zip(game, ply))}
        flags = {}
        for row, (g, p) in enumerate(zip(game, ply)):
            following = index.get((int(g), int(p) + 1))
            if following is None or arrays["capped"][row] and p > 590:
                continue
            g = int(g)
            if g not in flags:
                start, end = arrays["game_action_offsets"][g], arrays["game_action_offsets"][g + 1]
                flags[g] = chance_moves(int(arrays["game_seed"][g]), arrays["game_actions"][start:end])
            moves = legal[offsets[row]:offsets[row + 1]]
            slot = np.flatnonzero(moves == arrays["selected"][row])
            q = action_q[offsets[row] + slot[0]] if len(slot) else np.nan
            if not np.isfinite(q):
                continue
            pairs["sum"].append(root[row] + root[following])
            pairs["improved_sum"].append(improved[row] + improved[following])
            pairs["luck"].append(-root[following] - q)
            pairs["improved_luck"].append(-improved[following] - q)
            agree.append(bool(flags[g][p]) == bool(board_flags[row]))
            pairs["chance"].append(bool(flags[g][p]))
            pairs["ply"].append(int(p))
        rows = np.flatnonzero(arrays["full"])
        rows = np.array(sorted(rng.sample(list(rows), min(args.rows_per_file, len(rows)))), dtype=np.int64)
        batch = selfplay_batch(arrays, rows, result_weight=0.25)
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, shaped, outcome = model(distill.model_input(batch, device), include_outcome=True)
        probability = outcome.float().softmax(-1).cpu().numpy()
        shaped_probability = shaped.float().softmax(-1).cpu().numpy()
        wdl = arrays["value_target_wdl"][rows]
        cols["black"].append(arrays["black_to_move"][rows])
        cols["ply"].append(ply[rows])
        cols["result"].append(arrays["result"][rows].astype(np.float32))
        cols["root"].append(root[rows])
        cols["target"].append(wdl[:, 0] - wdl[:, 2])
        cols["improved_root"].append(improved[rows])
        for name, value in extra.items():
            cols[name].append(value[rows, 0] - value[rows, 2])
        cols["net"].append(probability[:, 0] - probability[:, 2])
        cols["shaped"].append(shaped_probability[:, 0] - shaped_probability[:, 2])
        cols["full"].append(arrays["full"][rows])
        cols["capped"].append(arrays["capped"][rows])
    data = {key: np.concatenate(value) for key, value in cols.items()}
    report = dict(checkpoint=args.checkpoint, rows=int(len(data["ply"])), groups={})
    for colour, mask in (("red", ~data["black"]), ("black", data["black"])):
        for stage, s in (("all", data["ply"] >= 0), ("ply<40", data["ply"] < 40),
                         ("40-120", (data["ply"] >= 40) & (data["ply"] < 120)), ("120+", data["ply"] >= 120)):
            m = mask & s
            if not m.any():
                continue
            result = data["result"][m]
            group = dict(n=int(m.sum()), result=round(float(result.mean()), 4))
            for name in ("root", "improved_root", "target", "improved", "luck", "net", "shaped"):
                group[name] = round(float(data[name][m].mean()), 4)
                group[f"{name}_bias"] = round(float((data[name][m] - result).mean()), 4)
            group["net_mse"] = round(float(((data["net"][m] - result) ** 2).mean()), 4)
            # Spread of each training target around the network's prediction: lower means a less noisy target.
            for name in ("target", "improved", "luck"):
                group[f"{name}_vs_net_mse"] = round(float(((data[name][m] - data["net"][m]) ** 2).mean()), 4)
            report["groups"][f"{colour} {stage}"] = group
    p = {key: np.array(value) for key, value in pairs.items()}
    report["consistency"] = {"all": summary(p["sum"]), "chance": summary(p["sum"][p["chance"]]),
                             "plain": summary(p["sum"][~p["chance"]]),
                             "ply<40": summary(p["sum"][p["ply"] < 40]), "ply>=40": summary(p["sum"][p["ply"] >= 40])}
    report["improved_consistency"] = {"all": summary(p["improved_sum"]),
                                      "chance": summary(p["improved_sum"][p["chance"]]),
                                      "plain": summary(p["improved_sum"][~p["chance"]])}
    report["improved_luck"] = {"chance": summary(p["improved_luck"][p["chance"]]),
                               "plain": summary(p["improved_luck"][~p["chance"]])}
    report["board_flag_agreement"] = round(float(np.mean(agree)), 4)
    report["luck"] = {"chance": summary(p["luck"][p["chance"]]), "plain": summary(p["luck"][~p["chance"]]),
                      "chance_fraction": round(float(p["chance"].mean()), 4)}
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
