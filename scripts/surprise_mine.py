"""Find the opponent moves we underrated, with the reveal luck taken out (R12-设计.md 4.5, simple version).

In game records against an opponent (E1 / time_arena JSON lines: deal, our_color, actions, move_values), look at
each of our moves t whose next search value fell by more than --prefilter below the Q of the move we played (that is,
something went wrong over our move and the opponent's reply m). Then, with the official budget (--sims, 384):
  before  search our position at t once (real deal): Q of the move we played = what we expected;
  after   for --worlds reshuffles of the pieces still face down when the opponent was to move (each player's
          knowledge unchanged), play m and search our next position: the mean root value E is what m is worth
          on average over the identities we could not know, so a reveal's luck averages out;
  surprise = E - Q   (our perspective; strongly negative: m is genuinely good and we did not see it)
  luck     = actual next search value - E   (what the identities we could not know did to us)
  prior    = our network's prior for m at the opponent's turn (low: we did not even consider m).
Rows with surprise < --threshold become Go-Exploit start states: the position before our move t (where we misjudged)
and the position before m (so self-play learns to play m and to meet it).
python scripts/surprise_mine.py --checkpoint CKPT --games 'DIR/slot-*.jsonl' --out OUT.jsonl --archive STATES.jsonl
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import torch

from jieqi_rl.fast_search import FastEngine, FastGame, SearchConfig, _library_path, _load_library
from jieqi_rl.game import Game, Setup
from jieqi_rl.jqe_arena import NetworkPlayer, load_model
from jieqi_rl.selfplay import encoded_search_predictions, reshuffled_setup


def candidates(pattern: str, prefilter: float, min_ply: int, max_ply: int, control: float = 0.0,
               seed: int = 0) -> list[dict]:
    """Drops below -prefilter, plus a random share ``control`` of the other moves (to measure the noise)."""
    out = []
    rng = np.random.default_rng(seed)
    for path in sorted(glob.glob(pattern)):
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            g = json.loads(line)
            if g.get("fault") is not None or not g.get("move_values"):
                continue
            mv = g["move_values"]
            if isinstance(mv, str):
                import ast
                mv = ast.literal_eval(mv)
            by_ply = {m["ply"]: m for m in mv}
            for t, m in by_ply.items():
                nxt = by_ply.get(t + 2)
                if nxt is None or not (min_ply <= t <= max_ply) or t + 1 >= len(g["actions"]):
                    continue
                if abs(m["action_q"]) > 0.85:  # already decided
                    continue
                drop = nxt["search_value"] - m["action_q"]
                is_drop = drop < -prefilter
                if is_drop or rng.random() < control:
                    out.append(dict(deal=int(g["deal"]), our_color=int(g["our_color"]), ply=t,
                                    actions=g["actions"][:t + 2], raw_drop=drop, actual_next=nxt["search_value"],
                                    score=g.get("score"), control=not is_drop))
    return out


def search_all(model, device, games: list[FastGame], config: SearchConfig, capacity: int, seed: int):
    results, pending, out = {}, {}, [None] * len(games)
    with FastEngine(config, capacity=capacity, seed=seed, selfplay=False) as engine:
        for index, game in enumerate(games):
            if len(pending) >= capacity:
                while batch := engine.request():
                    engine.respond(*encoded_search_predictions(model, batch, device))
                while (rep := engine.harvest_search()) is not None:
                    out[pending.pop(rep.game_id)] = rep.result
            pending[engine.add_search(game)] = index
        while batch := engine.request():
            engine.respond(*encoded_search_predictions(model, batch, device))
        while (rep := engine.harvest_search()) is not None:
            out[pending.pop(rep.game_id)] = rep.result
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--games", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--archive", type=Path, help="write the start states of the surprising rows here")
    parser.add_argument("--prefilter", type=float, default=0.2)
    parser.add_argument("--threshold", type=float, default=-0.15)
    parser.add_argument("--worlds", type=int, default=16)
    parser.add_argument("--sims", type=int, default=384)
    parser.add_argument("--min-ply", type=int, default=10)
    parser.add_argument("--max-ply", type=int, default=120)
    parser.add_argument("--chunk", type=int, default=256, help="candidates per batch")
    parser.add_argument("--control", type=float, default=0.05, help="share of non-drop moves mined as a noise control")
    parser.add_argument("--capacity", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    device = torch.device(args.device)
    _load_library(_library_path())
    model = load_model(args.checkpoint, device, bf16_search=True)
    player = NetworkPlayer(model, device, "direct", 1, 2, 0)
    config = SearchConfig(simulations=args.sims, candidates=8, gumbel_scale=0.0, c_scale=0.45, stratified_reveals=True,
                          tree_keys=1, fpu_reduction=0.2, batch_size=4096)
    rng = np.random.default_rng(args.seed)
    rows = candidates(args.games, args.prefilter, args.min_ply, args.max_ply, args.control, args.seed)
    print(json.dumps(dict(event="candidates", n=len(rows))), flush=True)
    kept = 0
    with args.out.open("w") as out, (args.archive.open("w") if args.archive else open(args.out.with_suffix(".null"), "w")) as arch:
        for start in range(0, len(rows), args.chunk):
            chunk = rows[start:start + args.chunk]
            games, index = [], []
            for i, r in enumerate(chunk):
                base = Setup.from_seed(r["deal"])
                games.append(FastGame._replay(base, r["actions"][:r["ply"]]))  # before our move t (real deal)
                index.append((i, "before"))
                with FastGame._replay(base, r["actions"][:r["ply"] + 1]) as at_reply:
                    public = at_reply.public_board  # the opponent is to move: reshuffle what is still face down
                for w in range(args.worlds):
                    games.append(FastGame._replay(reshuffled_setup(base, public, rng), r["actions"][:r["ply"] + 2]))
                    index.append((i, "after"))
            try:
                live = [(g, k) for g, k in zip(games, index) if g.outcome is None]
                results = search_all(model, device, [g for g, _ in live], config, args.capacity,
                                     int(rng.integers(2**62)))
            finally:
                for g in games:
                    g.close()
            q, after = {}, {}
            for (g, (i, kind)), res in zip(live, results):
                if kind == "before":
                    played = chunk[i]["actions"][chunk[i]["ply"]]
                    k = res.actions.index(played)
                    q[i] = res.action_q[k] if res.action_q[k] is not None else res.value
                else:
                    after.setdefault(i, []).append(res.value)
            # our network's prior for the opponent's reply, from the opponent's own view
            observations = []
            for r in chunk:
                with Game(r["deal"]) as game:
                    for a in r["actions"][:r["ply"] + 1]:
                        game.step(a)
                    observations.append(game.observe())
            logits, _ = player.predict(observations)
            for i, r in enumerate(chunk):
                if i not in q or i not in after:
                    continue
                legal = observations[i].legal_actions
                row = np.asarray(logits[i][:len(legal)], dtype=np.float64)
                prior = np.exp(row - row.max()); prior /= prior.sum()
                reply = r["actions"][r["ply"] + 1]
                e = float(np.mean(after[i]))
                rec = dict(r, q=float(q[i]), e_after=e, after_sd=float(np.std(after[i])), surprise=e - float(q[i]),
                           luck=float(r["actual_next"]) - e, prior_reply=float(prior[legal.index(reply)]),
                           prior_rank=int((prior > prior[legal.index(reply)]).sum()) + 1)
                rec.pop("actions")
                out.write(json.dumps(rec) + "\n")
                if rec["surprise"] < args.threshold and not rec["control"]:
                    kept += 1
                    for n in (r["ply"], r["ply"] + 1):
                        arch.write(json.dumps(dict(seed=r["deal"], setup="", actions=r["actions"][:n], src="M",
                                                   ply=n)) + "\n")
            out.flush()
            print(json.dumps(dict(event="chunk", done=start + len(chunk), kept=kept)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
