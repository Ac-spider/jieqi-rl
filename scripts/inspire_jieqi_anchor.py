"""Evaluate new league snapshots against one frozen anchor on a single Inspire GPU.

Every snapshot whose iteration is a multiple of --every plays --pairs paired deals
against the anchor. Both sides use the same Gumbel search budget, so the score
tracks strength rather than exploration noise. Shards with disjoint seeds run in
parallel on the GPU, and the merged report lands in RUN_DIR/anchor-eval/.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time

if __package__:
    from .inspire_jieqi_train import log_event, prepare_referee
else:
    from inspire_jieqi_train import log_event, prepare_referee

SNAPSHOT_PREFIX = "snapshot-"


def snapshot_iteration(path: Path) -> int | None:
    stem = path.name.removesuffix(".pt")
    if not path.name.endswith(".pt") or not stem.startswith(SNAPSHOT_PREFIX) or not stem[len(SNAPSHOT_PREFIX):].isdigit():
        return None
    return int(stem[len(SNAPSHOT_PREFIX):])


def report_path(out_dir: Path, iteration: int) -> Path:
    return out_dir / f"iteration-{iteration:06d}.json"


def pending_snapshots(run_dir: Path, out_dir: Path, *, every: int, after: int) -> list[tuple[int, Path]]:
    """Newest first, so a backlog never delays the current strength reading."""
    found = []
    for path in run_dir.glob(f"{SNAPSHOT_PREFIX}*.pt"):
        iteration = snapshot_iteration(path)
        if iteration is not None and iteration > after and iteration % every == 0 \
                and not report_path(out_dir, iteration).exists():
            found.append((iteration, path))
    return sorted(found, reverse=True)


def shard_plan(pairs: int, workers: int, seed: int) -> list[tuple[int, int]]:
    """Split pairs over workers with disjoint, fixed seeds so every snapshot meets the same deals."""
    workers = max(1, min(workers, pairs))
    base, extra = divmod(pairs, workers)
    return [(base + (index < extra), seed + 1009 * index) for index in range(workers)]


def merge_reports(parts: list[dict], *, iteration: int, anchor: str, settings: dict, seconds: float,
                  bootstrap: int = 2000) -> dict:
    """Combine shard reports into one paired score with a bootstrap interval over complete pairs."""
    pair_scores, wins = [], dict(wins=0, draws=0, losses=0)
    plies = []
    for report in parts:
        games = report["games"]
        for red, black in zip(games[::2], games[1::2], strict=True):
            if red["reason"] == "terminal" and black["reason"] == "terminal":
                pair_scores.append((red["score"] + black["score"]) / 2)
        for key in wins:
            wins[key] += report["summary"]["wdl_a"][key]
        plies.extend(len(game["moves"]) for game in games if game.get("moves") is not None)
    score = sum(pair_scores) / len(pair_scores) if pair_scores else None
    interval = None
    if len(pair_scores) >= 2:
        rng = random.Random(iteration)
        means = sorted(sum(rng.choices(pair_scores, k=len(pair_scores))) / len(pair_scores)
                       for _ in range(bootstrap))
        interval = [means[int(0.025 * bootstrap)], means[int(0.975 * bootstrap) - 1]]
    elo = None
    if score is not None and 0 < score < 1:
        elo = -400 * math.log10(1 / score - 1)
    return dict(
        iteration=iteration, anchor=anchor, settings=settings, completed_pairs=len(pair_scores),
        scheduled_pairs=sum(report["summary"]["scheduled_pairs"] for report in parts), wdl=wins,
        score=score, score_bootstrap_95=interval, elo_vs_anchor=elo,
        mean_game_plies=sum(plies) / len(plies) if plies else None, seconds=seconds,
    )


def evaluation_command(snapshot: Path, anchor: Path, args, *, pairs: int, seed: int, out: Path,
                       iteration: int) -> list[str]:
    return [
        sys.executable, "-m", "jieqi_rl.evaluation", "--a", f"gumbel:{snapshot}", "--b", f"gumbel:{anchor}",
        "--pairs", str(pairs), "--seed", str(seed), "--out", str(out), "--device", "cuda",
        "--mcts-simulations", str(args.mcts_simulations), "--mcts-max-simulations", str(args.mcts_max_simulations),
        "--gumbel-candidates", str(args.gumbel_candidates), "--mcts-live-worlds", "--mcts-tactical",
        "--grace-ms", "600000", "--checkpoint-iteration", str(iteration),
    ]


def evaluate_snapshot(iteration: int, snapshot: Path, args, env: dict[str, str]) -> dict:
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix=f".anchor-{iteration:06d}-", dir=args.out_dir) as directory:
        jobs = []
        for index, (pairs, seed) in enumerate(shard_plan(args.pairs, args.workers, args.seed)):
            out = Path(directory) / f"part-{index:02d}.json"
            command = evaluation_command(snapshot, args.anchor, args, pairs=pairs, seed=seed, out=out,
                                         iteration=iteration)
            jobs.append((subprocess.Popen(command, cwd=args.repo, env=env, stdout=subprocess.DEVNULL), out))
        parts = []
        for process, out in jobs:
            process.wait()
            if out.is_file():
                parts.append(json.loads(out.read_text(encoding="utf-8")))
    settings = dict(pairs=args.pairs, seed=args.seed, workers=args.workers, mcts_simulations=args.mcts_simulations,
                    mcts_max_simulations=args.mcts_max_simulations, gumbel_candidates=args.gumbel_candidates)
    return merge_reports(parts, iteration=iteration, anchor=str(args.anchor), settings=settings,
                         seconds=time.monotonic() - started)


def write_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def learner_iteration(run_dir: Path) -> int | None:
    try:
        rows = (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        return json.loads(rows[-1])["iteration"] if rows else None
    except (OSError, ValueError, KeyError, IndexError):
        return None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--anchor", type=Path, required=True, help="frozen anchor checkpoint, never a live snapshot name")
    parser.add_argument("--anchor-iteration", type=int, required=True)
    parser.add_argument("--target-iteration", type=int, required=True)
    parser.add_argument("--out-dir", type=Path, help="defaults to RUN_DIR/anchor-eval")
    parser.add_argument("--referee-root", type=Path)
    parser.add_argument("--native-library", type=Path)
    for name, default in dict(every=10, pairs=64, workers=8, seed=20261127, poll_seconds=120,
                              mcts_simulations=48, mcts_max_simulations=64, gumbel_candidates=8).items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=int, default=default)
    parser.add_argument("--once", action="store_true", help="evaluate at most one pending snapshot and exit")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.run_dir.is_absolute() or not args.anchor.is_file():
        raise SystemExit("--run-dir must be absolute and --anchor must name an existing checkpoint")
    if min(args.every, args.pairs, args.workers, args.mcts_simulations, args.gumbel_candidates) < 1:
        raise SystemExit("Counts must be positive")
    args.out_dir = args.out_dir or args.run_dir / "anchor-eval"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.repo = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix="jieqi-anchor-") as directory:
        env = prepare_referee(args, Path(directory), os.environ)
        env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1")
        while True:
            pending = pending_snapshots(args.run_dir, args.out_dir, every=args.every, after=args.anchor_iteration)
            if pending:
                iteration, snapshot = pending[0]
                report = evaluate_snapshot(iteration, snapshot, args, env)
                write_atomic(report_path(args.out_dir, iteration), report)
                log_event("inspire_jieqi_anchor_report", **{key: report[key] for key in (
                    "iteration", "completed_pairs", "score", "score_bootstrap_95", "elo_vs_anchor", "seconds")})
                if args.once:
                    return 0
                continue
            current = learner_iteration(args.run_dir)
            if args.once or (current is not None and current >= args.target_iteration):
                return 0
            time.sleep(args.poll_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
