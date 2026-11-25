"""Train the same small model under different reward settings, then compare them in paired games.

Arms: ``plain`` uses only win, draw and loss. ``shaped`` adds potential shaping,
``graded`` grades draws by material, and ``both`` does both. Runs are sequential,
one process at a time. Completed results and checkpoints can be reused when the
output directory was created for exactly the same experiment settings:

    python scripts/reward_ablation.py --out runs/ablation --device cuda
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys

ARMS = {
    "plain": (0, 0),
    "shaped": (1, 0),
    "graded": (0, 1),
    "both": (1, 1),
}


def prepare_output(args: argparse.Namespace, training_flags: list[str]) -> Path:
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    config = out / "experiment.json"
    settings = {key: value for key, value in vars(args).items() if key not in {"out", "train_only"}}
    settings["reward_arms"] = {arm: list(ARMS[arm]) for arm in args.arms}
    settings["training_flags"] = training_flags
    if config.exists():
        if json.loads(config.read_text(encoding="utf-8")) != settings:
            raise SystemExit(f"Experiment settings differ in {config}. Use a fresh --out directory.")
    elif any(out.iterdir()):
        raise SystemExit(f"Existing results in {out} have no experiment settings. Use a fresh --out directory.")
    else:
        config.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    return out


def load_summary(report: Path, pairs: int) -> dict | None:
    if not report.exists():
        return None
    try:
        summary = json.loads(report.read_text(encoding="utf-8"))["summary"]
    except (json.JSONDecodeError, KeyError):
        return None
    return summary if summary["scheduled_pairs"] == summary["completed_pairs"] == pairs else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--iterations", type=int, default=40)
    parser.add_argument("--games", type=int, default=32, help="games per iteration")
    parser.add_argument("--material-iterations", type=int, default=30)
    parser.add_argument("--pairs", type=int, default=50, help="duplicate-deal pairs per match")
    parser.add_argument("--full-model", action="store_true", help="use the full network instead of the smoke model")
    parser.add_argument("--train-only", action="store_true", help="stop after training, without playing matches")
    args = parser.parse_args()
    common = [
        "--device", args.device, "--iterations", str(args.iterations), "--games-per-rank", str(args.games),
        "--batch", "256", "--epochs", "3", "--lr", "3e-4", "--search-fraction", "0",
        "--material-iterations", str(args.material_iterations), "--draw-reward", "0",
    ]
    if not args.full_model:
        common.append("--smoke-model")
    out = prepare_output(args, common)
    for seed in args.seeds:
        for arm in args.arms:
            run = out / f"{arm}-s{seed}"
            shaping, margin = ARMS[arm]
            command = [
                sys.executable, "-m", "jieqi_rl.train", "--out", str(run), "--seed", str(seed), *common,
                "--shaping", str(shaping), "--draw-margin", str(margin),
            ]
            if (run / "last.pt").exists():
                command.append("--resume")
            subprocess.run(command, stdout=subprocess.DEVNULL, check=True)
    if args.train_only:
        return

    def player(arm: str, seed: int) -> str:
        # Sampled play is the policy PPO optimises. Early argmax play mostly shuffles into draws.
        return f"sample:{out / f'{arm}-s{seed}' / 'last.pt'}"

    matches = []  # Name, both players, and the seed that fixes the deals of that match.
    for seed in args.seeds:
        for index, arm in enumerate(args.arms):
            matches.append((f"{arm}-s{seed} vs random", player(arm, seed), "random", 900 + seed))
            for rival in args.arms[:index]:  # Each pair of arms once, later arm first.
                matches.append((f"{arm}-s{seed} vs {rival}-s{seed}", player(arm, seed), player(rival, seed), 900 + seed))

    results = {}
    for name, a, b, seed in matches:
        report = out / (name.replace(" ", "-") + ".json")
        summary = load_summary(report, args.pairs)
        if summary is None:
            subprocess.run(
                [sys.executable, "-m", "jieqi_rl.evaluation", "--a", a, "--b", b, "--pairs", str(args.pairs),
                 "--seed", str(seed), "--movetime-ms", "5000", "--device", args.device, "--out", str(report)],
                stdout=subprocess.DEVNULL, check=True,
            )
            summary = load_summary(report, args.pairs)
            if summary is None:
                raise RuntimeError(f"Evaluation did not complete {args.pairs} pairs: {report}")
        results[name] = summary
        wdl = summary["wdl_a"]
        print(f"{name:28s} {wdl['wins']:3d}W {wdl['draws']:3d}D {wdl['losses']:3d}L  "
              f"score {summary['score_a_complete_pairs']}  95% {summary['score_a_paired_bootstrap_95']}", flush=True)
    (out / "summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
