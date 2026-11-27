"""Benchmark the worker's evaluator with synthetic requests and the production model.

Run from the repository root with ``python -m scripts.bench_inference`` or
``python scripts/bench_inference.py``.
Each JSON line reports end-to-end throughput for one mode, shape and repeat.
Warmup and input generation are outside the timed loop. CUDA allocation
statistics are process-wide and include other benchmark modes' resident buffers.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jieqi_rl.fast_search import EncodedBatch, _MAX_LEGAL, _RowBuffer
from jieqi_rl.model import ACTIONS, HISTORY_LENGTH, SQUARES, ModelConfig, PolicyValueNet
from jieqi_rl.selfplay import _BatchEvaluator


PRODUCTION_CONFIG = ModelConfig(
    width=384, layers=10, heads=6, ffn_width=1536,
    history_width=128, history_layers=2, history_heads=4, history_tokens=8,
    action_width=128, action_q_width=0, critic_aux=False,
)

_CUDA_MODES = ("eager", "graphs", "pipeline", "graphs-pipeline")
_MODES = (*_CUDA_MODES, "compile")
_GRAPH_MODES = {"graphs", "graphs-pipeline"}
_PIPELINE_MODES = {"pipeline", "graphs-pipeline"}


def make_requests(
    rng: np.random.Generator, rows: int, width: int, request_count: int,
) -> list[EncodedBatch]:
    """Make pre-encoded inputs with mixed history lengths and unique action IDs."""
    requests = []
    request_count = min(rows, request_count)
    rows_per_request, extra_rows = divmod(rows, request_count)
    for index in range(request_count):
        size = rows_per_request + (index < extra_rows)
        # A merged batch often contains requests with different maximum legal counts.
        request_width = max(1, width - 4 * (index % 4))
        source = _RowBuffer(size)
        source.board[:] = rng.integers(1, 27, size=source.board.shape, dtype=np.uint8)
        source.board[rng.random(source.board.shape) < 0.7] = 0
        source.global_features[:] = rng.random(source.global_features.shape, dtype=np.float32)
        source.black_to_move[:] = rng.integers(0, 2, size=size, dtype=np.uint8)
        for column, limit in enumerate((SQUARES, SQUARES, 2, 8, 9, 2)):
            source.history[:, :, column] = rng.integers(
                limit, size=(size, HISTORY_LENGTH), dtype=np.uint8,
            )
        source.history_counts[:] = rng.integers(0, HISTORY_LENGTH * 2, size=size).clip(max=HISTORY_LENGTH)
        source.history_counts[0] = 0 if index % 2 == 0 else HISTORY_LENGTH
        source.legal_counts[:] = np.rint(rng.normal(0.7 * request_width, 0.15 * request_width, size)).clip(
            1, request_width,
        )
        source.legal_counts[0] = request_width
        legal = source.legal[:, :request_width]
        legal.fill(ACTIONS)
        for row, count in enumerate(source.legal_counts):
            # Sample distinct actions, each with a different origin and destination.
            pairs = rng.choice(SQUARES * (SQUARES - 1), size=count, replace=False)
            origin, dest = np.divmod(pairs, SQUARES - 1)
            legal[row, :count] = origin * SQUARES + dest + (dest >= origin)
        requests.append(EncodedBatch(source, size))
    return requests


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def _measure(
    evaluator: _BatchEvaluator, model: PolicyValueNet, batches: list[list[EncodedBatch]],
    iterations: int, pipeline: bool,
) -> float:
    start = perf_counter()
    if pipeline:
        pending = evaluator.submit(model, batches[0])
        for index in range(1, iterations):
            following = evaluator.submit(model, batches[index % len(batches)])
            evaluator.finish(pending)
            pending = following
        evaluator.finish(pending)
    else:
        for index in range(iterations):
            evaluator.evaluate(model, batches[index % len(batches)])
    return perf_counter() - start


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=_positive_int, nargs="+", default=[256, 512, 1024])
    parser.add_argument("--legal-widths", type=_positive_int, nargs="+", default=[32, 64])
    parser.add_argument("--requests", type=_positive_int, default=8, help="requests to merge per batch")
    parser.add_argument("--max-batch-rows", type=_positive_int, default=4096)
    parser.add_argument("--modes", choices=_MODES, nargs="+",
                        help="default: eager plus all CUDA opt-ins (CPU: eager)")
    parser.add_argument("--warmup", type=_positive_int, default=8, help="untimed batches per measurement")
    parser.add_argument("--iters", type=_positive_int, default=30, help="timed batches per measurement")
    parser.add_argument("--repeats", type=_positive_int, default=3)
    parser.add_argument("--graph-row-multiple", type=_positive_int, default=16)
    parser.add_argument("--graph-cache-size", type=_positive_int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if max(args.rows) > args.max_batch_rows:
        parser.error("--rows must fit within --max-batch-rows")
    if max(args.legal_widths) > _MAX_LEGAL:
        parser.error(f"--legal-widths must be at most {_MAX_LEGAL}")
    if not 0 <= args.seed < 2**63:
        parser.error("--seed must be in [0, 2**63)")

    try:
        device = torch.device(args.device)
    except RuntimeError as exc:
        parser.error(str(exc))
    if device.type not in {"cpu", "cuda"}:
        parser.error("--device must be cpu or cuda")
    cuda = device.type == "cuda"
    if cuda and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    modes = list(dict.fromkeys(args.modes or (_CUDA_MODES if cuda else ("eager",))))
    if not cuda and (_GRAPH_MODES | _PIPELINE_MODES).intersection(modes):
        parser.error("graphs and pipeline require CUDA")

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    model = PolicyValueNet(PRODUCTION_CONFIG).eval()
    model.outcome[-1].reset_parameters()
    model = model.to(device)
    environment = dict(
        device=str(device), device_name=torch.cuda.get_device_name(device) if cuda else "CPU",
        compute_capability=torch.cuda.get_device_capability(device) if cuda else None,
        torch_version=torch.__version__, cuda_version=torch.version.cuda if cuda else None,
        autocast="bfloat16" if cuda else None,
        parameters=sum(parameter.numel() for parameter in model.parameters()),
    )
    rng = np.random.default_rng(args.seed)
    evaluators: dict[str, _BatchEvaluator] = {}
    success = False
    for rows in args.rows:
        for width in args.legal_widths:
            batches = [make_requests(rng, rows, width, args.requests) for _ in range(2)]
            compile_failed = False
            for repeat in range(args.repeats):
                # Rotate modes so the first one does not always run on the coolest GPU.
                offset = repeat % len(modes)
                for mode in modes[offset:] + modes[:offset]:
                    if mode == "compile" and compile_failed:
                        continue
                    options: dict[str, int | bool] = {}
                    if mode == "compile":
                        options["compile_model"] = True
                    if mode in _GRAPH_MODES:
                        options.update(cuda_graphs=True, graph_row_multiple=args.graph_row_multiple,
                                       graph_cache_size=args.graph_cache_size)
                    pipeline = mode in _PIPELINE_MODES
                    if pipeline:
                        options["pipeline"] = True
                    record = dict(
                        **environment, mode=mode, rows=rows, legal_width=width, requests=len(batches[0]),
                        max_batch_rows=args.max_batch_rows, repeat=repeat + 1, warmup_batches=args.warmup,
                        batches=args.iters, seed=args.seed, evaluator_options=options,
                    )
                    try:
                        evaluator = evaluators.get(mode)
                        if evaluator is None:
                            evaluator = _BatchEvaluator(device, args.max_batch_rows, **options)
                            evaluators[mode] = evaluator
                        if cuda:
                            torch.cuda.synchronize(device)
                            allocated_before = torch.cuda.memory_allocated(device)
                            torch.cuda.reset_peak_memory_stats(device)
                        warmup_seconds = _measure(evaluator, model, batches, args.warmup, pipeline)
                        seconds = _measure(evaluator, model, batches, args.iters, pipeline)
                        record.update(
                            warmup_seconds=round(warmup_seconds, 4), seconds=round(seconds, 6),
                            batch_ms=round(seconds * 1000 / args.iters, 3),
                            rows_per_second=round(rows * args.iters / seconds, 1),
                        )
                        if cuda:
                            peak = torch.cuda.max_memory_allocated(device)
                            record.update(
                                allocated_before_mib=round(allocated_before / 2**20, 1),
                                peak_extra_allocated_mib=round((peak - allocated_before) / 2**20, 1),
                                peak_reserved_mib=round(torch.cuda.max_memory_reserved(device) / 2**20, 1),
                            )
                        success = True
                    except (ImportError, RuntimeError) as exc:
                        if mode != "compile":
                            raise
                        compile_failed = True
                        evaluators.pop(mode, None)
                        record["error"] = f"{type(exc).__name__}: " + "\n".join(str(exc).strip().splitlines()[:3])
                    print(json.dumps(record), flush=True)
                    if cuda:
                        # Keep the streams but release graph pools before measuring another mode.
                        if mode in _GRAPH_MODES:
                            evaluator.clear_graphs()
                        torch.cuda.empty_cache()
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
