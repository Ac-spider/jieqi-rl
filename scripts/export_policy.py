"""Export model weights without accelerator-specific storage or optimizer state."""

import argparse
from pathlib import Path
import sys

import torch


def export_policy(source: Path, output, source_npu: bool = False) -> None:
    if source_npu:
        import torch_npu  # noqa: F401  Registers the trusted backend's storage reader.

    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    model = {name: parameter.detach().cpu() for name, parameter in checkpoint["model"].items()}
    payload = {"model_config": checkpoint["model_config"], "model": model}
    for key in ("iteration", "reward_settings"):
        if key in checkpoint:
            payload[key] = checkpoint[key]
    torch.save(payload, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", help="output checkpoint or - for stdout")
    parser.add_argument("--source-npu", action="store_true", help="read an Ascend-origin checkpoint on an Ascend host")
    args = parser.parse_args()
    if args.output == "-":
        export_policy(args.source, sys.stdout.buffer, args.source_npu)
    else:
        destination = Path(args.output)
        if destination.resolve() == args.source.resolve():
            parser.error("Source and destination must be different files")
        temporary = destination.with_suffix(".tmp")
        export_policy(args.source, temporary, args.source_npu)
        temporary.replace(destination)


if __name__ == "__main__":
    main()
