"""Build the C++20 self-play engine against the pinned jqe rules."""

import argparse
import os
from pathlib import Path
import platform
import subprocess
from uuid import uuid4

from bootstrap_referee import ROOT, checkout, find_compiler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", default=os.environ.get("CXX"), help="C++20 compiler command")
    parser.add_argument("--march", choices=("x86-64-v3",), help="optional target ISA for the cluster")
    args = parser.parse_args()

    system = platform.system()
    names = {
        "Windows": "jieqi_selfplay.dll",
        "Linux": "libjieqi_selfplay.so",
        "Darwin": "libjieqi_selfplay.dylib",
    }
    if system not in names:
        parser.error(f"unsupported build platform {system}")

    compiler = find_compiler(args.cxx)
    source = Path(os.environ.get("JIEQI_REFEREE_ROOT", ROOT / ".deps" / "jqe")).resolve()
    checkout(source)
    native = source / "native"
    destination = Path(os.environ.get(
        "JIEQI_SELFPLAY_LIBRARY", ROOT / ".deps" / "referee" / names[system],
    )).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)

    # Keep Gumbel scoring's multiply and add separate on targets with FMA.
    flags = ["-std=c++20", "-O3", "-ffp-contract=off", "-fPIC", "-fvisibility=hidden", "-DJIEQI_BUILD_DLL"]
    flags.append("-dynamiclib" if system == "Darwin" else "-shared")
    if args.march:
        flags.append(f"-march={args.march}")
    if system == "Windows" and "ziglang" not in compiler and Path(compiler[0]).stem != "zig":
        flags += ["-static-libstdc++", "-static-libgcc"]

    staged = destination.with_name(f".{destination.stem}-{uuid4().hex}{destination.suffix}")
    try:
        subprocess.run(
            [*compiler, *flags, "-I", str(native / "include"), "-I", str(native),
             str(ROOT / "native" / "selfplay.cpp"),
             *(str(native / name) for name in ("rules.cpp", "repetition.cpp", "chase.cpp")),
             "-o", str(staged)],
            check=True,
        )
        staged.replace(destination)
    finally:
        staged.unlink(missing_ok=True)
    print(destination)


if __name__ == "__main__":
    main()
