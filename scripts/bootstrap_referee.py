"""Fetch the pinned jqe referee and build the search-capable native library."""

import argparse
import importlib.util
import os
import platform
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = "https://github.com/devinokeefe/jieqi.git"
REVISION = "331a6e612a038c4a04cf980f7b9482910fd50078"


def checkout(source: Path) -> None:
    if not (source / ".git").exists():
        source.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", "--quiet", str(source)], check=True)
    commit = subprocess.run(
        ["git", "-C", str(source), "rev-parse", "HEAD"],
        capture_output=True, text=True,
    ).stdout.strip()
    if commit != REVISION:
        subprocess.run(
            ["git", "-C", str(source), "fetch", "--depth", "1", UPSTREAM, REVISION],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(source), "checkout", "--detach", REVISION],
            check=True,
        )
    if subprocess.check_output(["git", "-C", str(source), "status", "--porcelain", "--untracked-files=no"]).strip():
        raise SystemExit("The pinned referee checkout has local edits. Use a clean JIEQI_REFEREE_ROOT.")


def find_compiler(requested: str | None) -> list[str]:
    """An explicit command, else g++ or clang++ on PATH, else the Zig toolchain installed by pip."""
    if requested:
        if program := shutil.which(requested):  # A single program, possibly with spaces in its path.
            return [program]
        command = shlex.split(requested)
        program = shutil.which(command[0]) if command else None
        if program is None:
            raise SystemExit(f"C++20 compiler {requested!r} is missing")
        return [program, *command[1:]]
    for name in ("g++", "clang++"):
        if program := shutil.which(name):
            return [program]
    if importlib.util.find_spec("ziglang") is not None:
        return [sys.executable, "-m", "ziglang", "c++"]
    raise SystemExit(
        "No C++20 compiler found. Install g++ or clang++, or run: python -m pip install ziglang"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cxx", default=os.environ.get("CXX"),
        help='compiler command, for example g++ or "zig c++"; found automatically by default',
    )
    args = parser.parse_args()
    compiler = find_compiler(args.cxx)
    source = Path(os.environ.get("JIEQI_REFEREE_ROOT", ROOT / ".deps" / "jqe")).resolve()
    checkout(source)

    system = platform.system()
    names = {"Windows": "jieqi_rules.dll", "Linux": "libjieqi_rules.so", "Darwin": "libjieqi_rules.dylib"}
    if system not in names:
        parser.error(f"unsupported build platform {system}")
    destination = Path(os.environ.get(
        "JIEQI_NATIVE_LIBRARY", ROOT / ".deps" / "referee" / names[system]
    )).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    flags = ["-std=c++20", "-O3", "-fPIC", "-DJIEQI_BUILD_DLL"]
    flags.append("-dynamiclib" if system == "Darwin" else "-shared")
    if system == "Windows" and "ziglang" not in compiler and Path(compiler[0]).stem != "zig":
        # MinGW otherwise needs its runtime DLLs beside the library. Zig already links its own statically.
        flags += ["-static-libstdc++", "-static-libgcc"]
    native = source / "native"
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        staged = Path(temp) / destination.name
        subprocess.run(
            [*compiler, *flags, "-I", str(native / "include"), "-I", str(native),
             str(ROOT / "native" / "referee.cpp"),
             *(str(native / name) for name in ("rules.cpp", "repetition.cpp", "chase.cpp")),
             "-o", str(staged)],
            check=True,
        )
        staged.replace(destination)
    print(destination)


if __name__ == "__main__":
    main()
