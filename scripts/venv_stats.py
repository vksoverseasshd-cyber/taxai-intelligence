"""Report virtualenv size and file count.

Useful for watching the .venv shrink after switching to a CPU-only torch
build, and for diagnosing slow Pylance/Python-extension startup (which scales
with the number of files the language server has to index).

Usage:
    python -m scripts.venv_stats
    python -m scripts.venv_stats --path .venv
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path


def _human(num_bytes: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(num_bytes) < 1024.0:
            return f"{num_bytes:.1f} {unit}"
        num_bytes /= 1024.0
    return f"{num_bytes:.1f} PB"


def measure(path: Path) -> tuple[int, int]:
    """Return (total_bytes, file_count) for ``path`` recursively."""
    total = 0
    count = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            fp = os.path.join(root, name)
            try:
                total += os.path.getsize(fp)
                count += 1
            except OSError:
                continue
    return total, count


def _largest_dirs(path: Path, top: int = 5) -> list[tuple[str, int]]:
    """Return the top-N first-level subdirectories by size."""
    sizes: list[tuple[str, int]] = []
    for entry in path.iterdir():
        if entry.is_dir():
            size, _ = measure(entry)
            sizes.append((entry.name, size))
    sizes.sort(key=lambda x: x[1], reverse=True)
    return sizes[:top]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Report venv size and file count")
    parser.add_argument("--path", default=".venv", help="venv path (default: .venv)")
    args = parser.parse_args(argv)

    root = Path(args.path)
    if not root.exists():
        print(f"[ERROR] Path not found: {root}")
        return 1

    total, count = measure(root)
    print(f"Path            : {root.resolve()}")
    print(f"Total size      : {_human(total)}")
    print(f"Total files     : {count:,}")

    try:
        big = _largest_dirs(root)
    except OSError:
        big = []
    if big:
        print("\nLargest subdirectories:")
        for name, size in big:
            print(f"  {_human(size):>10}  {name}")

    print(
        "\nTip: if 'site-packages' dominates and torch is installed, switch to "
        "CPU-only torch to shrink drastically:\n"
        "  pip uninstall -y torch torchvision torchaudio\n"
        "  pip install torch --index-url https://download.pytorch.org/whl/cpu"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
