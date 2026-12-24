"""Deterministic pytest file sharding helper for CI.

Partitions ``tests/test_*.py`` across ``--total`` shards with zero overlap and
zero omissions while keeping heavy ``librosa`` and ``soundfont`` test groups
balanced across shards.
"""

from __future__ import annotations

import argparse
from pathlib import Path

_LIBROSA_MODULES = frozenset(
    {
        "test_amp_vocal_character_fx.py",
        "test_beat_warping.py",
        "test_elastic_audio_warp.py",
        "test_musical_analysis.py",
        "test_reverse_engineer.py",
        "test_sampler_and_slicer.py",
        "test_studio_diagnostics.py",
        "test_transcription_and_audio_groove.py",
    }
)

_SOUNDFONT_MODULES = frozenset(
    {
        "test_instruments.py",
        "test_starter_sfz_audio_audit.py",
        "test_starter_sfz_and_assets.py",
        "test_sfz.py",
        "test_sfz_registry.py",
        "test_studio_bundle.py",
    }
)


def select_shard_files(tests_dir: Path, shard: int, total: int) -> list[Path]:
    """Return the deterministic sorted list of test files for *shard* of *total*."""
    if total < 1:
        raise ValueError(f"total must be >= 1, got {total}")
    if not (1 <= shard <= total):
        raise ValueError(f"shard must be in 1..{total}, got {shard}")

    all_files = sorted(tests_dir.glob("test_*.py"), key=lambda p: p.name)
    buckets: list[list[Path]] = [[] for _ in range(total)]

    remaining: list[Path] = []
    for path in all_files:
        if path.name in _LIBROSA_MODULES:
            buckets[0].append(path)
        elif path.name in _SOUNDFONT_MODULES:
            buckets[1 % total].append(path)
        else:
            remaining.append(path)

    for idx, path in enumerate(remaining):
        buckets[idx % total].append(path)

    return sorted(buckets[shard - 1], key=lambda p: p.name)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, required=True, help="1-based shard index")
    parser.add_argument(
        "--total", type=int, required=True, help="Total number of shards"
    )
    parser.add_argument(
        "--tests-dir",
        type=Path,
        default=Path("tests"),
        help="Path to the tests directory (default: tests)",
    )
    args = parser.parse_args(argv)
    for path in select_shard_files(args.tests_dir, args.shard, args.total):
        print(path.as_posix())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
