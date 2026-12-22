"""Smoke test that executes the README.md Quickstart block end-to-end."""

from __future__ import annotations

import re
import runpy
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
README_PATH = REPO_ROOT / "README.md"

_QUICKSTART_HEADING_RE = re.compile(r"^##\s+Quickstart\s*$", re.MULTILINE)
_NEXT_H2_RE = re.compile(r"^##\s+", re.MULTILINE)
_PYTHON_FENCE_RE = re.compile(r"^```python[ \t]*\n(.*?)^```[ \t]*$", re.MULTILINE | re.DOTALL)


def extract_quickstart_code(markdown: str) -> str:
    """Extract the Python fenced code block under the ``## Quickstart`` heading."""
    heading_match = _QUICKSTART_HEADING_RE.search(markdown)
    if heading_match is None:
        raise ValueError("Missing '## Quickstart' heading in README.md")

    section_start = heading_match.end()
    next_heading = _NEXT_H2_RE.search(markdown, section_start)
    section = markdown[section_start : next_heading.start() if next_heading else len(markdown)]

    fence_match = _PYTHON_FENCE_RE.search(section)
    if fence_match is None:
        raise ValueError("Missing ```python fenced code block under '## Quickstart' in README.md")

    code = fence_match.group(1)
    if not code.strip():
        raise ValueError("Empty ```python fenced code block under '## Quickstart' in README.md")
    return code


def _assert_nonzero_stereo_wav(path: Path) -> None:
    assert path.is_file(), f"Expected WAV file to exist: {path}"
    data, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    assert sample_rate == 48000, f"Expected 48000 Hz sample rate for {path}, got {sample_rate}"
    assert data.shape[0] > 0, f"Expected non-empty audio frames in {path}"
    assert data.shape[1] == 2, f"Expected stereo audio in {path}, got {data.shape[1]} channels"
    assert np.all(np.isfinite(data)), f"Non-finite samples found in {path}"
    peak = float(np.max(np.abs(data)))
    assert peak > 1e-4, f"Expected non-zero audio in {path}, got peak={peak}"


def test_extract_quickstart_code_fails_when_heading_missing() -> None:
    with pytest.raises(ValueError, match="## Quickstart"):
        extract_quickstart_code("# Title\n\n```python\nprint('hi')\n```\n")


def test_extract_quickstart_code_fails_when_python_block_missing() -> None:
    md = "## Quickstart\n\nNo python block here.\n\n## Next Section\n\n```python\nprint('later')\n```\n"
    with pytest.raises(ValueError, match="```python"):
        extract_quickstart_code(md)


def test_readme_quickstart_renders_mix_and_stems(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    markdown = README_PATH.read_text(encoding="utf-8")
    code = extract_quickstart_code(markdown)

    script_path = tmp_path / "quickstart.py"
    script_path.write_text(code, encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(script_path), run_name="__main__")

    out_dir = tmp_path / "outputs" / "quickstart"
    mix_path = out_dir / "mix.wav"
    _assert_nonzero_stereo_wav(mix_path)

    stems_dir = out_dir / "stems"
    expected_stems = ("drums", "pad", "bass", "riser")
    for stem_name in expected_stems:
        _assert_nonzero_stereo_wav(stems_dir / f"{stem_name}.wav")
