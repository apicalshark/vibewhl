"""Tests for the bundled sound library and wavetables."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from vibewhl.assembly.presets import build_instrument_from_preset
from vibewhl.core.buffer import SAMPLE_RATE
from vibewhl.core.presets import Preset
from vibewhl.instruments import sample_library
from vibewhl.instruments.sample_library import (
    WAVETABLES_DIR,
    list_sample_categories,
    list_samples,
    list_wavetables,
    load_sample,
    load_wavetable,
    resolve_sample,
)
from vibewhl.instruments.wavetable import WavetableSynth


def test_sample_library_catalog_counts() -> None:
    cats = list_sample_categories()
    assert cats["drums"] >= 70
    assert cats["drumsynth"] >= 750
    assert cats["instruments"] >= 20
    assert cats["basses"] >= 15

    audio_entries = list_samples(kind="audio")
    ds_entries = list_samples(kind="drumsynth")
    assert len(audio_entries) >= 230
    assert len(ds_entries) >= 750


def test_sample_search_and_load_audio_sample() -> None:
    kicks = list_samples(category="drums", query="kick")
    assert len(kicks) > 0
    entry = resolve_sample("drums/kick01")
    assert entry.kind == "audio"

    buf = load_sample("drums/kick01")
    assert buf.sample_rate == SAMPLE_RATE
    assert buf.shape[0] == 2
    assert buf.num_samples > 1000
    assert buf.peak_dbfs() > -30.0


def test_sample_wavetables_decode_cleanly() -> None:
    names = list_wavetables()
    assert set(names) == {"moog", "saw", "sqr", "tri"}

    for name in names:
        mipmaps = load_wavetable(name)
        assert len(mipmaps) == 24
        assert mipmaps[0].shape == (2,)
        assert mipmaps[-1].shape == (6144,)
        assert np.all(np.isfinite(mipmaps[-1]))
        assert 0.5 < float(np.max(np.abs(mipmaps[-1]))) <= 1.05


def test_load_wavetable_rejects_traversal_and_absolute_paths(tmp_path: Path) -> None:
    outside_dir = tmp_path / "outside_wt"
    outside_dir.mkdir()
    wt_marker = outside_dir / "wt_marker.bin"
    wt_marker.write_bytes(b"\x00" * (20475 * 8))

    rel_traversal = os.path.relpath(wt_marker.with_suffix(""), WAVETABLES_DIR)
    abs_target = str(wt_marker.with_suffix(""))

    with pytest.raises(KeyError):
        load_wavetable(rel_traversal)
    with pytest.raises(KeyError):
        load_wavetable(abs_target)

    with pytest.raises((KeyError, ValueError, FileNotFoundError)):
        build_instrument_from_preset(
            Preset(name="t", kind="wavetable", instrument=rel_traversal)
        )
    with pytest.raises((KeyError, ValueError, FileNotFoundError)):
        build_instrument_from_preset(
            Preset(name="t", kind="wavetable", instrument=abs_target)
        )

    # Path-qualified in-root names like "./moog" and "./saw" still work
    assert len(load_wavetable("./moog")) == 24
    assert len(load_wavetable("./saw")) == 24
    synth = WavetableSynth(wavetable="./moog", wavetable_b="./saw", morph=0.5)
    assert synth._mipmaps_a is not None
    assert synth._mipmaps_b is not None


def test_load_wavetable_rejects_symlink_escaping_wavetables_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wt_dir = tmp_path / "wavetables"
    wt_dir.mkdir()
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"\x00" * (20475 * 8))
    (wt_dir / "escape.bin").symlink_to(outside)

    monkeypatch.setattr(sample_library, "WAVETABLES_DIR", wt_dir)
    load_wavetable.cache_clear()
    try:
        with pytest.raises(KeyError):
            load_wavetable("escape")
    finally:
        load_wavetable.cache_clear()


def test_resolve_sample_ambiguity_and_fuzzy_suggestions() -> None:
    with pytest.raises(
        ValueError, match=r"Ambiguous bundled sample 'drums/kick' matches \d+ sounds:"
    ):
        resolve_sample("drums/kick")

    with pytest.raises(
        KeyError,
        match=r"Bundled sample 'drums/kik01' not found\..*Did you mean:.*'drums/kick01'",
    ):
        resolve_sample("drums/kik01")

    with pytest.raises(
        KeyError,
        match=r"Bundled sample 'kik01' not found\..*Did you mean:.*'drums/kick01'",
    ):
        resolve_sample("kik01")
