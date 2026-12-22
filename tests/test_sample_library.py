"""Tests for the bundled sound library and wavetables."""

from __future__ import annotations

import numpy as np
import pytest

from vibewhl.core.buffer import SAMPLE_RATE
from vibewhl.instruments.sample_library import (
    list_sample_categories,
    list_samples,
    list_wavetables,
    load_sample,
    load_wavetable,
    resolve_sample,
)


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


def test_resolve_sample_ambiguity_and_fuzzy_suggestions() -> None:
    with pytest.raises(
        ValueError, match=r"Ambiguous bundled sample 'drums/kick' matches \d+ sounds:"
    ):
        resolve_sample("drums/kick")

    with pytest.raises(KeyError, match=r"Bundled sample 'drums/kik01' not found\..*Did you mean:.*'drums/kick01'"):
        resolve_sample("drums/kik01")

    with pytest.raises(KeyError, match=r"Bundled sample 'kik01' not found\..*Did you mean:.*'drums/kick01'"):
        resolve_sample("kik01")

