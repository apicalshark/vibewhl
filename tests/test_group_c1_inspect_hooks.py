"""Tests for Phase 2 Group C Batch 1 (#21 inspect & #23 lazy hook bootstrapping)."""

from __future__ import annotations

import subprocess
import sys

import numpy as np

from vibewhl.assembly.session import Session
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.modulation import LFO
from vibewhl.instruments.drum_kit import DrumKit
from vibewhl.instruments.faust_synths import Synth
from vibewhl.instruments.rack import InstrumentRack
from vibewhl.instruments.sampler import BeatSlicer, SampleInstrument
from vibewhl.instruments.wavetable import WavetableSynth


def _short_buf() -> AudioBuffer:
    n = SAMPLE_RATE // 4
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    w = (0.3 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    return AudioBuffer(np.vstack([w, w]))


def test_instrument_inspect_overrides_are_read_only_and_deterministic() -> None:
    # DrumKit does not materialize lazy default pads on inspect()
    dk = DrumKit()
    assert len(dk._pad_configs) == 0
    dk_info = dk.inspect()
    assert len(dk._pad_configs) == 0
    assert dk_info["lazy_pad_count"] > 0
    assert dk_info["materialized_pad_count"] == 0
    assert dk_info == dk.inspect()

    # Synth zero-compile inspect
    syn = Synth("supersaw", num_voices=8)
    syn_info = syn.inspect()
    assert syn_info["preset"] == "supersaw"
    assert syn_info["num_voices"] == 8
    assert isinstance(syn_info["params"], dict)

    # WavetableSynth
    wt = WavetableSynth("moog", cutoff_hz=3200.0)
    wt_info = wt.inspect()
    assert wt_info["cutoff_hz"] == 3200.0
    assert wt_info["wavetable"] == "moog"

    # SampleInstrument & BeatSlicer
    buf = _short_buf()
    si = SampleInstrument(buf, root_note=64)
    si_info = si.inspect()
    assert si_info["root_note"] == 64
    assert si_info["num_samples"] == buf.num_samples

    bs = BeatSlicer(buf, num_slices=4, base_note=36)
    bs_info = bs.inspect()
    assert bs_info["base_note"] == 36
    assert bs_info["num_slices"] == 4

    # InstrumentRack recursive with cycle protection
    inner = InstrumentRack([syn], name="inner")
    outer = InstrumentRack([inner, wt], name="outer")
    rack_info = outer.inspect()
    assert rack_info["name"] == "outer"
    assert rack_info["layer_count"] == 2
    assert rack_info["layers"][0]["instrument"]["name"] == "inner"

    # Simulate cycle defensively
    inner.layers.append(outer.layers[0])  # inner -> inner cycle
    cycled = inner.inspect()
    assert cycled["layers"][-1]["instrument"].get("cycle") is True


def test_session_inspect_includes_modulators_master_strip_and_canonical_is_frozen() -> (
    None
):
    s = Session(bpm=124.0, bars=1, master_gain_db=-1.5, master_width=1.15)
    s.add_track("lead", audio=_short_buf())
    lfo = LFO(rate_hz=2.0)
    s.add_modulator("wobble", lfo)
    s.add_modulation("track:lead.pan", source=lfo, depth=0.3)

    info = s.inspect()
    assert info["master_gain_db"] == -1.5
    assert info["master_width"] == 1.15
    assert "wobble" in info["modulators"]
    assert info["modulators"]["wobble"]["class"] == "LFO"
    assert info["modulations"][0]["source_name"] == "wobble"
    assert info["modulations"][0]["source"] == "LFO"
    # Canonical is_frozen preserved alongside backward-compatible frozen key
    assert "is_frozen" in info["tracks"]["lead"]
    assert info["tracks"]["lead"]["frozen"] == info["tracks"]["lead"]["is_frozen"]

    txt = s.inspect_text()
    assert "Modulators: wobble(LFO)" in txt
    assert "wobble:LFO -> track:lead.pan" in txt
    assert "Master: gain=-1.5 dB, width=1.15" in txt


def test_lazy_hook_bootstrapping_from_cold_leaf_imports() -> None:
    # 1. Importing vibewhl.theory alone does not import vibewhl.core
    code_theory = (
        "import sys; from vibewhl.theory import Chord; "
        "assert 'vibewhl.core' not in sys.modules; print('OK')"
    )
    proc1 = subprocess.run(
        [sys.executable, "-c", code_theory], capture_output=True, text=True, check=False
    )
    assert proc1.returncode == 0, proc1.stderr

    # 2. Importing FXStageSpec from vibewhl.core.presets lazily validates via fx hooks
    code_presets = (
        "import sys; from vibewhl.core.presets import FXStageSpec; "
        "assert 'vibewhl.fx' not in sys.modules; "
        "spec = FXStageSpec(type='gain', params={'gain_db': -3.0}); "
        "assert spec.type == 'gain'; print('OK')"
    )
    proc2 = subprocess.run(
        [sys.executable, "-c", code_presets],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc2.returncode == 0, proc2.stderr

    # 3. Direct leaf import of core._hooks triggers lazy bootstrap on demand
    code_hooks = (
        "from vibewhl.core._hooks import get_export_handler, get_sample_library_handlers; "
        "assert callable(get_export_handler()); "
        "assert len(get_sample_library_handlers()) == 3; print('OK')"
    )
    proc3 = subprocess.run(
        [sys.executable, "-c", code_hooks], capture_output=True, text=True, check=False
    )
    assert proc3.returncode == 0, proc3.stderr
