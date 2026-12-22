"""Tests for bounded Faust processor caching, NumPy soft-limiter fast path, and stderr safety."""

from __future__ import annotations

import os
import threading
from typing import Any
from unittest.mock import patch

import dawdreamer as daw
import numpy as np
import pytest

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.faust_util import (
    FaustProcessorPool,
    clear_faust_processor_cache,
    get_faust_processor_cache_stats,
    make_faust_processor_quiet,
)
from vibewhl.core.timeline import NoteEvent, PitchBendEvent, Timeline
from vibewhl.fx.chain import _run_faust_de_esser
from vibewhl.fx.reverb import _run_faust_shimmer_reverb, shimmer_reverb
from vibewhl.fx.routing import sidechain_duck
from vibewhl.instruments.faust_sfx import SFX
from vibewhl.instruments.faust_synths import (
    SYNTH_PRESETS,
    Synth,
    _apply_numpy_soft_limiter,
    _is_standard_soft_limiter_effect,
)


def _tone(seconds: float = 0.25, freq: float = 440.0, amp: float = 0.5) -> AudioBuffer:
    n = round(seconds * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    wave = (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    return AudioBuffer(np.stack([wave, wave], axis=0))


def test_repeat_calls_reuse_cached_processors_across_all_faust_paths() -> None:
    """Repeat calls to Synth, SFX, shimmer_reverb, sidechain_duck, and de-esser avoid recompilation."""
    clear_faust_processor_cache()
    tl = Timeline(bpm=120.0)
    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100)]

    # 1. Synth.render (supersaw uses NumPy soft-limiter fast path -> only 1 compile total)
    synth = Synth("supersaw")
    a1 = synth.render(notes, timeline=tl, duration_seconds=0.3)
    stats_after_1 = get_faust_processor_cache_stats()
    assert stats_after_1["misses"] == 1
    assert stats_after_1["hits"] == 0

    a2 = synth.render(notes, timeline=tl, duration_seconds=0.3)
    stats_after_2 = get_faust_processor_cache_stats()
    assert stats_after_2["misses"] == 1
    assert stats_after_2["hits"] == 1
    np.testing.assert_allclose(a1.data, a2.data, atol=1e-6)

    # 2. SFX.render
    s1 = SFX.render("riser", duration_seconds=0.25)
    m_before = get_faust_processor_cache_stats()["misses"]
    h_before = get_faust_processor_cache_stats()["hits"]
    s2 = SFX.render("riser", duration_seconds=0.25)
    assert get_faust_processor_cache_stats()["misses"] == m_before
    assert get_faust_processor_cache_stats()["hits"] == h_before + 1
    np.testing.assert_allclose(s1.data, s2.data, atol=1e-6)

    # 3. shimmer_reverb (both shimmer and supermassive presets)
    tone = _tone(0.2)
    for preset in ("shimmer", "supermassive"):
        r1 = shimmer_reverb(tone, preset=preset, wet=0.5, dry=0.5)
        m_before = get_faust_processor_cache_stats()["misses"]
        h_before = get_faust_processor_cache_stats()["hits"]
        r2 = shimmer_reverb(tone, preset=preset, wet=0.5, dry=0.5)
        assert get_faust_processor_cache_stats()["misses"] == m_before
        assert get_faust_processor_cache_stats()["hits"] == h_before + 1
        np.testing.assert_allclose(r1.data, r2.data, atol=1e-6)

    # 4. sidechain_duck
    trig = _tone(0.2, freq=80.0, amp=0.8)
    d1 = sidechain_duck(tone, trig)
    m_before = get_faust_processor_cache_stats()["misses"]
    h_before = get_faust_processor_cache_stats()["hits"]
    d2 = sidechain_duck(tone, trig)
    assert get_faust_processor_cache_stats()["misses"] == m_before
    assert get_faust_processor_cache_stats()["hits"] == h_before + 1
    np.testing.assert_allclose(d1.data, d2.data, atol=1e-6)

    # 5. _run_faust_de_esser
    e1 = _run_faust_de_esser(tone, 6500.0, -20.0, 4.0, 2.0, 40.0)
    m_before = get_faust_processor_cache_stats()["misses"]
    h_before = get_faust_processor_cache_stats()["hits"]
    e2 = _run_faust_de_esser(tone, 6500.0, -20.0, 4.0, 2.0, 40.0)
    assert get_faust_processor_cache_stats()["misses"] == m_before
    assert get_faust_processor_cache_stats()["hits"] == h_before + 1
    np.testing.assert_allclose(e1.data, e2.data, atol=1e-6)


def test_all_86_presets_use_numpy_soft_limiter_and_match_faust_curve() -> None:
    """All 86 SYNTH_PRESETS detect the standard _soft_lim curve and match Faust within float32 tolerance."""
    assert len(SYNTH_PRESETS) == 86
    missing = [name for name, dsp in SYNTH_PRESETS.items() if not _is_standard_soft_limiter_effect(dsp)]
    assert missing == []

    # Compare NumPy fast path directly against compiled Faust _soft_lim across [-3.0, 3.0]
    dsp = """
import("stdfaust.lib");
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
process = _soft_lim, _soft_lim;
"""
    x = np.linspace(-3.0, 3.0, 4096, dtype=np.float32)
    stereo = np.stack([x, -0.75 * x], axis=0)
    eng = daw.RenderEngine(SAMPLE_RATE, 512)
    pb = eng.make_playback_processor("in", stereo)
    fx = make_faust_processor_quiet(eng, "soft_lim_ref")
    fx.set_dsp_string(dsp)
    fx.compile()
    eng.load_graph([(pb, []), (fx, ["in"])])
    eng.render(stereo.shape[1] / float(SAMPLE_RATE))
    faust_out = eng.get_audio().astype(np.float32)[:, : stereo.shape[1]]

    np_out = _apply_numpy_soft_limiter(stereo)
    max_err = float(np.max(np.abs(faust_out - np_out)))
    assert max_err < 1e-5, f"NumPy soft-limiter diverged from Faust by {max_err}"

    # Verify a preset render triggers only 1 compile (no second global effect compile)
    clear_faust_processor_cache()
    Synth("fm_bell").render(
        [NoteEvent(pitch=64, start_beat=0.0, duration_beats=0.25, velocity=110)],
        duration_seconds=0.2,
    )
    assert get_faust_processor_cache_stats()["misses"] == 1


def test_custom_global_effect_falls_back_to_cached_faust_path() -> None:
    """Custom DSP with non-standard global effect uses the cached Faust effect path and validates params."""
    custom_dsp = """
declare name "custom_fx_synth";
import("stdfaust.lib");
freq = hslider("freq", 440.0, 20.0, 20000.0, 0.01);
gain = hslider("gain", 0.5, 0.0, 1.0, 0.01);
gate = button("gate");
fx_gain = hslider("fx_gain", 0.5, 0.0, 2.0, 0.01);
env = en.adsr(0.005, 0.05, 0.8, 0.05, gate);
process = os.osc(freq) * env * gain * 0.4 <: _, _;
effect = *(fx_gain), *(fx_gain);
"""
    assert not _is_standard_soft_limiter_effect(custom_dsp)

    # Also verify modified _soft_lim formula is rejected by the fast path
    modified_soft_lim_dsp = custom_dsp.replace(
        "effect = *(fx_gain), *(fx_gain);",
        "_soft_lim(x) = ma.tanh(x * 0.5);\neffect = _soft_lim, _soft_lim;",
    )
    assert not _is_standard_soft_limiter_effect(modified_soft_lim_dsp)

    clear_faust_processor_cache()
    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.25, velocity=100)]
    s = Synth("custom_fx", dsp_code=custom_dsp, params={"fx_gain": 0.25})
    out1 = s.render(notes, duration_seconds=0.2)
    # 1 voice compile + 1 global effect compile = 2 misses
    assert get_faust_processor_cache_stats()["misses"] == 2
    assert get_faust_processor_cache_stats()["hits"] == 0

    out2 = s.render(notes, duration_seconds=0.2)
    assert get_faust_processor_cache_stats()["misses"] == 2
    assert get_faust_processor_cache_stats()["hits"] == 2
    np.testing.assert_allclose(out1.data, out2.data, atol=1e-6)

    # Verify standard _soft_lim fast path still raises ValueError on unknown param_automation key
    with pytest.raises(ValueError, match="has no Faust hslider parameter"):
        Synth("supersaw").render(
            notes,
            duration_seconds=0.2,
            param_automation={"nonexistent_slider": np.zeros(100, dtype=np.float32)},
        )


def test_expressive_4_voice_chord_compiles_voice_dsp_once() -> None:
    """A 4-voice expressive chord compiles the monophonic voice DSP once and reuses it for all 4 lanes."""
    clear_faust_processor_cache()
    tl = Timeline(bpm=120.0)
    chord = [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=95),
        NoteEvent(pitch=64, start_beat=0.0, duration_beats=0.5, velocity=95),
        NoteEvent(pitch=67, start_beat=0.0, duration_beats=0.5, velocity=95),
        NoteEvent(pitch=71, start_beat=0.0, duration_beats=0.5, velocity=95),
    ]
    bends = [PitchBendEvent(beat=0.0, semitones=0.0), PitchBendEvent(beat=0.5, semitones=1.5)]
    out = Synth("supersaw").render(chord, timeline=tl, duration_seconds=0.35, pitch_bends=bends)
    assert out.num_samples > 0
    assert float(np.max(np.abs(out.data))) > 0.05

    stats = get_faust_processor_cache_stats()
    # 4 lanes -> 1 miss (lane 0) + 3 hits (lanes 1..3), and 0 global effect compiles (NumPy fast path)
    assert stats["misses"] == 1
    assert stats["hits"] == 3


def test_stateful_reverb_silence_after_loud_impulse_has_zero_tail_bleed() -> None:
    """Repeating stateful shimmer/supermassive reverb on silence after an impulse produces zero bleed."""
    clear_faust_processor_cache()
    n = SAMPLE_RATE // 2
    impulse_arr = np.zeros((2, n), dtype=np.float32)
    impulse_arr[:, :256] = 0.9
    impulse = AudioBuffer(impulse_arr)
    silence = AudioBuffer.silence(n)

    for supermassive in (False, True):
        wet_impulse = _run_faust_shimmer_reverb(
            impulse,
            supermassive=supermassive,
            rt60_sec=6.0,
            shift_semitones=12.0,
            feedback=0.65,
            hp_hz=180.0,
            lp_hz=8500.0,
        )
        assert float(np.max(np.abs(wet_impulse))) > 0.05

        wet_silence = _run_faust_shimmer_reverb(
            silence,
            supermassive=supermassive,
            rt60_sec=6.0,
            shift_semitones=12.0,
            feedback=0.65,
            hp_hz=180.0,
            lp_hz=8500.0,
        )
        assert float(np.max(np.abs(wet_silence))) == 0.0

        # Also test via public shimmer_reverb() with delayed impulse (first 0.25s silent)
        delayed_arr = np.zeros((2, n), dtype=np.float32)
        delayed_arr[:, n // 2 : n // 2 + 128] = 0.8
        preset_name = "supermassive" if supermassive else "shimmer"
        out_delayed = shimmer_reverb(AudioBuffer(delayed_arr), preset=preset_name, wet=1.0, dry=0.0)
        assert float(np.max(np.abs(out_delayed.data[:, : n // 2 - 1]))) == 0.0


def test_cached_processor_resets_parameters_and_automations_between_renders() -> None:
    """Custom params and automations on one render never leak into a subsequent default render."""
    clear_faust_processor_cache()
    tl = Timeline(bpm=120.0)
    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100)]

    # Render 1: heavily muffled automated cutoff
    muffled = Synth("supersaw", params={"cutoff": 300.0}).render(
        notes,
        timeline=tl,
        duration_seconds=0.3,
        param_automation={"cutoff": np.full(round(0.3 * SAMPLE_RATE), 250.0, dtype=np.float32)},
    )
    # Render 2: default supersaw (reuses same compiled processor!)
    default_reused = Synth("supersaw").render(notes, timeline=tl, duration_seconds=0.3)
    assert get_faust_processor_cache_stats()["hits"] == 1

    # Render 3: fresh uncached default supersaw for ground truth
    clear_faust_processor_cache()
    default_fresh = Synth("supersaw").render(notes, timeline=tl, duration_seconds=0.3)

    assert float(np.max(np.abs(muffled.data - default_fresh.data))) > 0.05
    np.testing.assert_allclose(default_reused.data, default_fresh.data, atol=1e-6)


def test_lru_pool_eviction_caps_cache_size() -> None:
    """FaustProcessorPool enforces bounded LRU eviction when unique DSP strings exceed max_size."""
    pool = FaustProcessorPool(max_size=3)

    class _FakeProc:
        def __init__(self) -> None:
            self.num_voices = 0
            self.group_voices = False
            self.release_length = 0.0
            self.compile_count = 0

        def set_dsp_string(self, _dsp: str) -> None:
            pass

        def compile(self) -> None:
            self.compile_count += 1

        def get_parameters_description(self) -> list[dict[str, Any]]:
            return [{"name": "/test/gain", "value": 0.5}]

        def clear_midi(self) -> None:
            pass

        def set_parameter(self, _name: str, _val: float) -> None:
            pass

    class _FakeEngine:
        def __init__(self, _sr: int, _bs: int) -> None:
            pass

        def make_faust_processor(self, _name: str) -> _FakeProc:
            return _FakeProc()

    with patch("dawdreamer.RenderEngine", _FakeEngine):
        for i in range(3):
            with pool.lease(f"process = _ * {i};", name=f"p{i}", sample_rate=48000, block_size=512):
                pass
        assert pool.stats()["size"] == 3
        assert pool.stats()["evictions"] == 0

        # Refresh entry 0 so entry 1 becomes LRU
        with pool.lease("process = _ * 0;", name="p0", sample_rate=48000, block_size=512):
            pass
        assert pool.stats()["hits"] == 1

        # Insert entries 3 and 4 -> evicts entries 1 and 2, keeps 0, 3, 4
        for i in (3, 4):
            with pool.lease(f"process = _ * {i};", name=f"p{i}", sample_rate=48000, block_size=512):
                pass
        stats = pool.stats()
        assert stats["size"] == 3
        assert stats["evictions"] == 2

        # Entry 0 should still be a cache hit
        with pool.lease("process = _ * 0;", name="p0", sample_rate=48000, block_size=512):
            pass
        assert pool.stats()["hits"] == 2


def test_concurrent_stderr_stress_loses_zero_messages() -> None:
    """A 200-message concurrent stderr stress test loses 0 messages during Faust processor creation."""
    total_messages = 200
    r_fd, w_fd = os.pipe()
    saved_stderr_fd = os.dup(2)
    captured_chunks: list[bytes] = []

    def _reader() -> None:
        while True:
            chunk = os.read(r_fd, 4096)
            if not chunk:
                break
            captured_chunks.append(chunk)

    reader_thread = threading.Thread(target=_reader, daemon=True)
    reader_thread.start()

    try:
        os.dup2(w_fd, 2)
        os.close(w_fd)

        start_barrier = threading.Barrier(2)
        errors: list[BaseException] = []

        def _stderr_writer() -> None:
            try:
                start_barrier.wait(timeout=5.0)
                for idx in range(total_messages):
                    os.write(2, f"STDERR_MSG_{idx:03d}\n".encode())
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        def _faust_creator() -> None:
            try:
                eng = daw.RenderEngine(SAMPLE_RATE, 512)
                start_barrier.wait(timeout=5.0)
                for idx in range(60):
                    make_faust_processor_quiet(eng, f"concurrent_proc_{idx}")
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        t_write = threading.Thread(target=_stderr_writer)
        t_faust = threading.Thread(target=_faust_creator)
        t_write.start()
        t_faust.start()
        t_write.join(timeout=15.0)
        t_faust.join(timeout=15.0)
        assert not errors, f"Worker error: {errors}"
    finally:
        os.dup2(saved_stderr_fd, 2)
        os.close(saved_stderr_fd)
        reader_thread.join(timeout=5.0)
        os.close(r_fd)

    output = b"".join(captured_chunks).decode()
    lines = [line for line in output.splitlines() if line.startswith("STDERR_MSG_")]
    expected = [f"STDERR_MSG_{idx:03d}" for idx in range(total_messages)]
    assert lines == expected, f"Lost {total_messages - len(lines)} of {total_messages} stderr messages"
