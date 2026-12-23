"""Tests for expanded built-in Faust synths and WavetableSynth."""

from __future__ import annotations

import numpy as np
import pytest

from vibewhl.core.buffer import SAMPLE_RATE
from vibewhl.core.timeline import NoteEvent, Timeline
from vibewhl.fx.effects import (
    _rbj_section_coeffs,
    _timevarying_biquad_kernel,
    _timevarying_biquad_run,
)
from vibewhl.instruments.faust_synths import SYNTH_PRESETS, Synth
from vibewhl.instruments.wavetable import (
    WavetableSynth,
    _apply_resonant_lowpass,
    _pad_cyclic_table,
    _sample_table,
)

NEW_SYNTH_PRESETS = [
    # vibewhl catalog
    "sub_bass",
    "dark_pad",
    "synth_strings",
    "music_box",
    "analog_brass",
    "fm_bass",
    "marimba",
    "kalimba",
    "chiptune",
    "glass_pad",
    "saw_lead",
    # classic synths
    "triple_osc",
    "organic",
    "nes",
    "sid",
    "monstro",
    "bit_invader",
]


@pytest.mark.parametrize("preset", NEW_SYNTH_PRESETS)
def test_new_faust_synth_preset_compiles_and_renders(preset: str) -> None:
    assert preset in SYNTH_PRESETS
    tl = Timeline(bpm=120.0)
    notes = [
        NoteEvent(pitch=48, start_beat=0.0, duration_beats=1.0, velocity=100),
        NoteEvent(pitch=55, start_beat=0.5, duration_beats=1.0, velocity=100),
    ]
    buf = Synth(preset).render(notes, timeline=tl, duration_beats=2.0)
    assert buf.sample_rate == SAMPLE_RATE
    assert buf.num_samples == tl.beats_to_samples(2.0)
    assert np.all(np.isfinite(buf.data))
    assert buf.peak_dbfs() > -45.0, f"Silent render for synth preset '{preset}'"


def test_vibe_daw_preset_aliases_resolve() -> None:
    for alias in (
        "epiano",
        "pluck_guitar",
        "bass808",
        "reese",
        "pad",
        "strings",
        "bell",
        "lead",
        "choir",
    ):
        assert alias in SYNTH_PRESETS


def test_sample_wavetable_synth_morph_and_render() -> None:
    tl = Timeline(bpm=120.0)
    notes = [
        NoteEvent(pitch=48, start_beat=0.0, duration_beats=1.5, velocity=110),
        NoteEvent(pitch=52, start_beat=0.0, duration_beats=1.5, velocity=100),
        NoteEvent(pitch=55, start_beat=0.0, duration_beats=1.5, velocity=100),
    ]
    wt = WavetableSynth("moog", wavetable_b="saw", morph=0.4, unison_detune_cents=12.0)
    buf = wt.render(notes, timeline=tl, duration_beats=2.0)
    assert buf.sample_rate == SAMPLE_RATE
    assert buf.num_samples == tl.beats_to_samples(2.0)
    assert buf.peak_dbfs() > -25.0


def _sideband_snr_db(
    sig: np.ndarray,
    center_hz: float,
    *,
    half_width_hz: float = 12.0,
    bg_span_hz: float = 60.0,
) -> float:
    """Measure narrowband peak SNR (dB) around `center_hz` relative to adjacent local floor."""
    n = sig.size
    win = np.hanning(n)
    mag = np.abs(np.fft.rfft(sig.astype(np.float64) * win)) + 1e-15
    freqs = np.fft.rfftfreq(n, 1.0 / SAMPLE_RATE)
    peak_mask = np.abs(freqs - center_hz) <= half_width_hz
    bg_mask = (np.abs(freqs - center_hz) > half_width_hz) & (
        np.abs(freqs - center_hz) <= bg_span_hz
    )
    peak_val = float(np.max(mag[peak_mask]))
    floor_val = float(np.median(mag[bg_mask]))
    return float(20.0 * np.log10(peak_val / floor_val))


def test_wavetable_resonant_filter_sweep_has_no_zipper_sidebands() -> None:
    """Per-sample biquad sweep eliminates 375 Hz (128-sample block) zipper sidebands."""
    n = SAMPLE_RATE
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    f0 = 1000.0
    sine = (0.5 * np.sin(2.0 * np.pi * f0 * t)).astype(np.float32)
    stereo = np.vstack([sine, sine])
    fc_curve = np.geomspace(5000.0, 350.0, n)

    out = _apply_resonant_lowpass(stereo, fc_curve, resonance_q=10.0)
    assert out.shape == stereo.shape
    assert out.dtype == np.float32
    assert np.all(np.isfinite(out))

    # Block stepping at 128 samples injects strong sidebands at f0 +/- 375 Hz.
    for sb_hz in (f0 - 375.0, f0 + 375.0):
        snr = _sideband_snr_db(out[0], sb_hz)
        assert snr < 12.0, (
            f"Detected 375 Hz zipper sideband at {sb_hz} Hz: {snr:.1f} dB SNR"
        )

    # Max resonance (Q=14.0) and mismatched cutoff_curve_hz lengths remain finite and well-shaped.
    out_max_q = _apply_resonant_lowpass(stereo, fc_curve, resonance_q=14.0)
    assert np.all(np.isfinite(out_max_q))
    out_short = _apply_resonant_lowpass(stereo, fc_curve[: n // 2], resonance_q=8.0)
    out_long = _apply_resonant_lowpass(
        stereo, np.concatenate([fc_curve, fc_curve[:100]]), resonance_q=8.0
    )
    assert out_short.shape == stereo.shape and np.all(np.isfinite(out_short))
    assert out_long.shape == stereo.shape and np.all(np.isfinite(out_long))

    # Python fallback kernel matches JIT-compiled _timevarying_biquad_run.
    small_n = 256
    coeffs = _rbj_section_coeffs(fc_curve[:small_n], 0, 10.0)
    stacked = tuple(c[np.newaxis, :] for c in coeffs)
    jit_y = _timevarying_biquad_run(stereo[:, :small_n], stacked)
    py_y = _timevarying_biquad_kernel(
        np.ascontiguousarray(stereo[:, :small_n], dtype=np.float64),
        *[np.ascontiguousarray(c, dtype=np.float64) for c in stacked],
    )
    assert np.allclose(jit_y, py_y, atol=1e-12)


def test_wavetable_synth_resonant_envelope_and_mod_sweeps() -> None:
    """WavetableSynth renders finite, non-silent audio under high-Q envelope and cutoff sweeps."""
    tl = Timeline(bpm=120.0)
    notes = [NoteEvent(pitch=48, start_beat=0.0, duration_beats=2.0, velocity=110)]
    wt = WavetableSynth(
        "saw",
        cutoff_hz=300.0,
        resonance=14.0,
        env_amount=4.0,
        flt_attack_s=0.01,
        flt_decay_s=0.4,
        flt_sustain=0.05,
    )
    buf = wt.render(notes, timeline=tl, duration_beats=2.5)
    assert np.all(np.isfinite(buf.data))
    assert buf.peak_dbfs() > -30.0

    mod_curve = np.geomspace(4500.0, 250.0, tl.beats_to_samples(2.5), dtype=np.float32)
    buf_mod = wt.render(
        notes,
        timeline=tl,
        duration_beats=2.5,
        param_automation={"cutoff_hz": mod_curve},
    )
    assert np.all(np.isfinite(buf_mod.data))
    assert buf_mod.peak_dbfs() > -30.0


def _reference_sample_table(table: np.ndarray, phase: np.ndarray) -> np.ndarray:
    """Reference double-modulo wavetable linear interpolation."""
    n = table.size
    pos = (phase % 1.0) * n
    idx0 = np.floor(pos).astype(np.int64) % n
    idx1 = (idx0 + 1) % n
    frac = (pos - np.floor(pos)).astype(np.float32)
    return table[idx0] * (1.0 - frac) + table[idx1] * frac


@pytest.mark.parametrize("table_len", [2, 3, 5, 7, 12, 96, 256, 6144])
def test_sample_table_wraparound_negative_boundary_and_non_pow2(table_len: int) -> None:
    """_sample_table matches reference interpolation across wraparound, negative, and boundary phases."""
    rng = np.random.default_rng(1000 + table_len)
    table = rng.uniform(-1.0, 1.0, size=table_len).astype(np.float32)
    padded = _pad_cyclic_table(table)
    assert padded.size == table_len + 1
    assert padded.dtype == np.float32
    assert padded[-1] == table[0]

    edge_phases = np.array(
        [
            0.0,
            -0.0,
            1.0,
            2.0,
            -1.0,
            -0.25,
            -1.37,
            -1e-6,
            -1e-12,
            -1e-16,
            -1e-17,  # IEEE-754: (-1e-17) % 1.0 == 1.0
            (table_len - 0.5) / table_len,
            (table_len - 0.25) / table_len,
            (table_len - 1e-6) / table_len,
            np.nextafter(1.0, 0.0),
            1.0 - 1e-15,
            1.0 - 1e-7,
            1.0 + 1e-15,
        ],
        dtype=np.float64,
    )
    sweep_phases = np.linspace(-2.5, 3.5, 513, dtype=np.float64)
    phases = np.concatenate([edge_phases, sweep_phases])

    expected = _reference_sample_table(table, phases)
    out_unpadded = _sample_table(table, phases)
    out_padded = _sample_table(padded, phases, padded=True)

    assert out_unpadded.dtype == np.float32
    assert out_padded.dtype == np.float32
    assert np.all(np.isfinite(out_unpadded))
    assert np.all(np.isfinite(out_padded))
    assert np.allclose(out_unpadded, expected, atol=1e-6)
    assert np.allclose(out_padded, expected, atol=1e-6)
    assert np.array_equal(out_unpadded, out_padded)

    # Exact wraparound checks at 0.0, 1.0, and tiny negative phase rounding to 1.0
    assert out_padded[0] == pytest.approx(float(table[0]), abs=1e-6)
    assert out_padded[2] == pytest.approx(float(table[0]), abs=1e-6)
    assert out_padded[10] == pytest.approx(float(table[0]), abs=1e-6)

    # float32 tiny negative phases that round % 1.0 to 1.0 must also stay in bounds
    f32_edge = np.array(
        [-1e-9, -1e-8, np.nextafter(np.float32(1.0), np.float32(0.0))],
        dtype=np.float32,
    )
    out_f32 = _sample_table(padded, f32_edge, padded=True)
    assert out_f32.dtype == np.float32
    assert np.all(np.isfinite(out_f32))
    assert np.allclose(out_f32, _reference_sample_table(table, f32_edge), atol=1e-6)
    assert np.allclose(out_f32[:2], float(table[0]), atol=1e-6)


def test_wavetable_synth_render_parity_with_reference_and_cached_center_osc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """WavetableSynth.render matches reference interpolation and evaluates center osc once per voice."""
    from vibewhl.instruments import wavetable as wt_mod

    tl = Timeline(bpm=120.0)
    notes = [
        NoteEvent(pitch=48, start_beat=0.0, duration_beats=1.0, velocity=110),
        NoteEvent(pitch=64, start_beat=0.25, duration_beats=0.75, velocity=95),
        NoteEvent(pitch=79, start_beat=0.5, duration_beats=0.5, velocity=100),
    ]
    n_samples = tl.beats_to_samples(1.5)
    morph_curve = np.linspace(0.0, 1.0, n_samples, dtype=np.float32)

    cases: list[tuple[str, WavetableSynth, dict[str, np.ndarray] | None, int]] = [
        (
            "single",
            WavetableSynth("saw", unison_detune_cents=12.0, cutoff_hz=3800.0),
            None,
            3,
        ),
        (
            "morphed_static",
            WavetableSynth(
                "moog", wavetable_b="saw", morph=0.45, unison_detune_cents=10.0
            ),
            None,
            6,
        ),
        (
            "morphed_auto",
            WavetableSynth(
                "moog", wavetable_b="tri", morph=0.0, unison_detune_cents=14.0
            ),
            {"morph": morph_curve},
            6,
        ),
    ]

    orig_sample_table = wt_mod._sample_table

    for label, synth, auto, expected_calls_per_voice in cases:
        # Unpadded mipmaps contract remains intact
        assert synth._mipmaps_a is not None
        if synth._mipmaps_b is not None:
            assert all(
                synth._padded_mipmaps_b[id(t)].size == t.size + 1  # type: ignore[index]
                for t in synth._mipmaps_b
            )

        call_count = 0

        def counting_sample_table(
            table: np.ndarray,
            phase: np.ndarray,
            *,
            padded: bool = False,
        ) -> np.ndarray:
            nonlocal call_count
            call_count += 1
            return orig_sample_table(table, phase, padded=padded)

        monkeypatch.setattr(wt_mod, "_sample_table", counting_sample_table)
        opt_buf = synth.render(
            notes, timeline=tl, duration_beats=1.5, param_automation=auto
        )
        assert call_count == len(notes) * expected_calls_per_voice, (
            f"{label}: expected {len(notes) * expected_calls_per_voice} _sample_table calls, got {call_count}"
        )

        def ref_sample_wrapper(
            table: np.ndarray,
            phase: np.ndarray,
            *,
            padded: bool = False,
        ) -> np.ndarray:
            unpadded = table[:-1] if padded else table
            return _reference_sample_table(unpadded, phase)

        monkeypatch.setattr(wt_mod, "_sample_table", ref_sample_wrapper)
        ref_buf = synth.render(
            notes, timeline=tl, duration_beats=1.5, param_automation=auto
        )
        monkeypatch.setattr(wt_mod, "_sample_table", orig_sample_table)

        assert opt_buf.data.shape == ref_buf.data.shape
        assert opt_buf.data.dtype == np.float32
        assert np.allclose(opt_buf.data, ref_buf.data, atol=1e-5), (
            f"{label}: max abs diff {float(np.max(np.abs(opt_buf.data - ref_buf.data)))}"
        )
