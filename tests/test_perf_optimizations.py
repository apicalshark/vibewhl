"""Regression and parity tests for the bundled rendering performance optimizations (#1-#11)."""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy import signal

from vibewhl.assembly.session import MixVariant, Session
from vibewhl.core.analysis import analyze_stems
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.dsp import (
    _asymmetric_ar_envelope_blocks,
    _decoupled_ar_envelope_blocks,
    _get_jit_kernel,
    safe_sosfilt,
)
from vibewhl.core.freeze import (
    _hash_file_content,
    clear_file_hash_cache,
    serialize_instrument_state,
)
from vibewhl.core.pattern import Pattern
from vibewhl.core.playlist import PatternClip
from vibewhl.core.timeline import NoteEvent
from vibewhl.fx._master_dsp import _causal_ar_envelope
from vibewhl.fx.chain import FXChain
from vibewhl.fx.spatial import (
    _binaural_pan_modulated,
    _fractional_delay_1d,
    binaural_orbit,
)
from vibewhl.fx.spectral import (
    spectral_blur,
    spectral_freeze,
    spectral_gate,
    spectral_resonator,
)
from vibewhl.fx.vocal_dsp import (
    _attack_release_envelope_blocks,
    _upsample_block_envelope,
    pitch_correct,
    vocal_harmonizer,
)
from vibewhl.instruments._wavetable_bank import WavetableBank
from vibewhl.instruments.granular import GranularSynth
from vibewhl.instruments.spectral_synth import (
    SpectralSynth,
    _additive_bank_const_kernel,
    _additive_bank_mod_kernel,
    _additive_bank_numpy_fallback,
)
from vibewhl.instruments.wavetable import _sample_table


def _sine_buffer(freq: float = 440.0, duration_s: float = 0.25) -> AudioBuffer:
    n = int(SAMPLE_RATE * duration_s)
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    w = (0.3 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    return AudioBuffer(np.stack([w, w * 0.8], axis=0))


# ---------------------------------------------------------------------------
# #1 WavetableBank modulated lookup
# ---------------------------------------------------------------------------


def test_wavetable_bank_bilinear_fast_path_matches_fallback_and_handles_empty() -> None:
    n_tbl = 128
    x = np.linspace(0.0, 2.0 * np.pi, n_tbl, endpoint=False, dtype=np.float32)
    frames = [(np.sin((k + 1) * x).astype(np.float32),) for k in range(8)]
    bank = WavetableBank(frames, name="test_bank")

    # Empty phase
    empty_out = bank.sample_at(
        np.empty(0, dtype=np.float64),
        440.0,
        np.empty(0, dtype=np.float32),
        lambda mips, _f: mips[0],
        _sample_table,
    )
    assert empty_out.shape == (0,)
    assert empty_out.dtype == np.float32

    phase = np.linspace(0.0, 11.7, 4096, dtype=np.float64)
    position = np.linspace(0.0, 1.0, 4096, dtype=np.float32)

    fast = bank.sample_at(
        phase, 440.0, position, lambda mips, _f: mips[0], _sample_table
    )

    # Custom wrapper (lacks _is_standard_periodic_linear) forces masked-slice fallback
    seen_lengths: list[int] = []

    def custom_sample(
        tbl: np.ndarray, ph: np.ndarray, *, padded: bool = False
    ) -> np.ndarray:
        seen_lengths.append(int(ph.size))
        return _sample_table(tbl, ph, padded=padded)

    fallback = bank.sample_at(
        phase, 440.0, position, lambda mips, _f: mips[0], custom_sample
    )
    np.testing.assert_allclose(fast, fallback, atol=1e-6)
    # Masked-slice fallback should only evaluate active subsets, not full 4096 per frame
    assert all(length < phase.size for length in seen_lengths)


# ---------------------------------------------------------------------------
# #2 Vocal harmonizer & pitch correction
# ---------------------------------------------------------------------------


def test_vocal_harmonizer_and_pitch_correct_deterministic() -> None:
    buf = _sine_buffer(220.0, duration_s=0.35)
    h1 = vocal_harmonizer(buf, voices=[4.0, 7.0], mode="chromatic", mix=0.6)
    h2 = vocal_harmonizer(buf, voices=[4.0, 7.0], mode="chromatic", mix=0.6)
    assert h1.shape == buf.shape
    assert np.all(np.isfinite(h1.data))
    np.testing.assert_array_equal(h1.data, h2.data)

    p1 = pitch_correct(buf, key="C", scale="major", retune_speed=0.8)
    assert p1.shape == buf.shape
    assert np.all(np.isfinite(p1.data))


# ---------------------------------------------------------------------------
# #3 Parallel stem diagnostics
# ---------------------------------------------------------------------------


def test_analyze_stems_parallel_matches_sequential_and_disambiguates_buses() -> None:
    stems = {
        "kick": _sine_buffer(60.0, 0.25),
        "bass": _sine_buffer(110.0, 0.25),
        "lead": _sine_buffer(880.0, 0.25),
        "pad": _sine_buffer(330.0, 0.25),
    }
    buses = {
        "lead": _sine_buffer(440.0, 0.25),  # collides with track name -> "bus:lead"
        "drums": _sine_buffer(80.0, 0.25),
    }
    seq_rep, seq_mask = analyze_stems(stems, bus_stems=buses, max_workers=1)
    par_rep, par_mask = analyze_stems(stems, bus_stems=buses, max_workers=4)

    assert list(seq_rep.keys()) == list(par_rep.keys())
    assert "bus:lead" in par_rep
    assert "drums" in par_rep
    for k in seq_rep:
        assert seq_rep[k].to_dict() == par_rep[k].to_dict()
    assert [m.to_dict() for m in seq_mask] == [m.to_dict() for m in par_mask]


# ---------------------------------------------------------------------------
# #4 SpectralSynth additive kernels
# ---------------------------------------------------------------------------


def test_spectral_synth_additive_kernels_match_numpy_reference() -> None:
    voice_n = 8192
    f0 = 220.0
    dphi_base = 2.0 * np.pi * f0 / float(SAMPLE_RATE)
    act_amps = np.array([1.0, 0.5, 0.25, 0.125], dtype=np.float64)
    act_ratios = np.array([1.0, 2.01, 3.03, 4.08], dtype=np.float64)
    act_signs = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float64)

    phase_const = np.arange(1, voice_n + 1, dtype=np.float64) * dphi_base
    ref_l = np.zeros(voice_n, dtype=np.float64)
    ref_r = np.zeros(voice_n, dtype=np.float64)
    _additive_bank_numpy_fallback(
        ref_l, ref_r, phase_const, act_amps, act_ratios, act_signs
    )

    out_l = np.zeros(voice_n, dtype=np.float64)
    out_r = np.zeros(voice_n, dtype=np.float64)
    const_k = _get_jit_kernel(_additive_bank_const_kernel)
    const_k(out_l, out_r, act_amps, act_ratios, act_signs, dphi_base, voice_n)
    np.testing.assert_allclose(out_l, ref_l, atol=1e-5)
    np.testing.assert_allclose(out_r, ref_r, atol=1e-5)

    # Modulated pitch path
    pb_semi = 0.5 * np.sin(np.linspace(0.0, 4.0 * np.pi, voice_n, dtype=np.float64))
    phase_mod = np.cumsum(
        2.0 * np.pi * (f0 * np.power(2.0, pb_semi / 12.0)) / float(SAMPLE_RATE)
    )
    ref_ml = np.zeros(voice_n, dtype=np.float64)
    ref_mr = np.zeros(voice_n, dtype=np.float64)
    _additive_bank_numpy_fallback(
        ref_ml, ref_mr, phase_mod, act_amps, act_ratios, act_signs
    )

    out_ml = np.zeros(voice_n, dtype=np.float64)
    out_mr = np.zeros(voice_n, dtype=np.float64)
    mod_k = _get_jit_kernel(_additive_bank_mod_kernel)
    mod_k(out_ml, out_mr, phase_mod, act_amps, act_ratios, act_signs)
    np.testing.assert_allclose(out_ml, ref_ml, atol=1e-6)
    np.testing.assert_allclose(out_mr, ref_mr, atol=1e-6)

    # End-to-end SpectralSynth render check
    synth = SpectralSynth(preset="glass_pad")
    buf = synth.render(
        [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100)],
        duration_seconds=0.4,
    )
    assert buf.shape == (2, int(0.4 * SAMPLE_RATE))
    assert float(np.max(np.abs(buf.data))) > 1e-3


# ---------------------------------------------------------------------------
# #5 Spectral FX vectorization & chunked STFT
# ---------------------------------------------------------------------------


def test_spectral_fx_vectorized_processors_finite_and_deterministic() -> None:
    buf = _sine_buffer(440.0, duration_s=0.35)
    for fn, kwargs in [
        (spectral_freeze, {"position": 0.3, "mix": 1.0}),
        (spectral_blur, {"time_blur": 0.6, "freq_blur": 0.4, "mix": 0.8}),
        (spectral_resonator, {"resonance": 0.8, "decay": 0.5, "mix": 0.7}),
        (spectral_gate, {"threshold_db": -30.0, "mix": 1.0}),
    ]:
        out1 = fn(buf, **kwargs)
        out2 = fn(buf, **kwargs)
        assert out1.shape == buf.shape
        assert np.all(np.isfinite(out1.data))
        np.testing.assert_array_equal(out1.data, out2.data)


# ---------------------------------------------------------------------------
# #6 Spatial FX scalar delay & chunked block-boundary continuity
# ---------------------------------------------------------------------------


def test_spatial_scalar_delay_accuracy_and_orbit_continuity() -> None:
    n = 1024
    x = np.sin(np.linspace(0.0, 12.0 * np.pi, n, dtype=np.float64))
    for d in (0.0, 5.0, 12.37, 2000.0):
        scalar_out = _fractional_delay_1d(x, d)
        arr_out = _fractional_delay_1d(x, np.full(n, d, dtype=np.float64))
        np.testing.assert_allclose(scalar_out, arr_out, atol=1e-6)

    # Multi-block binaural_orbit (> 2 blocks of 4096) has no block-boundary clicks
    buf = _sine_buffer(220.0, duration_s=0.3)  # 14,400 samples > 3 * 4096
    orb = binaural_orbit(buf, rate_hz=1.5, radius_x_m=1.5, radius_y_m=1.5)
    assert orb.shape == buf.shape
    assert np.all(np.isfinite(orb.data))
    # Check max sample jump around block boundaries 4096 and 8192
    for boundary in (4096, 8192):
        jump = float(np.max(np.abs(orb.data[:, boundary] - orb.data[:, boundary - 1])))
        assert jump < 0.05, (
            f"Discontinuity detected at block boundary {boundary}: {jump}"
        )

    # Modulated binaural_pan matches shape & finiteness
    az = np.linspace(-90.0, 90.0, buf.num_samples, dtype=np.float32)
    el = np.zeros(buf.num_samples, dtype=np.float32)
    dist = np.full(buf.num_samples, 1.5, dtype=np.float32)
    pan_out = _binaural_pan_modulated(
        buf, azimuth_curve=az, elevation_curve=el, distance_curve=dist
    )
    assert pan_out.shape == buf.shape
    assert np.all(np.isfinite(pan_out.data))


# ---------------------------------------------------------------------------
# #7 4x oversampled Faust synths: zero "Steal release voice" & determinism
# ---------------------------------------------------------------------------


def test_4x_oversampled_synths_zero_steal_release_voice_logs_and_deterministic() -> (
    None
):
    code = (
        "import numpy as np\n"
        "from vibewhl.core.timeline import NoteEvent, Timeline\n"
        "from vibewhl.instruments.parameterized_synths import FMSynth, SubtractiveSynth\n"
        "tl = Timeline(tempo_bpm=120.0)\n"
        "notes = [\n"
        "    NoteEvent(pitch=p, start_beat=b * 1.0, duration_beats=0.8, velocity=95)\n"
        "    for b in range(4) for p in (60, 64, 67, 71)\n"
        "]\n"
        "for inst in (FMSynth(preset='epiano'), SubtractiveSynth(preset='analog_bass', unison_voices=2)):\n"
        "    b1 = inst.render(notes, timeline=tl, duration_beats=4.0)\n"
        "    b2 = inst.render(notes, timeline=tl, duration_beats=4.0)\n"
        "    assert np.array_equal(b1.data, b2.data)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    combined = proc.stdout + proc.stderr
    assert "Steal release voice" not in combined


# ---------------------------------------------------------------------------
# #8 Mix variant stem/bus caching equivalence & call counts
# ---------------------------------------------------------------------------


def test_mix_variant_caching_equivalence_and_skip_unaffected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _build_session() -> Session:
        s = Session(bpm=120.0)
        kick_buf = _sine_buffer(60.0, 0.5)
        bass_buf = _sine_buffer(110.0, 0.5)
        pad_buf = _sine_buffer(330.0, 0.5)
        s.add_bus("music", fx=FXChain().gain(-1.0))
        s.add_track(
            "kick",
            kick_buf,
            fx=FXChain().highpass(30.0),
        )
        s.add_track(
            "bass",
            bass_buf,
            bus="music",
            fx=FXChain().gain(-2.0),
        )
        s.add_track(
            "pad",
            pad_buf,
            bus="music",
            fx=FXChain().gain(-3.0),
        )
        s.add_sidechain(
            trigger="kick",
            target="bass",
            threshold_db=-24.0,
            ratio=4.0,
        )
        return s

    variants = [
        MixVariant(name="club_master", target_lufs=-9.0, ceiling_dbtp=-1.0),
        MixVariant(name="no_pad", exclude_tracks=["pad"]),
        MixVariant(name="no_kick", exclude_tracks=["kick"]),
        MixVariant(name="post_fx_var", post_master_fx=FXChain().gain(-1.5)),
    ]

    sess = _build_session()
    validate_calls = 0
    orig_validate = Session.validate

    def spy_validate(self: Session, *args: Any, **kwargs: Any) -> Any:
        nonlocal validate_calls
        validate_calls += 1
        return orig_validate(self, *args, **kwargs)

    mix_graph_calls = 0
    orig_mix_graph = Session._render_mix_graph_impl

    def spy_mix_graph(self: Session, *args: Any, **kwargs: Any) -> Any:
        nonlocal mix_graph_calls
        mix_graph_calls += 1
        return orig_mix_graph(self, *args, **kwargs)

    pad_fx_calls = 0
    pad_fx = sess.tracks["pad"].fx
    assert pad_fx is not None
    orig_pad_process = pad_fx.process

    def spy_pad_process(*args: Any, **kwargs: Any) -> Any:
        nonlocal pad_fx_calls
        pad_fx_calls += 1
        return orig_pad_process(*args, **kwargs)

    monkeypatch.setattr(Session, "validate", spy_validate)
    monkeypatch.setattr(Session, "_render_mix_graph_impl", spy_mix_graph)
    monkeypatch.setattr(pad_fx, "process", spy_pad_process)

    bundle = sess.render(
        tmp_path / "cached",
        bypass_mastering=True,
        preserve_tail=True,
        variants=variants,
    )

    # Validation runs once for the entire multi-variant render
    assert validate_calls == 1
    # Mastering-only variants (club_master, post_fx_var) invoke _render_mix_graph_impl 0 extra times:
    # 1 base + 2 mute-changing variants (no_pad, no_kick) = 3 calls
    assert mix_graph_calls == 3
    # Unaffected pad track only runs pad.fx.process ONCE (base); reused in no_kick!
    assert pad_fx_calls == 1
    # Original mute flags remain untouched
    assert not any(t.mute for t in sess.tracks.values())
    assert not any(b.mute for b in sess.buses.values())

    # Compare each variant against an independent standalone Session.render()
    for var in variants:
        ref_sess = _build_session()
        if var.exclude_tracks:
            for tn in var.exclude_tracks:
                ref_sess.tracks[tn].mute = True
        ref_bundle = ref_sess.render(
            tmp_path / f"ref_{var.name}",
            target_lufs=var.target_lufs if var.target_lufs is not None else -14.0,
            ceiling_dbtp=var.ceiling_dbtp if var.ceiling_dbtp is not None else -1.0,
            bypass_mastering=True,
            preserve_tail=True,
            post_master_fx=var.post_master_fx,
        )
        np.testing.assert_allclose(
            bundle.variants[var.name].mix.data,
            ref_bundle.mix.data,
            atol=1e-6,
        )


# ---------------------------------------------------------------------------
# #9 Master bus safe_sosfilt chunking & JIT envelopes
# ---------------------------------------------------------------------------


def test_safe_sosfilt_chunked_and_jit_envelopes_match_reference() -> None:
    sos = signal.butter(4, 1000.0, btype="lowpass", fs=SAMPLE_RATE, output="sos")
    rng = np.random.default_rng(42)
    x = rng.standard_normal((2, 80000)).astype(np.float32) * 0.25
    x_copy = x.copy()
    y = safe_sosfilt(sos, x, axis=1)
    # Caller immutability
    np.testing.assert_array_equal(x, x_copy)
    y_ref = signal.sosfilt(sos, x.astype(np.float64), axis=1)
    np.testing.assert_allclose(y, y_ref, atol=1e-6)

    # Envelope parity against pure Python loops
    linked = np.abs(rng.standard_normal(4096)).astype(np.float64)
    env_causal = _causal_ar_envelope(linked, attack_ms=5.0, release_ms=50.0)
    assert env_causal.shape == (4096,)
    assert np.all(np.isfinite(env_causal))

    blk = np.abs(rng.standard_normal(256)).astype(np.float64)
    dec_out = _decoupled_ar_envelope_blocks(blk, 0.9, 0.1, 0.95, 0.05)
    # Reference loop
    y1, yl = 0.0, 0.0
    dec_ref = np.empty_like(blk)
    for i in range(blk.size):
        v = float(blk[i])
        y1 = max(v, 0.95 * y1 + 0.05 * v)
        yl = 0.9 * yl + 0.1 * y1
        dec_ref[i] = yl
    np.testing.assert_allclose(dec_out, dec_ref, atol=1e-12)

    blk_2d = blk[np.newaxis, :]
    asym_out = _asymmetric_ar_envelope_blocks(blk_2d, 0.8, 0.95)[0]
    asym_ref = np.empty_like(blk)
    prev = 0.0
    for i in range(blk.size):
        v = float(blk[i])
        c = 0.8 if v > prev else 0.95
        prev = c * prev + (1.0 - c) * v
        asym_ref[i] = prev
    np.testing.assert_allclose(asym_out, asym_ref, atol=1e-12)

    rect_2d = np.stack([linked, linked], axis=0).astype(np.float32)
    env_blk = _attack_release_envelope_blocks(rect_2d, attack_ms=5.0, release_ms=40.0)
    env_vocal = _upsample_block_envelope(env_blk, rect_2d.shape[1], dtype=np.float64)
    assert env_vocal.shape == (2, 4096)
    assert np.all(np.isfinite(env_vocal))


# ---------------------------------------------------------------------------
# #10 GranularSynth JIT resampling & per-render pitch cache
# ---------------------------------------------------------------------------


def test_granular_pitch_cache_and_sinc_resampler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vibewhl.instruments.granular as granular_mod

    src = _sine_buffer(220.0, duration_s=0.3)

    # Verify per-render pitch cache avoids redundant _pitch_resample_padded calls
    calls = 0
    orig_resample = granular_mod._pitch_resample_padded

    def spy_resample(stereo: np.ndarray, semitones: float) -> np.ndarray:
        nonlocal calls
        calls += 1
        return orig_resample(stereo, semitones)

    monkeypatch.setattr(granular_mod, "_pitch_resample_padded", spy_resample)
    synth = GranularSynth(src, pitch_jitter=0.0, grain_ms=40.0, density=20.0)
    notes = [
        NoteEvent(pitch=64, start_beat=0.0, duration_beats=0.25, velocity=100),
        NoteEvent(pitch=64, start_beat=0.5, duration_beats=0.25, velocity=95),
        NoteEvent(pitch=67, start_beat=0.25, duration_beats=0.25, velocity=90),
        NoteEvent(pitch=67, start_beat=0.75, duration_beats=0.25, velocity=85),
    ]
    out = synth.render(notes, duration_seconds=0.6)
    assert out.shape == (2, int(0.6 * SAMPLE_RATE))
    # 4 notes across 2 unique pitches -> only 2 _pitch_resample_padded calls!
    assert calls == 2


# ---------------------------------------------------------------------------
# #11 Freeze fingerprinting cache & AudioBuffer memoized SHA-256
# ---------------------------------------------------------------------------


def test_freeze_file_hash_cache_and_audio_buffer_memoized_sha256(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    buf = _sine_buffer(330.0, 0.1)
    expected = hashlib.sha256(buf.data.tobytes()).hexdigest()
    assert buf.content_sha256() == expected
    # Memoized on immutable AudioBuffer
    assert buf._sha256_hex == expected
    assert buf.content_sha256() == expected

    # File hash cache hit & invalidation on content change
    clear_file_hash_cache()
    f = tmp_path / "asset.bin"
    f.write_bytes(b"hello-world-1")
    h1 = _hash_file_content(f)
    h2 = _hash_file_content(f)
    assert h1 == h2
    assert h1["size"] == 13

    f.write_bytes(b"hello-world-2-longer")
    h3 = _hash_file_content(f)
    assert h3["sha256"] != h1["sha256"]
    assert h3["size"] == 20

    # serialize_instrument_state deduplicates Path hashing
    class DummyInst:
        def __init__(self, p: Path) -> None:
            self.sf2_path = p

    hash_calls = 0
    import vibewhl.core.freeze as freeze_mod

    orig_hash_file = freeze_mod._hash_file_content

    def spy_hash_file(p: Path, **kw: Any) -> dict[str, Any]:
        nonlocal hash_calls
        hash_calls += 1
        return orig_hash_file(p, **kw)

    monkeypatch.setattr(freeze_mod, "_hash_file_content", spy_hash_file)
    state = serialize_instrument_state(DummyInst(f))
    assert state is not None
    assert state["sf2_path_content"]["sha256"] == h3["sha256"]
    assert hash_calls == 1

    # Session.render() reuses validated freeze fingerprint from Session.validate()
    sess = Session(bpm=120.0)
    pat = Pattern(
        notes=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100)]
    )
    sess.add_track(
        "lead",
        clips=[PatternClip(pattern=pat, start_beat=0.0)],
        instrument=SpectralSynth(preset="glass_pad"),
    )
    sess.freeze_track("lead", mode="pre_fader")

    fp_calls = 0
    import vibewhl.assembly._session_mix_graph as mg_mod
    import vibewhl.assembly._session_validation as val_mod

    orig_fp = val_mod.track_freeze_fingerprint

    def spy_fp(*args: Any, **kwargs: Any) -> str:
        nonlocal fp_calls
        fp_calls += 1
        return orig_fp(*args, **kwargs)

    monkeypatch.setattr(val_mod, "track_freeze_fingerprint", spy_fp)
    monkeypatch.setattr(mg_mod, "track_freeze_fingerprint", spy_fp)
    sess.render(tmp_path / "frozen_out", bypass_mastering=True)
    # Computed once during Session.validate(), reused in _render_mix_graph_impl()
    assert fp_calls == 1


def test_4x_streaming_expressive_lanes_chords_pan_modxy_and_multispans() -> None:
    """Streaming 4x monophonic voice lanes handle chords, pan, mod_x/mod_y, and multi-span lanes deterministically."""
    from vibewhl.core.timeline import Timeline
    from vibewhl.instruments.parameterized_synths import FMSynth, SubtractiveSynth

    tl = Timeline(bpm=120.0)
    notes = [
        # Plain chord + panned notes + mod_x/mod_y expression + multi-span gap
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100, pan=-0.6),
        NoteEvent(pitch=64, start_beat=0.0, duration_beats=0.5, velocity=95, pan=0.6),
        NoteEvent(
            pitch=67,
            start_beat=0.0,
            duration_beats=0.5,
            velocity=90,
            mod_x=0.8,
            mod_y=0.3,
        ),
        NoteEvent(pitch=72, start_beat=2.5, duration_beats=0.5, velocity=105, pan=0.0),
    ]
    for inst in (
        SubtractiveSynth(preset="analog_bass", oversample=4),
        FMSynth(preset="epiano", oversample=4),
    ):
        b1 = inst.render(notes, timeline=tl, duration_beats=3.5, tail_seconds=0.3)
        b2 = inst.render(notes, timeline=tl, duration_beats=3.5, tail_seconds=0.3)
        assert b1.data.dtype == np.float32
        assert np.all(np.isfinite(b1.data))
        assert np.array_equal(b1.data, b2.data)
        assert float(np.max(np.abs(b1.data))) > 0.01
        # Panned chord produces distinct L/R channels
        assert not np.allclose(b1.data[0], b1.data[1])


def test_oversampled_process_chunked_matches_full_buffer() -> None:
    """Item 24: chunked soxr.ResampleStream oversampled_process matches full-buffer within tolerance."""
    from vibewhl.core.dsp import oversampled_process

    sr = 48000
    t = np.arange(sr // 2, dtype=np.float32) / np.float32(sr)
    x = np.vstack(
        [
            (0.6 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32),
            (0.5 * np.sin(2.0 * np.pi * 660.0 * t)).astype(np.float32),
        ]
    )

    def _nl(s: np.ndarray) -> np.ndarray:
        return np.tanh(s * np.float32(2.5)).astype(np.float32)

    ref = oversampled_process(x, _nl, oversample=4, sample_rate=sr, frames_first=True)
    chunked = oversampled_process(
        x, _nl, oversample=4, sample_rate=sr, frames_first=True, chunk_size=4096
    )
    assert chunked.shape == ref.shape
    assert chunked.dtype == np.float32
    assert float(np.max(np.abs(chunked - ref))) < 1e-4


def test_aquanode_dub_and_tape_echo_single_oversample_and_tails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Item 25: DubEcho and TapeEcho invoke oversampled_process once and preserve tail/oversample=1 behavior."""
    import vibewhl.core.dsp as dsp_mod
    from vibewhl.fx.aquanode_reverb_delay import DubEcho, TapeEcho

    sr = 48000
    x = np.zeros((2, sr // 2), dtype=np.float32)
    x[:, :256] = 0.7
    buf = AudioBuffer(x)

    calls = 0
    orig_os = dsp_mod.oversampled_process

    def _spy_os(*args: Any, **kwargs: Any) -> np.ndarray:
        nonlocal calls
        calls += 1
        return orig_os(*args, **kwargs)

    monkeypatch.setattr(dsp_mod, "oversampled_process", _spy_os)

    dub = DubEcho(delay_ms=100.0, feedback=0.55, spring_splash=0.0, oversample=4)
    out_dub = dub.process(buf)
    assert calls == 1
    assert out_dub.num_samples == buf.num_samples
    assert np.all(np.isfinite(out_dub.data))
    assert float(np.max(np.abs(out_dub.data[:, 4500:5500]))) > 0.05

    calls = 0
    tape = TapeEcho(delay_ms=100.0, feedback=0.5, heads=3, oversample=4)
    out_tape = tape.process(buf)
    assert calls == 1
    assert out_tape.num_samples == buf.num_samples
    assert np.all(np.isfinite(out_tape.data))
    assert float(np.max(np.abs(out_tape.data[:, 1400:5500]))) > 0.05

    # oversample=1 bypass and preserve_tail=True
    out_tail = TapeEcho(
        delay_ms=80.0,
        feedback=0.5,
        heads=2,
        oversample=1,
        preserve_tail=True,
        tail_sec=0.25,
    ).process(buf)
    assert out_tail.num_samples == buf.num_samples + round(0.25 * sr)
    assert np.all(np.isfinite(out_tail.data))


def test_faust_subtractive_and_fm_default_oversample_4x() -> None:
    """Item 27: SubtractiveSynth and FMSynth preserve oversample=4 default."""
    from vibewhl.instruments.parameterized_synths import FMSynth, SubtractiveSynth

    assert SubtractiveSynth().oversample == 4
    assert FMSynth().oversample == 4


def test_windowed_dsp_stem_separation_exact_sum_conservation() -> None:
    """Item 28: windowed _dsp_separate_stems conserves stereo mix exactly across multi-window audio."""
    from vibewhl.core.stems import _dsp_separate_stems

    sr = 48000
    # 15-second signal (> 12 s core window) to exercise multi-window halo stitching
    n = sr * 15
    t = np.arange(n, dtype=np.float32) / np.float32(sr)
    sig_l = (
        0.3 * np.sin(2.0 * np.pi * 220.0 * t) + 0.2 * np.sin(2.0 * np.pi * 80.0 * t)
    ).astype(np.float32)
    sig_r = (
        0.3 * np.sin(2.0 * np.pi * 220.0 * t) + 0.15 * np.cos(2.0 * np.pi * 440.0 * t)
    ).astype(np.float32)
    buf = AudioBuffer(np.vstack([sig_l, sig_r]))

    res = _dsp_separate_stems(buf, mode="4stem")
    assert set(res.stems.keys()) == {"vocals", "drums", "bass", "other"}
    total = np.zeros_like(buf.data)
    for stem_buf in res.stems.values():
        assert stem_buf.num_samples == n
        assert stem_buf.data.dtype == np.float32
        assert np.all(np.isfinite(stem_buf.data))
        total += stem_buf.data
    assert float(np.max(np.abs(total - buf.data))) < 1e-5
