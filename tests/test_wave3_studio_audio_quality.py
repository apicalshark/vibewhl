"""Wave 3 regression tests: Studio Audio Quality (Synths, Nonlinear FX, Wideners, Loops, Master, DDP & Shimmer)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from vibewhl.assembly.album import AlbumMontage, AlbumTrack
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.faust_util import object_uses_dawdreamer
from vibewhl.core.playlist import AudioClip
from vibewhl.core.timeline import NoteEvent, Timeline
from vibewhl.fx.creative_media import stompbox_drive
from vibewhl.fx.downspout_dynamics_mix import GristFX, NamFX, PrimefoldFX
from vibewhl.fx.downspout_filters_spectral import InterleaverFX, PrismFX
from vibewhl.fx.downspout_space_time import SpenseFX, SplayFX
from vibewhl.fx.master import master_bus
from vibewhl.fx.reverb import (
    analog_saturate,
    convolve_reverb,
    mono_below_hz,
    ping_pong_delay,
    shimmer_reverb,
)
from vibewhl.fx.swtd_fx_dynamics_drive import FettnapfFX
from vibewhl.instruments.aquanode_synths import FM12Synth
from vibewhl.instruments.aquanode_synths_ext import (
    GrowlSynth,
    WavefoldSynth,
    WavetableMorphSynth,
)
from vibewhl.instruments.downspout_synths import GenieSynth
from vibewhl.instruments.faust_synths import Synth
from vibewhl.instruments.physical_synth import PhysicalSynth
from vibewhl.instruments.swtd_synths_analog import (
    Ar5chSynth,
    DiggatoniSynth,
    DoppelkopfSynth,
    OberbuergermeisterSynth,
    Problem6Synth,
    VorspielSynth,
)
from vibewhl.instruments.swtd_synths_digital import Problem12Synth


def _measure_aliasing_dbc(
    sig_1d: np.ndarray,
    f0: float,
    sr: int = SAMPLE_RATE,
    *,
    band_hz: float = 55.0,
    extra_f0s: tuple[float, ...] = (),
) -> float:
    """Measure strongest non-harmonic spectral peak relative to fundamental (dBc)."""
    x = np.asarray(sig_1d, dtype=np.float64)
    if x.size < 2048:
        return -120.0
    x = x[len(x) // 4 : 3 * len(x) // 4]
    w = np.hanning(len(x))
    spec = np.abs(np.fft.rfft(x * w)) + 1e-15
    freqs = np.fft.rfftfreq(len(x), 1.0 / float(sr))
    df = freqs[1] - freqs[0]
    bw = max(3, round(band_hz / df))
    mask = np.ones(len(freqs), dtype=bool)
    mask[:bw] = False
    fund_idx = round(f0 / df)
    fund_pow = float(
        np.max(spec[max(0, fund_idx - bw) : min(len(spec), fund_idx + bw + 1)])
    )
    for base_f in (f0, *extra_f0s):
        k = 1
        while k * base_f < sr / 2.0:
            idx = round(k * base_f / df)
            mask[max(0, idx - bw) : min(len(spec), idx + bw + 1)] = False
            k += 1
    harm_mask = ~mask
    harm_mask[:bw] = False
    ref_pow = max(
        fund_pow,
        float(np.max(spec[harm_mask])) if np.any(harm_mask) else fund_pow,
    )
    alias_peak = float(np.max(spec[mask])) if np.any(mask) else 1e-15
    return float(20.0 * np.log10(alias_peak / max(ref_pow, 1e-15)))


def _estimate_f0_hz(
    sig_1d: np.ndarray, f_expected: float, sr: int = SAMPLE_RATE
) -> float:
    """Estimate fundamental pitch near f_expected using zero-padded FFT parabolic peak."""
    x = np.asarray(sig_1d, dtype=np.float64)
    x = x[len(x) // 8 : 7 * len(x) // 8]
    n_fft = 1 << int(np.ceil(np.log2(max(len(x) * 4, 65536))))
    w = np.hanning(len(x))
    spec = np.abs(np.fft.rfft(x * w, n=n_fft))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / float(sr))
    lo = int(np.searchsorted(freqs, f_expected * 0.85))
    hi = int(np.searchsorted(freqs, f_expected * 1.15))
    idx = lo + int(np.argmax(spec[lo:hi]))
    if 0 < idx < len(spec) - 1:
        y0, y1, y2 = (
            np.log(spec[idx - 1] + 1e-15),
            np.log(spec[idx] + 1e-15),
            np.log(spec[idx + 1] + 1e-15),
        )
        denom = y0 - 2.0 * y1 + y2
        delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
        return float((idx + delta) * (sr / float(n_fft)))
    return float(freqs[idx])


def _max_flat_top_run(arr: np.ndarray, thresh: float = 0.995) -> int:
    """Return longest consecutive sample run at or above thresh."""
    clipped = np.abs(arr) >= thresh
    best = 0
    for ch in range(clipped.shape[0]):
        run = 0
        for v in clipped[ch]:
            if v:
                run += 1
                best = max(best, run)
            else:
                run = 0
    return best


# ---------------------------------------------------------------------------
# Task 1: SWTD analog synths detune & aliasing
# ---------------------------------------------------------------------------


def test_doppelkopf_poly_notes_have_no_unison_detune_spread() -> None:
    tl = Timeline(bpm=120.0)
    synth = DoppelkopfSynth(
        mode="poly", detune_cents=12.0, fm_amount=0.0, cutoff_hz=8000.0
    )
    f_expected = 440.0
    pitches: list[float] = []
    # Render 4 sequential single notes and measure each note's pitch
    seq_notes = [
        NoteEvent(pitch=69, start_beat=float(k) * 1.5, duration_beats=1.0, velocity=100)
        for k in range(4)
    ]
    buf = synth.render(seq_notes, timeline=tl, duration_seconds=3.5)
    for k in range(4):
        s0 = tl.beats_to_samples(float(k) * 1.5)
        s1 = s0 + int(0.45 * SAMPLE_RATE)
        f_est = _estimate_f0_hz(buf.data[0, s0:s1], f_expected)
        cents = 1200.0 * np.log2(f_est / f_expected)
        pitches.append(cents)
    spread = max(pitches) - min(pitches)
    assert spread < 2.0, (
        f"DoppelkopfSynth poly pitch spread too large: {spread:.2f} cents ({pitches})"
    )


def test_swtd_six_analog_pm_engines_low_aliasing() -> None:
    tl = Timeline(bpm=120.0)
    note = NoteEvent(
        pitch=84, start_beat=0.0, duration_beats=1.0, velocity=110
    )  # C6 = 1046.5 Hz
    f0 = 440.0 * (2.0 ** ((84 - 69) / 12.0))
    engines = [
        (
            "VorspielSynth",
            VorspielSynth(multi_mode="vpm", vpm_depth=3.0, cutoff_hz=14000.0),
        ),
        ("Ar5chSynth", Ar5chSynth(poly_mod=0.7, cutoff_hz=14000.0)),
        (
            "OberbuergermeisterSynth",
            OberbuergermeisterSynth(xmod=0.7, cutoff_hz=14000.0, vintage=0.0),
        ),
        (
            "DoppelkopfSynth",
            DoppelkopfSynth(mode="poly", fm_amount=0.7, cutoff_hz=14000.0),
        ),
        (
            "DiggatoniSynth",
            DiggatoniSynth(machine="fm_tone", fm_depth=3.0, cutoff_hz=14000.0),
        ),
        ("Problem6Synth", Problem6Synth(poly_mod=0.7, cutoff_hz=14000.0, vintage=0.0)),
    ]
    for name, synth in engines:
        buf = synth.render([note], timeline=tl, duration_seconds=0.5)
        assert np.all(np.isfinite(buf.data)), f"{name} produced non-finite samples"
        dbc = _measure_aliasing_dbc(
            buf.data[0],
            f0,
            band_hz=70.0,
            extra_f0s=(f0 * 0.5, f0 * 1.004, f0 * 1.005),
        )
        assert dbc < -35.0, f"{name} high-note aliasing too high: {dbc:.2f} dBc"


# ---------------------------------------------------------------------------
# Task 2: PhysicalSynth strings, bow aliasing & chord clipping
# ---------------------------------------------------------------------------


def test_physical_synth_bass_string_tuning_and_chord_headroom() -> None:
    tl = Timeline(bpm=120.0)
    # E2 (MIDI 40, 82.41 Hz) bass string should play in tune (DC blocker post-loop)
    synth = PhysicalSynth(preset="nylon_guitar")
    note = NoteEvent(pitch=40, start_beat=0.0, duration_beats=2.0, velocity=110)
    buf = synth.render([note], timeline=tl, duration_seconds=1.2)
    f_expected = 440.0 * (2.0 ** ((40 - 69) / 12.0))
    f_est = _estimate_f0_hz(buf.data[0], f_expected)
    cents_err = abs(1200.0 * np.log2(f_est / f_expected))
    assert cents_err < 12.0, (
        f"PhysicalSynth bass string out of tune by {cents_err:.1f} cents"
    )

    # 6-note chord must not flat-top clip
    chord = [
        NoteEvent(pitch=p, start_beat=0.0, duration_beats=2.0, velocity=120)
        for p in (48, 52, 55, 60, 64, 67)
    ]
    chord_buf = synth.render(chord, timeline=tl, duration_seconds=1.0)
    assert _max_flat_top_run(chord_buf.data, thresh=0.99) < 8
    assert float(np.max(np.abs(chord_buf.data))) <= 1.0

    # Bowed string high note uses adaptive oversampling + sawN(4)
    bow = PhysicalSynth(preset="bowed_cello")
    hi_note = [NoteEvent(pitch=84, start_beat=0.0, duration_beats=1.0, velocity=100)]
    eff_os = bow._resolve_effective_oversample(1, hi_note, None, None)
    assert eff_os >= 2, (
        f"Expected PhysicalSynth bow adaptive oversample >= 2, got {eff_os}"
    )
    bow_buf = bow.render(hi_note, timeline=tl, duration_seconds=0.5)
    assert np.all(np.isfinite(bow_buf.data))


# ---------------------------------------------------------------------------
# Task 3: Faust synths chord clipping & supersaw adaptive oversampling
# ---------------------------------------------------------------------------


def test_faust_synth_chord_headroom_and_supersaw_adaptive_oversample() -> None:
    tl = Timeline(bpm=120.0)
    synth = Synth("supersaw")
    # 6-note chord must not hard-clip with flat-top runs
    chord = [
        NoteEvent(pitch=p, start_beat=0.0, duration_beats=2.0, velocity=120)
        for p in (48, 52, 55, 60, 64, 67)
    ]
    buf = synth.render(chord, timeline=tl, duration_seconds=1.0)
    assert _max_flat_top_run(buf.data, thresh=0.99) < 8
    assert float(np.max(np.abs(buf.data))) <= 1.0

    # High note on supersaw must step up oversampling automatically
    hi_note = [NoteEvent(pitch=96, start_beat=0.0, duration_beats=1.0, velocity=110)]
    eff_os = synth._resolve_effective_oversample(1, hi_note, None, None)
    assert eff_os >= 2, f"Supersaw adaptive_oversample stayed at {eff_os}x on C7"

    # Explicit adaptive_oversample=False must remain at 1x
    synth_no_adapt = Synth("supersaw", adaptive_oversample=False)
    assert synth_no_adapt._resolve_effective_oversample(1, hi_note, None, None) == 1


# ---------------------------------------------------------------------------
# Task 4: FM & wavetable synths high-note aliasing
# ---------------------------------------------------------------------------


def test_fm_and_wavetable_synths_high_note_aliasing() -> None:
    tl = Timeline(bpm=120.0)
    note = NoteEvent(
        pitch=96, start_beat=0.0, duration_beats=1.0, velocity=110
    )  # C7 = 2093 Hz
    f0 = 440.0 * (2.0 ** ((96 - 69) / 12.0))
    for name, synth, extras in [
        ("FM12Synth", FM12Synth(), (f0 * 0.5, f0 * 1.003, f0 * 2.005)),
        ("GrowlSynth", GrowlSynth(), (f0 * 0.5,)),
        ("WavefoldSynth", WavefoldSynth(), (f0 * 0.5,)),
        ("WavetableMorphSynth", WavetableMorphSynth(), ()),
        (
            "Problem12Synth",
            Problem12Synth(hack=0.0, cutoff_hz=12000.0),
            (f0 * 0.5, f0 * 1.004),
        ),
        ("GenieSynth", GenieSynth(), (f0 * 0.5,)),
    ]:
        buf = synth.render([note], timeline=tl, duration_seconds=0.5)
        assert np.all(np.isfinite(buf.data)), f"{name} produced non-finite output"
        dbc = _measure_aliasing_dbc(buf.data[0], f0, band_hz=90.0, extra_f0s=extras)
        assert dbc < -30.0, f"{name} C7 aliasing too high: {dbc:.2f} dBc"


# ---------------------------------------------------------------------------
# Task 5: Four nonlinear FX modules foldback aliasing
# ---------------------------------------------------------------------------


def test_nonlinear_fx_interstage_antialiasing() -> None:
    t = np.arange(SAMPLE_RATE // 2) / float(SAMPLE_RATE)
    f0 = 7919.0
    sine = (0.85 * np.sin(2.0 * np.pi * f0 * t)).astype(np.float32)
    buf = AudioBuffer(np.stack([sine, sine]))

    for name, out in [
        ("FettnapfFX", FettnapfFX(preset="stepped_right_in_it").process(buf)),
        ("GristFX", GristFX(drive=2.5, grit=0.8).process(buf)),
        ("PrimefoldFX", PrimefoldFX(folds=3.5).process(buf)),
        ("NamFX", NamFX(drive=2.5).process(buf)),
        (
            "stompbox_drive(overdrive)",
            stompbox_drive(buf, model="overdrive", drive=0.9),
        ),
    ]:
        dbc = _measure_aliasing_dbc(out.data[0], f0)
        assert dbc < -58.0, f"{name} foldback aliasing too high: {dbc:.2f} dBc"


# ---------------------------------------------------------------------------
# Task 6: Downspout stereo wideners mono comb filtering & sub-bass mono
# ---------------------------------------------------------------------------


def test_downspout_wideners_mono_safe_and_sub_bass_mono() -> None:
    rng = np.random.default_rng(42)
    n = SAMPLE_RATE
    # Broadband mono pink-ish noise
    noise = rng.standard_normal(n).astype(np.float32) * 0.2
    mono_buf = AudioBuffer(np.stack([noise, noise]))

    # Sub-bass stereo test (60 Hz out-of-phase + 1 kHz mono)
    t = np.arange(n) / float(SAMPLE_RATE)
    sub_l = 0.4 * np.sin(2.0 * np.pi * 60.0 * t) + 0.2 * np.sin(
        2.0 * np.pi * 1000.0 * t
    )
    sub_r = 0.2 * np.sin(2.0 * np.pi * 60.0 * t) + 0.2 * np.sin(
        2.0 * np.pi * 1000.0 * t
    )
    sub_buf = AudioBuffer(np.stack([sub_l, sub_r]).astype(np.float32))

    in_mono = 0.5 * (mono_buf.data[0] + mono_buf.data[1])
    in_spec = np.abs(np.fft.rfft(in_mono * np.hanning(n))) + 1e-12
    freqs = np.fft.rfftfreq(n, 1.0 / float(SAMPLE_RATE))
    mid_band = (freqs >= 300.0) & (freqs <= 8000.0)

    for name, fx in [
        ("SpenseFX", SpenseFX(width=1.5, diffusion=0.8, mix=1.0)),
        ("SplayFX", SplayFX(splay=1.0, haas_ms=10.0, mix=1.0)),
        ("PrismFX", PrismFX(dispersion=0.8, tilt_db=0.0, mix=1.0)),
        ("InterleaverFX", InterleaverFX(depth=0.9, mix=1.0)),
    ]:
        out = fx.process(mono_buf)
        # Must actually widen stereo (non-zero side energy)
        side = 0.5 * (out.data[0] - out.data[1])
        assert float(np.sqrt(np.mean(side**2))) > 1e-3, (
            f"{name} produced no stereo width"
        )

        # Mono sum must not suffer comb-filter notches or broadband level drop
        out_mono = 0.5 * (out.data[0] + out.data[1])
        rms_loss_db = 20.0 * np.log10(
            (float(np.sqrt(np.mean(out_mono**2))) + 1e-12)
            / (float(np.sqrt(np.mean(in_mono**2))) + 1e-12)
        )
        assert rms_loss_db > -1.5, f"{name} broadband mono loss: {rms_loss_db:.2f} dB"

        out_spec = np.abs(np.fft.rfft(out_mono * np.hanning(n))) + 1e-12
        # Check smoothed spectral ratio in 300..8000 Hz for comb notches
        k_smooth = np.ones(64) / 64.0
        ratio_db = 20.0 * np.log10(
            np.convolve(out_spec[mid_band], k_smooth, mode="valid")
            / np.convolve(in_spec[mid_band], k_smooth, mode="valid")
        )
        assert float(np.min(ratio_db)) > -3.0, (
            f"{name} mono comb notch detected: {float(np.min(ratio_db)):.2f} dB"
        )

        # Sub-bass at 60 Hz must have negligible side leakage
        sub_out = fx.process(sub_buf)
        sub_m = 0.5 * (sub_out.data[0] + sub_out.data[1])
        sub_s = 0.5 * (sub_out.data[0] - sub_out.data[1])
        idx60 = round(60.0 / (freqs[1] - freqs[0]))
        m60 = float(np.abs(np.fft.rfft(sub_m * np.hanning(n)))[idx60]) + 1e-12
        s60 = float(np.abs(np.fft.rfft(sub_s * np.hanning(n)))[idx60]) + 1e-12
        side_ratio_db = 20.0 * np.log10(s60 / m60)
        assert side_ratio_db < -20.0, (
            f"{name} sub-bass side leakage: {side_ratio_db:.2f} dB"
        )


# ---------------------------------------------------------------------------
# Task 7: Master bus fused glue preserves stereo link
# ---------------------------------------------------------------------------


def test_master_bus_glue_preserves_stereo_link_on_asymmetric_mix() -> None:
    t = np.arange(SAMPLE_RATE * 2) / float(SAMPLE_RATE)
    # Asymmetric mix: Left is +12 dB hotter than Right
    left = (0.5 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    right = (0.125 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    buf = AudioBuffer(np.stack([left, right]))
    in_lr_db = 20.0 * np.log10(
        float(np.sqrt(np.mean(left**2))) / float(np.sqrt(np.mean(right**2)))
    )
    mastered = master_bus(buf, target_lufs=-12.0, ceiling_dbtp=-1.0)
    mid_s = SAMPLE_RATE // 2
    out_lr_db = 20.0 * np.log10(
        float(np.sqrt(np.mean(mastered.data[0, mid_s:] ** 2)))
        / (float(np.sqrt(np.mean(mastered.data[1, mid_s:] ** 2))) + 1e-12)
    )
    # Linked stereo glue must preserve L/R balance within ~1.5 dB (previously shifted up to 8.2 dB)
    assert abs(out_lr_db - in_lr_db) < 1.5, (
        f"master_bus glue broke stereo link: input L/R={in_lr_db:.2f} dB, output L/R={out_lr_db:.2f} dB"
    )


# ---------------------------------------------------------------------------
# Task 8: Looped tempo-synced audio clips stay locked to tempo maps
# ---------------------------------------------------------------------------


def test_looped_tempo_synced_clip_tracks_tempo_map_without_drift() -> None:
    # 1-beat source click at 120 BPM (0.5s = 24000 samples) with sharp transient at sample 0
    src_n = SAMPLE_RATE // 2
    src = np.zeros((2, src_n), dtype=np.float32)
    t_imp = np.arange(240) / float(SAMPLE_RATE)
    imp = (0.9 * np.sin(2.0 * np.pi * 1000.0 * t_imp) * np.exp(-t_imp * 250.0)).astype(
        np.float32
    )
    src[:, :240] = imp
    src_buf = AudioBuffer(src)

    # Tempo map: 120 BPM for beats 0..2, then jumps to 150 BPM at beat 2
    tl = Timeline(bpm=120.0, tempo_points=[(0.0, 120.0), (2.0, 150.0)])
    clip = AudioClip(
        source=src_buf,
        start_beat=0.0,
        length_beats=4.0,
        loop=True,
        tempo_sync=True,
        source_bpm=120.0,
        loop_crossfade_ms=0.0,
    )
    rendered = clip.render_segment(tl)
    # Check transient peaks near beat 0, 1, 2, 3
    for beat in (0.0, 1.0, 2.0, 3.0):
        expected_samp = tl.beats_to_samples(beat)
        win_lo = max(0, expected_samp - int(0.05 * SAMPLE_RATE))
        win_hi = min(rendered.num_samples, expected_samp + int(0.05 * SAMPLE_RATE))
        peak_rel = int(np.argmax(np.abs(rendered.data[0, win_lo:win_hi])))
        peak_samp = win_lo + peak_rel
        drift_ms = abs(peak_samp - expected_samp) * 1000.0 / float(SAMPLE_RATE)
        assert drift_ms < 5.0, (
            f"Looped clip drifted {drift_ms:.2f} ms at beat {beat} "
            f"(expected {expected_samp}, got {peak_samp})"
        )


# ---------------------------------------------------------------------------
# Task 9: DDP export 16-bit audio quality & PQ record count
# ---------------------------------------------------------------------------


def test_ddp_export_pcm16_scaling_dither_default_and_pq_count(tmp_path: Path) -> None:
    t = np.arange(SAMPLE_RATE) / float(SAMPLE_RATE)
    # Clean 1 kHz sine at -20 dBFS
    sine = (0.1 * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32)
    buf = AudioBuffer(np.stack([sine, sine]))
    montage = AlbumMontage(
        title="Wave3 Test Album",
        artist="Tester",
        tracks=[
            AlbumTrack(title="Track One", audio=buf),
            AlbumTrack(title="Track Two", audio=buf),
        ],
    )
    out_dir = tmp_path / "album_ddp"
    montage.export(
        out_dir,
        formats=("wav",),
        write_ddp=True,
        write_cue=True,
        export_tracks=False,
        export_continuous=False,
    )
    ddp_dir = out_dir / "ddp"
    ddpms = (ddp_dir / "DDPMS").read_bytes().decode("ascii")
    ddppq = (ddp_dir / "DDPPQ").read_bytes().decode("ascii")
    # 2 tracks + 1 lead-out = 3 PQ records (64 bytes each)
    assert len(ddppq) == 3 * 64
    pq_ms_record = ddpms[128:256]
    pq_count_in_ms = int(pq_ms_record[12:20])
    assert pq_count_in_ms == 3, (
        f"DDPMS PQ count should be 3 (2 tracks + lead-out), got {pq_count_in_ms}"
    )

    # Verify IMAGE.DAT has clean 16-bit audio (no +41 dB 3rd harmonic distortion from 32767 scaling)
    raw = np.frombuffer((ddp_dir / "IMAGE.DAT").read_bytes(), dtype="<i2").reshape(
        -1, 2
    )
    ch0 = raw[:22050, 0].astype(np.float64) / 32768.0
    w = np.hanning(len(ch0))
    spec = np.abs(np.fft.rfft(ch0 * w)) + 1e-15
    freqs = np.fft.rfftfreq(len(ch0), 1.0 / 44100.0)
    f1_idx = int(np.argmin(np.abs(freqs - 1000.0)))
    f3_idx = int(np.argmin(np.abs(freqs - 3000.0)))
    h3_dbc = 20.0 * np.log10(spec[f3_idx] / spec[f1_idx])
    assert h3_dbc < -70.0, (
        f"DDP 16-bit 3rd harmonic distortion too high: {h3_dbc:.2f} dBc"
    )


# ---------------------------------------------------------------------------
# Task 10: Faust serialization & shimmer reverb render speed
# ---------------------------------------------------------------------------


def test_shimmer_reverb_speed_and_non_faust_worker_safety() -> None:
    # Pure-NumPy functions in vibewhl.fx.reverb must be worker-thread safe
    for fn in (convolve_reverb, mono_below_hz, ping_pong_delay, analog_saturate):
        assert not object_uses_dawdreamer(fn), (
            f"{fn.__name__} should be worker-thread safe"
        )
    # shimmer_reverb itself remains Faust-backed (main-thread guarded)
    assert object_uses_dawdreamer(shimmer_reverb)

    t = np.arange(SAMPLE_RATE * 4) / float(SAMPLE_RATE)
    x = (0.3 * np.sin(2.0 * np.pi * 440.0 * t) * np.exp(-t * 2.0)).astype(np.float32)
    buf = AudioBuffer(np.stack([x, x]))
    # Warm up pool
    _ = shimmer_reverb(buf)
    t0 = time.perf_counter()
    out = shimmer_reverb(buf)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert out.num_samples == buf.num_samples
    assert np.all(np.isfinite(out.data))
    assert elapsed_ms < 120.0, (
        f"shimmer_reverb(4s) took {elapsed_ms:.1f} ms (expected < 120 ms)"
    )
