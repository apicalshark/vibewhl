"""Wave 5 (consolidated 62 tasks) regression, audio-quality, and performance tests.

Covers all 11 Wave 5 tasks:
- Group A: Faust pool/cache serialization mitigation & explicit oversample=1 guard
- Group B: Aquanode flagship optimization, SyncOsc/WarpOsc/DX7/PhizmOsc/SWTD/Downspout
  anti-aliasing, smooth end-of-buffer tails, ModularSynth acyclic+feedback fast path
- Group C: DrumSynth band-limited float32 overtones, DrumKit equal-power velocity
  crossfade / RR zero-gain filter / 0 dB-at-hard-pan law, AutoSampler release gain
  matching & trim-before-fade, MultiZoneSampler bounded YIN window & single-load auto_map
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from vibewhl.core.aquanode_modular import AquanodeModularPatch
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.faust_util import DEFAULT_POOL_MAX_SIZE, _hash_dsp_code
from vibewhl.core.timeline import NoteEvent, Timeline
from vibewhl.instruments.aquanode_physical import StringsSectionSynth
from vibewhl.instruments.aquanode_synths import DX7Synth, PhizmOscSynth
from vibewhl.instruments.aquanode_synths_ext import (
    PhizmoSynth,
    SupersawSynth,
    SyncOscSynth,
    VitaSynth,
    WarpOscSynth,
)
from vibewhl.instruments.autosampler import AutoSampleConfig, auto_sample
from vibewhl.instruments.downspout_synths import TrajectorySynth
from vibewhl.instruments.drum_kit import DrumKit, DrumPad, DrumPadLayer
from vibewhl.instruments.drumsynth import _osc_wave
from vibewhl.instruments.faust_synths import (
    Synth,
    _global_effect_is_linear,
    _has_non_identity_effect,
)
from vibewhl.instruments.physical_synth import PhysicalSynth
from vibewhl.instruments.sampler import (
    MultiZoneSampler,
    _detect_pitch_yin,
)
from vibewhl.instruments.swtd_synths_analog import (
    GargoyleSynth,
    PapageiSynth,
    _wavefold,
)
from vibewhl.instruments.wavetable import build_bandlimited_mipmaps


def _worst_alias_dbc(sig: np.ndarray, f0: float, sr: int = SAMPLE_RATE) -> float:
    """Measure worst non-harmonic alias peak in dBc for a periodic signal at ``f0``."""
    from scipy.signal.windows import blackmanharris

    x = np.asarray(sig, dtype=np.float64)
    n = x.size
    win = blackmanharris(n)
    spec = np.abs(np.fft.rfft(x * win))
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    fund_idx = int(np.argmin(np.abs(freqs - f0)))
    fund_mag = max(float(spec[max(0, fund_idx - 2) : fund_idx + 3].max()), 1e-12)
    mask = np.ones(spec.size, dtype=bool)
    mask[: max(4, int(50.0 * n / sr))] = False  # ignore DC
    max_k = int((sr * 0.5) / f0) + 1
    for k in range(1, max_k + 1):
        kf = k * f0
        if kf >= sr * 0.5:
            break
        k_idx = int(np.argmin(np.abs(freqs - kf)))
        mask[max(0, k_idx - 4) : min(spec.size, k_idx + 5)] = False
    if not np.any(mask):
        return -120.0
    worst = max(float(spec[mask].max()), 1e-12)
    return float(20.0 * np.log10(worst / fund_mag))


# ---------------------------------------------------------------------------
# Group A: Faust Rendering & Adaptive Oversampling (Tasks 1 & 2)
# ---------------------------------------------------------------------------


def test_faust_pool_size_and_memoized_dsp_helpers() -> None:
    """Task 1 (13231df5): Larger default pool and bounded LRU caches on Faust helpers."""
    assert DEFAULT_POOL_MAX_SIZE >= 24

    _hash_dsp_code.cache_clear()
    code = "import('stdfaust.lib'); process = os.osc(440) <: _, _;"
    h1 = _hash_dsp_code(code)
    h2 = _hash_dsp_code(code)
    assert h1 == h2
    assert _hash_dsp_code.cache_info().hits >= 1

    _has_non_identity_effect.cache_clear()
    _global_effect_is_linear.cache_clear()
    eff = "effect = _, _;"
    assert _has_non_identity_effect(eff) is False
    assert _has_non_identity_effect(eff) is False
    assert _has_non_identity_effect.cache_info().hits >= 1

    assert _global_effect_is_linear(eff) is True
    assert _global_effect_is_linear(eff) is True
    assert _global_effect_is_linear.cache_info().hits >= 1


def test_faust_explicit_oversample_1_disables_silent_adaptive_oversampling() -> None:
    """Task 2 (a5a87952): Explicit oversample=1 disables silent adaptive oversampling."""
    high_note = [NoteEvent(pitch=96, start_beat=0.0, duration_beats=0.5, velocity=100)]
    mid_note = [NoteEvent(pitch=72, start_beat=0.0, duration_beats=0.5, velocity=100)]

    s_explicit = Synth("supersaw", oversample=1)
    assert s_explicit.oversample == 1
    assert s_explicit.adaptive_oversample is False
    assert s_explicit._resolve_effective_oversample(1, high_note, None, None) == 1

    s_opt_in = Synth("supersaw", oversample=1, adaptive_oversample=True)
    assert s_opt_in.adaptive_oversample is True
    assert s_opt_in._resolve_effective_oversample(1, high_note, None, None) >= 2

    s_auto = Synth("supersaw", oversample="auto")
    assert s_auto.oversample == 1
    assert s_auto.adaptive_oversample is True
    assert s_auto._resolve_effective_oversample(1, mid_note, None, None) == 1
    assert s_auto._resolve_effective_oversample(1, high_note, None, None) >= 2

    p_explicit = PhysicalSynth(preset="bowed_cello", oversample=1)
    assert p_explicit.adaptive_oversample is False
    assert p_explicit._resolve_effective_oversample(1, high_note, None, None) == 1


# ---------------------------------------------------------------------------
# Group B: Aquanode, SWTD, Downspout & ModularSynth (Tasks 3, 4, 5, 6, 7)
# ---------------------------------------------------------------------------


def test_aquanode_flagship_synths_and_mipmap_content_cache() -> None:
    """Task 3 (7241c5a0): Flagship Aquanode synths render cleanly & mipmap cache hits."""
    tl = Timeline(bpm=120.0)
    notes = [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100),
        NoteEvent(pitch=64, start_beat=0.0, duration_beats=0.5, velocity=95),
        NoteEvent(pitch=67, start_beat=0.0, duration_beats=0.5, velocity=90),
    ]
    for synth in (
        SupersawSynth(),
        StringsSectionSynth(),
        PhizmoSynth(),
        VitaSynth(),
    ):
        buf = synth.render(notes, timeline=tl, duration_seconds=0.75)
        assert buf.data.shape == (2, int(SAMPLE_RATE * 0.75))
        assert np.all(np.isfinite(buf.data))
        assert float(np.max(np.abs(buf.data))) > 1e-3

    # Identical wavetable content in two distinct arrays hits the content-hash cache
    wt1 = np.linspace(-1.0, 1.0, 2048, dtype=np.float32)
    wt2 = wt1.copy()
    m1 = build_bandlimited_mipmaps(wt1)
    m2 = build_bandlimited_mipmaps(wt2)
    assert m1 is m2


def test_sync_osc_and_warp_osc_anti_aliased_high_notes() -> None:
    """Task 4 (2df5c23b): SyncOscSynth and WarpOscSynth render anti-aliased high notes."""
    tl = Timeline(bpm=120.0)
    notes = [NoteEvent(pitch=84, start_beat=0.0, duration_beats=0.5, velocity=110)]

    sync_buf = SyncOscSynth().render(notes, timeline=tl, duration_seconds=0.6)
    assert np.all(np.isfinite(sync_buf.data))
    assert 0.01 < float(np.max(np.abs(sync_buf.data))) <= 1.0

    for mode in ("quantize", "fold", "sync", "pulse"):
        warp_buf = WarpOscSynth(warp_mode=mode, warp_amount=0.85).render(
            notes, timeline=tl, duration_seconds=0.6
        )
        assert np.all(np.isfinite(warp_buf.data))
        assert 0.01 < float(np.max(np.abs(warp_buf.data))) <= 1.0


def test_dx7_phizm_wavefold_and_trajectory_anti_aliasing() -> None:
    """Task 5 (faf35b11): Anti-aliased DX7, PhizmOsc, SWTD wavefold & Downspout Trajectory."""
    tl = Timeline(bpm=120.0)
    high_notes = [NoteEvent(pitch=84, start_beat=0.0, duration_beats=0.5, velocity=110)]

    # DX7Synth with strong FM feedback at high note
    dx_buf = DX7Synth(feedback=0.85).render(
        high_notes, timeline=tl, duration_seconds=0.6
    )
    assert np.all(np.isfinite(dx_buf.data))
    assert 0.01 < float(np.max(np.abs(dx_buf.data))) <= 1.0

    # PhizmOscSynth populates band-limited mipmap banks
    phizm = PhizmOscSynth()
    assert len(phizm._mipmaps_a) > 1
    assert len(phizm._mipmaps_b) > 1
    ph_buf = phizm.render(high_notes, timeline=tl, duration_seconds=0.6)
    assert np.all(np.isfinite(ph_buf.data))
    assert 0.01 < float(np.max(np.abs(ph_buf.data))) <= 1.0

    # SWTD _wavefold suppresses aliasing on high-frequency sine drive
    f0 = 3011.0
    t = np.arange(32768, dtype=np.float64) / SAMPLE_RATE
    sine = np.sin(2.0 * np.pi * f0 * t).astype(np.float32)
    folded = _wavefold(sine, amount=0.85)
    assert _worst_alias_dbc(folded, f0) < -45.0

    # Downspout TrajectorySynth polygon oscillator at high note
    traj_buf = TrajectorySynth(sides=3.0).render(
        high_notes, timeline=tl, duration_seconds=0.6
    )
    assert np.all(np.isfinite(traj_buf.data))
    assert 0.01 < float(np.max(np.abs(traj_buf.data))) <= 1.0


def test_aquanode_and_swtd_no_hard_truncated_tails() -> None:
    """Task 6 (e584a79a): Rendered buffers end smoothly without hard-truncated clicks."""
    tl = Timeline(bpm=120.0)
    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=110)]

    # Aquanode synths with tight explicit buffer length still micro-fade end cleanly
    for synth in (SupersawSynth(), PhizmoSynth(), DX7Synth()):
        buf = synth.render(notes, timeline=tl, duration_seconds=0.4)
        tail_end_peak = float(np.max(np.abs(buf.data[:, -8:])))
        assert tail_end_peak < 1e-2, f"{type(synth).__name__} tail peak={tail_end_peak}"

    # SWTD synths with long release/reverb decay cleanly below -60 dBFS at buffer end
    for swtd in (PapageiSynth(), GargoyleSynth()):
        buf = swtd.render(notes, timeline=tl)
        tail_end_peak = float(np.max(np.abs(buf.data[:, -16:])))
        assert tail_end_peak < 1e-3, f"{type(swtd).__name__} tail peak={tail_end_peak}"


def test_modular_synth_acyclic_subgraph_and_feedback_loop() -> None:
    """Task 7 (98c4ac60): Acyclic upstream single-pass + hoisted feedback loop."""
    patch = AquanodeModularPatch(block_size=256)
    patch.add_processor_node(
        "osc", "osc_polyblep", params={"waveform": "saw", "freq_hz": 220.0}
    )
    patch.add_processor_node("vca", "vca", params={"gain": 0.5})
    patch.add_processor_node("mix", "mixer_audio", params={"gain": 1.0})
    patch.add_processor_node("dly", "delay_line", params={"delay_ms": 15.0, "mix": 1.0})
    patch.connect("osc", "vca", gain=1.0)
    patch.connect("vca", "mix", gain=1.0)
    patch.connect("mix", "dly", gain=1.0)
    patch.connect("dly", "mix", gain=0.4)  # feedback edge
    patch.output_node = "dly"

    out = patch.render(int(SAMPLE_RATE * 0.5))
    assert out.data.shape == (2, int(SAMPLE_RATE * 0.5))
    assert np.all(np.isfinite(out.data))
    peak = float(np.max(np.abs(out.data)))
    assert 0.05 < peak <= 1.0


# ---------------------------------------------------------------------------
# Group C: DrumSynth, DrumKit, AutoSampler & MultiZoneSampler (Tasks 8-11)
# ---------------------------------------------------------------------------


def test_drumsynth_fast_bandlimited_overtones_low_aliasing() -> None:
    """Task 8 (5b2ea925): Band-limited float32 DrumSynth _osc_wave stays below -50 dBc."""
    n = 32768
    for f0 in (2500.0, 4013.0):
        dt = f0 / SAMPLE_RATE
        phase = 2.0 * np.pi * dt * np.arange(n, dtype=np.float64)
        for wave_type in (1, 2, 3, 4):
            y = _osc_wave(phase, wave_type, dt)
            assert y.shape == (n,)
            assert np.all(np.isfinite(y))
            assert _worst_alias_dbc(y, f0) < -50.0


def test_drumkit_equal_power_xfade_rr_nonzero_and_hard_pan_law() -> None:
    """Task 9 (11fcc64e): Equal-power xfade, non-zero RR filter, 0 dB-at-hard-pan law."""
    # 1. Equal-power velocity crossfade at midpoint (no -6 dB dip)
    lo_layer = DrumPadLayer(
        buffer=AudioBuffer(np.ones((2, 256), dtype=np.float32) * 0.5),
        lovel=0,
        hivel=70,
        hi_vel_xfade=20,
    )
    hi_layer = DrumPadLayer(
        buffer=AudioBuffer(np.ones((2, 256), dtype=np.float32) * 0.5),
        lovel=50,
        hivel=127,
        lo_vel_xfade=20,
    )
    g_lo = lo_layer.velocity_xfade_gain(60)
    g_hi = hi_layer.velocity_xfade_gain(60)
    assert g_lo**2 + g_hi**2 == pytest.approx(1.0, abs=1e-4)

    # 2. Round-robin skips zero-gain boundary layers (no dropped hits at vel=70)
    kit_rr = DrumKit(
        pads={
            36: DrumPad(
                layers=[lo_layer, hi_layer],
                layer_mode="round_robin",
            )
        }
    )
    tl = Timeline(bpm=120.0)
    hits = [
        NoteEvent(pitch=36, start_beat=float(i) * 0.25, duration_beats=0.1, velocity=70)
        for i in range(4)
    ]
    rr_buf = kit_rr.render(hits, timeline=tl, duration_seconds=1.0)
    for i in range(4):
        s0 = int(tl.beats_to_samples(float(i) * 0.25))
        seg_peak = float(np.max(np.abs(rr_buf.data[:, s0 : s0 + 256])))
        assert seg_peak > 0.1, f"Hit {i} at velocity boundary was silently dropped"

    # 3. 0 dB-at-hard-pan equal-power pan law (no +3 dB boost at pan=-1.0 / +1.0)
    full_scale = AudioBuffer(np.ones((2, 512), dtype=np.float32))
    kit_pan = DrumKit(pads={})
    kit_pan.set_pad(36, full_scale, pan=-1.0)
    kit_pan.set_pad(38, full_scale, pan=1.0)
    left_buf = kit_pan.render(
        [NoteEvent(pitch=36, start_beat=0.0, duration_beats=0.25, velocity=127)],
        timeline=tl,
        duration_seconds=0.05,
    )
    right_buf = kit_pan.render(
        [NoteEvent(pitch=38, start_beat=0.0, duration_beats=0.25, velocity=127)],
        timeline=tl,
        duration_seconds=0.05,
    )
    assert float(np.max(np.abs(left_buf.data[0]))) == pytest.approx(1.0, abs=1e-3)
    assert float(np.max(np.abs(left_buf.data[1]))) < 1e-5
    assert float(np.max(np.abs(right_buf.data[1]))) == pytest.approx(1.0, abs=1e-3)
    assert float(np.max(np.abs(right_buf.data[0]))) < 1e-5


def test_autosampler_release_gain_matching_and_trim_before_fade(tmp_path: Path) -> None:
    """Task 10 (07fab718): Release WAV inherits peak normalization & fade happens after trim."""
    import soundfile as sf

    class _QuietSustainedInstrument:
        """Emits a quiet 0.05 amplitude tone during note + 0.025 decay tail + silence."""

        def render(
            self,
            notes: list[NoteEvent],
            timeline: Timeline,
            num_samples: int | None = None,
            **kwargs: Any,
        ) -> AudioBuffer:
            del notes, timeline, kwargs
            n = num_samples or SAMPLE_RATE
            t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
            sig = np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
            env = np.zeros(n, dtype=np.float32)
            note_n = int(0.25 * SAMPLE_RATE)
            rel_n = int(0.15 * SAMPLE_RATE)
            env[:note_n] = 0.05
            env[note_n : note_n + rel_n] = np.linspace(
                0.05, 0.01, rel_n, dtype=np.float32
            )
            # Remainder is pure silence (to trigger trim_silence_db)
            mono = sig * env
            return AudioBuffer(np.vstack([mono, mono]), sample_rate=SAMPLE_RATE)

    cfg = AutoSampleConfig(
        low_note=60,
        high_note=60,
        velocity_layers=(100,),
        note_duration_s=0.25,
        tail_s=0.35,
        normalize_peak_db=-1.0,
        trim_silence_db=-50.0,
        tail_fade_ms=10.0,
        capture_release=True,
        detect_loop=False,
    )
    res = auto_sample(_QuietSustainedInstrument(), tmp_path, config=cfg)
    assert len(res.sample_paths) == 2
    main_wav = next(p for p in res.sample_paths if not p.stem.endswith("_rel"))
    rel_wav = next(p for p in res.sample_paths if p.stem.endswith("_rel"))
    assert rel_wav.exists()

    main_audio, _ = sf.read(str(main_wav), always_2d=True)
    rel_audio, _ = sf.read(str(rel_wav), always_2d=True)

    # Peak normalization (-1 dBFS ≈ 0.891) boosted raw 0.05 by ~17.8x; release must match!
    main_peak = float(np.max(np.abs(main_audio)))
    rel_peak = float(np.max(np.abs(rel_audio)))
    assert main_peak == pytest.approx(10.0 ** (-1.0 / 20.0), abs=0.05)
    assert rel_peak > 0.6, f"Release WAV was not normalized with sustain: {rel_peak}"

    # Trim happened BEFORE fade-out, so the very end of the main WAV fades cleanly to ~0
    assert float(np.max(np.abs(main_audio[-16:]))) < 0.02


def test_multizone_sampler_bounded_yin_and_single_load_auto_map(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Task 11 (3c38cedf): Bounded YIN window on long buffers & single-load auto_map."""
    import librosa
    import soundfile as sf

    from vibewhl.instruments import sampler as sampler_mod

    # 1. Verify _detect_pitch_yin caps the buffer passed to librosa.yin
    seen_lengths: list[int] = []
    orig_yin = librosa.yin

    def _spy_yin(y: np.ndarray, **kwargs: Any) -> np.ndarray:
        seen_lengths.append(int(y.size))
        return orig_yin(y, **kwargs)

    monkeypatch.setattr(librosa, "yin", _spy_yin)

    n_long = int(SAMPLE_RATE * 6.0)
    t = np.arange(n_long, dtype=np.float32) / float(SAMPLE_RATE)
    tone = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    long_buf = AudioBuffer(np.vstack([tone, tone]), sample_rate=SAMPLE_RATE)
    detected = _detect_pitch_yin(long_buf)
    assert detected == 69
    assert len(seen_lengths) == 1
    assert seen_lengths[0] <= int(SAMPLE_RATE * 1.1)

    # 2. Verify MultiZoneSampler.auto_map decodes each WAV file only once
    wav_paths: list[Path] = []
    for midi, freq in ((60, 261.6256), (69, 440.0)):
        p = tmp_path / f"tone_{midi}.wav"
        t_s = np.arange(int(SAMPLE_RATE * 0.25), dtype=np.float32) / float(SAMPLE_RATE)
        sig = (0.5 * np.sin(2.0 * np.pi * freq * t_s)).astype(np.float32)
        sf.write(str(p), np.column_stack([sig, sig]), SAMPLE_RATE)
        wav_paths.append(p)

    load_calls = 0
    orig_resolve = sampler_mod._resolve_audio_source

    def _counting_resolve(src: Any) -> AudioBuffer:
        nonlocal load_calls
        load_calls += 1
        return orig_resolve(src)

    monkeypatch.setattr(sampler_mod, "_resolve_audio_source", _counting_resolve)

    mz = MultiZoneSampler.auto_map(wav_paths)
    assert len(mz.zones) == 2
    assert load_calls == 2, f"Expected 1 load per file (2 total), got {load_calls}"
    assert [z.source for z in mz.zones] == wav_paths
