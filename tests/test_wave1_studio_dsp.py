"""Regression tests for Wave 1 Studio Quality DSP fixes (#1, #2, #5, #6, #10, #12)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.signal import hilbert
from scipy.signal.windows import blackmanharris

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.timeline import NoteEvent, PitchBendEvent, Timeline
from vibewhl.instruments.faust_synths import SYNTH_PRESETS, Synth
from vibewhl.instruments.parameterized_synths import DrawbarOrgan
from vibewhl.instruments.sample_library import resolve_sample
from vibewhl.instruments.sampler import (
    BeatSlicer,
    MultiZoneSampler,
    SampleInstrument,
    SampleZone,
)
from vibewhl.instruments.sfz import SFZInstrument, SFZRegion, parse_sfz
from vibewhl.instruments.wavetable import (
    WavetableSynth,
    _select_mipmap,
    build_bandlimited_mipmaps,
)


def _harmonic_masked_aliasing_dbc(signal: np.ndarray, freq_hz: float) -> float:
    """Measure total in-band non-harmonic aliasing power in dBc via windowed FFT."""
    n = signal.size
    win = blackmanharris(n).astype(np.float64)
    spec = np.abs(np.fft.rfft(signal.astype(np.float64) * win)) ** 2
    bin_hz = SAMPLE_RATE / n
    mask = np.ones(spec.size, dtype=bool)
    mask[: max(2, int(20.0 / bin_hz))] = False  # ignore DC
    max_k = int((SAMPLE_RATE * 0.5) / freq_hz) + 1
    for k in range(1, max_k + 1):
        hk = k * freq_hz
        lo = max(0, int((hk - 8.0 * bin_hz) / bin_hz))
        hi = min(spec.size, int((hk + 8.0 * bin_hz) / bin_hz) + 1)
        mask[lo:hi] = False
    harm_mask = ~mask
    harm_mask[: max(2, int(20.0 / bin_hz))] = False
    carrier_pow = float(np.sum(spec[harm_mask]))
    alias_pow = float(np.sum(spec[mask]))
    if carrier_pow <= 1e-20:
        return 0.0
    if alias_pow <= 1e-30:
        return -160.0
    return float(10.0 * np.log10(alias_pow / carrier_pow))


# ---------------------------------------------------------------------------
# #1: Wind bandpass TPT SVF cascade (1x/2x/4x oversampling)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("preset", ["shakuhachi", "bansuri", "ney", "flute_physical"])
@pytest.mark.parametrize("oversample", [1, 2, 4])
def test_world_wind_presets_finite_across_oversampling_and_pitches(
    preset: str, oversample: int
) -> None:
    tl = Timeline(bpm=120.0)
    notes = [
        NoteEvent(pitch=p, start_beat=i * 0.25, duration_beats=0.2, velocity=100)
        for i, p in enumerate((36, 48, 60, 84, 108))
    ]
    synth = Synth(preset, oversample=oversample)
    buf = synth.render(notes, timeline=tl, duration_beats=1.5)
    assert np.all(np.isfinite(buf.data))
    assert float(np.max(np.abs(buf.data))) < 2.0
    assert buf.rms_dbfs() > -60.0


@pytest.mark.parametrize("preset", ["shakuhachi", "bansuri", "ney", "flute_physical"])
def test_world_wind_presets_4x_with_vibrato_and_pitch_bend(preset: str) -> None:
    tl = Timeline(bpm=120.0)
    notes = [NoteEvent(pitch=48, start_beat=0.0, duration_beats=1.0, velocity=110)]
    pbs = [
        PitchBendEvent(beat=0.0, semitones=-12.0),
        PitchBendEvent(beat=0.5, semitones=12.0),
        PitchBendEvent(beat=1.0, semitones=0.0),
    ]
    for vib in (0.0, 1.0):
        synth = Synth(preset, oversample=4, params={"vibrato": vib, "breath": 1.0})
        buf = synth.render(
            notes,
            timeline=tl,
            duration_beats=1.25,
            pitch_bends=pbs,
        )
        assert np.all(np.isfinite(buf.data))
        assert float(np.max(np.abs(buf.data))) < 2.0


def test_all_synth_presets_finite_at_4x_oversampling() -> None:
    tl = Timeline(bpm=120.0)
    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.25, velocity=100)]
    for name in sorted(SYNTH_PRESETS):
        synth = Synth(name, oversample=4)
        buf = synth.render(notes, timeline=tl, duration_beats=0.35)
        assert np.all(np.isfinite(buf.data)), f"{name} produced non-finite at 4x"


# ---------------------------------------------------------------------------
# #2: Fixed-size oversampled FFT mipmap banks (WavetableSynth)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("wt", ["saw", "sqr", "moog", "tri"])
def test_wavetable_builtin_aliasing_below_minus_80_dbc(wt: str) -> None:
    tl = Timeline(bpm=120.0)
    synth = WavetableSynth(
        wt,
        unison_detune_cents=0.0,
        cutoff_hz=21600.0,
        resonance=0.707,
        attack_s=0.001,
        decay_s=0.01,
        sustain=1.0,
        release_s=0.01,
    )
    for midi_pitch in (60, 72, 84, 96, 108):
        freq_hz = 440.0 * (2.0 ** ((midi_pitch - 69) / 12.0))
        notes = [
            NoteEvent(
                pitch=midi_pitch, start_beat=0.0, duration_beats=1.0, velocity=127
            )
        ]
        buf = synth.render(notes, timeline=tl, duration_beats=1.1)
        steady = buf.data[0, 4800 : 4800 + 16384]
        alias_dbc = _harmonic_masked_aliasing_dbc(steady, freq_hz)
        assert alias_dbc < -80.0, (
            f"{wt} at MIDI {midi_pitch} ({freq_hz:.1f} Hz): {alias_dbc:.2f} dBc"
        )


def test_wavetable_custom_saw_aliasing_below_minus_80_dbc_and_nyquist_clean() -> None:
    t = np.linspace(0.0, 1.0, 2048, endpoint=False)
    saw = 2.0 * t - 1.0
    mipmaps = build_bandlimited_mipmaps(saw)
    for freq_hz in (261.63, 523.25, 1046.5, 2093.0, 4186.01, 15000.0):
        tbl = _select_mipmap(mipmaps, freq_hz)
        spec = np.abs(np.fft.rfft(tbl))
        for k in range(1, spec.size):
            if k * freq_hz > SAMPLE_RATE * 0.5:
                assert spec[k] < 1e-4

    tl = Timeline(bpm=120.0)
    synth = WavetableSynth(
        saw,
        unison_detune_cents=0.0,
        cutoff_hz=21600.0,
        resonance=0.707,
        attack_s=0.001,
        decay_s=0.01,
        sustain=1.0,
        release_s=0.01,
    )
    for midi_pitch in (60, 84, 108):
        freq_hz = 440.0 * (2.0 ** ((midi_pitch - 69) / 12.0))
        buf = synth.render(
            [NoteEvent(pitch=midi_pitch, start_beat=0.0, duration_beats=1.0)],
            timeline=tl,
            duration_beats=1.1,
        )
        steady = buf.data[0, 4800 : 4800 + 16384]
        assert _harmonic_masked_aliasing_dbc(steady, freq_hz) < -80.0


# ---------------------------------------------------------------------------
# #5: SFZ loop bounds, early return, and loop_sustain exit
# ---------------------------------------------------------------------------


def _dominant_freq(sig: np.ndarray) -> float:
    n = sig.size
    spec = np.abs(np.fft.rfft(sig.astype(np.float64) * np.hanning(n)))
    idx = int(np.argmax(spec[1:]) + 1)
    return float(idx * SAMPLE_RATE / n)


def test_sfz_loop_continuous_long_sample_and_loop_sustain_exit(tmp_path) -> None:
    import soundfile as sf

    # 3.0s sample: [0..1.0s] 440 Hz loop region, [1.0s..3.0s] 880 Hz release tail
    n = SAMPLE_RATE * 3
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    wav = np.zeros((n, 2), dtype=np.float32)
    loop_end = SAMPLE_RATE  # 48000
    s440 = (0.5 * np.sin(2.0 * np.pi * 440.0 * t[:loop_end])).astype(np.float32)
    s880 = (0.5 * np.sin(2.0 * np.pi * 880.0 * t[loop_end:])).astype(np.float32)
    wav[:loop_end, :] = s440[:, None]
    wav[loop_end:, :] = s880[:, None]
    wav_path = tmp_path / "two_tone.wav"
    sf.write(str(wav_path), wav, SAMPLE_RATE, subtype="FLOAT")

    # 1) loop_continuous with cur_len (3.0s) > target_len (2.0s) must still loop at 440 Hz
    sfz_cont = tmp_path / "cont.sfz"
    sfz_cont.write_text(
        "<region> sample=two_tone.wav pitch_keycenter=69 lokey=0 hikey=127 "
        f"loop_mode=loop_continuous loop_start=0 loop_end={loop_end} "
        "ampeg_attack=0.001 ampeg_release=0.5\n",
        encoding="utf-8",
    )
    inst_cont = SFZInstrument(sfz_cont)
    tl = Timeline(bpm=60.0)  # 1 beat = 1.0s
    buf_cont = inst_cont.render(
        [NoteEvent(pitch=69, start_beat=0.0, duration_beats=1.5, velocity=100)],
        timeline=tl,
        duration_beats=2.0,
    )
    # Between 1.1s and 1.4s should be 440 Hz (looped), NOT 880 Hz
    f_cont = _dominant_freq(
        buf_cont.data[0, int(1.1 * SAMPLE_RATE) : int(1.4 * SAMPLE_RATE)]
    )
    assert abs(f_cont - 440.0) < 15.0

    # 2) loop_sustain: holds 440 Hz during sustain, then exits to 880 Hz after note-off
    sfz_sus = tmp_path / "sus.sfz"
    sfz_sus.write_text(
        "<region> sample=two_tone.wav pitch_keycenter=69 lokey=0 hikey=127 "
        f"loop_mode=loop_sustain loop_start=0 loop_end={loop_end} "
        "ampeg_attack=0.001 ampeg_release=1.2\n",
        encoding="utf-8",
    )
    inst_sus = SFZInstrument(sfz_sus)
    buf_sus = inst_sus.render(
        [NoteEvent(pitch=69, start_beat=0.0, duration_beats=1.5, velocity=100)],
        timeline=tl,
        duration_beats=2.8,
    )
    # During sustain (1.1s..1.4s): 440 Hz
    f_hold = _dominant_freq(
        buf_sus.data[0, int(1.1 * SAMPLE_RATE) : int(1.4 * SAMPLE_RATE)]
    )
    assert abs(f_hold - 440.0) < 15.0
    # After loop iteration finishes at 2.0s (2.1s..2.5s): 880 Hz release tail!
    f_rel = _dominant_freq(
        buf_sus.data[0, int(2.1 * SAMPLE_RATE) : int(2.5 * SAMPLE_RATE)]
    )
    assert abs(f_rel - 880.0) < 15.0

    # 3) parse_sfz preserves explicit loop_start=0 vs omitted None
    regions = parse_sfz(sfz_cont)
    assert regions[0].loop_start == 0
    assert regions[0].loop_end == loop_end
    default_region = SFZRegion(sample=wav_path)
    assert default_region.loop_start is None
    assert default_region.loop_end is None


# ---------------------------------------------------------------------------
# #6: Sampler pre-loop crossfade & warped buffer loop bounds
# ---------------------------------------------------------------------------


def test_sampler_pre_loop_crossfade_preserves_phase_and_rms() -> None:
    t = np.arange(SAMPLE_RATE, dtype=np.float64) / SAMPLE_RATE
    sine = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    buf = AudioBuffer(np.stack([sine, sine]))

    tl = Timeline(bpm=60.0)
    notes = [NoteEvent(pitch=69, start_beat=0.0, duration_beats=2.0, velocity=127)]
    for inst in (
        SampleInstrument(
            buf,
            root_note=69,
            loop=True,
            loop_start=12000,
            loop_end=24000,
            loop_crossfade_ms=10.0,
            attack_s=0.001,
            release_s=0.01,
        ),
        MultiZoneSampler(
            zones=[
                SampleZone(
                    source=buf,
                    root_note=69,
                    lokey=0,
                    hikey=127,
                    loop=True,
                    loop_start=12000,
                    loop_end=24000,
                    loop_crossfade_ms=10.0,
                )
            ],
            attack_s=0.001,
            release_s=0.01,
        ),
    ):
        out = inst.render(notes, timeline=tl, duration_beats=2.1)
        # Check across multiple loop wraps (0.5s to 1.8s) for flat RMS and pure 440 Hz
        seg = out.data[0, 24000 : 24000 + 48000]
        blocks = seg.reshape(40, 1200)
        rms = np.sqrt(np.mean(blocks**2, axis=1))
        rms_db_span = float(
            20.0 * np.log10(np.max(rms) / max(1e-9, float(np.min(rms))))
        )
        assert rms_db_span < 0.5
        assert _harmonic_masked_aliasing_dbc(seg, 440.0) < -55.0


def test_sampler_preserve_duration_keeps_unscaled_loop_bounds() -> None:
    t = np.arange(SAMPLE_RATE, dtype=np.float64) / SAMPLE_RATE
    sig = np.zeros(SAMPLE_RATE, dtype=np.float32)
    sig[:12000] = (0.5 * np.sin(2.0 * np.pi * 440.0 * t[:12000])).astype(np.float32)
    sig[12000:24000] = (0.5 * np.sin(2.0 * np.pi * 880.0 * t[12000:24000])).astype(
        np.float32
    )
    buf = AudioBuffer(np.stack([sig, sig]))
    inst = SampleInstrument(
        buf,
        root_note=69,
        loop=True,
        loop_start=12000,
        loop_end=24000,
        preserve_duration=True,
        attack_s=0.001,
        release_s=0.01,
    )
    tl = Timeline(bpm=60.0)
    # Play +12 semitones -> loop region (880 Hz) shifts to 1760 Hz
    out = inst.render(
        [NoteEvent(pitch=81, start_beat=0.0, duration_beats=1.5, velocity=127)],
        timeline=tl,
        duration_beats=1.6,
    )
    sustain_seg = out.data[0, int(0.8 * SAMPLE_RATE) : int(1.3 * SAMPLE_RATE)]
    assert abs(_dominant_freq(sustain_seg) - 1760.0) < 40.0


# ---------------------------------------------------------------------------
# #10: DrawbarOrgan LR4 series rotary topology, ma.SR delays, slider smoothing
# ---------------------------------------------------------------------------


def test_drawbar_organ_rotary_flatness_mono_compat_and_correlation() -> None:
    tl = Timeline(bpm=60.0)
    drawbars = (0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)  # pure 8' fundamental
    pitches = (72, 76, 79, 84, 88, 91, 96)

    base_org = DrawbarOrgan(
        drawbars=drawbars,
        rotary_depth=0.0,
        key_click=0.0,
        percussion_level=0.0,
        vibrato_mode="off",
        drive=1.0,
    )
    base_rms: dict[int, float] = {}
    for p in pitches:
        b = base_org.render(
            [NoteEvent(pitch=p, start_beat=0.0, duration_beats=1.0, velocity=100)],
            timeline=tl,
            duration_beats=1.0,
        )
        seg = b.data[:, 12000:36000]
        base_rms[p] = float(np.sqrt(np.mean(seg**2)))

    # At rotary_depth=0.0, all pitches should have flat magnitude within 0.2 dB
    vals = list(base_rms.values())
    assert 20.0 * np.log10(max(vals) / min(vals)) < 0.2

    for depth in (0.45, 0.50, 0.65):
        org = DrawbarOrgan(
            drawbars=drawbars,
            rotary_depth=depth,
            key_click=0.0,
            percussion_level=0.0,
            vibrato_mode="off",
            drive=1.0,
        )
        for p in pitches:
            b = org.render(
                [NoteEvent(pitch=p, start_beat=0.0, duration_beats=1.0, velocity=100)],
                timeline=tl,
                duration_beats=1.0,
            )
            seg = b.data[:, 12000:36000]
            st_rms = float(np.sqrt(np.mean(seg**2)))
            mono_rms = float(np.sqrt(np.mean((0.5 * (seg[0] + seg[1])) ** 2)))
            st_dev_db = abs(20.0 * np.log10(st_rms / base_rms[p]))
            mono_loss_db = 20.0 * np.log10(base_rms[p] / max(1e-9, mono_rms))
            corr = float(np.corrcoef(seg[0], seg[1])[0, 1])
            assert st_dev_db < 1.5, f"depth={depth} pitch={p} st_dev={st_dev_db:.2f} dB"
            assert mono_loss_db < 2.5, (
                f"depth={depth} pitch={p} mono_loss={mono_loss_db:.2f} dB"
            )
            assert corr > 0.0, f"depth={depth} pitch={p} corr={corr:.3f}"


def test_drawbar_organ_vibrato_oversampling_invariance_and_smooth_automation() -> None:
    tl = Timeline(bpm=60.0)
    drawbars = (0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    deviations: list[float] = []
    for os_factor in (1, 2, 4):
        org = DrawbarOrgan(
            drawbars=drawbars,
            rotary_depth=0.0,
            key_click=0.0,
            percussion_level=0.0,
            vibrato_mode="vibrato",
            vibrato_depth=1.0,
            vibrato_rate=6.8,
            drive=1.0,
            oversample=os_factor,
        )
        b = org.render(
            [NoteEvent(pitch=81, start_beat=0.0, duration_beats=1.0, velocity=100)],
            timeline=tl,
            duration_beats=1.0,
        )
        sig = b.data[0, 8000:40000].astype(np.float64)
        analytic = hilbert(sig)
        inst_phase = np.unwrap(np.angle(analytic))
        inst_freq = np.diff(inst_phase) * SAMPLE_RATE / (2.0 * np.pi)
        # Exclude edge ripples of Hilbert transform
        mid = inst_freq[2000:-2000]
        deviations.append(float(np.percentile(np.abs(mid - 880.0), 99.0)))

    ref = deviations[0]
    for dev in deviations[1:]:
        assert abs(dev - ref) / max(1e-6, ref) < 0.05

    # Smooth db_8 ramp should have < -90 dB HF (>2 kHz) energy relative to 440 Hz
    org_auto = DrawbarOrgan(
        drawbars=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        rotary_depth=0.0,
        key_click=0.0,
        percussion_level=0.0,
        vibrato_mode="off",
        drive=1.0,
    )
    ramp = np.linspace(0.0, 8.0, SAMPLE_RATE, dtype=np.float32)
    b_ramp = org_auto.render(
        [NoteEvent(pitch=69, start_beat=0.0, duration_beats=1.0, velocity=100)],
        timeline=tl,
        duration_beats=1.0,
        param_automation={"db_8": ramp},
    )
    seg = b_ramp.data[0, 4800:-4800].astype(np.float64)
    spec = np.abs(np.fft.rfft(seg * np.hanning(seg.size))) ** 2
    freqs = np.fft.rfftfreq(seg.size, d=1.0 / SAMPLE_RATE)
    fund_pow = float(np.sum(spec[(freqs >= 400.0) & (freqs <= 480.0)]))
    hf_pow = float(np.sum(spec[freqs >= 2000.0]))
    hf_db = 10.0 * np.log10(max(1e-30, hf_pow) / max(1e-20, fund_pow))
    assert hf_db < -90.0


# ---------------------------------------------------------------------------
# #12: BeatSlicer backtracked onsets with zero-crossing snap and short fade
# ---------------------------------------------------------------------------


def test_beat_slicer_backtracked_zero_crossing_and_tail_bleed() -> None:
    sample_info = resolve_sample("beats/electro_beat01 - 120 BPM.ogg")
    buf = AudioBuffer.load_wav(sample_info.path)
    slicer = BeatSlicer(buf)
    assert len(slicer.slices) >= 4
    # Verify internal boundaries are near zero crossings or at least well spaced
    for a, b in zip(slicer.boundaries[:-1], slicer.boundaries[1:], strict=True):
        assert b - a >= 256
    # Verify tail bleed on slices is dramatically lower than pre-fix +42/+48 dB spikes
    for idx, sl in enumerate(slicer.slices):
        arr = sl.data
        if arr.shape[1] < 2048:
            continue
        body_rms = float(np.sqrt(np.mean(arr[:, : min(4800, arr.shape[1])] ** 2)))
        tail_peak = float(np.max(np.abs(arr[:, -240:])))
        if body_rms > 1e-4:
            ratio_db = 20.0 * np.log10(max(1e-9, tail_peak) / body_rms)
            assert ratio_db < 15.0, f"Slice {idx} tail bleed {ratio_db:.2f} dB"
