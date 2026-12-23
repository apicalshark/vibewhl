"""CI sample hygiene gate for all bundled audio assets in src/vibewhl/data/samples/."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import soundfile as sf

from vibewhl.core.buffer import _measure_true_peak_linear
from vibewhl.core.timeline import NoteEvent, Timeline
from vibewhl.instruments.sample_library import AUDIO_EXTENSIONS, SAMPLES_DIR
from vibewhl.instruments.sfz import SFZInstrument

MIN_SAMPLE_RATE: int = 44100
MAX_TRUE_PEAK_DBTP: float = -1.0
MAX_TRUE_PEAK_LINEAR: float = float(10.0 ** (MAX_TRUE_PEAK_DBTP / 20.0))
CLIP_THRESHOLD: float = 0.999
MAX_CLIP_RUN: int = 2
MAX_DC_OFFSET: float = 0.002
MAX_BOUNDARY_AMPLITUDE: float = 0.01

# Explicit allowlist of intentional single-cycle oscillator shapes and unipolar
# modulation/LFO waveforms whose DC offset, full-scale plateaus, and hard edges
# are part of their intended DSP behavior.
MODULATION_AND_WAVEFORM_ALLOWLIST: frozenset[str] = frozenset(
    {
        "shapes/additive.wav",
        "shapes/additive2.wav",
        "shapes/bunglist.wav",
        "shapes/bunglist2.wav",
        "shapes/bunglist3.wav",
        "shapes/bunglist4.wav",
        "shapes/bunglist5.wav",
        "shapes/bunglist6.wav",
        "shapes/bunglist7.wav",
        "shapes/bunglist8.wav",
        "shapes/bunglist9.wav",
        "shapes/harmonics.wav",
        "shapes/low_sine.wav",
        "shapes/micro.wav",
        "shapes/moog.wav",
        "shapes/roundbass.wav",
        "shapes/roundsaw.ogg",
        "shapes/saw+sine.wav",
        "shapes/sine_dist.ogg",
        "shapes/smooth_inv_saw.ogg",
        "shapes/smooth_inv_saw2.ogg",
        "shapes/smooth_inv_saw_dist.ogg",
        "shapes/technobass.wav",
        "shapes/technosynth1.wav",
        "shapes/technosynth2.wav",
        "shapes/technosynth3.wav",
        "shapes/technosynth4.wav",
        "shapes/technosynth5.wav",
        "shapes/technosynth6.wav",
        "shapes/vowel_a.wav",
        "shapes/vowel_u.wav",
        "waveforms/10saw.flac",
        "waveforms/10sine.flac",
        "waveforms/10sqr.flac",
        "waveforms/10tri.flac",
        "waveforms/analogsqr.flac",
        "waveforms/fmsaw1.flac",
        "waveforms/fmsine.flac",
        "waveforms/fmsine2.flac",
        "waveforms/halfsine.flac",
        "waveforms/impulse.flac",
        "waveforms/lfo_trancegate_quarter.flac",
        "waveforms/lfo_trancegate_sawdecay_quarter.flac",
        "waveforms/lfo_trancegate_sinedecay_quarter.flac",
        "waveforms/lfo_trancegate_triplet_half.flac",
        "waveforms/lfo_trancegate_triplet_half_2.flac",
        "waveforms/lfo_trancegate_triplet_quarter.flac",
        "waveforms/lfo_trancegate_whole.flac",
        "waveforms/lfo_trancegate_whole_2.flac",
        "waveforms/modsqr.flac",
        "waveforms/saw1.flac",
        "waveforms/saw2.flac",
        "waveforms/sinesaw.flac",
        "waveforms/w2_addsyn.flac",
        "waveforms/w2_angrysaw.flac",
        "waveforms/w2_hexagon.flac",
        "waveforms/w2_invsine.flac",
        "waveforms/w2_invsineabs.flac",
        "waveforms/w2_invsinehalf.flac",
        "waveforms/w2_noisy.flac",
        "waveforms/w2_rad.flac",
        "waveforms/w2_sawsine.flac",
        "waveforms/w2_sharp.flac",
        "waveforms/w2_w-wave.flac",
    }
)


@dataclass(frozen=True)
class HygieneReport:
    sample_rate: int
    true_peak_linear: float
    true_peak_dbtp: float
    max_clip_run: int
    max_dc_offset: float
    start_amplitude: float
    end_amplitude: float


def _max_clip_run(frames_ch: np.ndarray, threshold: float = CLIP_THRESHOLD) -> int:
    if frames_ch.size == 0:
        return 0
    best = 0
    for ch in range(frames_ch.shape[1]):
        clipped = np.abs(frames_ch[:, ch]) >= threshold
        if not np.any(clipped):
            continue
        edges = np.diff(np.concatenate(([0], clipped.view(np.int8), [0])))
        starts = np.where(edges == 1)[0]
        ends = np.where(edges == -1)[0]
        best = max(best, int((ends - starts).max()))
    return best


def _inspect_waveform(frames_ch: np.ndarray, sample_rate: int) -> HygieneReport:
    arr = np.asarray(frames_ch, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    if arr.shape[0] == 0:
        return HygieneReport(
            sample_rate=sample_rate,
            true_peak_linear=0.0,
            true_peak_dbtp=-120.0,
            max_clip_run=0,
            max_dc_offset=0.0,
            start_amplitude=0.0,
            end_amplitude=0.0,
        )
    tp_lin = _measure_true_peak_linear(arr, sample_rate=sample_rate, oversample=8)
    tp_db = 20.0 * math.log10(tp_lin) if tp_lin > 0.0 else -120.0
    dc = float(np.max(np.abs(np.mean(arr.astype(np.float64), axis=0))))
    start_amp = float(np.max(np.abs(arr[0])))
    end_amp = float(np.max(np.abs(arr[-1])))
    clip_run = _max_clip_run(arr)
    return HygieneReport(
        sample_rate=sample_rate,
        true_peak_linear=tp_lin,
        true_peak_dbtp=tp_db,
        max_clip_run=clip_run,
        max_dc_offset=dc,
        start_amplitude=start_amp,
        end_amplitude=end_amp,
    )


def _check_violations(rel_path: str, report: HygieneReport) -> list[str]:
    violations: list[str] = []
    if report.sample_rate < MIN_SAMPLE_RATE:
        violations.append(
            f"sample_rate={report.sample_rate} Hz (< {MIN_SAMPLE_RATE} Hz)"
        )
    if rel_path in MODULATION_AND_WAVEFORM_ALLOWLIST:
        return violations
    if report.true_peak_linear > MAX_TRUE_PEAK_LINEAR:
        violations.append(
            f"true_peak={report.true_peak_dbtp:+.2f} dBTP (> {MAX_TRUE_PEAK_DBTP:.1f} dBTP)"
        )
    if report.max_clip_run > MAX_CLIP_RUN:
        violations.append(f"clip_run={report.max_clip_run} (> {MAX_CLIP_RUN})")
    if report.max_dc_offset >= MAX_DC_OFFSET:
        violations.append(
            f"dc_offset={report.max_dc_offset:.5f} (>= {MAX_DC_OFFSET:.3f})"
        )
    if report.start_amplitude >= MAX_BOUNDARY_AMPLITUDE:
        violations.append(
            f"start_amp={report.start_amplitude:.4f} (>= {MAX_BOUNDARY_AMPLITUDE:.2f})"
        )
    if report.end_amplitude >= MAX_BOUNDARY_AMPLITUDE:
        violations.append(
            f"end_amp={report.end_amplitude:.4f} (>= {MAX_BOUNDARY_AMPLITUDE:.2f})"
        )
    return violations


def test_allowlist_entries_exist_and_are_scoped_to_modulation_dirs() -> None:
    assert len(MODULATION_AND_WAVEFORM_ALLOWLIST) > 0
    for rel in sorted(MODULATION_AND_WAVEFORM_ALLOWLIST):
        assert rel.startswith(("shapes/", "waveforms/")), (
            f"Allowlisted path {rel!r} must live under shapes/ or waveforms/"
        )
        assert (SAMPLES_DIR / rel).is_file(), f"Stale allowlist entry: {rel!r}"


def test_bundled_samples_pass_hygiene_gate() -> None:
    audio_files = sorted(
        p
        for p in SAMPLES_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    )
    assert len(audio_files) >= 250

    failures: list[str] = []
    for path in audio_files:
        rel = path.relative_to(SAMPLES_DIR).as_posix()
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        assert np.all(np.isfinite(data)), f"Non-finite samples in {rel}"
        report = _inspect_waveform(data, sr)
        violations = _check_violations(rel, report)
        if violations:
            failures.append(f"{rel}: {'; '.join(violations)}")

    assert not failures, (
        f"Bundled sample hygiene gate failed for {len(failures)} file(s):\n"
        + "\n".join(f"  - {line}" for line in failures)
    )


def test_hygiene_gate_detects_synthetic_violations() -> None:
    sr = 48000
    t = np.arange(sr // 4, dtype=np.float32) / sr
    clean = (0.5 * np.sin(2.0 * np.pi * 440.0 * t))[:, np.newaxis]
    # Apply 2 ms fade-in/out so boundaries are clean
    ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(96, dtype=np.float32) / 96.0))
    clean[:96, 0] *= ramp
    clean[-96:, 0] *= ramp[::-1]
    assert _check_violations("drums/clean_test.ogg", _inspect_waveform(clean, sr)) == []

    # 1. Low sample rate
    low_sr_errs = _check_violations("drums/low_sr.ogg", _inspect_waveform(clean, 22050))
    assert any("sample_rate=22050" in e for e in low_sr_errs)

    # 2. Excessive true peak
    hot = clean * 1.9
    tp_errs = _check_violations("drums/hot.ogg", _inspect_waveform(hot, sr))
    assert any("true_peak=" in e for e in tp_errs)

    # 3. Clip run >= 3
    clipped = clean.copy()
    clipped[1000:1005, 0] = 1.0
    clip_errs = _check_violations("drums/clipped.ogg", _inspect_waveform(clipped, sr))
    assert any("clip_run=5" in e for e in clip_errs)

    # 4. DC offset >= 0.002
    dc_biased = clean + 0.02
    dc_errs = _check_violations("drums/dc.ogg", _inspect_waveform(dc_biased, sr))
    assert any("dc_offset=" in e for e in dc_errs)

    # 5. Abrupt start and end clicks
    clicky = clean.copy()
    clicky[0, 0] = 0.25
    clicky[-1, 0] = -0.18
    edge_errs = _check_violations("drums/clicky.ogg", _inspect_waveform(clicky, sr))
    assert any("start_amp=" in e for e in edge_errs)
    assert any("end_amp=" in e for e in edge_errs)

    # 6. Allowlisted waveform exempts DC/edge/peak, but still enforces sample rate
    allow_path = "waveforms/lfo_trancegate_quarter.flac"
    assert _check_violations(allow_path, _inspect_waveform(clicky + 0.2, 48000)) == []
    assert any(
        "sample_rate=22050" in e
        for e in _check_violations(allow_path, _inspect_waveform(clicky + 0.2, 22050))
    )


def test_starter_sfz_instruments_render_cleanly_without_dc_or_clipping() -> None:
    tl = Timeline(bpm=120.0)
    sfz_dir = SAMPLES_DIR.parent / "sfz"

    drum_kit = SFZInstrument(sfz_dir / "drum_kit.sfz")
    drum_buf = drum_kit.render(
        [
            NoteEvent(pitch=36, start_beat=0.0, duration_beats=0.5, velocity=115),
            NoteEvent(pitch=46, start_beat=1.0, duration_beats=0.5, velocity=115),
        ],
        timeline=tl,
        duration_beats=2.0,
    )
    assert np.all(np.isfinite(drum_buf.data))
    assert drum_buf.peak_dbfs() > -24.0
    assert float(np.max(np.abs(np.mean(drum_buf.data, axis=1)))) < MAX_DC_OFFSET

    piano = SFZInstrument(sfz_dir / "piano.sfz")
    piano_buf = piano.render(
        [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.5, velocity=120)],
        timeline=tl,
        duration_beats=2.0,
    )
    assert np.all(np.isfinite(piano_buf.data))
    assert piano_buf.peak_dbfs() > -24.0
    assert float(np.max(np.abs(np.mean(piano_buf.data, axis=1)))) < MAX_DC_OFFSET
