"""Tests for native librosa musical analysis and Ableton-style audio-to-MIDI transcription."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

import vibewhl.core as analysis_mod
from vibewhl.core import (
    KeyEstimate,
    MusicalAnalysisReport,
    OnsetResult,
    TempoResult,
    analyze_musical,
    audio_to_midi,
    detect_key,
    detect_onsets,
    detect_tempo,
    transcribe_drums,
    transcribe_harmony,
    transcribe_melody,
)
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.pattern import Pattern
from vibewhl.theory.harmony import Key


def _stereo(mono: np.ndarray) -> AudioBuffer:
    arr = mono.astype(np.float32, copy=False)
    return AudioBuffer(np.vstack([arr, arr]))


def _midi_to_hz(midi: int) -> float:
    return 440.0 * (2.0 ** ((midi - 69) / 12.0))


def _make_click_track(bpm: float, duration_sec: float) -> AudioBuffer:
    n = round(duration_sec * SAMPLE_RATE)
    y = np.zeros(n, dtype=np.float32)
    step_samples = round((60.0 / bpm) * SAMPLE_RATE)
    click_len = round(0.025 * SAMPLE_RATE)
    t_click = np.arange(click_len, dtype=np.float64) / SAMPLE_RATE
    env = np.exp(-t_click * 140.0)
    click = (0.7 * env * np.sin(2.0 * np.pi * 1200.0 * t_click)).astype(np.float32)
    pos = 0
    while pos + click_len <= n:
        y[pos : pos + click_len] += click
        pos += step_samples
    return _stereo(y)


def _make_melody(
    notes: list[tuple[int, float, float]],
    *,
    bpm: float = 120.0,
    total_beats: float = 8.0,
) -> AudioBuffer:
    sec_per_beat = 60.0 / bpm
    n = round(total_beats * sec_per_beat * SAMPLE_RATE)
    y = np.zeros(n, dtype=np.float64)
    for midi, start_b, dur_b in notes:
        s0 = round(start_b * sec_per_beat * SAMPLE_RATE)
        s1 = min(n, round((start_b + dur_b) * sec_per_beat * SAMPLE_RATE))
        if s1 <= s0:
            continue
        seg_n = s1 - s0
        t = np.arange(seg_n, dtype=np.float64) / SAMPLE_RATE
        freq = _midi_to_hz(midi)
        fade = min(int(0.015 * SAMPLE_RATE), seg_n // 4)
        env = np.ones(seg_n, dtype=np.float64)
        if fade > 1:
            env[:fade] = np.linspace(0.0, 1.0, fade)
            env[-fade:] = np.linspace(1.0, 0.0, fade)
        wave = 0.5 * (
            np.sin(2.0 * np.pi * freq * t) + 0.25 * np.sin(2.0 * np.pi * 2.0 * freq * t)
        )
        y[s0:s1] += wave * env
    return _stereo(y.astype(np.float32))


def _make_chords(
    chords: list[tuple[list[int], float, float]],
    *,
    bpm: float = 120.0,
    total_beats: float = 8.0,
) -> AudioBuffer:
    sec_per_beat = 60.0 / bpm
    n = round(total_beats * sec_per_beat * SAMPLE_RATE)
    y = np.zeros(n, dtype=np.float64)
    for pitches, start_b, dur_b in chords:
        s0 = round(start_b * sec_per_beat * SAMPLE_RATE)
        s1 = min(n, round((start_b + dur_b) * sec_per_beat * SAMPLE_RATE))
        if s1 <= s0:
            continue
        seg_n = s1 - s0
        t = np.arange(seg_n, dtype=np.float64) / SAMPLE_RATE
        fade = min(int(0.02 * SAMPLE_RATE), seg_n // 4)
        env = np.ones(seg_n, dtype=np.float64)
        if fade > 1:
            env[:fade] = np.linspace(0.0, 1.0, fade)
            env[-fade:] = np.linspace(1.0, 0.0, fade)
        scale = 0.7 / max(1, len(pitches))
        for midi in pitches:
            freq = _midi_to_hz(midi)
            y[s0:s1] += scale * np.sin(2.0 * np.pi * freq * t) * env
    return _stereo(y.astype(np.float32))


def _make_drum_loop(bpm: float = 120.0) -> AudioBuffer:
    """Synthetic kick (beat 0, 2), snare (beat 1, 3), closed hat (beat 0.5, 1.5, 2.5, 3.5)."""
    rng = np.random.default_rng(42)
    sec_per_beat = 60.0 / bpm
    total_sec = 4.0 * sec_per_beat
    n = round(total_sec * SAMPLE_RATE)
    y = np.zeros(n, dtype=np.float64)

    def _add_kick(beat: float) -> None:
        s0 = round(beat * sec_per_beat * SAMPLE_RATE)
        dur = round(0.14 * SAMPLE_RATE)
        s1 = min(n, s0 + dur)
        t = np.arange(s1 - s0, dtype=np.float64) / SAMPLE_RATE
        # Pitch-swept sub sine 120 Hz -> 52 Hz
        freq = 52.0 + 70.0 * np.exp(-t * 35.0)
        phase = 2.0 * np.pi * np.cumsum(freq) / SAMPLE_RATE
        y[s0:s1] += 0.85 * np.sin(phase) * np.exp(-t * 20.0)

    def _add_snare(beat: float) -> None:
        s0 = round(beat * sec_per_beat * SAMPLE_RATE)
        dur = round(0.12 * SAMPLE_RATE)
        s1 = min(n, s0 + dur)
        t = np.arange(s1 - s0, dtype=np.float64) / SAMPLE_RATE
        body = 0.55 * np.sin(2.0 * np.pi * 320.0 * t) * np.exp(-t * 25.0)
        mid_tone = 0.35 * np.sin(2.0 * np.pi * 880.0 * t) * np.exp(-t * 30.0)
        y[s0:s1] += body + mid_tone

    def _add_hat(beat: float) -> None:
        s0 = round(beat * sec_per_beat * SAMPLE_RATE)
        dur = round(0.045 * SAMPLE_RATE)
        s1 = min(n, s0 + dur)
        t = np.arange(s1 - s0, dtype=np.float64) / SAMPLE_RATE
        noise = rng.standard_normal(s1 - s0)
        # First-order high-pass to push energy > 4 kHz
        hp = np.diff(noise, prepend=0.0)
        hp = np.diff(hp, prepend=0.0)
        hp = hp / (np.max(np.abs(hp)) + 1e-8)
        y[s0:s1] += 0.5 * hp * np.exp(-t * 85.0)

    for b in (0.0, 2.0):
        _add_kick(b)
    for b in (1.0, 3.0):
        _add_snare(b)
    for b in (0.5, 1.5, 2.5, 3.5):
        _add_hat(b)

    return _stereo(y.astype(np.float32))


def test_lazy_librosa_import_and_dawdreamer_order() -> None:
    """Importing vibewhl.analysis must not eagerly import librosa or numba (ADR 0005)."""
    code = (
        "import sys\n"
        "import vibewhl.analysis\n"
        "assert 'dawdreamer' not in sys.modules, 'dawdreamer must be lazily imported'\n"
        "assert 'librosa' not in sys.modules, 'librosa must not be eagerly imported'\n"
        "assert 'numba' not in sys.modules, 'numba must not be eagerly imported'\n"
        "for sym in ('analyze_musical', 'detect_tempo', 'detect_key', 'detect_onsets', "
        "'transcribe_melody', 'transcribe_drums', 'transcribe_harmony', 'audio_to_midi'):\n"
        "    assert hasattr(vibewhl.analysis, sym), f'missing export {sym}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Subprocess failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    )


def test_detect_tempo_click_track_and_full_clip_duration() -> None:
    # 15-second clip (> 12s cap in reverse_engineer.py) to verify configurable full-clip analysis
    click = _make_click_track(bpm=120.0, duration_sec=15.0)
    full_res = detect_tempo(click)
    assert isinstance(full_res, TempoResult)
    assert full_res.bpm == pytest.approx(120.0, abs=3.0)
    assert full_res.duration_analyzed_sec == pytest.approx(15.0, abs=0.05)
    assert len(full_res.beat_times) >= 24
    assert full_res.beat_times[-1] > 12.5
    assert full_res.confidence > 0.5

    # Explicit max_duration_sec caps analysis window
    capped_res = detect_tempo(click, max_duration_sec=5.0)
    assert capped_res.duration_analyzed_sec == pytest.approx(5.0, abs=0.05)
    assert all(t <= 5.1 for t in capped_res.beat_times)


def test_detect_onsets_impulses() -> None:
    click = _make_click_track(bpm=120.0, duration_sec=4.0)
    res = detect_onsets(click)
    assert isinstance(res, OnsetResult)
    assert len(res.onset_times) >= 6
    assert len(res.onset_times) == len(res.onset_frames) == len(res.onset_strengths)
    # Onsets should fall near 0.5s grid spacing (120 BPM)
    diffs = np.diff(np.asarray(res.onset_times))
    assert float(np.median(diffs)) == pytest.approx(0.5, abs=0.06)


def test_detect_key_major_and_minor() -> None:
    # C major progression: C - F - G - C
    c_maj_buf = _make_chords(
        [
            ([60, 64, 67], 0.0, 2.0),
            ([65, 69, 72], 2.0, 2.0),
            ([67, 71, 74], 4.0, 2.0),
            ([60, 64, 67], 6.0, 2.0),
        ],
        bpm=120.0,
        total_beats=8.0,
    )
    est_maj = detect_key(c_maj_buf)
    assert isinstance(est_maj, KeyEstimate)
    assert est_maj.tonic == "C"
    assert est_maj.mode == "major"
    assert est_maj.confidence > 0.4
    assert est_maj.to_key() == Key("C", "major")
    assert len(est_maj.chroma) == 12

    # A minor progression: Am - Dm - Em - Am
    a_min_buf = _make_chords(
        [
            ([57, 60, 64], 0.0, 2.0),
            ([62, 65, 69], 2.0, 2.0),
            ([64, 67, 71], 4.0, 2.0),
            ([57, 60, 64], 6.0, 2.0),
        ],
        bpm=120.0,
        total_beats=8.0,
    )
    est_min = detect_key(a_min_buf)
    assert est_min.tonic == "A"
    assert est_min.mode == "minor"
    assert est_min.confidence > 0.35
    assert est_min.to_key() == Key("A", "minor")


def test_analyze_musical_combined_report() -> None:
    buf = _make_click_track(bpm=120.0, duration_sec=4.0)
    rep = analyze_musical(buf)
    assert isinstance(rep, MusicalAnalysisReport)
    assert rep.bpm == pytest.approx(120.0, abs=3.0)
    assert len(rep.beat_times) >= 5
    assert len(rep.onset_times) >= 5
    assert rep.key.mode in ("major", "minor")
    parsed = json.loads(rep.to_json())
    assert parsed["tempo"]["bpm"] == rep.bpm
    assert "Musical Analysis" in rep.summary_text()


def test_transcribe_melody_recovers_pitches_and_quantizes() -> None:
    # C4 (60), E4 (64), G4 (67), C5 (72) - 1 beat each at 120 BPM
    src = [(60, 0.0, 0.9), (64, 1.0, 0.9), (67, 2.0, 0.9), (72, 3.0, 0.9)]
    buf = _make_melody(src, bpm=120.0, total_beats=4.0)

    with pytest.warns(DeprecationWarning, match="transcription"):
        pat = transcribe_melody(buf, bpm=120.0, quantize_beats=0.25)
    assert isinstance(pat, Pattern)
    pitches = [n.pitch for n in pat.notes]
    for expected_pitch in (60, 64, 67, 72):
        assert expected_pitch in pitches, f"Expected MIDI {expected_pitch} in {pitches}"
    # Verify quantization grid alignment
    for n in pat.notes:
        assert (n.start_beat / 0.25) == pytest.approx(
            round(n.start_beat / 0.25), abs=1e-5
        )

    # Also test unquantized via audio_to_midi dispatcher
    pat_unq = audio_to_midi(buf, mode="melody", bpm=120.0, quantize_beats=None)
    assert len(pat_unq.notes) >= 4


def test_transcribe_drums_classifies_kick_snare_and_hat() -> None:
    buf = _make_drum_loop(bpm=120.0)
    with pytest.warns(DeprecationWarning, match="transcription"):
        pat = transcribe_drums(buf, bpm=120.0, quantize_beats=0.25)
    assert isinstance(pat, Pattern)
    assert len(pat.notes) >= 6
    assert all(n.channel == 9 for n in pat.notes)
    detected_pitches = {n.pitch for n in pat.notes}
    assert 36 in detected_pitches, f"Expected kick (36) in {detected_pitches}"
    assert 38 in detected_pitches, f"Expected snare (38) in {detected_pitches}"
    assert detected_pitches & {42, 46}, f"Expected hi-hat (42/46) in {detected_pitches}"


def test_transcribe_harmony_recovers_chord_pitches() -> None:
    # Sustained C major triad (C4=60, E4=64, G4=67) followed by A minor triad (A3=57, C4=60, E4=64)
    buf = _make_chords(
        [
            ([60, 64, 67], 0.0, 2.0),
            ([57, 60, 64], 2.0, 2.0),
        ],
        bpm=120.0,
        total_beats=4.0,
    )
    with pytest.warns(DeprecationWarning, match="transcription"):
        pat = transcribe_harmony(buf, bpm=120.0, quantize_beats=0.25)
    assert isinstance(pat, Pattern)
    detected_pcs = {n.pitch % 12 for n in pat.notes}
    # Expect all triad pitch classes (C=0, E=4, G=7, A=9) to be recovered
    for expected_pc in (0, 4, 7, 9):
        assert expected_pc in detected_pcs, (
            f"Expected pitch class {expected_pc} in {detected_pcs}"
        )


def test_silent_and_invalid_inputs() -> None:
    silent = AudioBuffer(np.zeros((2, SAMPLE_RATE), dtype=np.float32))
    rep = analyze_musical(silent)
    assert rep.bpm == 0.0
    assert rep.beat_times == []
    assert rep.onset_times == []
    assert rep.key.confidence == 0.0

    with pytest.warns(DeprecationWarning, match="transcription"):
        assert transcribe_melody(silent, bpm=120.0).notes == []
    with pytest.warns(DeprecationWarning, match="transcription"):
        assert transcribe_drums(silent, bpm=120.0).notes == []
    with pytest.warns(DeprecationWarning, match="transcription"):
        assert transcribe_harmony(silent, bpm=120.0).notes == []

    with pytest.raises(ValueError, match="Invalid transcription mode"):
        audio_to_midi(silent, mode="vocals")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="max_duration_sec"):
        detect_tempo(silent, max_duration_sec=-1.0)

    # Ensure AudioAnalysisReport remains backward-compatible and exported alongside new API
    assert hasattr(analysis_mod, "AudioAnalysisReport")
    assert hasattr(analysis_mod, "analyze_audio")


def test_deprecated_musical_analysis_audio_to_midi_warns_and_delegates() -> None:
    from vibewhl.core import musical_analysis as ma

    silent = AudioBuffer(np.zeros((2, SAMPLE_RATE // 4), dtype=np.float32))
    with pytest.warns(DeprecationWarning, match="transcription"):
        pat = ma.audio_to_midi(silent, mode="melody", bpm=120.0)  # noqa: TID251
    assert isinstance(pat, Pattern)
    assert pat.notes == []


def test_deprecated_musical_analysis_audio_to_midi_accepts_1d_ndarray() -> None:
    from vibewhl.core import musical_analysis as ma

    mono = np.zeros(SAMPLE_RATE // 4, dtype=np.float32)
    with pytest.warns(DeprecationWarning, match="transcription"):
        pat = ma.audio_to_midi(mono, mode="melody", bpm=120.0)  # noqa: TID251
    assert isinstance(pat, Pattern)
    assert pat.notes == []
