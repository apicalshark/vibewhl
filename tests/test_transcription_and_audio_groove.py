"""Tests for librosa audio-to-MIDI transcription and audio groove extraction bridges."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import vibewhl
import vibewhl.core
import vibewhl.theory
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.pattern import Pattern
from vibewhl.core.playlist import AudioClip
from vibewhl.core.timeline import NoteEvent, Timeline
from vibewhl.core.transcription import audio_to_midi, extract_groove_from_audio
from vibewhl.instruments.sampler import BeatSlicer
from vibewhl.theory.groove import (
    GrooveTemplate,
    apply_groove,
    extract_groove,
)

_BUNDLED_909_LOOP = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "vibewhl"
    / "data"
    / "samples"
    / "beats"
    / "909beat01 - 122 BPM.ogg"
)


def _midi_to_hz(midi_pitch: int) -> float:
    return 440.0 * (2.0 ** ((midi_pitch - 69) / 12.0))


def _synth_sine_melody(
    notes: list[tuple[int, float, float, float]],
    *,
    bpm: float = 120.0,
    total_beats: float = 4.0,
) -> AudioBuffer:
    tl = Timeline(bpm=bpm)
    n_total = tl.beats_to_samples(total_beats)
    mono = np.zeros(n_total, dtype=np.float64)
    for pitch, start_beat, dur_beats, amp in notes:
        s0 = tl.beats_to_samples(start_beat)
        s1 = min(n_total, tl.beats_to_samples(start_beat + dur_beats))
        length = s1 - s0
        if length <= 0:
            continue
        t = np.arange(length, dtype=np.float64) / SAMPLE_RATE
        env = np.ones(length, dtype=np.float64)
        fade = min(480, length // 6)
        if fade > 1:
            env[:fade] = np.linspace(0.0, 1.0, fade)
            env[-fade:] = np.linspace(1.0, 0.0, fade)
        mono[s0:s1] += amp * env * np.sin(2.0 * np.pi * _midi_to_hz(pitch) * t)
    sig = mono.astype(np.float32)
    return AudioBuffer(np.vstack([sig, sig]))


def _synth_drum_hit(
    voice: str, *, length: int = 4800, amp: float = 0.85, seed: int = 0
) -> np.ndarray:
    t = np.arange(length, dtype=np.float64) / SAMPLE_RATE
    rng = np.random.default_rng(seed)
    if voice == "kick":
        # Low-frequency pitch-swept sine thump (110 Hz -> 52 Hz)
        freq = 52.0 + 58.0 * np.exp(-t * 35.0)
        phase = 2.0 * np.pi * np.cumsum(freq) / SAMPLE_RATE
        env = np.exp(-t * 22.0)
        return amp * env * np.sin(phase)
    if voice == "snare":
        # Mid-band body + band-limited noise (~800 Hz tone + mid noise)
        body = 0.7 * np.sin(2.0 * np.pi * 650.0 * t) + 0.5 * np.sin(
            2.0 * np.pi * 1100.0 * t
        )
        noise = rng.standard_normal(length)
        # Simple 2-pass moving-average bandpass emphasizing 400..2500 Hz
        k = np.ones(12) / 12.0
        low_noise = np.convolve(noise, k, mode="same")
        env = np.exp(-t * 28.0)
        return amp * env * (0.65 * body + 0.35 * low_noise)
    # Hi-hat: high-frequency metallic/noise burst (> 6 kHz)
    noise = rng.standard_normal(length)
    # High-pass via 2nd finite difference emphasizes > 6 kHz
    hp = np.diff(noise, n=2, prepend=[0.0, 0.0])
    hp /= max(1e-9, float(np.max(np.abs(hp))))
    env = np.exp(-t * 60.0)
    return amp * env * hp


def _synth_drum_loop(
    hits: list[tuple[str, float, float]],
    *,
    bpm: float = 120.0,
    total_beats: float = 4.0,
) -> AudioBuffer:
    tl = Timeline(bpm=bpm)
    n_total = tl.beats_to_samples(total_beats)
    mono = np.zeros(n_total, dtype=np.float64)
    for idx, (voice, beat, amp) in enumerate(hits):
        s0 = tl.beats_to_samples(beat)
        seg = _synth_drum_hit(voice, amp=amp, seed=100 + idx)
        s1 = min(n_total, s0 + seg.size)
        if s1 > s0:
            mono[s0:s1] += seg[: s1 - s0]
    peak = float(np.max(np.abs(mono)))
    if peak > 0.95:
        mono *= 0.95 / peak
    sig = mono.astype(np.float32)
    return AudioBuffer(np.vstack([sig, sig]))


def _synth_chord_progression(
    chords: list[tuple[list[int], float, float]],
    *,
    bpm: float = 120.0,
    total_beats: float = 4.0,
) -> AudioBuffer:
    tl = Timeline(bpm=bpm)
    n_total = tl.beats_to_samples(total_beats)
    mono = np.zeros(n_total, dtype=np.float64)
    for pitches, start_beat, dur_beats in chords:
        s0 = tl.beats_to_samples(start_beat)
        s1 = min(n_total, tl.beats_to_samples(start_beat + dur_beats))
        length = s1 - s0
        if length <= 0:
            continue
        t = np.arange(length, dtype=np.float64) / SAMPLE_RATE
        env = np.ones(length, dtype=np.float64)
        fade = min(480, length // 6)
        if fade > 1:
            env[:fade] = np.linspace(0.0, 1.0, fade)
            env[-fade:] = np.linspace(1.0, 0.0, fade)
        chord_sig = np.zeros(length, dtype=np.float64)
        for p in pitches:
            chord_sig += np.sin(2.0 * np.pi * _midi_to_hz(p) * t)
        chord_sig /= max(1, len(pitches))
        mono[s0:s1] += 0.75 * env * chord_sig
    sig = mono.astype(np.float32)
    return AudioBuffer(np.vstack([sig, sig]))


def test_audio_to_midi_melody_recovers_pitches_timing_and_velocity() -> None:
    expected = [
        (60, 0.0, 0.9, 0.8),
        (64, 1.0, 0.9, 0.55),
        (67, 2.0, 0.9, 0.9),
        (72, 3.0, 0.9, 0.7),
    ]
    buf = _synth_sine_melody(expected, bpm=120.0, total_beats=4.0)
    tl = Timeline(bpm=120.0)
    pat = audio_to_midi(buf, mode="melody", timeline=tl, name="sine_melody")

    assert isinstance(pat, Pattern)
    assert pat.name == "sine_melody"
    assert len(pat.notes) == 4
    for note, (exp_pitch, exp_beat, _, _) in zip(pat.notes, expected, strict=True):
        assert abs(note.pitch - exp_pitch) <= 1
        assert abs(note.start_beat - exp_beat) < 0.12
        assert note.duration_beats > 0.5
        assert 1 <= note.velocity <= 127

    # Also works without explicit timeline or bpm (auto beat_track fallback)
    pat_auto = audio_to_midi(buf, mode="melody")
    assert len(pat_auto.notes) >= 4
    assert all(1 <= n.velocity <= 127 for n in pat_auto.notes)


def test_audio_to_midi_drums_classifies_three_voices_and_custom_pitches() -> None:
    hits = [
        ("kick", 0.0, 0.95),
        ("hat", 0.5, 0.65),
        ("snare", 1.0, 0.85),
        ("hat", 1.5, 0.65),
        ("kick", 2.0, 0.95),
        ("hat", 2.5, 0.65),
        ("snare", 3.0, 0.85),
        ("hat", 3.5, 0.65),
    ]
    buf = _synth_drum_loop(hits, bpm=120.0, total_beats=4.0)
    pat = audio_to_midi(buf, mode="drums", bpm=120.0)

    assert len(pat.notes) >= 6
    assert all(n.channel == 9 for n in pat.notes)
    assert all(1 <= n.velocity <= 127 for n in pat.notes)

    pitches_found = {n.pitch for n in pat.notes}
    assert {36, 38, 42}.issubset(pitches_found)

    # Check timing alignment for first kick, snare, and hat
    kicks = [n for n in pat.notes if n.pitch == 36]
    snares = [n for n in pat.notes if n.pitch == 38]
    hats = [n for n in pat.notes if n.pitch == 42]
    assert any(abs(n.start_beat - 2.0) < 0.1 for n in kicks)
    assert any(abs(n.start_beat - 1.0) < 0.1 for n in snares)
    assert any(abs(n.start_beat - 0.5) < 0.1 for n in hats)

    # Custom GM drum pitch mapping
    custom = audio_to_midi(
        buf,
        mode="drums",
        bpm=120.0,
        drum_pitches={"kick": 35, "snare": 40, "hat": 44},
    )
    assert {35, 40, 44}.issubset({n.pitch for n in custom.notes})


def test_audio_to_midi_harmony_recovers_triad_pitch_classes() -> None:
    chords = [
        ([60, 64, 67], 0.0, 2.0),  # C major (PCs: 0, 4, 7)
        ([65, 69, 72], 2.0, 2.0),  # F major (PCs: 5, 9, 0)
    ]
    buf = _synth_chord_progression(chords, bpm=120.0, total_beats=4.0)
    pat = audio_to_midi(buf, mode="harmony", bpm=120.0)

    assert len(pat.notes) >= 6
    assert all(1 <= n.velocity <= 127 for n in pat.notes)

    first_half_pcs = {n.pitch % 12 for n in pat.notes if n.start_beat < 1.5}
    second_half_pcs = {n.pitch % 12 for n in pat.notes if n.start_beat >= 1.5}
    assert {0, 4, 7}.issubset(first_half_pcs)
    assert {5, 9, 0}.issubset(second_half_pcs)

    # Onset-windowed harmony mode also works
    pat_onset = audio_to_midi(buf, mode="harmony", bpm=120.0, segment_by="onset")
    assert len(pat_onset.notes) >= 3


def test_extract_groove_from_audio_matches_swung_midi_feel() -> None:
    # Build a 2-bar swung 16th-note hi-hat/kick pattern (swing_16th = 0.24 -> +0.06 beat on odd 16ths)
    swing_offset = 0.06
    midi_notes: list[NoteEvent] = []
    hits: list[tuple[str, float, float]] = []
    for step in range(32):
        base_beat = step * 0.25
        beat = base_beat + (swing_offset if step % 2 == 1 else 0.0)
        is_down = step % 4 == 0
        vel = 115 if is_down else 78
        amp = 0.92 if is_down else 0.55
        midi_notes.append(
            NoteEvent(
                pitch=42, start_beat=beat, duration_beats=0.2, velocity=vel, channel=9
            )
        )
        hits.append(("hat" if not is_down else "kick", beat, amp))

    midi_groove = extract_groove(midi_notes, name="midi_swung", grid_beats=0.25)
    buf = _synth_drum_loop(hits, bpm=120.0, total_beats=8.0)
    audio_groove = extract_groove_from_audio(
        buf, name="audio_swung", bpm=120.0, grid_beats=0.25
    )

    assert isinstance(audio_groove, GrooveTemplate)
    assert audio_groove.name == "audio_swung"
    assert audio_groove.swing_16th > 0.10
    assert abs(audio_groove.swing_16th - midi_groove.swing_16th) < 0.08

    # Verify extracted groove can be applied directly to MIDI notes
    straight = [
        NoteEvent(pitch=60, start_beat=i * 0.25, duration_beats=0.2, velocity=100)
        for i in range(8)
    ]
    swung_out = apply_groove(straight, audio_groove, seed=7)
    assert swung_out[1].start_beat > 0.25


def test_beat_slicer_bundled_909_loop_boundaries_pattern_groove_and_preset() -> None:
    assert _BUNDLED_909_LOOP.exists(), f"Missing bundled loop: {_BUNDLED_909_LOOP}"
    slicer = BeatSlicer(_BUNDLED_909_LOOP)

    assert len(slicer.slices) > 0
    assert len(slicer.boundaries) == len(slicer.slices) + 1
    assert slicer.boundaries[0] == 0
    assert slicer.boundaries[-1] == slicer.buffer.num_samples
    assert all(
        a < b for a, b in zip(slicer.boundaries, slicer.boundaries[1:], strict=False)
    )

    pat = slicer.to_pattern(bpm=122.0)
    assert isinstance(pat, Pattern)
    assert len(pat.notes) == len(slicer.slices)
    assert pat.notes[0].pitch == slicer.base_note
    assert all(1 <= n.velocity <= 127 for n in pat.notes)
    assert all(n.duration_beats > 0.0 for n in pat.notes)

    groove = slicer.to_groove_template(bpm=122.0)
    assert isinstance(groove, GrooveTemplate)
    assert groove.name == _BUNDLED_909_LOOP.stem

    # Backward compatibility of to_preset / from_preset
    preset = slicer.to_preset()
    rebuilt = BeatSlicer.from_preset(preset, allow_external_paths=True)
    assert isinstance(rebuilt, BeatSlicer)
    assert len(rebuilt.slices) == len(slicer.slices)
    assert rebuilt.boundaries == slicer.boundaries


def test_pattern_from_audio_and_audio_clip_bridges_on_buffer_and_path(
    tmp_path: Path,
) -> None:
    buf = _synth_sine_melody(
        [(60, 0.0, 0.9, 0.8), (67, 1.0, 0.9, 0.85)],
        bpm=120.0,
        total_beats=2.0,
    )
    wav_path = tmp_path / "melody.wav"
    buf.save_wav(wav_path)

    # Pattern.from_audio on AudioBuffer and file path
    tl = Timeline(bpm=120.0)
    p_buf = Pattern.from_audio(buf, mode="melody", timeline=tl)
    p_path = Pattern.from_audio(wav_path, mode="melody", timeline=tl)
    assert len(p_buf.notes) == 2
    assert len(p_path.notes) == 2
    assert [n.pitch for n in p_buf.notes] == [n.pitch for n in p_path.notes]

    # AudioClip.to_pattern and AudioClip.extract_groove on AudioBuffer and file path
    clip_buf = AudioClip(source=buf, start_beat=4.0)
    clip_path = AudioClip(source=wav_path, start_beat=0.0)
    assert len(clip_buf.to_pattern(mode="melody", timeline=tl).notes) == 2
    assert len(clip_path.to_pattern(mode="melody", timeline=tl).notes) == 2

    drum_clip = AudioClip(source=_BUNDLED_909_LOOP, start_beat=0.0, trim_end_sec=2.0)
    drum_pat = drum_clip.to_pattern(mode="drums", bpm=122.0)
    drum_groove = drum_clip.extract_groove(name="clip_909", bpm=122.0)
    assert len(drum_pat.notes) > 0
    assert isinstance(drum_groove, GrooveTemplate)
    assert drum_groove.name == "clip_909"


def test_silent_empty_and_short_buffers_return_clean_empty_results() -> None:
    empty = AudioBuffer.silence(0)
    silent = AudioBuffer.silence(SAMPLE_RATE)
    short = AudioBuffer(np.full((2, 256), 0.1, dtype=np.float32))

    for buf in (empty, silent, short):
        for mode in ("melody", "drums", "harmony"):
            pat = audio_to_midi(buf, mode=mode, bpm=120.0)  # type: ignore[arg-type]
            assert isinstance(pat, Pattern)
            assert pat.notes == []
        groove = extract_groove_from_audio(buf, name="neutral", bpm=120.0)
        assert groove == GrooveTemplate(
            name="neutral", timing_jitter_beats=0.0, velocity_jitter=0
        )

    empty_slicer = BeatSlicer(empty)
    assert empty_slicer.boundaries == []
    assert empty_slicer.to_pattern(bpm=120.0).notes == []
    assert empty_slicer.to_groove_template(name="empty", bpm=120.0) == GrooveTemplate(
        name="empty", timing_jitter_beats=0.0, velocity_jitter=0
    )


def test_validation_errors_and_lazy_reexports() -> None:
    buf = AudioBuffer.silence(SAMPLE_RATE // 4)
    with pytest.raises(ValueError, match="Invalid transcription mode"):
        audio_to_midi(buf, mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bpm must be finite and > 0"):
        audio_to_midi(buf, bpm=-10.0)
    with pytest.raises(ValueError, match="grid_beats must be > 0"):
        extract_groove_from_audio(buf, grid_beats=0.0)
    with pytest.raises(ValueError, match="beats_per_bar must be > 0"):
        extract_groove_from_audio(buf, beats_per_bar=0)

    assert "audio_to_midi" in vibewhl.__all__
    assert "extract_groove_from_audio" in vibewhl.__all__
    assert "extract_groove_from_audio" in vibewhl.core.__all__
    assert "extract_groove_from_audio" not in vibewhl.theory.__all__
    assert vibewhl.audio_to_midi is audio_to_midi
    assert vibewhl.extract_groove_from_audio is extract_groove_from_audio
    assert vibewhl.core.extract_groove_from_audio is extract_groove_from_audio


def test_adr0005_transcription_coexists_with_faust_synth_in_fresh_process() -> None:
    """Importing vibewhl and running transcription + Faust Synth in one process causes zero LLVM crashes."""
    script = (
        "import vibewhl\n"
        "from vibewhl import NoteEvent, Synth, Timeline, audio_to_midi, extract_groove_from_audio\n"
        "tl = Timeline(bpm=120.0)\n"
        "synth = Synth('dark_pad')\n"
        "rendered = synth.render([NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.5, velocity=100)], timeline=tl, duration_beats=2.0)\n"
        "pat = audio_to_midi(rendered, mode='melody', timeline=tl)\n"
        "groove = extract_groove_from_audio(rendered, timeline=tl)\n"
        "assert rendered.num_samples > 0\n"
        "assert groove.name == 'extracted'\n"
        "print('OK', len(pat.notes))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, (
        f"Subprocess failed ({proc.returncode}):\n{proc.stderr}"
    )
    assert "OK" in proc.stdout
