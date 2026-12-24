"""Tests for wiring MeterMap and TuningSystem directly on Session."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from vibewhl.assembly.session import Session
from vibewhl.assembly.workflow import create_studio_session
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.pattern import Pattern
from vibewhl.core.playlist import PatternClip, render_instrument_notes
from vibewhl.core.timeline import NoteEvent, Timeline
from vibewhl.instruments.faust_synths import Synth
from vibewhl.instruments.sfz import SFZInstrument
from vibewhl.instruments.wavetable import WavetableSynth
from vibewhl.theory.groove import GrooveTemplate
from vibewhl.theory.meter import MeterChange, MeterMap
from vibewhl.theory.tuning import TuningSystem


def _dominant_freq_hz(
    buf: AudioBuffer, start_sec: float = 0.05, end_sec: float = 0.45
) -> float:
    s0 = int(start_sec * SAMPLE_RATE)
    s1 = min(buf.num_samples, int(end_sec * SAMPLE_RATE))
    seg = buf.data[0, s0:s1].astype(np.float64)
    assert len(seg) > 256, "Audio segment too short for FFT frequency measurement"
    windowed = seg * np.hanning(len(seg))
    # Zero-pad for fine frequency resolution
    nfft = 1 << 16
    spec = np.abs(np.fft.rfft(windowed, n=nfft))
    freqs = np.fft.rfftfreq(nfft, d=1.0 / SAMPLE_RATE)
    # Ignore DC and sub-40 Hz rumble
    mask = freqs >= 40.0
    masked_freqs = freqs[mask]
    masked_spec = spec[mask]
    return float(masked_freqs[int(np.argmax(masked_spec))])


def _make_sine_sfz(tmp_path: Path, ref_hz: float = 440.0) -> SFZInstrument:
    t = np.arange(SAMPLE_RATE, dtype=np.float32) / SAMPLE_RATE
    sig = (0.6 * np.sin(2.0 * np.pi * ref_hz * t)).astype(np.float32)
    wav_path = tmp_path / "sine_a4.wav"
    sf.write(str(wav_path), np.column_stack([sig, sig]), SAMPLE_RATE)
    sfz_path = tmp_path / "sine.sfz"
    sfz_path.write_text(
        """
<global>
ampeg_attack=0.002
ampeg_release=0.02
loop_mode=loop_continuous
loop_start=1000
loop_end=40000

<region>
sample=sine_a4.wav
lokey=0
hikey=127
pitch_keycenter=69
""",
        encoding="utf-8",
    )
    return SFZInstrument(sfz_path)


class _CapturingInstrument:
    """Instrument that records notes, duration, timeline, and optional tuning."""

    def __init__(self) -> None:
        self.rendered_notes: list[NoteEvent] = []
        self.last_timeline: Timeline | None = None
        self.last_duration_beats: float | None = None
        self.last_tuning: Any = None

    def render(
        self,
        notes: list[NoteEvent],
        *,
        timeline: Timeline,
        duration_beats: float,
        tuning: Any = None,
    ) -> AudioBuffer:
        self.rendered_notes = list(notes)
        self.last_timeline = timeline
        self.last_duration_beats = duration_beats
        self.last_tuning = tuning
        n = max(1, timeline.beats_to_samples(duration_beats))
        t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
        sig = (0.1 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
        return AudioBuffer(np.vstack([sig, sig]))


class _LegacyNoTuningInstrument:
    """Custom instrument whose render() does NOT accept a tuning parameter."""

    def __init__(self) -> None:
        self.called = False

    def render(
        self,
        notes: list[NoteEvent],
        *,
        timeline: Timeline,
        duration_beats: float,
    ) -> AudioBuffer:
        self.called = True
        n = max(1, timeline.beats_to_samples(duration_beats))
        return AudioBuffer.silence(n)


class _KwargsInstrument:
    """Custom instrument accepting **kwargs."""

    def __init__(self) -> None:
        self.received_kwargs: dict[str, Any] = {}

    def render(self, notes: list[NoteEvent], **kwargs: Any) -> AudioBuffer:
        self.received_kwargs = dict(kwargs)
        tl = kwargs["timeline"]
        dur_s = kwargs.get("duration_seconds", 0.5)
        return AudioBuffer.silence(max(1, tl.seconds_to_samples(dur_s)))


# ---------------------------------------------------------------------------
# Timeline.bars_to_beats
# ---------------------------------------------------------------------------


def test_timeline_bars_to_beats_uniform_and_mixed_meter() -> None:
    tl_uniform = Timeline(bpm=120.0, beats_per_bar=4)
    assert tl_uniform.bars_to_beats(3.0) == pytest.approx(12.0)
    assert tl_uniform.bars_to_beats(2.5) == pytest.approx(10.0)

    mm = MeterMap(
        changes=[
            MeterChange(bar=0, numerator=7, denominator=8),  # 3.5 beats/bar
            MeterChange(bar=2, numerator=4, denominator=4),  # 4.0 beats/bar
        ]
    )
    tl_mixed = Timeline(bpm=120.0, meter_map=mm)
    # Bar 0 (3.5) + Bar 1 (3.5) = 7.0; Bar 2 (4.0) + Bar 3 (4.0) = 8.0 -> 15.0 total
    assert tl_mixed.bars_to_beats(2.0) == pytest.approx(7.0)
    assert tl_mixed.bars_to_beats(4.0) == pytest.approx(15.0)
    assert tl_mixed.bars_to_beats(2.5) == pytest.approx(9.0)
    assert tl_mixed.bars_to_seconds(4.0) == pytest.approx(7.5)
    with pytest.raises(ValueError, match="bars must be >= 0"):
        tl_mixed.bars_to_beats(-1.0)


# ---------------------------------------------------------------------------
# Mixed-meter Session rendering and groove accents
# ---------------------------------------------------------------------------


def test_mixed_meter_session_timeline_duration_and_render(tmp_path: Path) -> None:
    mm = MeterMap(
        changes=[
            MeterChange(bar=0, numerator=7, denominator=8),  # bars 0, 1 -> 7.0 beats
            MeterChange(bar=2, numerator=4, denominator=4),  # bars 2, 3 -> 8.0 beats
        ]
    )
    session = Session(bpm=120.0, bars=4.0, meter_map=mm, title="mixed_meter_test")
    tl = session.timeline
    assert tl.meter_map is session.meter_map
    assert tl.bars_to_beats(session.bars) == pytest.approx(15.0)
    assert session.total_samples == round(7.5 * SAMPLE_RATE)

    inst = _CapturingInstrument()
    pat = Pattern(
        notes=[
            NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100),
            NoteEvent(pitch=64, start_beat=14.0, duration_beats=0.5, velocity=100),
            # Beyond 15.0 beats (would have been included under uniform 4*4=16 beats)
            NoteEvent(pitch=67, start_beat=15.5, duration_beats=0.5, velocity=100),
        ],
        length_beats=16.0,
    )
    session.add_track("lead", instrument=inst, clips=[PatternClip(pat, start_beat=0.0)])

    bundle = session.render(tmp_path / "out")
    assert inst.last_timeline is not None
    assert inst.last_timeline.meter_map is mm
    assert inst.last_duration_beats == pytest.approx(15.0)
    assert [n.pitch for n in inst.rendered_notes] == [60, 64]
    assert bundle.mix.num_samples == round(7.5 * SAMPLE_RATE)
    assert bundle.stems["lead"].num_samples == round(7.5 * SAMPLE_RATE)


def test_mixed_meter_session_longer_bars_do_not_truncate(tmp_path: Path) -> None:
    mm = MeterMap(changes=[MeterChange(bar=0, numerator=5, denominator=4)])
    session = Session(bpm=120.0, bars=2.0, meter_map=mm)  # 10.0 beats (not 8.0)
    inst = _CapturingInstrument()
    pat = Pattern(
        notes=[
            NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5),
            NoteEvent(pitch=65, start_beat=9.0, duration_beats=0.5),
        ],
        length_beats=10.0,
    )
    session.add_track("keys", instrument=inst, clips=[PatternClip(pat, start_beat=0.0)])
    bundle = session.render(tmp_path / "out")

    assert inst.last_duration_beats == pytest.approx(10.0)
    assert [n.pitch for n in inst.rendered_notes] == [60, 65]
    assert bundle.mix.num_samples == round(5.0 * SAMPLE_RATE)


def test_mixed_meter_session_groove_receives_meter_map(tmp_path: Path) -> None:
    mm_7_8 = MeterMap(changes=[MeterChange(bar=0, numerator=7, denominator=8)])
    groove = GrooveTemplate(
        name="meter_accent_test",
        swing_16th=0.0,
        swing_8th=0.0,
        timing_jitter_beats=0.0,
        velocity_jitter=0,
        downbeat_accent=1.25,
        backbeat_accent=1.0,
        offbeat_soften=0.65,
    )
    # Beat 3.5 is bar 1's downbeat in 7/8, but an offbeat in 4/4!
    pat = Pattern(
        notes=[
            NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.25, velocity=80),
            NoteEvent(pitch=62, start_beat=3.5, duration_beats=0.25, velocity=80),
        ],
        length_beats=7.0,
    )

    inst_7_8 = _CapturingInstrument()
    sess_7_8 = Session(bpm=120.0, bars=2.0, meter_map=mm_7_8)
    sess_7_8.add_track(
        "perc",
        instrument=inst_7_8,
        clips=[PatternClip(pat, start_beat=0.0, groove=groove)],
    )
    sess_7_8.render(tmp_path / "out_7_8")

    inst_4_4 = _CapturingInstrument()
    sess_4_4 = Session(bpm=120.0, bars=2.0)
    sess_4_4.add_track(
        "perc",
        instrument=inst_4_4,
        clips=[PatternClip(pat, start_beat=0.0, groove=groove)],
    )
    sess_4_4.render(tmp_path / "out_4_4")

    vel_7_8 = inst_7_8.rendered_notes[1].velocity
    vel_4_4 = inst_4_4.rendered_notes[1].velocity
    # In 7/8, beat 3.5 gets downbeat accent (80 * 1.25 = 100); in 4/4, offbeat (80 * 0.65 = 52)
    assert vel_7_8 > vel_4_4 + 25


# ---------------------------------------------------------------------------
# Microtonal Session rendering across Synth, SFZInstrument, WavetableSynth
# ---------------------------------------------------------------------------


def test_microtonal_session_renders_audible_pitch_diff_for_all_builtin_engines(
    tmp_path: Path,
) -> None:
    # 24-TET anchored at A4 (MIDI 69) = 440 Hz: MIDI 66 is 3 quarter-tones (150 cents)
    # below A4 (~403.48 Hz), whereas in 12-TET MIDI 66 (F#4) is 300 cents below A4 (~369.99 Hz).
    tuning_24tet = TuningSystem.preset("24-TET")
    note = NoteEvent(pitch=66, start_beat=0.0, duration_beats=1.5, velocity=110)

    expected_12tet_hz = 440.0 * (2.0 ** ((66 - 69) / 12.0))
    expected_24tet_hz = tuning_24tet.note_to_hz(66)
    assert abs(expected_12tet_hz - expected_24tet_hz) > 25.0

    sine_cycle = np.sin(
        2.0 * np.pi * np.arange(2048, dtype=np.float32) / 2048.0
    ).astype(np.float32)
    engines: list[tuple[str, Any]] = [
        ("synth", Synth("sub_bass")),
        ("wavetable", WavetableSynth(sine_cycle, attack_s=0.005, release_s=0.02)),
        ("sfz", _make_sine_sfz(tmp_path)),
    ]

    for name, engine in engines:
        sess_default = Session(bpm=120.0, bars=1.0, title=f"{name}_12tet")
        sess_default.add_track("tone", instrument=engine, pattern=[note])
        bundle_default = sess_default.render(tmp_path / f"{name}_default")

        sess_micro = Session(
            bpm=120.0, bars=1.0, tuning=tuning_24tet, title=f"{name}_24tet"
        )
        sess_micro.add_track("tone", instrument=engine, pattern=[note])
        bundle_micro = sess_micro.render(tmp_path / f"{name}_micro")

        freq_default = _dominant_freq_hz(bundle_default.stems["tone"])
        freq_micro = _dominant_freq_hz(bundle_micro.stems["tone"])

        assert abs(freq_default - expected_12tet_hz) < 12.0, (
            f"{name} default expected ~{expected_12tet_hz:.1f} Hz, got {freq_default:.1f} Hz"
        )
        assert abs(freq_micro - expected_24tet_hz) < 12.0, (
            f"{name} microtonal expected ~{expected_24tet_hz:.1f} Hz, got {freq_micro:.1f} Hz"
        )


def test_custom_instrument_without_tuning_renders_without_type_error(
    tmp_path: Path,
) -> None:
    tuning = TuningSystem.preset("pelog")
    legacy = _LegacyNoTuningInstrument()
    session = Session(bpm=120.0, bars=1.0, tuning=tuning)
    session.add_track(
        "custom",
        instrument=legacy,
        pattern=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0)],
    )
    with pytest.warns(UserWarning, match=r"does not accept 'tuning'"):
        bundle = session.render(tmp_path / "out")
    assert legacy.called is True
    assert bundle.mix.num_samples == session.total_samples


def test_render_instrument_notes_kwargs_forwarding() -> None:
    tl = Timeline(bpm=120.0)
    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0)]
    tuning = TuningSystem.preset("slendro")

    kw_inst = _KwargsInstrument()
    render_instrument_notes(kw_inst, notes, tl, 4.0)
    assert "tuning" not in kw_inst.received_kwargs

    render_instrument_notes(kw_inst, notes, tl, 4.0, tuning=tuning)
    assert kw_inst.received_kwargs["tuning"] is tuning


# ---------------------------------------------------------------------------
# Introspection (inspect & inspect_text) and create_studio_session
# ---------------------------------------------------------------------------


def test_session_inspect_and_inspect_text_defaults_and_custom() -> None:
    default_sess = Session(bpm=120.0, bars=4.0, title="default_sess")
    default_info = default_sess.inspect()
    assert default_info["meter_map"] == {"beats_per_bar": 4, "changes": []}
    assert default_info["tuning_system"] == {"name": "12-TET", "status": "default"}
    default_text = default_sess.inspect_text()
    assert "(4/4," in default_text
    assert "Tuning:" not in default_text

    mm = MeterMap(
        changes=[
            MeterChange(bar=0, numerator=7, denominator=8),
            MeterChange(bar=2, numerator=4, denominator=4),
        ]
    )
    tuning = TuningSystem.preset("24-TET", reference_hz=432.0)
    custom_sess = Session(
        bpm=120.0,
        bars=4.0,
        meter_map=mm,
        tuning=tuning,
        title="micro_mixed",
    )
    info = custom_sess.inspect()
    assert info["duration_seconds"] == pytest.approx(7.5)
    assert [
        {"bar": c["bar"], "numerator": c["numerator"], "denominator": c["denominator"]}
        for c in info["meter_map"]["changes"]
    ] == [
        {"bar": 0, "numerator": 7, "denominator": 8},
        {"bar": 2, "numerator": 4, "denominator": 4},
    ]
    assert info["tuning_system"]["name"] == "24-TET"
    assert info["tuning_system"]["status"] in ("custom", "configured")
    assert info["tuning_system"]["reference_hz"] == pytest.approx(432.0)
    assert info["tuning_system"]["reference_midi"] == 69
    assert info["tuning_system"]["steps_per_period"] == 24

    text = custom_sess.inspect_text()
    assert "7/8@bar0, 4/4@bar2" in text
    assert "Tuning: 24-TET (24-note, ref=432.0Hz)" in text


def test_session_inspect_handles_callable_tuning_gracefully() -> None:
    def my_custom_tuning(midi_note: int) -> float:
        return 432.0 * (2.0 ** ((midi_note - 69) / 12.0))

    sess = Session(bpm=120.0, bars=2.0, tuning=my_custom_tuning)
    info = sess.inspect()
    assert info["tuning_system"] == {"name": "my_custom_tuning", "status": "custom"}
    assert "Tuning: my_custom_tuning" in sess.inspect_text()


def test_create_studio_session_forwards_meter_map_and_tuning() -> None:
    mm = MeterMap(changes=[MeterChange(bar=0, numerator=7, denominator=8)])
    tuning = TuningSystem.preset("just_intonation")
    sess = create_studio_session(
        bpm=110.0,
        bars=4.0,
        title="studio_micro",
        meter_map=mm,
        tuning=tuning,
    )
    assert sess.meter_map is mm
    assert sess.timeline.meter_map is mm
    assert sess.tuning is tuning
    assert sess.inspect()["tuning_system"]["name"] == "just_intonation"
    assert [
        {"bar": c["bar"], "numerator": c["numerator"], "denominator": c["denominator"]}
        for c in sess.inspect()["meter_map"]["changes"]
    ] == [{"bar": 0, "numerator": 7, "denominator": 8}]


def test_session_tuning_system_alias_warnings_conflicts_and_property() -> None:
    ts_ji = TuningSystem.preset("just_intonation")
    ts_24 = TuningSystem.preset("24-TET")

    with pytest.warns(DeprecationWarning, match="tuning"):
        sess = Session(bpm=120.0, bars=1.0, tuning_system=ts_ji)
    assert sess.tuning is ts_ji
    assert sess.tuning_system is ts_ji

    # Property setter warns and updates canonical tuning field
    with pytest.warns(DeprecationWarning, match="tuning"):
        sess.tuning_system = ts_24
    assert sess.tuning is ts_24
    assert sess.tuning_system is ts_24

    # Passing the exact same object to both tuning and tuning_system is allowed (with warning)
    with pytest.warns(DeprecationWarning, match="tuning"):
        same_sess = Session(bpm=120.0, bars=1.0, tuning=ts_ji, tuning_system=ts_ji)
    assert same_sess.tuning is ts_ji

    # Passing distinct values raises ValueError immediately
    with (
        pytest.warns(DeprecationWarning, match="tuning"),
        pytest.raises(ValueError, match="tuning"),
    ):
        Session(bpm=120.0, bars=1.0, tuning=ts_ji, tuning_system=ts_24)


def test_session_tuning_and_tuning_system_render_and_preview_audio_parity(
    tmp_path: Path,
) -> None:
    tuning = TuningSystem.preset("24-TET")
    sine_cycle = np.sin(
        2.0 * np.pi * np.arange(2048, dtype=np.float32) / 2048.0
    ).astype(np.float32)
    notes = [
        NoteEvent(pitch=64, start_beat=0.0, duration_beats=2.0, velocity=110),
        NoteEvent(pitch=66, start_beat=4.0, duration_beats=2.0, velocity=110),
    ]

    def _make_engine() -> WavetableSynth:
        return WavetableSynth(sine_cycle, attack_s=0.005, release_s=0.02)

    sess_12tet = Session(bpm=120.0, bars=2.0, title="12tet_base")
    sess_12tet.add_track("tone", instrument=_make_engine(), pattern=notes)

    sess_tuning = Session(bpm=120.0, bars=2.0, tuning=tuning, title="24tet_canonical")
    sess_tuning.add_track("tone", instrument=_make_engine(), pattern=notes)

    with pytest.warns(DeprecationWarning, match="tuning"):
        sess_alias = Session(
            bpm=120.0, bars=2.0, tuning_system=tuning, title="24tet_deprecated"
        )
    sess_alias.add_track("tone", instrument=_make_engine(), pattern=notes)

    full_12tet = sess_12tet.render(tmp_path / "full_12tet")
    full_tuning = sess_tuning.render(tmp_path / "full_tuning")
    full_alias = sess_alias.render(tmp_path / "full_alias")

    # Full render parity between tuning and tuning_system, and non-zero diff vs 12-TET
    assert np.allclose(full_alias.mix.data, full_tuning.mix.data, atol=1e-6)
    assert float(np.max(np.abs(full_tuning.mix.data - full_12tet.mix.data))) > 0.1
    assert float(np.max(np.abs(full_alias.mix.data - full_12tet.mix.data))) > 0.1

    # Windowed preview (bar 1..2) preserves microtonal tuning for both fields
    prev_12tet = sess_12tet.render_preview(bars=(1.0, 2.0))
    prev_tuning = sess_tuning.render_preview(bars=(1.0, 2.0))
    prev_alias = sess_alias.render_preview(bars=(1.0, 2.0))

    assert np.allclose(prev_alias.audio.data, prev_tuning.audio.data, atol=1e-6)
    assert float(np.max(np.abs(prev_tuning.audio.data - prev_12tet.audio.data))) > 0.1
    assert float(np.max(np.abs(prev_alias.audio.data - prev_12tet.audio.data))) > 0.1

    # Windowed preview (unmastered) matches the corresponding bar 1..2 window of the full render stem
    s0 = sess_tuning.timeline.bars_to_samples(1.0)
    s1 = sess_tuning.timeline.bars_to_samples(2.0)
    full_window = full_tuning.stems["tone"].data[:, s0:s1]
    assert np.allclose(prev_tuning.audio.data, full_window, atol=1e-5)
    assert np.allclose(prev_alias.audio.data, full_window, atol=1e-5)

    # Dominant frequency in bar 1..2 matches 24-TET pitch 66
    expected_24tet_hz = tuning.note_to_hz(66)
    assert abs(_dominant_freq_hz(prev_tuning.audio) - expected_24tet_hz) < 12.0
    assert abs(_dominant_freq_hz(prev_alias.audio) - expected_24tet_hz) < 12.0


def test_session_validate_tuning() -> None:
    assert Session(bpm=120.0, bars=1.0).validate().ok is True
    assert (
        Session(bpm=120.0, bars=1.0, tuning=TuningSystem.preset("24-TET")).validate().ok
        is True
    )
    assert (
        Session(
            bpm=120.0,
            bars=1.0,
            tuning=lambda midi: 440.0 * (2.0 ** ((midi - 69) / 12.0)),
        )
        .validate()
        .ok
        is True
    )

    bad_str = Session(bpm=120.0, bars=1.0, tuning="19-EDO")  # type: ignore[arg-type]
    report_str = bad_str.validate()
    assert report_str.ok is False
    assert any(
        e.code == "invalid_tuning" and e.location == "tuning" and e.hint
        for e in report_str.errors
    )

    with pytest.warns(DeprecationWarning, match="tuning"):
        bad_alias = Session(bpm=120.0, bars=1.0, tuning_system="19-EDO")
    report_alias = bad_alias.validate()
    assert report_alias.ok is False
    assert any(e.code == "invalid_tuning" for e in report_alias.errors)

    class _NonCallableNoteToHz:
        note_to_hz = 440.0

    bad_obj = Session(bpm=120.0, bars=1.0, tuning=_NonCallableNoteToHz())  # type: ignore[arg-type]
    assert bad_obj.validate().ok is False
