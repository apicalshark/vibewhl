"""Regression tests for Task #18: unified per-note expression runtime across all built-in instruments."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pytest

from vibewhl.assembly.session import Session
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.pattern import Pattern
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent, Timeline
from vibewhl.instruments import (
    BeatSlicer,
    DrumKit,
    GranularSynth,
    MultiZoneSampler,
    SampleInstrument,
    SampleZone,
    SFZInstrument,
    SoundFont,
    Synth,
    WavetableSynth,
)
from vibewhl.instruments.protocol import ALL_NOTE_EXPRESSIONS, ExpressiveInstrumentMixin
from vibewhl.theory.events import NoteExpression


def _rich_tone_buf(freq_hz: float = 220.0, duration_sec: float = 1.0) -> AudioBuffer:
    n = round(duration_sec * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    # Harmonic-rich saw-like tone so lowpass/timbre/mod_x/mod_y produce strong measurable deltas
    sig = sum(
        (0.4 / k) * np.sin(2.0 * np.pi * freq_hz * k * t) for k in range(1, 14)
    ).astype(np.float32)
    return AudioBuffer(np.stack([sig, sig]))


def _make_sfz_instrument() -> SFZInstrument:
    from vibewhl.assets import BUNDLED_SFZ_DIR

    return SFZInstrument(BUNDLED_SFZ_DIR / "bright_piano.sfz")


def _make_instruments() -> list[tuple[str, Any, tuple[int, int]]]:
    rich = _rich_tone_buf(261.63, duration_sec=0.8)
    # 2-slice loop for BeatSlicer
    slicer_buf = _rich_tone_buf(220.0, duration_sec=1.0)
    slicer = BeatSlicer(slicer_buf, num_slices=2, base_note=60)
    dk = DrumKit()
    return [
        ("WavetableSynth", WavetableSynth("saw"), (60, 67)),
        ("GranularSynth", GranularSynth(rich, root_note=60, seed=7), (60, 67)),
        ("SFZInstrument", _make_sfz_instrument(), (60, 67)),
        ("DrumKit", dk, (36, 38)),
        ("SampleInstrument", SampleInstrument(rich, root_note=60), (60, 67)),
        (
            "MultiZoneSampler",
            MultiZoneSampler(
                zones=[SampleZone(source=rich, root_note=60, lokey=0, hikey=127)]
            ),
            (60, 67),
        ),
        ("BeatSlicer", slicer, (60, 61)),
        ("Synth", Synth("saw_lead"), (60, 67)),
        ("SoundFont", SoundFont.default(), (60, 67)),
    ]


_INSTRUMENT_CASES = _make_instruments()


@pytest.mark.parametrize(
    ("name", "inst", "pitches"),
    _INSTRUMENT_CASES,
    ids=[c[0] for c in _INSTRUMENT_CASES],
)
@pytest.mark.parametrize("field", ["expression", "slide", "porta", "mod_x", "mod_y"])
def test_all_builtin_instruments_respond_to_all_five_expression_fields(
    name: str,
    inst: Any,
    pitches: tuple[int, int],
    field: str,
) -> None:
    p0, p1 = pitches
    tl = Timeline(bpm=120.0)
    base_notes = [
        NoteEvent(pitch=p0, start_beat=0.0, duration_beats=0.5, velocity=100),
        NoteEvent(pitch=p1, start_beat=0.5, duration_beats=0.5, velocity=100),
    ]
    if field == "expression":
        expr_note = base_notes[1].model_copy(
            update={
                "expression": NoteExpression(
                    pitch=[(0.0, 0.0), (0.25, 400.0), (0.5, 700.0)],
                    timbre=[(0.0, 0.1), (0.5, 0.95)],
                    pressure=[(0.0, 0.2), (0.5, 1.0)],
                )
            }
        )
    elif field == "slide":
        expr_note = base_notes[1].model_copy(update={"slide": True})
    elif field == "porta":
        expr_note = base_notes[1].model_copy(update={"porta": True})
    elif field == "mod_x":
        expr_note = base_notes[1].model_copy(update={"mod_x": 0.05})
    else:
        expr_note = base_notes[1].model_copy(update={"mod_y": 0.95})

    expr_notes = [base_notes[0], expr_note]
    base_buf = inst.render(base_notes, timeline=tl, duration_beats=1.25)
    expr_buf = inst.render(expr_notes, timeline=tl, duration_beats=1.25)

    assert np.all(np.isfinite(expr_buf.data)), (
        f"{name}.{field} produced non-finite samples"
    )
    max_diff = float(np.max(np.abs(expr_buf.data - base_buf.data)))
    assert max_diff > 1e-3, f"{name} ignored {field} (max_diff={max_diff:.6f})"


def test_session_validate_warns_on_unsupported_note_expression() -> None:
    class PartialInstrument(ExpressiveInstrumentMixin):
        def supported_note_expressions(self) -> frozenset[str]:
            return frozenset({"mod_x"})

        def render(
            self,
            notes: Sequence[NoteEvent],
            *,
            timeline: Timeline | None = None,
            duration_beats: float | None = None,
            duration_seconds: float | None = None,
            tail_seconds: float = 0.0,
            cc_events: Sequence[CCEvent] | None = None,
            pitch_bends: Sequence[PitchBendEvent] | None = None,
            tuning: Any | None = None,
            param_automation: Mapping[str, Any] | None = None,
        ) -> AudioBuffer:
            return AudioBuffer.silence(SAMPLE_RATE)

        def parameter_defaults(self) -> dict[str, float]:
            return {}

        def parameter_specs(self) -> dict[str, Any]:
            return {}

    assert ALL_NOTE_EXPRESSIONS == frozenset(
        {"expression", "slide", "porta", "mod_x", "mod_y"}
    )

    pat = Pattern(
        notes=[
            NoteEvent(
                pitch=60, start_beat=0.0, duration_beats=1.0, slide=True, mod_y=0.9
            )
        ]
    )
    sess = Session(bpm=120.0, bars=1)
    sess.add_instrument_track("lead", PartialInstrument(), pattern=pat)
    rep = sess.validate()
    expr_warns = [w for w in rep.warnings if w.code == "unsupported_note_expression"]
    assert len(expr_warns) == 1
    assert "lead" in expr_warns[0].message
    assert "PartialInstrument" in expr_warns[0].message
    assert "slide" in expr_warns[0].message
    assert "mod_y" in expr_warns[0].message
