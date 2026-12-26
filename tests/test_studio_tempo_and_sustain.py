"""Regression tests for studio instrument tempo-map note gates and CC64 sustain (Wave 2 Items 15 & 16)."""

from __future__ import annotations

import numpy as np
import pytest

from vibewhl.core.buffer import SAMPLE_RATE
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent, Timeline
from vibewhl.instruments.aquanode_synths import DropletsSynth, DX7Synth
from vibewhl.instruments.aquanode_synths_ext import AM20Synth, _render_note_spans
from vibewhl.instruments.downspout_physical_drums import BoreSynth
from vibewhl.instruments.protocol import (
    ChannelMidiCache,
    note_duration_seconds,
    note_gate_samples,
)
from vibewhl.instruments.swtd_physical import PequodSynth
from vibewhl.instruments.swtd_synths_analog import PapageiSynth


def _rms_slice(data: np.ndarray, s0: int, s1: int) -> float:
    seg = data[:, max(0, s0) : max(0, s1)].astype(np.float64)
    if seg.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(seg**2)))


def test_tempo_map_note_gate_helpers_and_studio_spans() -> None:
    # 120 BPM from beat 0..2 (1.0s), then 60 BPM from beat 2..4 (2.0s)
    tl = Timeline(bpm=120.0, tempo_points=[(0.0, 120.0), (2.0, 60.0), (4.0, 60.0)])
    note = NoteEvent(pitch=60, start_beat=2.0, duration_beats=2.0, velocity=100)

    expected_start = tl.beats_to_samples(2.0)
    expected_gate = tl.beats_to_samples(4.0) - expected_start
    assert expected_gate == pytest.approx(2.0 * SAMPLE_RATE, abs=2)

    s0, gate = note_gate_samples(note, tl, min_samples=1)
    assert s0 == expected_start
    assert gate == expected_gate

    dur_s = note_duration_seconds(note, tl, min_seconds=0.08)
    assert dur_s == pytest.approx(2.0, abs=1e-3)

    # 1. _render_note_spans (aquanode_synths_ext)
    ext_spans = _render_note_spans([note], tl, tl.beats_to_samples(5.0), 0.2)
    assert ext_spans[0][1] == expected_start
    assert ext_spans[0][2] == expected_gate

    # 2. _SwtdSynthBase._note_window (swtd_synths_analog)
    swtd_start, swtd_gate, _ = PapageiSynth._note_window(note, tl, 0.2)
    assert swtd_start == expected_start
    assert swtd_gate == expected_gate

    # 3. _SwtdPhysicalBase._prepare_spans (swtd_physical)
    _, _, _, phys_spans = PequodSynth()._prepare_spans(
        [note],
        timeline=tl,
        duration_beats=5.0,
        duration_seconds=None,
        tail_seconds=0.0,
        release_s=0.2,
        cc_events=None,
    )
    assert phys_spans[0][0] == expected_start
    assert phys_spans[0][2] == expected_gate

    # 4. _DownspoutBaseSynth._prepare_spans (downspout_physical_drums)
    _, _, _, ds_spans = BoreSynth()._prepare_spans(
        [note],
        timeline=tl,
        duration_beats=5.0,
        duration_seconds=None,
        tail_seconds=0.0,
        release_s=0.2,
        cc_events=None,
    )
    assert ds_spans[0][0] == expected_start
    assert ds_spans[0][2] == expected_gate

    # 5. DropletsSynth (aquanode_synths) renders cleanly on tempo map
    drop_buf = DropletsSynth(mode="stream", splash_density=0.8).render(
        [note], timeline=tl, duration_beats=4.5
    )
    assert (
        _rms_slice(drop_buf.data, expected_start, expected_start + expected_gate) > 1e-4
    )


@pytest.mark.parametrize(
    "factory",
    [
        lambda: DX7Synth(),
        lambda: AM20Synth(release_s=0.05),
        lambda: BoreSynth(),
        lambda: PapageiSynth(release_s=0.05),
        lambda: PequodSynth(),
    ],
    ids=["DX7Synth", "AM20Synth", "BoreSynth", "PapageiSynth", "PequodSynth"],
)
def test_studio_instruments_cc64_sustain_extends_gate(factory) -> None:
    tl = Timeline(bpm=120.0)
    note = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.25, velocity=110)]
    sustain_cc = [
        CCEvent(controller=64, value=127, beat=0.0, channel=0),
        CCEvent(controller=64, value=0, beat=2.0, channel=0),
    ]

    inst = factory()
    dry = inst.render(note, timeline=tl, duration_beats=2.5, tail_seconds=0.0)
    sustained = inst.render(
        note,
        timeline=tl,
        duration_beats=2.5,
        tail_seconds=0.0,
        cc_events=sustain_cc,
    )

    # Check window between beat 1.0 (0.5s) and beat 1.8 (0.9s), well after 0.25-beat dry note ends
    w0 = tl.beats_to_samples(1.0)
    w1 = tl.beats_to_samples(1.8)
    dry_rms = _rms_slice(dry.data, w0, w1)
    sus_rms = _rms_slice(sustained.data, w0, w1)
    assert sus_rms > dry_rms * 2.0 + 1e-4


def test_studio_cc64_multichannel_isolation_and_pitch_bend_intact() -> None:
    tl = Timeline(bpm=120.0)
    ch0_note = NoteEvent(
        pitch=60, start_beat=0.0, duration_beats=0.25, velocity=110, channel=0
    )
    ch1_note = NoteEvent(
        pitch=60, start_beat=0.0, duration_beats=0.25, velocity=110, channel=1
    )
    cc_ch0_only = [
        CCEvent(controller=64, value=127, beat=0.0, channel=0),
        CCEvent(controller=64, value=0, beat=2.0, channel=0),
    ]

    # Channel 1 note must NOT be extended by Channel 0 CC64
    total = tl.beats_to_samples(2.5)
    cache = ChannelMidiCache(cc_ch0_only, None, tl, total)
    _, gate_ch0 = note_gate_samples(ch0_note, tl, cc_cache=cache, total_samples=total)
    _, gate_ch1 = note_gate_samples(ch1_note, tl, cc_cache=cache, total_samples=total)
    assert gate_ch0 == tl.beats_to_samples(2.0)
    assert gate_ch1 == tl.beats_to_samples(0.25)

    # Dry render parity when cc_events is None vs empty
    synth = AM20Synth(release_s=0.05)
    buf_none = synth.render([ch1_note], timeline=tl, duration_beats=2.5, cc_events=None)
    buf_ch0_cc = synth.render(
        [ch1_note], timeline=tl, duration_beats=2.5, cc_events=cc_ch0_only
    )
    assert np.allclose(buf_none.data, buf_ch0_cc.data, atol=1e-6)

    # Pitch bends via _wrap_studio_render remain completely intact
    pbs = [
        PitchBendEvent(semitones=0.0, beat=0.0, channel=0),
        PitchBendEvent(semitones=2.0, beat=0.5, channel=0),
    ]
    buf_pb = synth.render(
        [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100)],
        timeline=tl,
        duration_beats=1.5,
        pitch_bends=pbs,
    )
    buf_no_pb = synth.render(
        [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100)],
        timeline=tl,
        duration_beats=1.5,
    )
    min_n = min(buf_pb.num_samples, buf_no_pb.num_samples)
    assert min_n > 0
    assert not np.allclose(buf_pb.data[:, :min_n], buf_no_pb.data[:, :min_n], atol=1e-3)
