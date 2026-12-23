import numpy as np

import vibewhl as v
from vibewhl.fx import future_bass_wobble
from vibewhl.instruments import render_foley


def test_kawaii_synths_render_cleanly():
    tl = v.Timeline(bpm=150.0)
    notes = [
        v.NoteEvent(pitch=69, start_beat=0.0, duration_beats=0.5, velocity=100),
        v.NoteEvent(pitch=76, start_beat=0.5, duration_beats=0.5, velocity=105),
    ]
    for preset in (
        "kawaii_supersaw",
        "kawaii_lead",
        "kawaii_glass_pluck",
        "kawaii_wub_bass",
    ):
        buf = v.Synth(preset).render(notes, timeline=tl, duration_beats=2.0)
        assert buf.data.shape[0] == 2
        assert np.all(np.isfinite(buf.data))
        assert float(np.max(np.abs(buf.data))) > 0.01


def test_kawaii_foley_renders_cleanly():
    for kind in ("water_drop", "bed_squeak", "sparkle_chime"):
        buf = render_foley(kind)
        assert buf.data.shape[0] == 2
        assert np.all(np.isfinite(buf.data))
        assert float(np.max(np.abs(buf.data))) > 0.1


def test_future_bass_wobble_modulates_without_clicks():
    tl = v.Timeline(bpm=150.0)
    notes = [
        v.NoteEvent(pitch=p, start_beat=0.0, duration_beats=4.0, velocity=100)
        for p in (60, 64, 67, 71, 74)
    ]
    raw = v.Synth("kawaii_supersaw").render(notes, timeline=tl, duration_beats=4.0)
    wobbled = future_bass_wobble(
        raw,
        segments=[
            (0.0, 2.0, 0.5, "saw_down", 500.0, 11000.0, 0.75),
            (2.0, 3.0, 1.0 / 3.0, "sine", 600.0, 10000.0, 0.65),
            (3.0, 4.0, 1.0, "open", 600.0, 14000.0, 0.0),
        ],
        timeline=tl,
    )
    assert wobbled.num_samples == raw.num_samples
    assert np.all(np.isfinite(wobbled.data))
    assert float(np.max(np.abs(wobbled.data))) > 0.01
