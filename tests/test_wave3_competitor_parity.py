"""Wave 3 regression tests: Part F Competitor Parity (F1-F8)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vibewhl.assembly import MixLinkGroup, Session, TrackTemplate
from vibewhl.assembly.dawproject import export_dawproject, import_dawproject
from vibewhl.core import (
    SAMPLE_RATE,
    AudioBuffer,
    AudioClip,
    AutomationLane,
    ClipSlot,
    FollowAction,
    MidiFXChain,
    NoteEvent,
    Pattern,
    PatternClip,
    SceneMatrix,
    ScoreData,
    Timeline,
    export_midi,
    export_score,
    format_lilypond,
    import_midi,
    import_score,
    parse_lilypond,
    parse_quantize_grid,
    prepend_count_in,
    quantize_audio_warp_markers,
    read_wav_riff_chunks,
    render_click_track,
)
from vibewhl.core.playlist import expand_pattern_clip
from vibewhl.fx import FXChain
from vibewhl.instruments import DrumSynth, Synth
from vibewhl.theory import MeterChange, MeterMap, humanize_notes_grouped, quantize_notes


def _transient_buf(dur_s: float = 2.0) -> AudioBuffer:
    n = int(SAMPLE_RATE * dur_s)
    arr = np.zeros((2, n), dtype=np.float32)
    for sec in (0.02, 0.54, 1.03, 1.48):
        s0 = int(sec * SAMPLE_RATE)
        ln = min(800, n - s0)
        t = np.arange(ln, dtype=np.float32) / float(SAMPLE_RATE)
        hit = (0.9 * np.sin(2.0 * np.pi * 120.0 * t) * np.exp(-t / 0.01)).astype(
            np.float32
        )
        arr[:, s0 : s0 + ln] += hit[np.newaxis, :]
    return AudioBuffer(arr, SAMPLE_RATE)


# -- F1: Audio Transient Quantization ------------------------------------------


def test_f1_audio_transient_quantization() -> None:
    assert parse_quantize_grid("1/16") == pytest.approx(0.25)
    assert parse_quantize_grid("1/8T") == pytest.approx(1.0 / 3.0)

    buf = _transient_buf(2.0)
    tl = Timeline(bpm=120.0)
    markers = quantize_audio_warp_markers(buf, grid="1/4", timeline=tl, amount=1.0)
    assert len(markers) >= 2

    clip = AudioClip(source=buf, start_beat=0.0)
    qclip = clip.quantize(grid="1/4", timeline=tl, amount=0.8)
    assert not clip.beat_warp_markers  # immutable original
    assert qclip.beat_warp_markers is not None and len(qclip.beat_warp_markers) >= 2


# -- F2: Ripple Editing & MarkerLane Interchange -------------------------------


def test_f2_ripple_editing_and_marker_interchange(tmp_path: Path) -> None:
    sess = Session(
        bpm=120.0,
        bars=4.0,
        meter_map=MeterMap(
            changes=(
                MeterChange(bar=0, numerator=4, denominator=4),
                MeterChange(bar=2, numerator=3, denominator=4),
            )
        ),
    )
    sess.playlist.markers.add(beat=0.0, name="Intro")
    sess.playlist.markers.add(beat=4.0, name="Verse")
    sess.playlist.markers.add(beat=8.0, name="Chorus")
    sess.add_track(
        "lead",
        Synth("supersaw"),
        clips=[
            PatternClip(
                pattern=Pattern(
                    notes=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=2.0)]
                ),
                start_beat=4.0,
            )
        ],
        volume_automation=AutomationLane.from_pairs(
            [(0.0, 0.0), (4.0, -3.0), (8.0, 0.0)]
        ),
    )

    sess.ripple_insert_time(at_beat=4.0, delta_beats=4.0)
    assert sess.bars == pytest.approx(5.0)
    assert [m.beat for m in sess.playlist.markers.markers] == [0.0, 8.0, 12.0]
    assert sess.tracks["lead"].clips[0].start_beat == pytest.approx(8.0)

    sess.ripple_delete_range(start_beat=4.0, end_beat=8.0)
    assert sess.bars == pytest.approx(4.0)
    assert [m.beat for m in sess.playlist.markers.markers] == [0.0, 4.0, 8.0]
    assert sess.tracks["lead"].clips[0].start_beat == pytest.approx(4.0)

    # MarkerLane -> WAV RIFF cue chunks
    bundle = sess.render(tmp_path / "f2_wav", bypass_mastering=True)
    chunks = read_wav_riff_chunks(bundle.mix_path)
    cue_labels = [c["label"] for c in chunks.get("cue_markers", [])]
    assert "Intro" in cue_labels and "Verse" in cue_labels

    # MarkerLane -> MIDI Type-1 markers round-trip
    mid_path = tmp_path / "f2.mid"
    export_midi(
        {"lead": [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0)]},
        mid_path,
        bpm=120.0,
        markers=[(0.0, "Intro"), (4.0, "Verse")],
    )
    mid_data = import_midi(mid_path)
    assert "Intro" in [m[1] for m in mid_data.markers]

    # MarkerLane -> DAWproject sidecar round-trip
    dp = tmp_path / "f2.dawproject"
    export_dawproject(sess, dp)
    imp, _ = import_dawproject(dp)
    assert [m.name for m in imp.playlist.markers.markers] == [
        "Intro",
        "Verse",
        "Chorus",
    ]


# -- F3: TrackTemplate & MixSnapshot -------------------------------------------


def test_f3_track_template_and_mix_snapshots(tmp_path: Path) -> None:
    sess = Session(bpm=120.0, bars=1.0)
    sess.add_track(
        "bass", Synth("reese_bass"), fader_db=-3.0, pan=0.2, fx=FXChain().highpass(40.0)
    )
    tpl = TrackTemplate.from_track(sess.tracks["bass"], name="bass_tpl")
    tpl_path = tmp_path / "bass.template.json"
    tpl.save(tpl_path)
    tpl2 = TrackTemplate.load(tpl_path)
    assert tpl2.fader_db == pytest.approx(-3.0) and tpl2.pan == pytest.approx(0.2)

    sess.capture_mix_snapshot("v1")
    sess.tracks["bass"].fader_db = -9.0
    sess.tracks["bass"].pan = -0.4
    sess.capture_mix_snapshot("v2")

    assert sess.list_mix_snapshots() == ["v1", "v2"]
    diff = sess.diff_mix_snapshots("v1", "v2")
    assert "bass" in diff["tracks"]

    sess.recall_mix_snapshot("v1")
    assert sess.tracks["bass"].fader_db == pytest.approx(-3.0)
    assert sess.tracks["bass"].pan == pytest.approx(0.2)


# -- F4: Unified Quantize & Chord-Grouped Humanize + Groove Ordering -----------


def test_f4_quantize_humanize_grouped_and_groove_after_midi_fx() -> None:
    # Sensitivity window: note at 0.04 snaps to 0.0, note at 0.12 stays untouched with sensitivity=0.4 on 0.25 grid
    notes = [
        NoteEvent(pitch=60, start_beat=0.04, duration_beats=0.5),
        NoteEvent(pitch=64, start_beat=0.12, duration_beats=0.5),
    ]
    q = quantize_notes(notes, grid_beats=0.25, strength=1.0, sensitivity=0.4)
    assert q[0].start_beat == pytest.approx(0.0)
    assert q[1].start_beat == pytest.approx(0.12)

    # Chord-grouped humanization preserves chord cohesion within tolerance
    chord = [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=90),
        NoteEvent(pitch=64, start_beat=0.0, duration_beats=1.0, velocity=90),
        NoteEvent(pitch=67, start_beat=0.0, duration_beats=1.0, velocity=90),
    ]
    hum = humanize_notes_grouped(
        chord, timing_beats=0.05, velocity_range=10, preserve_chords=True, seed=42
    )
    assert hum[0].start_beat == pytest.approx(hum[1].start_beat)
    assert hum[1].start_beat == pytest.approx(hum[2].start_beat)

    # Pattern & MidiFXChain helpers
    pat = Pattern(notes=list(notes)).quantize(0.25, strength=1.0)
    assert pat.notes[0].start_beat == pytest.approx(0.0)
    chain = (
        MidiFXChain()
        .quantize(grid_beats=0.25, strength=1.0)
        .groove(groove="mpc_swing", global_amount=0.5)
    )
    res_n, _, _ = chain.process(notes)
    assert len(res_n) == 2

    # Clip.groove executes AFTER clip.midi_fx
    clip = PatternClip(
        pattern=Pattern(
            notes=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0)]
        ),
        start_beat=0.0,
        midi_fx=MidiFXChain().arpeggiator(rate_beats=0.25),
        groove="mpc_swing",
    )
    expanded, _, _ = expand_pattern_clip(clip)
    # Offbeat 16ths generated by arpeggiator should now be swung by clip.groove
    assert any(
        abs(n.start_beat - 0.25) > 1e-4 for n in expanded if 0.2 < n.start_beat < 0.35
    )


# -- F5: Solo-Safe & MixLinkGroup ----------------------------------------------


def test_f5_solo_safe_and_mix_link_groups(tmp_path: Path) -> None:
    sess = Session(bpm=120.0, bars=1.0)
    sess.add_bus("reverb_aux", solo_safe=True)
    sess.add_track(
        "kick",
        DrumSynth(),
        pattern=Pattern(
            notes=[NoteEvent(pitch=36, start_beat=0.0, duration_beats=0.25)]
        ),
        fader_db=-6.0,
        solo=True,
        sends={"reverb_aux": -6.0},
    )
    sess.add_track(
        "bass",
        Synth("reese_bass"),
        pattern=Pattern(
            notes=[NoteEvent(pitch=36, start_beat=0.0, duration_beats=1.0)]
        ),
    )
    grp = sess.add_link_group(
        "rhythm", ["kick", "bass"], link_mute=True, link_solo=True
    )
    assert isinstance(grp, MixLinkGroup)
    bundle = sess.render(tmp_path / "f5_out", bypass_mastering=True)
    assert bundle.mix.num_samples > 0


# -- F6: ScoreData Repeats/Expression & LilyPond Round-Trip --------------------


def test_f6_score_repeats_expression_and_lilypond(tmp_path: Path) -> None:
    score = ScoreData(
        title="Test Piece",
        composer="Vibewhl",
        bpm=120.0,
        parts={
            "melody": [
                NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=80),
                NoteEvent(pitch=64, start_beat=1.0, duration_beats=1.0, velocity=80),
                NoteEvent(pitch=67, start_beat=2.0, duration_beats=2.0, velocity=80),
            ]
        },
        repeats=[{"start_beat": 0.0, "end_beat": 4.0, "times": 2}],
        articulations=[{"part": "melody", "beat": 0.0, "kind": "staccato"}],
        hairpins=[
            {
                "part": "melody",
                "start_beat": 0.0,
                "end_beat": 2.0,
                "kind": "crescendo",
                "delta_velocity": 30.0,
            }
        ],
    )
    unrolled = score.unroll_repeats()
    assert len(unrolled.parts["melody"]) == 6
    realized = score.realize_expression()
    assert realized.parts["melody"][0].duration_beats == pytest.approx(0.5)
    assert realized.parts["melody"][2].velocity > realized.parts["melody"][0].velocity

    ly_text, exp_rep = format_lilypond(score)
    assert "\\version" in ly_text and exp_rep.format == "lilypond"
    parsed, imp_rep = parse_lilypond(ly_text)
    assert imp_rep.format == "lilypond"
    assert len(parsed.parts["melody"]) == 3

    ly_file = tmp_path / "score.ly"
    export_score(score, ly_file)
    rt_score, _ = import_score(ly_file)
    assert len(rt_score.parts["melody"]) == 3


# -- F7: Click Track & Count-In ------------------------------------------------


def test_f7_click_track_and_count_in_session(tmp_path: Path) -> None:
    tl = Timeline(bpm=120.0)
    click, ci_samps = render_click_track(tl, total_beats=4.0, count_in_bars=1)
    assert ci_samps == int(2.0 * SAMPLE_RATE)
    assert click.peak_dbfs() > -60.0

    base = AudioBuffer.silence(int(2.0 * SAMPLE_RATE))
    with_ci = prepend_count_in(base, ci_samps)
    assert with_ci.num_samples == base.num_samples + ci_samps

    sess = Session(bpm=120.0, bars=1.0)
    sess.add_track(
        "lead",
        Synth("supersaw"),
        pattern=Pattern(
            notes=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=2.0)]
        ),
    )
    prev = sess.render_preview(
        bars=(0, 1), click_track=True, count_in_bars=1, master=False
    )
    assert prev.audio.num_samples > int(2.5 * SAMPLE_RATE)


# -- F8: SceneMatrix Arrangement Compiler --------------------------------------


def test_f8_scene_matrix_deterministic_compilation() -> None:
    p_a = Pattern(notes=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0)])
    p_b = Pattern(notes=[NoteEvent(pitch=67, start_beat=0.0, duration_beats=1.0)])

    matrix = SceneMatrix(beats_per_bar=4.0)
    matrix.add_scene(
        "Intro",
        {"lead": ClipSlot(clip=PatternClip(pattern=p_a, start_beat=0.0))},
        length_bars=2.0,
        follow_action=FollowAction(action="next"),
    )
    matrix.add_scene(
        "Drop",
        {"lead": ClipSlot(clip=PatternClip(pattern=p_b, start_beat=0.0))},
        length_bars=2.0,
        follow_action=FollowAction(action="any"),
    )
    pl1, sec1 = matrix.compile(bars=8.0, seed=123)
    pl2, sec2 = matrix.compile(bars=8.0, seed=123)
    assert [s.name for s in sec1.sections] == [s.name for s in sec2.sections]
    assert len(sec1.sections) == 4
    assert len(pl1.clips_by_track["lead"]) == len(pl2.clips_by_track["lead"]) == 4


def test_mix_snapshot_preserves_full_send_route_and_channel_state() -> None:
    from vibewhl.assembly._session_models import SendRoute
    from vibewhl.assembly._session_snapshots import MixSnapshot

    sess = Session(bpm=120.0, bars=1.0)
    sess.add_aux("verb")
    sess.add_aux("delay")
    sess.add_aux("extra")
    sess.add_track(
        "lead",
        Synth("reese_bass"),
        fader_db=-2.0,
        pan=0.25,
        pan_mode="dual",
        pan_law="-3dB",
        pan_l=-0.8,
        pan_r=0.7,
        phase_invert=True,
        delay_ms=12.5,
        sends=[
            SendRoute(
                target="verb",
                gain_db=-6.0,
                tap="pre_fx",
                mute=True,
                sidechain_only=False,
                pan=-0.3,
                pan_mode="dual",
                pan_law="-4.5dB",
                pan_l=-0.6,
                pan_r=0.4,
            ),
            SendRoute(
                target="delay",
                gain_db=-9.0,
                pre_fader=True,
                sidechain_only=True,
                pan=0.5,
            ),
        ],
    )

    snap = sess.capture_mix_snapshot("base")
    lead_snap = snap.tracks["lead"]
    assert lead_snap["pan_mode"] == "dual"
    assert lead_snap["pan_law"] == "-3db"
    assert lead_snap["pan_l"] == pytest.approx(-0.8)
    assert lead_snap["pan_r"] == pytest.approx(0.7)
    assert lead_snap["phase_invert"] is True
    assert lead_snap["delay_ms"] == pytest.approx(12.5)
    assert isinstance(lead_snap["sends"]["verb"], dict)
    assert lead_snap["sends"]["verb"]["tap"] == "pre_fx"
    assert lead_snap["sends"]["verb"]["mute"] is True
    assert lead_snap["sends"]["verb"]["pan_mode"] == "dual"
    assert lead_snap["sends"]["delay"]["sidechain_only"] is True

    # Mutate all fields and add a post-snapshot send
    tr = sess.tracks["lead"]
    tr.pan = -0.5
    tr.pan_mode = "balance"
    tr.pan_law = "0db"
    tr.pan_l = -1.0
    tr.pan_r = 1.0
    tr.phase_invert = False
    tr.delay_ms = 0.0
    tr.sends = {
        "verb": SendRoute(target="verb", gain_db=-6.0, tap="post_fader", mute=False),
        "extra": SendRoute(target="extra", gain_db=-3.0),
    }
    sess.capture_mix_snapshot("mutated")

    diff = sess.diff_mix_snapshots("base", "mutated")
    lead_diff = diff["tracks"]["lead"]
    assert "pan_mode" in lead_diff
    assert "pan_law" in lead_diff
    assert "pan_l" in lead_diff
    assert "pan_r" in lead_diff
    assert "phase_invert" in lead_diff
    assert "delay_ms" in lead_diff
    assert "sends" in lead_diff

    # Selective recall: phase only
    sess.recall_mix_snapshot("base", include=["phase"])
    assert tr.phase_invert is True
    assert tr.delay_ms == pytest.approx(0.0)
    assert tr.pan_mode == "balance"

    # Selective recall: delay only
    sess.recall_mix_snapshot("base", include=["delay"])
    assert tr.delay_ms == pytest.approx(12.5)
    assert tr.pan_mode == "balance"

    # Selective recall: pan restores pan_mode/pan_law/pan_l/pan_r
    sess.recall_mix_snapshot("base", include=["pan"])
    assert tr.pan == pytest.approx(0.25)
    assert tr.pan_mode == "dual"
    assert tr.pan_law == "-3db"
    assert tr.pan_l == pytest.approx(-0.8)
    assert tr.pan_r == pytest.approx(0.7)

    # Selective recall: sends rebuilds SendRoute objects and prunes post-snapshot sends
    sess.recall_mix_snapshot("base", include=["sends"])
    assert isinstance(tr.sends, dict)
    assert set(tr.sends.keys()) == {"verb", "delay"}
    assert "extra" not in tr.sends
    verb = tr.sends["verb"]
    assert isinstance(verb, SendRoute)
    assert verb.tap == "pre_fx"
    assert verb.pre_fader is True
    assert verb.mute is True
    assert verb.pan == pytest.approx(-0.3)
    assert verb.pan_mode == "dual"
    assert verb.pan_law == "-4.5db"
    assert verb.pan_l == pytest.approx(-0.6)
    assert verb.pan_r == pytest.approx(0.4)
    assert tr.sends["delay"].sidechain_only is True

    # Legacy sidecar snapshot without the 6 new keys and with bare-float sends
    legacy = MixSnapshot(
        name="legacy",
        tracks={
            "lead": {
                "trim_db": 0.0,
                "fader_db": -5.0,
                "pan": 0.1,
                "width": 1.0,
                "mute": False,
                "solo": False,
                "sends": {"verb": -12.0},
            }
        },
    )
    sess._snapshots_store()["legacy"] = legacy
    sess.recall_mix_snapshot("legacy")
    assert tr.fader_db == pytest.approx(-5.0)
    assert tr.pan == pytest.approx(0.1)
    assert tr.phase_invert is True  # unchanged because absent from legacy snapshot
    assert tr.delay_ms == pytest.approx(12.5)
    assert isinstance(tr.sends, dict)
    assert set(tr.sends.keys()) == {"verb"}
    assert isinstance(tr.sends["verb"], SendRoute)
    assert tr.sends["verb"].gain_db == pytest.approx(-12.0)
