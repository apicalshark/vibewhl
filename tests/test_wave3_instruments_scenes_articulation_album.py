"""Comprehensive Wave 3 tests (Tasks 11–15): slice-to-kit, scene matrix, SFZ autosampler, articulation map, album mastering."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from vibewhl.assembly import AlbumMasterReport, AlbumMontage, Session
from vibewhl.cli import app
from vibewhl.core import (
    SAMPLE_RATE,
    ArticulationMap,
    ArticulationRule,
    AudioBuffer,
    ClipSlot,
    CompiledSceneMatrix,
    CueTrack,
    FollowAction,
    NoteEvent,
    Pattern,
    Playlist,
    SceneMatrix,
    ScoreData,
    SectionsLane,
    Timeline,
    format_album_cue_sheet,
    read_audio_metadata,
)
from vibewhl.fx import FXChain, master_album
from vibewhl.instruments import (
    AutoSampleConfig,
    BeatSlicer,
    DrumKit,
    SFZInstrument,
    SFZRegion,
    auto_sample,
    write_sfz,
)


def _make_sine(
    freq_hz: float = 440.0,
    duration_s: float = 0.25,
    amp: float = 0.4,
) -> AudioBuffer:
    n = max(1, round(duration_s * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    wave = (amp * np.sin(2.0 * math.pi * freq_hz * t)).astype(np.float32)
    return AudioBuffer(np.vstack([wave, wave]))


class _SimpleToneSynth:
    """Fast deterministic pure-Python synth for unit tests."""

    def render(
        self,
        notes: list[NoteEvent],
        *,
        timeline: Timeline | None = None,
        total_samples: int | None = None,
        **_kwargs: object,
    ) -> AudioBuffer:
        tl = timeline or Timeline(bpm=120.0)
        end_beat = max((n.start_beat + n.duration_beats for n in notes), default=1.0)
        n_total = (
            total_samples
            if total_samples is not None
            else max(1, tl.beats_to_samples(end_beat))
        )
        out = np.zeros((2, n_total), dtype=np.float32)
        for n in notes:
            s0 = max(0, tl.beats_to_samples(n.start_beat))
            s1 = min(n_total, tl.beats_to_samples(n.start_beat + n.duration_beats))
            if s1 <= s0:
                continue
            freq = 440.0 * (2.0 ** ((n.pitch - 69) / 12.0))
            amp = 0.4 * (float(n.velocity) / 127.0)
            t = np.arange(s1 - s0, dtype=np.float32) / float(SAMPLE_RATE)
            sig = (amp * np.sin(2.0 * math.pi * freq * t)).astype(np.float32)
            out[0, s0:s1] += sig
            out[1, s0:s1] += sig
        return AudioBuffer(np.clip(out, -1.0, 1.0))


# ---------------------------------------------------------------------------
# Task 11: Slice-to-drum-kit workflow
# ---------------------------------------------------------------------------


def test_drum_kit_from_audio_slices_chromatic_gm_names_and_empty() -> None:
    s0 = _make_sine(110.0, 0.08, 0.6)
    s1 = _make_sine(220.0, 0.08, 0.5)
    empty = AudioBuffer.silence(0)
    s2 = _make_sine(440.0, 0.08, 0.4)

    kit = DrumKit.from_audio_slices(
        [s0, empty, s1, s2],
        start_note=36,
        pad_names=["kick", "empty_pad", "snare", "hat"],
        gain_db=[0.0, 0.0, -3.0, -6.0],
        exclusive=True,
        vel_to_gain_db=6.0,
    )
    # Empty slice at index 1 skipped; indices 0, 2, 3 mapped to 36, 38, 39
    assert sorted(kit._pad_configs) == [36, 38, 39]
    assert kit.pad_names == {36: "kick", 38: "snare", 39: "hat"}
    assert 38 in kit.choke_groups[36]
    assert 39 in kit.choke_groups[36]

    tl = Timeline(bpm=120.0)
    buf = kit.render(
        [
            NoteEvent(pitch=36, start_beat=0.0, duration_beats=0.5, velocity=120),
            NoteEvent(pitch=38, start_beat=0.5, duration_beats=0.5, velocity=100),
        ],
        timeline=tl,
    )
    assert buf.num_samples > 0
    assert np.all(np.isfinite(buf.data))
    assert float(np.max(np.abs(buf.data))) > 0.05

    # GM mapping + empty list handling
    gm_kit = DrumKit.from_audio_slices([s0, s1, s2], mapping="gm")
    assert sorted(gm_kit._pad_configs) == [36, 38, 42]
    empty_kit = DrumKit.from_audio_slices([])
    assert empty_kit._pad_configs == {}


def test_beat_slicer_to_drum_kit_roundtrip() -> None:
    loop = AudioBuffer(
        np.concatenate(
            [_make_sine(100.0, 0.1, 0.5).data, _make_sine(300.0, 0.1, 0.5).data],
            axis=1,
        )
    )
    slicer = BeatSlicer(loop, num_slices=4, base_note=36, exclusive=True)
    slicer.set_slice(0, gain_db=-2.0, pan=-0.25)
    slicer.set_slice(1, fx=FXChain().gain(-3.0))

    kit = slicer.to_drum_kit(pad_names=["hit0", "hit1", "hit2", "hit3"])
    assert isinstance(kit, DrumKit)
    assert sorted(kit._pad_configs) == [36, 37, 38, 39]
    assert kit.pad_names[36] == "hit0"
    assert kit._pad_configs[36].gain_db == pytest.approx(-2.0)
    assert kit._pad_configs[37].fx is not None

    rendered = kit.render(
        [NoteEvent(pitch=36, start_beat=0.0, duration_beats=0.5, velocity=110)],
        timeline=Timeline(bpm=120.0),
    )
    assert float(np.max(np.abs(rendered.data))) > 0.05


# ---------------------------------------------------------------------------
# Task 12: Scene playback & Session.apply_scene_matrix
# ---------------------------------------------------------------------------


def test_scene_matrix_compile_backward_compat_and_compile_arrangement() -> None:
    pat_a = Pattern([NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0)])
    pat_b = Pattern([NoteEvent(pitch=67, start_beat=0.0, duration_beats=1.0)])

    matrix = SceneMatrix(beats_per_bar=4.0)
    matrix.add_scene(
        "Intro",
        slots={
            "lead": ClipSlot(
                clip=pat_a,
                follow_action=FollowAction(action="next", after_bars=1.0),
            )
        },
        length_bars=4.0,
        tempo=110.0,
        meter=(4, 4),
        follow_action=FollowAction(action="next", after_bars=2.0),
    )
    matrix.add_scene(
        "Chorus",
        slots={"lead": ClipSlot(clip=pat_b)},
        length_bars=2.0,
        tempo=130.0,
        meter=(3, 4),
        follow_action=FollowAction(action="stop", after_bars=2.0),
    )

    # Backward-compatible compile() still returns (Playlist, SectionsLane)
    pl_legacy, sec_legacy = matrix.compile(bars=4.0)
    assert isinstance(pl_legacy, Playlist)
    assert isinstance(sec_legacy, SectionsLane)

    compiled = matrix.compile_arrangement(bars=8.0)
    assert isinstance(compiled, CompiledSceneMatrix)
    assert compiled.scene_sequence == ["Intro", "Chorus"]
    # Intro played 2 bars (after_bars=2.0) @ 4/4 = 8 beats; Chorus played 2 bars @ 3/4 = 6 beats
    assert compiled.total_bars == pytest.approx(4.0)
    assert compiled.total_beats == pytest.approx(14.0)
    assert compiled.tempo_points == [(0.0, 110.0), (8.0, 130.0)]
    assert compiled.meter_changes == [(0, (4, 4)), (2, (3, 4))]
    # Within Intro (2 bars), lead clip slot switched after 1 bar from pat_a (beat 0) to pat_b (beat 4)
    lead_clips = compiled.playlist.clips_by_track["lead"]
    assert len(lead_clips) == 3
    assert lead_clips[0].start_beat == pytest.approx(0.0)
    assert lead_clips[1].start_beat == pytest.approx(4.0)
    assert lead_clips[2].start_beat == pytest.approx(8.0)


def test_session_apply_scene_matrix_end_to_end_render(tmp_path: Path) -> None:
    pat_a = Pattern(
        [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100)]
    )
    pat_b = Pattern(
        [NoteEvent(pitch=64, start_beat=0.0, duration_beats=1.0, velocity=100)]
    )

    matrix = SceneMatrix()
    matrix.add_scene(
        "A",
        {"synth": pat_a},
        length_bars=1.0,
        tempo=120.0,
        meter=(4, 4),
        follow_action=FollowAction(action="next", after_bars=1.0),
    )
    matrix.add_scene(
        "B",
        {"synth": pat_b},
        length_bars=1.0,
        tempo=140.0,
        meter=(3, 4),
        follow_action=FollowAction(action="stop", after_bars=1.0),
    )

    session = Session(bpm=100.0, bars=4.0)
    session.add_track("synth", instrument=_SimpleToneSynth())
    compiled = session.apply_scene_matrix(matrix, bars=4.0)
    assert compiled.scene_sequence == ["A", "B"]
    assert session.bpm == pytest.approx(120.0)
    assert session.tempo_points == [(0.0, 120.0), (4.0, 140.0)]
    assert session.meter_map is not None
    assert session.bars == pytest.approx(2.0)

    bundle = session.render(
        out_dir=tmp_path / "scene_render",
        bypass_mastering=True,
        write_report=False,
    )
    assert bundle.mix.num_samples > 0
    assert np.all(np.isfinite(bundle.mix.data))
    assert float(np.max(np.abs(bundle.mix.data))) > 0.05


# ---------------------------------------------------------------------------
# Task 13: Pure-Python SFZ auto-sampler & serializer
# ---------------------------------------------------------------------------


def test_auto_sample_write_sfz_and_reload_roundtrip(tmp_path: Path) -> None:
    synth = _SimpleToneSynth()
    cfg = AutoSampleConfig(
        low_note=60,
        high_note=72,
        note_step=12,
        velocity_layers=(64, 112),
        round_robins=2,
        note_duration_s=0.12,
        tail_s=0.04,
        name="mini_sine",
    )
    res = auto_sample(synth, tmp_path / "bank", cfg)
    assert res.sfz_path.is_file()
    assert res.note_count == 2
    assert res.velocity_layer_count == 2
    assert res.round_robin_count == 2
    assert len(res.sample_paths) == 8
    assert len(res.regions) == 8

    # Reload with SFZInstrument and render audio
    sfz_inst = SFZInstrument(res.sfz_path)
    assert len(sfz_inst.regions) == 8
    rendered = sfz_inst.render(
        [
            NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.25, velocity=60),
            NoteEvent(pitch=72, start_beat=0.25, duration_beats=0.25, velocity=120),
        ],
        timeline=Timeline(bpm=120.0),
    )
    assert rendered.num_samples > 0
    assert np.all(np.isfinite(rendered.data))
    assert float(np.max(np.abs(rendered.data))) > 0.02

    # Export SFZ with copy_samples=True and reload independently
    exported_sfz = sfz_inst.export_sfz(
        tmp_path / "exported" / "copy.sfz",
        copy_samples=True,
        comment="Roundtrip test",
    )
    assert exported_sfz.is_file()
    reloaded = SFZInstrument(exported_sfz)
    assert len(reloaded.regions) == 8

    # Direct write_sfz test
    direct_sfz = write_sfz(
        [SFZRegion(sample=res.sample_paths[0], lokey=0, hikey=127, pitch_keycenter=60)],
        tmp_path / "bank" / "single.sfz",
    )
    assert direct_sfz.is_file()


# ---------------------------------------------------------------------------
# Task 14: Core ArticulationMap pipeline
# ---------------------------------------------------------------------------


def test_articulation_map_pattern_score_sfz_and_track_render(tmp_path: Path) -> None:
    # Backward-compatible NoteEvent default
    plain = NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0)
    assert plain.articulation is None

    art_map = ArticulationMap(
        name="strings",
        default_articulation="sustain",
        rules={
            "sustain": ArticulationRule(name="sustain", keyswitch=24, cc={1: 90}),
            "staccato": ArticulationRule(
                name="staccato",
                keyswitch=25,
                cc={1: 40},
                duration_scale=0.5,
                velocity_scale=1.1,
            ),
        },
    )

    pat = Pattern(
        [
            NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=80),
            NoteEvent(
                pitch=64,
                start_beat=1.0,
                duration_beats=1.0,
                velocity=80,
                articulation="staccato",
            ),
        ]
    )
    realized = pat.apply_articulation_map(art_map)
    pitches = [n.pitch for n in realized.notes]
    assert 24 in pitches  # sustain keyswitch
    assert 25 in pitches  # staccato keyswitch
    stacc_notes = [n for n in realized.notes if n.pitch == 64]
    assert len(stacc_notes) == 1
    assert stacc_notes[0].duration_beats == pytest.approx(0.5)
    assert stacc_notes[0].velocity == 88
    assert [(c.controller, c.value) for c in realized.cc_events] == [(1, 90), (1, 40)]

    # ScoreData.realize_expression with articulation_map
    score = ScoreData(
        parts={
            "violin": [
                NoteEvent(pitch=67, start_beat=0.0, duration_beats=1.0, velocity=80)
            ]
        },
        articulations=[{"part": "violin", "beat": 0.0, "kind": "staccato"}],
    )
    realized_score = score.realize_expression(articulation_map=art_map)
    assert any(n.pitch == 25 for n in realized_score.parts["violin"])
    assert any(
        n.pitch == 67 and abs(n.duration_beats - 0.5) < 1e-6
        for n in realized_score.parts["violin"]
    )

    # Pure Layer 1 ArticulationMap.from_sfz
    sample_wav = tmp_path / "tone.wav"
    _make_sine(440.0, 0.1, 0.4).save_wav(sample_wav)
    sfz_file = tmp_path / "strings.sfz"
    sfz_file.write_text(
        "<global>\nsw_lokey=24 sw_hikey=25 sw_default=24\n"
        "<group>\nsw_last=24 sw_label=legato\n"
        "<region>\nsample=tone.wav lokey=48 hikey=84 pitch_keycenter=60\n"
        "<group>\nsw_last=25 sw_label=pizzicato\n"
        "<region>\nsample=tone.wav lokey=48 hikey=84 pitch_keycenter=60\n",
        encoding="utf-8",
    )
    sfz_map = ArticulationMap.from_sfz(sfz_file)
    assert sfz_map.default_articulation == "legato"
    assert sfz_map.rules["legato"].keyswitch == 24
    assert sfz_map.rules["pizzicato"].keyswitch == 25

    sfz_inst = SFZInstrument(sfz_file)
    assert sfz_inst.to_articulation_map().rules["pizzicato"].keyswitch == 25

    # Track(articulation_map=...) rendering
    session = Session(bpm=120.0, bars=1.0)
    session.add_track(
        "strings",
        instrument=_SimpleToneSynth(),
        pattern=pat,
        articulation_map=art_map,
    )
    bundle = session.render(
        out_dir=tmp_path / "art_render",
        bypass_mastering=True,
        write_report=False,
    )
    assert float(np.max(np.abs(bundle.mix.data))) > 0.05


# ---------------------------------------------------------------------------
# Task 15: Album mastering API & AlbumMontage sequencer
# ---------------------------------------------------------------------------


def test_cue_track_master_album_and_montage_export(tmp_path: Path) -> None:
    cue_text = format_album_cue_sheet(
        "album_master.wav",
        [
            CueTrack(title="Intro", start_samples=0, isrc="USRC17607839"),
            CueTrack(
                title="Main Theme",
                start_samples=SAMPLE_RATE * 10,
                pregap_samples=SAMPLE_RATE * 2,
                isrc="USRC17607840",
            ),
        ],
        title="Test Album",
        performer="Test Artist",
        catalog="0123456789012",
    )
    assert "CATALOG 0123456789012" in cue_text
    assert "TRACK 01 AUDIO" in cue_text
    assert "TRACK 02 AUDIO" in cue_text
    assert "INDEX 00 00:08:00" in cue_text
    assert "INDEX 01 00:10:00" in cue_text
    assert "ISRC USRC17607839" in cue_text

    # Relative loudness preservation in master_album
    quiet = _make_sine(220.0, 1.0, 0.15)
    loud = _make_sine(330.0, 1.0, 0.50)
    rel_res = master_album(
        [quiet, loud],
        target_lufs=-14.0,
        ceiling_dbtp=-1.0,
        preserve_relative_loudness=True,
    )
    assert len(rel_res.tracks) == 2
    assert rel_res.track_lufs[1] > rel_res.track_lufs[0] + 3.0
    assert rel_res.album_true_peak_dbtp <= -0.8
    assert rel_res.replaygain_album_gain.endswith(" dB")

    indep_res = master_album(
        [quiet, loud],
        target_lufs=-14.0,
        ceiling_dbtp=-1.0,
        preserve_relative_loudness=False,
    )
    assert abs(indep_res.track_lufs[1] - indep_res.track_lufs[0]) < 1.5

    # AlbumMontage with gap, crossfade, multi-format export, CUE, chapters, DDP
    montage = AlbumMontage(title="Neon Nights", artist="Synthwave Lab", year="2026")
    montage.add_track("Opening", quiet, gap_seconds=0.0, isrc="USAA12600001")
    montage.add_track("Drive", loud, gap_seconds=0.5, isrc="USAA12600002")
    montage.add_track(
        "Outro",
        _make_sine(440.0, 1.0, 0.25),
        crossfade_seconds=0.2,
        isrc="USAA12600003",
    )
    out_dir = tmp_path / "album_out"
    report = montage.export(
        out_dir,
        formats=("wav", "flac"),
        target_lufs=-14.0,
        ceiling_dbtp=-1.0,
        write_cue=True,
        write_ddp=True,
    )
    assert isinstance(report, AlbumMasterReport)
    assert len(report.tracks) == 3
    assert report.cue_path is not None and Path(report.cue_path).is_file()
    assert report.ddp_dir is not None
    ddp_path = Path(report.ddp_dir)
    for fname in ("DDPID", "DDPMS", "DDPPQ", "IMAGE.DAT", "manifest.json"):
        assert (ddp_path / fname).is_file()

    # Check continuous FLAC carries chapters & album ReplayGain
    flac_master = out_dir / "Neon_Nights_master.flac"
    assert flac_master.is_file()
    tags = read_audio_metadata(flac_master)
    assert "replaygain_album_gain" in tags
    assert "chapter001" in tags


def test_cli_master_album_dry_run_and_execute(tmp_path: Path) -> None:
    t1 = tmp_path / "01_intro.wav"
    t2 = tmp_path / "02_finale.wav"
    _make_sine(220.0, 0.8, 0.25).save_wav(t1)
    _make_sine(330.0, 0.8, 0.40).save_wav(t2)

    runner = CliRunner()
    out_dir = tmp_path / "cli_album"

    dry = runner.invoke(
        app,
        [
            "master-album",
            str(t1),
            str(t2),
            "--out",
            str(out_dir),
            "--title",
            "CLI Album",
            "--artist",
            "CLI Artist",
            "--preset",
            "spotify",
            "--dry-run",
            "--json",
        ],
    )
    assert dry.exit_code == 0, dry.output
    dry_data = json.loads(dry.output)
    assert dry_data["dry_run"] is True
    assert dry_data["track_count"] == 2
    assert dry_data["target_lufs"] == pytest.approx(-14.0)

    run = runner.invoke(
        app,
        [
            "master-album",
            str(t1),
            str(t2),
            "--out",
            str(out_dir),
            "--title",
            "CLI Album",
            "--artist",
            "CLI Artist",
            "--gap",
            "0.25",
            "--ddp",
            "--json",
        ],
    )
    assert run.exit_code == 0, run.output
    rep = json.loads(run.output)
    assert rep["title"] == "CLI Album"
    assert len(rep["tracks"]) == 2
    assert Path(rep["cue_path"]).is_file()
    assert Path(rep["ddp_dir"]).is_dir()


def test_autosample_and_sfz_export_reject_path_traversal_and_symlinks(
    tmp_path: Path,
) -> None:
    """Wave 1 Task 3: auto_sample and SFZInstrument.export_sfz enforce output containment."""
    from vibewhl.core.errors import ParameterValidationError

    synth = _SimpleToneSynth()
    out_dir = tmp_path / "sfz_out"
    out_dir.mkdir()

    # 1. auto_sample rejects escaping samples_subdir
    for bad_subdir in ("../escape_samples", str(tmp_path / "abs_samples"), r"..\win"):
        cfg = AutoSampleConfig(
            low_note=60,
            high_note=60,
            velocity_layers=(100,),
            note_duration_s=0.05,
            tail_s=0.02,
            samples_subdir=bad_subdir,
        )
        with pytest.raises(ParameterValidationError):
            auto_sample(synth, out_dir, config=cfg)

    # 2. auto_sample rejects escaping sfz_filename
    for bad_sfz in ("../escape.sfz", str(tmp_path / "abs.sfz"), r"..\escape.sfz"):
        cfg = AutoSampleConfig(
            low_note=60,
            high_note=60,
            velocity_layers=(100,),
            note_duration_s=0.05,
            tail_s=0.02,
        )
        with pytest.raises(ParameterValidationError):
            auto_sample(synth, out_dir, config=cfg, sfz_filename=bad_sfz)

    assert not (tmp_path / "escape_samples").exists()
    assert not (tmp_path / "escape.sfz").exists()

    # 3. SFZInstrument.export_sfz rejects escaping samples_dir
    sample_wav = tmp_path / "tone.wav"
    _make_sine(440.0, 0.05).save_wav(sample_wav)
    inst = SFZInstrument.from_regions(
        [SFZRegion(sample=str(sample_wav), lokey=60, hikey=60, pitch_keycenter=60)]
    )
    export_target = tmp_path / "sfz_export" / "inst.sfz"
    for bad_sdir in ("../escape_dir", str(tmp_path / "abs_dir"), r"..\win_dir"):
        with pytest.raises(ParameterValidationError):
            inst.export_sfz(export_target, samples_dir=bad_sdir, copy_samples=True)
    assert not (tmp_path / "escape_dir").exists()

    # 4. SFZInstrument.export_sfz rejects symlinked sample source
    sym_wav = tmp_path / "sym_tone.wav"
    sym_wav.symlink_to(sample_wav)
    sym_inst = SFZInstrument.from_regions(
        [SFZRegion(sample=str(sym_wav), lokey=60, hikey=60, pitch_keycenter=60)]
    )
    with pytest.raises(ParameterValidationError, match="(?i)symlink"):
        sym_inst.export_sfz(tmp_path / "sfz_export_sym" / "inst.sfz", copy_samples=True)
