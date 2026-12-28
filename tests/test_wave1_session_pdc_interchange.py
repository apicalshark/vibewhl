"""Wave 1 consolidated regression tests: Session state, DAWproject, Comping, OTIO, Multisample, PDC, Freeze/Bounce, and Cue/Listen."""

from __future__ import annotations

import io
import json
import wave
import zipfile
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from vibewhl.assembly import SendRoute, Session
from vibewhl.assembly._session_freeze_fingerprint import track_freeze_fingerprint
from vibewhl.assembly._session_monitor import ControlRoomConfig
from vibewhl.assembly.dawproject import export_dawproject, import_dawproject
from vibewhl.assembly.otio import export_otio, import_otio
from vibewhl.cli import app as cli_app
from vibewhl.core.automation import AutomationLane, AutomationPoint
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.comping import CompRegion, PhaseLockedCompGroup, TakeLane
from vibewhl.core.errors import ParameterValidationError, TypeValidationError
from vibewhl.core.playlist import AudioClip
from vibewhl.fx.chain import FXChain
from vibewhl.fx.master import MasterPipeline
from vibewhl.instruments._multisample_codec import (
    read_dspreset_zones,
    read_multisample_zones,
    write_multisample_zones,
)
from vibewhl.instruments.sampler import SampleZone


def _impulse_buffer(n_samples: int, impulse_idx: int, amp: float = 0.5) -> AudioBuffer:
    data = np.zeros((2, n_samples), dtype=np.float32)
    data[:, impulse_idx] = float(amp)
    return AudioBuffer(data)


def _delay_stage(delay_samples: int):
    def _proc(buf: AudioBuffer) -> AudioBuffer:
        n = buf.num_samples
        out = np.zeros_like(buf.data)
        if delay_samples < n:
            out[:, delay_samples:] = buf.data[:, : n - delay_samples]
        return AudioBuffer(out)

    return _proc


def _latent_fx(delay_samples: int, name: str = "delay_lat") -> FXChain:
    return FXChain().add_stage(
        _delay_stage(delay_samples),
        name=name,
        latency_samples=delay_samples,
    )


def _wav_bytes(num_frames: int, sample_rate: int = SAMPLE_RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        t = np.arange(num_frames, dtype=np.float64) / sample_rate
        pcm = (np.sin(2.0 * np.pi * 440.0 * t) * 16000.0).astype(np.int16)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Slice 1: Spatial placements lifecycle + DAWproject sidecar
# ---------------------------------------------------------------------------


def test_spatial_placements_clone_dawproject_inspect_validate(tmp_path: Path) -> None:
    sess = Session(bpm=120.0, bars=1.0, title="SpatialTest")
    sess.add_track("lead", audio=AudioBuffer.silence(sess.total_samples))
    sess.add_track("pad", audio=AudioBuffer.silence(sess.total_samples))
    az_lane = AutomationLane([AutomationPoint(0.0, -30.0), AutomationPoint(4.0, 30.0)])
    sess.set_track_spatial(
        "lead",
        azimuth_deg=25.0,
        elevation_deg=10.0,
        distance_m=2.5,
        lfe_send=0.2,
        role="object",
        azimuth_lane=az_lane,
    )
    sess.add_folder("synths", kind="summing", fx=FXChain().gain(-2.0))
    sess.assign_to_folder("lead", "synths")
    sess.add_link_group("g1", members=["lead", "pad"])
    sess.link_groups["g1"].link_warp = True

    # Session.clone preserves spatial placements deeply
    cloned = sess.clone()
    assert "lead" in cloned._spatial_placements
    assert cloned._spatial_placements["lead"]["azimuth_deg"] == 25.0
    cloned._spatial_placements["lead"]["azimuth_deg"] = -90.0
    assert sess._spatial_placements["lead"]["azimuth_deg"] == 25.0

    # inspect() and inspect_text() expose spatial_placements
    info = sess.inspect()
    assert "lead" in info["spatial_placements"]
    assert info["spatial_placements"]["lead"]["azimuth_deg"] == 25.0
    assert "spatial" in sess.inspect_text().lower()

    # DAWproject sidecar round-trip preserves spatial placements, FolderTrack.fx, MixLinkGroup.link_warp
    dp_path = tmp_path / "spatial.dawproject"
    export_dawproject(sess, dp_path, include_vibewhl_sidecar=True)
    loaded, _ = import_dawproject(dp_path)
    assert "lead" in loaded._spatial_placements
    assert loaded._spatial_placements["lead"]["azimuth_deg"] == pytest.approx(25.0)
    assert loaded._spatial_placements["lead"]["distance_m"] == pytest.approx(2.5)
    assert loaded._spatial_placements["lead"]["lfe_send"] == pytest.approx(0.2)
    assert isinstance(
        loaded._spatial_placements["lead"]["azimuth_lane"], AutomationLane
    )
    assert loaded.folders["synths"].fx is not None
    assert loaded.link_groups["g1"].link_warp is True

    # Plain DAWproject export reports dropped spatial/folder fx/link_groups
    plain_path = tmp_path / "plain.dawproject"
    rep = export_dawproject(sess, plain_path, include_vibewhl_sidecar=False)
    dropped_items = {d.item for d in rep.dropped}
    assert any("spatial_placements" in f for f in dropped_items)
    assert any("synths" in f for f in dropped_items)

    # Validation catches invalid spatial placements
    sess._spatial_placements["ghost"] = {"azimuth_deg": 0.0, "distance_m": 1.0}
    sess._spatial_placements["lead"]["distance_m"] = -1.0
    vrep = sess.validate()
    assert not vrep.ok
    assert any("ghost" in i.message for i in vrep.errors)
    assert any("distance_m" in i.message for i in vrep.errors)


# ---------------------------------------------------------------------------
# Slice 2: Track/bus/folder edit cascades
# ---------------------------------------------------------------------------


def test_track_bus_folder_edit_cascades_keep_session_valid() -> None:
    sess = Session(bpm=120.0, bars=1.0)
    sess.add_track("t1", audio=AudioBuffer.silence(sess.total_samples))
    sess.add_track("t2", audio=AudioBuffer.silence(sess.total_samples))
    sess.set_track_spatial("t1", azimuth_deg=15.0)
    sess.add_folder("f_sum", kind="summing")
    sess.assign_to_folder("t1", "f_sum")
    sess.assign_to_folder("t2", "f_sum")
    sess.add_link_group("lg", members=["t1", "t2", "f_sum"])

    # Rename track cascades to folder children, link_groups, spatial placements
    sess.rename_track("t1", "t1_new")
    assert "t1_new" in sess.folders["f_sum"].children
    assert "t1" not in sess.folders["f_sum"].children
    assert "t1_new" in sess.link_groups["lg"].members
    assert "t1_new" in sess._spatial_placements
    assert sess.validate().ok

    # Rename bus cascades to folder.bus and link_groups
    sess.rename_bus("f_sum", "f_sum_bus")
    assert sess.folders["f_sum"].bus == "f_sum_bus"
    assert "f_sum_bus" in sess.link_groups["lg"].members
    assert sess.validate().ok

    # Unassigning a track from summing folder resets its bus to master
    sess.assign_to_folder("t2", None)
    assert sess.tracks["t2"].bus == "master"
    assert sess.validate().ok

    # Removing track cascades to folder children, link_groups, spatial placements
    sess.remove_track("t1_new")
    assert "t1_new" not in sess.folders["f_sum"].children
    assert "t1_new" not in sess.link_groups["lg"].members
    assert "t1_new" not in sess._spatial_placements
    assert sess.validate().ok

    # Removing folder with remove_bus=True cleans up the bus and link_groups
    sess.add_track("t3", audio=AudioBuffer.silence(sess.total_samples))
    sess.assign_to_folder("t3", "f_sum")
    sess.remove_folder("f_sum", remove_bus=True)
    assert "f_sum_bus" not in sess.buses
    assert "f_sum_bus" not in sess.link_groups["lg"].members
    assert sess.tracks["t3"].bus == "master"
    assert sess.validate().ok


# ---------------------------------------------------------------------------
# Slice 3: Control Room & PDC inspection + DAWproject sync
# ---------------------------------------------------------------------------


def test_control_room_and_pdc_dawproject_and_inspect(tmp_path: Path) -> None:
    sess = Session(bpm=120.0, bars=1.0, delay_compensation=False)
    sess.add_track("t1", audio=AudioBuffer.silence(sess.total_samples))
    sess.set_control_room(
        ControlRoomConfig(
            codec_preview="mp3",
            codec_bitrate="192k",
            codec_artifacts_only=True,
            loudness_target="spotify",
            loudness_allow_boost=True,
            spatial_folddown="binaural",
        )
    )

    info = sess.inspect()
    assert info["delay_compensation"] is False
    cr_info = info["control_room"]
    assert cr_info["codec_preview"] == "mp3"
    assert cr_info["codec_bitrate"] == "192k"
    assert cr_info["codec_artifacts_only"] is True
    assert cr_info["loudness_target"] == "spotify"
    assert cr_info["loudness_allow_boost"] is True
    assert cr_info["spatial_folddown"] == "binaural"

    txt = sess.inspect_text()
    assert (
        "delay_compensation=False" in txt or "PDC" in txt or "delay_compensation" in txt
    )
    assert "mp3" in txt

    # DAWproject sidecar round-trip
    dp_path = tmp_path / "cr.dawproject"
    export_dawproject(sess, dp_path, include_vibewhl_sidecar=True)
    loaded, _ = import_dawproject(dp_path)
    lcr = loaded.control_room
    assert lcr.codec_preview == "mp3"
    assert lcr.codec_bitrate == "192k"
    assert lcr.codec_artifacts_only is True
    assert lcr.loudness_target is not None
    assert lcr.loudness_target.name == "spotify"
    assert lcr.loudness_allow_boost is True
    assert lcr.spatial_folddown == "binaural"

    # Plain export reports dropped non-default Control Room fields
    rep = export_dawproject(
        sess, tmp_path / "cr_plain.dawproject", include_vibewhl_sidecar=False
    )
    assert any("control_room" in d.item for d in rep.dropped)


# ---------------------------------------------------------------------------
# Slice 4: Comping API hardening
# ---------------------------------------------------------------------------


def test_comping_api_hardening_and_serialization() -> None:
    # PhaseLockedCompGroup rejects str/bytes track_names
    with pytest.raises(TypeValidationError):
        PhaseLockedCompGroup(name="drums", track_names="kick")  # type: ignore[arg-type]

    grp = PhaseLockedCompGroup(name="drums", track_names=["kick", "snare"])
    grp.add_comp_region(0.0, 2.0, take_index=0, mute=True)
    grp.add_region(2.0, 4.0, take_index=1, gain_db=-1.5, mute=False)
    clip0 = AudioClip(source=AudioBuffer.silence(1000), start_beat=0.0)
    clip1 = AudioClip(source=AudioBuffer.silence(1000), start_beat=0.0)
    lanes = {
        "kick": TakeLane(takes=[clip0, clip1]),
        "snare": TakeLane(takes=[clip0, clip1]),
    }
    assert grp.validate(lanes) == []

    payload = grp.to_dict()
    assert payload["comp_regions"][0]["mute"] is True
    restored = PhaseLockedCompGroup.from_dict(payload)
    assert restored.comp_regions[0].mute is True
    assert restored.comp_regions[1].mute is False

    # Malformed from_dict raises VibewhlError subclass
    with pytest.raises((TypeValidationError, ParameterValidationError)):
        PhaseLockedCompGroup.from_dict({"name": "bad", "track_names": "not_a_list"})
    with pytest.raises((TypeValidationError, ParameterValidationError)):
        PhaseLockedCompGroup.from_dict(
            {"name": "bad", "track_names": ["a"], "comp_regions": "not_a_list"}
        )

    # TakeLane.flatten raises ParameterValidationError on out-of-range audio take
    lane = TakeLane(
        takes=[clip0],
        comp_regions=[CompRegion(start_beat=0.0, end_beat=1.0, take_index=5)],
    )
    with pytest.raises(ParameterValidationError):
        lane.flatten()


# ---------------------------------------------------------------------------
# Slice 5: OTIO interchange & CLI
# ---------------------------------------------------------------------------


def test_otio_roundtrip_title_audio_trim_meter_and_cli(tmp_path: Path) -> None:
    sess = Session(bpm=120.0, bars=2.0, beats_per_bar=3, title="WaltzProject")
    n = sess.total_samples
    sess.add_track("direct", audio=_impulse_buffer(n, 500, amp=0.4))
    clip_wav = tmp_path / "clip.wav"
    clip_wav.write_bytes(_wav_bytes(SAMPLE_RATE, sample_rate=SAMPLE_RATE))
    sess.add_track(
        "trimmed",
        clips=[
            AudioClip(
                source=clip_wav,
                start_beat=1.0,
                trim_start_sec=0.1,
                trim_end_sec=0.6,
            )
        ],
        fx=FXChain().gain(-3.0),
    )

    otio_path = tmp_path / "waltz.otio"
    rep_exp = export_otio(sess, otio_path)
    assert any("fx" in d.item for d in rep_exp.dropped)

    loaded, _rep_imp = import_otio(otio_path)
    assert loaded.title == "WaltzProject"
    assert loaded.beats_per_bar == 3
    assert loaded.bars == pytest.approx(2.0, abs=0.05)
    assert "direct" in loaded.tracks
    assert (
        loaded.tracks["direct"].audio is not None
        or len(loaded.tracks["direct"].clips) == 1
    )
    tr_clip = loaded.tracks["trimmed"].clips[0]
    assert tr_clip.trim_start_sec == pytest.approx(0.1, abs=1e-3)
    assert tr_clip.trim_end_sec == pytest.approx(0.6, abs=1e-3)

    # CLI export-otio --dry-run validates fps
    runner = CliRunner()
    res_bad = runner.invoke(cli_app, ["export-otio", "--fps", "0", "--dry-run"])
    assert res_bad.exit_code != 0

    # CLI import-otio --json reports title, beats_per_bar, lossless
    res_ok = runner.invoke(cli_app, ["--json", "import-otio", str(otio_path)])
    assert res_ok.exit_code == 0, res_ok.output
    out_json = json.loads(res_ok.output)
    assert out_json["title"] == "WaltzProject"
    assert out_json["beats_per_bar"] == 3
    assert "lossless" in out_json


# ---------------------------------------------------------------------------
# Slice 6: Multisample & DecentSampler interchange
# ---------------------------------------------------------------------------


def test_multisample_deterministic_resample_and_dspreset_guards(tmp_path: Path) -> None:
    zone = SampleZone(
        source=AudioBuffer(np.zeros((2, 4410), dtype=np.float32)),
        root_note=60,
        lokey=48,
        hikey=72,
        loop=True,
        loop_start=100,
        loop_end=2000,
    )
    p1 = tmp_path / "a.multisample"
    p2 = tmp_path / "b.multisample"
    write_multisample_zones([zone], p1, name="TestPatch")
    write_multisample_zones([zone], p2, name="TestPatch")
    assert p1.read_bytes() == p2.read_bytes()

    # Resampled WAV loop point rescaling (half SAMPLE_RATE -> SAMPLE_RATE doubles loop points)
    ms_half = tmp_path / "half_sr.multisample"
    wav_half = _wav_bytes(2400, sample_rate=SAMPLE_RATE // 2)
    xml_doc = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<multisample name="HalfSR"><group name="G">'
        '<sample file="s.wav" sample-start="0" sample-stop="2400">'
        '<key root="60" low="0" high="127"/>'
        '<loop mode="loop" start="100" stop="1000"/>'
        "</sample></group></multisample>"
    )
    with zipfile.ZipFile(ms_half, "w") as zf:
        zf.writestr("multisample.xml", xml_doc)
        zf.writestr("s.wav", wav_half)
    zones_res, _ = read_multisample_zones(ms_half)
    assert len(zones_res) == 1
    assert zones_res[0].loop_start == 200
    assert zones_res[0].loop_end == 2000

    # Corrupt WAV raises ParameterValidationError
    ms_bad = tmp_path / "corrupt.multisample"
    with zipfile.ZipFile(ms_bad, "w") as zf:
        zf.writestr("multisample.xml", xml_doc)
        zf.writestr("s.wav", b"NOT_A_WAV_FILE")
    with pytest.raises(ParameterValidationError):
        read_multisample_zones(ms_bad)

    # DecentSampler .dspreset reports dropped <effects>/<modulators>
    ds_dir = tmp_path / "ds"
    ds_dir.mkdir()
    (ds_dir / "tone.wav").write_bytes(_wav_bytes(1000, sample_rate=SAMPLE_RATE))
    ds_path = ds_dir / "patch.dspreset"
    ds_path.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>'
        "<DecentSampler>"
        '<groups><group><sample path="tone.wav" rootNote="60" loNote="0" hiNote="127"/></group></groups>'
        '<effects><effect type="reverb"/></effects>'
        "<modulators><lfo/></modulators>"
        "</DecentSampler>",
        encoding="utf-8",
    )
    ds_zones, rep = read_dspreset_zones(ds_path)
    assert len(ds_zones) == 1
    dropped_items = {d.item for d in rep.dropped}
    assert any("effects" in f for f in dropped_items)
    assert any("modulators" in f for f in dropped_items)


# ---------------------------------------------------------------------------
# Slice 7: Freeze & bounce PDC alignment + cache invalidation
# ---------------------------------------------------------------------------


def test_freeze_pre_fader_pdc_alignment_and_fingerprint(tmp_path: Path) -> None:
    sess = Session(bpm=120.0, bars=1.0, delay_compensation=True)
    n = sess.total_samples
    imp_idx = 2000
    imp = _impulse_buffer(n, imp_idx, amp=0.5)
    sess.add_track("wet", audio=imp, fx=_latent_fx(256))

    fp_on = track_freeze_fingerprint(sess, sess.tracks["wet"], mode="pre_fader")
    sess.delay_compensation = False
    fp_off = track_freeze_fingerprint(sess, sess.tracks["wet"], mode="pre_fader")
    assert fp_on != fp_off
    sess.delay_compensation = True

    live = sess.render(tmp_path / "live", bypass_mastering=True)
    sess.freeze_track("wet", mode="pre_fader")
    frozen = sess.render(tmp_path / "frozen", bypass_mastering=True)
    np.testing.assert_allclose(frozen.mix.data, live.mix.data, atol=1e-5)

    bounced = sess.bounce_track("wet", mode="pre_fader")
    assert bounced.audio is not None
    assert int(np.argmax(np.abs(bounced.audio.data[0]))) == imp_idx


# ---------------------------------------------------------------------------
# Slice 8: Forward PDC (post-FX automation, VCA, multi-stage FX, MasterPipeline)
# ---------------------------------------------------------------------------


def test_pdc_post_fx_automation_vca_multistage_fx_and_master_pipeline(
    tmp_path: Path,
) -> None:
    # 1. Post-FX track volume automation + VCA automation aligned with latent FX
    sess = Session(bpm=120.0, bars=1.0, delay_compensation=True)
    n = sess.total_samples
    imp_idx = 2000
    imp_beat = sess.timeline.samples_to_beats(imp_idx)
    # Mute automation turns mute ON right after the impulse; without PDC shifting
    # the post-FX mute curve, the 512-sample-delayed impulse would be muted!
    mute_lane = AutomationLane(
        [
            AutomationPoint(0.0, 0.0),
            AutomationPoint(imp_beat + 0.002, 0.0),
            AutomationPoint(imp_beat + 0.003, 1.0),
        ]
    )
    sess.add_track(
        "wet",
        audio=_impulse_buffer(n, imp_idx, amp=0.5),
        fx=_latent_fx(512),
        mute_automation=mute_lane,
    )
    res = sess.render(tmp_path / "auto_pdc", bypass_mastering=True)
    assert np.isclose(res.mix.data[0, imp_idx], 0.5, atol=1e-4)

    # 2. Multi-stage FXChain shifts downstream stage modulation curves by upstream latency
    chain = (
        FXChain().add_stage(_delay_stage(128), name="s1", latency_samples=128).gain(0.0)
    )
    # Impulse at sample 400; s1 delays it to 528. Gain curve drops to -60 dB at
    # sample 450..1024; shifted by +128 -> drops at 578..1024, so impulse at 528 stays at 0 dB!
    gain_curve = np.zeros(1024, dtype=np.float32)
    gain_curve[450:] = -60.0
    out_chain = chain.process(
        _impulse_buffer(1024, 400, amp=0.5),
        param_curves={1: {"db": gain_curve}},
    )
    assert np.isclose(out_chain.data[0, 528], 0.5, atol=1e-2)

    # 3. MasterPipeline.process_with_true_peak compensates post_master_fx latency
    mp = MasterPipeline(post_master_fx=_latent_fx(64))
    imp_buf = _impulse_buffer(2048, 500, amp=0.25)
    out_buf, _ = mp.process_with_true_peak(imp_buf)
    assert int(np.argmax(np.abs(out_buf.data[0]))) == 500


# ---------------------------------------------------------------------------
# Slice 9: Cue mixes & listen bus via core mix graph
# ---------------------------------------------------------------------------


def test_cue_and_listen_use_session_bars_pdc_vca_and_automation() -> None:
    sess = Session(bpm=120.0, bars=2.0, delay_compensation=True)
    n = sess.total_samples
    imp_idx = 2000
    sess.add_track(
        "lead",
        audio=_impulse_buffer(n, imp_idx, amp=0.5),
        fx=_latent_fx(256),
        fader_db=-6.0,
    )
    sess.add_vca_group("vca1", members=["lead"], fader_db=-6.0)
    sess.add_cue_mix("phones", sends={"lead": SendRoute(tap="post_fader")})

    # Default duration matches session.bars (2 bars = 8 beats), NOT hardcoded 4 beats
    cue_buf = sess.render_cue("phones")
    assert cue_buf.num_samples == n
    # PDC-aligned impulse at imp_idx, with both fader (-6 dB) and VCA (-6 dB) = -12 dB
    expected_amp = 0.5 * (10.0 ** (-12.0 / 20.0))
    assert int(np.argmax(np.abs(cue_buf.data[0]))) == imp_idx
    assert np.isclose(cue_buf.data[0, imp_idx], expected_amp, atol=1e-3)

    # Listen AFL matches cue post_fader; PFL bypasses fader/VCA
    afl_buf = sess.listen("lead", mode="afl", apply_control_room=False)
    assert afl_buf.num_samples == n
    assert np.isclose(afl_buf.data[0, imp_idx], expected_amp, atol=1e-3)

    pfl_buf = sess.listen("lead", mode="pfl", apply_control_room=False)
    assert pfl_buf.num_samples == n
    assert int(np.argmax(np.abs(pfl_buf.data[0]))) == imp_idx
    assert np.isclose(pfl_buf.data[0, imp_idx], 0.5, atol=1e-3)
