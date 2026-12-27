"""Wave 7 Competitor Parity regression tests (10 net-new tasks + 2 Wave-6 verifications)."""

from __future__ import annotations

import csv
import io
import json
import struct
import zipfile
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from vibewhl.assembly import (
    ControlRoomConfig,
    Session,
    SpatialScene,
    export_dawproject,
    export_otio,
    import_dawproject,
    import_otio,
)
from vibewhl.cli import app
from vibewhl.core import (
    DELIVERY_PRESETS,
    SAMPLE_RATE,
    TIMELINE_CUE_FORMATS,
    ArticulationMap,
    ArticulationRule,
    AudioBuffer,
    CodecRoundtripReport,
    ComplianceReport,
    ComplianceRule,
    CompRegion,
    MultichannelBuffer,
    NullTestReport,
    PhaseLockedCompGroup,
    Playlist,
    TakeLane,
    Timeline,
    TimelineCue,
    analyze_audio,
    deconvolve_sine_sweep,
    format_cues_otio,
    gcc_phat_align,
    generate_log_sine_sweep,
    null_test,
    parse_cues_otio,
    render_loudness_svg,
    render_spectrogram_png,
    render_spectrum_svg,
    render_waveform_png,
    render_waveform_svg,
    roundtrip_lossy_codec,
    validate_delivery,
)
from vibewhl.core._wav_chunks import read_adm_chunks
from vibewhl.core.errors import AssetNotFoundError, ParameterValidationError
from vibewhl.core.playlist import AudioClip
from vibewhl.fx import phase_align, phase_rotation, spectral_repair
from vibewhl.instruments import (
    AutoSampleConfig,
    MultiZoneSampler,
    SampleZone,
    SubtractiveSynth,
    auto_sample,
    export_dspreset,
    export_multisample,
    import_dspreset,
    import_multisample,
)

runner = CliRunner()


def _sine_buf(
    freq_hz: float = 440.0,
    duration_s: float = 0.5,
    amp: float = 0.5,
    phase: float = 0.0,
) -> AudioBuffer:
    n = max(1, round(duration_s * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    s = (amp * np.sin(2.0 * np.pi * freq_hz * t + phase)).astype(np.float32)
    return AudioBuffer(np.vstack([s, s]))


# ---------------------------------------------------------------------------
# 1. Pure-core null_test() + Session.null_test() + vibewhl diff CLI (066e7c38)
# ---------------------------------------------------------------------------


def test_null_test_identical_aligned_gain_matched_and_cli(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    n = int(0.5 * SAMPLE_RATE)
    noise = (0.25 * rng.standard_normal((2, n))).astype(np.float32)
    buf_a = AudioBuffer(noise)

    # Identical buffers null completely
    rep_id = null_test(buf_a, buf_a)
    assert isinstance(rep_id, NullTestReport)
    assert rep_id.rms_db < -100.0
    assert rep_id.peak_db < -100.0
    assert rep_id.bit_exact is True

    # Delayed + polarity-inverted buffer with align=True
    delay = 37
    delayed = np.zeros_like(noise)
    delayed[:, delay:] = -noise[:, :-delay]
    buf_b = AudioBuffer(delayed)

    aligned_b, est_delay, inverted = gcc_phat_align(
        buf_a, buf_b, max_shift_ms=5.0, polarity_check=True, sub_sample=False
    )
    assert abs(est_delay + delay) <= 1.0 or abs(est_delay - delay) <= 1.0
    assert inverted is True
    assert aligned_b.num_samples == buf_b.num_samples

    # fx.modular.phase_align delegates cleanly to Layer 1 helper
    fx_aligned = phase_align(
        buf_b, reference=buf_a, max_shift_ms=5.0, polarity_check=True
    )
    assert fx_aligned.num_samples == buf_b.num_samples

    res_wav = tmp_path / "residual.wav"
    rep_aligned = null_test(
        buf_a,
        buf_b,
        align=True,
        max_shift_ms=5.0,
        polarity_check=True,
        sub_sample=False,
        residual_out=res_wav,
    )
    assert rep_aligned.polarity_inverted is True
    assert rep_aligned.rms_db < -20.0
    assert res_wav.is_file()

    # Gain-matched null test (RMS and LUFS)
    scaled = buf_a.apply_gain_db(-6.0)
    rep_rms = null_test(buf_a, scaled, gain_match="rms")
    assert rep_rms.rms_db < -60.0
    rep_lufs = null_test(buf_a, scaled, gain_match="lufs")
    assert rep_lufs.rms_db < -30.0

    # Session.null_test()
    sess = Session(bpm=120.0, bars=1)
    tone_buf = _sine_buf(440.0, 2.0, 0.3)
    sess.add_track("tone", audio=tone_buf)
    s_rep = sess.null_test(mix=tone_buf, reference=tone_buf)
    assert s_rep.rms_db < -100.0

    # vibewhl diff CLI
    wav_a = tmp_path / "a.wav"
    wav_b = tmp_path / "b.wav"
    buf_a.save_wav(wav_a)
    buf_a.save_wav(wav_b)
    cli_res = tmp_path / "cli_res.wav"

    dry = runner.invoke(
        app,
        [
            "diff",
            str(wav_a),
            str(wav_b),
            "--residual-out",
            str(cli_res),
            "--dry-run",
            "--json",
            "--compact",
        ],
    )
    assert dry.exit_code == 0, dry.output
    assert not cli_res.exists()

    ok = runner.invoke(
        app,
        [
            "diff",
            str(wav_a),
            str(wav_b),
            "--residual-out",
            str(cli_res),
            "--max-rms-db",
            "-80",
            "--max-peak-db",
            "-80",
            "--json",
            "--compact",
        ],
    )
    assert ok.exit_code == 0, ok.output
    assert cli_res.is_file()
    parsed = json.loads(ok.output)
    assert parsed["passed"] is True

    # Threshold failure exits non-zero
    wav_loud = tmp_path / "loud.wav"
    _sine_buf(880.0, 0.5, 0.5).save_wav(wav_loud)
    fail = runner.invoke(
        app,
        ["diff", str(wav_a), str(wav_loud), "--max-rms-db", "-90", "--json"],
    )
    assert fail.exit_code != 0


# ---------------------------------------------------------------------------
# 2. Silence splitting & flat trim/split/concat/normalize CLI (24d2109f)
# ---------------------------------------------------------------------------


def test_split_on_silence_and_flat_editing_cli(tmp_path: Path) -> None:
    tone = _sine_buf(440.0, 0.15, 0.5)
    gap = AudioBuffer.silence(int(0.35 * SAMPLE_RATE))
    combined = AudioBuffer(
        np.concatenate(
            [gap.data, tone.data, gap.data, tone.data, gap.data, tone.data, gap.data],
            axis=1,
        )
    )
    clips = combined.split_on_silence(
        threshold_db=-50.0, min_silence_ms=200.0, min_clip_ms=50.0, keep_silence_ms=10.0
    )
    assert len(clips) == 3
    assert all(c.num_samples > int(0.10 * SAMPLE_RATE) for c in clips)

    # All-silence returns empty list
    assert AudioBuffer.silence(int(0.5 * SAMPLE_RATE)).split_on_silence() == []

    # CLI flat commands: trim, split, concat, normalize
    src_wav = tmp_path / "src.wav"
    combined.save_wav(src_wav)

    trimmed = tmp_path / "trimmed.wav"
    r_trim_dry = runner.invoke(
        app, ["trim", str(src_wav), str(trimmed), "--dry-run", "--json", "--compact"]
    )
    assert r_trim_dry.exit_code == 0, r_trim_dry.output
    assert not trimmed.exists()

    r_trim = runner.invoke(
        app, ["trim", str(src_wav), str(trimmed), "--json", "--compact"]
    )
    assert r_trim.exit_code == 0, r_trim.output
    assert trimmed.is_file()
    assert AudioBuffer.load_wav(trimmed).num_samples < combined.num_samples

    # Overwrite guard rejects without --force, succeeds with -f
    r_no_force = runner.invoke(app, ["trim", str(src_wav), str(trimmed)])
    assert r_no_force.exit_code != 0
    r_force = runner.invoke(app, ["trim", str(src_wav), str(trimmed), "-f"])
    assert r_force.exit_code == 0, r_force.output

    # split CLI
    split_dir = tmp_path / "splits"
    r_split = runner.invoke(
        app,
        [
            "split",
            str(src_wav),
            str(split_dir),
            "--threshold-db",
            "-50",
            "--min-silence-ms",
            "200",
            "--json",
            "--compact",
        ],
    )
    assert r_split.exit_code == 0, r_split.output
    split_payload = json.loads(r_split.output)
    assert split_payload["clip_count"] == 3
    split_files = sorted(split_dir.glob("*.wav"))
    assert len(split_files) == 3

    # concat CLI
    cat_out = tmp_path / "concat.wav"
    r_cat = runner.invoke(
        app,
        [
            "concat",
            str(split_files[0]),
            str(split_files[1]),
            "-o",
            str(cat_out),
            "--crossfade-ms",
            "5",
            "--json",
            "--compact",
        ],
    )
    assert r_cat.exit_code == 0, r_cat.output
    assert cat_out.is_file()

    # normalize CLI
    norm_out = tmp_path / "norm.wav"
    r_norm = runner.invoke(
        app,
        [
            "normalize",
            str(cat_out),
            str(norm_out),
            "--mode",
            "peak",
            "--target",
            "-3.0",
            "--json",
            "--compact",
        ],
    )
    assert r_norm.exit_code == 0, r_norm.output
    assert norm_out.is_file()


# ---------------------------------------------------------------------------
# 3. Pure-Python .otio timeline interchange (4ed267a2)
# ---------------------------------------------------------------------------


def test_otio_cues_session_roundtrip_security_and_cli(tmp_path: Path) -> None:
    assert "otio" in TIMELINE_CUE_FORMATS

    cues = [
        TimelineCue(start_seconds=0.0, label="Intro", kind="marker"),
        TimelineCue(
            start_seconds=2.0, end_seconds=6.0, label="Verse 1", kind="section"
        ),
    ]
    otio_txt = format_cues_otio(cues, fps=24.0)
    parsed_cues, cue_rep = parse_cues_otio(otio_txt, fps=24.0)
    assert len(parsed_cues) == 2
    assert parsed_cues[0].label == "Intro"
    assert parsed_cues[1].label == "Verse 1"
    assert parsed_cues[1].end_seconds == pytest.approx(6.0, abs=0.05)
    assert cue_rep.converted

    # Full Session export_otio / import_otio round-trip
    wav_path = tmp_path / "clip.wav"
    _sine_buf(330.0, 0.5, 0.4).save_wav(wav_path)
    sess = Session(bpm=120.0, bars=4)
    sess.add_track("lead", clips=[AudioClip(source=wav_path, start_beat=0.0)])
    sess.playlist.markers.add(0.0, "Start")
    sess.playlist.sections.add_section("A", 0.0, 8.0)

    otio_file = tmp_path / "proj.otio"
    exp_rep = export_otio(sess, otio_file, fps=24.0)
    assert otio_file.is_file()
    assert exp_rep.format == "otio"

    imp_sess, imp_rep = import_otio(otio_file, base_dir=tmp_path)
    assert "lead" in imp_sess.tracks
    assert len(imp_sess.playlist.markers.markers) >= 1
    assert len(imp_sess.playlist.sections.sections) >= 1
    assert imp_rep.format == "otio"

    # Security: path traversal rejected when allow_external_paths=False
    bad_otio = tmp_path / "bad.otio"
    bad_doc = json.loads(otio_file.read_text(encoding="utf-8"))
    bad_doc["tracks"]["children"][0]["children"][0]["media_reference"]["target_url"] = (
        "../../etc/passwd"
    )
    bad_otio.write_text(json.dumps(bad_doc), encoding="utf-8")
    with pytest.raises(ParameterValidationError):
        import_otio(bad_otio, base_dir=tmp_path, allow_external_paths=False)

    # Security: excessive JSON nesting depth rejected
    deep_otio = tmp_path / "deep.otio"
    deep_otio.write_text("[" * 80 + "]" * 80, encoding="utf-8")
    with pytest.raises(ParameterValidationError):
        import_otio(deep_otio, max_depth=32)

    # CLI import-otio and export-otio (--dry-run)
    r_imp = runner.invoke(app, ["import-otio", str(otio_file), "--json", "--compact"])
    assert r_imp.exit_code == 0, r_imp.output
    imp_json = json.loads(r_imp.output)
    assert "lead" in imp_json["tracks"]


# ---------------------------------------------------------------------------
# 4. Bitwig .multisample & DecentSampler .dspreset I/O (60a09574)
# ---------------------------------------------------------------------------


def test_multisample_dspreset_roundtrip_security_and_autosample(tmp_path: Path) -> None:
    buf_c4 = _sine_buf(261.63, 0.15, 0.5)
    buf_c5 = _sine_buf(523.25, 0.15, 0.5)
    sampler = MultiZoneSampler(
        zones=[
            SampleZone(
                source=buf_c4,
                lokey=48,
                hikey=65,
                root_note=60,
                lovel=1,
                hivel=127,
                loop=True,
                loop_start=100,
                loop_end=2000,
                tune_cents=5.0,
            ),
            SampleZone(
                source=buf_c5,
                lokey=66,
                hikey=84,
                root_note=72,
                lovel=1,
                hivel=127,
            ),
        ]
    )

    # .multisample round-trip (method & module functions)
    ms_path = tmp_path / "test.multisample"
    rep_ms_exp = sampler.to_multisample(ms_path, name="TestMS")
    assert ms_path.is_file()
    assert len(rep_ms_exp.converted) == 2

    loaded_ms, rep_ms_imp = import_multisample(ms_path)
    assert len(loaded_ms.zones) == 2
    assert loaded_ms.zones[0].root_note == 60
    assert loaded_ms.zones[0].loop is True
    assert loaded_ms.zones[1].root_note == 72
    assert len(rep_ms_imp.converted) == 2

    loaded_ms_cls = MultiZoneSampler.from_multisample(ms_path)
    assert isinstance(loaded_ms_cls, MultiZoneSampler)
    assert len(loaded_ms_cls.zones) == 2

    # .dspreset round-trip (method & module functions)
    ds_path = tmp_path / "test.dspreset"
    rep_ds_exp = export_dspreset(sampler, ds_path, samples_dir="Samples")
    assert ds_path.is_file()
    assert len(rep_ds_exp.converted) == 2

    loaded_ds, rep_ds_imp = import_dspreset(ds_path)
    assert len(loaded_ds.zones) == 2
    assert loaded_ds.zones[0].root_note == 60
    assert loaded_ds.zones[0].loop is True
    assert len(rep_ds_imp.converted) == 2

    # Security: XXE DOCTYPE rejected in .dspreset
    xxe_ds = tmp_path / "xxe.dspreset"
    xxe_ds.write_text(
        '<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><DecentSampler/>',
        encoding="utf-8",
    )
    with pytest.raises(ParameterValidationError):
        import_dspreset(xxe_ds)

    # Security: ZIP traversal rejected in .multisample
    bad_zip = tmp_path / "bad.multisample"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("multisample.xml", b"<multisample/>")
        zf.writestr("../escape.wav", b"RIFF")
    with pytest.raises(ParameterValidationError):
        import_multisample(bad_zip)

    # Security: escaping path in .dspreset rejected
    esc_ds = tmp_path / "esc.dspreset"
    esc_ds.write_text(
        '<?xml version="1.0"?><DecentSampler><groups><group>'
        '<sample path="../../escape.wav" rootNote="60"/>'
        "</group></groups></DecentSampler>",
        encoding="utf-8",
    )
    with pytest.raises(ParameterValidationError):
        import_dspreset(esc_ds, allow_external_paths=False)

    # auto_sample with export_formats=("sfz", "multisample", "dspreset")
    auto_dir = tmp_path / "autosampled"
    cfg = AutoSampleConfig(
        low_note=60,
        high_note=60,
        note_step=12,
        velocity_layers=(100,),
        note_duration_s=0.15,
        tail_s=0.05,
        bpm=120.0,
    )
    res = auto_sample(
        SubtractiveSynth(),
        auto_dir,
        cfg,
        export_formats=("sfz", "multisample", "dspreset"),
    )
    assert res.sfz_path.is_file()
    assert "multisample" in res.extra_paths and res.extra_paths["multisample"].is_file()
    assert "dspreset" in res.extra_paths and res.extra_paths["dspreset"].is_file()

    # Keep export_multisample imported & tested
    ms_path2 = tmp_path / "direct.multisample"
    export_multisample(sampler, ms_path2)
    assert ms_path2.is_file()


# ---------------------------------------------------------------------------
# 5. Zero-dependency plotting & vibewhl plot / analyze --plot-* (77081bd1)
# ---------------------------------------------------------------------------


def test_plotting_png_svg_and_cli(tmp_path: Path) -> None:
    buf = _sine_buf(440.0, 0.5, 0.5)

    spec_path = render_spectrogram_png(buf, tmp_path / "s.png", width=160, height=80)
    spec_png = spec_path.read_bytes()
    assert spec_png.startswith(b"\x89PNG\r\n\x1a\n")
    w, h = struct.unpack(">II", spec_png[16:24])
    assert (w, h) == (160, 80)

    wf_path = render_waveform_png(buf, tmp_path / "w.png", width=200, height=64)
    wf_png = wf_path.read_bytes()
    assert wf_png.startswith(b"\x89PNG\r\n\x1a\n")
    w2, h2 = struct.unpack(">II", wf_png[16:24])
    assert (w2, h2) == (200, 64)

    wf_svg = render_waveform_svg(buf, width=200, height=64)
    assert "<svg" in wf_svg and "</svg>" in wf_svg

    loud_svg = render_loudness_svg(buf, width=200, height=80)
    assert "<svg" in loud_svg and "</svg>" in loud_svg

    spec_svg = render_spectrum_svg(buf, width=200, height=80)
    assert "<svg" in spec_svg and "</svg>" in spec_svg

    # CLI plot & analyze --plot-*
    wav_in = tmp_path / "tone.wav"
    buf.save_wav(wav_in)
    out_png = tmp_path / "spec.png"

    r_dry = runner.invoke(
        app,
        [
            "plot",
            str(wav_in),
            str(out_png),
            "--kind",
            "spectrogram",
            "--dry-run",
            "--json",
        ],
    )
    assert r_dry.exit_code == 0, r_dry.output
    assert not out_png.exists()

    r_plot = runner.invoke(
        app,
        [
            "plot",
            str(wav_in),
            str(out_png),
            "--kind",
            "spectrogram",
            "--width",
            "128",
            "--height",
            "64",
            "--db-range",
            "80",
            "--json",
        ],
    )
    assert r_plot.exit_code == 0, r_plot.output
    assert out_png.is_file() and out_png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    a_spec = tmp_path / "a_spec.png"
    a_wf = tmp_path / "a_wf.svg"
    a_loud = tmp_path / "a_loud.svg"
    r_an = runner.invoke(
        app,
        [
            "analyze",
            str(wav_in),
            "--plot-spectrogram",
            str(a_spec),
            "--plot-waveform",
            str(a_wf),
            "--plot-loudness",
            str(a_loud),
            "--json",
        ],
    )
    assert r_an.exit_code == 0, r_an.output
    assert a_spec.is_file() and a_wf.is_file() and a_loud.is_file()


# ---------------------------------------------------------------------------
# 6. Farina log-sine-sweep IR capture & vibewhl ir-capture CLI (849ef60f)
# ---------------------------------------------------------------------------


def test_ir_capture_sweep_deconvolve_true_stereo_and_cli(tmp_path: Path) -> None:
    sweep = generate_log_sine_sweep(
        duration_s=1.0, f_start=40.0, f_end=16000.0, silence_tail_s=0.25
    )
    assert sweep.num_samples == round(1.25 * SAMPLE_RATE)

    # Convolve with simple 1-tap + delayed reflection IR
    ir_len = int(0.1 * SAMPLE_RATE)
    delay_samp = 240
    rec = sweep.data.copy()
    rec[:, delay_samp:] += 0.4 * sweep.data[:, :-delay_samp]
    recorded = AudioBuffer(rec)

    deconv = deconvolve_sine_sweep(
        recorded,
        duration_s=1.0,
        f_start=40.0,
        f_end=16000.0,
        ir_duration_s=0.1,
        align_onset=True,
        normalize="peak",
        target_peak_db=-1.0,
    )
    assert isinstance(deconv, AudioBuffer)
    assert deconv.num_samples == ir_len
    peak_idx = int(np.argmax(np.abs(deconv.data[0])))
    assert peak_idx < 32  # onset aligned near sample 0

    # True-stereo 4-ch [LL, LR, RL, RR] packing
    mc_ir = deconvolve_sine_sweep(
        recorded,
        recorded_right=recorded,
        duration_s=1.0,
        f_start=40.0,
        f_end=16000.0,
        ir_duration_s=0.05,
    )
    assert isinstance(mc_ir, MultichannelBuffer)
    assert mc_ir.num_channels == 4

    # CLI ir-capture sweep + deconvolve
    sweep_wav = tmp_path / "sweep.wav"
    rec_wav = tmp_path / "rec.wav"
    ir_wav = tmp_path / "ir.wav"
    recorded.save_wav(rec_wav)

    r_sw = runner.invoke(
        app,
        ["ir-capture", "sweep", "-o", str(sweep_wav), "--duration", "1.0", "--json"],
    )
    assert r_sw.exit_code == 0, r_sw.output
    assert sweep_wav.is_file()

    r_dec = runner.invoke(
        app,
        [
            "ir-capture",
            "deconvolve",
            "--recorded",
            str(rec_wav),
            "-o",
            str(ir_wav),
            "--duration",
            "1.0",
            "--f-start",
            "40",
            "--f-end",
            "16000",
            "--ir-duration",
            "0.1",
            "--json",
        ],
    )
    assert r_dec.exit_code == 0, r_dec.output
    assert ir_wav.is_file()


# ---------------------------------------------------------------------------
# 7. 2D STFT spectral_repair & phase_rotation in fx/restoration.py (9a67319e)
# ---------------------------------------------------------------------------


def test_spectral_repair_phase_rotation_and_restore_cli(tmp_path: Path) -> None:
    # Base 200 Hz signal + isolated 2500 Hz burst between 0.2s and 0.4s
    n = int(0.6 * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    base = 0.2 * np.sin(2.0 * np.pi * 200.0 * t)
    burst_env = ((t >= 0.2) & (t <= 0.4)).astype(np.float64)
    burst = 0.5 * np.sin(2.0 * np.pi * 2500.0 * t) * burst_env
    sig = AudioBuffer(np.vstack([base + burst, base + burst]).astype(np.float32))

    # Attenuate mode
    rep_att = spectral_repair(
        sig,
        regions=[(0.2, 0.4, 2300.0, 2700.0)],
        mode="attenuate",
        attenuation_db=36.0,
    )
    # Replace mode
    rep_rpl = spectral_repair(
        sig,
        regions=[(0.2, 0.4, 2300.0, 2700.0)],
        mode="replace",
    )

    # Measure energy in [0.25s, 0.35s] around 2500 Hz
    s0, s1 = int(0.25 * SAMPLE_RATE), int(0.35 * SAMPLE_RATE)

    def _band_power(b: AudioBuffer) -> float:
        spec = np.abs(np.fft.rfft(b.data[0, s0:s1])) ** 2
        freqs = np.fft.rfftfreq(s1 - s0, d=1.0 / SAMPLE_RATE)
        return float(np.sum(spec[(freqs >= 2350.0) & (freqs <= 2650.0)]))

    p_orig = _band_power(sig)
    assert _band_power(rep_att) < 0.05 * p_orig
    assert _band_power(rep_rpl) < 0.10 * p_orig

    # phase_rotation reduces peak on an asymmetric harmonic waveform while preserving RMS
    asym = (
        0.4 * np.cos(2.0 * np.pi * 200.0 * t)
        + 0.3 * np.cos(2.0 * np.pi * 400.0 * t)
        + 0.2 * np.cos(2.0 * np.pi * 600.0 * t)
    ).astype(np.float32)
    asym_buf = AudioBuffer(np.vstack([asym, asym]))
    rot_adapt = phase_rotation(asym_buf, mode="adaptive")
    rot_stat = phase_rotation(asym_buf, mode="static", angle_deg=90.0)

    rms_orig = float(np.sqrt(np.mean(asym_buf.data**2)))
    rms_adapt = float(np.sqrt(np.mean(rot_adapt.data**2)))
    assert abs(rms_adapt - rms_orig) / rms_orig < 0.05
    assert float(np.max(np.abs(rot_adapt.data))) < float(np.max(np.abs(asym_buf.data)))
    assert rot_stat.num_samples == asym_buf.num_samples

    # CLI restore supports spectral-repair & phase-rotation
    in_wav = tmp_path / "asym.wav"
    out_wav = tmp_path / "rot.wav"
    asym_buf.save_wav(in_wav)
    r_pr = runner.invoke(
        app,
        ["restore", str(in_wav), str(out_wav), "--mode", "phase_rotation", "--json"],
    )
    assert r_pr.exit_code == 0, r_pr.output
    assert out_wav.is_file()


# ---------------------------------------------------------------------------
# 8. Cubase .expressionmap & Logic Pro .plist articulation I/O (b2cb5ced)
# ---------------------------------------------------------------------------


def test_articulation_expressionmap_and_logic_plist(tmp_path: Path) -> None:
    amap = ArticulationMap(
        name="Strings",
        rules={
            "sustain": ArticulationRule(
                name="Sustain", keyswitch=24, keyswitch_velocity=100
            ),
            "staccato": ArticulationRule(
                name="Staccato", keyswitch=25, cc={1: 90}, program=3
            ),
        },
    )

    exp_path = tmp_path / "strings.expressionmap"
    amap.to_expressionmap(exp_path)
    assert exp_path.is_file()
    reloaded_exp = ArticulationMap.from_expressionmap(exp_path)
    assert reloaded_exp.name == "Strings"
    assert reloaded_exp.rules["sustain"].keyswitch == 24
    assert reloaded_exp.rules["staccato"].keyswitch == 25
    assert reloaded_exp.rules["staccato"].cc.get(1) == 90
    assert reloaded_exp.rules["staccato"].program == 3

    plist_path = tmp_path / "strings.plist"
    amap.to_logic_plist(plist_path)
    assert plist_path.is_file()
    reloaded_pl = ArticulationMap.from_logic_plist(plist_path)
    assert reloaded_pl.name == "Strings"
    assert reloaded_pl.rules["sustain"].keyswitch == 24
    assert reloaded_pl.rules["staccato"].keyswitch == 25
    assert reloaded_pl.rules["staccato"].cc.get(1) == 90

    # Security: XXE DOCTYPE rejected & missing files raise AssetNotFoundError
    bad_xml = tmp_path / "xxe.expressionmap"
    bad_xml.write_text(
        '<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY x "y">]><InstrumentMap/>',
        encoding="utf-8",
    )
    with pytest.raises(ParameterValidationError):
        ArticulationMap.from_expressionmap(bad_xml)

    with pytest.raises(AssetNotFoundError):
        ArticulationMap.from_expressionmap(tmp_path / "missing.expressionmap")
    with pytest.raises(AssetNotFoundError):
        ArticulationMap.from_logic_plist(tmp_path / "missing.plist")


# ---------------------------------------------------------------------------
# 9. Phase-locked multitrack comp groups (c7390ff7)
# ---------------------------------------------------------------------------


def test_phase_locked_comp_groups_and_dawproject_roundtrip(tmp_path: Path) -> None:
    tl = Timeline(bpm=120.0)
    b1 = _sine_buf(220.0, 2.0, 0.4)
    b2 = _sine_buf(330.0, 2.0, 0.4)

    pl = Playlist()
    pl.add_take_lane(
        "kick",
        TakeLane(
            name="kick_takes",
            takes=[
                AudioClip(source=b1, start_beat=0.0),
                AudioClip(source=b2, start_beat=0.0),
            ],
        ),
    )
    pl.add_take_lane(
        "snare",
        TakeLane(
            name="snare_takes",
            takes=[
                AudioClip(source=b1, start_beat=0.0),
                AudioClip(source=b2, start_beat=0.0),
            ],
        ),
    )

    grp = PhaseLockedCompGroup(
        name="drums",
        track_names=["kick", "snare"],
        comp_regions=[
            CompRegion(start_beat=0.0, end_beat=2.0, take_index=0),
            CompRegion(start_beat=2.0, end_beat=4.0, take_index=1),
        ],
        default_crossfade_ms=10.0,
        phase_locked=True,
        q_reference_track="kick",
    )
    pl.add_comp_group(grp)
    assert pl.get_comp_group("drums") is grp

    issues = grp.validate_take_lanes(pl.take_lanes)
    assert issues == []

    flattened = pl.flatten_comp_group("drums", timeline=tl)
    assert set(flattened.keys()) == {"kick", "snare"}
    assert len(flattened["kick"]) == 2
    assert len(flattened["snare"]) == 2

    # DAWproject sidecar v5 round-trip preserves comp_groups
    sess = Session(bpm=120.0, bars=2)
    sess.add_track("kick", audio=b1)
    sess.add_track("snare", audio=b1)
    sess.playlist.add_comp_group(grp)
    dawp = tmp_path / "comp_groups.dawproject"
    export_dawproject(sess, dawp, include_vibewhl_sidecar=True)
    reloaded_sess, _ = import_dawproject(dawp)
    reloaded_grp = reloaded_sess.playlist.get_comp_group("drums")
    assert reloaded_grp is not None
    assert reloaded_grp.track_names == ["kick", "snare"]
    assert reloaded_grp.q_reference_track == "kick"
    assert len(reloaded_grp.comp_regions) == 2


# ---------------------------------------------------------------------------
# 10. Dialogue-gated LKFS, noise-floor QC, to_loudness_csv, validate_delivery
# ---------------------------------------------------------------------------


def test_dialogue_lkfs_noise_floor_csv_and_validate_delivery(tmp_path: Path) -> None:
    # Build 2s signal: 1.5s speech-band 500 Hz tone at -20 dBFS + 0.5s -75 dBFS floor
    n_tone = int(1.5 * SAMPLE_RATE)
    n_quiet = int(0.5 * SAMPLE_RATE)
    t = np.arange(n_tone, dtype=np.float64) / SAMPLE_RATE
    tone = (0.1 * np.sin(2.0 * np.pi * 500.0 * t)).astype(np.float32)
    rng = np.random.default_rng(7)
    quiet = (1e-4 * rng.standard_normal(n_quiet)).astype(np.float32)
    mono = np.concatenate([tone, quiet])
    buf = AudioBuffer(np.vstack([mono, mono]))

    rep = analyze_audio(buf)
    assert rep.dialogue_gated_lkfs is not None
    assert -40.0 < rep.dialogue_gated_lkfs < -10.0
    assert rep.noise_floor_dbfs is not None
    assert rep.noise_floor_dbfs < -60.0

    # CSV export (string + file)
    csv_path = tmp_path / "loudness.csv"
    csv_text = rep.to_loudness_csv(path=csv_path)
    assert csv_path.is_file()
    rows = list(csv.reader(io.StringIO(csv_text)))
    assert rows[0] == [
        "time_s",
        "short_term_lufs",
        "integrated_lufs",
        "dialogue_gated_lkfs",
        "true_peak_dbtp",
        "lra_lu",
        "noise_floor_dbfs",
    ]
    assert len(rows) >= 2

    # DeliveryPreset netflix & acx + validate_delivery()
    assert "netflix" in DELIVERY_PRESETS
    assert "acx" in DELIVERY_PRESETS

    comp_rep = validate_delivery(
        rep,
        "acx",
        extra_rules=[
            ComplianceRule(
                metric="true_peak_dbtp",
                max_value=-1.0,
                unit="dBTP",
                description="Custom ceiling",
            )
        ],
    )
    assert isinstance(comp_rep, ComplianceReport)
    assert comp_rep.preset.name == "acx"
    assert len(comp_rep.checks) >= 2


# ---------------------------------------------------------------------------
# 11. Wave-6-covered verifications (9ad5b62c lossy codec, acfab634 ADM BWF)
# ---------------------------------------------------------------------------


def test_wave6_covered_lossy_codec_and_adm_bwf(tmp_path: Path) -> None:
    # 9ad5b62c: Lossy codec preview & ControlRoomConfig fields
    buf = _sine_buf(440.0, 0.4, 0.3)
    cr = ControlRoomConfig(
        codec_preview="ogg", codec_bitrate=128, codec_artifacts_only=False
    )
    assert cr.codec_preview == "ogg"
    assert cr.codec_bitrate == 128
    assert cr.codec_artifacts_only is False

    rt_rep = roundtrip_lossy_codec(buf, codec="ogg", bitrate="128k")
    assert isinstance(rt_rep, CodecRoundtripReport)
    assert isinstance(rt_rep.decoded, AudioBuffer)
    assert rt_rep.codec == "ogg"

    # acfab634: ADM BWF spatial export & chunk round-trip
    scene = SpatialScene()
    scene.add_source("lead", buf, azimuth_deg=30.0, elevation_deg=0.0, distance_m=1.5)
    adm_wav = tmp_path / "scene_adm.wav"
    scene.export_adm_bwf(adm_wav)
    assert adm_wav.is_file()
    chunks = read_adm_chunks(adm_wav)
    assert "axml" in chunks and "chna" in chunks
    assert chunks["axml"]["objects"][0]["name"] == "lead"
