"""Tests for Phase 0-2 gap fixes and minor edge cases."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vibewhl import (
    LFO,
    SAMPLE_RATE,
    AudioBuffer,
    AudioClip,
    AutomationLane,
    FXChain,
    ModulationRoute,
    Pattern,
    SendRoute,
    Session,
    instrument_catalog,
)


def _sine_buf(freq_hz: float, duration_sec: float, amp: float = 0.25) -> AudioBuffer:
    n = round(duration_sec * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    wave = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return AudioBuffer(np.vstack([wave, wave]))


def test_catalog_studiobundle_description_matches_adr0006() -> None:
    cat = instrument_catalog()
    desc = cat["StudioBundle"]["description"].lower()
    assert "baked channel fx" not in desc
    assert "dry" in desc


def test_master_fx_modulation_target_resolves_and_modulates(tmp_path: Path) -> None:
    sess = Session(bpm=120.0, bars=1, title="master_mod_test")
    dur = sess.timeline.bars_to_seconds(1)
    sess.add_track("tone", audio=_sine_buf(440.0, dur, amp=0.25))
    sess.master_fx = FXChain().gain(0.0)
    # Modulate master FX gain from -12 dB to 0 dB across the bar
    lane = AutomationLane.from_pairs([(0.0, -12.0), (4.0, 0.0)])
    sess.add_modulation("master.fx:0.gain_db", lane, mode="replace")

    bundle = sess.render(tmp_path / "mod", target_lufs=-14.0)
    # Also test without modulation for comparison
    sess_flat = Session(bpm=120.0, bars=1, title="master_flat_test")
    sess_flat.add_track("tone", audio=_sine_buf(440.0, dur, amp=0.25))
    sess_flat.master_fx = FXChain().gain(0.0)
    bundle_flat = sess_flat.render(tmp_path / "flat", target_lufs=-14.0)

    # With ramp from -12 dB to 0 dB, second half should be louder than first half
    n = bundle.mix.num_samples
    rms_first = float(np.sqrt(np.mean(bundle.mix.data[:, : n // 2] ** 2)))
    rms_second = float(np.sqrt(np.mean(bundle.mix.data[:, n // 2 :] ** 2)))
    assert rms_second > rms_first * 1.4
    assert bundle_flat.mix.num_samples == n


def test_session_inspect_completeness_and_pretty_text() -> None:
    sess = Session(bpm=124.0, bars=2, title="inspect_check")
    lane = AutomationLane.from_pairs([(0.0, -3.0), (4.0, 0.0)])
    sess.add_bus(
        "drums",
        volume_automation=lane,
        pan_automation=AutomationLane.from_pairs([(0.0, -0.2), (4.0, 0.2)]),
        width_automation=AutomationLane.from_pairs([(0.0, 0.8), (4.0, 1.2)]),
        modulations=[ModulationRoute(target="gain_db", source=LFO("sine", rate_hz=1.0), depth=1.0)],
    )
    sess.add_track(
        "kick",
        audio=_sine_buf(60.0, 0.5),
        bus="drums",
        fader_db=-2.5,
        modulations=[ModulationRoute(target="pan", source=LFO("sine", rate_hz=0.5), depth=0.3)],
    )
    info = sess.inspect()
    assert info["tracks"]["kick"]["fader_db"] == pytest.approx(-2.5)
    assert info["buses"]["drums"]["has_volume_automation"] is True
    assert info["buses"]["drums"]["has_pan_automation"] is True
    assert info["buses"]["drums"]["has_width_automation"] is True
    # Top-level modulations should include track & bus modulations as well as session modulations
    targets = {m["target"] for m in info["modulations"]}
    assert "pan" in targets or "kick.pan" in targets
    assert "gain_db" in targets or "bus:drums.gain_db" in targets
    assert len(info["modulations"]) == 2

    text = sess.inspect_text()
    assert "inspect_check" in text
    assert "kick" in text
    assert "drums" in text
    assert "124" in text


def test_audioclip_warp_markers_preserve_pitch() -> None:
    tone = _sine_buf(440.0, 1.0, amp=0.5)
    clip = AudioClip(
        source=tone,
        start_beat=0.0,
        warp_markers=[(0.0, 0.0), (0.5, 0.75), (1.0, 1.5)],
        fade_in_ms=0.0,
        fade_out_ms=0.0,
        declick=False,
    )
    rendered = clip.render_segment()
    assert abs(rendered.num_samples - round(1.5 * SAMPLE_RATE)) <= 4
    # Measure dominant frequency in the middle of the warped clip
    mid = rendered.data[0, SAMPLE_RATE // 4 : SAMPLE_RATE]
    spec = np.abs(np.fft.rfft(mid * np.hanning(len(mid))))
    freqs = np.fft.rfftfreq(len(mid), d=1.0 / SAMPLE_RATE)
    peak_hz = float(freqs[int(np.argmax(spec))])
    assert abs(peak_hz - 440.0) < 15.0, f"Expected ~440 Hz (pitch-preserved), got {peak_hz:.1f} Hz"


def test_sidechain_only_send_feeds_bus_dynamic_eq(tmp_path: Path) -> None:
    sess = Session(bpm=120.0, bars=1, title="sc_dyneq_test")
    dur = sess.timeline.bars_to_seconds(1)
    n = round(dur * SAMPLE_RATE)
    # Steady 3200 Hz pad at -24 dBFS (below dynamic_eq threshold=-18 dB when self-triggered)
    pad_buf = _sine_buf(3200.0, dur, amp=0.06)
    # Trigger track: silent first half, loud 3200 Hz second half (well above -18 dB)
    trig_data = np.zeros((2, n), dtype=np.float32)
    t_half = np.arange(n - n // 2, dtype=np.float32) / SAMPLE_RATE
    burst = (0.7 * np.sin(2.0 * np.pi * 3200.0 * t_half)).astype(np.float32)
    trig_data[0, n // 2 :] = burst
    trig_data[1, n // 2 :] = burst
    trig_buf = AudioBuffer(trig_data)

    sess.add_bus(
        "pad_bus",
        fx=FXChain().dynamic_eq(
            freq_hz=3200.0,
            q=1.2,
            threshold_db=-18.0,
            max_cut_db=10.0,
            ratio=6.0,
            attack_ms=2.0,
            release_ms=30.0,
        ),
    )
    sess.add_track("pad", audio=pad_buf, bus="pad_bus")
    sess.add_track(
        "vocal_key",
        audio=trig_buf,
        sends={"pad_bus": SendRoute(target="pad_bus", gain_db=0.0, sidechain_only=True)},
    )

    sess.render(tmp_path / "sc_dyneq", target_lufs=-14.0, save_bus_stems=True)
    bus_stem = AudioBuffer.load_wav(tmp_path / "sc_dyneq" / "bus_stems" / "pad_bus.wav")
    # First half: no key -> un-ducked pad; second half: loud key -> dynamic_eq cuts 3200 Hz
    q1 = bus_stem.data[:, n // 8 : n // 2 - n // 8]
    q2 = bus_stem.data[:, n // 2 + n // 8 : n - n // 8]
    rms_first = float(np.sqrt(np.mean(q1**2)))
    rms_second = float(np.sqrt(np.mean(q2**2)))
    assert rms_second < rms_first * 0.75, (
        f"Expected sidechain_only send to trigger dynamic_eq cut: first={rms_first:.4f}, second={rms_second:.4f}"
    )


def test_multitrack_pattern_transforms_and_session_placement(tmp_path: Path) -> None:
    pat = Pattern(name="groove", length_beats=2.0)
    pat.add_note("C2", 0.0, 1.0, track="bass")
    pat.add_note("G4", 0.5, 1.0, track="lead")

    assert pat.is_multitrack is True
    assert pat.track_names == ("bass", "lead")
    assert pat.end_beat == pytest.approx(2.0)

    up = pat.transpose(2)
    assert up.tracks["bass"][0].pitch == pat.tracks["bass"][0].pitch + 2
    assert up.tracks["lead"][0].pitch == pat.tracks["lead"][0].pitch + 2
    # Original unchanged
    assert pat.tracks["bass"][0].pitch == 36

    rep = pat.repeat(2)
    assert len(rep.tracks["bass"]) == 2
    assert rep.tracks["bass"][1].start_beat == pytest.approx(2.0)
    assert len(rep.tracks["lead"]) == 2

    sl = pat.slice(0.0, 1.0)
    assert len(sl.tracks["bass"]) == 1
    assert len(sl.tracks["lead"]) == 1
    assert sl.tracks["lead"][0].duration_beats == pytest.approx(0.5)

    class _SineInst:
        def render(self, notes, timeline, total_beats=None, **_kw) -> AudioBuffer:
            dur = timeline.beats_to_seconds(total_beats or 4.0)
            n = round(dur * SAMPLE_RATE)
            out = np.zeros((2, n), dtype=np.float32)
            for ev in notes:
                s0 = timeline.beats_to_samples(ev.start_beat)
                s1 = min(n, timeline.beats_to_samples(ev.start_beat + ev.duration_beats))
                if s1 > s0:
                    freq = 440.0 * (2.0 ** ((ev.pitch - 69) / 12.0))
                    t = np.arange(s1 - s0, dtype=np.float32) / SAMPLE_RATE
                    w = (0.3 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
                    out[0, s0:s1] += w
                    out[1, s0:s1] += w
            return AudioBuffer(out)

    sess = Session(bpm=120.0, bars=1, title="multitrack_pat")
    sess.add_instrument_track("bass", instrument=_SineInst())
    sess.add_instrument_track("lead", instrument=_SineInst())
    clips = sess.place_pattern(pat, start_beat=0.0)
    assert len(clips) == 2

    bundle = sess.render(tmp_path / "mt_pat", target_lufs=-14.0)
    assert float(np.max(np.abs(bundle.stems["bass"].data))) > 0.05
    assert float(np.max(np.abs(bundle.stems["lead"].data))) > 0.05


def test_openair_ir_name_uses_true_stereo_crossfeed_when_enabled(tmp_path: Path, monkeypatch) -> None:
    import soundfile as sf

    from vibewhl import assets
    from vibewhl.fx.reverb import convolve_reverb

    # Create a deterministic 2-channel OpenAIR-like stereo IR locally (no network)
    ir_len = SAMPLE_RATE // 4
    t = np.arange(ir_len, dtype=np.float32) / SAMPLE_RATE
    env = np.exp(-t * 14.0).astype(np.float32)
    rng = np.random.default_rng(7)
    ir_stereo = np.stack(
        [
            rng.standard_normal(ir_len).astype(np.float32) * env,
            rng.standard_normal(ir_len).astype(np.float32) * env,
        ],
        axis=1,
    )
    fake_ir = tmp_path / "minster1_000_ortf_48k.wav"
    sf.write(fake_ir, ir_stereo, SAMPLE_RATE)
    monkeypatch.setattr(assets, "ensure_ir", lambda name, **_kw: fake_ir)

    n = SAMPLE_RATE // 2
    left_only = AudioBuffer(
        np.vstack([_sine_buf(440.0, 0.5, amp=0.4).data[0], np.zeros(n, dtype=np.float32)])
    )
    out_ts = convolve_reverb(
        left_only,
        ir_name="openair-york-minster",
        wet=1.0,
        dry=0.0,
        hp_hz=0.0,
        lp_hz=20000.0,
        true_stereo=True,
    )
    rms_r_ts = float(np.sqrt(np.mean(out_ts.data[1] ** 2)))
    assert rms_r_ts > 0.01, f"Expected true-stereo cross-feed into R channel, got rms={rms_r_ts}"

    out_dm = convolve_reverb(
        left_only,
        ir_name="openair-york-minster",
        wet=1.0,
        dry=0.0,
        hp_hz=0.0,
        lp_hz=20000.0,
        true_stereo=False,
    )
    rms_r_dm = float(np.sqrt(np.mean(out_dm.data[1] ** 2)))
    assert rms_r_dm < 1e-7


def test_circus_rave_benchmark_uses_native_audioclip_and_atomic_render() -> None:
    bench = Path(__file__).resolve().parent.parent / "examples" / "circus_rave_benchmark.py"
    src = bench.read_text()
    assert "_publish_verified_bundle" not in src
    assert "TemporaryDirectory" not in src
    assert "sfx_front: list[AudioClip]" in src
    assert "clips=sfx_front" in src


def _reference_apply_ir_fftconvolve(
    buf: AudioBuffer,
    ir: np.ndarray,
    *,
    hp_hz: float,
    lp_hz: float,
) -> np.ndarray:
    from scipy.signal import butter, fftconvolve, sosfilt

    n = buf.num_samples
    if n == 0 or ir.shape[1] == 0:
        return np.zeros((2, n), dtype=np.float32)
    if ir.ndim == 2 and ir.shape[0] == 4:
        wet_l = fftconvolve(buf.data[0], ir[0], mode="full")[:n] + fftconvolve(buf.data[1], ir[2], mode="full")[:n]
        wet_r = fftconvolve(buf.data[0], ir[1], mode="full")[:n] + fftconvolve(buf.data[1], ir[3], mode="full")[:n]
    else:
        wet_l = fftconvolve(buf.data[0], ir[0], mode="full")[:n]
        wet_r = fftconvolve(buf.data[1], ir[1], mode="full")[:n]
    wet_arr = np.vstack([wet_l, wet_r]).astype(np.float32)
    if hp_hz > 20.0:
        sos_hp = butter(2, min(hp_hz, SAMPLE_RATE * 0.45), btype="high", fs=SAMPLE_RATE, output="sos")
        wet_arr[0] = sosfilt(sos_hp, wet_arr[0]).astype(np.float32)
        wet_arr[1] = sosfilt(sos_hp, wet_arr[1]).astype(np.float32)
    if lp_hz < SAMPLE_RATE * 0.45:
        sos_lp = butter(2, lp_hz, btype="low", fs=SAMPLE_RATE, output="sos")
        wet_arr[0] = sosfilt(sos_lp, wet_arr[0]).astype(np.float32)
        wet_arr[1] = sosfilt(sos_lp, wet_arr[1]).astype(np.float32)
    return wet_arr


def test_convolve_reverb_batched_fft_parity_presets_and_filters() -> None:
    from vibewhl.fx.reverb import _apply_ir, convolve_reverb, generate_ir

    rng = np.random.default_rng(42)

    # Zero-length input edge case for both convolve_reverb and _apply_ir.
    empty = AudioBuffer.silence(0)
    assert convolve_reverb(empty, preset="tight_room").num_samples == 0
    assert _apply_ir(empty, generate_ir("tight_room", true_stereo=True), hp_hz=250.0, lp_hz=7500.0).shape == (2, 0)

    # Built-in presets across 4ch true-stereo / 2ch dual-mono, varying lengths, and filter bypass thresholds.
    cases = [
        ("tight_room", True, 1009, 250.0, 7500.0),
        ("tight_room", False, 1009, 20.0, SAMPLE_RATE * 0.45),
        ("concert_hall", True, 4096, 20.0, 7500.0),
        ("concert_hall", False, 2048, 250.0, SAMPLE_RATE * 0.45),
    ]
    for preset, true_stereo, n_samples, hp_hz, lp_hz in cases:
        buf = AudioBuffer((rng.standard_normal((2, n_samples)) * 0.25).astype(np.float32))
        ir = generate_ir(preset, true_stereo=true_stereo)
        ref_wet = _reference_apply_ir_fftconvolve(buf, ir, hp_hz=hp_hz, lp_hz=lp_hz)
        ref_out = (0.8 * buf.data + 0.35 * ref_wet).astype(np.float32)

        actual = convolve_reverb(
            buf,
            preset=preset,
            wet=0.35,
            dry=0.8,
            hp_hz=hp_hz,
            lp_hz=lp_hz,
            true_stereo=true_stereo,
        )
        assert actual.shape == (2, n_samples)
        max_diff = float(np.max(np.abs(actual.data - ref_out)))
        assert max_diff < 1e-5, (
            f"Parity mismatch for preset={preset}, true_stereo={true_stereo}, "
            f"n={n_samples}, hp={hp_hz}, lp={lp_hz}: max_abs_diff={max_diff:.3e}"
        )


def test_convolve_reverb_batched_fft_parity_custom_ir_files(tmp_path: Path) -> None:
    import soundfile as sf

    from vibewhl.fx.reverb import _load_ir_channels, convolve_reverb

    rng = np.random.default_rng(99)
    buf = AudioBuffer((rng.standard_normal((2, 3001)) * 0.3).astype(np.float32))

    for channels in (2, 4):
        ir_len = 2500
        t = np.arange(ir_len, dtype=np.float32) / SAMPLE_RATE
        env = np.exp(-t * 25.0).astype(np.float32)
        ir_raw = (rng.standard_normal((ir_len, channels)).astype(np.float32)) * env[:, np.newaxis]
        ir_file = tmp_path / f"custom_{channels}ch.wav"
        sf.write(ir_file, ir_raw, SAMPLE_RATE)

        ir_loaded = _load_ir_channels(ir_file)
        ref_wet = _reference_apply_ir_fftconvolve(buf, ir_loaded, hp_hz=180.0, lp_hz=9000.0)
        actual = convolve_reverb(buf, ir_path=ir_file, wet=1.0, dry=0.0, hp_hz=180.0, lp_hz=9000.0)
        max_diff = float(np.max(np.abs(actual.data - ref_wet)))
        assert max_diff < 1e-5, f"Custom {channels}ch IR mismatch: max_abs_diff={max_diff:.3e}"


def test_convolve_reverb_ir_spectrum_cache_and_copy_semantics(monkeypatch) -> None:
    from vibewhl.fx import reverb

    reverb._generated_ir_spectrum_cached.cache_clear()
    info0 = reverb._generated_ir_spectrum_cached.cache_info()
    assert info0.maxsize is not None and info0.maxsize > 0

    rng = np.random.default_rng(123)
    buf_a = AudioBuffer((rng.standard_normal((2, 2048)) * 0.2).astype(np.float32))
    buf_b = AudioBuffer((rng.standard_normal((2, 2048)) * 0.2).astype(np.float32))
    buf_long = AudioBuffer((rng.standard_normal((2, 32768)) * 0.2).astype(np.float32))

    # Ensure convolve_reverb reads _generate_ir_cached directly rather than copying via generate_ir.
    def _fail_generate_ir(*_args, **_kwargs):
        raise AssertionError("convolve_reverb should not copy cached IR via generate_ir")

    monkeypatch.setattr(reverb, "generate_ir", _fail_generate_ir)

    out1 = reverb.convolve_reverb(buf_a, preset="tight_room", true_stereo=True)
    info1 = reverb._generated_ir_spectrum_cached.cache_info()
    assert info1.misses == 1 and info1.hits == 0

    # Same IR params and buffer length -> spectrum cache hit.
    out2 = reverb.convolve_reverb(buf_b, preset="tight_room", true_stereo=True)
    info2 = reverb._generated_ir_spectrum_cached.cache_info()
    assert info2.misses == 1 and info2.hits == 1
    assert out1.shape == buf_a.shape and out2.shape == buf_b.shape

    # Different buffer length (new fft_len) -> spectrum cache miss.
    reverb.convolve_reverb(buf_long, preset="tight_room", true_stereo=True)
    info3 = reverb._generated_ir_spectrum_cached.cache_info()
    assert info3.misses == 2 and info3.hits == 1

    # Different preset -> spectrum cache miss.
    reverb.convolve_reverb(buf_a, preset="studio_plate", true_stereo=True)
    info4 = reverb._generated_ir_spectrum_cached.cache_info()
    assert info4.misses == 3 and info4.hits == 1

    # Restore generate_ir and verify caller mutation does not affect cached IR or reverb output.
    monkeypatch.undo()
    ir_copy = reverb.generate_ir("tight_room", true_stereo=True)
    ir_copy[:] = 0.0
    out1_again = reverb.convolve_reverb(buf_a, preset="tight_room", true_stereo=True)
    assert np.array_equal(out1.data, out1_again.data)

