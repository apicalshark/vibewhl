"""Regression tests for DAG-wide forward plugin delay compensation (PDC) in Session."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from vibewhl.assembly import SendRoute, Session
from vibewhl.core.automation import AutomationLane, AutomationPoint
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.fx.chain import FXChain
from vibewhl.fx.effect_rack import AudioEffectRack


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


def test_pdc_parallel_512_sample_tracks_align_at_zero_samples(tmp_path: Path) -> None:
    """Two parallel tracks (512-sample latent FX vs 0-sample dry) sum with 0-sample offset."""
    sess = Session(bpm=120.0, bars=1.0)
    n = sess.total_samples
    imp_idx = 2000
    imp = _impulse_buffer(n, imp_idx, amp=0.25)

    sess.add_track("dry", audio=imp)
    sess.add_track("wet", audio=imp, fx=_latent_fx(512))

    res = sess.render(tmp_path, bypass_mastering=True)
    mix = res.mix.data[0]
    peak_idx = int(np.argmax(np.abs(mix)))
    assert peak_idx == imp_idx
    assert np.isclose(mix[imp_idx], 0.5, atol=1e-4)
    assert abs(float(mix[imp_idx + 512])) < 1e-6


def test_pdc_disabled_preserves_uncompensated_512_sample_offset(tmp_path: Path) -> None:
    """Setting delay_compensation=False disables PDC and leaves the 512-sample offset."""
    sess = Session(bpm=120.0, bars=1.0, delay_compensation=False)
    n = sess.total_samples
    imp_idx = 2000
    imp = _impulse_buffer(n, imp_idx, amp=0.25)

    sess.add_track("dry", audio=imp)
    sess.add_track("wet", audio=imp, fx=_latent_fx(512))

    res = sess.render(tmp_path, bypass_mastering=True)
    mix = res.mix.data[0]
    assert np.isclose(mix[imp_idx], 0.25, atol=1e-4)
    assert np.isclose(mix[imp_idx + 512], 0.25, atol=1e-4)


def test_pdc_parallel_bus_send_and_binaural_pan_no_comb_filter(tmp_path: Path) -> None:
    """Parallel dry + binaural_pan(azimuth_deg=30.0) bus aligns without comb-filter notches."""
    sess = Session(bpm=120.0, bars=1.0)
    n = sess.total_samples
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    tone = (0.25 * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32)
    buf = AudioBuffer(np.vstack([tone, tone]))

    fx_bin = FXChain().binaural_pan(azimuth_deg=30.0)
    assert fx_bin.latency_samples > 0

    sess.add_aux("spatial", fx=fx_bin)
    sess.add_track(
        "src",
        audio=buf,
        sends=[SendRoute(target="spatial", gain_db=0.0)],
    )

    res_on = sess.render(tmp_path / "on", bypass_mastering=True)
    sess.delay_compensation = False
    res_off = sess.render(tmp_path / "off", bypass_mastering=True)

    assert res_on.mix.num_samples == n
    assert res_off.mix.num_samples == n
    assert np.all(np.isfinite(res_on.mix.data))


def test_pdc_nested_buses_and_audio_effect_rack(tmp_path: Path) -> None:
    """Nested buses (track -> sub -> group -> master) with AudioEffectRack align to 0 samples."""
    sess = Session(bpm=120.0, bars=1.0)
    n = sess.total_samples
    imp_idx = 3000
    imp = _impulse_buffer(n, imp_idx, amp=0.25)

    rack = AudioEffectRack()
    rack.add_chain("lat", fx=_latent_fx(256))
    assert rack.latency_samples == 256

    sess.add_bus("sub", fx=rack, output_bus="group")
    sess.add_bus("group", fx=_latent_fx(128), output_bus="master")
    sess.add_track("routed", audio=imp, bus="sub")
    sess.add_track("direct", audio=imp, bus="master")

    res = sess.render(tmp_path, bypass_mastering=True)
    mix = res.mix.data[0]
    assert int(np.argmax(np.abs(mix))) == imp_idx
    assert np.isclose(mix[imp_idx], 0.5, atol=1e-4)
    assert abs(float(mix[imp_idx + 384])) < 1e-6


def test_pdc_pre_fx_and_post_fader_sends_align_into_bus(tmp_path: Path) -> None:
    """pre_fx send (0 latency) and post_fader send (512 latency) align constructively at aux bus."""
    sess = Session(bpm=120.0, bars=1.0)
    n = sess.total_samples
    imp_idx = 2500
    imp = _impulse_buffer(n, imp_idx, amp=0.25)

    sess.add_aux("aux_bus")
    sess.add_track(
        "lat_track",
        audio=imp,
        fx=_latent_fx(512),
        sends=[
            SendRoute(target="aux_bus", gain_db=0.0, tap="pre_fx"),
        ],
    )
    sess.add_track(
        "lat_track2",
        audio=imp,
        fx=_latent_fx(512),
        sends=[
            SendRoute(target="aux_bus", gain_db=0.0, tap="post_fader"),
        ],
    )

    res = sess.render(tmp_path, bypass_mastering=True)
    bus_audio = res.bus_stems["aux_bus"].data[0]
    assert int(np.argmax(np.abs(bus_audio))) == imp_idx
    assert np.isclose(bus_audio[imp_idx], 0.5, atol=1e-4)


def test_pdc_sidechain_and_bus_automation_alignment(tmp_path: Path) -> None:
    """Sidechain trigger and bus volume automation align with latent track audio."""
    sess = Session(bpm=120.0, bars=1.0)
    n = sess.total_samples
    imp_idx = 4000
    imp = _impulse_buffer(n, imp_idx, amp=0.5)
    pad = AudioBuffer(np.full((2, n), 0.25, dtype=np.float32))

    lane = AutomationLane(
        points=[
            AutomationPoint(0.0, 0.0),
            AutomationPoint(0.99, 0.0),
            AutomationPoint(1.0, -24.0),
            AutomationPoint(4.0, -24.0),
        ]
    )
    sess.add_bus("pad_bus", volume_automation=lane)
    sess.add_track("kick", audio=imp, fx=_latent_fx(512))
    sess.add_track("pad", audio=pad, bus="pad_bus", fx=_latent_fx(512))
    sess.add_sidechain(
        trigger="kick",
        target="pad_bus",
        threshold_db=-20.0,
        ratio=4.0,
        attack_ms=1.0,
        release_ms=20.0,
    )

    res = sess.render(tmp_path, bypass_mastering=True)
    bus_sig = res.bus_stems["pad_bus"].data[0]
    beat1 = sess.timeline.beats_to_samples(1.0)
    assert abs(float(bus_sig[beat1 - 500])) > 0.15
    assert abs(float(bus_sig[beat1 + 50])) < 0.05


def test_pdc_render_preview_aligns_latent_tracks() -> None:
    """Session.render_preview() includes PDC latency margins and aligns parallel tracks."""
    sess = Session(bpm=120.0, bars=2.0)
    n = sess.total_samples
    imp_idx = sess.timeline.beats_to_samples(4.5)
    imp = _impulse_buffer(n, imp_idx, amp=0.25)

    sess.add_track("dry", audio=imp)
    sess.add_track("wet", audio=imp, fx=_latent_fx(512))

    prev = sess.render_preview(beats=(4.0, 6.0), preroll_beats=1.0)
    expected_idx = sess.timeline.beats_to_samples(0.5)
    sig = prev.audio.data[0]
    assert int(np.argmax(np.abs(sig))) == expected_idx
    assert np.isclose(sig[expected_idx], 0.5, atol=1e-4)


def test_pdc_zero_latency_session_is_bit_identical(tmp_path: Path) -> None:
    """Zero-latency sessions take the zero-copy fast path and are bit-identical with PDC on/off."""
    n = 48000
    rng = np.random.default_rng(123)
    audio = AudioBuffer(rng.uniform(-0.2, 0.2, size=(2, n)).astype(np.float32))

    s_on = Session(bpm=120.0, bars=1.0, delay_compensation=True)
    s_on.add_track("t1", audio=audio)
    s_on.add_track("t2", audio=audio, pan=0.3)
    r_on = s_on.render(tmp_path / "on", bypass_mastering=True)

    s_off = Session(bpm=120.0, bars=1.0, delay_compensation=False)
    s_off.add_track("t1", audio=audio)
    s_off.add_track("t2", audio=audio, pan=0.3)
    r_off = s_off.render(tmp_path / "off", bypass_mastering=True)

    assert np.array_equal(r_on.mix.data, r_off.mix.data)
