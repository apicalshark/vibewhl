"""Unit tests for AudioClip pitch_envelope and fx_envelopes (Task 5)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vibewhl.assembly.dawproject import export_dawproject, import_dawproject
from vibewhl.assembly.session import Session
from vibewhl.core.automation import AutomationLane
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.comping import TakeLane, strip_silence
from vibewhl.core.errors import ParameterValidationError, TypeValidationError
from vibewhl.core.playlist import AudioClip
from vibewhl.core.timeline import Timeline
from vibewhl.fx import FXChain


def _sine_buf(freq_hz: float, dur_sec: float, amp: float = 0.5) -> AudioBuffer:
    n = round(dur_sec * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    w = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return AudioBuffer(np.vstack([w, w]))


def _dominant_freq(
    buf: AudioBuffer, start_frac: float = 0.1, end_frac: float = 0.9
) -> float:
    n = buf.num_samples
    s0 = int(n * start_frac)
    s1 = max(s0 + 256, int(n * end_frac))
    seg = buf.data[0, s0:s1].astype(np.float64)
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    freqs = np.fft.rfftfreq(len(seg), d=1.0 / SAMPLE_RATE)
    return float(freqs[int(np.argmax(spec))])


def test_audio_clip_envelope_validation() -> None:
    buf = _sine_buf(440.0, 0.25)
    with pytest.raises(TypeValidationError):
        AudioClip(buf, 0.0, pitch_envelope="bad")  # type: ignore[arg-type]
    with pytest.raises(TypeValidationError):
        AudioClip(buf, 0.0, fx_envelopes="bad")  # type: ignore[arg-type]
    with pytest.raises(TypeValidationError):
        AudioClip(
            buf,
            0.0,
            fx_envelopes={True: {"gain_db": AutomationLane.from_pairs([(0, 0)])}},
        )  # type: ignore[dict-item]
    with pytest.raises(ParameterValidationError):
        AudioClip(
            buf,
            0.0,
            fx_envelopes={"  ": {"gain_db": AutomationLane.from_pairs([(0, 0)])}},
        )
    with pytest.raises(ParameterValidationError):
        AudioClip(buf, 0.0, fx_envelopes={0: {"": AutomationLane.from_pairs([(0, 0)])}})
    with pytest.raises(TypeValidationError):
        AudioClip(buf, 0.0, fx_envelopes={0: {"gain_db": "not_a_lane"}})  # type: ignore[dict-item]


def test_audio_clip_pitch_envelope_elastic_and_repitch() -> None:
    tl = Timeline(bpm=120.0)
    buf = _sine_buf(220.0, 0.5)  # 1 beat at 120 BPM

    # Elastic mode: +12 semitones ramp preserves length and shifts pitch up
    lane = AutomationLane.from_pairs([(0.0, 0.0), (1.0, 12.0)])
    clip_elastic = AudioClip(buf, 0.0, pitch_envelope=lane, warp_mode="complex")
    out_elastic = clip_elastic.render_segment(tl)
    assert out_elastic.num_samples == buf.num_samples
    f_start = _dominant_freq(out_elastic, 0.05, 0.25)
    f_end = _dominant_freq(out_elastic, 0.75, 0.95)
    assert f_end > f_start * 1.4

    # Repitch mode: constant +12 semitones doubles frequency via varispeed
    lane_const = AutomationLane.from_pairs([(0.0, 12.0), (1.0, 12.0)])
    clip_repitch = AudioClip(buf, 0.0, pitch_envelope=lane_const, warp_mode="repitch")
    out_repitch = clip_repitch.render_segment(tl)
    assert out_repitch.num_samples == buf.num_samples
    f_rep = _dominant_freq(out_repitch, 0.05, 0.4)
    assert abs(f_rep - 440.0) < 25.0


def test_audio_clip_fx_envelopes_tail_padding_loop_tiling_and_callable_compat() -> None:
    tl = Timeline(bpm=120.0)
    buf = _sine_buf(440.0, 0.5)  # 1 beat

    # 1. FXChain with fx_envelopes + fx_tail_sec edge-hold padding
    chain = FXChain().gain(0.0)
    gain_env = AutomationLane.from_pairs([(0.0, -12.0), (1.0, 0.0)])
    clip = AudioClip(
        buf,
        0.0,
        fx=chain,
        fx_tail_sec=0.1,
        fx_envelopes={0: {"gain_db": gain_env}},
        fade_in_ms=0.0,
        fade_out_ms=0.0,
        declick=False,
    )
    rendered = clip.render_segment(tl)
    assert rendered.num_samples == buf.num_samples + round(0.1 * SAMPLE_RATE)
    rms_early = float(np.sqrt(np.mean(rendered.data[:, :4000] ** 2)))
    rms_late = float(
        np.sqrt(
            np.mean(rendered.data[:, buf.num_samples - 4000 : buf.num_samples] ** 2)
        )
    )
    assert rms_late > rms_early * 2.0

    # 2. Backward compatibility with single-arg callable FX
    called = False

    def simple_fx(b: AudioBuffer) -> AudioBuffer:
        nonlocal called
        called = True
        return b.apply_gain_db(-6.0)

    clip_cb = AudioClip(buf, 0.0, fx=simple_fx)
    out_cb = clip_cb.render_segment(tl)
    assert called and out_cb.num_samples == buf.num_samples

    # 3. Looped clip tiles pitch/fx envelopes across loop cycles
    clip_loop = AudioClip(
        buf,
        0.0,
        length_beats=2.0,
        loop=True,
        fx=FXChain().gain(0.0),
        fx_envelopes={0: {"gain_db": gain_env}},
        fade_in_ms=0.0,
        fade_out_ms=0.0,
        declick=False,
    )
    out_loop = clip_loop.render_segment(tl)
    assert out_loop.num_samples == 2 * buf.num_samples
    # Second loop cycle should start quieter again (tiled envelope)
    c2_start = float(
        np.sqrt(
            np.mean(out_loop.data[:, buf.num_samples : buf.num_samples + 4000] ** 2)
        )
    )
    c1_end = float(
        np.sqrt(
            np.mean(out_loop.data[:, buf.num_samples - 4000 : buf.num_samples] ** 2)
        )
    )
    assert c2_start < c1_end * 0.6


def test_audio_clip_envelopes_comping_strip_silence_and_dawproject(
    tmp_path: Path,
) -> None:
    tl = Timeline(bpm=120.0)
    buf = _sine_buf(440.0, 2.0)  # 4 beats
    pitch_env = AutomationLane.from_pairs([(0.0, 0.0), (4.0, 12.0)])
    fx_envs: dict[int | str, dict[str, AutomationLane]] = {
        0: {"gain_db": AutomationLane.from_pairs([(0.0, -6.0), (4.0, 0.0)])}
    }
    clip = AudioClip(
        buf,
        0.0,
        fx=FXChain().gain(0.0),
        pitch_envelope=pitch_env,
        fx_envelopes=fx_envs,
    )

    # TakeLane.flatten slices pitch_envelope & fx_envelopes
    lane = TakeLane(name="v", takes=[clip])
    lane.add_comp_region(2.0, 4.0, take_index=0)
    flat = lane.flatten(tl)
    assert len(flat) == 1
    assert flat[0].pitch_envelope is not None
    assert flat[0].fx_envelopes is not None and 0 in flat[0].fx_envelopes
    # At beat 0 of the sliced [2, 4] clip, pitch_envelope should start near +6 semitones
    eval_slice = flat[0].pitch_envelope.evaluate(tl, 100)
    assert float(eval_slice[0]) == pytest.approx(6.0, abs=0.5)

    # strip_silence preserves envelopes
    stripped = strip_silence(clip, timeline=tl)
    assert len(stripped) >= 1
    assert stripped[0].pitch_envelope is not None
    assert stripped[0].fx_envelopes is not None

    # DAWproject sidecar round-trip
    s = Session(bpm=120.0, bars=1)
    s.add_track("t", clips=[clip])
    dp = tmp_path / "envelopes.dawproject"
    export_dawproject(s, dp)
    restored, _ = import_dawproject(dp)
    r_clips = restored.playlist.clips_for("t")
    assert len(r_clips) == 1
    r_ac = r_clips[0]
    assert isinstance(r_ac, AudioClip)
    assert r_ac.pitch_envelope is not None
    assert r_ac.fx_envelopes is not None and 0 in r_ac.fx_envelopes
