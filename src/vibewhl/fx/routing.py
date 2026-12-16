"""DawDreamer DAG audio routing: sidechain ducking, parallel saturation, dynamic vocal pocket."""

from __future__ import annotations

import dawdreamer as daw
import numpy as np
from pedalboard import Distortion, Pedalboard

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer

_FAUST_SIDECHAIN_DSP = """
declare name "sidechain";
import("stdfaust.lib");

thresh = hslider("thresh", -24.0, -60.0, 0.0, 0.5);
ratio  = hslider("ratio", 6.0, 1.0, 20.0, 0.1);
att    = hslider("attack", 0.005, 0.0005, 0.2, 0.0005);
rel    = hslider("release", 0.12, 0.01, 1.0, 0.005);

// 4 inputs: target L/R (ch 0-1), trigger L/R (ch 2-3) -> 2 outputs: ducked target L/R
process(tl, tr, kl, kr) = tl * g, tr * g
with {
    key = 0.5 * (kl + kr);
    g = key : co.compression_gain_mono(ratio, thresh, att, rel);
};
"""


def sidechain_duck(
    target: AudioBuffer,
    trigger: AudioBuffer,
    *,
    threshold_db: float = -24.0,
    ratio: float = 6.0,
    attack_ms: float = 5.0,
    release_ms: float = 120.0,
) -> AudioBuffer:
    """Duck `target` stereo audio using `trigger` stereo audio via a 4-in/2-out Faust DAG."""
    n = max(target.num_samples, trigger.num_samples)
    if n == 0:
        return AudioBuffer.silence(0)

    t_buf = target.pad_or_trim(n)
    k_buf = trigger.pad_or_trim(n)

    engine = daw.RenderEngine(SAMPLE_RATE, 512)
    p_target = engine.make_playback_processor("target", t_buf.data)
    p_trigger = engine.make_playback_processor("trigger", k_buf.data)

    from vibewhl.core.faust_util import make_faust_processor_quiet

    sc = make_faust_processor_quiet(engine, "sidechain")
    sc.set_dsp_string(_FAUST_SIDECHAIN_DSP)
    sc.compile()

    params = {
        "thresh": float(threshold_db),
        "ratio": float(ratio),
        "attack": float(attack_ms) / 1000.0,
        "release": float(release_ms) / 1000.0,
    }
    for desc in sc.get_parameters_description():
        name = desc["name"]
        for key, val in params.items():
            if name.endswith(f"/{key}"):
                sc.set_parameter(name, val)

    engine.load_graph([
        (p_target, []),
        (p_trigger, []),
        (sc, ["target", "trigger"]),
    ])
    engine.render(n / float(SAMPLE_RATE))
    out = engine.get_audio().astype(np.float32)
    return AudioBuffer(out).pad_or_trim(n)


def parallel_saturate(
    buf: AudioBuffer,
    *,
    drive_db: float = 14.0,
    mix: float = 0.25,
) -> AudioBuffer:
    """Blend soft-clipped parallel saturation back into `buf`."""
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    mix_clamped = float(np.clip(mix, 0.0, 1.0))
    wet = Pedalboard([Distortion(drive_db=drive_db)])(buf.data, SAMPLE_RATE).astype(np.float32)
    blended = (1.0 - mix_clamped) * buf.data + mix_clamped * wet
    return AudioBuffer(blended)


def dynamic_vocal_pocket(
    instrumental: AudioBuffer,
    vocal: AudioBuffer,
    *,
    threshold_db: float = -24.0,
    ratio: float = 3.0,
    attack_ms: float = 10.0,
    release_ms: float = 140.0,
) -> AudioBuffer:
    """Gently duck an instrumental bus whenever a vocal track is active."""
    return sidechain_duck(
        target=instrumental,
        trigger=vocal,
        threshold_db=threshold_db,
        ratio=ratio,
        attack_ms=attack_ms,
        release_ms=release_ms,
    )
