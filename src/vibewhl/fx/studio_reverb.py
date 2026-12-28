"""Faust algorithmic studio reverb suite: studio_reverb (6 modes), spring_reverb, and gated_reverb."""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy import signal

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.dsp import safe_sosfilt
from vibewhl.core.faust_util import acquire_faust_engine
from vibewhl.fx.validation import validate_hz, validate_range, validate_time

STUDIO_REVERB_MODES: frozenset[str] = frozenset(
    {"room", "chamber", "hall", "plate", "cathedral", "ambient"}
)

_MODE_PRESETS: dict[str, dict[str, float]] = {
    "room": {
        "in_delay": 10.0,
        "xover": 450.0,
        "hf_damp": 5200.0,
        "low_mult": 0.9,
        "mod_scale": 0.35,
    },
    "chamber": {
        "in_delay": 18.0,
        "xover": 500.0,
        "hf_damp": 6200.0,
        "low_mult": 1.0,
        "mod_scale": 0.45,
    },
    "hall": {
        "in_delay": 28.0,
        "xover": 380.0,
        "hf_damp": 6800.0,
        "low_mult": 1.15,
        "mod_scale": 0.6,
    },
    "plate": {
        "in_delay": 6.0,
        "xover": 650.0,
        "hf_damp": 9500.0,
        "low_mult": 0.85,
        "mod_scale": 0.75,
    },
    "cathedral": {
        "in_delay": 45.0,
        "xover": 300.0,
        "hf_damp": 5000.0,
        "low_mult": 1.35,
        "mod_scale": 0.85,
    },
    "ambient": {
        "in_delay": 55.0,
        "xover": 400.0,
        "hf_damp": 7500.0,
        "low_mult": 1.25,
        "mod_scale": 1.0,
    },
}

_FAUST_STUDIO_REVERB_DSP = """
declare name "studio_reverb";
import("stdfaust.lib");

in_delay = hslider("in_delay", 20.0, 0.0, 200.0, 0.1);
xover    = hslider("xover", 400.0, 100.0, 2000.0, 1.0);
rt60_low = hslider("rt60_low", 1.8, 0.05, 25.0, 0.01);
rt60_mid = hslider("rt60_mid", 1.8, 0.05, 25.0, 0.01);
hf_damp  = hslider("hf_damp", 6500.0, 800.0, 18000.0, 10.0);
mod_rate = hslider("mod_rate", 0.4, 0.05, 5.0, 0.01);
mod_dep  = hslider("mod_dep", 0.25, 0.0, 1.0, 0.01);

mod_l = de.fdelay(512, 16.0 + 12.0 * mod_dep * os.osc(mod_rate));
mod_r = de.fdelay(512, 16.0 + 12.0 * mod_dep * os.osc(mod_rate * 1.13 + 0.17));

process = (mod_l, mod_r) : re.zita_rev1_stereo(in_delay, xover, hf_damp, rt60_low, rt60_mid, 48000.0);
"""

_FAUST_SPRING_REVERB_DSP = """
declare name "spring_reverb";
import("stdfaust.lib");

decay   = hslider("decay", 1.6, 0.1, 8.0, 0.01);
tension = hslider("tension", 0.5, 0.0, 1.0, 0.01);
drip    = hslider("drip", 0.45, 0.0, 1.0, 0.01);
tone    = hslider("tone", 4500.0, 800.0, 14000.0, 10.0);

ap_chain(x) = x
    : fi.allpass_comb(256, int(19 + 18 * tension), 0.65 * drip)
    : fi.allpass_comb(256, int(31 + 24 * tension), -0.62 * drip)
    : fi.allpass_comb(256, int(47 + 30 * tension), 0.58 * drip)
    : fi.allpass_comb(256, int(67 + 36 * tension), -0.55 * drip);

spring_tank(x) = ap_chain(x) : (+ : de.delay(8192, int(920 + 680 * tension)) : fi.lowpass(1, tone) : fi.highpass(1, 140.0)) ~ (*(min(0.92, 0.35 + 0.55 * (1.0 - exp(-decay / 1.5)))));

process = (spring_tank, spring_tank) : re.zita_rev1_stereo(4.0, 500.0, tone, decay * 0.85, decay, 48000.0);
"""


def _apply_wet_eq_and_width(
    wet: np.ndarray,
    *,
    low_cut_hz: float,
    high_cut_hz: float,
    width: float,
) -> np.ndarray:
    nyq = 0.5 * float(SAMPLE_RATE)
    out = wet.astype(np.float64, copy=True)
    if low_cut_hz > 20.0:
        wn = min(0.98, max(1e-4, low_cut_hz / nyq))
        sos_hp = signal.butter(2, wn, btype="highpass", output="sos")
        out = safe_sosfilt(sos_hp, out, axis=1)
    if high_cut_hz < 20000.0:
        wn = min(0.98, max(1e-4, high_cut_hz / nyq))
        sos_lp = signal.butter(2, wn, btype="lowpass", output="sos")
        out = safe_sosfilt(sos_lp, out, axis=1)
    w = float(np.clip(width, 0.0, 2.0))
    if abs(w - 1.0) > 1e-6:
        mid = 0.5 * (out[0] + out[1])
        side = 0.5 * (out[0] - out[1]) * w
        out[0] = mid + side
        out[1] = mid - side
    return out


def _apply_ducking(wet: np.ndarray, dry: np.ndarray, duck_amount: float) -> np.ndarray:
    d = float(np.clip(duck_amount, 0.0, 1.0))
    if d <= 1e-6:
        return wet
    n = wet.shape[1]
    hop = 64
    n_blk = (n + hop - 1) // hop
    pad = n_blk * hop - n
    env_sig = np.maximum(np.abs(dry[0]), np.abs(dry[1]))
    if pad:
        env_sig = np.pad(env_sig, (0, pad))
    blk = env_sig.reshape(n_blk, hop).max(axis=1)
    dt = hop / float(SAMPLE_RATE)
    att = float(np.exp(-dt / 0.008))
    rel = float(np.exp(-dt / 0.14))
    env = np.empty(n_blk, dtype=np.float64)
    y = 0.0
    for i in range(n_blk):
        v = float(blk[i])
        y = att * y + (1.0 - att) * v if v > y else rel * y + (1.0 - rel) * v
        env[i] = y
    centers = (np.arange(n_blk, dtype=np.float64) + 0.5) * hop
    env_full = np.interp(np.arange(n, dtype=np.float64), centers, env)
    duck_gain = 1.0 / (1.0 + d * 8.0 * env_full)
    return wet * duck_gain[np.newaxis, :]


def _run_faust_reverb(
    buf: AudioBuffer,
    dsp_code: str,
    processor_name: str,
    params: dict[str, float],
) -> np.ndarray:
    with acquire_faust_engine(
        dsp_code,
        sample_rate=SAMPLE_RATE,
        block_size=4096,
        num_voices=0,
        playback_names=("in",),
        processor_name=processor_name,
    ) as pooled:
        engine = pooled.engine
        proc = pooled.processor
        playback = pooled.set_playback_data("in", buf.data)
        for desc in pooled.params_desc:
            pname = desc["name"]
            for key, val in params.items():
                if pname.endswith(f"/{key}"):
                    proc.set_parameter(pname, float(val))
        engine.load_graph([(playback, []), (proc, ["in"])])
        engine.render(buf.duration_seconds)
        out = engine.get_audio().astype(np.float64)
    if out.shape[1] < buf.num_samples:
        out = np.pad(out, ((0, 0), (0, buf.num_samples - out.shape[1])))
    return out[:, : buf.num_samples]


def studio_reverb(
    buf: AudioBuffer,
    *,
    mode: Literal["room", "chamber", "hall", "plate", "cathedral", "ambient"] = "hall",
    rt60_sec: float = 1.8,
    pre_delay_ms: float = 20.0,
    damping: float = 0.45,
    mod_rate_hz: float = 0.4,
    mod_depth: float = 0.25,
    low_cut_hz: float = 120.0,
    high_cut_hz: float = 8500.0,
    duck_amount: float = 0.0,
    width: float = 1.0,
    wet: float = 0.32,
    dry: float = 1.0,
    mix: float | None = None,
) -> AudioBuffer:
    """Faust algorithmic studio reverb with 6 spaces, modulation, wet EQ, and ducking."""
    mode_key = str(mode).strip().lower()
    if mode_key not in STUDIO_REVERB_MODES:
        raise ValueError(
            f"studio_reverb mode must be one of {sorted(STUDIO_REVERB_MODES)}, got {mode!r}"
        )
    rt60 = validate_range(
        "rt60_sec", rt60_sec, min_value=0.05, max_value=20.0, unit="s"
    )
    pre_ms = validate_range(
        "pre_delay_ms", pre_delay_ms, min_value=0.0, max_value=200.0, unit="ms"
    )
    damp = validate_range("damping", damping, min_value=0.0, max_value=1.0)
    m_rate = validate_range(
        "mod_rate_hz", mod_rate_hz, min_value=0.05, max_value=5.0, unit="Hz"
    )
    m_depth = validate_range("mod_depth", mod_depth, min_value=0.0, max_value=1.0)
    lo_hz = validate_hz("low_cut_hz", low_cut_hz, allow_zero=True)
    hi_hz = validate_hz("high_cut_hz", high_cut_hz)
    duck = validate_range("duck_amount", duck_amount, min_value=0.0, max_value=1.0)
    w_val = validate_range("width", width, min_value=0.0, max_value=2.0)

    if mix is not None:
        m = validate_range("mix", mix, min_value=0.0, max_value=1.0)
        eff_wet, eff_dry = m, 1.0 - m
    else:
        eff_wet = validate_range("wet", wet, min_value=0.0, max_value=2.0)
        eff_dry = validate_range("dry", dry, min_value=0.0, max_value=2.0)

    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    if eff_wet <= 1e-6:
        return AudioBuffer((buf.data * eff_dry).astype(np.float32))

    preset = _MODE_PRESETS[mode_key]
    hf_damp_hz = float(np.clip(preset["hf_damp"] * (1.3 - 0.85 * damp), 800.0, 18000.0))
    eff_delay = float(
        np.clip(pre_ms if pre_ms > 0.0 else preset["in_delay"], 0.0, 200.0)
    )
    wet_raw = _run_faust_reverb(
        buf,
        _FAUST_STUDIO_REVERB_DSP,
        "studio_reverb",
        {
            "in_delay": eff_delay,
            "xover": preset["xover"],
            "rt60_low": max(0.05, rt60 * preset["low_mult"]),
            "rt60_mid": rt60,
            "hf_damp": hf_damp_hz,
            "mod_rate": m_rate,
            "mod_dep": m_depth * preset["mod_scale"],
        },
    )
    dry_f64 = buf.data.astype(np.float64)
    wet_proc = _apply_wet_eq_and_width(
        wet_raw, low_cut_hz=lo_hz, high_cut_hz=hi_hz, width=w_val
    )
    wet_proc = _apply_ducking(wet_proc, dry_f64, duck)
    out = eff_dry * dry_f64 + eff_wet * wet_proc
    if not np.all(np.isfinite(out)):
        out = np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=-1.0)
    return AudioBuffer(out.astype(np.float32))


def spring_reverb(
    buf: AudioBuffer,
    *,
    decay_sec: float = 1.6,
    tension: float = 0.5,
    drip: float = 0.45,
    tone_hz: float = 4500.0,
    pre_delay_ms: float = 8.0,
    wet: float = 0.35,
    dry: float = 1.0,
    mix: float | None = None,
) -> AudioBuffer:
    """Faust dispersive spring-tank reverb with tension and metallic drip controls."""
    decay = validate_range(
        "decay_sec", decay_sec, min_value=0.1, max_value=8.0, unit="s"
    )
    tens = validate_range("tension", tension, min_value=0.0, max_value=1.0)
    drp = validate_range("drip", drip, min_value=0.0, max_value=1.0)
    tone = validate_range(
        "tone_hz", tone_hz, min_value=800.0, max_value=14000.0, unit="Hz"
    )
    pre_ms = validate_range(
        "pre_delay_ms", pre_delay_ms, min_value=0.0, max_value=100.0, unit="ms"
    )

    if mix is not None:
        m = validate_range("mix", mix, min_value=0.0, max_value=1.0)
        eff_wet, eff_dry = m, 1.0 - m
    else:
        eff_wet = validate_range("wet", wet, min_value=0.0, max_value=2.0)
        eff_dry = validate_range("dry", dry, min_value=0.0, max_value=2.0)

    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    if eff_wet <= 1e-6:
        return AudioBuffer((buf.data * eff_dry).astype(np.float32))

    wet_raw = _run_faust_reverb(
        buf,
        _FAUST_SPRING_REVERB_DSP,
        "spring_reverb",
        {"decay": decay, "tension": tens, "drip": drp, "tone": tone},
    )
    if pre_ms > 0.0:
        shift = min(buf.num_samples, round(pre_ms * 1e-3 * SAMPLE_RATE))
        if shift > 0:
            wet_raw = np.pad(wet_raw[:, :-shift], ((0, 0), (shift, 0)))
    dry_f64 = buf.data.astype(np.float64)
    out = eff_dry * dry_f64 + eff_wet * wet_raw
    if not np.all(np.isfinite(out)):
        out = np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=-1.0)
    return AudioBuffer(out.astype(np.float32))


def gated_reverb(
    buf: AudioBuffer,
    *,
    rt60_sec: float = 1.4,
    gate_ms: float = 220.0,
    release_ms: float = 40.0,
    threshold_db: float = -26.0,
    pre_delay_ms: float = 10.0,
    high_cut_hz: float = 6500.0,
    wet: float = 0.45,
    dry: float = 1.0,
    mix: float | None = None,
) -> AudioBuffer:
    """Faust dense plate/room reverb followed by a dry-triggered abrupt gate envelope."""
    rt60 = validate_range("rt60_sec", rt60_sec, min_value=0.1, max_value=10.0, unit="s")
    g_ms = validate_time("gate_ms", gate_ms, allow_zero=False, unit="ms")
    r_ms = validate_time("release_ms", release_ms, allow_zero=False, unit="ms")
    thresh = validate_range(
        "threshold_db", threshold_db, min_value=-72.0, max_value=0.0, unit="dB"
    )
    pre_ms = validate_range(
        "pre_delay_ms", pre_delay_ms, min_value=0.0, max_value=150.0, unit="ms"
    )
    hi_hz = validate_hz("high_cut_hz", high_cut_hz)

    if mix is not None:
        m = validate_range("mix", mix, min_value=0.0, max_value=1.0)
        eff_wet, eff_dry = m, 1.0 - m
    else:
        eff_wet = validate_range("wet", wet, min_value=0.0, max_value=2.0)
        eff_dry = validate_range("dry", dry, min_value=0.0, max_value=2.0)

    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    if eff_wet <= 1e-6:
        return AudioBuffer((buf.data * eff_dry).astype(np.float32))

    wet_buf = studio_reverb(
        buf,
        mode="plate",
        rt60_sec=rt60,
        pre_delay_ms=pre_ms,
        damping=0.35,
        low_cut_hz=120.0,
        high_cut_hz=hi_hz,
        wet=1.0,
        dry=0.0,
    )
    dry_f64 = buf.data.astype(np.float64)
    wet_f64 = wet_buf.data.astype(np.float64)
    n = buf.num_samples

    # Dry-triggered hold + fast release gate envelope
    hop = 32
    n_blk = (n + hop - 1) // hop
    pad = n_blk * hop - n
    peak_sig = np.maximum(np.abs(dry_f64[0]), np.abs(dry_f64[1]))
    if pad:
        peak_sig = np.pad(peak_sig, (0, pad))
    blk = peak_sig.reshape(n_blk, hop).max(axis=1)
    thresh_lin = 10.0 ** (thresh / 20.0)
    dt = hop / float(SAMPLE_RATE)
    hold_blocks = max(1, round((g_ms * 1e-3) / dt))
    rel_c = float(np.exp(-dt / max(1e-4, r_ms * 1e-3)))

    env = np.empty(n_blk, dtype=np.float64)
    hold_rem = 0
    g = 0.0
    for i in range(n_blk):
        if float(blk[i]) >= thresh_lin:
            hold_rem = hold_blocks
            g = 1.0
        elif hold_rem > 0:
            hold_rem -= 1
            g = 1.0
        else:
            g *= rel_c
        env[i] = g

    centers = (np.arange(n_blk, dtype=np.float64) + 0.5) * hop
    gate_env = np.interp(np.arange(n, dtype=np.float64), centers, env)
    out = eff_dry * dry_f64 + eff_wet * (wet_f64 * gate_env[np.newaxis, :])
    if not np.all(np.isfinite(out)):
        out = np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=-1.0)
    return AudioBuffer(out.astype(np.float32))


__all__ = [
    "STUDIO_REVERB_MODES",
    "gated_reverb",
    "spring_reverb",
    "studio_reverb",
]
