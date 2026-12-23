"""Clean-room LA-2A-style program-dependent optical leveler (Phase 2C)."""

from __future__ import annotations

from typing import Annotated, Literal

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.dsp import safe_lfilter
from vibewhl.core.params import Param
from vibewhl.fx.oversample import (
    oversample_pad_length,
    oversampled_process,
    validate_oversample,
)

OPTICAL_LEVELER_MODES: frozenset[str] = frozenset({"compress", "limit", "comp"})


def validate_optical_leveler_params(*, mode: str = "compress") -> str:
    """Validate and normalize ``optical_leveler`` mode."""
    mode_key = str(mode).strip().lower()
    if mode_key not in OPTICAL_LEVELER_MODES:
        raise ValueError(
            f"optical_leveler mode must be 'compress' or 'limit', got {mode!r}"
        )
    return mode_key


def optical_leveler(
    buf: AudioBuffer,
    *,
    threshold_db: Annotated[
        float, Param(unit="dB", description="Optical leveler threshold")
    ] = -18.0,
    ratio: Annotated[
        float, Param(min=1.0, unit="ratio", description="Compression ratio")
    ] = 3.0,
    attack_ms: Annotated[
        float, Param(min=0.0, unit="ms", description="Opto cell attack time")
    ] = 10.0,
    release_ms: Annotated[
        float, Param(min=0.0, unit="ms", description="Fast initial release time")
    ] = 120.0,
    slow_release_ms: Annotated[
        float,
        Param(min=0.0, unit="ms", description="Program-dependent slow tail release"),
    ] = 1500.0,
    makeup_db: Annotated[
        float, Param(unit="dB", description="Output makeup gain")
    ] = 0.0,
    mode: Literal["compress", "limit"] = "compress",
    mix: Annotated[
        float, Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet parallel mix")
    ] = 1.0,
    harmonics: Annotated[
        float,
        Param(
            min=0.0,
            max=0.5,
            unit="ratio",
            description="Tube/transformer harmonic sheen",
        ),
    ] = 0.15,
    oversample: Annotated[
        int, Param(min=1, max=8, unit="x", description="Nonlinear oversampling factor")
    ] = 4,
) -> AudioBuffer:
    """Feedback optical leveler with two-stage program-dependent release.

    - ``mode='compress'`` uses ``ratio`` (soft 4 dB knee); ``mode='limit'``
      enforces a steeper brick-like ratio of at least 12:1 with fast attack.
    - The opto cell is modelled with two coupled envelope states: a fast
      release capacitor and a slow release capacitor. Mixed together they
      produce the characteristic fast initial release followed by a long
      program-dependent tail.
    - Small feedback-waveform asymmetry adds gentle even/odd harmonics before
      the make-up stage, and ``mix`` blends dry/wet parallel compression.
    """
    from scipy import signal

    factor = validate_oversample(oversample)
    mode_key = validate_optical_leveler_params(mode=mode)
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    if float(mix) <= 0.0:
        return AudioBuffer(buf.data.copy())
    n = buf.num_samples
    dry = buf.data.astype(np.float64)

    x = dry.copy()
    hop = 48  # 1 ms control blocks
    n_blocks = (n + hop - 1) // hop
    pad_len = n_blocks * hop - n
    abs_sig = np.maximum(np.abs(x[0]), np.abs(x[1])).astype(np.float64)
    if pad_len:
        abs_sig = np.pad(abs_sig, (0, pad_len))
    blk_peak = abs_sig.reshape(n_blocks, hop).max(axis=1)

    dt = hop / float(SAMPLE_RATE)
    eff_attack = float(attack_ms)
    eff_ratio = float(ratio)
    if mode_key == "limit":
        eff_ratio = max(eff_ratio, 12.0)
        eff_attack = min(eff_attack, 2.0)

    att = float(np.exp(-dt / max(1e-6, eff_attack * 0.001)))
    rel_fast = float(np.exp(-dt / max(1e-6, float(release_ms) * 0.001)))
    rel_slow = float(np.exp(-dt / max(1e-6, float(slow_release_ms) * 0.001)))
    # The detector observes the already-compressed output. Convert the desired
    # input/output slope into the feedback-domain slope (ratio - 1), and cap
    # each block's target gain reduction by the closed-loop steady-state bound
    # (1 - 1/ratio) so discrete 1-block feedback lag cannot overshoot at startup.
    slope = max(0.0, eff_ratio - 1.0)
    ff_slope = max(0.0, 1.0 - 1.0 / max(1.0, eff_ratio))
    knee_db = 4.0

    env_fast = 0.0
    env_slow = 0.0
    smooth_gr_db = 0.0
    prev_gain = 1.0
    gain_db_blk = np.empty(n_blocks, dtype=np.float64)

    for i in range(n_blocks):
        # Feedback detector: sidechain senses the *output* level from the
        # previous block's gain, giving opto-style program-dependent action.
        in_peak = float(blk_peak[i])
        det = in_peak * prev_gain
        if det > env_fast:
            env_fast = att * env_fast + (1.0 - att) * det
        else:
            env_fast = rel_fast * env_fast + (1.0 - rel_fast) * det
        if det > env_slow:
            env_slow = att * env_slow + (1.0 - att) * det
        else:
            env_slow = rel_slow * env_slow + (1.0 - rel_slow) * det

        # Two-stage release mix: fast component tracks quick dynamics while
        # the slow capacitor holds a long program-dependent tail.
        env = 0.62 * env_fast + 0.38 * env_slow
        lvl_db = 20.0 * np.log10(max(env, 1e-12))
        over = lvl_db - float(threshold_db)
        if over <= -knee_db * 0.5:
            target_gr = 0.0
        elif over < knee_db * 0.5:
            target_gr = -slope * ((over + knee_db * 0.5) ** 2) / (2.0 * knee_db)
        else:
            target_gr = -slope * over
        in_over = 20.0 * np.log10(max(in_peak, 1e-12)) - float(threshold_db)
        if in_over > -knee_db * 0.5:
            if in_over < knee_db * 0.5:
                max_gr = -ff_slope * ((in_over + knee_db * 0.5) ** 2) / (2.0 * knee_db)
            else:
                max_gr = -ff_slope * in_over
            target_gr = max(target_gr, max_gr)
        # Single smoothing stage only: the env followers above already ballistically
        # smooth with att/rel taus. Cascading a second same-tau smoother here made
        # the measured attack ~2x slower than labelled (Faust reference smooths once).
        smooth_gr_db = float(target_gr)
        gain_db_blk[i] = smooth_gr_db
        prev_gain = 10.0 ** (smooth_gr_db / 20.0)

    centers = (np.arange(n_blocks, dtype=np.float64) + 0.5) * hop
    gain_db = np.interp(np.arange(n, dtype=np.float64), centers, gain_db_blk)
    gain = np.power(10.0, (gain_db + float(makeup_db)) / 20.0)
    x = x * gain[np.newaxis, :]

    # Program-dependent subtle optical harmonic coloration (zero for silence).
    if harmonics and abs(float(harmonics)) > 1e-9:
        h = float(np.clip(harmonics, 0.0, 0.5))
        # Only colour where the opto cell is actively compressing.
        gr_norm = np.clip(np.abs(gain_db) / 12.0, 0.0, 1.0)
        pad = oversample_pad_length(n, factor)
        gr_padded = np.pad(gr_norm, (pad, pad), mode="reflect") if pad else gr_norm
        gr_x = np.arange(len(gr_padded), dtype=np.float64)

        h32 = np.float32(h)

        def _harmonics(sig: np.ndarray) -> np.ndarray:
            m_len = sig.shape[0]
            if factor == 1 or m_len == len(gr_padded):
                gr_up = gr_padded.astype(np.float32, copy=False)
            else:
                gr_up = np.interp(
                    np.arange(m_len, dtype=np.float64) / float(factor),
                    gr_x,
                    gr_padded,
                ).astype(np.float32)
            t_sig = np.tanh(sig)
            even = np.float32(0.15) * (t_sig * t_sig)
            return (
                h32
                * gr_up[:, np.newaxis]
                * (np.tanh(sig * np.float32(1.2)) - sig + even)
            )

        color = oversampled_process(
            x.astype(np.float32, copy=False),
            _harmonics,
            oversample=factor,
            frames_first=True,
        ).astype(np.float64, copy=False)
        # Remove DC locally with a 10 Hz one-pole blocker (steady-state initialized);
        # a whole-buffer mean subtraction leaves constant DC on silent tails.
        a_dc = float(np.exp(-2.0 * np.pi * 10.0 / float(SAMPLE_RATE)))
        zi = signal.lfilter_zi([1.0 - a_dc], [1.0, -a_dc])
        lp_color, _ = safe_lfilter(
            [1.0 - a_dc],
            [1.0, -a_dc],
            color,
            axis=1,
            zi=zi[:, np.newaxis] * color[:, :1],
        )
        color = color - lp_color
        x = x + color

    m = float(np.clip(mix, 0.0, 1.0))
    out = (1.0 - m) * dry + m * x
    if not np.all(np.isfinite(out)):
        out = np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=-1.0)
    return AudioBuffer(out.astype(np.float32))
