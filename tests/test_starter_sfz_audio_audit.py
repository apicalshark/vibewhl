"""Deterministic offline audio quality audit for bundled starter SFZ patches.

Verifies:
1. All 19 pitched starter SFZ patches render MIDI note 60 (C4, 261.63 Hz) within
   ±25 cents across every defined velocity region.
2. Velocity-split patches (piano, slap_bass, steel_guitar, violin) exhibit no
   pitch jump (>= 25 cents) across velocity layer boundaries.
3. All bundled starter SFZ samples and rendered outputs maintain healthy stereo
   correlation and mono sum compatibility, with spiccato_strings strictly
   positive (corr > 0.0, mono loss < 3.0 dB).
4. Regression checks confirming that breaking pitch_keycenter or inverting a
   stereo channel reliably triggers audit failures.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import soundfile as sf

from vibewhl.assets import get_starter_sfz, list_starter_sfz
from vibewhl.core.timeline import NoteEvent, Timeline
from vibewhl.instruments.sfz import SFZInstrument

C4_MIDI = 60
C4_HZ = 261.6255653005986
MAX_PITCH_ERROR_CENTS = 25.0
MAX_VELOCITY_JUMP_CENTS = 25.0
NON_PITCHED_STARTER_SFZ = frozenset({"air_shimmer_fx", "drum_kit"})


def _estimate_fundamental_hz(
    y: np.ndarray,
    sr: int,
    fmin: float = 100.0,
    fmax: float = 1200.0,
) -> float:
    """Estimate fundamental frequency (Hz) using a pure-NumPy harmonic comb."""
    peak = float(np.max(np.abs(y)))
    if peak < 1e-6:
        return 0.0
    above = np.where(np.abs(y) > peak * 0.05)[0]
    start = int(above[0])
    if len(y) - start > int(sr * 0.25):
        start += int(sr * 0.04)
    end = min(len(y), start + int(sr * 0.65))
    seg = y[start:end].astype(np.float64)
    seg -= np.mean(seg)

    nfft = 65536
    win = np.hanning(len(seg))
    mag = np.abs(np.fft.rfft(seg * win, n=nfft))
    mag_norm = mag / (np.max(mag) + 1e-12)

    # Dilate by +/-2 bins (~1.5 Hz) to tolerate slight vibrato or inharmonicity
    padded = np.pad(mag_norm, 2, mode="edge")
    mag_local = np.maximum.reduce([padded[i : i + len(mag_norm)] for i in range(5)])

    df = sr / nfft
    k_min = max(1, math.floor(fmin / df))
    k_max = min(len(mag_norm) - 1, math.ceil(fmax / df))
    ks = np.arange(k_min, k_max + 1)

    score = np.zeros_like(ks, dtype=np.float64)
    weights = (1.0, 0.85, 0.72, 0.60, 0.50, 0.42)
    for h, w in enumerate(weights, start=1):
        idx = ks * h
        valid = idx < len(mag_local)
        score[valid] += w * mag_local[idx[valid]]

    best_i = int(np.argmax(score))
    k_best = int(ks[best_i])

    # Reject pure 2-partial sub-octave lock (weak f0, strong 2*f0, negligible 3*f0 & 4*f0)
    if (
        4 * k_best < len(mag_local)
        and mag_local[k_best] < 0.6 * mag_local[2 * k_best]
        and mag_local[3 * k_best] < 0.1
        and mag_local[4 * k_best] < 0.1
    ):
        k_best *= 2

    # Parabolic peak refinement on the strongest harmonic divided by harmonic index
    best_val = 0.0
    best_freq = k_best * df
    for h in range(1, 5):
        center = k_best * h
        lo = max(1, center - 4 * h)
        hi = min(len(mag_norm) - 2, center + 4 * h)
        if lo >= hi:
            continue
        k_pk = lo + int(np.argmax(mag_norm[lo : hi + 1]))
        val = float(mag_norm[k_pk])
        if val > best_val:
            y0, y1, y2 = mag_norm[k_pk - 1], mag_norm[k_pk], mag_norm[k_pk + 1]
            denom = y0 - 2.0 * y1 + y2
            delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
            best_val = val
            best_freq = (k_pk + delta) * df / h

    return best_freq


def _cents_error(measured_hz: float, target_hz: float = C4_HZ) -> float:
    """Return signed pitch error in cents relative to target_hz."""
    if measured_hz <= 0.0:
        return float("inf")
    return 1200.0 * math.log2(measured_hz / target_hz)


def _stereo_phase_metrics(stereo_2n: np.ndarray) -> tuple[float, float]:
    """Return (pearson_corr, mono_sum_loss_db) for a (2, N) stereo array."""
    left = stereo_2n[0].astype(np.float64)
    right = stereo_2n[1].astype(np.float64)
    std_l = float(np.std(left))
    std_r = float(np.std(right))
    if std_l < 1e-12 or std_r < 1e-12:
        corr = 1.0
    else:
        corr = float(
            np.mean((left - np.mean(left)) * (right - np.mean(right))) / (std_l * std_r)
        )
    rms_stereo = math.sqrt(0.5 * (float(np.mean(left**2)) + float(np.mean(right**2))))
    mono = 0.5 * (left + right)
    rms_mono = math.sqrt(float(np.mean(mono**2)))
    mono_loss_db = 20.0 * math.log10((rms_mono + 1e-12) / (rms_stereo + 1e-12))
    return corr, mono_loss_db


def _render_single_note(
    inst: SFZInstrument,
    pitch: int = C4_MIDI,
    velocity: int = 80,
) -> tuple[np.ndarray, int]:
    tl = Timeline(bpm=120.0)
    buf = inst.render(
        [NoteEvent(pitch=pitch, start_beat=0.0, duration_beats=1.5, velocity=velocity)],
        timeline=tl,
        duration_beats=1.5,
        tail_seconds=0.0,
    )
    return buf.data, buf.sample_rate


def _assert_region_pitch_in_tune(
    inst: SFZInstrument,
    name: str,
    region_idx: int,
    velocity: int,
) -> float:
    data, sr = _render_single_note(inst, pitch=C4_MIDI, velocity=velocity)
    mono = data.mean(axis=0)
    f0 = _estimate_fundamental_hz(mono, sr)
    err = _cents_error(f0, C4_HZ)
    region = inst.regions[region_idx]
    assert abs(err) <= MAX_PITCH_ERROR_CENTS, (
        f"Starter SFZ '{name}' region {region_idx} ({region.sample.name}, "
        f"pitch_keycenter={region.pitch_keycenter}, tune={region.tune_cents}, vel={velocity}) "
        f"rendered C4 at {f0:.2f} Hz ({err:+.1f} cents, limit +/-{MAX_PITCH_ERROR_CENTS}c)"
    )
    return err


def _assert_stereo_phase_healthy(
    stereo_2n: np.ndarray,
    label: str,
    *,
    min_corr: float = -0.35,
    min_mono_loss_db: float = -6.0,
) -> tuple[float, float]:
    corr, mono_loss_db = _stereo_phase_metrics(stereo_2n)
    assert corr > min_corr, (
        f"{label} failed stereo correlation check: corr={corr:+.4f} (min > {min_corr:+.2f})"
    )
    assert mono_loss_db > min_mono_loss_db, (
        f"{label} failed mono sum compatibility check: mono_loss={mono_loss_db:+.2f} dB "
        f"(min > {min_mono_loss_db:+.2f} dB)"
    )
    return corr, mono_loss_db


def test_all_pitched_starter_sfz_patches_render_c4_in_tune() -> None:
    pitched_patches = [
        name for name in list_starter_sfz() if name not in NON_PITCHED_STARTER_SFZ
    ]
    assert len(pitched_patches) == 19

    for name in pitched_patches:
        inst = SFZInstrument(get_starter_sfz(name))
        assert inst.regions, f"Starter SFZ '{name}' has no regions"
        for idx, region in enumerate(inst.regions):
            vel = max(1, min(127, (region.lovel + region.hivel) // 2))
            _assert_region_pitch_in_tune(inst, name, idx, vel)


@pytest.mark.parametrize(
    ("patch_name", "vel_low", "vel_high"),
    [
        ("piano", 95, 96),
        ("slap_bass", 90, 91),
        ("steel_guitar", 85, 86),
        ("steel_guitar", 112, 113),
        ("violin", 105, 106),
    ],
)
def test_velocity_split_starter_sfz_patches_have_no_pitch_jump(
    patch_name: str,
    vel_low: int,
    vel_high: int,
) -> None:
    inst = SFZInstrument(get_starter_sfz(patch_name))
    data_lo, sr_lo = _render_single_note(inst, pitch=C4_MIDI, velocity=vel_low)
    data_hi, sr_hi = _render_single_note(inst, pitch=C4_MIDI, velocity=vel_high)

    f0_lo = _estimate_fundamental_hz(data_lo.mean(axis=0), sr_lo)
    f0_hi = _estimate_fundamental_hz(data_hi.mean(axis=0), sr_hi)
    err_lo = _cents_error(f0_lo, C4_HZ)
    err_hi = _cents_error(f0_hi, C4_HZ)
    jump_cents = abs(err_hi - err_lo)

    assert abs(err_lo) <= MAX_PITCH_ERROR_CENTS, (
        f"{patch_name} vel={vel_low} out of tune: {f0_lo:.2f} Hz ({err_lo:+.1f}c)"
    )
    assert abs(err_hi) <= MAX_PITCH_ERROR_CENTS, (
        f"{patch_name} vel={vel_high} out of tune: {f0_hi:.2f} Hz ({err_hi:+.1f}c)"
    )
    assert jump_cents < MAX_VELOCITY_JUMP_CENTS, (
        f"{patch_name} pitch jumped by {jump_cents:.1f} cents across velocity "
        f"{vel_low} ({f0_lo:.2f} Hz) -> {vel_high} ({f0_hi:.2f} Hz)"
    )


def test_starter_sfz_stereo_phase_and_mono_compatibility() -> None:
    checked_samples: set[str] = set()
    for name in list_starter_sfz():
        inst = SFZInstrument(get_starter_sfz(name))
        is_spiccato = name == "spiccato_strings"
        min_corr = 0.0 if is_spiccato else -0.35
        min_loss = -3.0 if is_spiccato else -6.0

        for idx, region in enumerate(inst.regions):
            sample_key = str(region.sample.resolve())
            if sample_key not in checked_samples:
                checked_samples.add(sample_key)
                raw, _sr = sf.read(region.sample, dtype="float32", always_2d=True)
                if raw.shape[1] == 2:
                    _assert_stereo_phase_healthy(
                        raw.T,
                        f"raw sample {region.sample.name}",
                        min_corr=min_corr,
                        min_mono_loss_db=min_loss,
                    )

            pitch = region.lokey if name in NON_PITCHED_STARTER_SFZ else C4_MIDI
            vel = max(1, min(127, (region.lovel + region.hivel) // 2))
            rendered, _sr = _render_single_note(inst, pitch=pitch, velocity=vel)
            _assert_stereo_phase_healthy(
                rendered,
                f"rendered {name} region {idx}",
                min_corr=min_corr,
                min_mono_loss_db=min_loss,
            )


def test_audio_audit_detects_mistuned_keycenter_and_inverted_phase() -> None:
    # 1. Intentionally breaking pitch_keycenter must fail the pitch check
    piano = SFZInstrument(get_starter_sfz("piano"))
    piano.regions[1].pitch_keycenter = 60  # revert C3 layer to wrong keycenter
    with pytest.raises(AssertionError, match="rendered C4 at"):
        _assert_region_pitch_in_tune(piano, "piano", 1, velocity=110)

    # 2. Intentionally inverting a stereo channel must fail the phase check
    spiccato = SFZInstrument(get_starter_sfz("spiccato_strings"))
    rendered, _sr = _render_single_note(spiccato, pitch=C4_MIDI, velocity=80)
    inverted = rendered.copy()
    inverted[1] = -inverted[1]
    with pytest.raises(AssertionError, match="stereo correlation"):
        _assert_stereo_phase_healthy(
            inverted,
            "inverted spiccato_strings",
            min_corr=0.0,
            min_mono_loss_db=-3.0,
        )
