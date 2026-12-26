"""Unit tests for all 51 MIT-licensed Downspout audio FX, mixers, safety, spectral & analyzer processors."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from vibewhl.assembly.catalog import effect_catalog
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.errors import ParameterValidationError
from vibewhl.fx import (
    AmboFX,
    BassopsFX,
    BeardsFX,
    BoxFX,
    ChipperFX,
    ChoraleFX,
    DamianoFX,
    EMixFX,
    EnergiseFX,
    FrescoFX,
    GateFX,
    GlueFX,
    GristFX,
    GuardianFX,
    HeavyverbFX,
    HelterskelterFX,
    InfraFX,
    InterleaverFX,
    KeyframeFX,
    LadderFX,
    LightverbFX,
    LoopdelayFX,
    MouthFX,
    NamFX,
    OctetFX,
    OrbitFX,
    OrchidFX,
    PaunchladFX,
    PMixFX,
    PrimefoldFX,
    PrismFX,
    QuefrencyFX,
    QuneFX,
    ResonanceGardenFX,
    RiftFX,
    ScopeAnalyzer,
    ScopeResult,
    SieveFX,
    SilkenFX,
    SinevoxFX,
    SkreamFX,
    SpenseFX,
    SpindownFX,
    SplayFX,
    SpliffFX,
    TiltFX,
    TMixFX,
    TreatmentFX,
    TrioFX,
    VoxmodFX,
    WhirligigFX,
    ZmorphFX,
)

# All 51 Downspout Wave 5 processors with a secondary parameter dict for sensitivity testing
_ALL_51_PROCESSORS: list[tuple[str, type, dict[str, Any]]] = [
    # 1. Space & Time (17)
    ("AmboFX", AmboFX, {"space": 0.9, "mix": 0.8}),
    ("BoxFX", BoxFX, {"size": 0.85, "resonance": 0.85}),
    ("ChoraleFX", ChoraleFX, {"voices": 6, "depth_ms": 9.0}),
    ("FrescoFX", FrescoFX, {"brightness": 0.2, "mix": 0.8}),
    ("HeavyverbFX", HeavyverbFX, {"decay_s": 1.5, "mix": 0.85}),
    ("LightverbFX", LightverbFX, {"decay_s": 3.5, "mix": 0.8}),
    ("LoopdelayFX", LoopdelayFX, {"delay_l_ms": 60.0, "feedback": 0.75}),
    ("OrbitFX", OrbitFX, {"rate_hz": 2.5, "depth": 1.0}),
    ("OrchidFX", OrchidFX, {"shimmer": 0.85, "mix": 0.8}),
    ("ResonanceGardenFX", ResonanceGardenFX, {"root_hz": 330.0, "mix": 0.8}),
    ("RiftFX", RiftFX, {"delay_ms": 40.0, "pitch_l_st": 12.0}),
    ("SpenseFX", SpenseFX, {"width": 2.0, "diffusion": 0.9}),
    ("SpindownFX", SpindownFX, {"curve": 4.0, "min_speed": 0.02}),
    ("SplayFX", SplayFX, {"splay": 1.3, "haas_ms": 18.0}),
    ("TrioFX", TrioFX, {"tap1_ms": 25.0, "tap2_ms": 50.0, "tap3_ms": 75.0}),
    ("WhirligigFX", WhirligigFX, {"horn_rate_hz": 10.0, "depth": 1.0}),
    ("DamianoFX", DamianoFX, {"delay_ms": 45.0, "warmth": 0.9}),
    # 2. Filters & Spectral (17)
    ("BassopsFX", BassopsFX, {"sub_gain_db": 8.0, "crossover_hz": 240.0}),
    ("BeardsFX", BeardsFX, {"freq_hz": 320.0, "feedback": 0.8}),
    ("InfraFX", InfraFX, {"amount": 1.2, "sub_hz": 45.0}),
    ("InterleaverFX", InterleaverFX, {"group_size": 8, "depth": 1.0}),
    ("KeyframeFX", KeyframeFX, {"morph": 0.95}),
    ("LadderFX", LadderFX, {"cutoff_hz": 500.0, "resonance": 0.75}),
    ("MouthFX", MouthFX, {"vowel": 2.5, "shift": 1.3}),
    ("OctetFX", OctetFX, {"band3_db": 9.0, "band6_db": -9.0}),
    ("PrismFX", PrismFX, {"dispersion": 1.0, "tilt_db": -8.0}),
    ("QuefrencyFX", QuefrencyFX, {"cutoff_bin": 8, "fine_gain": 0.1}),
    ("QuneFX", QuneFX, {"midi_note": 69.0, "feedback": 0.85}),
    ("SieveFX", SieveFX, {"step_bins": 12, "duty": 0.25}),
    ("SinevoxFX", SinevoxFX, {"partials": 4}),
    ("TiltFX", TiltFX, {"tilt_db": -9.0}),
    ("VoxmodFX", VoxmodFX, {"ring_hz": 240.0, "ring_depth": 0.85}),
    ("ZmorphFX", ZmorphFX, {"morph": 0.9, "resonance": 0.85}),
    ("SilkenFX", SilkenFX, {"deharsh": 0.95, "sheen_db": 8.0}),
    # 3. Distortion, Dynamics, Safety, Mixers & Analyzers (17)
    ("ChipperFX", ChipperFX, {"bits": 4.0, "downsample": 10}),
    ("EnergiseFX", EnergiseFX, {"excite": 0.95, "punch": 0.9}),
    ("GateFX", GateFX, {"threshold_db": -12.0, "range_db": -80.0}),
    ("GlueFX", GlueFX, {"threshold_db": -30.0, "ratio": 8.0}),
    ("GristFX", GristFX, {"drive": 10.0, "grit": 0.9}),
    ("GuardianFX", GuardianFX, {"ceiling_db": -12.0}),
    ("HelterskelterFX", HelterskelterFX, {"drive": 9.0, "chaos": 0.95}),
    ("NamFX", NamFX, {"model": "high_gain_5150", "drive": 2.5}),
    ("PaunchladFX", PaunchladFX, {"fatness": 0.95, "warmth": 0.9}),
    ("PrimefoldFX", PrimefoldFX, {"folds": 5.5, "drive": 3.5}),
    ("SkreamFX", SkreamFX, {"drive": 12.0, "tone_hz": 1400.0}),
    ("SpliffFX", SpliffFX, {"low_drive": 6.0, "mid_drive": 8.0}),
    ("TreatmentFX", TreatmentFX, {"lp_hz": 1600.0, "saturation": 0.9}),
    ("EMixFX", EMixFX, {"balance": 0.75, "gain_db": -6.0}),
    ("PMixFX", PMixFX, {"mid_db": -6.0, "side_db": 6.0, "width": 1.8}),
    ("TMixFX", TMixFX, {"low_db": 6.0, "high_db": -6.0}),
    ("ScopeAnalyzer", ScopeAnalyzer, {"trace_points": 64}),
]


def _make_test_signal(duration_s: float = 0.25) -> AudioBuffer:
    n = round(duration_s * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    env = np.exp(-2.5 * t) * (0.3 + 0.7 * np.sin(2.0 * math.pi * 4.0 * t) ** 2)
    left = (
        0.35 * np.sin(2.0 * math.pi * 110.0 * t)
        + 0.25 * np.sin(2.0 * math.pi * 440.0 * t)
        + 0.18 * np.sin(2.0 * math.pi * 2400.0 * t)
        + 0.10 * np.sin(2.0 * math.pi * 6200.0 * t)
    ) * env
    right = (
        0.32 * np.sin(2.0 * math.pi * 110.0 * t + 0.4)
        + 0.22 * np.sin(2.0 * math.pi * 554.37 * t)
        + 0.16 * np.sin(2.0 * math.pi * 3100.0 * t)
        + 0.10 * np.sin(2.0 * math.pi * 7400.0 * t)
    ) * env
    return AudioBuffer(np.vstack([left, right]).astype(np.float32))


def test_downspout_fx_count_and_catalog_registration() -> None:
    """All 51 Downspout FX processors are registered in effect_catalog()."""
    assert len(_ALL_51_PROCESSORS) == 51
    ec = effect_catalog()
    assert len(ec) >= 271
    for name, cls, _ in _ALL_51_PROCESSORS:
        assert name in ec, f"{name} missing from effect_catalog()"
        entry = ec[name]
        assert entry["description"], f"{name} missing catalog description"
        specs = cls.parameter_specs()
        assert isinstance(specs, dict) and len(specs) >= 1


@pytest.mark.parametrize(
    ("name", "cls", "alt_kwargs"),
    _ALL_51_PROCESSORS,
    ids=[item[0] for item in _ALL_51_PROCESSORS],
)
def test_downspout_fx_contract_determinism_and_sensitivity(
    name: str, cls: type, alt_kwargs: dict[str, Any]
) -> None:
    """Every Downspout FX returns finite deterministic (2, N) float32 48 kHz audio and responds to params."""
    buf = _make_test_signal(0.25)
    fx = cls()
    out1 = fx.process(buf)
    out2 = fx(buf)

    assert isinstance(out1, AudioBuffer)
    assert out1.data.shape == buf.data.shape
    assert out1.data.dtype == np.float32
    assert out1.sample_rate == SAMPLE_RATE
    assert np.all(np.isfinite(out1.data)), f"{name} produced non-finite output"
    assert float(np.max(np.abs(out1.data))) > 1e-4, f"{name} produced silent output"
    np.testing.assert_array_equal(out1.data, out2.data)

    # Empty buffer handling
    empty = fx.process(AudioBuffer.silence(0))
    assert empty.num_samples == 0

    # Parameter sensitivity
    fx_alt = cls(**alt_kwargs)
    if name == "ScopeAnalyzer":
        res1 = fx.analyze(buf)
        res2 = fx_alt.analyze(buf)
        assert len(res1.waveform_l) != len(res2.waveform_l)
    else:
        out_alt = fx_alt.process(buf)
        assert np.all(np.isfinite(out_alt.data))
        diff = float(np.max(np.abs(out1.data - out_alt.data)))
        assert diff > 1e-5, (
            f"{name} output did not change under alt_kwargs={alt_kwargs}"
        )


def test_guardian_fx_brickwall_ceiling_and_dc_nan_guard() -> None:
    """GuardianFX sanitizes NaN/Inf, blocks DC offset, and strictly enforces ceiling_db."""
    from types import SimpleNamespace

    n = 4800
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    hot = 4.0 * np.sin(2.0 * math.pi * 440.0 * t) + 0.75  # loud + DC offset
    raw = np.vstack([hot, hot]).astype(np.float32)
    buf = AudioBuffer(raw)

    ceiling_db = -3.0
    ceiling_lin = 10.0 ** (ceiling_db / 20.0)
    out = GuardianFX(ceiling_db=ceiling_db).process(buf)
    assert np.all(np.isfinite(out.data))
    assert float(np.max(np.abs(out.data))) <= ceiling_lin + 1e-5
    # DC offset substantially attenuated in the steady-state tail
    assert abs(float(np.mean(out.data[:, n // 2 :]))) < 0.08

    # Also verify NaN/Inf sanitization when presented with corrupted sample data
    corrupt = raw.copy()
    corrupt[0, 10] = np.nan
    corrupt[1, 20] = np.inf
    corrupt_buf = SimpleNamespace(data=corrupt, num_samples=n, sample_rate=SAMPLE_RATE)
    guarded = GuardianFX(ceiling_db=ceiling_db).process(corrupt_buf)  # type: ignore[arg-type]
    assert np.all(np.isfinite(guarded.data))
    assert float(np.max(np.abs(guarded.data))) <= ceiling_lin + 1e-5


def test_nam_fx_factory_models_and_json_weights(tmp_path: Path) -> None:
    """NamFX supports all 4 factory amp models and custom JSON weight loading."""
    buf = _make_test_signal(0.15)
    outputs = {}
    for model in ("clean_twin", "crunch_plex", "high_gain_5150", "warm_bass"):
        out = NamFX(model=model, bass_db=2.0, mid_db=-1.0, treble_db=3.0).process(buf)
        assert np.all(np.isfinite(out.data))
        outputs[model] = out.data
    assert not np.allclose(outputs["clean_twin"], outputs["high_gain_5150"])

    # Custom JSON weights
    weights_file = tmp_path / "custom_amp.json"
    weights_file.write_text(
        json.dumps(
            {
                "w1": [2.5, -1.8, 3.1, 0.9],
                "b1": [0.15, -0.05, 0.25, 0.0],
                "w2": [0.45, -0.35, 0.4, 0.2],
                "b2": [0.0],
            }
        ),
        encoding="utf-8",
    )
    custom_out = NamFX(weights_json=str(weights_file)).process(buf)
    assert np.all(np.isfinite(custom_out.data))
    assert float(np.max(np.abs(custom_out.data))) > 1e-3

    with pytest.raises(ParameterValidationError):
        NamFX(model="nonexistent_amp")


def test_scope_analyzer_metrics_and_passthrough() -> None:
    """ScopeAnalyzer returns accurate ScopeResult metrics and passes audio through unchanged."""
    n = 4800
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    sine = (0.5 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)

    mono_buf = AudioBuffer(np.vstack([sine, sine]))
    inv_buf = AudioBuffer(np.vstack([sine, -sine]))

    scope = ScopeAnalyzer(trace_points=64)
    res_mono = scope.analyze(mono_buf)
    res_inv = scope.analyze(inv_buf)

    assert isinstance(res_mono, ScopeResult)
    assert res_mono.peak_l == pytest.approx(0.5, abs=0.01)
    assert res_mono.rms_l == pytest.approx(0.5 / math.sqrt(2.0), abs=0.01)
    assert res_mono.crest_factor_db == pytest.approx(3.01, abs=0.15)
    assert res_mono.stereo_correlation == pytest.approx(1.0, abs=1e-3)
    assert res_inv.stereo_correlation == pytest.approx(-1.0, abs=1e-3)
    assert len(res_mono.waveform_l) == 64
    assert res_mono.num_samples == n
    assert res_mono.sample_rate == SAMPLE_RATE
    summary = scope.summary(mono_buf)
    assert summary["num_samples"] == n
    assert len(summary["waveform_r"]) == 64

    # Pass-through process() preserves audio
    passed = scope.process(mono_buf)
    np.testing.assert_allclose(passed.data, mono_buf.data, atol=1e-6)


def test_downspout_fx_parameter_validation_errors() -> None:
    """Out-of-range or non-finite parameters raise typed ParameterValidationError."""
    with pytest.raises(ParameterValidationError):
        AmboFX(decay_s=float("nan"))
    with pytest.raises(ParameterValidationError):
        LadderFX(cutoff_hz=-10.0)
    with pytest.raises(ParameterValidationError):
        ChipperFX(downsample=0)
    with pytest.raises(ParameterValidationError):
        GuardianFX(ceiling_db=3.0)
    with pytest.raises(ParameterValidationError):
        ScopeAnalyzer(trace_points=2)


def test_quefrency_fx_energy_stabilization_and_no_runaway_gain() -> None:
    """Item 6: QuefrencyFX stays finite and bounded for gains up to 2.0, preserves silence, unity, and impulse."""
    n = 16384
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    sig = 0.35 * np.sin(2.0 * np.pi * 220.0 * t) + 0.2 * np.sin(2.0 * np.pi * 660.0 * t)
    buf = AudioBuffer(np.stack([sig, sig]).astype(np.float32))
    in_rms = float(np.sqrt(np.mean(buf.data**2)))

    # Sweeping envelope_gain and fine_gain across [0.0, 2.0] including 1.5 and 2.0
    for env_g in (0.0, 0.5, 1.0, 1.5, 2.0):
        for fine_g in (0.0, 0.5, 1.0, 1.5, 2.0):
            out = QuefrencyFX(envelope_gain=env_g, fine_gain=fine_g).process(buf)
            assert np.all(np.isfinite(out.data))
            peak = float(np.max(np.abs(out.data)))
            assert peak < 5.0, f"Runaway peak {peak} for env={env_g}, fine={fine_g}"

    # Silence stays strictly zero
    silent = AudioBuffer(np.zeros((2, 8192), dtype=np.float32))
    silent_out = QuefrencyFX(envelope_gain=2.0, fine_gain=2.0).process(silent)
    assert float(np.max(np.abs(silent_out.data))) == 0.0

    # Unity (1.0, 1.0) preserves RMS energy closely
    unity_out = QuefrencyFX(envelope_gain=1.0, fine_gain=1.0).process(buf)
    unity_rms = float(np.sqrt(np.mean(unity_out.data**2)))
    assert unity_rms == pytest.approx(in_rms, rel=0.25)

    # Delayed impulse has zero energy well before the impulse window
    imp = np.zeros((2, 8192), dtype=np.float32)
    imp[:, 4096] = 0.8
    imp_out = QuefrencyFX(envelope_gain=1.5, fine_gain=1.5).process(AudioBuffer(imp))
    assert np.all(np.isfinite(imp_out.data))
    assert float(np.max(np.abs(imp_out.data[:, :2048]))) == 0.0


def test_namfx_weights_json_direct_python_and_bounds(tmp_path: Path) -> None:
    """Direct NamFX(weights_json=...) works for valid files and rejects non-regular or >10 MiB files."""
    import json
    import os

    n = 1024
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    sig = 0.25 * np.sin(2.0 * np.pi * 220.0 * t)
    buf = AudioBuffer(np.stack([sig, sig]).astype(np.float32))

    # 1. Valid bounded JSON weights load cleanly for direct Python callers
    weights_path = tmp_path / "custom_nam.json"
    weights_path.write_text(
        json.dumps(
            {
                "w1": [1.5, -1.1, 2.0, 0.7],
                "b1": [0.05, -0.05, 0.1, 0.0],
                "w2": [0.45, -0.35, 0.3, 0.2],
                "b2": [0.0],
            }
        ),
        encoding="utf-8",
    )
    out = NamFX(weights_json=str(weights_path)).process(buf)
    assert np.all(np.isfinite(out.data))
    assert float(np.max(np.abs(out.data))) > 1e-3

    # 2. Oversized (> 10 MiB) regular file rejected before reading
    oversized_path = tmp_path / "oversized_nam.json"
    with oversized_path.open("wb") as fh:
        fh.seek(10 * 1024 * 1024)
        fh.write(b"x")
    with pytest.raises(ParameterValidationError, match="exceeds maximum allowed size"):
        NamFX(weights_json=str(oversized_path)).process(buf)

    # 3. Non-regular files (directory and POSIX FIFO) rejected immediately without blocking
    with pytest.raises(ParameterValidationError, match="regular file"):
        NamFX(weights_json=str(tmp_path)).process(buf)

    fifo_path = tmp_path / "nam_fifo"
    os.mkfifo(fifo_path)
    with pytest.raises(ParameterValidationError, match="regular file"):
        NamFX(weights_json=str(fifo_path)).process(buf)
