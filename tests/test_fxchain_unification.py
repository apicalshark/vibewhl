"""Tests for declarative FXStageDescriptor registry, 100% FXChain centralization,
eq3 band isolation, studio chain inspection, effect_catalog parity, and lossless presets.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Annotated, get_args, get_origin, get_type_hints

import numpy as np
import pytest
from scipy import signal

from vibewhl import SAMPLE_RATE, AudioBuffer, AutomationLane, FXChain, Timeline
from vibewhl.assembly.catalog import effect_catalog
from vibewhl.core.automation import AutomationPoint
from vibewhl.core.catalog import Param
from vibewhl.core.presets import Preset, load_preset, save_preset
from vibewhl.fx import chain as chain_mod
from vibewhl.fx.chain import FX_STAGE_REGISTRY, FXStage, FXStageDescriptor
from vibewhl.fx.presets import build_fx_chain_from_preset, preset_from_fx_chain
from vibewhl.fx.studio_chains import (
    GOAL_KNOB_NAMES,
    TRACK_CHAIN_PRESETS,
    get_track_chain,
    goal_knob,
)

ALL_56_PROCESSORS: tuple[str, ...] = (
    # 48 pre-existing FXChain stage processors
    "highpass",
    "lowpass",
    "peak_eq",
    "low_shelf",
    "high_shelf",
    "compressor",
    "chorus",
    "delay",
    "reverb",
    "distortion",
    "gain",
    "pitch_shift",
    "de_esser",
    "convolution_reverb",
    "mono_below",
    "stereo_width",
    "saturate",
    "ping_pong_delay",
    "tempo_delay",
    "eq3",
    "phaser",
    "bitcrusher",
    "tremolo",
    "flanger",
    "lofi",
    "resonant_filter",
    "bass_booster",
    "waveshaper",
    "slew_distortion",
    "lomm",
    "dispersion",
    "frequency_shifter",
    "stereo_matrix",
    "multitap_echo",
    "auto_pan",
    "tape_stop",
    "stutter_glitch",
    "trance_gate",
    "automated_filter",
    "hard_cut",
    "windowed",
    "dynamic_eq",
    "transient_shaper",
    "console_strip",
    "optical_leveler",
    "multiband_saturator",
    "shimmer_reverb",
    "supermassive_reverb",
    # 8 previously standalone-only processors
    "future_bass_wobble",
    "sidechain_duck",
    "parallel_saturate",
    "dynamic_vocal_pocket",
    "multiband_sidechain_duck",
    "master_bus",
    "ducked_dark_echo",
    "de_harsh_eq",
)


def _tone(freq_hz: float, duration: float = 0.5, amp: float = 0.3) -> AudioBuffer:
    n = round(duration * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    s = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return AudioBuffer(np.vstack([s, s]))


def _three_band_tone(duration: float = 1.0) -> AudioBuffer:
    n = round(duration * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    sig = (
        0.2 * np.sin(2.0 * np.pi * 80.0 * t)
        + 0.2 * np.sin(2.0 * np.pi * 1000.0 * t)
        + 0.2 * np.sin(2.0 * np.pi * 8000.0 * t)
    ).astype(np.float32)
    return AudioBuffer(np.vstack([sig, sig]))


def _band_power_db(buf: AudioBuffer, freq_hz: float) -> float:
    f, pxx = signal.welch(buf.data[0].astype(np.float64), fs=SAMPLE_RATE, nperseg=4096)
    idx = int(np.argmin(np.abs(f - freq_hz)))
    return float(10.0 * np.log10(max(float(pxx[idx]), 1e-18)))


# ------------------------------------------------------------------ 1. Registry & 100% Centralization


def test_declarative_registry_replaces_reflection_wrappers() -> None:
    assert hasattr(chain_mod, "FX_STAGE_REGISTRY")
    assert hasattr(chain_mod, "register_fx_stage")
    assert len(ALL_56_PROCESSORS) == 56
    for name in (*ALL_56_PROCESSORS, "parallel"):
        assert name in FX_STAGE_REGISTRY, f"{name} missing from FX_STAGE_REGISTRY"
        desc = FX_STAGE_REGISTRY[name]
        assert isinstance(desc, FXStageDescriptor)
        assert desc.name == name
        assert callable(desc.factory)
        assert callable(getattr(FXChain, name, None)), f"FXChain.{name} is not callable"


def test_all_56_processors_callable_on_fxchain_and_preserve_buffer_contract() -> None:
    tl = Timeline(bpm=120.0)
    src = _tone(440.0, duration=0.25)
    key = _tone(110.0, duration=0.25, amp=0.6)
    lane = AutomationLane([AutomationPoint(0.0, 200.0), AutomationPoint(0.5, 2000.0)])

    custom_calls: dict[str, dict[str, object]] = {
        "peak_eq": {"cutoff_hz": 1000.0, "gain_db": 3.0},
        "low_shelf": {"cutoff_hz": 120.0, "gain_db": 2.0},
        "high_shelf": {"cutoff_hz": 6000.0, "gain_db": 2.0},
        "stutter_glitch": {"start_beat": 0.0, "duration_beats": 0.25, "timeline": tl},
        "trance_gate": {"bpm": 120.0},
        "automated_filter": {"cutoff_lane": lane, "timeline": tl},
        "windowed": {
            "start_beat": 0.0,
            "end_beat": 0.25,
            "timeline": tl,
            "fn": FXChain().gain(-3.0),
        },
        "future_bass_wobble": {
            "segments": [(0.0, 0.5, 0.25, "sine", 200.0, 4000.0, 0.3)],
            "timeline": tl,
        },
        "hard_cut": {"cut_sec": 0.2},
        "tape_stop": {"start_sec": 0.1, "duration_sec": 0.1},
    }

    for name in ALL_56_PROCESSORS:
        chain = FXChain()
        kwargs = custom_calls.get(name, {})
        ret = getattr(chain, name)(**kwargs)
        assert ret is chain, f"FXChain.{name} must return self for fluent chaining"
        assert len(chain.stages) == 1, f"FXChain.{name} should append 1 stage"
        assert chain.stages[0].method_name == name
        assert chain.stages[0].name == name

        out = chain.process(src, sidechain_trigger=key)
        assert isinstance(out, AudioBuffer)
        assert out.data.dtype == np.float32
        assert out.data.ndim == 2 and out.data.shape[0] == 2
        assert out.sample_rate == SAMPLE_RATE
        assert np.isfinite(out.data).all(), (
            f"FXChain.{name} produced non-finite samples"
        )


# ------------------------------------------------------------------ 2. Restored Parameters


def test_restored_parameters_true_stereo_seed_and_mix() -> None:
    # 1. convolution_reverb(true_stereo=...)
    n = SAMPLE_RATE // 2
    left_imp = np.zeros((2, n), dtype=np.float32)
    left_imp[0, 100] = 0.8
    imp_buf = AudioBuffer(left_imp)

    ch_ts = FXChain().convolution_reverb(
        preset="tight_room", wet=0.5, dry=0.0, rt60_sec=0.3, true_stereo=True
    )
    ch_dm = FXChain().convolution_reverb(
        preset="tight_room", wet=0.5, dry=0.0, rt60_sec=0.3, true_stereo=False
    )
    assert ch_ts.stages[0].params["true_stereo"] is True
    assert ch_dm.stages[0].params["true_stereo"] is False

    out_ts = ch_ts.process(imp_buf)
    out_dm = ch_dm.process(imp_buf)
    # True stereo cross-feeds left impulse into right channel; dual-mono keeps right silent.
    assert float(np.max(np.abs(out_ts.data[1]))) > 1e-3
    assert float(np.max(np.abs(out_dm.data[1]))) < 1e-6

    # 2. lofi(seed=...)
    src = _tone(330.0, duration=0.25)
    out_seed_a1 = FXChain().lofi(wow=0.2, tone=0.5, noise=0.25, seed=101).process(src)
    out_seed_a2 = FXChain().lofi(wow=0.2, tone=0.5, noise=0.25, seed=101).process(src)
    out_seed_b = FXChain().lofi(wow=0.2, tone=0.5, noise=0.25, seed=202).process(src)
    assert np.array_equal(out_seed_a1.data, out_seed_a2.data)
    assert not np.array_equal(out_seed_a1.data, out_seed_b.data)

    # 3. console_strip(mix=...)
    ch_dry = FXChain().console_strip(low_db=6.0, ratio=4.0, mix=0.0)
    ch_wet = FXChain().console_strip(low_db=6.0, ratio=4.0, mix=1.0)
    ch_half = FXChain().console_strip(low_db=6.0, ratio=4.0, mix=0.5)
    assert ch_dry.stages[0].params["mix"] == 0.0
    assert ch_half.stages[0].params["mix"] == 0.5
    assert ch_half.stages[0].mix == 1.0  # slot mix stays independent of internal mix

    out_dry = ch_dry.process(src)
    out_wet = ch_wet.process(src)
    out_half = ch_half.process(src)
    assert np.array_equal(out_dry.data, src.data)
    assert not np.allclose(out_wet.data, src.data)
    assert np.allclose(out_half.data, 0.5 * src.data + 0.5 * out_wet.data, atol=1e-5)


# ------------------------------------------------------------------ 3. Sidechain Routing Context


def test_sidechain_stages_accept_explicit_or_context_trigger() -> None:
    target = _tone(440.0, duration=0.5, amp=0.3)
    key = _tone(100.0, duration=0.5, amp=0.7)

    for stage_name in (
        "sidechain_duck",
        "dynamic_vocal_pocket",
        "multiband_sidechain_duck",
    ):
        # Context trigger via FXChain.process(..., sidechain_trigger=key)
        ch_ctx = getattr(FXChain(), stage_name)(threshold_db=-30.0, ratio=6.0)
        out_ctx = ch_ctx.process(target, sidechain_trigger=key)
        assert out_ctx.rms_dbfs() < target.rms_dbfs() - 2.0, (
            f"{stage_name} did not duck with context key"
        )

        # Without trigger or context key -> clean bypass
        out_bypass = ch_ctx.process(target)
        assert np.array_equal(out_bypass.data, target.data)

        # Explicit trigger matches context trigger
        ch_exp = getattr(FXChain(), stage_name)(key, threshold_db=-30.0, ratio=6.0)
        out_exp = ch_exp.process(target)
        assert np.allclose(out_exp.data, out_ctx.data, atol=1e-5)


# ------------------------------------------------------------------ 4. eq3 Band Isolation Regression


def test_eq3_set_param_updates_only_targeted_band() -> None:
    src = _three_band_tone(duration=1.0)
    chain = FXChain().eq3(
        low_db=6.0, mid_db=0.0, high_db=-6.0, low_hz=250.0, high_hz=3500.0
    )
    assert len(chain.stages) == 1
    assert chain.stages[0].name == "eq3"

    base_out = chain.process(src)
    base_lo = _band_power_db(base_out, 80.0)
    base_mid = _band_power_db(base_out, 1000.0)
    base_hi = _band_power_db(base_out, 8000.0)

    # Update ONLY mid_db -> 1000 Hz drops sharply; 80 Hz and 8000 Hz remain intact.
    chain.set_stage_param("eq3", "mid_db", -12.0)
    mid_out = chain.process(src)
    assert _band_power_db(mid_out, 1000.0) < base_mid - 8.0
    assert abs(_band_power_db(mid_out, 80.0) - base_lo) < 1.0
    assert abs(_band_power_db(mid_out, 8000.0) - base_hi) < 1.0

    # Update ONLY high_db -> 8000 Hz rises sharply; 80 Hz and 1000 Hz remain intact.
    mid_lo = _band_power_db(mid_out, 80.0)
    mid_mid = _band_power_db(mid_out, 1000.0)
    chain.get_stage("eq3").set_param("high_db", 6.0)
    hi_out = chain.process(src)
    assert _band_power_db(hi_out, 8000.0) > base_hi + 8.0
    assert abs(_band_power_db(hi_out, 80.0) - mid_lo) < 1.0
    assert abs(_band_power_db(hi_out, 1000.0) - mid_mid) < 1.0


def test_eq3_modulate_param_preserves_other_bands() -> None:
    tl = Timeline(bpm=120.0)
    src = _three_band_tone(duration=1.0)  # 2 beats at 120 BPM
    lane = AutomationLane(
        [
            AutomationPoint(0.0, -12.0),
            AutomationPoint(1.0, -12.0),
            AutomationPoint(1.1, 6.0),
            AutomationPoint(2.0, 6.0),
        ]
    )
    chain = (
        FXChain()
        .eq3(low_db=6.0, mid_db=0.0, high_db=-6.0, low_hz=250.0, high_hz=3500.0)
        .modulate_param("eq3", "mid_db", lane, mode="replace", timeline=tl)
    )
    out = chain.process(src, timeline=tl)

    # Compare steady regions in first half (mid=-12 dB) vs second half (mid=+6 dB)
    first = AudioBuffer(out.data[:, 4800:20000])
    second = AudioBuffer(out.data[:, 28800:44000])
    in_first = AudioBuffer(src.data[:, 4800:20000])

    # Mid band moves by > 10 dB between halves
    assert _band_power_db(second, 1000.0) - _band_power_db(first, 1000.0) > 10.0
    # Low band remains boosted (~+6 dB vs input) and stable across both halves
    assert _band_power_db(first, 80.0) > _band_power_db(in_first, 80.0) + 3.0
    assert abs(_band_power_db(second, 80.0) - _band_power_db(first, 80.0)) < 1.5
    # High band remains cut (~-6 dB vs input) and stable across both halves
    assert _band_power_db(first, 8000.0) < _band_power_db(in_first, 8000.0) - 3.0
    assert abs(_band_power_db(second, 8000.0) - _band_power_db(first, 8000.0)) < 1.5


# ------------------------------------------------------------------ 5. Zero Opaque Lambdas in Studio Chains


def test_goal_knobs_and_channel_chains_have_zero_lambdas_and_export_cleanly() -> None:
    for knob in GOAL_KNOB_NAMES:
        ch = goal_knob(knob, 0.65, bpm=128.0)
        assert len(ch.stages) > 0
        for st in ch.stages:
            assert st.name != "<lambda>", f"goal_knob('{knob}') emitted opaque lambda"
            assert st.method_name in FX_STAGE_REGISTRY, (
                f"{st.method_name} not registered"
            )
        preset = preset_from_fx_chain(ch, name=f"knob_{knob}")
        rebuilt = build_fx_chain_from_preset(preset)
        assert [s.method_name for s in rebuilt.stages] == [
            s.method_name for s in ch.stages
        ]

    for preset_name in sorted(TRACK_CHAIN_PRESETS):
        ch = get_track_chain(preset_name, bpm=128.0)
        assert len(ch.stages) > 0
        for st in ch.stages:
            assert st.name != "<lambda>", (
                f"get_track_chain('{preset_name}') emitted opaque lambda"
            )
            assert st.method_name in FX_STAGE_REGISTRY, (
                f"{st.method_name} not registered"
            )
        preset = preset_from_fx_chain(ch, name=f"chan_{preset_name}")
        rebuilt = build_fx_chain_from_preset(preset)
        assert [s.method_name for s in rebuilt.stages] == [
            s.method_name for s in ch.stages
        ]


# ------------------------------------------------------------------ 6. effect_catalog() Parity


def test_effect_catalog_has_all_56_processors_builders_and_zero_duplicates() -> None:
    cat = effect_catalog()

    # All 56 processors + parallel registered as fx_chain_stage
    for name in (*ALL_56_PROCESSORS, "parallel"):
        assert name in cat, f"{name} missing from effect_catalog()"
        assert cat[name]["kind"] == "fx_chain_stage"
        assert cat[name]["description"]

    # #62 standalone:* entries remain preserved when include_standalone=True
    cat_with_standalone = effect_catalog(include_standalone=True)
    assert "standalone:master_bus" in cat_with_standalone
    assert cat_with_standalone["standalone:master_bus"]["kind"] == "standalone"

    # Studio chain builders included with full preset lists
    assert "goal_knob" in cat
    assert cat["goal_knob"]["kind"] == "studio_chain_builder"
    assert set(cat["goal_knob"]["presets"]) == set(GOAL_KNOB_NAMES)

    assert "get_track_chain" in cat
    assert cat["get_track_chain"]["kind"] == "studio_chain_builder"
    assert set(cat["get_track_chain"]["presets"]) == set(TRACK_CHAIN_PRESETS)

    # Parameter ranges from FXStageDescriptor are surfaced
    comp_params = {p["name"]: p for p in cat["compressor"]["parameters"]}
    assert list(comp_params["threshold_db"]["range"]) == [-60.0, 0.0]
    assert "enabled" not in comp_params
    assert "stage_mix" not in comp_params

    eq3_params = {p["name"]: p for p in cat["eq3"]["parameters"]}
    assert list(eq3_params["mid_db"]["range"]) == [-24.0, 24.0]


# ------------------------------------------------------------------ 7. Lossless Preset Round-Trip


def test_preset_from_fx_chain_roundtrip_preserves_order_params_enabled_and_mix(
    tmp_path: Path,
) -> None:
    chain = (
        FXChain()
        .highpass(90.0)
        .eq3(low_db=2.0, mid_db=-3.0, high_db=1.5, low_hz=220.0, high_hz=4000.0)
        .dynamic_vocal_pocket(threshold_db=-26.0, ratio=3.5)
        .convolution_reverb(preset="tight_room", wet=0.25, dry=1.0, true_stereo=True)
        .console_strip(low_db=1.5, warmth=0.2, mix=0.75, stage_mix=0.8)
        .lofi(wow=0.2, tone=0.6, noise=0.1, mix=0.5, seed=77, enabled=False)
        .delay(delay_seconds=0.12, feedback=0.3, mix=0.25, stage_mix=0.5)
        .parallel([FXChain().gain(-4.0), None], weights=[0.4, 0.6], mix=0.7)
    )
    chain.set_enabled("highpass", False)
    chain.set_mix("eq3", 0.65)

    preset = preset_from_fx_chain(
        chain, name="Studio Vocal Strip", tags=["vocal", "studio"]
    )
    assert preset.kind == "fx_chain"
    assert len(preset.effects) == len(chain.stages)

    path = save_preset(preset, tmp_path / "vocal_strip.json")
    loaded = load_preset(path)
    rebuilt = build_fx_chain_from_preset(loaded)

    assert len(rebuilt.stages) == len(chain.stages)
    for orig, rec in zip(chain.stages, rebuilt.stages, strict=True):
        assert rec.method_name == orig.method_name
        assert rec.enabled == orig.enabled
        assert rec.mix == pytest.approx(orig.mix)
        if orig.method_name != "parallel":
            assert rec.params == orig.params

    # Audio output matches bit-identically (within float32 tolerance), including sidechain context!
    src = _three_band_tone(duration=0.3)
    vocal_key = _tone(300.0, duration=0.3, amp=0.5)
    out_orig = chain.process(src, sidechain_trigger=vocal_key)
    out_rebuilt = rebuilt.process(src, sidechain_trigger=vocal_key)
    assert np.allclose(out_orig.data, out_rebuilt.data, atol=1e-5)


def test_legacy_preset_json_without_enabled_or_mix_loads_with_defaults(
    tmp_path: Path,
) -> None:
    legacy = {
        "name": "Legacy Strip",
        "kind": "fx_chain",
        "effects": [
            {"type": "highpass", "params": {"cutoff_hz": 100.0}},
            {"type": "lofi", "params": {"wow": 0.3, "tone": 0.5, "noise": 0.1}},
        ],
    }
    p = tmp_path / "legacy.json"
    p.write_text(json.dumps(legacy), encoding="utf-8")
    loaded = load_preset(p)
    assert isinstance(loaded, Preset)
    assert loaded.effects[0].enabled is True
    assert loaded.effects[0].mix == 1.0
    rebuilt = build_fx_chain_from_preset(loaded)
    assert len(rebuilt.stages) == 2
    assert rebuilt.stages[0].enabled is True
    assert rebuilt.stages[0].mix == 1.0


def test_preset_from_fx_chain_rejects_unregistered_lambda_stage() -> None:
    ch = FXChain().add_stage(lambda b: b)
    with pytest.raises(ValueError, match="unregistered"):
        preset_from_fx_chain(ch)


# ------------------------------------------------------------------ 8. Helper Consolidation Regressions


def test_process_stage_wet_respects_supports_sidechain_context_flag() -> None:
    src = _tone(440.0, duration=0.1, amp=0.4)
    key = _tone(110.0, duration=0.1, amp=0.8)

    disabled_name = "_test_custom_no_sidechain_context"
    enabled_name = "_test_custom_with_sidechain_context"
    disabled_factory_calls: list[dict[str, object]] = []
    enabled_factory_calls: list[dict[str, object]] = []

    def _disabled_factory(params: dict[str, object]) -> tuple[object, bool]:
        disabled_factory_calls.append(dict(params))
        return (lambda buf: AudioBuffer(buf.data * 0.25)), False

    def _enabled_factory(params: dict[str, object]) -> tuple[object, bool]:
        enabled_factory_calls.append(dict(params))
        scale = 0.25 if params.get("trigger") is not None else 1.0
        return (lambda buf: AudioBuffer(buf.data * scale)), False

    try:
        chain_mod.register_fx_stage(
            FXStageDescriptor(
                name=disabled_name,
                factory=_disabled_factory,
                defaults={"trigger": None},
                supports_sidechain_context=False,
                sidechain_param="trigger",
            )
        )
        chain_mod.register_fx_stage(
            FXStageDescriptor(
                name=enabled_name,
                factory=_enabled_factory,
                defaults={"trigger": None},
                supports_sidechain_context=True,
                sidechain_param="trigger",
            )
        )

        disabled_stage = FXStage(
            processor=lambda buf: AudioBuffer(buf.data * 0.5),
            is_plugin=False,
            name=disabled_name,
            method_name=disabled_name,
            params={"trigger": None},
        )
        chain = FXChain()
        wet_out = chain._process_stage_wet(disabled_stage, src, sidechain_trigger=key)
        stage_out = chain._process_stage(disabled_stage, src, sidechain_trigger=key)
        assert disabled_factory_calls == []
        assert np.allclose(wet_out.data, src.data * 0.5, atol=1e-6)
        assert np.allclose(stage_out.data, src.data * 0.5, atol=1e-6)

        enabled_stage = FXStage(
            processor=lambda buf: AudioBuffer(buf.data.copy()),
            is_plugin=False,
            name=enabled_name,
            method_name=enabled_name,
            params={"trigger": None},
            mix=0.5,
        )
        wet_bound = chain._process_stage_wet(enabled_stage, src, sidechain_trigger=key)
        stage_bound = chain._process_stage(enabled_stage, src, sidechain_trigger=key)
        assert len(enabled_factory_calls) == 2
        assert all(call["trigger"] is key for call in enabled_factory_calls)
        assert np.allclose(wet_bound.data, src.data * 0.25, atol=1e-6)
        assert np.allclose(
            stage_bound.data, 0.5 * src.data + 0.5 * (src.data * 0.25), atol=1e-6
        )
    finally:
        FX_STAGE_REGISTRY.pop(disabled_name, None)
        FX_STAGE_REGISTRY.pop(enabled_name, None)


def test_dual_stage_descriptors_class_vs_instance_and_fresh_chains() -> None:
    # Bound class descriptors must create a fresh FXChain on every call.
    bound_parallel = FXChain.parallel
    p1 = bound_parallel([FXChain().gain(-3.0), None], weights=[0.5, 0.5], mix=0.8)
    p2 = bound_parallel([FXChain().gain(-6.0), None], weights=[0.2, 0.8], mix=0.4)
    assert p1 is not p2
    assert len(p1.stages) == 1
    assert len(p2.stages) == 1
    assert p1.stages[0].mix == pytest.approx(0.8)
    assert p2.stages[0].mix == pytest.approx(0.4)

    for alias in ("add_parallel", "split_parallel"):
        alias_fn = getattr(FXChain, alias)
        a1 = alias_fn([FXChain().gain(-2.0), None])
        a2 = alias_fn([FXChain().gain(-4.0), None])
        assert a1 is not a2
        assert len(a1.stages) == 1
        assert len(a2.stages) == 1

    bound_fs = FXChain.frequency_split
    fs1 = bound_fs([300.0], [FXChain().gain(-1.0), None])
    fs2 = bound_fs([1200.0], [None, FXChain().gain(-2.0)])
    assert fs1 is not fs2
    assert len(fs1.stages) == 1
    assert len(fs2.stages) == 1
    assert fs1.stages[0].params["crossovers"] == [300.0]
    assert fs2.stages[0].params["crossovers"] == [1200.0]

    bound_ms = FXChain.mid_side
    ms1 = bound_ms(mid_gain_db=1.0, side_gain_db=-1.0)
    ms2 = bound_ms(mid_gain_db=-2.0, side_gain_db=2.0)
    assert ms1 is not ms2
    assert len(ms1.stages) == 1
    assert len(ms2.stages) == 1
    assert ms1.stages[0].params["mid_gain_db"] == pytest.approx(1.0)
    assert ms2.stages[0].params["mid_gain_db"] == pytest.approx(-2.0)

    # Instance access appends in place and returns self.
    inst = FXChain().gain(-1.0)
    assert inst.parallel([FXChain().gain(-2.0), None], mix=0.5) is inst
    assert inst.add_parallel([None]) is inst
    assert inst.split_parallel([None]) is inst
    assert inst.frequency_split([500.0], [None, None]) is inst
    assert inst.mid_side(mid_gain_db=0.5) is inst
    assert [s.method_name for s in inst.stages] == [
        "gain",
        "parallel",
        "parallel",
        "parallel",
        "frequency_split",
        "mid_side",
    ]

    # Class and instance wrappers share identical signatures (no self) and type hints.
    for attr_name in ("parallel", "frequency_split", "mid_side"):
        cls_fn = getattr(FXChain, attr_name)
        inst_fn = getattr(FXChain(), attr_name)
        cls_sig = inspect.signature(cls_fn)
        inst_sig = inspect.signature(inst_fn)
        assert "self" not in cls_sig.parameters
        assert cls_sig == inst_sig
        assert inspect.unwrap(cls_fn) is inspect.unwrap(inst_fn)
        cls_hints = get_type_hints(inspect.unwrap(cls_fn), include_extras=True)
        inst_hints = get_type_hints(inspect.unwrap(inst_fn), include_extras=True)
        assert cls_hints == inst_hints

    # Verify Annotated[..., Param(...)] metadata on parallel.mix is identical on class and instance.
    for fn in (FXChain.parallel, FXChain().parallel):
        mix_hint = get_type_hints(inspect.unwrap(fn), include_extras=True)["mix"]
        assert get_origin(mix_hint) is Annotated
        args = get_args(mix_hint)
        assert args[0] is float
        param_meta = next(m for m in args[1:] if isinstance(m, Param))
        assert param_meta.range == [0.0, 1.0]
        assert param_meta.unit == "ratio"
        assert param_meta.description == "Dry/wet mix for parallel container"


def test_effect_catalog_routing_stages_preserve_param_metadata() -> None:
    cat = effect_catalog()

    for name in ("parallel", "frequency_split", "mid_side"):
        assert name in cat
        assert cat[name]["kind"] == "fx_chain_stage"
        param_names = [p["name"] for p in cat[name]["parameters"]]
        assert "self" not in param_names

    parallel_params = {p["name"]: p for p in cat["parallel"]["parameters"]}
    assert parallel_params["chains"]["required"] is False
    assert parallel_params["chains"]["default"] is None
    assert parallel_params["mix"]["default"] == 1.0
    assert parallel_params["mix"]["range"] == [0.0, 1.0]
    assert parallel_params["mix"]["unit"] == "ratio"
    assert parallel_params["mix"]["description"] == "Dry/wet mix for parallel container"

    fs_params = {p["name"]: p for p in cat["frequency_split"]["parameters"]}
    assert fs_params["crossovers"]["required"] is True
    assert fs_params["chains"]["required"] is False
    assert fs_params["linear_phase"]["default"] is False
    assert fs_params["width_oct"]["default"] == pytest.approx(0.22)

    ms_params = {p["name"]: p for p in cat["mid_side"]["parameters"]}
    assert ms_params["mid_chain"]["required"] is False
    assert ms_params["side_chain"]["required"] is False
    assert ms_params["mid_gain_db"]["default"] == 0.0
    assert ms_params["side_gain_db"]["default"] == 0.0
