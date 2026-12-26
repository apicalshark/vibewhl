"""Comprehensive Wave 1 Studio DAW Parity tests (Tasks 1-8)."""

from __future__ import annotations

import copy
import json
import warnings
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from vibewhl.assembly._session_models import ModulationRoute
from vibewhl.assembly.catalog import (
    midi_fx_catalog,
    modulator_catalog,
    studio_catalog,
)
from vibewhl.assembly.dawproject import export_dawproject, import_dawproject
from vibewhl.assembly.session import Session
from vibewhl.core._modulator_registry import (
    MODULATOR_REGISTRY,
    deserialize_modulator,
    load_modulator_class,
)
from vibewhl.core.automation import AutomationLane
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.errors import ParameterValidationError
from vibewhl.core.midi_fx import MidiFXChain
from vibewhl.core.midi_fx_rack import MidiFXRack
from vibewhl.core.modulation import LFO, MacroKnob
from vibewhl.core.timeline import NoteEvent, Timeline
from vibewhl.fx._descriptors import FX_STAGE_REGISTRY
from vibewhl.fx._studio_registry import (
    _SIDECHAIN_STUDIO_FX,
    _STREAM_SAFE_STUDIO_FX,
    _TEMPO_CONTEXT_STUDIO_FX,
)
from vibewhl.fx.chain import FXChain
from vibewhl.instruments import Synth
from vibewhl.instruments.aquanode_drums import SampleFoundrySynth
from vibewhl.instruments.aquanode_synths import (
    DX7Synth,
    TablaSynth,
    _AquanodeBaseSynth,
)
from vibewhl.instruments.downspout_physical_drums import BubblesSynth
from vibewhl.instruments.downspout_synths import (
    GenieSynth,
    SnatchSynth,
    TuneySynth,
)
from vibewhl.instruments.protocol import ParameterSpec
from vibewhl.instruments.swtd_synths_analog import (
    Ar5chSynth,
    DoppelkopfSynth,
    VorspielSynth,
)
from vibewhl.instruments.swtd_synths_digital import ChordRunSynth, FikhStSynth
from vibewhl.theory.tuning import TuningSystem


def _make_test_audio(duration_s: float = 0.5, freq_hz: float = 220.0) -> AudioBuffer:
    n = round(duration_s * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    sig = (0.35 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return AudioBuffer(np.stack([sig, sig * 0.9], axis=0), sample_rate=SAMPLE_RATE)


def _build_chain(stage_name: str, **kwargs: Any) -> FXChain:
    chain = FXChain()
    if hasattr(chain, stage_name):
        return getattr(chain, stage_name)(**kwargs)
    return chain.studio_fx(stage_name, **kwargs)


# ---------------------------------------------------------------------------
# Task 1: Adaptive control-rate modulation, dead params, & tuning
# ---------------------------------------------------------------------------


def test_task1_studio_instrument_2hz_lfo_no_aliasing() -> None:
    """2.0 Hz LFO on a 2.0 s clip at 120 BPM produces smooth non-zero modulation."""
    tl = Timeline(bpm=120.0)
    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=3.5, velocity=110)]
    n = int(2.0 * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    lfo_2hz = np.sin(2.0 * np.pi * 2.0 * t)

    targets: list[tuple[Any, str]] = [
        (DX7Synth(), "brightness"),
        (Ar5chSynth(), "cutoff_hz"),
        (ChordRunSynth(), "cutoff_hz"),
        (TuneySynth(arpeggio_semitones=7), "arp_hz"),
    ]
    for inst, param in targets:
        spec = inst.parameter_specs()[param]
        assert spec.min_value is not None and spec.max_value is not None
        mid = 0.5 * (spec.min_value + spec.max_value)
        amp = 0.4 * (spec.max_value - spec.min_value)
        curve = (mid + amp * lfo_2hz).astype(np.float32)
        base = inst.render(notes, timeline=tl, duration_seconds=2.0)
        mod = inst.render(
            notes, timeline=tl, duration_seconds=2.0, param_automation={param: curve}
        )
        m = min(base.num_samples, mod.num_samples)
        diff = float(np.max(np.abs(base.data[:, :m] - mod.data[:, :m])))
        assert diff > 1e-3, f"2Hz LFO aliased on {type(inst).__name__}.{param}"


def test_task1_render_modulated_opt_in_hook() -> None:
    """Subclasses overriding _render_modulated bypass multi-window snapshot rendering."""
    called: list[list[str]] = []

    class _HookSynth(_AquanodeBaseSynth):
        def __init__(self) -> None:
            self.cutoff = 1000.0

        def parameter_specs(self) -> dict[str, ParameterSpec]:
            return {"cutoff": ParameterSpec("cutoff", 1000.0, 100.0, 10000.0)}

        def render(self, notes: Any, **kwargs: Any) -> AudioBuffer:
            return AudioBuffer.silence(int(0.5 * SAMPLE_RATE))

        def _render_modulated(
            self,
            notes: Any,
            *,
            curves: Any,
            pitch_bends: Any,
            timeline: Timeline,
            total_samples: int,
            **kwargs: Any,
        ) -> AudioBuffer | None:
            called.append(list(curves.keys()))
            return AudioBuffer(
                np.full((2, total_samples), 0.25, dtype=np.float32),
                sample_rate=SAMPLE_RATE,
            )

    tl = Timeline(bpm=120.0)
    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100)]
    hs = _HookSynth()
    curve = np.linspace(500.0, 2000.0, int(0.5 * SAMPLE_RATE), dtype=np.float32)
    out = hs.render(
        notes, timeline=tl, duration_seconds=0.5, param_automation={"cutoff": curve}
    )
    assert called == [["cutoff"]]
    assert float(out.data[0, 0]) == pytest.approx(0.25, abs=1e-6)


@pytest.mark.parametrize(
    ("factory", "param", "v_lo", "v_hi"),
    [
        (BubblesSynth, "bubble_rate", 1.0, 75.0),
        (BubblesSynth, "drip_rate", 0.0, 35.0),
        (BubblesSynth, "flow_level", 0.0, 1.0),
        (DoppelkopfSynth, "fm_amount", 0.0, 1.0),
        (FikhStSynth, "warp", 0.0, 1.0),
        (GenieSynth, "patch_seed", 1, 999),
        (GenieSynth, "complexity", 0.0, 1.0),
        (SampleFoundrySynth, "formant_shift", 0.5, 2.0),
        (VorspielSynth, "drive", 0.0, 1.0),
    ],
)
def test_task1_previously_dead_studio_params_audible(
    factory: type[Any], param: str, v_lo: float, v_hi: float
) -> None:
    tl = Timeline(bpm=120.0)
    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=115)]
    inst = factory()
    a = copy.copy(inst)
    setattr(a, param, v_lo)
    b = copy.copy(inst)
    setattr(b, param, v_hi)
    ba = a.render(notes, timeline=tl, duration_seconds=0.5)
    bb = b.render(notes, timeline=tl, duration_seconds=0.5)
    n = min(ba.num_samples, bb.num_samples)
    assert float(np.max(np.abs(ba.data[:, :n] - bb.data[:, :n]))) > 1e-4


@pytest.mark.parametrize("factory", [TablaSynth, SnatchSynth])
def test_task1_tuning_applied_to_pitched_studio_instruments(factory: type[Any]) -> None:
    tl = Timeline(bpm=120.0)
    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=110)]
    ts_shift = TuningSystem.preset("12-TET", reference_hz=480.0)
    inst = factory()
    b0 = inst.render(notes, timeline=tl, duration_seconds=0.5)
    b1 = inst.render(notes, timeline=tl, duration_seconds=0.5, tuning=ts_shift)
    n = min(b0.num_samples, b1.num_samples)
    assert float(np.max(np.abs(b0.data[:, :n] - b1.data[:, :n]))) > 1e-4


# ---------------------------------------------------------------------------
# Task 2: Clamp modulated FX curves & SineRetuner.target_midi
# ---------------------------------------------------------------------------


def test_task2_bipolar_lfo_modulation_clamped_zero_fallback_warnings() -> None:
    """Bipolar LFOs pushing past bounds clamp cleanly without fallback warnings."""
    buf = _make_test_audio(duration_s=0.4)
    tl = Timeline(bpm=120.0)

    cases = [
        ("ADelaySR", "delay_ms", 1.0, 200.0),
        ("AquaFilter", "cutoff_hz", 50.0, 5000.0),
        ("AquatonReverb", "decay_s", 0.2, 4.0),
        ("AmboFX", "space", 0.0, 1.0),
        ("AquaChorus", "rate_hz", 0.1, 8.0),
    ]
    for stage_name, param, lo, hi in cases:
        chain = _build_chain(stage_name)
        span = hi - lo
        chain.modulate_param(
            0,
            param,
            LFO(rate_hz=2.0),
            base=0.5 * (lo + hi),
            depth=1.0 * span,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = chain.process(buf, timeline=tl)
        fallback = [w for w in caught if "Modulation fallback" in str(w.message)]
        assert not fallback, f"Unexpected fallback warning on {stage_name}.{param}"
        assert out.num_samples == buf.num_samples


def test_task2_sine_retuner_target_midi_session_modulation_and_strict_static(
    tmp_path: Path,
) -> None:
    """SineRetuner.target_midi resolves in Session modulation while static set_param stays strict."""
    stage = _build_chain("SineRetuner").stages[0]
    assert stage.get_param("target_midi") == pytest.approx(69.0)

    strict_stage = _build_chain("ChipperFX").stages[0]
    with pytest.raises((ValueError, ParameterValidationError)):
        strict_stage.set_param("downsample", -5)

    s = Session(bpm=120.0, bars=1)
    s.add_track(
        "vox",
        audio=_make_test_audio(0.3),
        fx=_build_chain("SineRetuner"),
    )
    s.add_modulation("vox", "fx:0.target_midi", LFO(rate_hz=1.0, depth=1.0), depth=4.0)
    bundle = s.render(tmp_path)
    assert bundle.mix.num_samples > 0


# ---------------------------------------------------------------------------
# Task 3: Full-catalog FX bounds contract & float64 curve precision
# ---------------------------------------------------------------------------


def test_task3_full_fx_catalog_param_ranges_contract() -> None:
    """Every finite (lo, hi) bound in FX_STAGE_REGISTRY must be accepted by stage.set_param."""
    checked = 0
    failures: list[str] = []
    for name, desc in sorted(FX_STAGE_REGISTRY.items()):
        if desc.deprecated:
            continue
        try:
            stage = _build_chain(name).stages[0]
        except (ValueError, TypeError, ParameterValidationError, KeyError):
            continue
        if getattr(stage.processor, "_is_fx_container_stage", False):
            continue
        for pname, (lo, hi) in desc.param_ranges.items():
            if not (np.isfinite(lo) and np.isfinite(hi)):
                continue
            cur = stage.params.get(pname)
            is_int = isinstance(cur, int) and not isinstance(cur, bool)
            for bound_label, val in (("lo", lo), ("hi", hi)):
                test_val: int | float = round(val) if is_int else float(val)
                try:
                    tmp = stage.fresh_stage()
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", DeprecationWarning)
                        tmp.set_param(pname, test_val)
                    checked += 1
                except (ValueError, TypeError, ParameterValidationError) as exc:
                    failures.append(f"{name}.{pname}({bound_label}={test_val}): {exc}")
    assert checked > 500
    assert not failures, "Mismatched FX catalog bounds:\n" + "\n".join(failures[:20])


def test_task3_float64_boundary_automation_no_truncation_errors() -> None:
    """Exact boundary automation curves stay valid without float32 overshoot."""
    buf = _make_test_audio(duration_s=0.25)
    tl = Timeline(bpm=120.0)
    for stage_name in (
        "Circulator",
        "IRForge",
        "KarussellFX",
        "OrbitFX",
        "PhorestPhaser",
        "SpectralSmoothe",
        "StereoPhaser",
        "spatial_room",
    ):
        desc = FX_STAGE_REGISTRY.get(stage_name)
        assert desc is not None
        pname, (lo, hi) = next(iter(desc.param_ranges.items()))
        lane = AutomationLane.from_pairs([(0.0, float(lo)), (0.5, float(hi))])
        chain = _build_chain(stage_name)
        chain.modulate_param(0, pname, lane)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = chain.process(buf, timeline=tl)
        fallback = [w for w in caught if "Modulation fallback" in str(w.message)]
        assert not fallback, f"Boundary fallback on {stage_name}.{pname}"
        assert out.num_samples == buf.num_samples


# ---------------------------------------------------------------------------
# Task 4: Studio FX sidechain & timeline BPM context
# ---------------------------------------------------------------------------


def test_task4_studio_fx_sidechain_routing() -> None:
    """SidechainComp and Pump3FX receive sidechain audio via FXChain."""
    assert set(_SIDECHAIN_STUDIO_FX) >= {"SidechainComp", "Pump3FX"}
    pad = _make_test_audio(duration_s=0.5, freq_hz=220.0)
    # Pulsed kick-like sidechain trigger
    sc_data = np.zeros_like(pad.data)
    sc_data[:, :4800] = 0.9
    sc_data[:, 12000:16800] = 0.9
    sc_buf = AudioBuffer(sc_data, sample_rate=SAMPLE_RATE)

    for stage_name in ("SidechainComp", "Pump3FX"):
        chain = _build_chain(stage_name)
        no_sc = chain.process(pad)
        with_sc = chain.process(pad, sidechain_trigger=sc_buf)
        diff = float(np.max(np.abs(no_sc.data - with_sc.data)))
        assert diff > 0.01, f"{stage_name} ignored sidechain audio"


def test_task4_studio_fx_timeline_bpm_and_explicit_override() -> None:
    """All 9 tempo-aware studio FX follow Timeline.bpm unless explicitly overridden."""
    assert len(_TEMPO_CONTEXT_STUDIO_FX) == 9
    buf = _make_test_audio(duration_s=0.6, freq_hz=330.0)
    tl_80 = Timeline(bpm=80.0)
    tl_160 = Timeline(bpm=160.0)

    for stage_name in sorted(_TEMPO_CONTEXT_STUDIO_FX):
        desc = FX_STAGE_REGISTRY[stage_name]
        tempo_param = desc.tempo_param
        assert tempo_param is not None
        chain_auto = _build_chain(stage_name)
        out_80 = chain_auto.process(buf, timeline=tl_80)
        out_160 = chain_auto.process(buf, timeline=tl_160)
        diff = float(np.max(np.abs(out_80.data - out_160.data)))
        assert diff > 1e-3, f"{stage_name} did not follow Timeline.bpm"

        # Explicit BPM override must NOT be clobbered by Timeline.bpm
        chain_explicit = _build_chain(stage_name, **{tempo_param: 110.0})
        exp_80 = chain_explicit.process(buf, timeline=tl_80)
        exp_160 = chain_explicit.process(buf, timeline=tl_160)
        assert float(np.max(np.abs(exp_80.data - exp_160.data))) < 1e-6


# ---------------------------------------------------------------------------
# Task 5: Dry bypass, stateless streaming & registry parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("stage_name", ["BlutdruckFX", "SchlafwagenFX"])
def test_task5_dry_bypass_bit_exact(stage_name: str) -> None:
    """BlutdruckFX and SchlafwagenFX preserve dry audio bit-exactly at mix=0.0."""
    buf = _make_test_audio(duration_s=0.3)
    out = _build_chain(stage_name, mix=0.0).process(buf)
    assert float(np.max(np.abs(out.data - buf.data))) == 0.0


def test_task5_stream_safe_studio_fx_chunk_invariant() -> None:
    """Registered _STREAM_SAFE_STUDIO_FX are chunk-invariant on odd chunk splits."""
    assert {"EMixFX", "PMixFX", "ScopeAnalyzer"} <= set(_STREAM_SAFE_STUDIO_FX)
    buf = _make_test_audio(duration_s=0.25)
    splits = [3331, 3372, buf.num_samples - 3331 - 3372]
    for stage_name in sorted(_STREAM_SAFE_STUDIO_FX):
        desc = FX_STAGE_REGISTRY.get(stage_name)
        assert desc is not None and desc.stream_safe is True
        chain = _build_chain(stage_name)
        full = chain.process(buf)
        parts: list[np.ndarray] = []
        pos = 0
        for sz in splits:
            chunk = AudioBuffer(
                buf.data[:, pos : pos + sz].copy(), sample_rate=SAMPLE_RATE
            )
            parts.append(chain.process(chunk).data)
            pos += sz
        stitched = np.concatenate(parts, axis=1)
        assert float(np.max(np.abs(full.data - stitched))) < 1e-6


def test_task5_channel_utility_deprecation_shim_intact() -> None:
    """channel_utility remains registered as a deprecated compatibility shim."""
    desc = FX_STAGE_REGISTRY.get("channel_utility")
    assert desc is not None and desc.deprecated is True
    buf = _make_test_audio(duration_s=0.1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = FXChain().channel_utility().process(buf)
    assert out.num_samples == buf.num_samples
    assert any(issubclass(w.category, DeprecationWarning) for w in caught)


# ---------------------------------------------------------------------------
# Task 6: MidiFXRack macro, process_notes, and catalog parity
# ---------------------------------------------------------------------------


def test_task6_midi_fx_rack_macros_process_notes_and_catalog() -> None:
    """MidiFXRack supports 0..7 and 'macro_1'..'macro_8', rejects bool, and is cataloged."""
    rack = MidiFXRack()
    rack.add_chain("main", MidiFXChain().pitch_transpose(semitones=0))
    rack.bind_macro("macro_1", "main", 0, "semitones", 0.0, 12.0)
    rack.set_macro("macro_1", 0.5)
    assert rack.macros[0] == pytest.approx(0.5)

    with pytest.raises((TypeError, ValueError, ParameterValidationError)):
        rack.set_macro(True, 0.5)

    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100)]
    out = rack.process_notes(notes)
    assert len(out) == 1
    assert out[0].pitch == 66

    mcat = midi_fx_catalog()
    rack_entries = [e for e in mcat.values() if e.get("name") == "MidiFXRack"]
    assert len(rack_entries) == 1
    assert rack_entries[0]["kind"] == "midi_fx_rack"

    scat = studio_catalog(domain="midi_fx")
    assert any(e.get("name") == "MidiFXRack" for e in scat)


# ---------------------------------------------------------------------------
# Task 7: FX latency declarations & automatic dry alignment
# ---------------------------------------------------------------------------


def test_task7_bandsalat_parameter_aware_latency_and_dry_alignment() -> None:
    """BandsalatFX declares oversample-aware latency and mix=0.5 aligns dry audio."""
    s1 = _build_chain("BandsalatFX", oversample=1).stages[0]
    s2 = _build_chain("BandsalatFX", oversample=2).stages[0]
    s4 = _build_chain("BandsalatFX", oversample=4).stages[0]
    assert s1.latency_samples > 0
    assert s2.latency_samples >= s1.latency_samples
    assert s4.latency_samples >= s2.latency_samples

    # mix=0.0 bypass reports 0 latency
    s_bypass = _build_chain("BandsalatFX", oversample=4, mix=0.0).stages[0]
    assert s_bypass.latency_samples == 0

    # Impulse response latency check at 48 kHz
    n = 4096
    imp = np.zeros((2, n), dtype=np.float32)
    imp[:, 512] = 0.8
    imp_buf = AudioBuffer(imp, sample_rate=SAMPLE_RATE)

    wet_chain = _build_chain("BandsalatFX", oversample=2, wow=0.0, flutter=0.0, mix=1.0)
    expected_lat = wet_chain.stages[0].latency_samples
    wet_out = wet_chain.process(imp_buf)
    peak_idx = int(np.argmax(np.abs(wet_out.data[0])))
    measured_latency = peak_idx - 512
    assert abs(measured_latency - expected_lat) <= 4

    # Automatic dry alignment at stage_mix=0.5 preserves buffer length & aligns peak
    mix_out = _build_chain(
        "BandsalatFX", oversample=2, wow=0.0, flutter=0.0, mix=1.0, stage_mix=0.5
    ).process(imp_buf)
    assert mix_out.num_samples == imp_buf.num_samples
    # Dry impulse should be shifted to ~512 + latency, not left at 512
    assert abs(float(mix_out.data[0, 512])) < 0.2
    assert int(np.argmax(np.abs(mix_out.data[0]))) >= 512 + expected_lat - 4


def test_task7_spindown_and_core_stage_latency_declarations() -> None:
    """SpindownFX and core non-delay latency stages expose positive latency_samples."""
    assert _build_chain("SpindownFX").stages[0].latency_samples > 0
    for core_name in ("lofi", "rotary_speaker", "vibrato", "vocoder"):
        st = _build_chain(core_name).stages[0]
        assert st.latency_samples > 0, f"{core_name} missing latency_samples"


# ---------------------------------------------------------------------------
# Task 8: Unified modulator registry & .dawproject sidecar
# ---------------------------------------------------------------------------


def test_task8_unified_modulator_catalog_and_allowlist() -> None:
    """All 29 built-in modulators are registered and strict allowlist rejects unknown classes."""
    assert len(MODULATOR_REGISTRY) == 29
    assert len(modulator_catalog()) == 29
    assert len(studio_catalog(domain="modulator")) == 29

    with pytest.raises((ValueError, KeyError, ParameterValidationError)):
        deserialize_modulator({"class": "os.system", "params": {}})


def test_task8_dawproject_modulator_sidecar_roundtrip_and_warnings(
    tmp_path: Path,
) -> None:
    """Core & ecosystem modulators round-trip via sidecar and warn when sidecar is disabled."""
    DrawLFO = load_modulator_class("DrawLFO")
    SkewLFO = load_modulator_class("SkewLFO")
    AnalogEG = load_modulator_class("AnalogEG")
    V0ltControl = load_modulator_class("V0ltControl")

    s = Session(bpm=120.0)
    s.add_modulator("lfo1", LFO(rate_hz=2.0, depth=0.5))
    s.add_modulator("macro1", MacroKnob(value=0.75))
    s.add_modulator("draw1", DrawLFO(rate_hz=1.5))
    s.add_modulator("skew1", SkewLFO(rate_hz=1.0, skew=0.7))
    s.add_modulator("aeg1", AnalogEG(attack_s=0.05, decay_s=0.2))
    s.add_modulator("v0lt1", V0ltControl())
    s.add_track(
        "lead",
        instrument=Synth("supersaw"),
        pattern=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=2.0, velocity=100)],
        modulations=[ModulationRoute(source="lfo1", target="gain_db", depth=2.0)],
    )

    p_sidecar = tmp_path / "with_sidecar.dawproject"
    export_dawproject(s, p_sidecar, include_vibewhl_sidecar=True)
    with zipfile.ZipFile(p_sidecar, "r") as zf:
        ext = json.loads(zf.read("vibewhl/extensions.json").decode("utf-8"))
        assert "modulations" in ext

    s_imp, _ = import_dawproject(p_sidecar)
    assert sorted(s_imp.modulators.keys()) == [
        "aeg1",
        "draw1",
        "lfo1",
        "macro1",
        "skew1",
        "v0lt1",
    ]
    assert len(s_imp.tracks["lead"].modulations) == 1
    assert s_imp.tracks["lead"].modulations[0].source == "lfo1"

    p_no_sidecar = tmp_path / "no_sidecar.dawproject"
    rep_no_sidecar = export_dawproject(s, p_no_sidecar, include_vibewhl_sidecar=False)
    assert any(issue.category == "modulations" for issue in rep_no_sidecar.dropped)
