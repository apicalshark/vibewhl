"""Focused regression tests for Wave 7 of 7 (tasks 53-62 / 62) on PR #217."""

from __future__ import annotations

import ast
import inspect
import subprocess
import sys
import tomllib
import warnings
from pathlib import Path

import numpy as np
import pytest

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.errors import (
    ParameterValidationError,
    TypeValidationError,
    VibewhlDeprecationWarning,
)
from vibewhl.core.timeline import NoteEvent, Timeline

REPO_ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ Task 1 (2731a437)


def test_aquanode_cv_blocks_shared_base_eval_and_serialization() -> None:
    from vibewhl.core import aquanode_modular as am

    tl = Timeline(bpm=120.0)
    patch = am.AquanodeModularPatch(name="cv_test")
    patch.add_cv_block("lfo", am.SkewLFO(rate_hz=2.0))

    blocks = [
        am.SkewLFO(rate_hz=2.0, skew=0.3, shape="sine"),
        am.DrawLFO([0.0, 1.0, -1.0, 0.0], rate_hz=1.5),
        am.RandomSweep(rate_hz=3.0, seed=7),
        am.DXEnvelope(rates=(90, 50, 40, 60), levels=(99, 70, 50, 0)),
        am.DXPitchEG(rates=(95, 60, 50, 60), levels=(65, 50, 50, 48)),
        am.AnalogEG(attack_s=0.01, decay_s=0.1, sustain=0.5, release_s=0.1),
        am.CurveCV(((0.0, 0.0), (0.5, 1.0), (1.0, 0.2)), curves=(1.0, -1.0)),
        am.SlewLimiter(rise_s=0.01, fall_s=0.02, source=am.SkewLFO(rate_hz=1.0)),
        am.PitchQuantizer(root=2, scale="minor", source=am.SkewLFO(rate_hz=1.0)),
        am.SampleAndHold(rate_hz=4.0, seed=11, source=am.SkewLFO(rate_hz=1.0)),
        am.StateMorph([{"cutoff": 200.0}, {"cutoff": 2000.0}], morph=0.5),
        am.StateMorphModulator(
            am.StateMorph([{"cutoff": 200.0}, {"cutoff": 2000.0}]),
            param="cutoff",
            morph=am.SkewLFO(rate_hz=1.0, bipolar=False),
        ),
        am.AquanodeModularPatchModulator(patch, node_id="lfo"),
    ]
    assert len(blocks) == 13

    for blk in blocks:
        assert isinstance(blk, am._CVBlockBase)
        payload = blk.to_dict()
        assert payload["type"] == type(blk).__name__
        restored = type(blk).from_dict(payload)
        assert restored.to_dict() == payload

        if isinstance(blk, am.StateMorph):
            vals = blk.evaluate(0.5)
            assert vals == restored.evaluate(0.5)
        else:
            empty = blk.evaluate(tl, 0)
            assert empty.shape == (0,)
            assert empty.dtype == np.float32
            arr_a = blk.evaluate(tl, 256)
            arr_b = restored.evaluate(tl, 256)
            assert arr_a.shape == (256,)
            assert arr_a.dtype == np.float32
            assert np.allclose(arr_a, arr_b, atol=1e-6)


# ------------------------------------------------------------------ Task 2 (4b20ddd8)


def test_midi_fx_chain_shared_stage_validation() -> None:
    from vibewhl.core.midi_fx import MidiFXChain

    invalid_calls = [
        lambda: MidiFXChain().note_echo(delay_beats=0.0),
        lambda: MidiFXChain().pitch_transpose(out_of_range="invalid"),  # type: ignore[arg-type]
        lambda: MidiFXChain().note_filter(min_pitch=80, max_pitch=60),
        lambda: MidiFXChain().cc_mapper(source_cc=200),
        lambda: MidiFXChain().euclidean_generator(steps=0),
        lambda: MidiFXChain().strum(direction="sideways"),  # type: ignore[arg-type]
        lambda: MidiFXChain().melody_generator(low_pitch=80, high_pitch=60),
        lambda: MidiFXChain().chord_stacks(velocity_scale=-1.0),
        lambda: MidiFXChain().rhythm_generator(steps=0),
        lambda: MidiFXChain().cc_modulator(waveform="bogus"),  # type: ignore[arg-type]
    ]
    for call in invalid_calls:
        with pytest.raises(ParameterValidationError):
            call()

    chain = (
        MidiFXChain(seed=1)
        .note_echo(delay_beats=0.5, repeats=2)
        .pitch_transpose(semitones=2)
        .note_filter(min_pitch=40, max_pitch=100)
        .strum(spread_beats=0.02, direction="UP")  # type: ignore[arg-type]
    )
    assert len(chain.stages) == 4
    assert chain.stages[3].params["direction"] == "up"
    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100)]
    out_notes, _, _ = chain.process(notes)
    assert len(out_notes) >= 2
    assert all(n.pitch == 62 for n in out_notes)


# ------------------------------------------------------------------ Task 3 (57ef0e76)


def test_pyproject_tid251_banned_api_fixed_and_complete() -> None:
    cfg = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    banned = cfg["tool"]["ruff"]["lint"]["flake8-tidy-imports"]["banned-api"]

    assert "vibewhl.fx.track_chain_presets" not in banned
    assert "vibewhl.fx.studio_chains.track_chain_presets" not in banned

    expected_keys = {
        "vibewhl.fx.CHANNEL_CHAIN_PRESETS",
        "vibewhl.fx.studio_chains.CHANNEL_CHAIN_PRESETS",
        "vibewhl.fx.get_channel_chain",
        "vibewhl.fx.studio_chains.get_channel_chain",
        "vibewhl.core.registry.param_meta",
        "vibewhl.core.registry.InstrumentRegistry",
        "vibewhl.core.registry.get_instrument_registry",
        "vibewhl.core.musical_analysis.audio_to_midi",
        "vibewhl.core.musical_analysis.audio_to_melody",
        "vibewhl.core.musical_analysis.audio_to_drums",
        "vibewhl.core.musical_analysis.audio_to_harmony",
        "vibewhl.core.workflow.create_studio_session",
        "vibewhl.fx.reverb._validate_tail_sec",
        "vibewhl.fx.reverb._apply_tail_fade_out",
        "vibewhl.fx.reverb._estimate_delay_tail_sec",
        "vibewhl.fx.reverb._resolve_tail_samples",
        "vibewhl.core.presets.build_fx_chain_from_preset",
        "vibewhl.core.presets.preset_from_fx_chain",
        "vibewhl.core.presets.fx_chain_to_specs",
        "vibewhl.core.presets.build_instrument_from_preset",
        "vibewhl.core.presets._validate_preset_paths",
        "vibewhl.core.presets._validate_preset_source",
    }
    missing = expected_keys - set(banned)
    assert not missing, f"Missing TID251 banned-api entries: {sorted(missing)}"


# ------------------------------------------------------------------ Task 4 (b44a5466)


def test_comping_shared_normalization_and_slicing_helper() -> None:
    from vibewhl.core.automation import AutomationLane, AutomationPoint
    from vibewhl.core.comping import (
        _slice_clip_or_buffer_regions,
        split_on_transients,
        strip_silence,
    )
    from vibewhl.core.playlist import AudioClip

    assert callable(_slice_clip_or_buffer_regions)

    n = SAMPLE_RATE
    data = np.zeros((2, n), dtype=np.float32)
    t = np.arange(SAMPLE_RATE // 4, dtype=np.float32) / SAMPLE_RATE
    burst = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    data[:, SAMPLE_RATE // 8 : SAMPLE_RATE // 8 + burst.size] = burst
    data[:, SAMPLE_RATE // 2 : SAMPLE_RATE // 2 + burst.size] = burst
    buf = AudioBuffer(data)

    tl = Timeline(bpm=120.0, tempo_points=[(0.0, 120.0), (1.0, 140.0)])
    gain_lane = AutomationLane(
        points=[
            AutomationPoint(beat=0.0, value=0.0),
            AutomationPoint(beat=2.0, value=-3.0),
        ]
    )
    clip = AudioClip(source=buf, start_beat=0.0, gain_envelope=gain_lane)

    stripped = strip_silence(clip, timeline=tl, min_silence_ms=80.0, min_region_ms=50.0)
    assert len(stripped) == 2
    assert all(c.gain_envelope is not None for c in stripped)
    assert stripped[1].start_beat > stripped[0].start_beat

    trans = split_on_transients(clip, timeline=tl, min_slice_ms=80.0, declick=True)
    assert len(trans) >= 1
    assert all(c.declick is True for c in trans)

    with pytest.raises(TypeValidationError, match="strip_silence"):
        strip_silence("not_audio")  # type: ignore[arg-type]
    with pytest.raises(TypeValidationError, match="split_on_transients"):
        split_on_transients(123)  # type: ignore[arg-type]


# ------------------------------------------------------------------ Task 5 (ba2b7f7a)


def test_assembly_dead_constants_and_suppressed_imports_removed() -> None:
    from vibewhl.assembly import (
        _parallel_render,
        _session_modulation,
        _session_render_matrix,
        presets,
    )

    assert not hasattr(presets, "_STUDIO_INSTRUMENT_MODULE_NAMES")
    assert not hasattr(presets, "_FALLBACK_PATH_KEYS")
    assert not hasattr(_parallel_render, "_FAUST_MODULES")
    assert not hasattr(_session_modulation, "_NOTE_MOD_TYPES")
    assert not hasattr(_session_render_matrix, "_serialize_mix_variant_fields")


# ------------------------------------------------------------------ Task 6 (ed7056d4)


def test_fx_builders_have_no_catch_warnings_and_preserve_legacy_compat() -> None:
    from vibewhl.fx.chain import FXChain
    from vibewhl.fx.reverb import convolve_reverb

    for rel in (
        "src/vibewhl/fx/_builders_core.py",
        "src/vibewhl/fx/_builders_studio.py",
        "src/vibewhl/fx/_builders_creative.py",
    ):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "catch_warnings":
                raise AssertionError(
                    f"Thread-unsafe warnings.catch_warnings found in {rel}:{node.lineno}"
                )

    t = np.arange(SAMPLE_RATE // 8, dtype=np.float32) / SAMPLE_RATE
    sig = (0.3 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    dry = AudioBuffer(np.vstack([sig, sig]))

    # Non-unit legacy wet/dry sum preserves exact linear output and emits 1 warning at build, 0 at process
    with pytest.warns(VibewhlDeprecationWarning, match="mix") as rec:
        chain = FXChain().convolution_reverb("tight_room", wet=0.5, dry=1.0)
    assert len(rec) == 1
    with warnings.catch_warnings(record=True) as proc_caught:
        warnings.simplefilter("always", DeprecationWarning)
        out_chain = chain.process(dry)
    assert proc_caught == []

    with pytest.warns(VibewhlDeprecationWarning, match="mix"):
        out_direct = convolve_reverb(dry, preset="tight_room", wet=0.5, dry=1.0)
    assert np.allclose(out_chain.data, out_direct.data, atol=1e-5)

    for builder_call in (
        lambda: FXChain().lomm(depth=0.4),
        lambda: FXChain().dispersion(amount=0.4),
    ):
        with pytest.warns(VibewhlDeprecationWarning, match="mix") as rec:
            ch = builder_call()
        assert len(rec) == 1
        with warnings.catch_warnings(record=True) as proc_caught:
            warnings.simplefilter("always", DeprecationWarning)
            res = ch.process(dry)
        assert proc_caught == []
        assert res.num_samples == dry.num_samples


# ------------------------------------------------------------------ Task 7 (f6551374)


def test_effect_catalog_hides_deprecated_blend_params_and_exposes_mix() -> None:
    from vibewhl.assembly.catalog import effect_catalog

    default_cat = effect_catalog()
    stage_checks = {
        "reverb": {"wet_level", "dry_level"},
        "convolution_reverb": {"wet", "dry"},
        "shimmer_reverb": {"wet", "dry"},
        "supermassive_reverb": {"wet", "dry"},
        "lomm": {"depth"},
        "dispersion": {"amount"},
    }
    for stage_name, legacy_params in stage_checks.items():
        params = {p["name"]: p for p in default_cat[stage_name]["parameters"]}
        assert "mix" in params, (
            f"{stage_name} missing canonical 'mix' in default catalog"
        )
        for lp in legacy_params:
            assert lp not in params, (
                f"{stage_name} leaked deprecated '{lp}' in default catalog"
            )

    dep_cat = effect_catalog(include_deprecated=True)
    for stage_name, legacy_params in stage_checks.items():
        params = {p["name"]: p for p in dep_cat[stage_name]["parameters"]}
        for lp in legacy_params:
            assert lp in params, (
                f"{stage_name} missing '{lp}' when include_deprecated=True"
            )
            assert params[lp].get("deprecated") is True

    standalone_default = effect_catalog(include_standalone=True)
    standalone_dep = effect_catalog(include_standalone=True, include_deprecated=True)
    for key in (
        "convolve_reverb",
        "standalone:shimmer_reverb",
        "standalone:supermassive_reverb",
    ):
        def_params = {p["name"] for p in standalone_default[key]["parameters"]}
        assert "mix" in def_params
        assert "wet" not in def_params
        assert "dry" not in def_params
        dep_params = {p["name"]: p for p in standalone_dep[key]["parameters"]}
        assert dep_params["wet"].get("deprecated") is True
        assert dep_params["dry"].get("deprecated") is True


# ------------------------------------------------------------------ Task 8 (306bc873)


@pytest.mark.runtime
def test_core_presets_shim_lazy_imports_lower_layers_without_assembly() -> None:
    code = """
import sys, warnings
from vibewhl.core import presets
from vibewhl.core.errors import VibewhlDeprecationWarning

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always", DeprecationWarning)
    fn = presets.build_fx_chain_from_preset
    val = presets._validate_preset_paths

assert callable(fn) and callable(val)
assert len(caught) == 2
assert all(issubclass(w.category, VibewhlDeprecationWarning) for w in caught)
assert "vibewhl.fx.presets" in sys.modules
assert "vibewhl.instruments._preset_validation" in sys.modules
assert "vibewhl.assembly.presets" not in sys.modules, "ADR 0010 violation: assembly.presets loaded!"
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\n{proc.stderr}\n{proc.stdout}"


# ------------------------------------------------------------------ Task 9 (7b27dcfe)


def test_unreferenced_private_fx_helpers_removed() -> None:
    from vibewhl.fx import master, vocal_dsp

    assert not hasattr(master, "_format_rg_peak")
    assert not hasattr(vocal_dsp, "_nearest_scale_midi")


# ------------------------------------------------------------------ Task 10 (bb0c9e8a)


def test_session_mixins_have_no_unused_validation_imports() -> None:
    assembly_dir = REPO_ROOT / "src" / "vibewhl" / "assembly"
    for path in sorted(assembly_dir.glob("_session_*.py")):
        src = path.read_text(encoding="utf-8")
        assert "ValidationIssue, ValidationReport  # noqa: F401" not in src, (
            f"Unused validation import remained in {path.name}"
        )

    # Public facade re-exports remain intact
    from vibewhl.core.validation import ValidationIssue, ValidationReport

    assert inspect.isclass(ValidationIssue)
    assert inspect.isclass(ValidationReport)
