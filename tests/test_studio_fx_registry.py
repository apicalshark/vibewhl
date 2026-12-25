"""Contract tests for PR #203 studio FX FX_STAGE_REGISTRY registration and typed chain dispatch."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import vibewhl.fx as fx_pkg
from vibewhl.assembly import (
    Session,
    TrackTemplate,
    effect_catalog,
    export_dawproject,
    import_dawproject,
)
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.errors import ParameterValidationError
from vibewhl.core.presets import Preset
from vibewhl.fx import (
    ALLOWED_PRESET_STAGES,
    FX_STAGE_REGISTRY,
    AquatonReverb,
    AutoMorphEQ,
    CepstralIR,
    ChoraleFX,
    EcoSee,
    EcoSeeResult,
    FilterTableEQ,
    FXChain,
    Graphic7EQ,
    IRConvolve,
    KornkreisFX,
    LuftpumpeFX,
    ParametricEQBand,
    Pump3FX,
    ResonateBank,
    ScopeAnalyzer,
    SidechainComp,
    TranceGate,
    TuersteherFX,
    build_fx_chain_from_preset,
    preset_from_fx_chain,
)
from vibewhl.fx._studio_registry import _STUDIO_FX_SPECS, load_studio_fx_class

_STUDIO_FX_NAMES: tuple[str, ...] = tuple(sorted(_STUDIO_FX_SPECS))


def _make_test_buffer(n_samples: int = 2048) -> AudioBuffer:
    t = np.arange(n_samples, dtype=np.float32) / float(SAMPLE_RATE)
    left = 0.25 * np.sin(2.0 * np.pi * 220.0 * t) + 0.1 * np.sin(
        2.0 * np.pi * 660.0 * t
    )
    right = 0.25 * np.sin(2.0 * np.pi * 221.0 * t) + 0.1 * np.cos(
        2.0 * np.pi * 440.0 * t
    )
    return AudioBuffer(np.vstack([left, right]).astype(np.float32))


def test_lazy_loading_does_not_eagerly_import_scipy_or_studio_fx_modules() -> None:
    """Importing vibewhl.fx and FX_STAGE_REGISTRY must not eagerly import scipy or the 9 studio FX modules."""
    code = (
        "import sys\n"
        "import vibewhl.fx as fx\n"
        "reg = fx.FX_STAGE_REGISTRY\n"
        "assert 'AquatonReverb' in reg\n"
        "assert 'ChoraleFX' in reg\n"
        "assert 'KornkreisFX' in reg\n"
        "forbidden = (\n"
        "    'scipy',\n"
        "    'vibewhl.fx.aquanode_reverb_delay',\n"
        "    'vibewhl.fx.aquanode_filters_eq',\n"
        "    'vibewhl.fx.aquanode_mod_dynamics',\n"
        "    'vibewhl.fx.aquanode_spectral',\n"
        "    'vibewhl.fx.downspout_space_time',\n"
        "    'vibewhl.fx.downspout_filters_spectral',\n"
        "    'vibewhl.fx.downspout_dynamics_mix',\n"
        "    'vibewhl.fx.swtd_fx_space_color',\n"
        "    'vibewhl.fx.swtd_fx_dynamics_drive',\n"
        ")\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "assert not loaded, f'Eagerly imported forbidden modules: {loaded}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_all_160_studio_fx_registered_and_ecosee_excluded() -> None:
    assert len(_STUDIO_FX_NAMES) == 160
    for name in _STUDIO_FX_NAMES:
        assert name in FX_STAGE_REGISTRY, f"{name} missing from FX_STAGE_REGISTRY"
        assert name in ALLOWED_PRESET_STAGES, (
            f"{name} missing from ALLOWED_PRESET_STAGES"
        )
        assert not hasattr(FXChain, name), (
            f"FXChain should not define a dedicated fluent method for {name}"
        )
    assert "EcoSee" not in FX_STAGE_REGISTRY
    assert "EcoSee" not in ALLOWED_PRESET_STAGES
    assert "studio_fx" not in FX_STAGE_REGISTRY


def test_all_160_studio_fx_process_and_preset_roundtrip() -> None:
    """All 160 studio FX process stereo AudioBuffers via studio_fx/add_stage/add_processor and round-trip losslessly."""
    buf = _make_test_buffer(1024)
    for name in _STUDIO_FX_NAMES:
        cls = load_studio_fx_class(name)

        chain_declarative = FXChain().studio_fx(name)
        chain_stage = FXChain().add_stage(cls())
        chain_proc = FXChain().add_processor(cls())

        for chain in (chain_declarative, chain_stage, chain_proc):
            assert len(chain.stages) == 1
            slot = chain.stages[0]
            assert slot.is_plugin is False
            assert slot.method_name == name

        out_a = chain_declarative.process(buf)
        out_b = chain_proc.process(buf)
        assert isinstance(out_a, AudioBuffer)
        assert out_a.data.shape[0] == 2
        assert np.all(np.isfinite(out_a.data)), f"Non-finite output for {name}"
        assert np.allclose(out_a.data, out_b.data, atol=1e-6), (
            f"Non-deterministic output between studio_fx() and add_processor() for {name}"
        )

        # Lossless Preset JSON round-trip
        preset = preset_from_fx_chain(chain_stage, name=f"test_{name}")
        reloaded_preset = Preset.model_validate_json(preset.model_dump_json())
        rebuilt = build_fx_chain_from_preset(reloaded_preset)
        assert len(rebuilt.stages) == 1
        assert rebuilt.stages[0].method_name == name
        assert rebuilt.stages[0].is_plugin is False
        assert rebuilt.stages[0].params == chain_stage.stages[0].params


def test_tuple_fields_coerce_from_json_lists_on_deserialization() -> None:
    """Studio FX dataclass tuple fields survive JSON round-trip as Python tuples."""
    instances = [
        AutoMorphEQ(
            gains_a_db=(-2.0, 1.0, 0.0, 2.0, 1.5),
            gains_b_db=(2.5, -1.5, 1.0, -2.0, 3.0),
            freqs_hz=(100.0, 400.0, 1200.0, 4000.0, 10000.0),
        ),
        FilterTableEQ(
            freqs_hz=(30.0, 120.0, 600.0, 2400.0, 9000.0, 18000.0),
            gains_db=(1.0, -1.0, 0.5, 2.0, -0.5, 1.0),
        ),
        Graphic7EQ(gains_db=(1.0, -0.5, 0.0, 1.5, -1.0, 0.5, 2.0)),
        ResonateBank(midi_notes=(48, 55, 60, 67)),
        TranceGate(pattern=(1.0, 0.0, 1.0, 0.5)),
        LuftpumpeFX(
            curve=(
                0.0,
                0.1,
                0.2,
                0.3,
                0.4,
                0.5,
                0.6,
                0.7,
                0.8,
                0.85,
                0.9,
                0.92,
                0.95,
                0.97,
                0.99,
                1.0,
            )
        ),
        Pump3FX(grid=(1, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0)),
        TuersteherFX(steps=(1, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 0)),
    ]
    chain = FXChain()
    for inst in instances:
        chain.add_stage(inst)

    preset = preset_from_fx_chain(chain, name="tuple_roundtrip")
    reloaded = build_fx_chain_from_preset(
        Preset.model_validate_json(preset.model_dump_json())
    )
    assert len(reloaded.stages) == len(instances)
    for orig, stage in zip(instances, reloaded.stages, strict=True):
        assert type(stage.processor) is type(orig)
        assert stage.processor == orig


def test_cepstral_ir_excludes_cached_min_phase_and_audiobuffer_rejected() -> None:
    buf = _make_test_buffer(512)
    cep = CepstralIR(ir_len=128)
    _ = cep.process(buf)
    chain = FXChain().add_stage(cep)
    assert "_cached_min_phase" not in chain.stages[0].params

    preset = preset_from_fx_chain(chain, name="cepstral_ok")
    rebuilt = build_fx_chain_from_preset(
        Preset.model_validate_json(preset.model_dump_json())
    )
    assert rebuilt.stages[0].method_name == "CepstralIR"
    assert "_cached_min_phase" not in rebuilt.stages[0].params

    # Non-None AudioBuffer parameters must raise explicit ValueError
    with pytest.raises(ValueError, match="AudioBuffer"):
        preset_from_fx_chain(FXChain().add_stage(IRConvolve(ir=buf)), name="bad_ir")
    with pytest.raises(ValueError, match="AudioBuffer"):
        preset_from_fx_chain(
            FXChain().add_processor(SidechainComp(sidechain=buf)), name="bad_sc"
        )


def test_ecosee_rejected_by_fx_chain_and_standalone_compat_preserved() -> None:
    buf = _make_test_buffer(1024)
    eco = EcoSee()

    with pytest.raises(ParameterValidationError, match="EcoSee"):
        FXChain().add_stage(eco)  # type: ignore[arg-type]
    with pytest.raises(ParameterValidationError, match="EcoSee"):
        FXChain().add_processor(eco)
    with pytest.raises(ParameterValidationError, match="EcoSee"):
        FXChain().studio_fx(eco)
    with pytest.raises(ParameterValidationError, match="EcoSee"):
        FXChain().studio_fx(EcoSee)
    with pytest.raises(ParameterValidationError, match="EcoSee"):
        FXChain().studio_fx("EcoSee")

    # Standalone backward compatibility
    eco_res = eco.analyze(buf)
    assert isinstance(eco_res, EcoSeeResult)
    rev_out = AquatonReverb(decay_s=0.4)(buf)
    assert isinstance(rev_out, AudioBuffer)
    scope_out = ScopeAnalyzer().process(buf)
    assert isinstance(scope_out, AudioBuffer)


def test_track_template_and_session_strip_roundtrip_with_studio_fx() -> None:
    buf = _make_test_buffer(1024)
    session = Session(bpm=120.0, bars=1.0, title="StudioFXStrip")
    chain = (
        FXChain()
        .highpass(90.0)
        .studio_fx("AquatonReverb", decay_s=0.45, mix=0.35)
        .add_processor(ChoraleFX(mix=0.4))
    )
    session.add_track("lead", buf, fx=chain)
    session.add_bus("reverb_bus", fx=FXChain().add_stage(KornkreisFX(mix=0.3)))

    tpl = TrackTemplate.from_track(session.tracks["lead"], name="lead_tpl")
    tpl_reloaded = TrackTemplate.model_validate_json(tpl.model_dump_json())
    kwargs = tpl_reloaded.to_track_kwargs()
    rebuilt_fx = kwargs["fx"]
    assert rebuilt_fx is not None
    assert [s.method_name for s in rebuilt_fx.stages] == [
        "highpass",
        "AquatonReverb",
        "ChoraleFX",
    ]

    # Channel & bus strip serialization via Session
    channel_strip = session.save_channel_strip("lead")
    bus_strip = session.save_bus_strip("reverb_bus")
    session3 = Session(bpm=120.0, bars=1.0, title="StripReload")
    session3.add_track("lead", buf)
    session3.add_bus("reverb_bus")
    session3.apply_channel_strip("lead", channel_strip)
    session3.apply_bus_strip("reverb_bus", bus_strip)
    assert session3.tracks["lead"].fx is not None
    assert [s.method_name for s in session3.tracks["lead"].fx.stages] == [
        "highpass",
        "AquatonReverb",
        "ChoraleFX",
    ]
    assert session3.buses["reverb_bus"].fx is not None
    assert [s.method_name for s in session3.buses["reverb_bus"].fx.stages] == [
        "KornkreisFX"
    ]


def test_dawproject_roundtrip_standalone_and_mixed_studio_fx_chains(
    tmp_path: Path,
) -> None:
    buf = _make_test_buffer(2048)
    session = Session(bpm=124.0, bars=1.0, title="DawprojectStudioFX")
    session.add_track(
        "solo_studio",
        buf,
        fx=FXChain().studio_fx("AquatonReverb", decay_s=0.55, mix=0.35),
    )
    session.add_track(
        "mixed_eq_studio",
        buf,
        fx=(
            FXChain()
            .parametric_eq(
                bands=[
                    ParametricEQBand(
                        freq_hz=120.0, gain_db=-2.5, q=1.0, shape="low_shelf"
                    )
                ]
            )
            .add_stage(AquatonReverb(decay_s=0.65, mix=0.4))
            .add_processor(ChoraleFX(mix=0.25))
        ),
    )

    out_path = tmp_path / "studio_fx.dawproject"
    export_report = export_dawproject(session, out_path)
    assert out_path.is_file()
    assert not any(
        "Failed to serialize FXChain" in issue.detail for issue in export_report.dropped
    )

    imported, _import_report = import_dawproject(out_path)
    solo_fx = imported.tracks["solo_studio"].fx
    assert solo_fx is not None
    assert [s.method_name for s in solo_fx.stages] == ["AquatonReverb"]
    assert solo_fx.stages[0].params["decay_s"] == pytest.approx(0.55)
    assert solo_fx.stages[0].params["mix"] == pytest.approx(0.35)

    mixed_fx = imported.tracks["mixed_eq_studio"].fx
    assert mixed_fx is not None
    assert [s.method_name for s in mixed_fx.stages] == [
        "parametric_eq",
        "AquatonReverb",
        "ChoraleFX",
    ]
    assert mixed_fx.stages[1].params["decay_s"] == pytest.approx(0.65)
    assert mixed_fx.stages[2].params["mix"] == pytest.approx(0.25)

    # Non-serializable stage records explicit InterchangeIssue instead of silently failing
    bad_session = Session(bpm=120.0, bars=1.0, title="BadSidecar")
    bad_session.add_track("bad_ir", buf, fx=FXChain().add_stage(IRConvolve(ir=buf)))
    bad_report = export_dawproject(bad_session, tmp_path / "bad_ir.dawproject")
    assert any(
        issue.category == "effects"
        and "track_bad_ir_fx" in issue.item
        and "AudioBuffer" in issue.detail
        for issue in bad_report.dropped
    )


def test_effect_catalog_classification_and_master_helpers_facade_parity() -> None:
    ec = effect_catalog()
    assert ec["EcoSee"]["kind"] == "analyzer"
    assert ec["measure_true_peak_dbtp"]["kind"] == "utility_helper"
    assert ec["generate_ir"]["kind"] == "utility_helper"

    for name in _STUDIO_FX_NAMES:
        assert name in ec
        assert ec[name]["kind"] == "fx_chain_stage"
        assert ec[name]["description"]
        assert ec[name]["parameters"]

    for helper_name in (
        "apply_3band_mbc",
        "apply_soft_clipper",
        "apply_tape_warmth",
        "apply_ultrasonic_lowpass",
    ):
        assert helper_name in fx_pkg.__all__
        resolved = getattr(fx_pkg, helper_name)
        assert callable(resolved)
