"""Wave 8 code-health, deprecation-policy, and deduplication regression tests."""

from __future__ import annotations

import inspect
import warnings
from pathlib import Path

import numpy as np
import pytest

from vibewhl.core.buffer import AudioBuffer
from vibewhl.core.errors import VibewhlDeprecationWarning

# ------------------------------------------------------------------ Task 1 (1da45521)


def test_vibewhl_deprecation_warning_hierarchy_and_exports() -> None:
    """VibewhlDeprecationWarning subclasses DeprecationWarning and is re-exported cleanly."""
    import vibewhl.core
    from vibewhl.theory._errors import VibewhlDeprecationWarning as TheoryWarn

    assert issubclass(VibewhlDeprecationWarning, DeprecationWarning)
    assert vibewhl.core.VibewhlDeprecationWarning is TheoryWarn
    assert VibewhlDeprecationWarning is TheoryWarn


def test_racks_shim_emits_standardized_v040_deprecation() -> None:
    """vibewhl.fx.racks emits VibewhlDeprecationWarning with standardized v0.4.0 wording."""
    import importlib
    import sys

    sys.modules.pop("vibewhl.fx.racks", None)
    with pytest.warns(VibewhlDeprecationWarning, match=r"v0\.4\.0"):
        importlib.import_module("vibewhl.fx.racks")


# ------------------------------------------------------------------ Task 2 (2a1d7bf6)


def test_assembly_deprecation_warnings_point_to_caller_frame(tmp_path: Path) -> None:
    """All 5 assembly deprecation sites point to the user caller file, not internal assembly modules."""
    from vibewhl.assembly.session import Session
    from vibewhl.theory.tuning import TuningSystem

    this_file = str(Path(__file__).resolve())
    tuning_obj = TuningSystem.preset("12-TET")

    # 1. Session(tuning_system=...)
    with warnings.catch_warnings(record=True) as rec1:
        warnings.simplefilter("always", VibewhlDeprecationWarning)
        s = Session(bpm=120.0, tuning_system=tuning_obj)
    assert any(
        issubclass(w.category, VibewhlDeprecationWarning)
        and Path(w.filename).resolve() == Path(this_file)
        for w in rec1
    ), [(w.filename, str(w.message)) for w in rec1]

    # 2. session.tuning_system = ...
    with warnings.catch_warnings(record=True) as rec2:
        warnings.simplefilter("always", VibewhlDeprecationWarning)
        s.tuning_system = tuning_obj
    assert any(
        issubclass(w.category, VibewhlDeprecationWarning)
        and Path(w.filename).resolve() == Path(this_file)
        for w in rec2
    ), [(w.filename, str(w.message)) for w in rec2]

    # 3. track.gain_db = ...
    s.add_track("lead", AudioBuffer.silence(4800))
    trk = s.tracks["lead"]
    with warnings.catch_warnings(record=True) as rec3:
        warnings.simplefilter("always", VibewhlDeprecationWarning)
        trk.gain_db = -3.0
    assert any(
        issubclass(w.category, VibewhlDeprecationWarning)
        and Path(w.filename).resolve() == Path(this_file)
        for w in rec3
    ), [(w.filename, str(w.message)) for w in rec3]

    # 4. Session.validate(wav_subtype="PCM_24")
    with warnings.catch_warnings(record=True) as rec4:
        warnings.simplefilter("always", VibewhlDeprecationWarning)
        s.validate(wav_subtype="PCM_24")
    assert any(
        issubclass(w.category, VibewhlDeprecationWarning)
        and Path(w.filename).resolve() == Path(this_file)
        for w in rec4
    ), [(w.filename, str(w.message)) for w in rec4]

    # 5. Session.render(wav_subtype="PCM_24")
    with warnings.catch_warnings(record=True) as rec5:
        warnings.simplefilter("always", VibewhlDeprecationWarning)
        s.render(tmp_path / "render_out", wav_subtype="PCM_24")
    assert any(
        issubclass(w.category, VibewhlDeprecationWarning)
        and Path(w.filename).resolve() == Path(this_file)
        for w in rec5
    ), [(w.filename, str(w.message)) for w in rec5]


# ------------------------------------------------------------------ Task 3 (424e3282)


def test_param_deprecated_metadata_and_catalog_filtering() -> None:
    """Param.deprecated propagates through param_meta and filters out of effect_catalog by default."""
    from typing import Annotated

    from vibewhl.assembly.catalog import effect_catalog
    from vibewhl.core.catalog import param_meta
    from vibewhl.core.params import Param

    def _sample(
        keep: Annotated[float, Param(default=1.0)] = 1.0,
        legacy: Annotated[int | None, Param(deprecated=True)] = None,
    ) -> float:
        return keep

    meta = {entry["name"]: entry for entry in param_meta(_sample)}
    assert "deprecated" not in meta["keep"]
    assert meta["legacy"]["deprecated"] is True

    default_cat = effect_catalog()
    default_af_params = {
        p["name"]: p for p in default_cat["automated_filter"]["parameters"]
    }
    default_fb_params = {
        p["name"]: p for p in default_cat["future_bass_wobble"]["parameters"]
    }
    assert "hop" not in default_af_params
    assert "hop" not in default_fb_params

    full_cat = effect_catalog(include_deprecated=True)
    full_af_params = {p["name"]: p for p in full_cat["automated_filter"]["parameters"]}
    full_fb_params = {
        p["name"]: p for p in full_cat["future_bass_wobble"]["parameters"]
    }
    assert full_af_params["hop"]["deprecated"] is True
    assert full_fb_params["hop"]["deprecated"] is True


def test_hop_and_block_size_deprecation_shims() -> None:
    """Deprecated hop and block_size kwargs emit VibewhlDeprecationWarning and still run."""
    from vibewhl.core.automation import AutomationLane, AutomationPoint
    from vibewhl.core.timeline import Timeline
    from vibewhl.fx.chain import FXChain
    from vibewhl.fx.effects import automated_filter, future_bass_wobble
    from vibewhl.instruments.protocol import apply_block_lowpass

    buf = AudioBuffer(np.zeros((2, 2048), dtype=np.float32))
    lane = AutomationLane([AutomationPoint(0.0, 400.0), AutomationPoint(1.0, 2000.0)])
    tl = Timeline(bpm=120.0, beats_per_bar=4)
    with pytest.warns(VibewhlDeprecationWarning, match="hop"):
        automated_filter(buf, cutoff_lane=lane, timeline=tl, hop=64)
    seg = (0.0, 1.0, 0.5, "sine", 200.0, 4000.0, 0.5)
    with pytest.warns(VibewhlDeprecationWarning, match="hop"):
        future_bass_wobble(buf, segments=[seg], timeline=tl, hop=64)
    with pytest.warns(VibewhlDeprecationWarning, match="hop"):
        FXChain().automated_filter(cutoff_lane=lane, timeline=tl, hop=64)
    with pytest.warns(VibewhlDeprecationWarning, match="hop"):
        FXChain().future_bass_wobble(segments=[seg], timeline=tl, hop=64)
    with pytest.warns(VibewhlDeprecationWarning, match="block_size"):
        apply_block_lowpass(
            np.zeros((2, 512), dtype=np.float32),
            np.full(512, 1000.0, dtype=np.float32),
            block_size=64,
        )


# ------------------------------------------------------------------ Task 4 (48ed7f35)


def test_tail_preserving_fx_mixin_and_reverb_deprecated_wrappers() -> None:
    """Spatial FX inherit _TailPreservingFX and fx.reverb private wrappers emit VibewhlDeprecationWarning."""
    from vibewhl.fx import reverb as reverb_mod
    from vibewhl.fx._ecosystem_base import _TailPreservingFX
    from vibewhl.fx.aquanode_filters_eq import IRConvolve, IRForge
    from vibewhl.fx.aquanode_reverb_delay import AquatonReverb, DubEcho
    from vibewhl.fx.downspout_space_time import AmboFX, LoopdelayFX
    from vibewhl.fx.swtd_fx_space_color import SchallRaumFX, TimezoneFX

    for cls in (
        AquatonReverb,
        DubEcho,
        AmboFX,
        LoopdelayFX,
        SchallRaumFX,
        TimezoneFX,
        IRForge,
        IRConvolve,
    ):
        assert issubclass(cls, _TailPreservingFX), f"{cls.__name__} missing mixin"

    arr = np.ones((2, 1024), dtype=np.float32)
    with pytest.warns(VibewhlDeprecationWarning, match="validate_tail_sec"):
        assert reverb_mod._validate_tail_sec(1.5) == 1.5
    with pytest.warns(VibewhlDeprecationWarning, match="apply_tail_fade_out"):
        faded = reverb_mod._apply_tail_fade_out(arr.copy())
    assert faded.shape == arr.shape
    with pytest.warns(VibewhlDeprecationWarning, match="estimate_delay_tail_sec"):
        assert reverb_mod._estimate_delay_tail_sec(0.25, 0.5) > 0.25
    with pytest.warns(VibewhlDeprecationWarning, match="resolve_tail_samples"):
        out_len, _ = reverb_mod._resolve_tail_samples(
            1024, natural_tail_samples=512, preserve_tail=True, tail_sec=None
        )
    assert out_len == 1536


# ------------------------------------------------------------------ Task 5 (5234d73f)


def test_cli_common_helpers_and_acyclic_imports(tmp_path: Path) -> None:
    """cli_common provides shared Typer options and helpers without importing cli or cli_interchange."""
    import ast

    from vibewhl import cli_common
    from vibewhl.core.errors import AssetNotFoundError

    tree = ast.parse(Path(inspect.getfile(cli_common)).read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    assert "vibewhl.cli" not in imported
    assert "vibewhl.cli_interchange" not in imported

    missing = tmp_path / "does_not_exist.wav"
    with pytest.raises(AssetNotFoundError):
        cli_common.require_source_exists(missing)

    existing = tmp_path / "ok.wav"
    existing.write_bytes(b"")
    assert cli_common.require_source_exists(existing) == existing

    payload: dict[str, object] = {"ok": True}
    out_json = tmp_path / "summary.json"
    cli_common.finalize_import_outputs(
        payload,
        source=existing,
        output=out_json,
        scaffold=None,
        dry_run=False,
        force=True,
    )
    assert out_json.exists()
    assert payload["output"] == str(out_json)


# ------------------------------------------------------------------ Tasks 6, 10, 11


def test_dead_private_helpers_deleted() -> None:
    """Dead private helpers in sms_synth, cli_interchange, core.stems, and fx.effects are removed."""
    from vibewhl import cli_interchange
    from vibewhl.core import sms_synth, stems
    from vibewhl.fx import effects

    assert not hasattr(sms_synth, "_fast_griffin_lim")
    assert not hasattr(sms_synth, "_channel_total_mag")
    assert not hasattr(sms_synth, "_synthesize_channel")
    assert not hasattr(cli_interchange, "_session_to_notes_map")
    assert not hasattr(stems, "_reconstruct_stems_batched_f32")
    assert not hasattr(effects, "_wobble_lp_kernel")
    assert not hasattr(effects, "_wobble_lp_run")


# ------------------------------------------------------------------ Task 7 (90e941b8)


def test_midi_fx_chain_shared_forwarding_helpers() -> None:
    """MidiFXChain exposes _add_forwarded_stage and _add_lazy_class_stage and preserves behavior."""
    from vibewhl.core.midi_fx import MidiFXChain

    assert hasattr(MidiFXChain, "_add_forwarded_stage")
    assert hasattr(MidiFXChain, "_add_lazy_class_stage")

    chain = MidiFXChain().quantize(grid_beats=0.25).note_adder(intervals=(7,)).t0x1c()
    assert [s.name for s in chain.stages] == ["quantize", "note_adder", "t0x1c"]


# ------------------------------------------------------------------ Task 8 (cde196b1)


def test_score_data_copy_with_and_build_timeline() -> None:
    """ScoreData._copy_with, _assemble_imported_score, and _build_timeline work cleanly."""
    from vibewhl.core.score_io import ScoreData
    from vibewhl.core.timeline import _build_timeline
    from vibewhl.theory.events import NoteEvent

    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100)]
    score = ScoreData(parts={"piano": notes}, bpm=120.0, title="Test")
    copied = score._copy_with(bpm=140.0)
    assert copied.bpm == 140.0
    assert copied.title == "Test"
    assert copied.parts["piano"] == notes

    tl = _build_timeline(bpm=120.0, beats_per_bar=4)
    assert tl.bpm == 120.0
    assert tl.beats_per_bar == 4


# ------------------------------------------------------------------ Task 9 (e7687eca)


def test_catalog_cache_unification_and_core_registry_param_meta_shim() -> None:
    """Shared _CatalogSnapshotCache works and core.registry.param_meta emits VibewhlDeprecationWarning."""
    from vibewhl.assembly._catalog_cache import (
        _CatalogSnapshotCache,
        matches_catalog_entry,
    )
    from vibewhl.core import registry as core_registry

    cache = _CatalogSnapshotCache()
    calls = 0

    def _build() -> dict[str, dict[str, object]]:
        nonlocal calls
        calls += 1
        return {
            "alpha": {
                "name": "alpha",
                "namespace": "synth",
                "tags": ["pad"],
                "qualified_presets": ["synth:warm"],
            }
        }

    s1 = cache.get_cloned("k", _build)
    s2 = cache.get_cloned("k", _build)
    assert calls == 1
    s1["alpha"]["tags"].append("mutated")  # type: ignore[union-attr]
    assert s2["alpha"]["tags"] == ["pad"]
    assert matches_catalog_entry(s2["alpha"], "synth:warm")

    with pytest.warns(
        VibewhlDeprecationWarning, match="vibewhl.core.catalog.param_meta"
    ):
        meta = core_registry.param_meta(lambda x=1.0: x)
    assert any(entry["name"] == "x" for entry in meta)


# ------------------------------------------------------------------ Task 12 (e0a4a634)


def test_session_tuning_system_alias_registered() -> None:
    """tuning_system is registered in _DEPRECATED_SESSION_ALIASES while inspect() preserves key."""
    from vibewhl.assembly.session import _DEPRECATED_SESSION_ALIASES, Session

    assert "tuning_system" in _DEPRECATED_SESSION_ALIASES
    s = Session(bpm=120.0)
    info = s.inspect()
    assert "tuning_system" in info
