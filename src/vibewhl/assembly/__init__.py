"""Layer 3 assembly package: multi-backend orchestration, discovery, presets, and interchange.

Imports downward from ``theory``, ``core``, ``fx``, ``instruments``, and ``assets``.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from vibewhl.assembly._hooks import (
    register_dawproject_handlers,
    register_rpp_handlers,
)
from vibewhl.core._hooks import (
    register_build_instrument_from_preset_handler as _register_build_instrument_from_preset_handler,
)

if TYPE_CHECKING:
    from vibewhl.assembly._parallel_render import (
        RenderTask,
        render_tasks_parallel,
        resolve_render_workers,
    )
    from vibewhl.assembly._session_preflight import (
        PreflightCheckItem,
        PreflightMixReport,
        run_session_preflight,
    )
    from vibewhl.assembly.album import (
        AlbumMasterReport,
        AlbumMontage,
        AlbumTrack,
    )
    from vibewhl.assembly.aquanode_palettes import (
        AQUANODE_PALETTES,
        AquanodePalette,
        get_aquanode_palette,
        list_aquanode_palettes,
    )
    from vibewhl.assembly.asset_bundle import (
        collect_session_assets,
        discover_session_assets,
        relink_session_assets,
    )
    from vibewhl.assembly.batch_processor import (
        BatchProcessItemResult,
        BatchProcessReport,
        batch_process_audio,
        expand_batch_inputs,
        format_batch_output_name,
    )
    from vibewhl.assembly.catalog import (
        CatalogRegistry,
        effect_catalog,
        export_catalog,
        get_catalog_registry,
        instrument_catalog,
        midi_fx_catalog,
        modulator_catalog,
        soundbank_catalog,
        studio_catalog,
        subsystem_catalog,
    )
    from vibewhl.assembly.dawproject import (
        export_dawproject,
        import_dawproject,
    )
    from vibewhl.assembly.drum_replace import (
        DrumReplaceResult,
        replace_drums,
        replace_session_drums,
        separate_session_stems,
    )
    from vibewhl.assembly.otio import (
        export_otio,
        import_otio,
    )
    from vibewhl.assembly.presets import (
        build_effect_rack_from_preset,
        build_fx_chain_from_preset,
        build_instrument_from_preset,
        build_midi_fx_chain_from_preset,
        build_midi_fx_rack_from_preset,
        preset_from_effect_rack,
        preset_from_fx_chain,
        preset_from_instrument,
        preset_from_midi_fx_chain,
        preset_from_midi_fx_rack,
    )
    from vibewhl.assembly.registry import (
        InstrumentRegistry,
        get_instrument_registry,
    )
    from vibewhl.assembly.render_queue import (
        RenderJob,
        RenderJobResult,
        RenderQueue,
        RenderQueueSummary,
    )
    from vibewhl.assembly.rpp import (
        export_rpp,
        import_rpp,
    )
    from vibewhl.assembly.session import (
        Bus,
        ControlRoomConfig,
        CueMix,
        FolderTrack,
        ListenConfig,
        MixLinkGroup,
        MixSnapshot,
        MixVariant,
        ModulationRoute,
        PreviewResult,
        ReferenceABResult,
        RenderBundle,
        RenderPlan,
        RenderProgressEvent,
        SendRoute,
        SendTap,
        Session,
        SidechainRoute,
        Track,
        ValidationIssue,
        ValidationReport,
        VCAGroup,
    )
    from vibewhl.assembly.spatial_scene import SpatialScene, SpatialSource
    from vibewhl.assembly.track_template import TrackTemplate
    from vibewhl.assembly.workflow import create_studio_session


def _lazy_export_dawproject(*args: Any, **kwargs: Any) -> Any:
    from vibewhl.assembly.dawproject import export_dawproject

    return export_dawproject(*args, **kwargs)


def _lazy_import_dawproject(*args: Any, **kwargs: Any) -> Any:
    from vibewhl.assembly.dawproject import import_dawproject

    return import_dawproject(*args, **kwargs)


def _lazy_export_rpp(*args: Any, **kwargs: Any) -> Any:
    from vibewhl.assembly.rpp import export_rpp

    return export_rpp(*args, **kwargs)


def _lazy_import_rpp(*args: Any, **kwargs: Any) -> Any:
    from vibewhl.assembly.rpp import import_rpp

    return import_rpp(*args, **kwargs)


def _lazy_build_instrument_from_preset(*args: Any, **kwargs: Any) -> Any:
    from vibewhl.assembly.presets import build_instrument_from_preset

    return build_instrument_from_preset(*args, **kwargs)


register_dawproject_handlers(_lazy_export_dawproject, _lazy_import_dawproject)
register_rpp_handlers(_lazy_export_rpp, _lazy_import_rpp)
_register_build_instrument_from_preset_handler(_lazy_build_instrument_from_preset)

_LAZY_IMPORTS: dict[str, str] = {
    "AQUANODE_PALETTES": "vibewhl.assembly.aquanode_palettes",
    "AlbumMasterReport": "vibewhl.assembly.album",
    "AlbumMontage": "vibewhl.assembly.album",
    "AlbumTrack": "vibewhl.assembly.album",
    "AquanodePalette": "vibewhl.assembly.aquanode_palettes",
    "Bus": "vibewhl.assembly.session",
    "CatalogRegistry": "vibewhl.assembly.catalog",
    "ControlRoomConfig": "vibewhl.assembly.session",
    "CueMix": "vibewhl.assembly.session",
    "DrumReplaceResult": "vibewhl.assembly.drum_replace",
    "FolderTrack": "vibewhl.assembly.session",
    "InstrumentRegistry": "vibewhl.assembly.registry",
    "ListenConfig": "vibewhl.assembly.session",
    "MixLinkGroup": "vibewhl.assembly.session",
    "MixSnapshot": "vibewhl.assembly.session",
    "MixVariant": "vibewhl.assembly.session",
    "ModulationRoute": "vibewhl.assembly.session",
    "PreviewResult": "vibewhl.assembly.session",
    "ReferenceABResult": "vibewhl.assembly.session",
    "RenderBundle": "vibewhl.assembly.session",
    "RenderJob": "vibewhl.assembly.render_queue",
    "RenderJobResult": "vibewhl.assembly.render_queue",
    "RenderPlan": "vibewhl.assembly.session",
    "RenderProgressEvent": "vibewhl.assembly.session",
    "RenderQueue": "vibewhl.assembly.render_queue",
    "RenderQueueSummary": "vibewhl.assembly.render_queue",
    "RenderTask": "vibewhl.assembly._parallel_render",
    "SendRoute": "vibewhl.assembly.session",
    "SendTap": "vibewhl.assembly.session",
    "Session": "vibewhl.assembly.session",
    "SidechainRoute": "vibewhl.assembly.session",
    "SpatialScene": "vibewhl.assembly.spatial_scene",
    "SpatialSource": "vibewhl.assembly.spatial_scene",
    "Track": "vibewhl.assembly.session",
    "TrackTemplate": "vibewhl.assembly.track_template",
    "VCAGroup": "vibewhl.assembly.session",
    "ValidationIssue": "vibewhl.assembly.session",
    "ValidationReport": "vibewhl.assembly.session",
    "build_effect_rack_from_preset": "vibewhl.assembly.presets",
    "build_fx_chain_from_preset": "vibewhl.assembly.presets",
    "build_instrument_from_preset": "vibewhl.assembly.presets",
    "build_midi_fx_chain_from_preset": "vibewhl.assembly.presets",
    "build_midi_fx_rack_from_preset": "vibewhl.assembly.presets",
    "collect_session_assets": "vibewhl.assembly.asset_bundle",
    "create_studio_session": "vibewhl.assembly.workflow",
    "discover_session_assets": "vibewhl.assembly.asset_bundle",
    "relink_session_assets": "vibewhl.assembly.asset_bundle",
    "render_tasks_parallel": "vibewhl.assembly._parallel_render",
    "resolve_render_workers": "vibewhl.assembly._parallel_render",
    "effect_catalog": "vibewhl.assembly.catalog",
    "export_catalog": "vibewhl.assembly.catalog",
    "export_dawproject": "vibewhl.assembly.dawproject",
    "export_otio": "vibewhl.assembly.otio",
    "import_otio": "vibewhl.assembly.otio",
    "export_rpp": "vibewhl.assembly.rpp",
    "get_aquanode_palette": "vibewhl.assembly.aquanode_palettes",
    "get_catalog_registry": "vibewhl.assembly.catalog",
    "get_instrument_registry": "vibewhl.assembly.registry",
    "import_dawproject": "vibewhl.assembly.dawproject",
    "import_rpp": "vibewhl.assembly.rpp",
    "instrument_catalog": "vibewhl.assembly.catalog",
    "list_aquanode_palettes": "vibewhl.assembly.aquanode_palettes",
    "midi_fx_catalog": "vibewhl.assembly.catalog",
    "modulator_catalog": "vibewhl.assembly.catalog",
    "preset_from_effect_rack": "vibewhl.assembly.presets",
    "preset_from_fx_chain": "vibewhl.assembly.presets",
    "preset_from_instrument": "vibewhl.assembly.presets",
    "preset_from_midi_fx_chain": "vibewhl.assembly.presets",
    "preset_from_midi_fx_rack": "vibewhl.assembly.presets",
    "replace_drums": "vibewhl.assembly.drum_replace",
    "replace_session_drums": "vibewhl.assembly.drum_replace",
    "separate_session_stems": "vibewhl.assembly.drum_replace",
    "soundbank_catalog": "vibewhl.assembly.catalog",
    "studio_catalog": "vibewhl.assembly.catalog",
    "subsystem_catalog": "vibewhl.assembly.catalog",
    "PreflightCheckItem": "vibewhl.assembly._session_preflight",
    "PreflightMixReport": "vibewhl.assembly._session_preflight",
    "run_session_preflight": "vibewhl.assembly._session_preflight",
    "BatchProcessItemResult": "vibewhl.assembly.batch_processor",
    "BatchProcessReport": "vibewhl.assembly.batch_processor",
    "batch_process_audio": "vibewhl.assembly.batch_processor",
    "expand_batch_inputs": "vibewhl.assembly.batch_processor",
    "format_batch_output_name": "vibewhl.assembly.batch_processor",
}

__all__ = [
    "AQUANODE_PALETTES",
    "AlbumMasterReport",
    "AlbumMontage",
    "AlbumTrack",
    "AquanodePalette",
    "BatchProcessItemResult",
    "BatchProcessReport",
    "Bus",
    "CatalogRegistry",
    "ControlRoomConfig",
    "CueMix",
    "DrumReplaceResult",
    "FolderTrack",
    "InstrumentRegistry",
    "ListenConfig",
    "MixLinkGroup",
    "MixSnapshot",
    "MixVariant",
    "ModulationRoute",
    "PreflightCheckItem",
    "PreflightMixReport",
    "PreviewResult",
    "ReferenceABResult",
    "RenderBundle",
    "RenderJob",
    "RenderJobResult",
    "RenderPlan",
    "RenderProgressEvent",
    "RenderQueue",
    "RenderQueueSummary",
    "RenderTask",
    "SendRoute",
    "SendTap",
    "Session",
    "SidechainRoute",
    "SpatialScene",
    "SpatialSource",
    "Track",
    "TrackTemplate",
    "VCAGroup",
    "ValidationIssue",
    "ValidationReport",
    "batch_process_audio",
    "build_effect_rack_from_preset",
    "build_fx_chain_from_preset",
    "build_instrument_from_preset",
    "build_midi_fx_chain_from_preset",
    "build_midi_fx_rack_from_preset",
    "collect_session_assets",
    "create_studio_session",
    "discover_session_assets",
    "effect_catalog",
    "expand_batch_inputs",
    "export_catalog",
    "export_dawproject",
    "export_otio",
    "export_rpp",
    "format_batch_output_name",
    "get_aquanode_palette",
    "get_catalog_registry",
    "get_instrument_registry",
    "import_dawproject",
    "import_otio",
    "import_rpp",
    "instrument_catalog",
    "list_aquanode_palettes",
    "midi_fx_catalog",
    "modulator_catalog",
    "preset_from_effect_rack",
    "preset_from_fx_chain",
    "preset_from_instrument",
    "preset_from_midi_fx_chain",
    "preset_from_midi_fx_rack",
    "relink_session_assets",
    "render_tasks_parallel",
    "replace_drums",
    "replace_session_drums",
    "resolve_render_workers",
    "run_session_preflight",
    "separate_session_stems",
    "soundbank_catalog",
    "studio_catalog",
    "subsystem_catalog",
]


def __getattr__(name: str) -> Any:
    module_name = _LAZY_IMPORTS.get(name)
    if module_name is not None:
        module = importlib.import_module(module_name)
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
