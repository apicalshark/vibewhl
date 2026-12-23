"""Layer 3 assembly package: multi-backend orchestration, discovery, presets, and interchange.

Imports downward from ``theory``, ``core``, ``fx``, ``instruments``, and ``assets``.
"""

from __future__ import annotations

import importlib
from typing import Any

from vibewhl.assembly._hooks import register_dawproject_handlers


def _lazy_export_dawproject(*args: Any, **kwargs: Any) -> Any:
    from vibewhl.assembly.dawproject import export_dawproject

    return export_dawproject(*args, **kwargs)


def _lazy_import_dawproject(*args: Any, **kwargs: Any) -> Any:
    from vibewhl.assembly.dawproject import import_dawproject

    return import_dawproject(*args, **kwargs)


register_dawproject_handlers(_lazy_export_dawproject, _lazy_import_dawproject)

_LAZY_IMPORTS: dict[str, str] = {
    "Bus": "vibewhl.assembly.session",
    "InstrumentRegistry": "vibewhl.assembly.registry",
    "ModulationRoute": "vibewhl.assembly.session",
    "PreviewResult": "vibewhl.assembly.session",
    "RenderBundle": "vibewhl.assembly.session",
    "SendRoute": "vibewhl.assembly.session",
    "Session": "vibewhl.assembly.session",
    "SidechainRoute": "vibewhl.assembly.session",
    "Track": "vibewhl.assembly.session",
    "VCAGroup": "vibewhl.assembly.session",
    "ValidationIssue": "vibewhl.assembly.session",
    "ValidationReport": "vibewhl.assembly.session",
    "build_fx_chain_from_preset": "vibewhl.assembly.presets",
    "build_instrument_from_preset": "vibewhl.assembly.presets",
    "build_midi_fx_chain_from_preset": "vibewhl.assembly.presets",
    "create_studio_session": "vibewhl.assembly.workflow",
    "effect_catalog": "vibewhl.assembly.catalog",
    "export_dawproject": "vibewhl.assembly.dawproject",
    "get_instrument_registry": "vibewhl.assembly.registry",
    "import_dawproject": "vibewhl.assembly.dawproject",
    "instrument_catalog": "vibewhl.assembly.catalog",
    "preset_from_fx_chain": "vibewhl.assembly.presets",
    "preset_from_instrument": "vibewhl.assembly.presets",
    "soundbank_catalog": "vibewhl.assembly.catalog",
}

__all__ = [
    "Bus",
    "InstrumentRegistry",
    "ModulationRoute",
    "PreviewResult",
    "RenderBundle",
    "SendRoute",
    "Session",
    "SidechainRoute",
    "Track",
    "VCAGroup",
    "ValidationIssue",
    "ValidationReport",
    "build_fx_chain_from_preset",
    "build_instrument_from_preset",
    "build_midi_fx_chain_from_preset",
    "create_studio_session",
    "effect_catalog",
    "export_dawproject",
    "get_instrument_registry",
    "import_dawproject",
    "instrument_catalog",
    "preset_from_fx_chain",
    "preset_from_instrument",
    "soundbank_catalog",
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
