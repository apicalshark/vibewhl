"""Pure-Python Bitwig ``.multisample`` and DecentSampler ``.dspreset`` I/O.

Uses only the Python standard library (``zipfile``, ``xml.etree.ElementTree``)
via :mod:`vibewhl.instruments._multisample_codec` plus
:mod:`vibewhl.core._archive_security` (XXE/DOCTYPE and ZIP traversal guards)
and :class:`vibewhl.core.interchange.InterchangeReport`.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from vibewhl.core.interchange import InterchangeReport
from vibewhl.instruments._multisample_codec import (
    _MAX_ARCHIVE_BYTES,
    _MAX_ARCHIVE_FILES,
    _MAX_SAMPLE_BYTES,
    _MAX_XML_BYTES,
    read_dspreset_zones,
    read_multisample_zones,
    write_dspreset_zones,
    write_multisample_zones,
)

if TYPE_CHECKING:
    from vibewhl.instruments.sampler import MultiZoneSampler

__all__ = [
    "export_dspreset",
    "export_multisample",
    "import_dspreset",
    "import_multisample",
]


def export_multisample(
    sampler: MultiZoneSampler,
    path: str | Path,
    *,
    name: str = "",
    category: str = "Synth",
    creator: str = "vibewhl",
) -> InterchangeReport:
    """Export a :class:`MultiZoneSampler` to a Bitwig ``.multisample`` ZIP archive."""
    return write_multisample_zones(
        sampler.zones,
        path,
        name=name,
        category=category,
        creator=creator,
    )


def import_multisample(
    path: str | Path,
    *,
    max_archive_bytes: int = _MAX_ARCHIVE_BYTES,
) -> tuple[MultiZoneSampler, InterchangeReport]:
    """Import a Bitwig ``.multisample`` archive into a :class:`MultiZoneSampler`."""
    from vibewhl.instruments.sampler import MultiZoneSampler, SampleZone

    zone_records, report = read_multisample_zones(
        path, max_archive_bytes=max_archive_bytes
    )
    zones = [
        SampleZone(
            source=z.buffer,
            lokey=z.lokey,
            hikey=z.hikey,
            root_note=z.root_note,
            lovel=z.lovel,
            hivel=z.hivel,
            rr_group=z.rr_group,
            gain_db=z.gain_db,
            tune_cents=z.tune_cents,
            loop=z.loop,
            loop_start=z.loop_start,
            loop_end=z.loop_end,
        )
        for z in zone_records
    ]
    return MultiZoneSampler(zones=zones), report


def export_dspreset(
    sampler: MultiZoneSampler,
    path: str | Path,
    *,
    samples_dir: str = "Samples",
    name: str = "",
) -> InterchangeReport:
    """Export a :class:`MultiZoneSampler` to a DecentSampler ``.dspreset`` XML file + WAVs."""
    return write_dspreset_zones(
        sampler.zones,
        path,
        samples_dir=samples_dir,
        name=name,
    )


def import_dspreset(
    path: str | Path,
    *,
    allow_external_paths: bool = False,
) -> tuple[MultiZoneSampler, InterchangeReport]:
    """Import a DecentSampler ``.dspreset`` XML preset into a :class:`MultiZoneSampler`."""
    from vibewhl.instruments.sampler import MultiZoneSampler, SampleZone

    zone_records, report = read_dspreset_zones(
        path, allow_external_paths=allow_external_paths
    )
    zones = [
        SampleZone(
            source=z.buffer,
            lokey=z.lokey,
            hikey=z.hikey,
            root_note=z.root_note,
            lovel=z.lovel,
            hivel=z.hivel,
            rr_group=z.rr_group,
            gain_db=z.gain_db,
            tune_cents=z.tune_cents,
            loop=z.loop,
            loop_start=z.loop_start,
            loop_end=z.loop_end,
        )
        for z in zone_records
    ]
    return MultiZoneSampler(zones=zones), report


_ = (_MAX_ARCHIVE_FILES, _MAX_SAMPLE_BYTES, _MAX_XML_BYTES)
