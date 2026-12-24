"""Shared ZIP and XML archive security primitives for .dawproject and .mxl importers.

Leaf Layer 1 module (zero upward imports) providing:
- :func:`validate_zip_member_path`: rejects NUL bytes, absolute paths, Windows
  drive prefixes, and ``..`` directory traversal.
- :func:`read_zip_member_bounded`: rejects symlink ZIP entries (``stat.S_ISLNK``)
  and enforces per-entry and cumulative uncompressed byte caps while streaming.
- :func:`parse_xml_bytes_safe`: enforces XML size caps and rejects XML
  ``<!DOCTYPE``, ``<!ENTITY``, external entity references, and ``<!NOTATION``.
"""

from __future__ import annotations

import re
import stat
import xml.etree.ElementTree as ET
import zipfile
from pathlib import PurePosixPath
from xml.parsers import expat

_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")


def validate_zip_member_path(
    member_path: str,
    *,
    error_cls: type[Exception] = ValueError,
    archive_label: str = "archive",
) -> str:
    """Validate an archive member path to reject directory traversal and absolute paths."""
    if not member_path or "\x00" in member_path:
        raise error_cls(f"Invalid {archive_label} entry path: {member_path!r}")
    normalized = member_path.replace("\\", "/")
    if normalized.startswith("/") or _WINDOWS_DRIVE_RE.match(normalized):
        raise error_cls(
            f"Absolute {archive_label} entry path rejected for security: {member_path!r}"
        )
    parts = PurePosixPath(normalized).parts
    if ".." in parts:
        raise error_cls(
            f"Directory traversal in {archive_label} entry path rejected: {member_path!r}"
        )
    canon = PurePosixPath(normalized).as_posix()
    if canon in ("", "."):
        raise error_cls(f"Invalid {archive_label} entry path: {member_path!r}")
    return canon


def read_zip_member_bounded(
    zf: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    *,
    max_bytes: int,
    total_budget_remaining: int,
    total_limit: int | None = None,
    error_cls: type[Exception] = ValueError,
    archive_label: str = "archive",
) -> bytes:
    """Stream-read a ZIP member with symlink rejection and strict byte caps."""
    if stat.S_ISLNK(info.external_attr >> 16):
        raise error_cls(f"Symlink entry rejected in {archive_label}: {info.filename!r}")
    limit = min(max_bytes, total_budget_remaining)
    if info.file_size > max_bytes:
        raise error_cls(
            f"Archive entry {info.filename!r} exceeds maximum allowed size "
            f"({info.file_size} > {max_bytes} bytes)."
        )
    if info.file_size > total_budget_remaining:
        reported_total = (
            total_limit if total_limit is not None else total_budget_remaining
        )
        raise error_cls(
            f"Archive cumulative uncompressed size exceeds maximum allowed limit "
            f"({reported_total} bytes)."
        )
    chunks: list[bytes] = []
    read_total = 0
    with zf.open(info, "r") as stream:
        while True:
            chunk = stream.read(65536)
            if not chunk:
                break
            read_total += len(chunk)
            if read_total > limit:
                raise error_cls(
                    f"Archive entry {info.filename!r} exceeded uncompressed size limit "
                    f"({limit} bytes) while reading."
                )
            chunks.append(chunk)
    return b"".join(chunks)


def parse_xml_bytes_safe(
    data: bytes,
    *,
    context: str,
    max_xml_bytes: int,
    error_cls: type[Exception] = ValueError,
    reject_all_doctype: bool = True,
    wrap_parse_error: bool = False,
) -> ET.Element:
    """Reject oversized XML and parser-level DTD/ENTITY/NOTATION declarations."""
    if len(data) > max_xml_bytes:
        raise error_cls(
            f"XML document {context!r} exceeds maximum allowed size "
            f"({len(data)} > {max_xml_bytes} bytes)."
        )

    expat_parser = expat.ParserCreate(namespace_separator="}")

    def _handle_doctype(
        _doctype_name: str,
        _system_id: str | None,
        _public_id: str | None,
        has_internal_subset: int,
    ) -> None:
        if reject_all_doctype:
            raise error_cls(
                f"Disallowed XML <!DOCTYPE declaration rejected in {context!r}."
            )
        if has_internal_subset:
            raise error_cls(
                f"Disallowed XML internal <!DOCTYPE subset rejected in {context!r}."
            )

    def _reject_entity(*_args: object) -> None:
        raise error_cls(f"Disallowed XML <!ENTITY declaration rejected in {context!r}.")

    def _reject_external_entity(*_args: object) -> int:
        raise error_cls(
            f"Disallowed external XML ENTITY reference rejected in {context!r}."
        )

    def _reject_notation(*_args: object) -> None:
        raise error_cls(
            f"Disallowed XML <!NOTATION declaration (DOCTYPE/ENTITY) rejected in {context!r}."
        )

    expat_parser.StartDoctypeDeclHandler = _handle_doctype
    expat_parser.EntityDeclHandler = _reject_entity
    expat_parser.UnparsedEntityDeclHandler = _reject_entity
    expat_parser.ExternalEntityRefHandler = _reject_external_entity
    expat_parser.NotationDeclHandler = _reject_notation

    try:
        expat_parser.Parse(data, True)
    except expat.ExpatError as exc:
        if wrap_parse_error:
            raise error_cls(f"Malformed XML in {context!r}: {exc}") from exc
        err = ET.ParseError(str(exc))
        err.code = exc.code
        err.position = (exc.lineno, exc.offset)
        raise err from exc

    try:
        return ET.fromstring(data)
    except ET.ParseError as exc:
        if wrap_parse_error:
            raise error_cls(f"Malformed XML in {context!r}: {exc}") from exc
        raise


__all__ = [
    "parse_xml_bytes_safe",
    "read_zip_member_bounded",
    "validate_zip_member_path",
]
