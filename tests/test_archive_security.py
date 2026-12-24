"""Direct unit tests for shared ZIP and XML archive security primitives."""

from __future__ import annotations

import io
import stat
import xml.etree.ElementTree as ET
import zipfile

import pytest

from vibewhl.core._archive_security import (
    parse_xml_bytes_safe,
    read_zip_member_bounded,
    validate_zip_member_path,
)
from vibewhl.core.errors import VibewhlError


class _CustomArchiveError(Exception):
    pass


class TestValidateZipMemberPath:
    def test_accepts_clean_relative_path(self) -> None:
        assert validate_zip_member_path("media/audio.wav") == "media/audio.wav"
        assert validate_zip_member_path("a\\b\\c.xml") == "a/b/c.xml"

    @pytest.mark.parametrize(
        "bad_path",
        [
            "",
            ".",
            "foo\x00bar.xml",
            "/etc/passwd",
            "\\Windows\\System32\\cmd.exe",
            "C:/secret.txt",
            "../escape.xml",
            "dir/../../escape.xml",
        ],
    )
    def test_rejects_traversal_absolute_and_invalid_paths(self, bad_path: str) -> None:
        with pytest.raises(_CustomArchiveError):
            validate_zip_member_path(
                bad_path,
                error_cls=_CustomArchiveError,
                archive_label="test archive",
            )


class TestReadZipMemberBounded:
    def test_reads_valid_member_within_limits(self) -> None:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("ok.txt", b"hello world")
        buf.seek(0)
        with zipfile.ZipFile(buf, "r") as zf:
            info = zf.getinfo("ok.txt")
            data = read_zip_member_bounded(
                zf,
                info,
                max_bytes=1024,
                total_budget_remaining=2048,
                total_limit=2048,
            )
        assert data == b"hello world"

    def test_rejects_symlink_entry(self) -> None:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zi = zipfile.ZipInfo("link.txt")
            zi.external_attr = (stat.S_IFLNK | 0o777) << 16
            zf.writestr(zi, b"/etc/passwd")
        buf.seek(0)
        with zipfile.ZipFile(buf, "r") as zf:
            info = zf.getinfo("link.txt")
            with pytest.raises(VibewhlError, match="Symlink entry rejected"):
                read_zip_member_bounded(
                    zf,
                    info,
                    max_bytes=1024,
                    total_budget_remaining=1024,
                    error_cls=VibewhlError,
                    archive_label=".dawproject",
                )

    def test_enforces_per_entry_and_cumulative_byte_limits(self) -> None:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("big.bin", b"x" * 200)
        buf.seek(0)
        with zipfile.ZipFile(buf, "r") as zf:
            info = zf.getinfo("big.bin")
            with pytest.raises(
                _CustomArchiveError, match="exceeds maximum allowed size"
            ):
                read_zip_member_bounded(
                    zf,
                    info,
                    max_bytes=100,
                    total_budget_remaining=1000,
                    error_cls=_CustomArchiveError,
                )
            with pytest.raises(
                _CustomArchiveError,
                match="cumulative uncompressed size exceeds maximum allowed limit",
            ):
                read_zip_member_bounded(
                    zf,
                    info,
                    max_bytes=1000,
                    total_budget_remaining=150,
                    total_limit=500,
                    error_cls=_CustomArchiveError,
                )


class TestParseXmlBytesSafe:
    def test_parses_valid_xml(self) -> None:
        root = parse_xml_bytes_safe(
            b"<root><child>ok</child></root>",
            context="doc.xml",
            max_xml_bytes=1024,
        )
        assert root.tag == "root"

    def test_rejects_oversized_xml(self) -> None:
        with pytest.raises(_CustomArchiveError, match="exceeds maximum allowed size"):
            parse_xml_bytes_safe(
                b"<root/>",
                context="doc.xml",
                max_xml_bytes=3,
                error_cls=_CustomArchiveError,
            )

    def test_reject_all_doctype_modes(self) -> None:
        external_dtd = (
            b'<?xml version="1.0"?>'
            b'<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN" '
            b'"http://www.musicxml.org/dtds/partwise.dtd">'
            b"<score-partwise/>"
        )
        with pytest.raises(_CustomArchiveError, match="<!DOCTYPE"):
            parse_xml_bytes_safe(
                external_dtd,
                context="doc.xml",
                max_xml_bytes=4096,
                error_cls=_CustomArchiveError,
                reject_all_doctype=True,
            )
        root = parse_xml_bytes_safe(
            external_dtd,
            context="score.xml",
            max_xml_bytes=4096,
            error_cls=_CustomArchiveError,
            reject_all_doctype=False,
        )
        assert root.tag == "score-partwise"

        internal_subset = (
            b'<?xml version="1.0"?>'
            b'<!DOCTYPE root [<!ENTITY xxe "boom">]>'
            b"<root>&xxe;</root>"
        )
        with pytest.raises(_CustomArchiveError, match="DOCTYPE|ENTITY"):
            parse_xml_bytes_safe(
                internal_subset,
                context="score.xml",
                max_xml_bytes=4096,
                error_cls=_CustomArchiveError,
                reject_all_doctype=False,
            )

    def test_preserves_et_parse_error_or_wraps_when_requested(self) -> None:
        malformed = b"<root><unclosed></root>"
        with pytest.raises(ET.ParseError):
            parse_xml_bytes_safe(
                malformed,
                context="bad.xml",
                max_xml_bytes=1024,
                wrap_parse_error=False,
            )
        with pytest.raises(_CustomArchiveError, match="Malformed XML"):
            parse_xml_bytes_safe(
                malformed,
                context="bad.xml",
                max_xml_bytes=1024,
                error_cls=_CustomArchiveError,
                wrap_parse_error=True,
            )
