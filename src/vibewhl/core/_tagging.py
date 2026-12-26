"""Leaf mutagen tagging adapter for WAV, FLAC, MP3, OGG, OPUS, AIFF, and M4A (#46)."""

from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from mutagen.aiff import AIFF
from mutagen.flac import FLAC, Picture
from mutagen.id3 import (
    APIC,
    CHAP,
    COMM,
    CTOC,
    ID3,
    TALB,
    TBPM,
    TCOM,
    TCON,
    TCOP,
    TDRC,
    TEXT,
    TIT1,
    TIT2,
    TKEY,
    TMOO,
    TOPE,
    TPE1,
    TPE2,
    TPE4,
    TPOS,
    TPRO,
    TPUB,
    TRCK,
    TSRC,
    TSSE,
    TXXX,
    USLT,
    WOAR,
    CTOCFlags,
)
from mutagen.mp3 import MP3
from mutagen.mp4 import MP4, MP4Cover
from mutagen.oggopus import OggOpus
from mutagen.oggvorbis import OggVorbis
from mutagen.wave import WAVE

_ID3_TEXT_FRAMES: dict[str, type] = {
    "title": TIT2,
    "artist": TPE1,
    "album": TALB,
    "album_artist": TPE2,
    "composer": TCOM,
    "songwriter": TEXT,
    "producer": TPRO,
    "arranger": TPE4,
    "original_artist": TOPE,
    "genre": TCON,
    "date": TDRC,
    "year": TDRC,
    "bpm": TBPM,
    "key": TKEY,
    "mood": TMOO,
    "grouping": TIT1,
    "isrc": TSRC,
    "copyright": TCOP,
    "publisher": TPUB,
    "encoder": TSSE,
}

_REPLAYGAIN_TXXX_MAP: dict[str, str] = {
    "replaygain_track_gain": "REPLAYGAIN_TRACK_GAIN",
    "replaygain_track_peak": "REPLAYGAIN_TRACK_PEAK",
    "replaygain_album_gain": "REPLAYGAIN_ALBUM_GAIN",
    "replaygain_album_peak": "REPLAYGAIN_ALBUM_PEAK",
    "r128_track_gain": "R128_TRACK_GAIN",
    "r128_album_gain": "R128_ALBUM_GAIN",
}

_VORBIS_MAP: dict[str, str] = {
    "title": "TITLE",
    "artist": "ARTIST",
    "album": "ALBUM",
    "album_artist": "ALBUMARTIST",
    "composer": "COMPOSER",
    "songwriter": "LYRICIST",
    "producer": "PRODUCER",
    "arranger": "ARRANGER",
    "original_artist": "ORIGINALARTIST",
    "website": "WEBSITE",
    "genre": "GENRE",
    "date": "DATE",
    "year": "DATE",
    "comment": "COMMENT",
    "bpm": "BPM",
    "key": "INITIALKEY",
    "mood": "MOOD",
    "grouping": "GROUPING",
    "isrc": "ISRC",
    "copyright": "COPYRIGHT",
    "publisher": "ORGANIZATION",
    "encoder": "ENCODER",
    "lyrics": "LYRICS",
    "track_number": "TRACKNUMBER",
    "track_total": "TRACKTOTAL",
    "disc_number": "DISCNUMBER",
    "disc_total": "DISCTOTAL",
    "replaygain_track_gain": "REPLAYGAIN_TRACK_GAIN",
    "replaygain_track_peak": "REPLAYGAIN_TRACK_PEAK",
    "replaygain_album_gain": "REPLAYGAIN_ALBUM_GAIN",
    "replaygain_album_peak": "REPLAYGAIN_ALBUM_PEAK",
    "r128_track_gain": "R128_TRACK_GAIN",
    "r128_album_gain": "R128_ALBUM_GAIN",
}

_MP4_TEXT_MAP: dict[str, str] = {
    "title": "\xa9nam",
    "artist": "\xa9ART",
    "album": "\xa9alb",
    "album_artist": "aART",
    "composer": "\xa9wrt",
    "genre": "\xa9gen",
    "date": "\xa9day",
    "year": "\xa9day",
    "comment": "\xa9cmt",
    "grouping": "\xa9grp",
    "copyright": "cprt",
    "encoder": "\xa9too",
    "lyrics": "\xa9lyr",
}

_MP4_FREEFORM_MAP: tuple[tuple[str, str], ...] = (
    ("isrc", "----:com.apple.iTunes:ISRC"),
    ("key", "----:com.apple.iTunes:initialkey"),
    ("mood", "----:com.apple.iTunes:MOOD"),
    ("publisher", "----:com.apple.iTunes:PUBLISHER"),
    ("songwriter", "----:com.apple.iTunes:LYRICIST"),
    ("producer", "----:com.apple.iTunes:PRODUCER"),
    ("arranger", "----:com.apple.iTunes:ARRANGER"),
    ("original_artist", "----:com.apple.iTunes:ORIGINALARTIST"),
    ("website", "----:com.apple.iTunes:WEBSITE"),
    ("replaygain_track_gain", "----:com.apple.iTunes:replaygain_track_gain"),
    ("replaygain_track_peak", "----:com.apple.iTunes:replaygain_track_peak"),
    ("replaygain_album_gain", "----:com.apple.iTunes:replaygain_album_gain"),
    ("replaygain_album_peak", "----:com.apple.iTunes:replaygain_album_peak"),
    ("r128_track_gain", "----:com.apple.iTunes:R128_TRACK_GAIN"),
    ("r128_album_gain", "----:com.apple.iTunes:R128_ALBUM_GAIN"),
)


def _format_vorbis_chapter_time(seconds: float) -> str:
    total_ms = max(0, round(float(seconds) * 1000.0))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{ms:03d}"


def _resolve_chapter_bounds(
    chapters: Sequence[tuple[float, float | None, str]],
    duration_seconds: float | None,
) -> list[tuple[float, float, str]]:
    ordered = sorted(chapters, key=lambda c: float(c[0]))
    resolved: list[tuple[float, float, str]] = []
    for idx, (start_s, end_s, title) in enumerate(ordered):
        s = max(0.0, float(start_s))
        if end_s is not None:
            e = max(s, float(end_s))
        elif idx + 1 < len(ordered):
            e = max(s, float(ordered[idx + 1][0]))
        elif duration_seconds is not None:
            e = max(s, float(duration_seconds))
        else:
            e = s
        resolved.append((s, e, str(title)))
    return resolved


def detect_cover_art_mime(data: bytes, explicit_mime: str | None = None) -> str:
    """Detect PNG or JPEG MIME type from cover art bytes or explicit override."""
    if explicit_mime:
        return explicit_mime
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    return "image/jpeg"


def _apply_id3_tags(
    id3: ID3,
    tags: Mapping[str, str],
    cover_art: bytes | None,
    cover_mime: str | None,
    chapters: Sequence[tuple[float, float | None, str]] = (),
    duration_seconds: float | None = None,
) -> set[str]:
    written: set[str] = set()
    for key, frame_cls in _ID3_TEXT_FRAMES.items():
        val = tags.get(key)
        if val is not None:
            id3.add(frame_cls(encoding=3, text=val))
            written.add(key)

    for key, desc in _REPLAYGAIN_TXXX_MAP.items():
        val = tags.get(key)
        if val is not None:
            id3.add(TXXX(encoding=3, desc=desc, text=[val]))
            written.add(key)

    if "comment" in tags:
        id3.add(COMM(encoding=3, lang="eng", desc="", text=tags["comment"]))
        written.add("comment")
    if "lyrics" in tags:
        id3.add(USLT(encoding=3, lang="eng", desc="", text=tags["lyrics"]))
        written.add("lyrics")
    if "website" in tags:
        id3.add(WOAR(url=tags["website"]))
        written.add("website")

    if "track_number" in tags or "track_total" in tags:
        tn = tags.get("track_number", "")
        tt = tags.get("track_total")
        trck = f"{tn}/{tt}" if tt else tn
        if trck:
            id3.add(TRCK(encoding=3, text=trck))
            if "track_number" in tags:
                written.add("track_number")
            if "track_total" in tags:
                written.add("track_total")

    if "disc_number" in tags or "disc_total" in tags:
        dn = tags.get("disc_number", "")
        dt = tags.get("disc_total")
        tpos = f"{dn}/{dt}" if dt else dn
        if tpos:
            id3.add(TPOS(encoding=3, text=tpos))
            if "disc_number" in tags:
                written.add("disc_number")
            if "disc_total" in tags:
                written.add("disc_total")

    if cover_art is not None:
        mime = detect_cover_art_mime(cover_art, cover_mime)
        id3.add(
            APIC(
                encoding=3,
                mime=mime,
                type=3,  # Front cover
                desc="Cover",
                data=cover_art,
            )
        )
        written.add("cover_art")

    if chapters:
        resolved_chapters = _resolve_chapter_bounds(chapters, duration_seconds)
        child_ids: list[str] = []
        for idx, (start_s, end_s, ch_title) in enumerate(resolved_chapters, start=1):
            elem_id = f"chp{idx}"
            child_ids.append(elem_id)
            sub_frames: list[object] = []
            if ch_title:
                sub_frames.append(TIT2(encoding=3, text=[ch_title]))
            id3.add(
                CHAP(
                    element_id=elem_id,
                    start_time=round(start_s * 1000.0),
                    end_time=round(end_s * 1000.0),
                    start_offset=0xFFFFFFFF,
                    end_offset=0xFFFFFFFF,
                    sub_frames=sub_frames,
                )
            )
        id3.add(
            CTOC(
                element_id="toc",
                flags=CTOCFlags.TOP_LEVEL | CTOCFlags.ORDERED,
                child_element_ids=child_ids,
                sub_frames=[],
            )
        )
        written.add("chapters")

    return written


def _apply_vorbis_chapters(
    container: object,
    chapters: Sequence[tuple[float, float | None, str]],
) -> bool:
    if not chapters:
        return False
    ordered = sorted(chapters, key=lambda c: float(c[0]))
    for idx, (start_s, _end_s, ch_title) in enumerate(ordered, start=1):
        prefix = f"CHAPTER{idx:03d}"
        container[prefix] = [_format_vorbis_chapter_time(start_s)]  # type: ignore[index]
        container[f"{prefix}NAME"] = [str(ch_title)]  # type: ignore[index]
    return True


def write_container_tags(
    path: Path,
    fmt: str,
    tags: Mapping[str, str],
    *,
    cover_art: bytes | None = None,
    cover_art_mime: str | None = None,
    chapters: Sequence[tuple[float, float | None, str]] = (),
    duration_seconds: float | None = None,
) -> set[str]:
    """Write container metadata tags, optional cover art, and chapters via mutagen.

    Returns the set of logical field keys written to ``path``.
    """
    if not tags and cover_art is None and not chapters:
        return set()

    fmt_low = fmt.lower()
    if fmt_low == "wav":
        audio = WAVE(str(path))
        if audio.tags is None:
            audio.add_tags()
        assert audio.tags is not None
        written = _apply_id3_tags(
            audio.tags,
            tags,
            cover_art,
            cover_art_mime,
            chapters=chapters,
            duration_seconds=duration_seconds,
        )
        audio.save(v2_version=3)
        return written

    if fmt_low == "aiff":
        audio_aif = AIFF(str(path))
        if audio_aif.tags is None:
            audio_aif.add_tags()
        assert audio_aif.tags is not None
        written = _apply_id3_tags(
            audio_aif.tags,
            tags,
            cover_art,
            cover_art_mime,
            chapters=chapters,
            duration_seconds=duration_seconds,
        )
        audio_aif.save(v2_version=3)
        return written

    if fmt_low == "mp3":
        audio_mp3 = MP3(str(path))
        if audio_mp3.tags is None:
            audio_mp3.add_tags()
        assert audio_mp3.tags is not None
        written = _apply_id3_tags(
            audio_mp3.tags,
            tags,
            cover_art,
            cover_art_mime,
            chapters=chapters,
            duration_seconds=duration_seconds,
        )
        audio_mp3.save(v2_version=3)
        return written

    if fmt_low == "flac":
        audio_flac = FLAC(str(path))
        written = set()
        for key, vkey in _VORBIS_MAP.items():
            val = tags.get(key)
            if val is not None:
                audio_flac[vkey] = [val]
                written.add(key)
        if cover_art is not None:
            pic = Picture()
            pic.type = 3
            pic.mime = detect_cover_art_mime(cover_art, cover_art_mime)
            pic.desc = "Cover"
            pic.data = cover_art
            audio_flac.add_picture(pic)
            written.add("cover_art")
        if _apply_vorbis_chapters(audio_flac, chapters):
            written.add("chapters")
        audio_flac.save()
        return written

    if fmt_low in ("ogg", "opus"):
        audio_ogg: OggVorbis | OggOpus = (
            OggOpus(str(path)) if fmt_low == "opus" else OggVorbis(str(path))
        )
        written = set()
        for key, vkey in _VORBIS_MAP.items():
            val = tags.get(key)
            if val is not None:
                audio_ogg[vkey] = [val]
                written.add(key)
        if cover_art is not None:
            pic = Picture()
            pic.type = 3
            pic.mime = detect_cover_art_mime(cover_art, cover_art_mime)
            pic.desc = "Cover"
            pic.data = cover_art
            audio_ogg["METADATA_BLOCK_PICTURE"] = [
                base64.b64encode(pic.write()).decode("ascii")
            ]
            written.add("cover_art")
        if _apply_vorbis_chapters(audio_ogg, chapters):
            written.add("chapters")
        audio_ogg.save()
        return written

    if fmt_low == "m4a":
        audio_mp4 = MP4(str(path))
        written = set()
        for key, atom in _MP4_TEXT_MAP.items():
            val = tags.get(key)
            if val is not None:
                audio_mp4[atom] = [val]
                written.add(key)
        if "bpm" in tags:
            try:
                audio_mp4["tmpo"] = [round(float(tags["bpm"]))]
                written.add("bpm")
            except ValueError:
                pass
        if "track_number" in tags:
            try:
                tn = int(tags["track_number"])
                tt = int(tags["track_total"]) if "track_total" in tags else 0
                audio_mp4["trkn"] = [(tn, tt)]
                written.add("track_number")
                if "track_total" in tags:
                    written.add("track_total")
            except ValueError:
                pass
        if "disc_number" in tags:
            try:
                dn = int(tags["disc_number"])
                dt = int(tags["disc_total"]) if "disc_total" in tags else 0
                audio_mp4["disk"] = [(dn, dt)]
                written.add("disc_number")
                if "disc_total" in tags:
                    written.add("disc_total")
            except ValueError:
                pass
        for freeform_key, atom_name in _MP4_FREEFORM_MAP:
            if freeform_key in tags:
                audio_mp4[atom_name] = [tags[freeform_key].encode("utf-8")]
                written.add(freeform_key)
        if cover_art is not None:
            mime = detect_cover_art_mime(cover_art, cover_art_mime)
            img_fmt = (
                MP4Cover.FORMAT_PNG if mime == "image/png" else MP4Cover.FORMAT_JPEG
            )
            audio_mp4["covr"] = [MP4Cover(cover_art, imageformat=img_fmt)]
            written.add("cover_art")
        audio_mp4.save()
        return written

    return set()


def read_container_tags(path: str | Path) -> dict[str, str]:
    """Read standard and release metadata tags via mutagen across supported formats."""
    p = Path(path)
    suffix = p.suffix.lower()
    out: dict[str, str] = {}

    def _read_id3(id3: ID3 | None) -> None:
        if id3 is None:
            return
        rev_text = {
            "TIT2": "title",
            "TPE1": "artist",
            "TALB": "album",
            "TPE2": "album_artist",
            "TCOM": "composer",
            "TEXT": "songwriter",
            "TPRO": "producer",
            "TPE4": "arranger",
            "TOPE": "original_artist",
            "TCON": "genre",
            "TDRC": "date",
            "TBPM": "bpm",
            "TKEY": "key",
            "TMOO": "mood",
            "TIT1": "grouping",
            "TSRC": "isrc",
            "TCOP": "copyright",
            "TPUB": "publisher",
            "TSSE": "encoder",
        }
        for fid, key in rev_text.items():
            frame = id3.get(fid)
            if frame is not None and getattr(frame, "text", None):
                out[key] = str(frame.text[0])
        rev_txxx = {v.lower(): k for k, v in _REPLAYGAIN_TXXX_MAP.items()}
        for frame in id3.getall("TXXX"):
            desc = str(getattr(frame, "desc", "")).strip().lower()
            if desc in rev_txxx and getattr(frame, "text", None):
                out[rev_txxx[desc]] = str(frame.text[0])
        for frame in id3.getall("COMM"):
            if getattr(frame, "text", None):
                out["comment"] = str(frame.text[0])
                break
        for frame in id3.getall("USLT"):
            if getattr(frame, "text", None):
                out["lyrics"] = str(frame.text)
                break
        for frame in id3.getall("WOAR"):
            if getattr(frame, "url", None):
                out["website"] = str(frame.url)
                break
        trck = id3.get("TRCK")
        if trck is not None and getattr(trck, "text", None):
            parts = str(trck.text[0]).split("/", 1)
            if parts[0]:
                out["track_number"] = parts[0]
            if len(parts) == 2 and parts[1]:
                out["track_total"] = parts[1]
        tpos = id3.get("TPOS")
        if tpos is not None and getattr(tpos, "text", None):
            parts = str(tpos.text[0]).split("/", 1)
            if parts[0]:
                out["disc_number"] = parts[0]
            if len(parts) == 2 and parts[1]:
                out["disc_total"] = parts[1]
        if id3.getall("APIC"):
            out["cover_art"] = "present"
        chaps = id3.getall("CHAP")
        if chaps:
            out["chapters"] = str(len(chaps))

    def _read_vorbis_mapping(container: Any) -> None:
        rev_v = {v.lower(): k for k, v in _VORBIS_MAP.items() if k != "year"}
        for k, vals in container.items():
            if not vals:
                continue
            kl = k.lower()
            if kl == "metadata_block_picture":
                continue
            if kl in rev_v:
                out[rev_v[kl]] = str(vals[0])
            else:
                out[kl] = str(vals[0])

    try:
        if suffix not in (
            ".wav",
            ".aif",
            ".aiff",
            ".mp3",
            ".flac",
            ".ogg",
            ".opus",
            ".m4a",
        ):
            with p.open("rb") as fh:
                hdr = fh.read(36)
            if hdr.startswith(b"ID3"):
                suffix = ".mp3"
            elif hdr.startswith(b"fLaC"):
                suffix = ".flac"
            elif hdr.startswith(b"OggS"):
                suffix = ".opus" if b"OpusHead" in hdr else ".ogg"
            elif len(hdr) >= 12 and hdr[:4] == b"RIFF" and hdr[8:12] == b"WAVE":
                suffix = ".wav"
            elif (
                len(hdr) >= 12
                and hdr[:4] == b"FORM"
                and hdr[8:12] in (b"AIFF", b"AIFC")
            ):
                suffix = ".aiff"
        if suffix == ".wav":
            _read_id3(WAVE(str(p)).tags)
        elif suffix in (".aif", ".aiff"):
            _read_id3(AIFF(str(p)).tags)
        elif suffix == ".mp3":
            _read_id3(MP3(str(p)).tags)
        elif suffix == ".flac":
            fl = FLAC(str(p))
            _read_vorbis_mapping(fl)
            if fl.pictures:
                out["cover_art"] = "present"
        elif suffix == ".ogg":
            og = OggVorbis(str(p))
            _read_vorbis_mapping(og)
            if "metadata_block_picture" in {k.lower() for k in og}:
                out["cover_art"] = "present"
        elif suffix == ".opus":
            op = OggOpus(str(p))
            _read_vorbis_mapping(op)
            if "metadata_block_picture" in {k.lower() for k in op}:
                out["cover_art"] = "present"
        elif suffix == ".m4a":
            mp4 = MP4(str(p))
            rev_m = {v: k for k, v in _MP4_TEXT_MAP.items() if k != "year"}
            for atom, key in rev_m.items():
                vals = mp4.get(atom)
                if vals:
                    out[key] = str(vals[0])
            if mp4.get("tmpo"):
                out["bpm"] = str(mp4["tmpo"][0])
            if mp4.get("trkn"):
                tn, tt = mp4["trkn"][0]
                if tn:
                    out["track_number"] = str(tn)
                if tt:
                    out["track_total"] = str(tt)
            if mp4.get("disk"):
                dn, dt = mp4["disk"][0]
                if dn:
                    out["disc_number"] = str(dn)
                if dt:
                    out["disc_total"] = str(dt)
            for key, atom in _MP4_FREEFORM_MAP:
                if mp4.get(atom):
                    out[key] = bytes(mp4[atom][0]).decode("utf-8", errors="replace")
            if mp4.get("covr"):
                out["cover_art"] = "present"
    except Exception:  # noqa: BLE001
        return out
    return out
