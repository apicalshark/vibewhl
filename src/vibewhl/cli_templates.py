"""Offline starter Session templates for ``vibewhl init``."""

from __future__ import annotations

import contextlib
import os
import shutil
import warnings
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from vibewhl.core.errors import (
    AssetNotFoundError,
    ParameterValidationError,
    VibewhlDeprecationWarning,
)


def _validate_scaffold_source_path(
    path: Path,
    *,
    source_root: Path | None = None,
    parameter: str = "source",
) -> None:
    """Reject symlinks and out-of-root escapes in scaffolding source paths."""
    if path.is_symlink():
        raise ParameterValidationError(
            f"Symlink path is not allowed in project scaffolding: {path}",
            parameter=parameter,
            value=str(path),
        )
    if source_root is not None:
        root_resolved = source_root.resolve()
        try:
            path_resolved = path.resolve()
        except OSError as exc:
            raise ParameterValidationError(
                f"Unable to resolve scaffolding source path: {path}",
                parameter=parameter,
                value=str(path),
            ) from exc
        if not path_resolved.is_relative_to(root_resolved):
            raise ParameterValidationError(
                f"Scaffolding source path escapes source directory: {path}",
                parameter=parameter,
                value=str(path),
            )


def _resolve_scaffold_script_path(target_dir: Path, filename: str) -> Path:
    """Validate that ``filename`` is a single safe relative filename inside ``target_dir``."""
    if not isinstance(filename, str) or not filename.strip():
        raise ParameterValidationError(
            "Scaffold filename must be a non-empty relative filename.",
            parameter="filename",
            value=filename,
        )
    if "\x00" in filename or "\n" in filename or "\r" in filename:
        raise ParameterValidationError(
            f"Scaffold filename contains invalid control characters: {filename!r}",
            parameter="filename",
            value=filename,
        )
    if "/" in filename or "\\" in filename:
        raise ParameterValidationError(
            f"Scaffold filename must not contain path separators: {filename!r}",
            parameter="filename",
            value=filename,
        )
    win = PureWindowsPath(filename)
    if (
        PurePosixPath(filename).is_absolute()
        or win.is_absolute()
        or bool(win.drive)
        or filename in (".", "..")
    ):
        raise ParameterValidationError(
            f"Scaffold filename must be a single relative filename inside the target directory: {filename!r}",
            parameter="filename",
            value=filename,
        )
    script_path = target_dir / filename
    if script_path.is_symlink():
        raise ParameterValidationError(
            f"Refusing to write scaffold script through symlink: {script_path}",
            parameter="filename",
            value=filename,
        )
    root_resolved = target_dir.resolve()
    script_resolved = script_path.resolve()
    if not script_resolved.is_relative_to(root_resolved):
        raise ParameterValidationError(
            f"Scaffold filename escapes target directory '{root_resolved}': {filename!r}",
            parameter="filename",
            value=filename,
        )
    return script_path


def _copy_rpp_sibling_media(
    sibling_media: Path,
    dest_media: Path,
    *,
    source_root: Path,
) -> None:
    """Safely copy an RPP ``<stem>_media`` directory without following symlinks."""
    if sibling_media.is_symlink():
        raise ParameterValidationError(
            f"Symlink media directory is not allowed in RPP scaffolding: {sibling_media}",
            parameter="sibling_media",
            value=str(sibling_media),
        )
    root_resolved = source_root.resolve()
    sibling_resolved = sibling_media.resolve()
    if not sibling_resolved.is_relative_to(root_resolved):
        raise ParameterValidationError(
            f"RPP media directory escapes source project directory: {sibling_media}",
            parameter="sibling_media",
            value=str(sibling_media),
        )

    dirs_to_create: list[Path] = []
    files_to_copy: list[tuple[Path, Path]] = []

    for dirpath, dirnames, filenames in os.walk(sibling_media, followlinks=False):
        dir_path = Path(dirpath)
        if dir_path.is_symlink() or not dir_path.resolve().is_relative_to(
            root_resolved
        ):
            raise ParameterValidationError(
                f"Symlink or out-of-root directory is not allowed in RPP scaffolding: {dir_path}",
                parameter="sibling_media",
                value=str(dir_path),
            )
        rel_dir = dir_path.relative_to(sibling_media)
        dirs_to_create.append(dest_media / rel_dir)

        for dname in dirnames:
            sub_dir = dir_path / dname
            if sub_dir.is_symlink() or not sub_dir.resolve().is_relative_to(
                root_resolved
            ):
                raise ParameterValidationError(
                    f"Symlink or out-of-root directory is not allowed in RPP scaffolding: {sub_dir}",
                    parameter="sibling_media",
                    value=str(sub_dir),
                )

        for fname in filenames:
            src_file = dir_path / fname
            if src_file.is_symlink() or not src_file.resolve().is_relative_to(
                root_resolved
            ):
                raise ParameterValidationError(
                    f"Symlink or out-of-root file is not allowed in RPP scaffolding: {src_file}",
                    parameter="sibling_media",
                    value=str(src_file),
                )
            files_to_copy.append((src_file, dest_media / rel_dir / fname))

    for target_sub in dirs_to_create:
        target_sub.mkdir(parents=True, exist_ok=True)
    for src_file, dst_file in files_to_copy:
        shutil.copy2(src_file, dst_file)


_HOUSE_TEMPLATE = '''"""Offline House starter Session generated by ``vibewhl init``.

Run directly with ``python session.py`` or via ``vibewhl render session.py``.
Uses only bundled offline synths, procedural drums, and SFX (zero downloads).
"""

from pathlib import Path

from vibewhl import (
    DrumKit,
    FXChain,
    NoteEvent,
    SFX,
    Session,
    Synth,
    note_to_midi,
    voice_lead,
)


def build_session() -> Session:
    session = Session(bpm=124.0, bars=4.0, title="House Starter")
    tl = session.timeline
    total_beats = session.bars * session.beats_per_bar

    # 1. Procedural four-on-the-floor house kit
    kit = DrumKit(
        {
            36: "b-kick-house",
            38: "b-snare-trap",
            39: "b-clap-big",
            42: "b-hat-crisp",
            46: "b-openhat",
        }
    )
    drum_notes: list[NoteEvent] = []
    for bar in range(int(session.bars)):
        base = bar * 4.0
        for beat in range(4):
            drum_notes.append(
                NoteEvent(pitch=36, start_beat=base + beat, duration_beats=0.5, velocity=115)
            )
        drum_notes.append(NoteEvent(pitch=39, start_beat=base + 1.0, duration_beats=0.5, velocity=96))
        drum_notes.append(NoteEvent(pitch=39, start_beat=base + 3.0, duration_beats=0.5, velocity=100))
        for step in range(8):
            pitch = 46 if step % 2 == 1 else 42
            vel = 84 if step % 2 == 1 else 68
            drum_notes.append(
                NoteEvent(pitch=pitch, start_beat=base + step * 0.5, duration_beats=0.25, velocity=vel)
            )
    drums_buf = kit.render(drum_notes, timeline=tl, duration_beats=total_beats)

    # 2. Voice-led supersaw chords
    prog = voice_lead(["Am9", "Fmaj7", "Cmaj7", "G6"])
    pad_notes = [
        NoteEvent(pitch=midi, start_beat=i * 4.0, duration_beats=3.75, velocity=86)
        for i, voicing in enumerate(prog)
        for midi in voicing
    ]
    pad_buf = Synth("supersaw").render(pad_notes, timeline=tl, duration_beats=total_beats)

    # 3. Sub bass
    bass_roots = ["A1", "F1", "C2", "G1"]
    bass_notes = [
        NoteEvent(pitch=note_to_midi(root), start_beat=i * 4.0, duration_beats=3.5, velocity=104)
        for i, root in enumerate(bass_roots)
    ]
    bass_buf = Synth("reese_bass").render(bass_notes, timeline=tl, duration_beats=total_beats)

    # 4. Bar-4 transition riser
    riser_buf = SFX.render("riser", duration_seconds=tl.beats_to_seconds(4.0))

    session.add_track("drums", drums_buf, fader_db=-4.0)
    session.add_track(
        "chords",
        pad_buf,
        fader_db=-8.0,
        fx=FXChain().highpass(160.0).reverb(room_size=0.55, mix=0.22),
    )
    session.add_track("bass", bass_buf, fader_db=-6.0, fx=FXChain().lowpass(240.0))
    session.add_track("riser", riser_buf, fader_db=-11.0, offset_beats=12.0)
    session.add_sidechain(target="chords", trigger="drums", threshold_db=-24.0, ratio=4.0)
    session.add_sidechain(target="bass", trigger="drums", threshold_db=-22.0, ratio=5.0)
    return session


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "outputs"
    bundle = build_session().render(out_dir, target_lufs=-14.0, ceiling_dbtp=-1.0)
    print(f"Mastered mix: {bundle.mix_path}")
    print(f"Stems:        {sorted(bundle.stems.keys())}")


if __name__ == "__main__":
    main()
'''

_AMBIENT_TEMPLATE = '''"""Offline Ambient starter Session generated by ``vibewhl init``.

Run directly with ``python session.py`` or via ``vibewhl render session.py``.
Uses only bundled offline synths and procedural SFX (zero downloads).
"""

from pathlib import Path

from vibewhl import (
    FXChain,
    NoteEvent,
    SFX,
    Session,
    Synth,
    note_to_midi,
    voice_lead,
)


def build_session() -> Session:
    session = Session(bpm=76.0, bars=4.0, title="Ambient Starter")
    tl = session.timeline
    total_beats = session.bars * session.beats_per_bar

    # 1. Lush evolving pad chords
    prog = voice_lead(["Dm9", "Bbmaj7"])
    pad_notes = [
        NoteEvent(pitch=midi, start_beat=i * 8.0, duration_beats=7.8, velocity=78)
        for i, voicing in enumerate(prog)
        for midi in voicing
    ]
    pad_buf = Synth("lush_pad").render(pad_notes, timeline=tl, duration_beats=total_beats)

    # 2. Sparse bell arpeggio
    arp_pitches = ["D5", "A4", "F5", "E5", "C5", "A4", "G4", "F4"]
    bell_notes = [
        NoteEvent(
            pitch=note_to_midi(name),
            start_beat=idx * 2.0 + 0.5,
            duration_beats=1.5,
            velocity=72,
        )
        for idx, name in enumerate(arp_pitches)
    ]
    bell_buf = Synth("fm_bell").render(bell_notes, timeline=tl, duration_beats=total_beats)

    # 3. Gentle shimmer and wind texture
    dur_sec = tl.beats_to_seconds(total_beats)
    shimmer_buf = SFX.render("shimmer", duration_seconds=dur_sec)
    wind_buf = SFX.render("wind", duration_seconds=dur_sec)

    session.add_track(
        "pad",
        pad_buf,
        fader_db=-4.0,
        fx=FXChain().highpass(90.0).reverb(room_size=0.82, mix=0.4),
    )
    session.add_track(
        "bells",
        bell_buf,
        fader_db=-9.0,
        pan=0.2,
        fx=FXChain().delay(delay_seconds=0.38, feedback=0.35, mix=0.3).reverb(room_size=0.75, mix=0.35),
    )
    session.add_track("shimmer", shimmer_buf, fader_db=-14.0)
    session.add_track("wind", wind_buf, fader_db=-18.0)
    return session


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "outputs"
    bundle = build_session().render(out_dir, target_lufs=-16.0, ceiling_dbtp=-1.0)
    print(f"Mastered mix: {bundle.mix_path}")
    print(f"Stems:        {sorted(bundle.stems.keys())}")


if __name__ == "__main__":
    main()
'''

_SFX_TEMPLATE = '''"""Offline Procedural SFX Session generated by ``vibewhl init``.

Run directly with ``python session.py`` or via ``vibewhl render session.py``.
Uses only bundled offline procedural SFX and drum synthesis (zero downloads).
"""

from pathlib import Path

from vibewhl import (
    FXChain,
    SFX,
    Session,
)
from vibewhl.instruments import render_drum_preset


def build_session() -> Session:
    session = Session(bpm=120.0, bars=3.0, title="SFX Starter")
    tl = session.timeline

    # 1. Tension riser leading into bar 2
    riser_buf = SFX.render("riser", duration_seconds=tl.bars_to_seconds(1.0))

    # 2. Sub drop + cinematic impact on bar 2 downbeat
    impact_buf = SFX.render("impact", duration_seconds=2.0)
    sub_drop_buf = SFX.render("sub_drop", duration_seconds=2.0)

    # 3. Sci-fi laser accent and procedural vinyl texture bed
    laser_buf = SFX.render("laser", duration_seconds=0.8)
    vinyl_buf = render_drum_preset("b-tex-vinyl")

    session.add_track("riser", riser_buf, fader_db=-4.0)
    session.add_track(
        "impact",
        impact_buf,
        fader_db=-2.0,
        offset_beats=4.0,
        fx=FXChain().reverb(room_size=0.7, mix=0.28),
    )
    session.add_track(
        "sub_drop",
        sub_drop_buf,
        fader_db=-5.0,
        offset_beats=4.0,
    )
    session.add_track(
        "laser",
        laser_buf,
        fader_db=-7.0,
        pan=-0.25,
        offset_beats=8.0,
    )
    session.add_track("texture", vinyl_buf, fader_db=-16.0)
    return session


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "outputs"
    bundle = build_session().render(out_dir, target_lufs=-14.0, ceiling_dbtp=-1.0)
    print(f"Mastered mix: {bundle.mix_path}")
    print(f"Stems:        {sorted(bundle.stems.keys())}")


if __name__ == "__main__":
    main()
'''


def _make_genre_template(
    *,
    genre_key: str,
    title: str,
    bpm: float,
    chords: list[str],
    bass_roots: list[str],
    pad_synth: str,
    bass_synth: str,
    lead_synth: str,
    target_lufs: float,
    with_drums: bool = True,
) -> str:
    """Build a runnable, 100% offline starter Session script for a GENRE_PALETTES genre."""
    drum_block = (
        """    kit = DrumKit(
        {
            36: "b-kick-house",
            38: "b-snare-trap",
            42: "b-hat-crisp",
        }
    )
    drum_notes: list[NoteEvent] = []
    for bar in range(int(session.bars)):
        base = bar * 4.0
        drum_notes.append(NoteEvent(pitch=36, start_beat=base + 0.0, duration_beats=0.5, velocity=112))
        drum_notes.append(NoteEvent(pitch=38, start_beat=base + 1.0, duration_beats=0.5, velocity=96))
        drum_notes.append(NoteEvent(pitch=36, start_beat=base + 2.0, duration_beats=0.5, velocity=108))
        drum_notes.append(NoteEvent(pitch=38, start_beat=base + 3.0, duration_beats=0.5, velocity=98))
        for step in range(8):
            drum_notes.append(
                NoteEvent(pitch=42, start_beat=base + step * 0.5, duration_beats=0.25, velocity=72)
            )
    drums_buf = kit.render(drum_notes, timeline=tl, duration_beats=total_beats)
    session.add_track("drums", drums_buf, bus="drums", fader_db=-3.0)
"""
        if with_drums
        else ""
    )
    return f'''"""Offline {title} starter Session generated by ``vibewhl init --template {genre_key}``.

Run directly with ``python song.py`` or via ``vibewhl render song.py``.
Uses only bundled offline synths and procedural drums (zero downloads).
"""

from pathlib import Path

from vibewhl.assembly import create_studio_session
from vibewhl.core import NoteEvent
from vibewhl.fx import FXChain
from vibewhl.instruments import DrumKit, Synth
from vibewhl.theory import note_to_midi, voice_lead


def build_session():
    session = create_studio_session(bpm={bpm!r}, bars=4.0, title={title!r})
    tl = session.timeline
    total_beats = session.bars * session.beats_per_bar

{drum_block}    prog = voice_lead({chords!r})
    pad_notes = [
        NoteEvent(pitch=midi, start_beat=i * 4.0, duration_beats=3.75, velocity=84)
        for i, voicing in enumerate(prog)
        for midi in voicing
    ]
    pad_buf = Synth({pad_synth!r}).render(pad_notes, timeline=tl, duration_beats=total_beats)
    session.add_track(
        "chords",
        pad_buf,
        bus="keys",
        fader_db=-10.0,
        fx=FXChain().highpass(120.0).reverb(room_size=0.5, mix=0.22),
    )

    bass_notes = [
        NoteEvent(pitch=note_to_midi(root), start_beat=i * 4.0, duration_beats=3.5, velocity=100)
        for i, root in enumerate({bass_roots!r})
    ]
    bass_buf = Synth({bass_synth!r}).render(bass_notes, timeline=tl, duration_beats=total_beats)
    session.add_track("bass", bass_buf, bus="bass", fader_db=-5.0, fx=FXChain().lowpass(260.0))

    lead_notes = [
        NoteEvent(pitch=voicing[-1] + 12, start_beat=i * 4.0 + 0.5, duration_beats=1.5, velocity=88)
        for i, voicing in enumerate(prog)
    ]
    lead_buf = Synth({lead_synth!r}).render(lead_notes, timeline=tl, duration_beats=total_beats)
    session.add_track("lead", lead_buf, bus="leads", fader_db=-8.0)
    return session


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "outputs"
    bundle = build_session().render(out_dir, target_lufs={target_lufs!r}, ceiling_dbtp=-1.0)
    print(f"Mastered mix: {{bundle.mix_path}}")
    print(f"Stems:        {{sorted(bundle.stems.keys())}}")


if __name__ == "__main__":
    main()
'''


_GENRE_TEMPLATE_SPECS: dict[str, dict[str, Any]] = {
    "orchestral": {
        "title": "Orchestral Starter",
        "bpm": 92.0,
        "chords": ["Dm9", "Bbmaj7", "Fmaj7", "Cadd9"],
        "bass_roots": ["D2", "Bb1", "F1", "C2"],
        "pad_synth": "lush_pad",
        "bass_synth": "epiano",
        "lead_synth": "fm_bell",
        "target_lufs": -14.0,
        "with_drums": False,
    },
    "rock": {
        "title": "Rock Starter",
        "bpm": 136.0,
        "chords": ["Em", "C", "G", "D"],
        "bass_roots": ["E2", "C2", "G1", "D2"],
        "pad_synth": "supersaw",
        "bass_synth": "reese_bass",
        "lead_synth": "supersaw",
        "target_lufs": -11.0,
        "with_drums": True,
    },
    "jazz_lofi": {
        "title": "Jazz Lo-Fi Starter",
        "bpm": 82.0,
        "chords": ["Dm9", "G13", "Cmaj9", "A7"],
        "bass_roots": ["D2", "G1", "C2", "A1"],
        "pad_synth": "epiano",
        "bass_synth": "epiano",
        "lead_synth": "fm_bell",
        "target_lufs": -14.0,
        "with_drums": True,
    },
    "acoustic_folk": {
        "title": "Acoustic Folk Starter",
        "bpm": 108.0,
        "chords": ["G", "Em7", "Cadd9", "D"],
        "bass_roots": ["G1", "E2", "C2", "D2"],
        "pad_synth": "epiano",
        "bass_synth": "epiano",
        "lead_synth": "fm_bell",
        "target_lufs": -14.0,
        "with_drums": False,
    },
    "electronic": {
        "title": "Electronic Starter",
        "bpm": 128.0,
        "chords": ["Am9", "Fmaj7", "Cmaj7", "G6"],
        "bass_roots": ["A1", "F1", "C2", "G1"],
        "pad_synth": "supersaw",
        "bass_synth": "reese_bass",
        "lead_synth": "fm_bell",
        "target_lufs": -11.0,
        "with_drums": True,
    },
    "hiphop_rnb": {
        "title": "Hip-Hop & R&B Starter",
        "bpm": 94.0,
        "chords": ["Fm9", "Dbmaj7", "Bbm9", "C7"],
        "bass_roots": ["F1", "Db1", "Bb1", "C2"],
        "pad_synth": "epiano",
        "bass_synth": "reese_bass",
        "lead_synth": "fm_bell",
        "target_lufs": -12.0,
        "with_drums": True,
    },
    "anime_pop": {
        "title": "Anime Pop Starter",
        "bpm": 168.0,
        "chords": ["Fmaj7", "G", "Em7", "Am7"],
        "bass_roots": ["F1", "G1", "E2", "A1"],
        "pad_synth": "supersaw",
        "bass_synth": "reese_bass",
        "lead_synth": "epiano",
        "target_lufs": -9.0,
        "with_drums": True,
    },
    "jcore": {
        "title": "J-Core Starter",
        "bpm": 178.0,
        "chords": ["Am", "F", "C", "G"],
        "bass_roots": ["A1", "F1", "C2", "G1"],
        "pad_synth": "supersaw",
        "bass_synth": "reese_bass",
        "lead_synth": "supersaw",
        "target_lufs": -9.0,
        "with_drums": True,
    },
    "east_asian": {
        "title": "East Asian Starter",
        "bpm": 88.0,
        "chords": ["Dm7", "Am7", "Gadd9", "Dm7"],
        "bass_roots": ["D2", "A1", "G1", "D2"],
        "pad_synth": "guzheng",
        "bass_synth": "taiko",
        "lead_synth": "koto",
        "target_lufs": -14.0,
        "with_drums": False,
    },
    "south_asian": {
        "title": "South Asian Starter",
        "bpm": 104.0,
        "chords": ["C", "Db", "G", "C"],
        "bass_roots": ["C2", "C2", "G1", "C2"],
        "pad_synth": "santoor",
        "bass_synth": "tabla",
        "lead_synth": "sitar",
        "target_lufs": -13.5,
        "with_drums": False,
    },
    "middle_eastern": {
        "title": "Middle Eastern Starter",
        "bpm": 112.0,
        "chords": ["D", "Eb", "Cm", "D"],
        "bass_roots": ["D2", "Eb2", "C2", "D2"],
        "pad_synth": "santoor",
        "bass_synth": "frame_drum",
        "lead_synth": "oud",
        "target_lufs": -13.5,
        "with_drums": False,
    },
    "latin_caribbean": {
        "title": "Latin & Caribbean Starter",
        "bpm": 106.0,
        "chords": ["Dm9", "G13", "Cmaj9", "A7"],
        "bass_roots": ["D2", "G1", "C2", "A1"],
        "pad_synth": "acoustic_guitar",
        "bass_synth": "djembe",
        "lead_synth": "flute_physical",
        "target_lufs": -12.0,
        "with_drums": True,
    },
    "african_polyrhythm": {
        "title": "African Polyrhythm Starter",
        "bpm": 116.0,
        "chords": ["Em7", "A7", "Em7", "D"],
        "bass_roots": ["E2", "A1", "E2", "D2"],
        "pad_synth": "gamelan_metallophone",
        "bass_synth": "djembe",
        "lead_synth": "frame_drum",
        "target_lufs": -11.5,
        "with_drums": True,
    },
    "balkan_klezmer": {
        "title": "Balkan & Klezmer Starter",
        "bpm": 132.0,
        "chords": ["D", "Eb", "Cm", "D"],
        "bass_roots": ["D2", "Eb2", "C2", "D2"],
        "pad_synth": "cello_bowed",
        "bass_synth": "frame_drum",
        "lead_synth": "violin_bowed",
        "target_lufs": -12.5,
        "with_drums": False,
    },
    "ambient_experimental": {
        "title": "Ambient Experimental Starter",
        "bpm": 72.0,
        "chords": ["Cmaj7", "Dadd9", "Em9", "Cmaj7"],
        "bass_roots": ["C2", "D2", "E2", "C2"],
        "pad_synth": "morph_choir",
        "bass_synth": "cello_bowed",
        "lead_synth": "harp",
        "target_lufs": -16.0,
        "with_drums": False,
    },
}

_PODCAST_TEMPLATE = '''"""Offline Podcast Dialogue & Music Bed workflow template generated by ``vibewhl init --template podcast``.

Run directly with ``python song.py`` or via ``vibewhl render song.py``.
Uses only bundled offline synths and procedural FX (zero downloads).
"""

from pathlib import Path

from vibewhl.assembly import create_studio_session
from vibewhl.core import NoteEvent
from vibewhl.fx import FXChain
from vibewhl.instruments import Synth
from vibewhl.theory import voice_lead


def build_session():
    session = create_studio_session(bpm=100.0, bars=4.0, title="Podcast Starter")
    tl = session.timeline
    total_beats = session.bars * session.beats_per_bar

    # 1. Host voice placeholder (formant synth) with speech cleanup chain
    voice_notes = [
        NoteEvent(pitch=52, start_beat=0.5, duration_beats=2.5, velocity=92),
        NoteEvent(pitch=55, start_beat=4.0, duration_beats=3.0, velocity=90),
        NoteEvent(pitch=53, start_beat=8.5, duration_beats=2.5, velocity=88),
        NoteEvent(pitch=52, start_beat=12.0, duration_beats=3.0, velocity=90),
    ]
    voice_buf = Synth("vocal_formant").render(voice_notes, timeline=tl, duration_beats=total_beats)
    session.add_track(
        "host_voice",
        voice_buf,
        bus="leads",
        fader_db=-2.0,
        fx=FXChain()
        .highpass(85.0)
        .compressor(threshold_db=-18.0, ratio=3.0, attack_ms=8.0, release_ms=90.0),
    )

    # 2. Gentle intro/outro music bed ducked under host voice
    prog = voice_lead(["Cmaj9", "Am9", "Fmaj7", "G6"])
    bed_notes = [
        NoteEvent(pitch=midi, start_beat=i * 4.0, duration_beats=3.8, velocity=70)
        for i, voicing in enumerate(prog)
        for midi in voicing
    ]
    bed_buf = Synth("epiano").render(bed_notes, timeline=tl, duration_beats=total_beats)
    session.add_track(
        "music_bed",
        bed_buf,
        bus="keys",
        fader_db=-14.0,
        fx=FXChain().lowpass(4500.0),
    )
    session.add_sidechain(
        target="music_bed",
        trigger="host_voice",
        threshold_db=-28.0,
        ratio=6.0,
        attack_ms=15.0,
        release_ms=220.0,
    )
    return session


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "outputs"
    bundle = build_session().render(out_dir, target_lufs=-16.0, ceiling_dbtp=-1.0)
    print(f"Mastered podcast: {bundle.mix_path}")
    print(f"Stems:            {sorted(bundle.stems.keys())}")


if __name__ == "__main__":
    main()
'''

_FILM_SCORE_TEMPLATE = '''"""Offline Film Score cue workflow template generated by ``vibewhl init --template film_score``.

Run directly with ``python song.py`` or via ``vibewhl render song.py``.
Uses only bundled offline synths and procedural SFX (zero downloads).
"""

from pathlib import Path

from vibewhl.assembly import create_studio_session
from vibewhl.core import NoteEvent
from vibewhl.fx import FXChain
from vibewhl.instruments import SFX, Synth
from vibewhl.theory import note_to_midi, voice_lead


def build_session():
    session = create_studio_session(
        bpm=84.0,
        bars=4.0,
        title="Film Score Cue",
        genre="orchestral",
    )
    tl = session.timeline
    total_beats = session.bars * session.beats_per_bar

    # 1. Sustained bowed cello pedal & upper choir pad
    prog = voice_lead(["Dm9", "Bbmaj7", "Gm9", "A7"])
    choir_notes = [
        NoteEvent(pitch=midi, start_beat=i * 4.0, duration_beats=3.9, velocity=78)
        for i, voicing in enumerate(prog)
        for midi in voicing
    ]
    choir_buf = Synth("morph_choir").render(choir_notes, timeline=tl, duration_beats=total_beats)
    session.add_track(
        "choir_pad",
        choir_buf,
        bus="keys",
        fader_db=-9.0,
        fx=FXChain().highpass(110.0).reverb(room_size=0.82, mix=0.35),
    )

    cello_roots = ["D2", "Bb1", "G1", "A1"]
    cello_notes = [
        NoteEvent(pitch=note_to_midi(root), start_beat=i * 4.0, duration_beats=3.8, velocity=92)
        for i, root in enumerate(cello_roots)
    ]
    cello_buf = Synth("cello_bowed").render(cello_notes, timeline=tl, duration_beats=total_beats)
    session.add_track("low_strings", cello_buf, bus="bass", fader_db=-5.0)

    # 2. Solo harp motif + cinematic hit on bar 3
    harp_notes = [
        NoteEvent(pitch=voicing[-1] + 12, start_beat=i * 4.0 + 0.5, duration_beats=2.0, velocity=82)
        for i, voicing in enumerate(prog)
    ]
    harp_buf = Synth("harp").render(harp_notes, timeline=tl, duration_beats=total_beats)
    session.add_track("harp_motif", harp_buf, bus="leads", fader_db=-8.0)

    hit_buf = SFX.render("impact", duration_seconds=2.0)
    session.add_track("cue_hit", hit_buf, bus="drums", fader_db=-8.0, offset_beats=8.0)
    return session


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "outputs"
    bundle = build_session().render(out_dir, target_lufs=-18.0, ceiling_dbtp=-1.5)
    print(f"Mastered cue: {bundle.mix_path}")
    print(f"Stems:        {sorted(bundle.stems.keys())}")


if __name__ == "__main__":
    main()
'''

_MASTERING_TEMPLATE = '''"""Offline Mastering Suite workflow template generated by ``vibewhl init --template mastering``.

Run directly with ``python song.py`` or via ``vibewhl render song.py``.
Uses only bundled offline synths and mastering DSP (zero downloads).
"""

from pathlib import Path

from vibewhl.assembly import create_studio_session
from vibewhl.core import NoteEvent
from vibewhl.fx import FXChain
from vibewhl.instruments import Synth
from vibewhl.theory import voice_lead


def build_session():
    session = create_studio_session(bpm=120.0, bars=4.0, title="Mastering Suite Starter")
    tl = session.timeline
    total_beats = session.bars * session.beats_per_bar

    # Reference pre-master mix bus placeholder (replace with read_audio_file("premaster.wav"))
    prog = voice_lead(["Am9", "Fmaj7", "Cmaj7", "G6"])
    notes = [
        NoteEvent(pitch=midi, start_beat=i * 4.0, duration_beats=3.75, velocity=86)
        for i, voicing in enumerate(prog)
        for midi in voicing
    ]
    premaster_buf = Synth("lush_pad").render(notes, timeline=tl, duration_beats=total_beats)
    session.add_track(
        "premaster_print",
        premaster_buf,
        bus="keys",
        fader_db=-6.0,
    )
    session.master_fx = (
        FXChain()
        .highpass(26.0)
        .mono_below(110.0)
        .compressor(threshold_db=-16.0, ratio=1.8, attack_ms=25.0, release_ms=140.0)
    )
    return session


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "outputs"
    bundle = build_session().render(
        out_dir,
        target_lufs=-14.0,
        ceiling_dbtp=-1.0,
        write_report=True,
    )
    print(f"Mastered output: {bundle.mix_path}")
    print(f"Stems:           {sorted(bundle.stems.keys())}")


if __name__ == "__main__":
    main()
'''

_WORKFLOW_TEMPLATE_SPECS: dict[str, dict[str, Any]] = {
    "podcast": {
        "source": _PODCAST_TEMPLATE,
        "bpm": 100.0,
        "tuning": "12-TET",
        "meter": "4/4",
        "description": "Podcast dialogue + ducked music bed workflow with speech HPF/compression and sidechain ducking.",
    },
    "film_score": {
        "source": _FILM_SCORE_TEMPLATE,
        "bpm": 84.0,
        "tuning": "12-TET",
        "meter": "4/4",
        "description": "Film score orchestral cue workflow with choir pad, bowed cello, harp motif, and cinematic impact.",
    },
    "mastering": {
        "source": _MASTERING_TEMPLATE,
        "bpm": 120.0,
        "tuning": "12-TET",
        "meter": "4/4",
        "description": "Mastering suite workflow with pre-master print bus, linear/glue master chain, and loudness report.",
    },
}

STARTER_TEMPLATES: dict[str, str] = {
    "house": _HOUSE_TEMPLATE,
    "ambient": _AMBIENT_TEMPLATE,
    "sfx": _SFX_TEMPLATE,
    **{
        key: _make_genre_template(genre_key=key, **spec)
        for key, spec in _GENRE_TEMPLATE_SPECS.items()
    },
    **{key: spec["source"] for key, spec in _WORKFLOW_TEMPLATE_SPECS.items()},
}

_AUDIO_STEM_EXTENSIONS: frozenset[str] = frozenset(
    {".wav", ".flac", ".aiff", ".aif", ".ogg", ".mp3"}
)


def list_templates() -> list[dict[str, Any]]:
    """Return structured metadata for all available ``vibewhl init`` templates."""
    from vibewhl.instruments import GENRE_PALETTES

    entries: list[dict[str, Any]] = [
        {
            "name": "house",
            "category": "starter",
            "bpm": 124.0,
            "tuning": "12-TET",
            "meter": "4/4",
            "description": "Four-on-the-floor house starter with procedural drums, supersaw chords, reese bass, and riser.",
        },
        {
            "name": "ambient",
            "category": "starter",
            "bpm": 76.0,
            "tuning": "12-TET",
            "meter": "4/4",
            "description": "Atmospheric ambient starter with lush pad chords, FM bells, shimmer, and wind.",
        },
        {
            "name": "sfx",
            "category": "starter",
            "bpm": 120.0,
            "tuning": "12-TET",
            "meter": "4/4",
            "description": "Sound design / SFX starter showcasing procedural impacts, risers, lasers, and textures.",
        },
    ]
    for key, spec in _GENRE_TEMPLATE_SPECS.items():
        palette = GENRE_PALETTES.get(key)
        desc = (
            getattr(palette, "description", "")
            if palette is not None
            else spec["title"]
        )
        tuning_name = (
            getattr(palette, "default_tuning", "12-TET")
            if palette is not None
            else "12-TET"
        )
        meter_tuple = (
            getattr(palette, "default_meter", (4, 4)) if palette is not None else (4, 4)
        )
        entries.append(
            {
                "name": key,
                "category": "genre",
                "bpm": float(spec["bpm"]),
                "tuning": tuning_name,
                "meter": f"{meter_tuple[0]}/{meter_tuple[1]}",
                "description": desc,
            }
        )
    for key, wf_spec in _WORKFLOW_TEMPLATE_SPECS.items():
        entries.append(
            {
                "name": key,
                "category": "workflow",
                "bpm": float(wf_spec["bpm"]),
                "tuning": str(wf_spec["tuning"]),
                "meter": str(wf_spec["meter"]),
                "description": str(wf_spec["description"]),
            }
        )
    return entries


def _infer_bus_for_name(name: str) -> str:
    low = name.lower()
    if any(
        k in low for k in ("drum", "kick", "snare", "hat", "perc", "clap", "tom", "cym")
    ):
        return "drums"
    if any(k in low for k in ("bass", "sub", "808")):
        return "bass"
    if any(
        k in low for k in ("key", "piano", "pad", "chord", "rhodes", "organ", "string")
    ):
        return "keys"
    return "leads"


def _format_module_docstring(text: str) -> str:
    """Return a safe single-expression Python string literal for a module docstring."""
    return repr(text)


def _extract_interchange_warnings(report: Any) -> list[str]:
    """Extract formatted warning/drop/info strings from an InterchangeReport."""
    warnings_out: list[str] = []
    for attr in ("approximated", "dropped", "info"):
        for issue in getattr(report, attr, ()):
            detail = getattr(issue, "detail", "") or getattr(issue, "message", "")
            warnings_out.append(f"[{issue.severity}] {issue.item}: {detail}")
    return warnings_out


def scaffold_from_source(
    source: Path,
    directory: Path,
    *,
    force: bool = False,
    filename: str = "song.py",
) -> dict[str, Any]:
    """Scaffold a runnable offline Session project from a MIDI file, .dawproject, or audio stem dir."""
    src = Path(source)
    _validate_scaffold_source_path(src, parameter="source")
    if not src.exists():
        raise AssetNotFoundError(
            f"Import source not found: {src}",
            path=str(src),
        )

    target_dir = Path(directory)
    script_path = _resolve_scaffold_script_path(target_dir, filename)
    if script_path.exists() and not force:
        raise FileExistsError(
            f"Refusing to overwrite existing file: {script_path} (pass --force to overwrite)"
        )

    assets_dir = target_dir / "assets"
    warnings_out: list[str] = []
    copied_assets: list[str] = []
    source_kind: str

    if src.is_dir():
        candidate_entries = sorted(src.iterdir())
        audio_files: list[Path] = []
        for p in candidate_entries:
            if p.suffix.lower() not in _AUDIO_STEM_EXTENSIONS:
                continue
            if p.is_symlink():
                _validate_scaffold_source_path(p, source_root=src, parameter="source")
            if p.is_file():
                _validate_scaffold_source_path(p, source_root=src, parameter="source")
                audio_files.append(p)
        if not audio_files:
            raise ParameterValidationError(
                f"No supported audio stem files found in directory: {src}",
                parameter="source",
                value=str(src),
            )
        source_kind = "audio_stems"
        target_dir.mkdir(parents=True, exist_ok=True)
        assets_dir.mkdir(parents=True, exist_ok=True)
        track_lines: list[str] = []
        max_dur = 4.0
        for af in audio_files:
            dest_asset = assets_dir / af.name
            shutil.copy2(af, dest_asset)
            copied_assets.append(f"assets/{af.name}")
            stem_name = af.stem
            bus_name = _infer_bus_for_name(stem_name)
            track_lines.append(
                f"    session.add_track({stem_name!r}, read_audio_file(assets_dir / {af.name!r}), bus={bus_name!r})"
            )
            with contextlib.suppress(Exception):
                from vibewhl.core.stream import read_audio_file

                buf = read_audio_file(af)
                max_dur = max(max_dur, float(buf.duration_seconds))
        bars_est = max(1.0, round(max_dur / 2.0, 2))
        tracks_code = "\n".join(track_lines)
        doc_literal = _format_module_docstring(
            f"Audio stem Session scaffolded by ``vibewhl init --from {src.name}``."
        )
        script_text = f"""{doc_literal}

from pathlib import Path

from vibewhl.assembly import create_studio_session
from vibewhl.core import read_audio_file


def build_session():
    assets_dir = Path(__file__).resolve().parent / "assets"
    session = create_studio_session(bpm=120.0, bars={bars_est!r}, title={src.name!r})
{tracks_code}
    return session


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "outputs"
    bundle = build_session().render(out_dir, target_lufs=-14.0, ceiling_dbtp=-1.0)
    print(f"Mastered mix: {{bundle.mix_path}}")


if __name__ == "__main__":
    main()
"""
        script_path.write_text(script_text, encoding="utf-8")

    elif src.suffix.lower() in (".mid", ".midi"):
        from vibewhl.core.errors import CorruptAudioError
        from vibewhl.core.midi_io import import_midi

        try:
            midi_data = import_midi(src)
        except CorruptAudioError:
            raise
        except Exception as exc:
            raise CorruptAudioError(
                f"Unreadable or corrupt MIDI file '{src}': {exc}",
                path=str(src),
                location="scaffold_from_source",
                hint="Provide a valid Standard MIDI File (.mid/.midi).",
            ) from exc
        source_kind = "midi"
        target_dir.mkdir(parents=True, exist_ok=True)
        assets_dir.mkdir(parents=True, exist_ok=True)
        dest_asset = assets_dir / src.name
        shutil.copy2(src, dest_asset)
        copied_assets.append(f"assets/{src.name}")

        bpm = float(getattr(midi_data, "bpm", 120.0) or 120.0)
        beats_per_bar = 4
        max_beat = 16.0
        for tr_notes in getattr(midi_data, "tracks", {}).values():
            for n in tr_notes:
                max_beat = max(max_beat, float(n.start_beat) + float(n.duration_beats))
        bars_est = max(1.0, float(int((max_beat + beats_per_bar - 1) // beats_per_bar)))
        doc_literal = _format_module_docstring(
            f"MIDI Session scaffolded by ``vibewhl init --from {src.name}``."
        )
        script_text = f"""{doc_literal}

from pathlib import Path

from vibewhl.assembly import create_studio_session
from vibewhl.core import import_midi
from vibewhl.instruments import DrumKit, Synth


def _bus_for_track(name: str) -> str:
    low = name.lower()
    if any(k in low for k in ("drum", "kick", "snare", "perc")):
        return "drums"
    if any(k in low for k in ("bass", "sub")):
        return "bass"
    if any(k in low for k in ("key", "piano", "pad", "chord")):
        return "keys"
    return "leads"


def build_session():
    assets_dir = Path(__file__).resolve().parent / "assets"
    midi = import_midi(assets_dir / {src.name!r})
    bpm = float(getattr(midi, "bpm", {bpm!r}) or {bpm!r})
    session = create_studio_session(bpm=bpm, bars={bars_est!r}, title={src.stem!r})
    tl = session.timeline
    total_beats = session.bars * session.beats_per_bar
    tracks = getattr(midi, "tracks", {{}})
    if not tracks and getattr(midi, "notes", None):
        tracks = {{"midi_track": midi.notes}}
    for tname, notes in tracks.items():
        if not notes:
            continue
        bus = _bus_for_track(tname)
        if bus == "drums":
            inst = DrumKit({{36: "b-kick-house", 38: "b-snare-trap", 42: "b-hat-crisp"}})
        elif bus == "bass":
            inst = Synth("reese_bass")
        else:
            inst = Synth("epiano")
        buf = inst.render(notes, timeline=tl, duration_beats=total_beats)
        session.add_track(tname, buf, bus=bus)
    return session


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "outputs"
    bundle = build_session().render(out_dir, target_lufs=-14.0, ceiling_dbtp=-1.0)
    print(f"Mastered mix: {{bundle.mix_path}}")


if __name__ == "__main__":
    main()
"""
        script_path.write_text(script_text, encoding="utf-8")

    elif src.suffix.lower() == ".dawproject":
        from vibewhl.assembly.dawproject import import_dawproject

        # Reuse full ZIP validation and InterchangeReport warning extraction
        _sess, report = import_dawproject(src)
        warnings_out = _extract_interchange_warnings(report)
        source_kind = "dawproject"
        target_dir.mkdir(parents=True, exist_ok=True)
        assets_dir.mkdir(parents=True, exist_ok=True)
        dest_asset = assets_dir / src.name
        shutil.copy2(src, dest_asset)
        copied_assets.append(f"assets/{src.name}")

        doc_literal = _format_module_docstring(
            f"DAWproject Session scaffolded by ``vibewhl init --from {src.name}``."
        )
        script_text = f"""{doc_literal}

from pathlib import Path

from vibewhl.assembly import import_dawproject


def build_session():
    assets_dir = Path(__file__).resolve().parent / "assets"
    session, _report = import_dawproject(assets_dir / {src.name!r})
    return session


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "outputs"
    bundle = build_session().render(out_dir, target_lufs=-14.0, ceiling_dbtp=-1.0)
    print(f"Mastered mix: {{bundle.mix_path}}")


if __name__ == "__main__":
    main()
"""
        script_path.write_text(script_text, encoding="utf-8")

    elif src.suffix.lower() in (
        ".musicxml",
        ".xml",
        ".mxl",
        ".abc",
        ".ly",
        ".mscz",
        ".mscx",
    ):
        from vibewhl.core.score_io import import_score

        score, report = import_score(src)
        warnings_out = _extract_interchange_warnings(report)
        source_kind = "score"
        target_dir.mkdir(parents=True, exist_ok=True)
        assets_dir.mkdir(parents=True, exist_ok=True)
        dest_asset = assets_dir / src.name
        shutil.copy2(src, dest_asset)
        copied_assets.append(f"assets/{src.name}")

        bpm = float(getattr(score, "bpm", 120.0) or 120.0)
        beats_per_bar = int(getattr(score, "beats_per_bar", 4) or 4)
        max_beat = 16.0
        for part_notes in getattr(score, "parts", {}).values():
            for n in part_notes:
                max_beat = max(max_beat, float(n.start_beat) + float(n.duration_beats))
        bars_est = max(1.0, float(int((max_beat + beats_per_bar - 1) // beats_per_bar)))
        doc_literal = _format_module_docstring(
            f"Score Session scaffolded by ``vibewhl init --from {src.name}``."
        )
        script_text = f"""{doc_literal}

from pathlib import Path

from vibewhl.assembly import create_studio_session
from vibewhl.core import import_score
from vibewhl.instruments import Synth


def build_session():
    assets_dir = Path(__file__).resolve().parent / "assets"
    score, _report = import_score(assets_dir / {src.name!r})
    bpm = float(getattr(score, "bpm", {bpm!r}) or {bpm!r})
    session = create_studio_session(
        bpm=bpm,
        bars={bars_est!r},
        beats_per_bar={beats_per_bar!r},
        title={score.title or src.stem!r},
    )
    tl = session.timeline
    total_beats = session.bars * session.beats_per_bar
    for part_name, notes in score.parts.items():
        if not notes:
            continue
        inst = Synth("epiano")
        buf = inst.render(notes, timeline=tl, duration_beats=total_beats)
        session.add_track(part_name, buf, bus="keys")
    return session


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "outputs"
    bundle = build_session().render(out_dir, target_lufs=-14.0, ceiling_dbtp=-1.0)
    print(f"Mastered mix: {{bundle.mix_path}}")


if __name__ == "__main__":
    main()
"""
        script_path.write_text(script_text, encoding="utf-8")

    elif src.suffix.lower() == ".rpp":
        from vibewhl.assembly.rpp import import_rpp

        _sess, report = import_rpp(src)
        warnings_out = _extract_interchange_warnings(report)
        source_kind = "rpp"
        target_dir.mkdir(parents=True, exist_ok=True)
        assets_dir.mkdir(parents=True, exist_ok=True)
        dest_asset = assets_dir / src.name
        shutil.copy2(src, dest_asset)
        copied_assets.append(f"assets/{src.name}")

        # Copy sibling <stem>_media directory if present next to the .rpp
        sibling_media = src.parent / f"{src.stem}_media"
        if sibling_media.is_symlink() or sibling_media.is_dir():
            dest_media = assets_dir / sibling_media.name
            _copy_rpp_sibling_media(sibling_media, dest_media, source_root=src.parent)
            copied_assets.append(f"assets/{sibling_media.name}/")

        doc_literal = _format_module_docstring(
            f"REAPER RPP Session scaffolded by ``vibewhl init --from {src.name}``."
        )
        script_text = f"""{doc_literal}

from pathlib import Path

from vibewhl.assembly import import_rpp


def build_session():
    assets_dir = Path(__file__).resolve().parent / "assets"
    session, _report = import_rpp(assets_dir / {src.name!r})
    return session


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "outputs"
    bundle = build_session().render(out_dir, target_lufs=-14.0, ceiling_dbtp=-1.0)
    print(f"Mastered mix: {{bundle.mix_path}}")


if __name__ == "__main__":
    main()
"""
        script_path.write_text(script_text, encoding="utf-8")

    elif src.suffix.lower() == ".otio":
        from vibewhl.assembly.otio import import_otio

        _sess, report = import_otio(src)
        warnings_out = _extract_interchange_warnings(report)
        source_kind = "otio"
        target_dir.mkdir(parents=True, exist_ok=True)
        assets_dir.mkdir(parents=True, exist_ok=True)
        dest_asset = assets_dir / src.name
        shutil.copy2(src, dest_asset)
        copied_assets.append(f"assets/{src.name}")

        doc_literal = _format_module_docstring(
            f"OTIO Session scaffolded by ``vibewhl init --from {src.name}``."
        )
        script_text = f"""{doc_literal}

from pathlib import Path

from vibewhl.assembly.otio import import_otio


def build_session():
    assets_dir = Path(__file__).resolve().parent / "assets"
    session, _report = import_otio(assets_dir / {src.name!r})
    return session


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "outputs"
    bundle = build_session().render(out_dir, target_lufs=-14.0, ceiling_dbtp=-1.0)
    print(f"Mastered mix: {{bundle.mix_path}}")


if __name__ == "__main__":
    main()
"""
        script_path.write_text(script_text, encoding="utf-8")

    else:
        raise ParameterValidationError(
            f"Unsupported --from source '{src}'. Expected a .mid/.midi, score "
            "(.musicxml/.xml/.mxl/.abc/.ly/.mscz/.mscx), .dawproject, .rpp, .otio, "
            "or audio stem directory.",
            parameter="source",
            value=str(src),
        )

    return {
        "source": str(src),
        "source_kind": source_kind,
        "directory": str(target_dir),
        "script_path": str(script_path),
        "assets": copied_assets,
        "warnings": warnings_out,
    }


def scaffold_session(
    directory: Path,
    *,
    template: str = "house",
    force: bool = False,
    filename: str = "song.py",
) -> Path:
    """Create a starter Session script inside ``directory`` from an offline template."""
    key = template.strip().lower()
    if key not in STARTER_TEMPLATES:
        valid = ", ".join(sorted(STARTER_TEMPLATES))
        raise ParameterValidationError(
            f"Unknown template '{template}'. Available templates: {valid}",
            parameter="template",
            value=template,
        )

    target_dir = Path(directory)
    script_path = _resolve_scaffold_script_path(target_dir, filename)
    if script_path.exists() and not force:
        raise FileExistsError(
            f"Refusing to overwrite existing file: {script_path} (pass --force to overwrite)"
        )

    target_dir.mkdir(parents=True, exist_ok=True)
    rendered = STARTER_TEMPLATES[key].replace("session.py", filename)
    script_path.write_text(rendered, encoding="utf-8")
    return script_path


def scaffold_project(
    directory: Path,
    *,
    template: str = "house",
    force: bool = False,
) -> Path:
    """Deprecated alias for :func:`scaffold_session`."""
    warnings.warn(
        "scaffold_project() is deprecated; use scaffold_session() instead.",
        VibewhlDeprecationWarning,
        stacklevel=2,
    )
    return scaffold_session(
        directory, template=template, force=force, filename="song.py"
    )
