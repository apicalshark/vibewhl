"""Genre-oriented soundbank, synth, groove, and mixing console palettes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vibewhl.assets import AssetPlanItem, ProgressCallback
    from vibewhl.core.session import Session


@dataclass(frozen=True)
class GenrePalette:
    """Curated multi-engine palette tailored to a specific music genre."""

    name: str
    description: str
    sfz_banks: tuple[str, ...]
    synths: tuple[str, ...]
    default_groove: str
    reverb_preset: str
    target_lufs: float
    target_lra_range: tuple[float, float]


GENRE_PALETTES: dict[str, GenrePalette] = {
    "orchestral": GenrePalette(
        name="orchestral",
        description="Film score, classical, anime OST — real concert-hall strings, winds, brass, and Yamaha C5 piano.",
        sfz_banks=("salamander-piano", "sso", "vsco2-ce"),
        synths=(),
        default_groove="cinematic_rubato",
        reverb_preset="concert_hall",
        target_lufs=-15.0,
        target_lra_range=(7.0, 15.0),
    ),
    "rock": GenrePalette(
        name="rock",
        description="Rock, J-Rock, Indie, Pop-Punk — real acoustic studio drums, electric guitars, Squier Jazz bass, grand piano.",
        sfz_banks=("virtuosity-drums", "karoryfer-black-green-guitars", "karoryfer-growlybass", "salamander-piano"),
        synths=("warm_lead", "lush_pad"),
        default_groove="tight_studio",
        reverb_preset="tight_room",
        target_lufs=-10.5,
        target_lra_range=(3.5, 7.0),
    ),
    "jazz_lofi": GenrePalette(
        name="jazz_lofi",
        description="Jazz, Lo-Fi, Neo-Soul, City Pop, R&B — 1977 Fender Rhodes Mk I, upright double bass, hollowbody archtop, warm kit.",
        sfz_banks=("jrhodes3c", "karoryfer-meatbass", "karoryfer-shinyguitar", "virtuosity-drums", "salamander-piano"),
        synths=("rhodes_ep", "lush_pad"),
        default_groove="jazz_swing",
        reverb_preset="studio_plate",
        target_lufs=-13.0,
        target_lra_range=(5.0, 10.0),
    ),
    "acoustic_folk": GenrePalette(
        name="acoustic_folk",
        description="Acoustic singer-songwriter, Bossa Nova, chamber folk — nylon classical guitar, upright bass, solo cello & flute.",
        sfz_banks=("freepats-spanish-guitar", "karoryfer-meatbass", "salamander-piano", "sso"),
        synths=(),
        default_groove="cinematic_rubato",
        reverb_preset="tight_room",
        target_lufs=-14.0,
        target_lra_range=(6.0, 12.0),
    ),
    "electronic": GenrePalette(
        name="electronic",
        description="Synthwave, House, Techno, Cyberpunk, Future Bass — vintage analog synth percussion + 12 Faust synths + real acoustic layers.",
        sfz_banks=("freepats-synth-perc", "jrhodes3c", "salamander-piano"),
        synths=("supersaw", "reese_bass", "sub_808", "acid_303", "lush_pad", "warm_lead", "arp_pluck", "fm_bell"),
        default_groove="tight_studio",
        reverb_preset="studio_plate",
        target_lufs=-9.5,
        target_lra_range=(3.0, 6.0),
    ),
    "hiphop_rnb": GenrePalette(
        name="hiphop_rnb",
        description="Hip-Hop, Boom-Bap, Trap, Modern R&B — punchy acoustic/electronic drums, pitch-envelope 808s, Rhodes & jazz samples.",
        sfz_banks=("virtuosity-drums", "freepats-synth-perc", "jrhodes3c", "karoryfer-meatbass"),
        synths=("sub_808", "rhodes_ep", "lush_pad", "warm_lead"),
        default_groove="mpc_swing",
        reverb_preset="studio_plate",
        target_lufs=-10.0,
        target_lra_range=(3.5, 7.0),
    ),
    "anime_pop": GenrePalette(
        name="anime_pop",
        description="Anime OP/ED, Japanese Idol & Vocaloid Pop — bright piano, tight rock drums, high-gain guitars, lush strings, commercial -8 LUFS loudness.",
        sfz_banks=("salamander-piano", "virtuosity-drums", "karoryfer-black-green-guitars", "karoryfer-growlybass", "sso"),
        synths=("supersaw", "arp_pluck", "lush_pad", "fm_bell"),
        default_groove="tight_studio",
        reverb_preset="studio_plate",
        target_lufs=-8.0,
        target_lra_range=(2.5, 5.5),
    ),
    "jcore": GenrePalette(
        name="jcore",
        description="J-Core, Happy Hardcore & Kawaii Future Bass — 170-190 BPM hyper-supersaws, reese/sub bass, rave piano, bright orchestral hits.",
        sfz_banks=("freepats-synth-perc", "salamander-piano", "sso"),
        synths=("hyper_supersaw", "supersaw", "reese_bass", "sub_bass", "rave_piano", "arp_pluck", "chiptune_arp", "fm_bell"),
        default_groove="tight_studio",
        reverb_preset="studio_plate",
        target_lufs=-7.5,
        target_lra_range=(2.0, 5.0),
    ),
}


def get_genre_palette(genre: str) -> GenrePalette:
    """Return the curated `GenrePalette` for `genre`."""
    key = genre.strip().lower()
    if key not in GENRE_PALETTES:
        valid = ", ".join(sorted(GENRE_PALETTES))
        raise ValueError(f"Unknown genre '{genre}'. Available: {valid}")
    return GENRE_PALETTES[key]


def plan_genre_banks(
    genre: str,
    *,
    cache_dir: str | Path | None = None,
    force: bool = False,
) -> list[AssetPlanItem]:
    """Build an offline download plan for all curated SFZ banks in `genre`."""
    from vibewhl.assets import plan_assets

    pal = get_genre_palette(genre)
    return plan_assets(sfz_banks=pal.sfz_banks, cache_dir=cache_dir, force=force)


def ensure_genre_banks(
    genre: str,
    *,
    cache_dir: str | Path | None = None,
    force: bool = False,
    on_progress: ProgressCallback | None = None,
) -> dict[str, Path]:
    """Download and cache all curated SFZ banks for `genre`."""
    from vibewhl.assets import ensure_sfz_bank

    pal = get_genre_palette(genre)
    return {
        bank: ensure_sfz_bank(
            bank,
            cache_dir=cache_dir,
            force=force,
            on_progress=on_progress,
        )
        for bank in pal.sfz_banks
    }


def configure_genre_console(session: Session, genre: str) -> GenrePalette:
    """Pre-wire standard Submix Buses & Abbey Road Aux Returns on `session` for `genre`."""
    from vibewhl.fx.chain import FXChain

    pal = get_genre_palette(genre)
    session.add_aux(
        "space",
        fx=FXChain().convolution_reverb(
            pal.reverb_preset,
            wet=1.0,
            dry=0.0,
            hp_hz=280.0,
            lp_hz=6800.0,
        ),
        gain_db=-5.5,
    )
    dotted_8th = 0.75 * session.timeline.seconds_per_beat
    session.add_aux(
        "delay",
        fx=FXChain().ping_pong_delay(
            delay_seconds=dotted_8th,
            feedback=0.30,
            mix=1.0,
            hp_hz=350.0,
            lp_hz=5200.0,
        ),
        gain_db=-8.5,
    )
    session.add_bus(
        "drums",
        fx=FXChain().highpass(28.0).saturate(drive_db=3.5, mix=0.22).compressor(threshold_db=-14.0, ratio=3.0, attack_ms=10.0, release_ms=75.0),
    )
    session.add_bus(
        "bass",
        fx=FXChain().highpass(28.0).mono_below(125.0).compressor(threshold_db=-14.0, ratio=3.5, attack_ms=8.0, release_ms=85.0),
    )
    session.add_bus(
        "inst",
        fx=FXChain().highpass(75.0).peak_eq(320.0, -1.5, q=1.0),
    )
    session.master_fx = FXChain().highpass(26.0).mono_below(120.0)
    return pal
