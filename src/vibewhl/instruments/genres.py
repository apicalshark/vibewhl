"""Genre-oriented soundbank, synth, groove, and mixing console palettes."""

from __future__ import annotations

import inspect
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from vibewhl.assets import (
    DEFAULT_HTTP_MAX_CONNECTIONS,
    DEFAULT_HTTP_MAX_KEEPALIVE_CONNECTIONS,
    DEFAULT_MAX_WORKERS,
    STUDIO_SOUNDFONT,
    _managed_http_client,
    ensure_ir,
    ensure_sfz_bank,
    is_ir_cached,
)
from vibewhl.core.errors import VibewhlDeprecationWarning

if TYPE_CHECKING:
    import httpx

    from vibewhl.assembly.session import Session
    from vibewhl.assets import AssetPlanItem, ProgressCallback


def _build_genre_third_octave_target(
    tilt_db_per_oct: float,
    *,
    sub_boost_db: float = 0.0,
    bass_boost_db: float = 0.0,
    low_mid_cut_db: float = 0.0,
    presence_boost_db: float = 0.0,
    air_boost_db: float = 0.0,
) -> tuple[float, ...]:
    """Generate a deterministic, zero-mean 31-band ISO 1/3-octave tonal target (dB)."""
    import math

    centers = (
        20.0,
        25.0,
        31.5,
        40.0,
        50.0,
        63.0,
        80.0,
        100.0,
        125.0,
        160.0,
        200.0,
        250.0,
        315.0,
        400.0,
        500.0,
        630.0,
        800.0,
        1000.0,
        1250.0,
        1600.0,
        2000.0,
        2500.0,
        3150.0,
        4000.0,
        5000.0,
        6300.0,
        8000.0,
        10000.0,
        12500.0,
        16000.0,
        20000.0,
    )
    raw: list[float] = []
    for f in centers:
        oct_from_1k = math.log2(f / 1000.0)
        val = tilt_db_per_oct * oct_from_1k
        if f < 60.0:
            val += sub_boost_db
        elif f < 250.0:
            val += bass_boost_db
        elif f < 500.0:
            val += low_mid_cut_db
        elif 2000.0 <= f < 6000.0:
            val += presence_boost_db
        elif f >= 6000.0:
            val += air_boost_db
        raw.append(val)
    mean_val = sum(raw) / float(len(raw))
    return tuple(round(v - mean_val, 2) for v in raw)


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
    ir_name: str | None = None
    soundfont: str = STUDIO_SOUNDFONT
    target_spectral_tilt_db_per_oct: float = -3.0
    target_stereo_width_range: tuple[float, float] = (-14.0, -4.0)
    target_third_octave_db: tuple[float, ...] = ()
    default_tuning: str = "12-TET"
    default_meter: tuple[int, int] = (4, 4)
    default_accent_grouping: tuple[int, ...] | None = None
    recommended_scales: tuple[str, ...] = ()
    rhythm_patterns: tuple[str, ...] = ()


GENRE_PALETTES: dict[str, GenrePalette] = {
    "orchestral": GenrePalette(
        name="orchestral",
        description="Film score, classical, anime OST — studio multi-velocity chamber orchestra (VSCO 2 CE + VCSL), solo cello, and 16-layer Yamaha C5 grand piano.",
        sfz_banks=("salamander-piano", "vsco2-ce", "vcsl", "karoryfer-bigcat-cello"),
        synths=(),
        default_groove="cinematic_rubato",
        reverb_preset="concert_hall",
        target_lufs=-15.0,
        target_lra_range=(7.0, 15.0),
        ir_name="openair-usina-symphony",
        target_spectral_tilt_db_per_oct=-3.6,
        target_stereo_width_range=(-12.0, -3.0),
        target_third_octave_db=_build_genre_third_octave_target(
            -3.6,
            sub_boost_db=-2.0,
            bass_boost_db=0.5,
            low_mid_cut_db=0.5,
            presence_boost_db=-0.5,
            air_boost_db=-1.0,
        ),
    ),
    "rock": GenrePalette(
        name="rock",
        description="Rock, J-Rock, Indie, Pop-Punk — deeply sampled acoustic studio drums, electric guitars, Squier Jazz bass, and Yamaha C5 grand piano.",
        sfz_banks=(
            "sm-drums",
            "virtuosity-drums",
            "karoryfer-black-green-guitars",
            "karoryfer-growlybass",
            "salamander-piano",
        ),
        synths=("warm_lead", "lush_pad"),
        default_groove="tight_studio",
        reverb_preset="tight_room",
        target_lufs=-10.5,
        target_lra_range=(3.5, 7.0),
        ir_name="openair-genesis-drum-room",
        target_spectral_tilt_db_per_oct=-2.8,
        target_stereo_width_range=(-12.0, -4.0),
        target_third_octave_db=_build_genre_third_octave_target(
            -2.8,
            sub_boost_db=-1.5,
            bass_boost_db=1.0,
            low_mid_cut_db=-1.0,
            presence_boost_db=1.5,
            air_boost_db=0.5,
        ),
    ),
    "jazz_lofi": GenrePalette(
        name="jazz_lofi",
        description="Jazz, Lo-Fi, Neo-Soul, City Pop, R&B — 1977 Fender Rhodes Mk I, upright double bass, hollowbody archtop, solo saxophones, warm studio kit.",
        sfz_banks=(
            "jrhodes3c",
            "karoryfer-meatbass",
            "karoryfer-shinyguitar",
            "virtuosity-drums",
            "salamander-piano",
            "mtg-solo-sax",
        ),
        synths=("rhodes_ep", "lush_pad"),
        default_groove="jazz_swing",
        reverb_preset="studio_plate",
        target_lufs=-13.0,
        target_lra_range=(5.0, 10.0),
        ir_name="openair-spokane-chamber",
        target_spectral_tilt_db_per_oct=-4.2,
        target_stereo_width_range=(-14.0, -5.0),
        target_third_octave_db=_build_genre_third_octave_target(
            -4.2,
            sub_boost_db=-1.0,
            bass_boost_db=1.5,
            low_mid_cut_db=0.5,
            presence_boost_db=-1.5,
            air_boost_db=-2.5,
        ),
    ),
    "acoustic_folk": GenrePalette(
        name="acoustic_folk",
        description="Acoustic singer-songwriter, Bossa Nova, chamber folk — nylon classical guitar, upright bass, solo cello, concert flute & chamber strings.",
        sfz_banks=(
            "freepats-spanish-guitar",
            "karoryfer-meatbass",
            "salamander-piano",
            "vsco2-ce",
            "karoryfer-bigcat-cello",
            "ixox-flute",
        ),
        synths=(),
        default_groove="cinematic_rubato",
        reverb_preset="tight_room",
        target_lufs=-14.0,
        target_lra_range=(6.0, 12.0),
        ir_name="openair-spokane-chamber",
        target_spectral_tilt_db_per_oct=-3.5,
        target_stereo_width_range=(-15.0, -5.0),
        target_third_octave_db=_build_genre_third_octave_target(
            -3.5,
            sub_boost_db=-3.0,
            bass_boost_db=0.5,
            low_mid_cut_db=0.0,
            presence_boost_db=0.5,
            air_boost_db=0.5,
        ),
    ),
    "electronic": GenrePalette(
        name="electronic",
        description="Synthwave, House, Techno, Cyberpunk, Future Bass — vintage analog synth percussion + 12 Faust synths + studio Rhodes & grand piano layers.",
        sfz_banks=("freepats-synth-perc", "jrhodes3c", "salamander-piano"),
        synths=(
            "supersaw",
            "reese_bass",
            "sub_808",
            "acid_303",
            "lush_pad",
            "warm_lead",
            "arp_pluck",
            "fm_bell",
        ),
        default_groove="tight_studio",
        reverb_preset="studio_plate",
        target_lufs=-9.5,
        target_lra_range=(3.0, 6.0),
        ir_name="openair-dixon-studio-booth",
        target_spectral_tilt_db_per_oct=-3.0,
        target_stereo_width_range=(-10.0, -2.5),
        target_third_octave_db=_build_genre_third_octave_target(
            -3.0,
            sub_boost_db=2.5,
            bass_boost_db=1.5,
            low_mid_cut_db=-1.5,
            presence_boost_db=1.0,
            air_boost_db=1.5,
        ),
    ),
    "hiphop_rnb": GenrePalette(
        name="hiphop_rnb",
        description="Hip-Hop, Boom-Bap, Trap, Modern R&B — punchy acoustic/electronic drums, pitch-envelope 808s, 1977 Rhodes & upright bass.",
        sfz_banks=(
            "virtuosity-drums",
            "freepats-synth-perc",
            "jrhodes3c",
            "karoryfer-meatbass",
        ),
        synths=("sub_808", "rhodes_ep", "lush_pad", "warm_lead"),
        default_groove="mpc_swing",
        reverb_preset="studio_plate",
        target_lufs=-10.0,
        target_lra_range=(3.5, 7.0),
        ir_name="openair-dixon-studio-booth",
        target_spectral_tilt_db_per_oct=-3.5,
        target_stereo_width_range=(-14.0, -4.5),
        target_third_octave_db=_build_genre_third_octave_target(
            -3.5,
            sub_boost_db=3.5,
            bass_boost_db=2.0,
            low_mid_cut_db=-1.5,
            presence_boost_db=0.5,
            air_boost_db=0.5,
        ),
    ),
    "anime_pop": GenrePalette(
        name="anime_pop",
        description="Anime OP/ED, Japanese Idol & Vocaloid Pop — 16-layer Yamaha C5 piano, studio rock drums, electric guitars, VSCO 2 CE strings, -8 LUFS loudness.",
        sfz_banks=(
            "salamander-piano",
            "virtuosity-drums",
            "karoryfer-black-green-guitars",
            "karoryfer-growlybass",
            "vsco2-ce",
        ),
        synths=("supersaw", "arp_pluck", "lush_pad", "fm_bell"),
        default_groove="tight_studio",
        reverb_preset="studio_plate",
        target_lufs=-8.0,
        target_lra_range=(2.5, 5.5),
        ir_name="openair-usina-symphony",
        target_spectral_tilt_db_per_oct=-2.4,
        target_stereo_width_range=(-10.0, -3.0),
        target_third_octave_db=_build_genre_third_octave_target(
            -2.4,
            sub_boost_db=0.5,
            bass_boost_db=1.0,
            low_mid_cut_db=-1.5,
            presence_boost_db=2.0,
            air_boost_db=1.5,
        ),
    ),
    "jcore": GenrePalette(
        name="jcore",
        description="J-Core, Happy Hardcore & Kawaii Future Bass — 170-190 BPM hyper-supersaws, reese/sub bass, rave piano, studio orchestral hits.",
        sfz_banks=("freepats-synth-perc", "salamander-piano", "vsco2-ce"),
        synths=(
            "hyper_supersaw",
            "supersaw",
            "reese_bass",
            "sub_bass",
            "rave_piano",
            "arp_pluck",
            "chiptune_arp",
            "fm_bell",
        ),
        default_groove="tight_studio",
        reverb_preset="studio_plate",
        target_lufs=-7.5,
        target_lra_range=(2.0, 5.0),
        ir_name="openair-genesis-drum-room",
        target_spectral_tilt_db_per_oct=-2.2,
        target_stereo_width_range=(-9.0, -2.0),
        target_third_octave_db=_build_genre_third_octave_target(
            -2.2,
            sub_boost_db=2.5,
            bass_boost_db=1.5,
            low_mid_cut_db=-1.5,
            presence_boost_db=1.5,
            air_boost_db=2.0,
        ),
    ),
    "east_asian": GenrePalette(
        name="east_asian",
        description="East & Southeast Asian traditional and hybrid — koto, guzheng, erhu, shakuhachi, yangqin, taiko, gamelan gong/metallophone, and pentatonic/pelog phrasing.",
        sfz_banks=("ixox-flute", "vcsl", "salamander-piano"),
        synths=(
            "koto",
            "guzheng",
            "erhu",
            "shakuhachi",
            "yangqin",
            "taiko",
            "gamelan_gong",
            "gamelan_metallophone",
            "flute_physical",
        ),
        default_groove="cinematic_rubato",
        reverb_preset="concert_hall",
        target_lufs=-14.0,
        target_lra_range=(6.0, 13.0),
        ir_name="openair-spokane-chamber",
        target_spectral_tilt_db_per_oct=-3.4,
        target_stereo_width_range=(-14.0, -4.0),
        target_third_octave_db=_build_genre_third_octave_target(
            -3.4,
            sub_boost_db=-1.5,
            bass_boost_db=0.5,
            low_mid_cut_db=0.0,
            presence_boost_db=1.0,
            air_boost_db=0.5,
        ),
        default_tuning="pythagorean",
        default_meter=(4, 4),
        recommended_scales=(
            "hirajoshi",
            "insen",
            "iwato",
            "yo",
            "ryukyu",
            "gong",
            "shang",
            "jiao",
            "zhi",
            "yu",
        ),
        rhythm_patterns=(),
    ),
    "south_asian": GenrePalette(
        name="south_asian",
        description="Hindustani & Carnatic classical and fusion — sitar, tabla, mridangam, bansuri, santoor with 22-shruti tuning and tala cycles.",
        sfz_banks=("ixox-flute", "vcsl", "vsco2-ce"),
        synths=("sitar", "tabla", "mridangam", "bansuri", "santoor"),
        default_groove="tight_studio",
        reverb_preset="tight_room",
        target_lufs=-13.5,
        target_lra_range=(5.5, 11.0),
        ir_name="openair-spokane-chamber",
        target_spectral_tilt_db_per_oct=-3.2,
        target_stereo_width_range=(-14.0, -5.0),
        target_third_octave_db=_build_genre_third_octave_target(
            -3.2,
            sub_boost_db=-1.5,
            bass_boost_db=1.0,
            low_mid_cut_db=-0.5,
            presence_boost_db=1.5,
            air_boost_db=0.5,
        ),
        default_tuning="22-shruti",
        default_meter=(7, 8),
        default_accent_grouping=(3, 2, 2),
        recommended_scales=(
            "bhairav",
            "bhairavi",
            "kalyan",
            "kafi",
            "asavari",
            "marwa",
            "purvi",
            "todi",
        ),
        rhythm_patterns=("tala_teental", "tala_rupak", "tala_jhaptal", "tala_adi"),
    ),
    "middle_eastern": GenrePalette(
        name="middle_eastern",
        description="Arabic, Turkish & Persian maqam traditions — oud, ney, frame drum, santoor, bowed violin, and quarter-tone 24-TET intonation.",
        sfz_banks=("freepats-spanish-guitar", "vsco2-ce", "vcsl"),
        synths=(
            "oud",
            "ney",
            "frame_drum",
            "santoor",
            "violin_bowed",
            "vocal_formant",
        ),
        default_groove="balkan_aksak",
        reverb_preset="studio_plate",
        target_lufs=-13.5,
        target_lra_range=(5.5, 11.0),
        ir_name="openair-st-albans-chapel",
        target_spectral_tilt_db_per_oct=-3.3,
        target_stereo_width_range=(-14.0, -4.5),
        target_third_octave_db=_build_genre_third_octave_target(
            -3.3,
            sub_boost_db=-1.5,
            bass_boost_db=1.0,
            low_mid_cut_db=0.0,
            presence_boost_db=1.0,
            air_boost_db=0.5,
        ),
        default_tuning="24-TET",
        default_meter=(4, 4),
        recommended_scales=("hijaz", "bayati", "rast", "nahawand", "kurd", "saba"),
        rhythm_patterns=("aksak_7_8", "aksak_9_8"),
    ),
    "latin_caribbean": GenrePalette(
        name="latin_caribbean",
        description="Salsa, Bossa Nova, Afro-Cuban, Reggae & Dub — nylon acoustic guitar, flute, djembe, upright bass, Rhodes, and clave/one-drop grooves.",
        sfz_banks=(
            "freepats-spanish-guitar",
            "karoryfer-meatbass",
            "virtuosity-drums",
            "jrhodes3c",
        ),
        synths=("acoustic_guitar", "flute_physical", "djembe", "rhodes_ep"),
        default_groove="bossa_nova",
        reverb_preset="tight_room",
        target_lufs=-12.0,
        target_lra_range=(4.5, 9.0),
        ir_name="openair-genesis-drum-room",
        target_spectral_tilt_db_per_oct=-3.1,
        target_stereo_width_range=(-13.0, -4.0),
        target_third_octave_db=_build_genre_third_octave_target(
            -3.1,
            sub_boost_db=0.5,
            bass_boost_db=1.5,
            low_mid_cut_db=-0.5,
            presence_boost_db=0.5,
            air_boost_db=0.5,
        ),
        default_tuning="12-TET",
        default_meter=(4, 4),
        recommended_scales=("dorian", "mixolydian", "major", "harmonic_minor"),
        rhythm_patterns=(
            "son_clave_3_2",
            "son_clave_2_3",
            "rumba_clave_3_2",
            "rumba_clave_2_3",
            "bossa_nova",
            "tresillo",
            "reggae_onedrop",
        ),
    ),
    "african_polyrhythm": GenrePalette(
        name="african_polyrhythm",
        description="West & Central African polyrhythmic percussion and Afrobeat — djembe, frame drum, metallophone, vocal formant, and 12/8 bell timelines.",
        sfz_banks=("virtuosity-drums", "vcsl", "karoryfer-meatbass"),
        synths=("djembe", "frame_drum", "gamelan_metallophone", "vocal_formant"),
        default_groove="afro_12_8",
        reverb_preset="tight_room",
        target_lufs=-11.5,
        target_lra_range=(4.0, 8.5),
        ir_name="openair-genesis-drum-room",
        target_spectral_tilt_db_per_oct=-3.0,
        target_stereo_width_range=(-13.0, -4.0),
        target_third_octave_db=_build_genre_third_octave_target(
            -3.0,
            sub_boost_db=1.0,
            bass_boost_db=1.5,
            low_mid_cut_db=-0.5,
            presence_boost_db=1.0,
            air_boost_db=0.5,
        ),
        default_tuning="12-TET",
        default_meter=(12, 8),
        default_accent_grouping=(3, 3, 3, 3),
        recommended_scales=(
            "pentatonic_minor",
            "pentatonic_major",
            "dorian",
            "mixolydian",
        ),
        rhythm_patterns=("west_african_bell_12_8", "agogo_12_8", "tresillo"),
    ),
    "balkan_klezmer": GenrePalette(
        name="balkan_klezmer",
        description="Balkan brass/string dances & Klezmer — bowed violin and cello, flute, frame drum, asymmetric aksak 7/8 & 9/8 meters, and Freygish/Misheberak modes.",
        sfz_banks=(
            "vsco2-ce",
            "karoryfer-bigcat-cello",
            "karoryfer-meatbass",
            "ixox-flute",
        ),
        synths=("violin_bowed", "cello_bowed", "frame_drum", "flute_physical"),
        default_groove="balkan_aksak",
        reverb_preset="tight_room",
        target_lufs=-12.5,
        target_lra_range=(5.0, 9.5),
        ir_name="openair-spokane-chamber",
        target_spectral_tilt_db_per_oct=-3.0,
        target_stereo_width_range=(-13.0, -4.0),
        target_third_octave_db=_build_genre_third_octave_target(
            -3.0,
            sub_boost_db=-1.0,
            bass_boost_db=1.0,
            low_mid_cut_db=-0.5,
            presence_boost_db=1.5,
            air_boost_db=0.5,
        ),
        default_tuning="12-TET",
        default_meter=(7, 8),
        default_accent_grouping=(2, 2, 3),
        recommended_scales=(
            "freygish",
            "misheberak",
            "ukrainian_dorian",
            "phrygian_dominant",
            "harmonic_minor",
        ),
        rhythm_patterns=("aksak_7_8", "aksak_9_8", "aksak_11_8"),
    ),
    "ambient_experimental": GenrePalette(
        name="ambient_experimental",
        description="Ambient, Drone, Microtonal & Experimental Soundscape — harp, morph choir, vocal formant, bowed cello, gamelan resonances, lush pads in Just Intonation.",
        sfz_banks=("salamander-piano", "vcsl", "vsco2-ce", "freepats-synth-perc"),
        synths=(
            "harp",
            "morph_choir",
            "vocal_formant",
            "cello_bowed",
            "gamelan_gong",
            "gamelan_metallophone",
            "lush_pad",
            "fm_bell",
        ),
        default_groove="cinematic_rubato",
        reverb_preset="concert_hall",
        target_lufs=-16.0,
        target_lra_range=(8.0, 16.0),
        ir_name="openair-york-minster",
        target_spectral_tilt_db_per_oct=-4.0,
        target_stereo_width_range=(-10.0, -2.0),
        target_third_octave_db=_build_genre_third_octave_target(
            -4.0,
            sub_boost_db=0.5,
            bass_boost_db=0.5,
            low_mid_cut_db=-0.5,
            presence_boost_db=-1.0,
            air_boost_db=0.5,
        ),
        default_tuning="just_intonation",
        default_meter=(4, 4),
        recommended_scales=("lydian", "whole_tone", "hirajoshi", "pentatonic_major"),
        rhythm_patterns=(),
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
    include_ir: bool = False,
) -> list[AssetPlanItem]:
    """Build an offline download plan for all curated SFZ banks (and optional IR) in `genre`."""
    from vibewhl.assets import plan_assets

    pal = get_genre_palette(genre)
    irs = (pal.ir_name,) if include_ir and pal.ir_name else ()
    return plan_assets(
        sfz_banks=pal.sfz_banks, irs=irs, cache_dir=cache_dir, force=force
    )


def ensure_genre_banks(
    genre: str,
    *,
    cache_dir: str | Path | None = None,
    force: bool = False,
    include_ir: bool = False,
    max_workers: int = DEFAULT_MAX_WORKERS,
    client: httpx.Client | None = None,
    offline: bool | None = None,
    on_progress: ProgressCallback | None = None,
) -> dict[str, Path]:
    """Download and cache all curated SFZ banks (and optionally OpenAIR IR) for `genre`."""
    if max_workers < 1:
        raise ValueError(f"max_workers must be >= 1, got {max_workers}")

    pal = get_genre_palette(genre)
    banks = pal.sfz_banks
    want_ir = bool(include_ir and pal.ir_name)
    if not banks and not want_ir:
        return {}

    total_tasks = len(banks) + (1 if want_ir else 0)
    worker_count = min(max_workers, max(1, total_tasks))
    max_connections = max(DEFAULT_HTTP_MAX_CONNECTIONS, worker_count * 2)
    max_keepalive = max(DEFAULT_HTTP_MAX_KEEPALIVE_CONNECTIONS, worker_count)

    if worker_count == 1:
        with _managed_http_client(
            client,
            max_connections=max_connections,
            max_keepalive_connections=max_keepalive,
        ) as active_client:
            paths = {
                bank: ensure_sfz_bank(
                    bank,
                    cache_dir=cache_dir,
                    force=force,
                    on_progress=on_progress,
                    client=active_client,
                    offline=offline,
                )
                for bank in banks
            }
            if want_ir and pal.ir_name:
                paths[f"ir:{pal.ir_name}"] = ensure_ir(
                    pal.ir_name,
                    cache_dir=cache_dir,
                    force=force,
                    on_progress=on_progress,
                    client=active_client,
                    offline=offline,
                )
            return paths

    def _call_sfz(bank_name: str, active_client: Any) -> Path:
        sig = inspect.signature(ensure_sfz_bank).parameters
        accepts_var = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.values())
        kw: dict[str, Any] = {"cache_dir": cache_dir, "force": force}
        if accepts_var or "on_progress" in sig:
            kw["on_progress"] = on_progress
        if accepts_var or "client" in sig:
            kw["client"] = active_client
        if (accepts_var or "offline" in sig) and offline is not None:
            kw["offline"] = offline
        return ensure_sfz_bank(bank_name, **kw)

    def _call_ir(ir_name: str, active_client: Any) -> Path:
        sig = inspect.signature(ensure_ir).parameters
        accepts_var = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.values())
        kw: dict[str, Any] = {"cache_dir": cache_dir, "force": force}
        if accepts_var or "on_progress" in sig:
            kw["on_progress"] = on_progress
        if accepts_var or "client" in sig:
            kw["client"] = active_client
        if (accepts_var or "offline" in sig) and offline is not None:
            kw["offline"] = offline
        return ensure_ir(ir_name, **kw)

    with (
        _managed_http_client(
            client,
            max_connections=max_connections,
            max_keepalive_connections=max_keepalive,
        ) as active_client,
        ThreadPoolExecutor(max_workers=worker_count) as executor,
    ):
        futures = {
            bank: executor.submit(_call_sfz, bank, active_client)
            for bank in dict.fromkeys(banks)
        }
        ir_future = (
            executor.submit(_call_ir, pal.ir_name, active_client)
            if want_ir and pal.ir_name
            else None
        )
        paths = {bank: futures[bank].result() for bank in banks}
        if ir_future is not None and pal.ir_name:
            paths[f"ir:{pal.ir_name}"] = ir_future.result()
        return paths


def configure_genre_console(
    session: Session,
    genre: str,
    *,
    use_real_ir: bool | None = None,
    cache_dir: str | Path | None = None,
) -> GenrePalette:
    """Pre-wire standard Submix Buses & Abbey Road Aux Returns on `session` for `genre`.

    When ``use_real_ir is None`` (default), binds the genre's curated OpenAIR IR if
    already cached locally (never triggering a network download) and falls back cleanly
    to the synthetic ``reverb_preset`` when offline. Set ``use_real_ir=True`` to fetch
    the OpenAIR IR on demand (still falling back to ``reverb_preset`` if offline), or
    ``use_real_ir=False`` to force the synthetic ``reverb_preset``.
    """
    from vibewhl.fx.chain import FXChain

    warnings.warn(
        "configure_genre_console() is deprecated; use create_studio_session(..., genre=...) "
        "with canonical buses ('drums', 'bass', 'keys', 'leads', 'aux_room', 'aux_echo') instead.",
        VibewhlDeprecationWarning,
        stacklevel=2,
    )

    pal = get_genre_palette(genre)
    ir_path: Path | None = None
    ir_name: str | None = None
    if pal.ir_name and use_real_ir is not False:
        if use_real_ir is True:
            try:
                ir_path = ensure_ir(pal.ir_name, cache_dir=cache_dir)
                ir_name = pal.ir_name
            except Exception as exc:
                import sys

                httpx_mod = sys.modules.get("httpx")
                httpx_err = (
                    getattr(httpx_mod, "HTTPError", ()) if httpx_mod is not None else ()
                )
                if not isinstance(exc, (OSError, RuntimeError, ValueError, httpx_err)):
                    raise
                ir_path = None
                ir_name = None
        else:
            cached = is_ir_cached(pal.ir_name, cache_dir=cache_dir)
            if cached is not None:
                ir_path = cached
                ir_name = pal.ir_name
    session.add_aux(
        "space",
        fx=FXChain().convolution_reverb(
            pal.reverb_preset,
            mix=1.0,
            hp_hz=280.0,
            lp_hz=6800.0,
            ir_path=ir_path,
            ir_name=ir_name,
        ),
        fader_db=-5.5,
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
        fader_db=-8.5,
    )
    session.add_bus(
        "drums",
        fx=FXChain()
        .highpass(28.0)
        .saturate(drive_db=3.5, mix=0.22)
        .compressor(threshold_db=-14.0, ratio=3.0, attack_ms=10.0, release_ms=75.0),
    )
    session.add_bus(
        "bass",
        fx=FXChain()
        .highpass(28.0)
        .mono_below(125.0)
        .compressor(threshold_db=-14.0, ratio=3.5, attack_ms=8.0, release_ms=85.0),
    )
    session.add_bus(
        "inst",
        fx=FXChain().highpass(75.0).peak_eq(320.0, -1.5, q=1.0),
    )
    session.master_fx = FXChain().highpass(26.0).mono_below(120.0)
    return pal
