"""Soundbank asset management with pinned revisions, SHA-256 verification, and XDG data dir support."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx
from platformdirs import user_data_dir

BANK_MANIFEST_FILENAME = ".vibewhl-bank.json"

QualityTier = Literal["studio", "standard", "legacy"]


@dataclass(frozen=True)
class AssetSpec:
    """Metadata for a downloadable, version-locked soundbank or IR asset."""

    name: str
    filename: str
    url: str
    license: str
    version: str
    sha256: str | None = None
    mirrors: tuple[str, ...] = ()
    min_bytes: int = 1024
    tier: QualityTier = "standard"
    category: str = ""
    description: str = ""
    attribution: str = ""
    velocity_layers: int | None = None
    round_robins: int | None = None
    sample_rate_hz: int | None = None
    bit_depth: int | None = None
    audio_format: str = ""


@dataclass(frozen=True)
class StudioRoleSpec:
    """Canonical studio instrument role mapped to a curated multi-sample SFZ bank."""

    role: str
    bank: str
    patch_query: str
    description: str
    fallback_gm_program: int | None = None
    fallback_channel: int = 0


SOUNDFONT_REGISTRY: dict[str, AssetSpec] = {
    "generaluser-gs": AssetSpec(
        name="generaluser-gs",
        filename="GeneralUser-GS.sf2",
        url="https://raw.githubusercontent.com/mrbumpy409/GeneralUser-GS/684543d5e5efaef08d02be50dcda8d552478fa60/GeneralUser-GS.sf2",
        license="GeneralUser GS License v2.0 (permissive)",
        version="684543d5e5ef",
        sha256="9575028c7a1f589f5770fccc8cff2734566af40cd26ed836944e9a5152688cfe",
        min_bytes=20_000_000,
        tier="standard",
        category="gm-soundfont",
        description="Compact 31 MB General MIDI + Roland GS SoundFont for fast sketching and CI.",
        attribution="S. Christian Collins (GeneralUser GS v2.0.3)",
        sample_rate_hz=44100,
        bit_depth=16,
        audio_format="SF2",
    ),
    "fluidr3-gm": AssetSpec(
        name="fluidr3-gm",
        filename="FluidR3_GM.sf2",
        url="https://github.com/pianobooster/fluid-soundfont/releases/download/v3.1/FluidR3_GM.sf2",
        license="MIT",
        version="v3.1",
        min_bytes=100_000_000,
        tier="standard",
        category="gm-soundfont",
        description="Classic 148 MB MIT-licensed General MIDI SoundFont.",
        attribution="Frank Wen (FluidR3 GM v3.1)",
        sample_rate_hz=44100,
        bit_depth=16,
        audio_format="SF2",
    ),
    "sgm-v2.01": AssetSpec(
        name="sgm-v2.01",
        filename="SGM-V2.01.sf2",
        url="https://archive.org/download/SGM-V2.01/SGM-V2.01.sf2",
        license="SGM-V2.01 Freeware SoundFont",
        version="2.01",
        min_bytes=200_000_000,
        tier="legacy",
        category="gm-soundfont",
        description="Legacy 235 MB General MIDI SoundFont (retained for backward compatibility; prefer musescore-general or studio SFZ banks).",
        attribution="Shan (SGM-V2.01)",
        sample_rate_hz=44100,
        bit_depth=16,
        audio_format="SF2",
    ),
    "musescore-general": AssetSpec(
        name="musescore-general",
        filename="MuseScore_General.sf2",
        url="https://ftp.osuosl.org/pub/musescore/soundfont/MuseScore_General/MuseScore_General.sf2",
        license="MIT",
        version="0.2",
        min_bytes=150_000_000,
        tier="studio",
        category="gm-soundfont",
        description="Studio-grade 205 MB MIT-licensed orchestral and band SoundFont (default StudioBundle SF2).",
        attribution="S. Christian Collins & Frank Wen (MuseScore General)",
        sample_rate_hz=44100,
        bit_depth=16,
        audio_format="SF2",
    ),
}

SFZ_BANK_REGISTRY: dict[str, AssetSpec] = {
    "sso": AssetSpec(
        name="sso",
        filename="sso-825e240ee518.zip",
        url="https://github.com/peastman/sso/archive/825e240ee518103e11903c49f42983914ed713cc.zip",
        license="CC Sampling Plus 1.0 (Sonatina Symphonic Orchestra — Full Orchestra)",
        version="825e240ee518",
        min_bytes=5_000_000,
        tier="legacy",
        category="orchestra",
        description="Compact legacy orchestral SFZ library (mostly single-velocity; prefer vsco2-ce + vcsl for studio realism).",
        attribution="Mattias Westlund / Peter Eastman (Sonatina Symphonic Orchestra)",
        velocity_layers=1,
        sample_rate_hz=44100,
        bit_depth=16,
        audio_format="WAV",
    ),
    "vsco2-ce": AssetSpec(
        name="vsco2-ce",
        filename="VSCO-2-CE-440300901dfe.zip",
        url="https://github.com/sgossner/VSCO-2-CE/archive/440300901dfe9275fd84e0b7763af1f8443ae62e.zip",
        license="CC0 1.0 Public Domain (Versilian Studios Chamber Orchestra CE)",
        version="440300901dfe",
        min_bytes=10_000_000,
        tier="studio",
        category="orchestra",
        description="Multi-velocity, round-robin chamber orchestra (strings, brass, woodwinds, percussion, keys).",
        attribution="Versilian Studios (VSCO 2 Community Edition, CC0)",
        velocity_layers=3,
        round_robins=2,
        sample_rate_hz=44100,
        bit_depth=16,
        audio_format="WAV",
    ),
    "salamander-piano": AssetSpec(
        name="salamander-piano",
        filename="SalamanderGrandPiano-3382bf9496bb.zip",
        url="https://github.com/sfzinstruments/SalamanderGrandPiano/archive/3382bf9496bba2486f5ab0de55a264d1dfc38404.zip",
        license="CC-BY 3.0 (Yamaha C5 Concert Grand Piano, 16 velocity layers FLAC)",
        version="3382bf9496bb",
        min_bytes=10_000_000,
        tier="studio",
        category="piano",
        description="Yamaha C5 concert grand piano recorded with 16 velocity layers, hammer/release resonances, and lossless 48 kHz/24-bit FLAC.",
        attribution="Alexander Holm (Salamander Grand Piano, CC-BY 3.0)",
        velocity_layers=16,
        sample_rate_hz=48000,
        bit_depth=24,
        audio_format="FLAC",
    ),
    "splendid-piano": AssetSpec(
        name="splendid-piano",
        filename="SplendidGrandPiano-1c595d827b7f.zip",
        url="https://github.com/sfzinstruments/SplendidGrandPiano/archive/1c595d827b7fd7f0be3134aaed0f90b3662a09cf.zip",
        license="Public Domain (Steinway Concert Grand Piano, multi-velocity FLAC)",
        version="1c595d827b7f",
        min_bytes=10_000_000,
        tier="studio",
        category="piano",
        description="Steinway concert grand piano with multi-velocity dynamics in lossless FLAC.",
        attribution="Splendid Grand Piano (Public Domain)",
        velocity_layers=4,
        sample_rate_hz=44100,
        bit_depth=16,
        audio_format="FLAC",
    ),
    "virtuosity-drums": AssetSpec(
        name="virtuosity-drums",
        filename="virtuosity_drums-9f04cf9a7345.zip",
        url="https://github.com/sfzinstruments/virtuosity_drums/archive/9f04cf9a734527edfbb0a4eee1f674e45bbf71bc.zip",
        license="CC0 1.0 Public Domain (Versilian + Karoryfer Acoustic Studio Drum Kit)",
        version="9f04cf9a7345",
        min_bytes=5_000_000,
        tier="studio",
        category="drums",
        description="Acoustic studio drum kit with multi-velocity layers, round-robins, and hi-hat choke groups.",
        attribution="Versilian Studios & Karoryfer Samples (CC0)",
        velocity_layers=8,
        round_robins=4,
        sample_rate_hz=44100,
        bit_depth=24,
        audio_format="FLAC",
    ),
    "karoryfer-meatbass": AssetSpec(
        name="karoryfer-meatbass",
        filename="karoryfer.meatbass-ac9e859564bd.zip",
        url="https://github.com/sfzinstruments/karoryfer.meatbass/archive/ac9e859564bda286ab5ec672d00ff1aa2fef2895.zip",
        license="CC0 1.0 Public Domain (Karoryfer Acoustic Upright Double Bass)",
        version="ac9e859564bd",
        min_bytes=5_000_000,
        tier="studio",
        category="bass",
        description="Deeply sampled acoustic upright double bass with velocity layers and round-robin plucks.",
        attribution="Karoryfer Samples (CC0)",
        velocity_layers=4,
        round_robins=4,
        sample_rate_hz=44100,
        bit_depth=24,
        audio_format="FLAC",
    ),
    "karoryfer-emilyguitar": AssetSpec(
        name="karoryfer-emilyguitar",
        filename="karoryfer.emilyguitar-b4920dc662fd.zip",
        url="https://github.com/sfzinstruments/karoryfer.emilyguitar/archive/b4920dc662fd9cad6dcaccdeecffdd91c8725d8c.zip",
        license="CC0 1.0 Public Domain (Karoryfer Acoustic/Electric Guitar)",
        version="b4920dc662fd",
        min_bytes=5_000_000,
        tier="studio",
        category="guitar",
        description="Multi-velocity, round-robin acoustic and clean electric guitar.",
        attribution="Karoryfer Samples (CC0)",
        velocity_layers=4,
        round_robins=4,
        sample_rate_hz=44100,
        bit_depth=24,
        audio_format="FLAC",
    ),
    "karoryfer-growlybass": AssetSpec(
        name="karoryfer-growlybass",
        filename="karoryfer.growlybass-4f483268fc66.zip",
        url="https://github.com/sfzinstruments/karoryfer.growlybass/archive/4f483268fc66b5a6d5781d421c0d11b8d08d3fc6.zip",
        license="CC0 1.0 Public Domain (Karoryfer Squier Jazz Electric Bass)",
        version="4f483268fc66",
        min_bytes=5_000_000,
        tier="studio",
        category="bass",
        description="Squier Jazz electric bass with multi-velocity fingered/picked layers and round-robin alternations.",
        attribution="Karoryfer Samples (CC0)",
        velocity_layers=4,
        round_robins=4,
        sample_rate_hz=44100,
        bit_depth=24,
        audio_format="FLAC",
    ),
    "karoryfer-shinyguitar": AssetSpec(
        name="karoryfer-shinyguitar",
        filename="karoryfer.shinyguitar-57243cca8527.zip",
        url="https://github.com/sfzinstruments/karoryfer.shinyguitar/archive/57243cca85277dbcc120ce17c6178032f93c80f3.zip",
        license="CC0 1.0 Public Domain (Karoryfer Hollowbody Jazz Archtop Guitar)",
        version="57243cca8527",
        min_bytes=5_000_000,
        tier="studio",
        category="guitar",
        description="Hollowbody jazz archtop guitar with velocity layers and round-robins.",
        attribution="Karoryfer Samples (CC0)",
        velocity_layers=4,
        round_robins=4,
        sample_rate_hz=44100,
        bit_depth=24,
        audio_format="FLAC",
    ),
    "karoryfer-black-green-guitars": AssetSpec(
        name="karoryfer-black-green-guitars",
        filename="karoryfer.black-and-green-guitars-b3b3249d37dc.zip",
        url="https://github.com/sfzinstruments/karoryfer.black-and-green-guitars/archive/b3b3249d37dc977a1a297bd2dc053e6d9b6b805c.zip",
        license="CC0 1.0 Public Domain (Karoryfer Electric Guitars — Rock/Indie)",
        version="b3b3249d37dc",
        min_bytes=5_000_000,
        tier="studio",
        category="guitar",
        description="Dual rock/indie electric guitars with palm mutes, sustains, velocity layers, and round-robins.",
        attribution="Karoryfer Samples (CC0)",
        velocity_layers=4,
        round_robins=4,
        sample_rate_hz=44100,
        bit_depth=24,
        audio_format="FLAC",
    ),
    "jrhodes3c": AssetSpec(
        name="jrhodes3c",
        filename="jlearman.jRhodes3c-a61459a0cbf9.zip",
        url="https://github.com/sfzinstruments/jlearman.jRhodes3c/archive/a61459a0cbf9c8f20d269b68693c656ff352de78.zip",
        license="MIT/Open (1977 Fender Rhodes Mark I Stage 73 Electric Piano)",
        version="a61459a0cbf9",
        min_bytes=2_000_000,
        tier="studio",
        category="epiano",
        description="1977 Fender Rhodes Mark I Stage 73 electric piano with 5 velocity layers and authentic bark.",
        attribution="Jeff Learman (jRhodes3c)",
        velocity_layers=5,
        sample_rate_hz=44100,
        bit_depth=16,
        audio_format="FLAC",
    ),
    "freepats-spanish-guitar": AssetSpec(
        name="freepats-spanish-guitar",
        filename="spanish-classical-guitar-6f4eb1b092ac.zip",
        url="https://github.com/freepats/spanish-classical-guitar/archive/6f4eb1b092acc88f5448cea1a0001bd07b971af8.zip",
        license="CC-BY 3.0 (FreePats Nylon-String Classical Acoustic Guitar)",
        version="6f4eb1b092ac",
        min_bytes=2_000_000,
        tier="studio",
        category="guitar",
        description="Nylon-string classical acoustic guitar recorded chromatically with natural dynamics.",
        attribution="FreePats Project (CC-BY 3.0)",
        velocity_layers=3,
        sample_rate_hz=48000,
        bit_depth=24,
        audio_format="WAV",
    ),
    "freepats-clean-guitar": AssetSpec(
        name="freepats-clean-guitar",
        filename="electric-guitar-FSBS-clean-192cf0d9bf2c.zip",
        url="https://github.com/freepats/electric-guitar-FSBS-clean/archive/192cf0d9bf2c4ba6ead8e3524ba3f78818e4fe91.zip",
        license="CC0 1.0 Public Domain (FreePats Clean Electric Guitar)",
        version="192cf0d9bf2c",
        min_bytes=2_000_000,
        tier="studio",
        category="guitar",
        description="Clean direct-injected electric guitar ready for amp/cabinet modeling.",
        attribution="FreePats Project (CC0)",
        velocity_layers=3,
        sample_rate_hz=48000,
        bit_depth=24,
        audio_format="WAV",
    ),
    "freepats-synth-perc": AssetSpec(
        name="freepats-synth-perc",
        filename="synthesizer-percussion-39bbabce8e0e.zip",
        url="https://github.com/freepats/synthesizer-percussion/archive/39bbabce8e0e10aa259d5d94fca329f668733185.zip",
        license="CC0 1.0 Public Domain (FreePats Vintage Analog Synth Percussion)",
        version="39bbabce8e0e",
        min_bytes=500_000,
        tier="studio",
        category="drums",
        description="Vintage analog electronic drum and percussion hits.",
        attribution="FreePats Project (CC0)",
        sample_rate_hz=48000,
        bit_depth=24,
        audio_format="WAV",
    ),
    "freepats-button-accordion": AssetSpec(
        name="freepats-button-accordion",
        filename="button-accordion-HN-d70d16456fd9.zip",
        url="https://github.com/freepats/button-accordion-HN/archive/d70d16456fd99305d1c24c612b205ab38846eb0f.zip",
        license="CC0 1.0 Public Domain (FreePats Button Accordion HN)",
        version="d70d16456fd9",
        min_bytes=1_000_000,
    ),
    # --- Catalog expanded from https://sfzinstruments.github.io/ (CC & Free FOSS) ---
    "aliexpress-erhu": AssetSpec(
        name="aliexpress-erhu",
        filename="aliexpress-erhu-6615047b2fd0.zip",
        url="https://github.com/sfzinstruments/aliexpress-erhu/archive/6615047b2fd06126877483e97b8bb4af9d00b080.zip",
        license="CC0-1.0 (AliExpress Erhu (Bowed Two-String Fiddle))",
        version="6615047b2fd0",
        min_bytes=5_000_000,
    ),
    "body-percussion": AssetSpec(
        name="body-percussion",
        filename="body_percussion-4ac9d8966679.zip",
        url="https://github.com/sfzinstruments/body_percussion/archive/4ac9d8966679c648b62fa10a188179e186b97f24.zip",
        license="CC0-1.0 (Body Percussion Samples)",
        version="4ac9d8966679",
        min_bytes=5_000_000,
    ),
    "cithara-barbarica": AssetSpec(
        name="cithara-barbarica",
        filename="cithara-barbarica-a47c10dc4a26.zip",
        url="https://github.com/sfzinstruments/cithara-barbarica/archive/a47c10dc4a26538a8a56d31d3436488138292ca2.zip",
        license="CC0-1.0 (Cithara Barbarica (10-String Medieval Lyre))",
        version="a47c10dc4a26",
        min_bytes=5_000_000,
    ),
    "discord-sfz-gm": AssetSpec(
        name="discord-sfz-gm",
        filename="Discord-SFZ-GM-Bank-7a9c478fe331.zip",
        url="https://github.com/sfzinstruments/Discord-SFZ-GM-Bank/archive/7a9c478fe331f94f246d33332f0adedb25bbbe27.zip",
        license="Open Source (Discord SFZ General MIDI Soundbank (Open Source))",
        version="7a9c478fe331",
        min_bytes=5_000_000,
    ),
    "drumgizmo-drskit": AssetSpec(
        name="drumgizmo-drskit",
        filename="DrumGizmo.DRSKit-b01448990a31.zip",
        url="https://github.com/sfzinstruments/DrumGizmo.DRSKit/archive/b01448990a31f722542f1812e56159a97a6a2a82.zip",
        license="CC-BY-4.0 (DrumGizmo DRSKit v1.0 Multi-Mic Drum Kit)",
        version="b01448990a31",
        min_bytes=5_000_000,
        tier="studio",
        category="drums",
        description="Multi-mic acoustic studio drum kit with close, overhead, and room perspectives.",
        attribution="DrumGizmo Project (CC-BY 4.0)",
        velocity_layers=12,
        round_robins=4,
        sample_rate_hz=44100,
        bit_depth=16,
        audio_format="WAV",
    ),
    "drumgizmo-muldjordkit": AssetSpec(
        name="drumgizmo-muldjordkit",
        filename="DrumGizmo.MuldjordKit-fc165714974a.zip",
        url="https://github.com/sfzinstruments/DrumGizmo.MuldjordKit/archive/fc165714974aa843125ce88597f341b31376e1d5.zip",
        license="CC-BY-4.0 (DrumGizmo MuldjordKit v1.0 Drum Kit)",
        version="fc165714974a",
        min_bytes=5_000_000,
        tier="studio",
        category="drums",
        description="Punchy multi-mic rock/metal acoustic drum kit.",
        attribution="DrumGizmo Project (CC-BY 4.0)",
        velocity_layers=10,
        round_robins=4,
        sample_rate_hz=44100,
        bit_depth=16,
        audio_format="WAV",
    ),
    "dsmolken-double-bass": AssetSpec(
        name="dsmolken-double-bass",
        filename="dsmolken.double-bass-c2985eb64710.zip",
        url="https://github.com/sfzinstruments/dsmolken.double-bass/archive/c2985eb647109d2a8f30a70071e3e163339d7396.zip",
        license="CC0-1.0 (D. Smolken Acoustic Double Bass)",
        version="c2985eb64710",
        min_bytes=5_000_000,
    ),
    "ethan-winer-collection": AssetSpec(
        name="ethan-winer-collection",
        filename="EthanWiner.Soundfonts-173e3f897a92.zip",
        url="https://github.com/sfzinstruments/EthanWiner.Soundfonts/archive/173e3f897a922dc9fb9b96ae743f82c9d5ad1e19.zip",
        license="Public Domain (Ethan Winer Small-Size Instruments Collection)",
        version="173e3f897a92",
        min_bytes=3_793_152,
    ),
    "flamestudios-banjo": AssetSpec(
        name="flamestudios-banjo",
        filename="FlameStudios.Kay5StringBanjo-a773f1625db5.zip",
        url="https://github.com/sfzinstruments/FlameStudios.Kay5StringBanjo/archive/a773f1625db53a8a4d1bc10098d867561e21fd09.zip",
        license="GPL-3.0-or-later (FlameStudios Kay 5-String Closed-Back Banjo)",
        version="a773f1625db5",
        min_bytes=5_000_000,
    ),
    "ganjo": AssetSpec(
        name="ganjo",
        filename="ganjo-ccff5cd5cd3b.zip",
        url="https://github.com/sfzinstruments/ganjo/archive/ccff5cd5cd3b513873a48994c07724d9d3c39e1c.zip",
        license="CC0-1.0 (itsclipping 6-String Guitar Banjo)",
        version="ccff5cd5cd3b",
        min_bytes=5_000_000,
    ),
    "greg-sullivan-epianos": AssetSpec(
        name="greg-sullivan-epianos",
        filename="GregSullivan.E-Pianos-8c3e581acda3.zip",
        url="https://github.com/sfzinstruments/GregSullivan.E-Pianos/archive/8c3e581acda3594b553948ff0222d4f84a698376.zip",
        license="CC-BY-3.0 (Greg Sullivan Electric Pianos (Yamaha CP80, Hohner Pianet T, Wurlitzer EP200))",
        version="8c3e581acda3",
        min_bytes=4_809_472,
        tier="studio",
        category="epiano",
        description="Vintage electric pianos: Yamaha CP80, Hohner Pianet T, and Wurlitzer EP200.",
        attribution="Greg Sullivan (CC-BY 3.0)",
        velocity_layers=4,
        sample_rate_hz=44100,
        bit_depth=16,
        audio_format="FLAC",
    ),
    "gtown-church": AssetSpec(
        name="gtown-church",
        filename="GTownChurchSamplingProject-6a1454ad43c2.zip",
        url="https://github.com/sfzinstruments/GTownChurchSamplingProject/archive/6a1454ad43c24a91b1a55ae053dd8b0e148969e4.zip",
        license="CC Sampling Plus 1.0 (G-Town Church Sampling Project (Recorded in Grebbestad, Sweden))",
        version="6a1454ad43c2",
        min_bytes=5_000_000,
    ),
    "headroom-piano": AssetSpec(
        name="headroom-piano",
        filename="BengtNilsson.HeadroomPiano-2a7df3f72522.zip",
        url="https://github.com/sfzinstruments/BengtNilsson.HeadroomPiano/archive/2a7df3f7252227a3484202c1d61bc1bfe352a971.zip",
        license="CC-BY-4.0 (Bengt Nilsson Headroom Piano (Yamaha C3 Grand Piano))",
        version="2a7df3f72522",
        min_bytes=5_000_000,
        tier="studio",
        category="piano",
        description="Intimate Yamaha C3 grand piano with warm studio room capture.",
        attribution="Bengt Nilsson (CC-BY 4.0)",
        velocity_layers=5,
        sample_rate_hz=44100,
        bit_depth=24,
        audio_format="FLAC",
    ),
    "hungarian-zither": AssetSpec(
        name="hungarian-zither",
        filename="hungarian_zither-973d9445ba89.zip",
        url="https://github.com/sfzinstruments/hungarian_zither/archive/973d9445ba890661a4f4cd8e417d36134fb5f337.zip",
        license="CC0-1.0 (Hungarian Zither (Eastern European Plucked Zither))",
        version="973d9445ba89",
        min_bytes=5_000_000,
    ),
    "ixox-flute": AssetSpec(
        name="ixox-flute",
        filename="Ixox.Flute-0cc54468bb0d.zip",
        url="https://github.com/sfzinstruments/Ixox.Flute/archive/0cc54468bb0d2d9b32921958585caad65ba8df21.zip",
        license="CC-BY-4.0 (Xavier Hosxe Ixox Flute)",
        version="0cc54468bb0d",
        min_bytes=2_377_472,
        tier="studio",
        category="woodwinds",
        description="Expressive multi-velocity concert flute with breath and vibrato articulations.",
        attribution="Xavier Hosxe (Ixox Flute, CC-BY 4.0)",
        velocity_layers=3,
        sample_rate_hz=44100,
        bit_depth=16,
        audio_format="FLAC",
    ),
    "jlearman-steeldrum": AssetSpec(
        name="jlearman-steeldrum",
        filename="jlearman.SteelDrum-dc15a36ad69a.zip",
        url="https://github.com/sfzinstruments/jlearman.SteelDrum/archive/dc15a36ad69a43b0d240fcbd0cc78fbc61b2b47e.zip",
        license="Unlicense (Jeff Learman Chromatic C Tenor Steel Drum v2)",
        version="dc15a36ad69a",
        min_bytes=5_000_000,
    ),
    "jrhodes3d": AssetSpec(
        name="jrhodes3d",
        filename="jlearman.jRhodes3d-4508215a0ec6.zip",
        url="https://github.com/sfzinstruments/jlearman.jRhodes3d/archive/4508215a0ec6613a2af19d6f4dc7b329e0e7bba0.zip",
        license="CC-BY-NC-4.0 (Jeff Learman 1977 Rhodes Mark I Stage 73 (Unlooped Full-Length))",
        version="4508215a0ec6",
        min_bytes=5_000_000,
    ),
    "karoryfer-272-merry-orks": AssetSpec(
        name="karoryfer-272-merry-orks",
        filename="karoryfer.272-merry-orks-a437e2c02014.zip",
        url="https://github.com/sfzinstruments/karoryfer.272-merry-orks/archive/a437e2c02014e02710a104a6692193eab8672d0a.zip",
        license="CC0-1.0 (Karoryfer 272 Merry Orks (Female Metal Vocals))",
        version="a437e2c02014",
        min_bytes=5_000_000,
    ),
    "karoryfer-bear-sax": AssetSpec(
        name="karoryfer-bear-sax",
        filename="karoryfer.bear-sax-7abb3c652525.zip",
        url="https://github.com/sfzinstruments/karoryfer.bear-sax/archive/7abb3c652525a15dfac80e1b5dfbba9964ee568f.zip",
        license="CC0-1.0 (Karoryfer Bear Sax (1926 Conn Baritone Saxophone))",
        version="7abb3c652525",
        min_bytes=5_000_000,
    ),
    "karoryfer-big-little-bass": AssetSpec(
        name="karoryfer-big-little-bass",
        filename="karoryfer.big-little-bass-4e92bdf54dcd.zip",
        url="https://github.com/sfzinstruments/karoryfer.big-little-bass/archive/4e92bdf54dcd2d6cfad968cc90542d5461c9b9fc.zip",
        license="CC0-1.0 (Karoryfer Big Little Bass)",
        version="4e92bdf54dcd",
        min_bytes=5_000_000,
    ),
    "karoryfer-big-rusty-drums": AssetSpec(
        name="karoryfer-big-rusty-drums",
        filename="karoryfer.big-rusty-drums-f07ce00df34a.zip",
        url="https://github.com/sfzinstruments/karoryfer.big-rusty-drums/archive/f07ce00df34a46b6b08375be56fe116cf15782bc.zip",
        license="CC0-1.0 (Karoryfer Big Rusty Drums (1980s Polish Oversized Kit))",
        version="f07ce00df34a",
        min_bytes=5_000_000,
    ),
    "karoryfer-bigcat-cello": AssetSpec(
        name="karoryfer-bigcat-cello",
        filename="karoryfer-bigcat.cello-6fd75fbfc1db.zip",
        url="https://github.com/sfzinstruments/karoryfer-bigcat.cello/archive/6fd75fbfc1dbb3109bf26220ba1adea46188a18b.zip",
        license="CC0-1.0 (Karoryfer & Bigcat Flexible Solo Cello)",
        version="6fd75fbfc1db",
        min_bytes=5_000_000,
        tier="studio",
        category="strings",
        description="Expressive solo cello with sustains, spiccato, pizzicato, and multi-velocity dynamics.",
        attribution="Karoryfer Samples & Bigcat Instruments (CC0)",
        velocity_layers=3,
        round_robins=2,
        sample_rate_hz=44100,
        bit_depth=24,
        audio_format="FLAC",
    ),
    "karoryfer-black-blue-basses": AssetSpec(
        name="karoryfer-black-blue-basses",
        filename="karoryfer.black-and-blue-basses-6e7d674cdb41.zip",
        url="https://github.com/sfzinstruments/karoryfer.black-and-blue-basses/archive/6e7d674cdb41be7a54dbccb15472401ad01099b9.zip",
        license="CC0-1.0 (Karoryfer Black and Blue Basses (Two 5-String Basses))",
        version="6e7d674cdb41",
        min_bytes=5_000_000,
    ),
    "karoryfer-caveman-cosmonaut": AssetSpec(
        name="karoryfer-caveman-cosmonaut",
        filename="karoryfer.caveman-cosmonaut-9de9bcfcbc6d.zip",
        url="https://github.com/sfzinstruments/karoryfer.caveman-cosmonaut/archive/9de9bcfcbc6d2b20bea5c1116cd07a310febc339.zip",
        license="CC0-1.0 (Karoryfer Caveman Cosmonaut (1983 Polish Unitra B-11 Transistor Organ Synth))",
        version="9de9bcfcbc6d",
        min_bytes=5_000_000,
    ),
    "karoryfer-cowsynth": AssetSpec(
        name="karoryfer-cowsynth",
        filename="karoryfer.cowsynth-5a5b5afc2dab.zip",
        url="https://github.com/sfzinstruments/karoryfer.cowsynth/archive/5a5b5afc2dabbe54cf9d75ab64711ce01862b42c.zip",
        license="CC0-1.0 (Karoryfer Cowsynth (Bagpipe-Oscillator Synth))",
        version="5a5b5afc2dab",
        min_bytes=3_516_160,
    ),
    "karoryfer-ergo": AssetSpec(
        name="karoryfer-ergo",
        filename="karoryfer.ergo-c3232f03608e.zip",
        url="https://github.com/sfzinstruments/karoryfer.ergo/archive/c3232f03608e07e4e274c8ad9a1a4c32885f75c4.zip",
        license="CC0-1.0 (Karoryfer Ergo Electric Upright Bass)",
        version="c3232f03608e",
        min_bytes=5_000_000,
    ),
    "karoryfer-fashionbass": AssetSpec(
        name="karoryfer-fashionbass",
        filename="karoryfer.fashionbass-0703973b300a.zip",
        url="https://github.com/sfzinstruments/karoryfer.fashionbass/archive/0703973b300a6bacb837602be9b588ab64732a72.zip",
        license="CC0-1.0 (Karoryfer Fashionbass (Jazz Electric Bass))",
        version="0703973b300a",
        min_bytes=5_000_000,
    ),
    "karoryfer-frankensnare": AssetSpec(
        name="karoryfer-frankensnare",
        filename="karoryfer.frankensnare-9151c2d79fcb.zip",
        url="https://github.com/sfzinstruments/karoryfer.frankensnare/archive/9151c2d79fcbb73c65d63f78918d4ba7abc91a81.zip",
        license="CC0-1.0 (Karoryfer Frankensnare (Snare Drum Collection))",
        version="9151c2d79fcb",
        min_bytes=5_000_000,
    ),
    "karoryfer-gogodze-phu-1": AssetSpec(
        name="karoryfer-gogodze-phu-1",
        filename="karoryfer.gogodze-phu-vol-i-7452f62060cd.zip",
        url="https://github.com/sfzinstruments/karoryfer.gogodze-phu-vol-i/archive/7452f62060cd3a468c78bc361d96a4dfb30879c9.zip",
        license="CC0-1.0 (Karoryfer Gogodze Phu Vol I (Ghanaian Bobobo Drums & Cajon))",
        version="7452f62060cd",
        min_bytes=5_000_000,
    ),
    "karoryfer-gogodze-phu-2": AssetSpec(
        name="karoryfer-gogodze-phu-2",
        filename="karoryfer.gogodze-phu-vol-ii-69a0274cdc39.zip",
        url="https://github.com/sfzinstruments/karoryfer.gogodze-phu-vol-ii/archive/69a0274cdc39c99c3098cde1bc3789690de86d62.zip",
        license="CC0-1.0 (Karoryfer Gogodze Phu Vol II (Variable-Fidelity Drum Kit))",
        version="69a0274cdc39",
        min_bytes=5_000_000,
    ),
    "karoryfer-hat-with-the-phat": AssetSpec(
        name="karoryfer-hat-with-the-phat",
        filename="Karoryfer.TheHatWithThePhat-afa76f2c9c88.zip",
        url="https://github.com/sfzinstruments/Karoryfer.TheHatWithThePhat/archive/afa76f2c9c88e2e27d72a0c2216b1eae3c47b835.zip",
        license="CC0-1.0 (Karoryfer The Hat With The Phat (Giant Ride-Cymbal Hi-Hat))",
        version="afa76f2c9c88",
        min_bytes=5_000_000,
    ),
    "karoryfer-horse-pulse": AssetSpec(
        name="karoryfer-horse-pulse",
        filename="Karoryfer.HorsePulse-6f4749d54512.zip",
        url="https://github.com/sfzinstruments/Karoryfer.HorsePulse/archive/6f4749d54512d762098ca726a3cbd13444562904.zip",
        license="CC0-1.0 (Karoryfer Horse Pulse (Pizzicato Bass Tagelharpa))",
        version="6f4749d54512",
        min_bytes=5_000_000,
    ),
    "karoryfer-pastabass": AssetSpec(
        name="karoryfer-pastabass",
        filename="karoryfer.pastabass-90135cd026db.zip",
        url="https://github.com/sfzinstruments/karoryfer.pastabass/archive/90135cd026db5d4fa0fe538240b4203f085f5244.zip",
        license="CC0-1.0 (Karoryfer Pastabass (Squier Bass VI))",
        version="90135cd026db",
        min_bytes=5_000_000,
    ),
    "karoryfer-scarypiano": AssetSpec(
        name="karoryfer-scarypiano",
        filename="karoryfer.scarypiano-46305e8cb712.zip",
        url="https://github.com/sfzinstruments/karoryfer.scarypiano/archive/46305e8cb71239bfa861fbe8487dd12b8d8de40c.zip",
        license="CC0-1.0 (Karoryfer Scarypiano (Processed Experimental Piano))",
        version="46305e8cb712",
        min_bytes=5_000_000,
    ),
    "karoryfer-sneakybass": AssetSpec(
        name="karoryfer-sneakybass",
        filename="karoryfer.sneakybass-cc1a67e5c913.zip",
        url="https://github.com/sfzinstruments/karoryfer.sneakybass/archive/cc1a67e5c913678b85eaad1a3b5cb180d3be3e2d.zip",
        license="CC0-1.0 (Karoryfer Sneakybass (Quiet Pizzicato Double Bass))",
        version="cc1a67e5c913",
        min_bytes=5_000_000,
    ),
    "karoryfer-squidpipes": AssetSpec(
        name="karoryfer-squidpipes",
        filename="karoryfer.squidpipes-b258528c8f49.zip",
        url="https://github.com/sfzinstruments/karoryfer.squidpipes/archive/b258528c8f49d6389ec2b4ec04a8b10013169dd9.zip",
        license="CC0-1.0 (Karoryfer Squidpipes (Experimental Bagpipes))",
        version="b258528c8f49",
        min_bytes=5_000_000,
    ),
    "karoryfer-string-cyborgs": AssetSpec(
        name="karoryfer-string-cyborgs",
        filename="karoryfer.string-cyborgs-f2238b3e36ae.zip",
        url="https://github.com/sfzinstruments/karoryfer.string-cyborgs/archive/f2238b3e36ae64c6383356221dc89c9c476c7b11.zip",
        license="CC0-1.0 (Karoryfer String Cyborgs (Hybrid Acoustic/Machine Strings))",
        version="f2238b3e36ae",
        min_bytes=5_000_000,
    ),
    "karoryfer-swagbass": AssetSpec(
        name="karoryfer-swagbass",
        filename="karoryfer.swagbass-9d10fcae71af.zip",
        url="https://github.com/sfzinstruments/karoryfer.swagbass/archive/9d10fcae71af1975988ddecd5af1c95d372c7355.zip",
        license="CC0-1.0 (Karoryfer Swagbass (Electric Bass))",
        version="9d10fcae71af",
        min_bytes=5_000_000,
    ),
    "karoryfer-swirly-drums": AssetSpec(
        name="karoryfer-swirly-drums",
        filename="karoryfer.swirly-drums-c40dafe0011c.zip",
        url="https://github.com/sfzinstruments/karoryfer.swirly-drums/archive/c40dafe0011cb2e54c0c220ff0fa308a11fc60f5.zip",
        license="CC0-1.0 (Karoryfer Swirly Drums (Brushed Punk/Indie Kit))",
        version="c40dafe0011c",
        min_bytes=5_000_000,
    ),
    "karoryfer-unruly-drums": AssetSpec(
        name="karoryfer-unruly-drums",
        filename="karoryfer.unruly-drums-9bf75c2a1392.zip",
        url="https://github.com/sfzinstruments/karoryfer.unruly-drums/archive/9bf75c2a1392f190cd1c264645653629f0b3a097.zip",
        license="CC0-1.0 (Karoryfer Unruly Drums (All-Snare Drum Kit))",
        version="9bf75c2a1392",
        min_bytes=5_000_000,
    ),
    "karoryfer-war-tuba": AssetSpec(
        name="karoryfer-war-tuba",
        filename="karoryfer.war-tuba-5b62dd6ef6b0.zip",
        url="https://github.com/sfzinstruments/karoryfer.war-tuba/archive/5b62dd6ef6b00281bb734769e44a63f5e013018a.zip",
        license="CC0-1.0 (Karoryfer War Tuba (Folk-Punk Tuba))",
        version="5b62dd6ef6b0",
        min_bytes=5_000_000,
    ),
    "karoryfer-weresax": AssetSpec(
        name="karoryfer-weresax",
        filename="karoryfer.weresax-a4d756b21d2a.zip",
        url="https://github.com/sfzinstruments/karoryfer.weresax/archive/a4d756b21d2a573aca0d840cce7e71ba5effd4c6.zip",
        license="CC0-1.0 (Karoryfer Weresax (Alto Saxophone))",
        version="a4d756b21d2a",
        min_bytes=5_000_000,
    ),
    "kinwie-dim-cabasa": AssetSpec(
        name="kinwie-dim-cabasa",
        filename="kinwie.dim-cabasa-016457e51a3e.zip",
        url="https://github.com/sfzinstruments/kinwie.dim-cabasa/archive/016457e51a3e6558ab49676789260b54ff52ff1b.zip",
        license="CC-BY-4.0 (kinwie Dim Cabasa (24-bit 48 kHz FLAC))",
        version="016457e51a3e",
        min_bytes=2_690_816,
    ),
    "legato-vocal-tutorial": AssetSpec(
        name="legato-vocal-tutorial",
        filename="legato_vocal_tutorial-fac6461ee4c7.zip",
        url="https://github.com/sfzinstruments/legato_vocal_tutorial/archive/fac6461ee4c7f498b23246eced644616fa58d2ec.zip",
        license="CC0-1.0 (SFZ Legato Vocal Tutorial Samples)",
        version="fac6461ee4c7",
        min_bytes=5_000_000,
    ),
    "mf-tin-whistle": AssetSpec(
        name="mf-tin-whistle",
        filename="mf-tin-whistle2-ogg.zip",
        url="https://www.fiedler-audio.de/cc-sounds/mf-tin-whistle2-ogg.zip",
        license="CC BY-NC-SA 3.0 (Markus Fiedler Tin Whistle in D v2.0)",
        version="2.0",
        min_bytes=2_000_000,
        tier="standard",
        category="woodwinds",
        description="Celtic Tin Whistle in D (Ogg Vorbis SFZ).",
        attribution="Markus Fiedler (CC BY-NC-SA 3.0)",
        audio_format="OGG",
    ),
    "mslp-vibes": AssetSpec(
        name="mslp-vibes",
        filename="mslp-vibes.zip",
        url="https://www.bandshed.net/sounds/sfz/vibes.zip",
        license="CC-BY-3.0 (Bandshed Records MSLP Vibraphone)",
        version="1.0",
        min_bytes=2_000_000,
        tier="standard",
        category="mallets",
        description="Multi-sampled studio vibraphone from Bandshed Records MSLP.",
        attribution="Bandshed Records (CC-BY 3.0)",
        audio_format="WAV",
    ),
    "mtg-solo-sax": AssetSpec(
        name="mtg-solo-sax",
        filename="MTG.SoloSax-b494d256549b.zip",
        url="https://github.com/sfzinstruments/MTG.SoloSax/archive/b494d256549b3d088fdec176ce82867f8a1f58b2.zip",
        license="CC-BY-4.0 (MTG Solo Saxophones (Soprano, Alto, Tenor, Baritone))",
        version="b494d256549b",
        min_bytes=5_000_000,
        tier="studio",
        category="brass",
        description="Complete solo saxophone quartet (soprano, alto, tenor, baritone) with chromatic multisampling.",
        attribution="Music Technology Group, UPF (CC-BY 4.0)",
        velocity_layers=3,
        sample_rate_hz=44100,
        bit_depth=16,
        audio_format="FLAC",
    ),
    "osiris-piano": AssetSpec(
        name="osiris-piano",
        filename="Osiris_Piano-18c6afccb60c.zip",
        url="https://github.com/sfzinstruments/Osiris_Piano/archive/18c6afccb60cff458edbf7c394571783e074e1e9.zip",
        license="CC0-1.0 (Versilian Studios & Karoryfer Osiris Piano)",
        version="18c6afccb60c",
        min_bytes=5_000_000,
        tier="studio",
        category="piano",
        description="Characterful CC0 studio upright/grand piano with multi-velocity dynamics.",
        attribution="Versilian Studios & Karoryfer Samples (CC0)",
        velocity_layers=4,
        sample_rate_hz=44100,
        bit_depth=24,
        audio_format="FLAC",
    ),
    "rickenbacker-4001": AssetSpec(
        name="rickenbacker-4001",
        filename="Project16Rickenbacker4001-9049f4d88a8c.zip",
        url="https://github.com/sfzinstruments/Project16Rickenbacker4001/archive/9049f4d88a8ce8b9e5d5a9a71f03e7bcfbf88f08.zip",
        license="CC-BY-NC-SA-3.0 (Project 16 Rickenbacker 4001 Bass (Fingered, Muted, Slap))",
        version="9049f4d88a8c",
        min_bytes=5_000_000,
    ),
    "sams-sonor": AssetSpec(
        name="sams-sonor",
        filename="SamsSonor-ef3e32058924.zip",
        url="https://github.com/sfzinstruments/SamsSonor/archive/ef3e32058924ed1c3335e86d03094d3f310a9104.zip",
        license="CC-BY-SA-4.0 (Sam Greene Sonor Force 3001 Drum Kit)",
        version="ef3e32058924",
        min_bytes=5_000_000,
    ),
    "sm-drums": AssetSpec(
        name="sm-drums",
        filename="SMDrums-32cfbff5df7f.zip",
        url="https://github.com/sfzinstruments/SMDrums/archive/32cfbff5df7f33226dfd64d021a58beed8c71ba6.zip",
        license="Public Domain (SM Drums v1.2 — Deeply Sampled Acoustic Drum Kit)",
        version="32cfbff5df7f",
        min_bytes=5_000_000,
        tier="studio",
        category="drums",
        description="Deeply sampled studio acoustic drum kit with extensive velocity layers, round-robins, and multi-mic room captures.",
        attribution="SM Drums Project (Public Domain)",
        velocity_layers=32,
        round_robins=4,
        sample_rate_hz=44100,
        bit_depth=24,
        audio_format="FLAC",
    ),
    "vcsl": AssetSpec(
        name="vcsl",
        filename="VCSL-v1.2.2-RC.zip",
        url="https://github.com/sgossner/VCSL/archive/v1.2.2-RC.zip",
        license="CC0-1.0 (Versilian Community Sample Library — General-Purpose Expansion to VSCO 2 CE)",
        version="v1.2.2-RC",
        min_bytes=10_000_000,
        tier="studio",
        category="orchestra",
        description="CC0 orchestral and world expansion: pitched percussion, mallets, harpsichord, keyboards, strings, and brass.",
        attribution="Versilian Studios Community (CC0)",
        velocity_layers=3,
        round_robins=2,
        sample_rate_hz=44100,
        bit_depth=16,
        audio_format="WAV",
    ),
    "wilkinson-naked-drums": AssetSpec(
        name="wilkinson-naked-drums",
        filename="WilkinsonAudio.NakedDrums-407732a54860.zip",
        url="https://github.com/sfzinstruments/WilkinsonAudio.NakedDrums/archive/407732a548606ac715ad8f3fbac63d9f4df77c0d.zip",
        license="CC-BY-4.0 (Wilkinson Audio Naked Drums (Multi-Mic, 10x Round-Robin))",
        version="407732a54860",
        min_bytes=5_000_000,
        tier="studio",
        category="drums",
        description="Raw, unprocessed multi-mic studio drum kit with 10x round-robin hits for zero machine-gunning.",
        attribution="Wilkinson Audio (CC-BY 4.0)",
        velocity_layers=8,
        round_robins=10,
        sample_rate_hz=44100,
        bit_depth=24,
        audio_format="FLAC",
    ),
    "zamenhof-stickmusterstuch": AssetSpec(
        name="zamenhof-stickmusterstuch",
        filename="zamenhof_stickmusterstuch_error-338133ee7fe6.zip",
        url="https://github.com/sfzinstruments/zamenhof_stickmusterstuch_error/archive/338133ee7fe6a429576c0dea3edfa1b9270201b6.zip",
        license="CC0-1.0 (Zamenhof Stickmusterstuch Error Experimental Samples)",
        version="338133ee7fe6",
        min_bytes=5_000_000,
    ),
}

IR_REGISTRY: dict[str, AssetSpec] = {
    "openair-usina-symphony": AssetSpec(
        name="openair-usina-symphony",
        filename="usina_main_s1_p1.wav",
        url="https://webfiles.york.ac.uk/OPENAIR/IRs/usina-del-arte-symphony-hall/stereo/usina_main_s1_p1.wav",
        license="CC-BY 4.0 (University of York OpenAIR — Usina del Arte Symphony Hall)",
        version="openair-v1",
        min_bytes=100_000,
        tier="studio",
        category="reverb-ir",
        description="Real symphony concert hall stereo impulse response (~1.9s RT60, orchestral and cinematic mixes).",
        attribution="University of York OpenAIR Library (CC-BY 4.0)",
        sample_rate_hz=48000,
        bit_depth=24,
        audio_format="WAV",
    ),
    "openair-york-minster": AssetSpec(
        name="openair-york-minster",
        filename="minster1_000_ortf_48k.wav",
        url="https://webfiles.york.ac.uk/OPENAIR/IRs/york-minster/stereo/minster1_000_ortf_48k.wav",
        license="CC-BY 4.0 (University of York OpenAIR — York Minster Cathedral, ORTF 48 kHz)",
        version="openair-v1",
        min_bytes=500_000,
        tier="studio",
        category="reverb-ir",
        description="Grand Gothic cathedral ORTF 48 kHz stereo impulse response for lush choir, organ, and cinematic tails.",
        attribution="University of York OpenAIR Library (CC-BY 4.0)",
        sample_rate_hz=48000,
        bit_depth=24,
        audio_format="WAV",
    ),
    "openair-hamilton-mausoleum": AssetSpec(
        name="openair-hamilton-mausoleum",
        filename="hm2_000_ortf_48k.wav",
        url="https://webfiles.york.ac.uk/OPENAIR/IRs/hamilton-mausoleum/stereo/hm2_000_ortf_48k.wav",
        license="CC-BY 4.0 (University of York OpenAIR — Hamilton Mausoleum, ORTF 48 kHz)",
        version="openair-v1",
        min_bytes=500_000,
        tier="studio",
        category="reverb-ir",
        description="Ultra-long stone reverberation chamber ORTF 48 kHz impulse response for ambient pads and sound design.",
        attribution="University of York OpenAIR Library (CC-BY 4.0)",
        sample_rate_hz=48000,
        bit_depth=24,
        audio_format="WAV",
    ),
    "openair-st-albans-chapel": AssetSpec(
        name="openair-st-albans-chapel",
        filename="stalbans_a_ortf.wav",
        url="https://webfiles.york.ac.uk/OPENAIR/IRs/lady-chapel-st-albans-cathedral/stereo/stalbans_a_ortf.wav",
        license="CC-BY 4.0 (University of York OpenAIR — Lady Chapel, St Albans Cathedral, ORTF)",
        version="openair-v1",
        min_bytes=200_000,
        tier="studio",
        category="reverb-ir",
        description="Warm medium stone chapel ORTF stereo impulse response for chamber strings, acoustic guitar, and vocals.",
        attribution="University of York OpenAIR Library (CC-BY 4.0)",
        sample_rate_hz=48000,
        bit_depth=24,
        audio_format="WAV",
    ),
    "openair-terrys-typing-room": AssetSpec(
        name="openair-terrys-typing-room",
        filename="terrys_typing_ortf.wav",
        url="https://webfiles.york.ac.uk/OPENAIR/IRs/terrys-typing-room/stereo/terrys_typing_ortf.wav",
        license="CC-BY 4.0 (University of York OpenAIR — Terry's Typing Room, ORTF 48 kHz)",
        version="openair-v1",
        min_bytes=500_000,
        tier="studio",
        category="reverb-ir",
        description="Tight live acoustic room ORTF 48 kHz impulse response for drums, rock, jazz, and studio glue.",
        attribution="University of York OpenAIR Library (CC-BY 4.0)",
        sample_rate_hz=48000,
        bit_depth=24,
        audio_format="WAV",
    ),
}

DEFAULT_SOUNDFONT = "generaluser-gs"
STUDIO_SOUNDFONT = "musescore-general"
BUNDLED_SFZ_DIR: Path = Path(__file__).resolve().parent / "data" / "sfz"

STUDIO_SFZ_DEFAULTS: dict[str, StudioRoleSpec] = {
    "grand_piano": StudioRoleSpec(
        role="grand_piano",
        bank="salamander-piano",
        patch_query="Salamander",
        description="Yamaha C5 Concert Grand Piano (16 velocity layers, 48 kHz/24-bit FLAC).",
        fallback_gm_program=0,
    ),
    "steinway_piano": StudioRoleSpec(
        role="steinway_piano",
        bank="splendid-piano",
        patch_query="Splendid",
        description="Steinway Concert Grand Piano (Public Domain, multi-velocity FLAC).",
        fallback_gm_program=0,
    ),
    "electric_piano": StudioRoleSpec(
        role="electric_piano",
        bank="jrhodes3c",
        patch_query="jRhodes",
        description="1977 Fender Rhodes Mark I Stage 73 (5 velocity layers, MIT/Open).",
        fallback_gm_program=4,
    ),
    "strings": StudioRoleSpec(
        role="strings",
        bank="vsco2-ce",
        patch_query="Violin",
        description="Versilian Studios Chamber Orchestra CE multi-velocity strings (CC0).",
        fallback_gm_program=48,
    ),
    "cello": StudioRoleSpec(
        role="cello",
        bank="karoryfer-bigcat-cello",
        patch_query="cello",
        description="Karoryfer & Bigcat expressive solo cello (CC0).",
        fallback_gm_program=42,
    ),
    "brass": StudioRoleSpec(
        role="brass",
        bank="vsco2-ce",
        patch_query="Horn",
        description="Versilian Studios Chamber Orchestra CE French horns & brass (CC0).",
        fallback_gm_program=60,
    ),
    "flute": StudioRoleSpec(
        role="flute",
        bank="ixox-flute",
        patch_query="flute",
        description="Ixox multi-velocity concert flute (CC-BY 4.0).",
        fallback_gm_program=73,
    ),
    "saxophone": StudioRoleSpec(
        role="saxophone",
        bank="mtg-solo-sax",
        patch_query="sax",
        description="MTG Solo Saxophones (soprano, alto, tenor, baritone, CC-BY 4.0).",
        fallback_gm_program=66,
    ),
    "acoustic_drums": StudioRoleSpec(
        role="acoustic_drums",
        bank="sm-drums",
        patch_query="SM",
        description="SM Drums v1.2 deeply sampled acoustic studio kit (Public Domain).",
        fallback_gm_program=16,
        fallback_channel=9,
    ),
    "studio_drums": StudioRoleSpec(
        role="studio_drums",
        bank="virtuosity-drums",
        patch_query="virtuosity",
        description="Versilian + Karoryfer acoustic studio drum kit with round-robins (CC0).",
        fallback_gm_program=16,
        fallback_channel=9,
    ),
    "multi_mic_drums": StudioRoleSpec(
        role="multi_mic_drums",
        bank="wilkinson-naked-drums",
        patch_query="naked",
        description="Wilkinson Audio multi-mic studio kit with 10x round-robin (CC-BY 4.0).",
        fallback_gm_program=16,
        fallback_channel=9,
    ),
    "electronic_drums": StudioRoleSpec(
        role="electronic_drums",
        bank="freepats-synth-perc",
        patch_query="perc",
        description="FreePats vintage analog synth percussion (CC0).",
        fallback_gm_program=25,
        fallback_channel=9,
    ),
    "electric_bass": StudioRoleSpec(
        role="electric_bass",
        bank="karoryfer-growlybass",
        patch_query="growly",
        description="Karoryfer Squier Jazz electric bass with velocity layers & round-robins (CC0).",
        fallback_gm_program=33,
    ),
    "upright_bass": StudioRoleSpec(
        role="upright_bass",
        bank="karoryfer-meatbass",
        patch_query="meatbass",
        description="Karoryfer acoustic upright double bass with round-robins (CC0).",
        fallback_gm_program=32,
    ),
    "rock_guitar": StudioRoleSpec(
        role="rock_guitar",
        bank="karoryfer-black-green-guitars",
        patch_query="guitar",
        description="Karoryfer rock/indie electric guitars with palm mutes & round-robins (CC0).",
        fallback_gm_program=29,
    ),
    "jazz_guitar": StudioRoleSpec(
        role="jazz_guitar",
        bank="karoryfer-shinyguitar",
        patch_query="shiny",
        description="Karoryfer hollowbody jazz archtop guitar (CC0).",
        fallback_gm_program=26,
    ),
    "classical_guitar": StudioRoleSpec(
        role="classical_guitar",
        bank="freepats-spanish-guitar",
        patch_query="guitar",
        description="FreePats nylon-string classical acoustic guitar (CC-BY 3.0).",
        fallback_gm_program=24,
    ),
    "clean_guitar": StudioRoleSpec(
        role="clean_guitar",
        bank="freepats-clean-guitar",
        patch_query="guitar",
        description="FreePats direct-injected clean electric guitar (CC0).",
        fallback_gm_program=27,
    ),
}

STUDIO_IR_DEFAULTS: dict[str, str] = {
    "concert_hall": "openair-usina-symphony",
    "cathedral": "openair-york-minster",
    "ambient_hall": "openair-hamilton-mausoleum",
    "chamber": "openair-st-albans-chapel",
    "studio_room": "openair-terrys-typing-room",
}

STUDIO_STARTER_PACK: tuple[str, ...] = (
    "salamander-piano",
    "vsco2-ce",
    "sm-drums",
    "jrhodes3c",
    "karoryfer-growlybass",
    "karoryfer-meatbass",
    "karoryfer-black-green-guitars",
)


def list_starter_sfz() -> dict[str, Path]:
    """Return bundled offline starter `.sfz` patches shipped inside vibewhl."""
    if not BUNDLED_SFZ_DIR.exists():
        return {}
    return {p.stem: p for p in sorted(BUNDLED_SFZ_DIR.glob("*.sfz"))}


def get_starter_sfz(name: str) -> Path:
    """Return the path to a bundled offline starter `.sfz` patch (e.g. ``'piano'``, ``'drum_kit'``)."""
    patches = list_starter_sfz()
    key = name.strip().lower().removesuffix(".sfz")
    if key not in patches:
        valid = ", ".join(sorted(patches))
        raise KeyError(f"Unknown bundled starter SFZ '{name}'. Available: {valid}")
    return patches[key]


def get_assets_dir(
    assets_dir: str | Path | None = None,
    *,
    create: bool = False,
) -> Path:
    """Return the soundbank storage directory (never ``~/.cache``).

    Resolution order:
    1. Explicit ``assets_dir`` argument
    2. ``VIBEWHL_ASSETS_DIR`` environment variable
    3. Existing project-local ``./soundbanks`` directory (if already present)
    4. OS-standard user data directory via ``platformdirs``
       (e.g. ``~/.local/share/vibewhl/soundbanks`` on Linux,
       ``~/Library/Application Support/vibewhl/soundbanks`` on macOS,
       ``%LOCALAPPDATA%\\vibewhl\\soundbanks`` on Windows)
    """
    if assets_dir is not None:
        root = Path(assets_dir)
    elif env_dir := os.environ.get("VIBEWHL_ASSETS_DIR"):
        root = Path(env_dir)
    else:
        local_dir = Path.cwd() / "soundbanks"
        if local_dir.is_dir():
            root = local_dir
        else:
            root = Path(user_data_dir("vibewhl", appauthor=False)) / "soundbanks"
    if create:
        root.mkdir(parents=True, exist_ok=True)
    return root


def get_cache_dir(cache_dir: str | Path | None = None) -> Path:
    """Backward-compatible alias for `get_assets_dir()` (never uses `~/.cache`)."""
    return get_assets_dir(cache_dir, create=False)


def _sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _download_atomic(
    url: str,
    dest: Path,
    *,
    min_bytes: int = 1024,
    sha256: str | None = None,
    mirrors: tuple[str, ...] = (),
    timeout: float = 120.0,
) -> tuple[Path, str]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    candidates = (url, *mirrors)
    for candidate in candidates:
        if not candidate.startswith("https://"):
            raise ValueError(
                f"Refusing insecure non-HTTPS asset URL '{candidate}'. All soundbank assets must use HTTPS."
            )
    last_error: Exception | None = None

    for candidate in candidates:
        hasher = hashlib.sha256()
        try:
            with httpx.stream("GET", candidate, follow_redirects=True, timeout=timeout) as resp:
                resp.raise_for_status()
                written = 0
                with tmp.open("wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=65536):
                        if chunk:
                            fh.write(chunk)
                            hasher.update(chunk)
                            written += len(chunk)
            if written < min_bytes:
                raise RuntimeError(
                    f"Downloaded asset from {candidate} is too small ({written} bytes < {min_bytes} bytes)."
                )
            digest = hasher.hexdigest()
            if sha256 is not None and digest != sha256.lower():
                raise RuntimeError(
                    f"SHA-256 mismatch for {candidate}: expected {sha256.lower()}, got {digest}."
                )
            tmp.replace(dest)
            return dest, digest
        except (httpx.HTTPError, OSError, RuntimeError) as exc:
            last_error = exc
            if tmp.exists():
                tmp.unlink()

    assert last_error is not None
    raise last_error


def _extract_zip_safe(zip_path: Path, dest_dir: Path) -> None:
    """Extract a zip archive while rejecting path-traversal (zip-slip) entries."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    resolved_root = dest_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            target = (resolved_root / info.filename).resolve()
            if not target.is_relative_to(resolved_root):
                raise RuntimeError(f"Unsafe path in zip archive '{zip_path.name}': {info.filename}")
        zf.extractall(resolved_root)


def _read_bank_manifest(bank_dir: Path) -> dict[str, str] | None:
    manifest_path = bank_dir / BANK_MANIFEST_FILENAME
    if not manifest_path.exists():
        return None
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _is_sfz_bank_ready(bank_dir: Path, spec: AssetSpec) -> bool:
    if not bank_dir.is_dir() or not any(bank_dir.rglob("*.sfz")):
        return False
    manifest = _read_bank_manifest(bank_dir)
    if manifest is not None:
        if manifest.get("version") != spec.version:
            return False
        return spec.sha256 is None or manifest.get("sha256") == spec.sha256.lower()
    # Backward compatibility with banks extracted prior to versioned manifests
    return (bank_dir / ".extracted").exists()


def ensure_soundfont(
    name: str = DEFAULT_SOUNDFONT,
    *,
    cache_dir: str | Path | None = None,
    force: bool = False,
) -> Path:
    """Ensure a named General MIDI SoundFont is cached locally and verified."""
    if name not in SOUNDFONT_REGISTRY:
        valid = ", ".join(sorted(SOUNDFONT_REGISTRY))
        raise ValueError(f"Unknown SoundFont '{name}'. Available: {valid}")

    spec = SOUNDFONT_REGISTRY[name]
    dest = get_assets_dir(cache_dir, create=True) / "soundfonts" / spec.filename
    if (
        not force
        and dest.exists()
        and dest.stat().st_size >= spec.min_bytes
        and (spec.sha256 is None or _sha256_file(dest) == spec.sha256.lower())
    ):
        return dest

    path, _ = _download_atomic(
        spec.url,
        dest,
        min_bytes=spec.min_bytes,
        sha256=spec.sha256,
        mirrors=spec.mirrors,
    )
    return path


def ensure_studio_soundfont(
    *,
    cache_dir: str | Path | None = None,
    force: bool = False,
) -> Path:
    """Ensure the studio-grade MIT SoundFont (`MuseScore_General.sf2`) is cached locally."""
    return ensure_soundfont(STUDIO_SOUNDFONT, cache_dir=cache_dir, force=force)


def ensure_studio_pack(
    banks: tuple[str, ...] | list[str] | None = None,
    *,
    cache_dir: str | Path | None = None,
    force: bool = False,
) -> dict[str, Path]:
    """Download and extract the curated studio-tier multi-sample SFZ pack."""
    selected = tuple(banks) if banks is not None else STUDIO_STARTER_PACK
    return {
        bank: ensure_sfz_bank(bank, cache_dir=cache_dir, force=force)
        for bank in selected
    }


def ensure_sfz_bank(
    name: str,
    *,
    cache_dir: str | Path | None = None,
    force: bool = False,
) -> Path:
    """Ensure a curated, version-locked multi-sample SFZ bank is downloaded and extracted locally."""
    if name not in SFZ_BANK_REGISTRY:
        valid = ", ".join(sorted(SFZ_BANK_REGISTRY))
        raise ValueError(f"Unknown SFZ bank '{name}'. Available: {valid}")

    spec = SFZ_BANK_REGISTRY[name]
    root = get_assets_dir(cache_dir, create=True)
    bank_dir = root / "sfz" / name
    if not force and _is_sfz_bank_ready(bank_dir, spec):
        return bank_dir

    zip_path = root / "sfz" / spec.filename
    if not force and zip_path.exists() and zip_path.stat().st_size >= spec.min_bytes:
        digest = _sha256_file(zip_path)
        if spec.sha256 is not None and digest != spec.sha256.lower():
            _, digest = _download_atomic(
                spec.url,
                zip_path,
                min_bytes=spec.min_bytes,
                sha256=spec.sha256,
                mirrors=spec.mirrors,
                timeout=300.0,
            )
    else:
        _, digest = _download_atomic(
            spec.url,
            zip_path,
            min_bytes=spec.min_bytes,
            sha256=spec.sha256,
            mirrors=spec.mirrors,
            timeout=300.0,
        )

    if bank_dir.exists():
        shutil.rmtree(bank_dir)
    _extract_zip_safe(zip_path, bank_dir)
    if zip_path.exists():
        zip_path.unlink()

    manifest = {
        "name": spec.name,
        "version": spec.version,
        "sha256": digest,
        "url": spec.url,
    }
    (bank_dir / BANK_MANIFEST_FILENAME).write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return bank_dir


def ensure_ir(
    name: str,
    *,
    cache_dir: str | Path | None = None,
    force: bool = False,
) -> Path:
    """Ensure a curated on-demand OpenAIR convolution impulse response WAV is cached locally."""
    if name not in IR_REGISTRY:
        valid = ", ".join(sorted(IR_REGISTRY))
        raise ValueError(f"Unknown OpenAIR IR '{name}'. Available: {valid}")

    spec = IR_REGISTRY[name]
    dest = get_assets_dir(cache_dir, create=True) / "irs" / spec.filename
    def valid_audio(path: Path) -> bool:
        try:
            import soundfile as sf

            info = sf.info(str(path))
            return info.frames > 0 and info.channels in (1, 2, 4) and info.samplerate > 0
        except (OSError, RuntimeError, ValueError):
            return False

    if (
        not force
        and dest.exists()
        and dest.stat().st_size >= spec.min_bytes
        and (spec.sha256 is None or _sha256_file(dest) == spec.sha256.lower())
        and valid_audio(dest)
    ):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    candidate = dest.parent / f".{dest.name}.{os.getpid()}.{uuid.uuid4().hex}.candidate"
    try:
        _download_atomic(
            spec.url,
            candidate,
            min_bytes=spec.min_bytes,
            sha256=spec.sha256,
            mirrors=spec.mirrors,
        )
        if not valid_audio(candidate):
            raise RuntimeError(f"Downloaded OpenAIR IR '{name}' is not a decodable mono/stereo/true-stereo audio file.")
        candidate.replace(dest)
        return dest
    finally:
        candidate.unlink(missing_ok=True)


def _spec_metadata(spec: AssetSpec, *, kind: str, cached: bool, path: Path) -> dict[str, Any]:
    return {
        "kind": kind,
        "version": spec.version,
        "cached": cached,
        "license": spec.license,
        "path": str(path),
        "tier": spec.tier,
        "category": spec.category,
        "description": spec.description,
        "attribution": spec.attribution,
        "velocity_layers": spec.velocity_layers,
        "round_robins": spec.round_robins,
        "sample_rate_hz": spec.sample_rate_hz,
        "bit_depth": spec.bit_depth,
        "audio_format": spec.audio_format,
        "url": spec.url,
    }


def list_soundbanks(
    cache_dir: str | Path | None = None,
    *,
    tier: QualityTier | None = None,
    kind: Literal["sfz", "sf2", "ir"] | None = None,
) -> dict[str, dict[str, Any]]:
    """Return status and fidelity metadata for bundled starter SFZ patches and registered SF2/SFZ/IR assets."""
    root = get_assets_dir(cache_dir, create=False)
    out: dict[str, dict[str, Any]] = {}
    if kind in (None, "sfz") and tier in (None, "standard"):
        for name, path in list_starter_sfz().items():
            out[f"starter-sfz:{name}"] = {
                "kind": "sfz",
                "version": "bundled",
                "cached": True,
                "license": "GPLv2 (Bundled offline starter SFZ wrapping bundled samples)",
                "path": str(path),
                "tier": "standard",
                "category": "starter-sfz",
                "description": f"Offline bundled starter SFZ patch '{name}'.",
                "attribution": "vibewhl bundled starter library",
                "velocity_layers": 1,
                "round_robins": None,
                "sample_rate_hz": 44100,
                "bit_depth": 16,
                "audio_format": "OGG/WAV",
                "url": "",
            }
    if kind in (None, "sf2"):
        for k, spec in SOUNDFONT_REGISTRY.items():
            if tier is not None and spec.tier != tier:
                continue
            p = root / "soundfonts" / spec.filename
            out[f"sf2:{k}"] = _spec_metadata(
                spec,
                kind="sf2",
                cached=p.exists() and p.stat().st_size >= spec.min_bytes,
                path=p,
            )
    if kind in (None, "sfz"):
        for k, spec in SFZ_BANK_REGISTRY.items():
            if tier is not None and spec.tier != tier:
                continue
            d = root / "sfz" / k
            out[f"sfz:{k}"] = _spec_metadata(
                spec,
                kind="sfz",
                cached=_is_sfz_bank_ready(d, spec),
                path=d,
            )
    if kind in (None, "ir"):
        for k, spec in IR_REGISTRY.items():
            if tier is not None and spec.tier != tier:
                continue
            p = root / "irs" / spec.filename
            out[f"ir:{k}"] = _spec_metadata(
                spec,
                kind="ir",
                cached=p.exists() and p.stat().st_size >= spec.min_bytes,
                path=p,
            )
    return out
