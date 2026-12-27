"""Soundbank asset management with pinned revisions, SHA-256 verification, and XDG data dir support."""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import shutil
import tempfile
import threading
import time
import uuid
import warnings
import zipfile
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlparse

from platformdirs import user_data_dir

from vibewhl.core.errors import (
    DSPExecutionError,
    LookupValidationError,
    OfflineAssetError,
    ParameterValidationError,
    VibewhlDeprecationWarning,
)
from vibewhl.theory._suggestions import format_unknown_name_error

if TYPE_CHECKING:
    import httpx

BANK_MANIFEST_FILENAME = ".vibewhl-bank.json"
MAX_REDIRECTS = 5
_REDIRECT_STATUS_CODES = frozenset({301, 302, 303, 307, 308})
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")

DEFAULT_MAX_WORKERS = 4
DEFAULT_HTTP_MAX_CONNECTIONS = 16
DEFAULT_HTTP_MAX_KEEPALIVE_CONNECTIONS = 8
DEFAULT_USER_AGENT = "vibewhl-assets/1.0 (+https://github.com/apicalshark/vibewhl)"

_ASSET_LOCKS_GUARD = threading.Lock()
_ASSET_LOCKS: dict[Path, threading.Lock] = {}

QualityTier = Literal["studio", "standard", "starter", "legacy"]


def _validate_https_url(url: str) -> str:
    """Validate that an asset download URL uses the HTTPS scheme with a host."""
    parsed = urlparse(url)
    if parsed.scheme.lower() != "https" or not parsed.netloc:
        raise ParameterValidationError(f"Asset URL must use https:// scheme: {url!r}")
    return url


def _validate_sha256(sha256: str | None) -> str:
    """Validate and normalize a required 64-character hexadecimal SHA-256 digest."""
    if not isinstance(sha256, str) or not _SHA256_RE.fullmatch(sha256):
        raise ParameterValidationError(
            f"A valid 64-character hexadecimal SHA-256 digest is required; got {sha256!r}."
        )
    return sha256.lower()


@dataclass(frozen=True)
class ProgressEvent:
    """Progress update emitted during asset download or archive extraction."""

    phase: Literal["download", "extract"]
    asset: str
    completed: int
    total: int | None = None
    done: bool = False


ProgressCallback = Callable[[ProgressEvent], None]


@dataclass(frozen=True)
class AssetSpec:
    """Metadata for a downloadable, version-locked soundbank or IR asset."""

    name: str
    filename: str
    url: str
    license: str
    version: str
    sha256: str
    mirrors: tuple[str, ...] = ()
    min_bytes: int = 1024
    max_bytes: int | None = None
    expected_download_bytes: int | None = None
    expected_unpacked_bytes: int | None = None
    tier: QualityTier = "standard"
    category: str = ""
    description: str = ""
    attribution: str = ""
    velocity_layers: int | None = None
    round_robins: int | None = None
    sample_rate_hz: int | None = None
    bit_depth: int | None = None
    audio_format: str = ""

    def __post_init__(self) -> None:
        _validate_https_url(self.url)
        for mirror in self.mirrors:
            _validate_https_url(mirror)
        _validate_sha256(self.sha256)


@dataclass(frozen=True)
class StudioRoleSpec:
    """Canonical studio instrument role mapped to a curated multi-sample SFZ bank."""

    role: str
    bank: str
    patch_query: str
    description: str
    fallback_gm_program: int | None = None
    fallback_channel: int = 0


@dataclass(frozen=True)
class AssetPlanItem:
    """Offline preflight plan entry for a downloadable soundbank or IR asset."""

    key: str
    name: str
    kind: str
    version: str
    license: str
    url: str
    destination: Path
    cached: bool
    will_download: bool
    cached_bytes: int
    min_bytes: int
    expected_download_bytes: int | None
    expected_unpacked_bytes: int | None
    estimated_download_bytes: int
    estimated_disk_bytes: int
    size_estimate_kind: str
    sha256_pinned: bool

    def to_dict(self) -> dict[str, str | bool | int | None]:
        """Serialize this plan entry into a JSON-compatible dictionary."""
        return {
            "key": self.key,
            "name": self.name,
            "kind": self.kind,
            "version": self.version,
            "license": self.license,
            "url": self.url,
            "destination": str(self.destination),
            "cached": self.cached,
            "will_download": self.will_download,
            "cached_bytes": self.cached_bytes,
            "min_bytes": self.min_bytes,
            "expected_download_bytes": self.expected_download_bytes,
            "expected_unpacked_bytes": self.expected_unpacked_bytes,
            "estimated_download_bytes": self.estimated_download_bytes,
            "estimated_disk_bytes": self.estimated_disk_bytes,
            "size_estimate_kind": self.size_estimate_kind,
            "sha256_pinned": self.sha256_pinned,
        }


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
        sha256="74594e8f4250680adf590507a306655a299935343583256f3b722c48a1bc1cb0",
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
        sha256="86f2dc4b6983257ce7f983e62afedd22ea35e6e53e3f391360d9f125ce1ea088",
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
        version="0.2.0",
        sha256="ee51d2c4b1525e70f19a45909c4fd7a2e26d91d115fa89dbf5a6bc413d8b9bf3",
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
        sha256="add9d7774c2ec42cdd4a4f4e96d67eec6299e0cd07268e9fb00cb2d52bde081e",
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
        sha256="9c92356b50e417e392b764e8ed760a653a1e0275117e83e026c0ddce6f89568f",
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
        sha256="4f64bc2dadf2eb893e7fb824c2982c03962025e1c82ab9e593e2f7269c50a476",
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
        sha256="41119612d311ef8e3b3d0ddef72a9bba4e549baf63ba2b63481a3ff97f66b683",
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
        sha256="40f14a0ebabfabfe0852f3938dd9660c3f3104dcc2c4da945e20f862ac3de5dc",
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
        sha256="d65218770d786535812ddabff7626e300c0159d2e48b0167ffbaaed41216ed32",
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
        sha256="66d8bdf802842df23ee56edb265b8a1e5f8ac2686616b5d0a22eb5e85e5183f1",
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
        sha256="3571f2132189b0ab1f526f18d79b92c2cbc6774bb3dbd910b15f77ef1b5a53fe",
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
        sha256="33770fa740eb306dd8ef2cc863604e45c99dc296b135786a39563683ea8f10fa",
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
        sha256="22de5cb8a5ab7a3d6bb2b6690f17349db237a1c1281ee07acfbf8b2d4b265233",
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
        sha256="73aa5bb965fb893a5098c01ec2f177a5c9bea49e7cb515f58fa47d43daab5dda",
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
        sha256="1674843edd574c1627f214949e0c21e3704005922d6810ed36f278d1e645c1d9",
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
        sha256="b4c4cf44aa930c9693f6a8ff54b49dbfcd3c3ef8a9ead84599c38092cb3be453",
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
        sha256="8475d71fce20555237c7cb46404b769baa7699375d4f6021d8dcff2292356b17",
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
        sha256="d2fe7c2e726ef2f638f5be1973cec336ddc9997dcf1a75a38b15548cce982b29",
        min_bytes=1_000_000,
        category="keys",
        description="FreePats chromatic button accordion (CC0).",
        velocity_layers=2,
        sample_rate_hz=48000,
        bit_depth=24,
        audio_format="WAV",
    ),
    # --- Catalog expanded from https://sfzinstruments.github.io/ (CC & Free FOSS) ---
    "aliexpress-erhu": AssetSpec(
        name="aliexpress-erhu",
        filename="aliexpress-erhu-6615047b2fd0.zip",
        url="https://github.com/sfzinstruments/aliexpress-erhu/archive/6615047b2fd06126877483e97b8bb4af9d00b080.zip",
        license="CC0-1.0 (AliExpress Erhu (Bowed Two-String Fiddle))",
        version="6615047b2fd0",
        sha256="89b038a738e5babde9303331f24b8b923ddb5b5b37905ddd5be7024bc43216fa",
        min_bytes=5_000_000,
        category="strings",
        description="Bowed two-string Chinese erhu fiddle (CC0).",
        velocity_layers=2,
        sample_rate_hz=44100,
        bit_depth=16,
        audio_format="WAV",
    ),
    "body-percussion": AssetSpec(
        name="body-percussion",
        filename="body_percussion-4ac9d8966679.zip",
        url="https://github.com/sfzinstruments/body_percussion/archive/4ac9d8966679c648b62fa10a188179e186b97f24.zip",
        license="CC0-1.0 (Body Percussion Samples)",
        version="4ac9d8966679",
        sha256="5a4a9dbf23c4f499c8a113e1be7f3a4128d8968c9ca279e192a8724ddd200c9f",
        min_bytes=5_000_000,
        category="percussion",
        description="Acoustic claps, snaps, and body percussion hits (CC0).",
        velocity_layers=2,
        round_robins=2,
        sample_rate_hz=44100,
        bit_depth=16,
        audio_format="WAV",
    ),
    "cithara-barbarica": AssetSpec(
        name="cithara-barbarica",
        filename="cithara-barbarica-a47c10dc4a26.zip",
        url="https://github.com/sfzinstruments/cithara-barbarica/archive/a47c10dc4a26538a8a56d31d3436488138292ca2.zip",
        license="CC0-1.0 (Cithara Barbarica (10-String Medieval Lyre))",
        version="a47c10dc4a26",
        sha256="fe2d645befa03c69346a2b18f5e43f23ec20e35736d061e100b39bfdfe193c83",
        min_bytes=5_000_000,
        category="plucked",
        description="10-string medieval plucked lyre (CC0).",
        velocity_layers=2,
        round_robins=2,
        sample_rate_hz=44100,
        bit_depth=16,
        audio_format="WAV",
    ),
    "discord-sfz-gm": AssetSpec(
        name="discord-sfz-gm",
        filename="Discord-SFZ-GM-Bank-7a9c478fe331.zip",
        url="https://github.com/sfzinstruments/Discord-SFZ-GM-Bank/archive/7a9c478fe331f94f246d33332f0adedb25bbbe27.zip",
        license="Open Source (Discord SFZ General MIDI Soundbank (Open Source))",
        version="7a9c478fe331",
        sha256="7f298c8275ab67ec0e2021a5a1c0d50c376a5d011729ac46d3dd46f632d478dd",
        min_bytes=5_000_000,
        category="gm-sfz",
        description="Open-source General MIDI multi-instrument SFZ soundbank.",
        velocity_layers=1,
        sample_rate_hz=44100,
        bit_depth=16,
        audio_format="WAV",
    ),
    "drumgizmo-drskit": AssetSpec(
        name="drumgizmo-drskit",
        filename="DrumGizmo.DRSKit-b01448990a31.zip",
        url="https://github.com/sfzinstruments/DrumGizmo.DRSKit/archive/b01448990a31f722542f1812e56159a97a6a2a82.zip",
        license="CC-BY-4.0 (DrumGizmo DRSKit v1.0 Multi-Mic Drum Kit)",
        version="b01448990a31",
        sha256="43e3b0798c076dd3707e72e6289841a3a10388cf6cda425719065f199975e398",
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
        sha256="98ed34f4d5fbb47c72cd760c458db0528aa71f28d7dd219652a145d5d8ce3259",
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
        sha256="c0797f6a09b0148148542f630ba7024cab4fc1020be8beb502aae3174f4056ae",
        min_bytes=5_000_000,
        category="bass",
        description="D. Smolken acoustic double bass (CC0).",
        velocity_layers=3,
        round_robins=2,
        sample_rate_hz=44100,
        bit_depth=16,
        audio_format="WAV",
    ),
    "ethan-winer-collection": AssetSpec(
        name="ethan-winer-collection",
        filename="EthanWiner.Soundfonts-173e3f897a92.zip",
        url="https://github.com/sfzinstruments/EthanWiner.Soundfonts/archive/173e3f897a922dc9fb9b96ae743f82c9d5ad1e19.zip",
        license="Public Domain (Ethan Winer Small-Size Instruments Collection)",
        version="173e3f897a92",
        sha256="f8b97815bd262e05e9fbd38ae64f2e5916c15f547fd710c349842ae138011879",
        min_bytes=3_793_152,
        category="orchestra",
        description="Compact public-domain orchestral and acoustic instrument collection.",
        velocity_layers=1,
        sample_rate_hz=44100,
        bit_depth=16,
        audio_format="WAV",
    ),
    "flamestudios-banjo": AssetSpec(
        name="flamestudios-banjo",
        filename="FlameStudios.Kay5StringBanjo-a773f1625db5.zip",
        url="https://github.com/sfzinstruments/FlameStudios.Kay5StringBanjo/archive/a773f1625db53a8a4d1bc10098d867561e21fd09.zip",
        license="GPL-3.0-or-later (FlameStudios Kay 5-String Closed-Back Banjo)",
        version="a773f1625db5",
        sha256="53cfecbfe6c28239b6e9baf6c864d9b580c21ca9b6de0cae9cc8aae3983c2d55",
        min_bytes=5_000_000,
        category="plucked",
        description="Kay 5-string closed-back bluegrass banjo (GPL-3.0).",
        velocity_layers=3,
        sample_rate_hz=44100,
        bit_depth=16,
        audio_format="WAV",
    ),
    "ganjo": AssetSpec(
        name="ganjo",
        filename="ganjo-ccff5cd5cd3b.zip",
        url="https://github.com/sfzinstruments/ganjo/archive/ccff5cd5cd3b513873a48994c07724d9d3c39e1c.zip",
        license="CC0-1.0 (itsclipping 6-String Guitar Banjo)",
        version="ccff5cd5cd3b",
        sha256="192f381bd5e19330afc5c203ab5aa348361fb97ee4890f96b62f395ca0fd90be",
        min_bytes=5_000_000,
        category="plucked",
        description="6-string guitar-banjo hybrid (CC0).",
        velocity_layers=2,
        round_robins=2,
        sample_rate_hz=44100,
        bit_depth=16,
        audio_format="WAV",
    ),
    "greg-sullivan-epianos": AssetSpec(
        name="greg-sullivan-epianos",
        filename="GregSullivan.E-Pianos-8c3e581acda3.zip",
        url="https://github.com/sfzinstruments/GregSullivan.E-Pianos/archive/8c3e581acda3594b553948ff0222d4f84a698376.zip",
        license="CC-BY-3.0 (Greg Sullivan Electric Pianos (Yamaha CP80, Hohner Pianet T, Wurlitzer EP200))",
        version="8c3e581acda3",
        sha256="c36a5c9092688b9419d7d3ab330d9b317856c3752c3696bdc7e0b65dd4d79bdf",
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
        sha256="890c9edebe6fbecfa87390e29f9bdba1809022a581ac982c4ec996299edb12c7",
        min_bytes=5_000_000,
        category="orchestra",
        description="Acoustic instruments recorded in Grebbestad church, Sweden.",
        velocity_layers=2,
        sample_rate_hz=44100,
        bit_depth=16,
        audio_format="WAV",
    ),
    "headroom-piano": AssetSpec(
        name="headroom-piano",
        filename="BengtNilsson.HeadroomPiano-2a7df3f72522.zip",
        url="https://github.com/sfzinstruments/BengtNilsson.HeadroomPiano/archive/2a7df3f7252227a3484202c1d61bc1bfe352a971.zip",
        license="CC-BY-4.0 (Bengt Nilsson Headroom Piano (Yamaha C3 Grand Piano))",
        version="2a7df3f72522",
        sha256="13ca4be08891e630ef5df8a19969287070451a361260f4ce921af5fa37de8f22",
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
        sha256="7e9c76474a4fb19611414243489a0b04497a081e9ef7ade716d1b23daf484dec",
        min_bytes=5_000_000,
        category="plucked",
        description="Eastern European plucked Hungarian zither (CC0).",
        velocity_layers=2,
        round_robins=2,
        sample_rate_hz=44100,
        bit_depth=16,
        audio_format="WAV",
    ),
    "ixox-flute": AssetSpec(
        name="ixox-flute",
        filename="Ixox.Flute-0cc54468bb0d.zip",
        url="https://github.com/sfzinstruments/Ixox.Flute/archive/0cc54468bb0d2d9b32921958585caad65ba8df21.zip",
        license="CC-BY-4.0 (Xavier Hosxe Ixox Flute)",
        version="0cc54468bb0d",
        sha256="60a0f8f0514ce0de920853433c05fcb3524bab435d5822c3c95caa0cf0d1da5a",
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
        sha256="ae65eeba3971ef910ac138c0221cef3f86a4de7578eedeb381f05e1050e085f6",
        min_bytes=5_000_000,
        category="mallets",
        description="Chromatic C tenor Caribbean steel drum (Unlicense).",
        velocity_layers=3,
        sample_rate_hz=44100,
        bit_depth=16,
        audio_format="FLAC",
    ),
    "jrhodes3d": AssetSpec(
        name="jrhodes3d",
        filename="jlearman.jRhodes3d-4508215a0ec6.zip",
        url="https://github.com/sfzinstruments/jlearman.jRhodes3d/archive/4508215a0ec6613a2af19d6f4dc7b329e0e7bba0.zip",
        license="CC-BY-NC-4.0 (Jeff Learman 1977 Rhodes Mark I Stage 73 (Unlooped Full-Length))",
        version="4508215a0ec6",
        sha256="0835dc211b53a943b01fadeb18e2f15ee660db82c82e817f35a016537e52ac53",
        min_bytes=5_000_000,
        category="epiano",
        description="1977 Fender Rhodes Mark I Stage 73 full unlooped decays.",
        velocity_layers=5,
        sample_rate_hz=44100,
        bit_depth=16,
        audio_format="FLAC",
    ),
    "karoryfer-272-merry-orks": AssetSpec(
        name="karoryfer-272-merry-orks",
        filename="karoryfer.272-merry-orks-a437e2c02014.zip",
        url="https://github.com/sfzinstruments/karoryfer.272-merry-orks/archive/a437e2c02014e02710a104a6692193eab8672d0a.zip",
        license="CC0-1.0 (Karoryfer 272 Merry Orks (Female Metal Vocals))",
        version="a437e2c02014",
        sha256="d8551750346f1aaacdeccedcd4e2e8f0442697291181cdaf23f59e40633b59ce",
        min_bytes=5_000_000,
        category="vocals",
        description="Expressive female metal vocal phrases and sustains (CC0).",
        velocity_layers=2,
        round_robins=2,
        sample_rate_hz=44100,
        bit_depth=16,
        audio_format="WAV",
    ),
    "karoryfer-bear-sax": AssetSpec(
        name="karoryfer-bear-sax",
        filename="karoryfer.bear-sax-7abb3c652525.zip",
        url="https://github.com/sfzinstruments/karoryfer.bear-sax/archive/7abb3c652525a15dfac80e1b5dfbba9964ee568f.zip",
        license="CC0-1.0 (Karoryfer Bear Sax (1926 Conn Baritone Saxophone))",
        version="7abb3c652525",
        sha256="db588fdc41dfe7fea91ef0b058dc53a0b950d6a4501a932d2769540cd314e6e0",
        min_bytes=5_000_000,
        category="brass",
        description="1926 Conn baritone saxophone (CC0).",
        velocity_layers=3,
        round_robins=2,
        sample_rate_hz=44100,
        bit_depth=24,
        audio_format="FLAC",
    ),
    "karoryfer-big-little-bass": AssetSpec(
        name="karoryfer-big-little-bass",
        filename="karoryfer.big-little-bass-4e92bdf54dcd.zip",
        url="https://github.com/sfzinstruments/karoryfer.big-little-bass/archive/4e92bdf54dcd2d6cfad968cc90542d5461c9b9fc.zip",
        license="CC0-1.0 (Karoryfer Big Little Bass)",
        version="4e92bdf54dcd",
        sha256="d01227750fd6aa8bb89e6a29d3bd6fa720fd09c2af8b4cf2e34fee6564e57474",
        min_bytes=5_000_000,
        category="bass",
        description="Compact acoustic/electric bass with velocity layers (CC0).",
        velocity_layers=3,
        round_robins=2,
        sample_rate_hz=44100,
        bit_depth=24,
        audio_format="FLAC",
    ),
    "karoryfer-big-rusty-drums": AssetSpec(
        name="karoryfer-big-rusty-drums",
        filename="karoryfer.big-rusty-drums-f07ce00df34a.zip",
        url="https://github.com/sfzinstruments/karoryfer.big-rusty-drums/archive/f07ce00df34a46b6b08375be56fe116cf15782bc.zip",
        license="CC0-1.0 (Karoryfer Big Rusty Drums (1980s Polish Oversized Kit))",
        version="f07ce00df34a",
        sha256="e1f9944f43570ffe0c4d1d57750805c605e3df63dc943b622f5d6dc7b35e2781",
        min_bytes=5_000_000,
        category="drums",
        description="1980s Polish oversized acoustic drum kit (CC0).",
        velocity_layers=4,
        round_robins=4,
        sample_rate_hz=44100,
        bit_depth=24,
        audio_format="FLAC",
    ),
    "karoryfer-bigcat-cello": AssetSpec(
        name="karoryfer-bigcat-cello",
        filename="karoryfer-bigcat.cello-6fd75fbfc1db.zip",
        url="https://github.com/sfzinstruments/karoryfer-bigcat.cello/archive/6fd75fbfc1dbb3109bf26220ba1adea46188a18b.zip",
        license="CC0-1.0 (Karoryfer & Bigcat Flexible Solo Cello)",
        version="6fd75fbfc1db",
        sha256="bfa5774cc7c37cfed90060668f50f48ce8baca8f9947979efb43d24d84924bb9",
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
        sha256="6607b1d697a8a19f2f07826ebc6f0435f80a769d76c03f044a64a6b8f34dd562",
        min_bytes=5_000_000,
        category="bass",
        description="Dual 5-string electric basses with velocity layers (CC0).",
        velocity_layers=4,
        round_robins=2,
        sample_rate_hz=44100,
        bit_depth=24,
        audio_format="FLAC",
    ),
    "karoryfer-caveman-cosmonaut": AssetSpec(
        name="karoryfer-caveman-cosmonaut",
        filename="karoryfer.caveman-cosmonaut-9de9bcfcbc6d.zip",
        url="https://github.com/sfzinstruments/karoryfer.caveman-cosmonaut/archive/9de9bcfcbc6d2b20bea5c1116cd07a310febc339.zip",
        license="CC0-1.0 (Karoryfer Caveman Cosmonaut (1983 Polish Unitra B-11 Transistor Organ Synth))",
        version="9de9bcfcbc6d",
        sha256="df90e20f714cd6b70214702a004c8811e04218f5aeb655ce8d5dc8b323d4c78b",
        min_bytes=5_000_000,
        category="synth",
        description="1983 Polish Unitra B-11 transistor organ synth (CC0).",
        velocity_layers=1,
        sample_rate_hz=44100,
        bit_depth=24,
        audio_format="FLAC",
    ),
    "karoryfer-cowsynth": AssetSpec(
        name="karoryfer-cowsynth",
        filename="karoryfer.cowsynth-5a5b5afc2dab.zip",
        url="https://github.com/sfzinstruments/karoryfer.cowsynth/archive/5a5b5afc2dabbe54cf9d75ab64711ce01862b42c.zip",
        license="CC0-1.0 (Karoryfer Cowsynth (Bagpipe-Oscillator Synth))",
        version="5a5b5afc2dab",
        sha256="7406ae9c39cbc0a6d072d6fc8676f910096faec84e1325eda777c936d7e198cb",
        min_bytes=3_516_160,
        category="synth",
        description="Bagpipe-oscillator experimental synthesizer (CC0).",
        velocity_layers=1,
        sample_rate_hz=44100,
        bit_depth=24,
        audio_format="FLAC",
    ),
    "karoryfer-ergo": AssetSpec(
        name="karoryfer-ergo",
        filename="karoryfer.ergo-c3232f03608e.zip",
        url="https://github.com/sfzinstruments/karoryfer.ergo/archive/c3232f03608e07e4e274c8ad9a1a4c32885f75c4.zip",
        license="CC0-1.0 (Karoryfer Ergo Electric Upright Bass)",
        version="c3232f03608e",
        sha256="52553284afec587057516f4301527fef56f73a77668d6faf5617a7efe7baba9a",
        min_bytes=5_000_000,
        category="bass",
        description="Ergo electric upright bass with round-robins (CC0).",
        velocity_layers=3,
        round_robins=2,
        sample_rate_hz=44100,
        bit_depth=24,
        audio_format="FLAC",
    ),
    "karoryfer-fashionbass": AssetSpec(
        name="karoryfer-fashionbass",
        filename="karoryfer.fashionbass-0703973b300a.zip",
        url="https://github.com/sfzinstruments/karoryfer.fashionbass/archive/0703973b300a6bacb837602be9b588ab64732a72.zip",
        license="CC0-1.0 (Karoryfer Fashionbass (Jazz Electric Bass))",
        version="0703973b300a",
        sha256="14aebbf78d7ba5d03c734a6dfddd24167676d39eb7a52ed0ab9ed5a77a426656",
        min_bytes=5_000_000,
        category="bass",
        description="Jazz electric bass with velocity layers and round-robins (CC0).",
        velocity_layers=4,
        round_robins=2,
        sample_rate_hz=44100,
        bit_depth=24,
        audio_format="FLAC",
    ),
    "karoryfer-frankensnare": AssetSpec(
        name="karoryfer-frankensnare",
        filename="karoryfer.frankensnare-9151c2d79fcb.zip",
        url="https://github.com/sfzinstruments/karoryfer.frankensnare/archive/9151c2d79fcbb73c65d63f78918d4ba7abc91a81.zip",
        license="CC0-1.0 (Karoryfer Frankensnare (Snare Drum Collection))",
        version="9151c2d79fcb",
        sha256="b5bf548cebd99689f91a2c543b2ede66e0484a3b982cabd8de9f6f4adf5a77ae",
        min_bytes=5_000_000,
        category="drums",
        description="Multi-snare acoustic snare drum collection (CC0).",
        velocity_layers=4,
        round_robins=4,
        sample_rate_hz=44100,
        bit_depth=24,
        audio_format="FLAC",
    ),
    "karoryfer-gogodze-phu-1": AssetSpec(
        name="karoryfer-gogodze-phu-1",
        filename="karoryfer.gogodze-phu-vol-i-7452f62060cd.zip",
        url="https://github.com/sfzinstruments/karoryfer.gogodze-phu-vol-i/archive/7452f62060cd3a468c78bc361d96a4dfb30879c9.zip",
        license="CC0-1.0 (Karoryfer Gogodze Phu Vol I (Ghanaian Bobobo Drums & Cajon))",
        version="7452f62060cd",
        sha256="58bb3b75fd9d58de18aae2d192e75a5e87cbf555c895f181b9f5010ea2ad5ef0",
        min_bytes=5_000_000,
        category="percussion",
        description="Ghanaian Bobobo drums and cajon percussion (CC0).",
        velocity_layers=4,
        round_robins=4,
        sample_rate_hz=44100,
        bit_depth=24,
        audio_format="FLAC",
    ),
    "karoryfer-gogodze-phu-2": AssetSpec(
        name="karoryfer-gogodze-phu-2",
        filename="karoryfer.gogodze-phu-vol-ii-69a0274cdc39.zip",
        url="https://github.com/sfzinstruments/karoryfer.gogodze-phu-vol-ii/archive/69a0274cdc39c99c3098cde1bc3789690de86d62.zip",
        license="CC0-1.0 (Karoryfer Gogodze Phu Vol II (Variable-Fidelity Drum Kit))",
        version="69a0274cdc39",
        sha256="c90a1711bfcf5651ef0b6855ab59f32ab16e5a4debe89cd63229b306a950a509",
        min_bytes=5_000_000,
        category="drums",
        description="Variable-fidelity acoustic drum kit (CC0).",
        velocity_layers=4,
        round_robins=4,
        sample_rate_hz=44100,
        bit_depth=24,
        audio_format="FLAC",
    ),
    "karoryfer-hat-with-the-phat": AssetSpec(
        name="karoryfer-hat-with-the-phat",
        filename="Karoryfer.TheHatWithThePhat-afa76f2c9c88.zip",
        url="https://github.com/sfzinstruments/Karoryfer.TheHatWithThePhat/archive/afa76f2c9c88e2e27d72a0c2216b1eae3c47b835.zip",
        license="CC0-1.0 (Karoryfer The Hat With The Phat (Giant Ride-Cymbal Hi-Hat))",
        version="afa76f2c9c88",
        sha256="3b30d45fac5e13037dcd57585ffa80f216cb5a1071ce4c8383185f227a7002ee",
        min_bytes=5_000_000,
        category="drums",
        description="Giant ride-cymbal hi-hat multi-sample instrument (CC0).",
        velocity_layers=4,
        round_robins=4,
        sample_rate_hz=44100,
        bit_depth=24,
        audio_format="FLAC",
    ),
    "karoryfer-horse-pulse": AssetSpec(
        name="karoryfer-horse-pulse",
        filename="Karoryfer.HorsePulse-6f4749d54512.zip",
        url="https://github.com/sfzinstruments/Karoryfer.HorsePulse/archive/6f4749d54512d762098ca726a3cbd13444562904.zip",
        license="CC0-1.0 (Karoryfer Horse Pulse (Pizzicato Bass Tagelharpa))",
        version="6f4749d54512",
        sha256="849ab8815cdb3cc7a3f82ca459e08ebb23fcbe4fa9e62af239462ee2a961dade",
        min_bytes=5_000_000,
        category="strings",
        description="Pizzicato bass tagelharpa bowed/plucked strings (CC0).",
        velocity_layers=3,
        round_robins=4,
        sample_rate_hz=44100,
        bit_depth=24,
        audio_format="FLAC",
    ),
    "karoryfer-pastabass": AssetSpec(
        name="karoryfer-pastabass",
        filename="karoryfer.pastabass-90135cd026db.zip",
        url="https://github.com/sfzinstruments/karoryfer.pastabass/archive/90135cd026db5d4fa0fe538240b4203f085f5244.zip",
        license="CC0-1.0 (Karoryfer Pastabass (Squier Bass VI))",
        version="90135cd026db",
        sha256="5b779e3ba1276dfb022bd4dea190555ab818918feb559ae3b131c3ef81a85c1f",
        min_bytes=5_000_000,
        category="bass",
        description="Squier Bass VI baritone electric bass (CC0).",
        velocity_layers=3,
        round_robins=2,
        sample_rate_hz=44100,
        bit_depth=24,
        audio_format="FLAC",
    ),
    "karoryfer-scarypiano": AssetSpec(
        name="karoryfer-scarypiano",
        filename="karoryfer.scarypiano-46305e8cb712.zip",
        url="https://github.com/sfzinstruments/karoryfer.scarypiano/archive/46305e8cb71239bfa861fbe8487dd12b8d8de40c.zip",
        license="CC0-1.0 (Karoryfer Scarypiano (Processed Experimental Piano))",
        version="46305e8cb712",
        sha256="b876c2f4d8bdacbf59a069de5342f88e977bceb53a637dbd1fda0b81c6b4474b",
        min_bytes=5_000_000,
        category="piano",
        description="Processed experimental acoustic piano textures (CC0).",
        velocity_layers=2,
        sample_rate_hz=44100,
        bit_depth=24,
        audio_format="FLAC",
    ),
    "karoryfer-sneakybass": AssetSpec(
        name="karoryfer-sneakybass",
        filename="karoryfer.sneakybass-cc1a67e5c913.zip",
        url="https://github.com/sfzinstruments/karoryfer.sneakybass/archive/cc1a67e5c913678b85eaad1a3b5cb180d3be3e2d.zip",
        license="CC0-1.0 (Karoryfer Sneakybass (Quiet Pizzicato Double Bass))",
        version="cc1a67e5c913",
        sha256="0bf79e489216c977817c0eb904b3073fec5bacd6bb30f1fc7367b4cb7d344f80",
        min_bytes=5_000_000,
        category="bass",
        description="Quiet pizzicato double bass with round-robins (CC0).",
        velocity_layers=3,
        round_robins=4,
        sample_rate_hz=44100,
        bit_depth=24,
        audio_format="FLAC",
    ),
    "karoryfer-squidpipes": AssetSpec(
        name="karoryfer-squidpipes",
        filename="karoryfer.squidpipes-b258528c8f49.zip",
        url="https://github.com/sfzinstruments/karoryfer.squidpipes/archive/b258528c8f49d6389ec2b4ec04a8b10013169dd9.zip",
        license="CC0-1.0 (Karoryfer Squidpipes (Experimental Bagpipes))",
        version="b258528c8f49",
        sha256="2a17b80a6af14f516f6706e704b57591ed463d6659f1aa31999ddbe8103b933e",
        min_bytes=5_000_000,
        category="woodwinds",
        description="Experimental multi-sampled bagpipes (CC0).",
        velocity_layers=2,
        sample_rate_hz=44100,
        bit_depth=24,
        audio_format="FLAC",
    ),
    "karoryfer-string-cyborgs": AssetSpec(
        name="karoryfer-string-cyborgs",
        filename="karoryfer.string-cyborgs-f2238b3e36ae.zip",
        url="https://github.com/sfzinstruments/karoryfer.string-cyborgs/archive/f2238b3e36ae64c6383356221dc89c9c476c7b11.zip",
        license="CC0-1.0 (Karoryfer String Cyborgs (Hybrid Acoustic/Machine Strings))",
        version="f2238b3e36ae",
        sha256="fe09fee9c5793c68ed9a6fbc74ee12a760e0dde301660a69ebc9d7d11cb3b2ce",
        min_bytes=5_000_000,
        category="strings",
        description="Hybrid acoustic/machine string ensemble (CC0).",
        velocity_layers=3,
        round_robins=2,
        sample_rate_hz=44100,
        bit_depth=24,
        audio_format="FLAC",
    ),
    "karoryfer-swagbass": AssetSpec(
        name="karoryfer-swagbass",
        filename="karoryfer.swagbass-9d10fcae71af.zip",
        url="https://github.com/sfzinstruments/karoryfer.swagbass/archive/9d10fcae71af1975988ddecd5af1c95d372c7355.zip",
        license="CC0-1.0 (Karoryfer Swagbass (Electric Bass))",
        version="9d10fcae71af",
        sha256="e09ca246b3328ad6e6e4ffde9824f5ed5c34e40f7d09537f01e43a1f94e26a3f",
        min_bytes=5_000_000,
        category="bass",
        description="Punchy electric bass with velocity layers (CC0).",
        velocity_layers=4,
        round_robins=2,
        sample_rate_hz=44100,
        bit_depth=24,
        audio_format="FLAC",
    ),
    "karoryfer-swirly-drums": AssetSpec(
        name="karoryfer-swirly-drums",
        filename="karoryfer.swirly-drums-c40dafe0011c.zip",
        url="https://github.com/sfzinstruments/karoryfer.swirly-drums/archive/c40dafe0011cb2e54c0c220ff0fa308a11fc60f5.zip",
        license="CC0-1.0 (Karoryfer Swirly Drums (Brushed Punk/Indie Kit))",
        version="c40dafe0011c",
        sha256="63dc956d62bc5fd21f83a340b264b0868fb301221b3e0639712cf39d5816cdce",
        min_bytes=5_000_000,
        category="drums",
        description="Brushed punk/indie acoustic drum kit (CC0).",
        velocity_layers=4,
        round_robins=4,
        sample_rate_hz=44100,
        bit_depth=24,
        audio_format="FLAC",
    ),
    "karoryfer-unruly-drums": AssetSpec(
        name="karoryfer-unruly-drums",
        filename="karoryfer.unruly-drums-9bf75c2a1392.zip",
        url="https://github.com/sfzinstruments/karoryfer.unruly-drums/archive/9bf75c2a1392f190cd1c264645653629f0b3a097.zip",
        license="CC0-1.0 (Karoryfer Unruly Drums (All-Snare Drum Kit))",
        version="9bf75c2a1392",
        sha256="de4b013be7b8913977ade2ff523e2ff9efb00ff199e38125d62ee63fe88402f7",
        min_bytes=5_000_000,
        category="drums",
        description="All-snare experimental acoustic drum kit (CC0).",
        velocity_layers=4,
        round_robins=4,
        sample_rate_hz=44100,
        bit_depth=24,
        audio_format="FLAC",
    ),
    "karoryfer-war-tuba": AssetSpec(
        name="karoryfer-war-tuba",
        filename="karoryfer.war-tuba-5b62dd6ef6b0.zip",
        url="https://github.com/sfzinstruments/karoryfer.war-tuba/archive/5b62dd6ef6b00281bb734769e44a63f5e013018a.zip",
        license="CC0-1.0 (Karoryfer War Tuba (Folk-Punk Tuba))",
        version="5b62dd6ef6b0",
        sha256="811ed58faada591f82559fcb25914d1b4a70c292f3dd116cd4865a14db98e588",
        min_bytes=5_000_000,
        category="brass",
        description="Folk-punk acoustic tuba (CC0).",
        velocity_layers=3,
        round_robins=2,
        sample_rate_hz=44100,
        bit_depth=24,
        audio_format="FLAC",
    ),
    "karoryfer-weresax": AssetSpec(
        name="karoryfer-weresax",
        filename="karoryfer.weresax-a4d756b21d2a.zip",
        url="https://github.com/sfzinstruments/karoryfer.weresax/archive/a4d756b21d2a573aca0d840cce7e71ba5effd4c6.zip",
        license="CC0-1.0 (Karoryfer Weresax (Alto Saxophone))",
        version="a4d756b21d2a",
        sha256="9176013e04c34e3363c1b25e323377c36626a0638f94f5a87e6f53b0579daef1",
        min_bytes=5_000_000,
        category="brass",
        description="Expressive alto saxophone (CC0).",
        velocity_layers=3,
        round_robins=2,
        sample_rate_hz=44100,
        bit_depth=24,
        audio_format="FLAC",
    ),
    "kinwie-dim-cabasa": AssetSpec(
        name="kinwie-dim-cabasa",
        filename="kinwie.dim-cabasa-016457e51a3e.zip",
        url="https://github.com/sfzinstruments/kinwie.dim-cabasa/archive/016457e51a3e6558ab49676789260b54ff52ff1b.zip",
        license="CC-BY-4.0 (kinwie Dim Cabasa (24-bit 48 kHz FLAC))",
        version="016457e51a3e",
        sha256="499bbff879165cac8f562826c5bb8369ce5bbd95f5764bdc71aadb69a03219d5",
        min_bytes=2_690_816,
        category="percussion",
        description="Acoustic cabasa percussion in 24-bit/48 kHz FLAC (CC-BY 4.0).",
        velocity_layers=3,
        round_robins=4,
        sample_rate_hz=48000,
        bit_depth=24,
        audio_format="FLAC",
    ),
    "legato-vocal-tutorial": AssetSpec(
        name="legato-vocal-tutorial",
        filename="legato_vocal_tutorial-fac6461ee4c7.zip",
        url="https://github.com/sfzinstruments/legato_vocal_tutorial/archive/fac6461ee4c7f498b23246eced644616fa58d2ec.zip",
        license="CC0-1.0 (SFZ Legato Vocal Tutorial Samples)",
        version="fac6461ee4c7",
        sha256="87553561fbd969365dd37a0c58b9452fa2ee54dc5a262ba88f8d1c215d770d8a",
        min_bytes=5_000_000,
        category="vocals",
        description="Legato vocal sample set for SFZ synthesis (CC0).",
        velocity_layers=1,
        sample_rate_hz=44100,
        bit_depth=16,
        audio_format="WAV",
    ),
    "mf-tin-whistle": AssetSpec(
        name="mf-tin-whistle",
        filename="mf-tin-whistle2-ogg.zip",
        url="https://www.fiedler-audio.de/cc-sounds/mf-tin-whistle2-ogg.zip",
        license="CC BY-NC-SA 3.0 (Markus Fiedler Tin Whistle in D v2.0)",
        version="2.0",
        sha256="6ebac7d1d77c579167e5a3b1534e6bdceb732cf11f587a33376f7a932fb40c21",
        min_bytes=2_000_000,
        tier="standard",
        category="woodwinds",
        description="Celtic Tin Whistle in D (Ogg Vorbis SFZ).",
        attribution="Markus Fiedler (CC BY-NC-SA 3.0)",
        velocity_layers=2,
        sample_rate_hz=44100,
        bit_depth=16,
        audio_format="OGG",
    ),
    "mslp-vibes": AssetSpec(
        name="mslp-vibes",
        filename="mslp-vibes.zip",
        url="https://www.bandshed.net/sounds/sfz/vibes.zip",
        license="CC-BY-3.0 (Bandshed Records MSLP Vibraphone)",
        version="1.0",
        sha256="01c7da3dc7702bd6712cd00a2f76cfbc0b09f0dd2d3c04b9b5a01baf2d3db4dc",
        min_bytes=2_000_000,
        tier="standard",
        category="mallets",
        description="Multi-sampled studio vibraphone from Bandshed Records MSLP.",
        attribution="Bandshed Records (CC-BY 3.0)",
        velocity_layers=3,
        sample_rate_hz=44100,
        bit_depth=16,
        audio_format="WAV",
    ),
    "mtg-solo-sax": AssetSpec(
        name="mtg-solo-sax",
        filename="MTG.SoloSax-b494d256549b.zip",
        url="https://github.com/sfzinstruments/MTG.SoloSax/archive/b494d256549b3d088fdec176ce82867f8a1f58b2.zip",
        license="CC-BY-4.0 (MTG Solo Saxophones (Soprano, Alto, Tenor, Baritone))",
        version="b494d256549b",
        sha256="ea91b5b7ac3199701155a49a22fc4f221bd7c74865ebdad5f12a917352b6d291",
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
        sha256="da17b6837bb1227dcf629297701686aef99df37169ba2c57ea276750f630428c",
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
        sha256="f8f2b9af50be1db2e94e335d0c08401fbe86c5e9bfd9d764a409968733ed98f0",
        min_bytes=5_000_000,
        category="bass",
        description="Rickenbacker 4001 electric bass (fingered, muted, slap).",
        velocity_layers=3,
        sample_rate_hz=44100,
        bit_depth=16,
        audio_format="WAV",
    ),
    "sams-sonor": AssetSpec(
        name="sams-sonor",
        filename="SamsSonor-ef3e32058924.zip",
        url="https://github.com/sfzinstruments/SamsSonor/archive/ef3e32058924ed1c3335e86d03094d3f310a9104.zip",
        license="CC-BY-SA-4.0 (Sam Greene Sonor Force 3001 Drum Kit)",
        version="ef3e32058924",
        sha256="fcbca4dd398666f2908995218394c3af938817580304316f618dead41eaaff2c",
        min_bytes=5_000_000,
        category="drums",
        description="Sam Greene Sonor Force 3001 acoustic drum kit (CC-BY-SA 4.0).",
        velocity_layers=5,
        round_robins=2,
        sample_rate_hz=44100,
        bit_depth=16,
        audio_format="WAV",
    ),
    "sm-drums": AssetSpec(
        name="sm-drums",
        filename="SMDrums-32cfbff5df7f.zip",
        url="https://github.com/sfzinstruments/SMDrums/archive/32cfbff5df7f33226dfd64d021a58beed8c71ba6.zip",
        license="Public Domain (SM Drums v1.2 — Deeply Sampled Acoustic Drum Kit)",
        version="32cfbff5df7f",
        sha256="ed91580104f2c5b95f31987f48d0549503f075cb05c07946562a88a669848176",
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
        sha256="d7bd399a124ad36f40233a1288c1ec2499567d67ae34745b1c9c107fbe081698",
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
        sha256="a58f73d1c143f77809e45395965895b513890fa2cc7f902172e407862fcc7f11",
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
        sha256="900aeec72be154d22b854165135ede3a7dc1a5952e16eadb18462b4f422fe067",
        min_bytes=5_000_000,
        category="experimental",
        description="Experimental percussion and sound-design samples (CC0).",
        velocity_layers=2,
        sample_rate_hz=44100,
        bit_depth=16,
        audio_format="WAV",
    ),
}

IR_REGISTRY: dict[str, AssetSpec] = {
    "openair-usina-symphony": AssetSpec(
        name="openair-usina-symphony",
        filename="usina_main_s1_p1.wav",
        url="https://webfiles.york.ac.uk/OPENAIR/IRs/usina-del-arte-symphony-hall/stereo/usina_main_s1_p1.wav",
        license="CC-BY 4.0 (University of York OpenAIR — Usina del Arte Symphony Hall)",
        version="openair-v1",
        sha256="c441b6aa44043edf281585f3de86e166ecaf9cfe7ebacb157558ceadd2b3c901",
        min_bytes=100_000,
        tier="studio",
        category="reverb-ir",
        description="Real symphony concert hall stereo impulse response (~1.9s RT60, orchestral and cinematic mixes).",
        attribution="University of York OpenAIR Library (CC-BY 4.0)",
        sample_rate_hz=48000,
        bit_depth=16,
        audio_format="WAV",
    ),
    "openair-york-minster": AssetSpec(
        name="openair-york-minster",
        filename="minster1_000_ortf_48k.wav",
        url="https://webfiles.york.ac.uk/OPENAIR/IRs/york-minster/stereo/minster1_000_ortf_48k.wav",
        license="CC-BY 4.0 (University of York OpenAIR — York Minster Cathedral, ORTF 48 kHz)",
        version="openair-v1",
        sha256="2fbf0285a8d4bb083b32d052d2e0359e1bc59cc426ec93098ad4e322862afb63",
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
        sha256="395dc0ba9003aeaaa52a66f425c5d0316748805ab9fc1af4f9936503f1e22a92",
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
        sha256="be670d833feaf274e601ad026b4f32f126c71fa8eb9b386e855ed9f0035410aa",
        min_bytes=200_000,
        tier="studio",
        category="reverb-ir",
        description="Warm medium stone chapel ORTF stereo impulse response for chamber strings, acoustic guitar, and vocals.",
        attribution="University of York OpenAIR Library (CC-BY 4.0)",
        sample_rate_hz=44100,
        bit_depth=24,
        audio_format="WAV",
    ),
    "openair-terrys-typing-room": AssetSpec(
        name="openair-terrys-typing-room",
        filename="terrys_typing_ortf.wav",
        url="https://webfiles.york.ac.uk/OPENAIR/IRs/terrys-typing-room/stereo/terrys_typing_ortf.wav",
        license="CC-BY 4.0 (University of York OpenAIR — Terry's Typing Room, ORTF 96 kHz)",
        version="openair-v1",
        sha256="7067e9dd04938cd32d56a92c59afc7696a7fdac325ffb44e1c095f5da1031b3e",
        min_bytes=500_000,
        tier="studio",
        category="reverb-ir",
        description="Tight live acoustic room ORTF 96 kHz impulse response for drums, rock, jazz, and studio glue.",
        attribution="University of York OpenAIR Library (CC-BY 4.0)",
        sample_rate_hz=96000,
        bit_depth=24,
        audio_format="WAV",
    ),
    "openair-genesis-drum-room": AssetSpec(
        name="openair-genesis-drum-room",
        filename="genesis_drum_room_snare_ir.wav",
        url="https://webfiles.york.ac.uk/OPENAIR/IRs/genesis-6-studio-live-room-drum-set/b-format/snare_ir.wav",
        license="CC-BY 4.0 (University of York OpenAIR — Genesis 6 Studio Live Room Drum Set)",
        version="openair-v1",
        sha256="c844570f434497c4e31ea47f13fb0409845dd0a4b2d28d0c8ef616c179309bec",
        min_bytes=500_000,
        tier="studio",
        category="reverb-ir",
        description="Studio live drum room impulse response captured in Genesis 6 Studio (tight punchy acoustic kit glue).",
        attribution="University of York OpenAIR Library (CC-BY 4.0)",
        sample_rate_hz=96000,
        bit_depth=24,
        audio_format="WAV",
    ),
    "openair-spokane-chamber": AssetSpec(
        name="openair-spokane-chamber",
        filename="spokane_womans_club_ir.wav",
        url="https://webfiles.york.ac.uk/OPENAIR/IRs/spokane-womans-club/stereo/spokane_womans_club_ir.wav",
        license="CC-BY 4.0 (University of York OpenAIR — Spokane Woman's Club Wood Chamber)",
        version="openair-v1",
        sha256="75414f9e4ca34839f809932f877c82ea46363502ca6e291360afe551fb9e0c90",
        min_bytes=500_000,
        tier="studio",
        category="reverb-ir",
        description="Warm small wood-paneled chamber stereo impulse response ideal for jazz, acoustic folk, and piano.",
        attribution="University of York OpenAIR Library (CC-BY 4.0)",
        sample_rate_hz=44100,
        bit_depth=24,
        audio_format="WAV",
    ),
    "openair-dixon-studio-booth": AssetSpec(
        name="openair-dixon-studio-booth",
        filename="dixon_studio_r1_rir.wav",
        url="https://webfiles.york.ac.uk/OPENAIR/IRs/dixon-studio-theatre-university-york/b-format/r1_rir_bformat.wav",
        license="CC-BY 4.0 (University of York OpenAIR — Dixon Studio Theatre Dry Booth, University of York)",
        version="openair-v1",
        sha256="c8291a400c8c46f470dd2960fcaec09d56ac3c5ec3b9fb91059265200fd967e2",
        min_bytes=500_000,
        tier="studio",
        category="reverb-ir",
        description="Dry, controlled studio vocal booth and close-room impulse response for vocals, hip-hop, and tight pop mixes.",
        attribution="University of York OpenAIR Library (CC-BY 4.0)",
        sample_rate_hz=96000,
        bit_depth=16,
        audio_format="WAV",
    ),
}

PRESET_PACK_REGISTRY: dict[str, AssetSpec] = {
    "aquanode-soundscapes": AssetSpec(
        name="aquanode-soundscapes",
        filename="aquanode-soundscapes-c050fabf402a.zip",
        url="https://github.com/aquanodemusic/aquanode-soundscapes/archive/c050fabf402a60f1e8946b1bdc62bfb8ac2a6e92.zip",
        license="CC0-1.0 Public Domain (Aquanode Soundscapes — 451 Vital presets, 12 DX7 .syx banks, 67 Alpha 3 .fxp presets, 41 MIDI patterns)",
        version="c050fabf402a",
        sha256="24fdf2bfc53dcef4a34d8139c8f09ea0d4e241a9f1065381ae974a0913a70c73",
        min_bytes=50_000_000,
        expected_download_bytes=106_034_825,
        tier="standard",
        category="presets",
        description=(
            "Public-domain Aquanode Soundscapes pack containing 451 .vital presets "
            "(with embedded wavetables), 12 DX7 .syx banks (384 FM patches), "
            "67 LinPlug Alpha 3 .fxp presets, 41 ambient/dub/DnB/psychill MIDI patterns, "
            "and PlugData/Patcher patches."
        ),
        attribution="Aquanode (aquanodemusic, CC0-1.0)",
        audio_format="SYX/VITAL/FXP/MID",
    ),
}

AQUANODE_PRESET_EXTENSIONS: tuple[str, ...] = (".syx", ".vital", ".fxp", ".mid")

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
    "bright_piano": StudioRoleSpec(
        role="bright_piano",
        bank="splendid-piano",
        patch_query="Splendid",
        description="Bright Steinway concert grand piano for pop/rock chords (Public Domain, FLAC).",
        fallback_gm_program=1,
    ),
    "timpani": StudioRoleSpec(
        role="timpani",
        bank="vsco2-ce",
        patch_query="Timpani",
        description="Versilian Studios Chamber Orchestra CE orchestral timpani (CC0).",
        fallback_gm_program=47,
    ),
    "harp": StudioRoleSpec(
        role="harp",
        bank="vsco2-ce",
        patch_query="Harp",
        description="Versilian Studios Chamber Orchestra CE concert harp (CC0).",
        fallback_gm_program=46,
    ),
    "brass_section": StudioRoleSpec(
        role="brass_section",
        bank="vsco2-ce",
        patch_query="Trumpet",
        description="Versilian Studios Chamber Orchestra CE symphonic brass section (CC0).",
        fallback_gm_program=61,
    ),
    "choir": StudioRoleSpec(
        role="choir",
        bank="vsco2-ce",
        patch_query="Choir",
        description="Versilian Studios Chamber Orchestra CE vocal/choir textures (CC0).",
        fallback_gm_program=52,
    ),
    "synth_lead": StudioRoleSpec(
        role="synth_lead",
        bank="jrhodes3c",
        patch_query="jRhodes",
        description="Expressive vintage electric keyboard lead fallback (MIT/Open).",
        fallback_gm_program=80,
    ),
}

STUDIO_IR_DEFAULTS: dict[str, str] = {
    "concert_hall": "openair-usina-symphony",
    "cathedral": "openair-york-minster",
    "ambient_hall": "openair-hamilton-mausoleum",
    "chapel": "openair-st-albans-chapel",
    "studio_room": "openair-terrys-typing-room",
    "drum_room": "openair-genesis-drum-room",
    "chamber": "openair-spokane-chamber",
    "vocal_booth": "openair-dixon-studio-booth",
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
        raise LookupValidationError(
            f"Unknown bundled starter SFZ '{name}'. Available: {valid}"
        )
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
    warnings.warn(
        "get_cache_dir() is deprecated and will be removed in v0.4.0; "
        "use get_assets_dir() instead.",
        VibewhlDeprecationWarning,
        stacklevel=2,
    )
    return get_assets_dir(cache_dir, create=False)


def _sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


_DEFAULT_MAX_DOWNLOAD_BYTES = 2 * 1024 * 1024 * 1024
_ZIP_RATIO_CHECK_MIN_BYTES = 1024 * 1024


def _is_offline(offline: bool | None) -> bool:
    """Return True when offline mode is enabled via argument or VIBEWHL_OFFLINE."""
    if offline is not None:
        return bool(offline)
    raw = os.environ.get("VIBEWHL_OFFLINE", "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _is_retryable_status(status_code: int) -> bool:
    return status_code in (408, 429) or 500 <= status_code < 600


def _retry_delay(
    attempt: int,
    *,
    backoff_base: float,
    backoff_max: float,
    retry_after: str | None = None,
) -> float:
    if backoff_base <= 0.0:
        return 0.0
    if retry_after:
        try:
            parsed = float(retry_after.strip())
            if parsed >= 0.0:
                return min(backoff_max, parsed)
        except ValueError:
            pass
    base = min(backoff_max, backoff_base * (2**attempt))
    return base + random.uniform(0.0, 0.25 * base)


def create_http_client(
    *,
    timeout: float = 120.0,
    max_connections: int = DEFAULT_HTTP_MAX_CONNECTIONS,
    max_keepalive_connections: int = DEFAULT_HTTP_MAX_KEEPALIVE_CONNECTIONS,
) -> httpx.Client:
    """Create a connection-pooled `httpx.Client` with manual HTTPS redirect handling."""
    import httpx

    return httpx.Client(
        follow_redirects=False,
        timeout=timeout,
        limits=httpx.Limits(
            max_connections=max_connections,
            max_keepalive_connections=max_keepalive_connections,
        ),
    )


@contextmanager
def _managed_http_client(
    client: httpx.Client | None = None,
    *,
    timeout: float = 120.0,
    max_connections: int = DEFAULT_HTTP_MAX_CONNECTIONS,
    max_keepalive_connections: int = DEFAULT_HTTP_MAX_KEEPALIVE_CONNECTIONS,
) -> Iterator[httpx.Client]:
    """Yield an explicit `httpx.Client` or manage a connection-pooled default client."""
    if client is not None:
        yield client
        return
    with create_http_client(
        timeout=timeout,
        max_connections=max_connections,
        max_keepalive_connections=max_keepalive_connections,
    ) as managed_client:
        yield managed_client


def _get_path_lock(path: Path) -> threading.Lock:
    """Return a process-wide lock scoped to a canonical target path."""
    key = path.resolve()
    with _ASSET_LOCKS_GUARD:
        lock = _ASSET_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _ASSET_LOCKS[key] = lock
        return lock


def _download_atomic(
    url: str,
    dest: Path,
    *,
    min_bytes: int = 1024,
    max_bytes: int = _DEFAULT_MAX_DOWNLOAD_BYTES,
    sha256: str | None = None,
    mirrors: tuple[str, ...] = (),
    timeout: float = 120.0,
    on_progress: ProgressCallback | None = None,
    asset_name: str | None = None,
    client: httpx.Client | None = None,
    max_retries: int = 3,
    backoff_base: float = 0.5,
    backoff_max: float = 30.0,
) -> tuple[Path, str]:
    import httpx

    candidates = (url, *mirrors)
    for candidate in candidates:
        _validate_https_url(candidate)
    expected_sha256 = _validate_sha256(sha256)

    dest.parent.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None
    label = asset_name or dest.name

    with _managed_http_client(client, timeout=timeout) as active_client:
        for candidate in candidates:
            for attempt in range(max_retries + 1):
                tmp_path: Path | None = None
                try:
                    current_url = candidate
                    for hop in range(MAX_REDIRECTS + 1):
                        _validate_https_url(current_url)
                        with active_client.stream(
                            "GET",
                            current_url,
                            headers={"User-Agent": DEFAULT_USER_AGENT},
                            follow_redirects=False,
                            timeout=timeout,
                        ) as resp:
                            if resp.status_code in _REDIRECT_STATUS_CODES:
                                location = resp.headers.get("location")
                                if not location:
                                    raise DSPExecutionError(
                                        f"Redirect response ({resp.status_code}) from {current_url} missing Location header."
                                    )
                                next_url = str(resp.url.join(location))
                                _validate_https_url(next_url)
                                if hop >= MAX_REDIRECTS:
                                    raise DSPExecutionError(
                                        f"Too many redirects (>{MAX_REDIRECTS}) while downloading {candidate}."
                                    )
                                current_url = next_url
                                continue

                            resp.raise_for_status()
                            total: int | None = None
                            content_length_hdr = resp.headers.get("content-length")
                            if content_length_hdr is not None:
                                try:
                                    content_length = int(content_length_hdr.strip())
                                except ValueError:
                                    content_length = None
                                if content_length is not None:
                                    if content_length > max_bytes:
                                        raise DSPExecutionError(
                                            f"Asset at {candidate} exceeds maximum allowed size "
                                            f"({content_length} bytes > {max_bytes} bytes)."
                                        )
                                    if content_length > 0:
                                        total = content_length
                            if on_progress is not None:
                                on_progress(
                                    ProgressEvent(
                                        phase="download",
                                        asset=label,
                                        completed=0,
                                        total=total,
                                        done=False,
                                    )
                                )
                            hasher = hashlib.sha256()
                            written = 0
                            with tempfile.NamedTemporaryFile(
                                mode="wb",
                                dir=dest.parent,
                                prefix=f".{dest.name}.",
                                suffix=".tmp",
                                delete=False,
                            ) as tmp_fh:
                                tmp_path = Path(tmp_fh.name)
                                for chunk in resp.iter_bytes(chunk_size=65536):
                                    if chunk:
                                        written += len(chunk)
                                        if written > max_bytes:
                                            raise DSPExecutionError(
                                                f"Downloaded asset from {candidate} exceeds maximum allowed size "
                                                f"({written} bytes > {max_bytes} bytes)."
                                            )
                                        tmp_fh.write(chunk)
                                        hasher.update(chunk)
                                        if on_progress is not None:
                                            on_progress(
                                                ProgressEvent(
                                                    phase="download",
                                                    asset=label,
                                                    completed=written,
                                                    total=total,
                                                    done=False,
                                                )
                                            )
                            if written < min_bytes:
                                raise DSPExecutionError(
                                    f"Downloaded asset from {candidate} is too small ({written} bytes < {min_bytes} bytes)."
                                )
                            digest = hasher.hexdigest()
                            if digest != expected_sha256:
                                raise DSPExecutionError(
                                    f"SHA-256 mismatch for {candidate}: expected {expected_sha256}, got {digest}."
                                )
                            tmp_path.replace(dest)
                            tmp_path = None
                            if on_progress is not None:
                                on_progress(
                                    ProgressEvent(
                                        phase="download",
                                        asset=label,
                                        completed=written,
                                        total=total,
                                        done=True,
                                    )
                                )
                            return dest, digest
                except httpx.HTTPStatusError as exc:
                    last_error = exc
                    if (
                        _is_retryable_status(exc.response.status_code)
                        and attempt < max_retries
                    ):
                        delay = _retry_delay(
                            attempt,
                            backoff_base=backoff_base,
                            backoff_max=backoff_max,
                            retry_after=exc.response.headers.get("retry-after"),
                        )
                        if delay > 0.0:
                            time.sleep(delay)
                        continue
                    break
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    last_error = exc
                    if attempt < max_retries:
                        delay = _retry_delay(
                            attempt,
                            backoff_base=backoff_base,
                            backoff_max=backoff_max,
                        )
                        if delay > 0.0:
                            time.sleep(delay)
                        continue
                    break
                except (httpx.HTTPError, OSError, RuntimeError, ValueError) as exc:
                    last_error = exc
                    break
                finally:
                    if tmp_path is not None:
                        tmp_path.unlink(missing_ok=True)

    assert last_error is not None
    raise last_error


def _ensure_dir_tracked(path: Path, root: Path, created_dirs: list[Path]) -> None:
    """Create missing directories up to `path` (within `root`), recording newly created ones."""
    missing: list[Path] = []
    cur = path
    while not cur.exists():
        missing.append(cur)
        if cur == root or cur.parent == cur:
            break
        cur = cur.parent
    for directory in reversed(missing):
        directory.mkdir(exist_ok=True)
        created_dirs.append(directory)


def _extract_zip_safe(
    zip_path: Path,
    dest_dir: Path,
    *,
    max_entries: int = 10_000,
    max_total_bytes: int = 4 * 1024 * 1024 * 1024,
    max_entry_bytes: int = 1 * 1024 * 1024 * 1024,
    max_ratio: float = 100.0,
    on_progress: ProgressCallback | None = None,
    asset_name: str | None = None,
) -> None:
    """Extract a zip archive safely with zip-slip, entry-count, size, and ratio limits."""
    dest_existed = dest_dir.exists()
    dest_dir.mkdir(parents=True, exist_ok=True)
    resolved_root = dest_dir.resolve()
    created_files: list[Path] = []
    created_dirs: list[Path] = [] if dest_existed else [resolved_root]
    label = asset_name or zip_path.name

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            infos = zf.infolist()
            if len(infos) > max_entries:
                raise DSPExecutionError(
                    f"Zip archive '{zip_path.name}' contains too many entries "
                    f"({len(infos)} > {max_entries})."
                )

            declared_total = 0
            resolved_entries: list[tuple[zipfile.ZipInfo, Path]] = []
            for info in infos:
                target = (resolved_root / info.filename).resolve()
                if not target.is_relative_to(resolved_root) or (
                    not info.is_dir() and target == resolved_root
                ):
                    raise DSPExecutionError(
                        f"Unsafe path in zip archive '{zip_path.name}': {info.filename}"
                    )
                if not info.is_dir():
                    if info.file_size > max_entry_bytes:
                        raise DSPExecutionError(
                            f"Zip entry '{info.filename}' in '{zip_path.name}' exceeds "
                            f"maximum entry size ({info.file_size} bytes > {max_entry_bytes} bytes)."
                        )
                    declared_total += info.file_size
                    if declared_total > max_total_bytes:
                        raise DSPExecutionError(
                            f"Zip archive '{zip_path.name}' exceeds maximum total extracted size "
                            f"({declared_total} bytes > {max_total_bytes} bytes)."
                        )
                    if info.file_size >= _ZIP_RATIO_CHECK_MIN_BYTES and (
                        info.compress_size <= 0
                        or (info.file_size / info.compress_size) > max_ratio
                    ):
                        raise DSPExecutionError(
                            f"Zip entry '{info.filename}' in '{zip_path.name}' exceeds "
                            f"maximum compression ratio ({max_ratio:g}:1)."
                        )
                resolved_entries.append((info, target))

            total_entries = len(resolved_entries)
            if on_progress is not None:
                on_progress(
                    ProgressEvent(
                        phase="extract",
                        asset=label,
                        completed=0,
                        total=total_entries,
                        done=False,
                    )
                )

            total_written = 0
            for idx, (info, target) in enumerate(resolved_entries, start=1):
                if info.is_dir():
                    _ensure_dir_tracked(target, resolved_root, created_dirs)
                else:
                    _ensure_dir_tracked(target.parent, resolved_root, created_dirs)
                    entry_written = 0
                    with zf.open(info, "r") as src, target.open("wb") as dst:
                        created_files.append(target)
                        while True:
                            chunk = src.read(65536)
                            if not chunk:
                                break
                            entry_written += len(chunk)
                            total_written += len(chunk)
                            if entry_written > max_entry_bytes:
                                raise DSPExecutionError(
                                    f"Zip entry '{info.filename}' in '{zip_path.name}' exceeds "
                                    f"maximum entry size ({entry_written} bytes > {max_entry_bytes} bytes)."
                                )
                            if total_written > max_total_bytes:
                                raise DSPExecutionError(
                                    f"Zip archive '{zip_path.name}' exceeds maximum total extracted size "
                                    f"({total_written} bytes > {max_total_bytes} bytes)."
                                )
                            if entry_written >= _ZIP_RATIO_CHECK_MIN_BYTES and (
                                info.compress_size <= 0
                                or (entry_written / info.compress_size) > max_ratio
                            ):
                                raise DSPExecutionError(
                                    f"Zip entry '{info.filename}' in '{zip_path.name}' exceeds "
                                    f"maximum compression ratio ({max_ratio:g}:1)."
                                )
                            dst.write(chunk)
                if on_progress is not None:
                    on_progress(
                        ProgressEvent(
                            phase="extract",
                            asset=label,
                            completed=idx,
                            total=total_entries,
                            done=False,
                        )
                    )
            if on_progress is not None:
                on_progress(
                    ProgressEvent(
                        phase="extract",
                        asset=label,
                        completed=total_entries,
                        total=total_entries,
                        done=True,
                    )
                )
    except Exception:
        for file_path in created_files:
            file_path.unlink(missing_ok=True)
        for directory in reversed(created_dirs):
            try:
                directory.rmdir()
            except OSError:
                pass
        raise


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
    if manifest is None:
        return False
    expected_sha256 = _validate_sha256(spec.sha256)
    manifest_sha256 = manifest.get("sha256")
    return (
        manifest.get("version") == spec.version
        and isinstance(manifest_sha256, str)
        and manifest_sha256.lower() == expected_sha256
    )


def ensure_soundfont(
    name: str = DEFAULT_SOUNDFONT,
    *,
    cache_dir: str | Path | None = None,
    force: bool = False,
    on_progress: ProgressCallback | None = None,
    client: httpx.Client | None = None,
    offline: bool | None = None,
) -> Path:
    """Ensure a named General MIDI SoundFont is cached locally and verified."""
    if name not in SOUNDFONT_REGISTRY:
        raise ParameterValidationError(
            format_unknown_name_error("SoundFont", name, SOUNDFONT_REGISTRY)
        )

    spec = SOUNDFONT_REGISTRY[name]
    expected_sha256 = _validate_sha256(spec.sha256)
    offline_mode = _is_offline(offline)
    dest = (
        get_assets_dir(cache_dir, create=not offline_mode)
        / "soundfonts"
        / spec.filename
    )
    with _get_path_lock(dest):
        if (
            not force
            and dest.exists()
            and dest.stat().st_size >= spec.min_bytes
            and _sha256_file(dest) == expected_sha256
        ):
            return dest

        if offline_mode:
            raise OfflineAssetError(
                f"Offline mode is enabled and SoundFont '{name}' is not cached at {dest}. "
                f"Disable VIBEWHL_OFFLINE / --offline to download it."
            )

        download_kwargs = (
            {"max_bytes": spec.max_bytes} if spec.max_bytes is not None else {}
        )
        path, _ = _download_atomic(
            spec.url,
            dest,
            min_bytes=spec.min_bytes,
            sha256=expected_sha256,
            mirrors=spec.mirrors,
            on_progress=on_progress,
            asset_name=name,
            client=client,
            **download_kwargs,
        )
        return path


def ensure_studio_soundfont(
    *,
    cache_dir: str | Path | None = None,
    force: bool = False,
    on_progress: ProgressCallback | None = None,
    client: httpx.Client | None = None,
    offline: bool | None = None,
) -> Path:
    """Ensure the studio-grade MIT SoundFont (`MuseScore_General.sf2`) is cached locally."""
    return ensure_soundfont(
        STUDIO_SOUNDFONT,
        cache_dir=cache_dir,
        force=force,
        on_progress=on_progress,
        client=client,
        offline=offline,
    )


def ensure_studio_pack(
    banks: tuple[str, ...] | list[str] | None = None,
    *,
    cache_dir: str | Path | None = None,
    force: bool = False,
    on_progress: ProgressCallback | None = None,
    client: httpx.Client | None = None,
    offline: bool | None = None,
) -> dict[str, Path]:
    """Download and extract the curated studio-tier multi-sample SFZ pack."""
    selected = tuple(banks) if banks is not None else STUDIO_STARTER_PACK
    with _managed_http_client(client) as active_client:
        return {
            bank: ensure_sfz_bank(
                bank,
                cache_dir=cache_dir,
                force=force,
                on_progress=on_progress,
                client=active_client,
                offline=offline,
            )
            for bank in selected
        }


def ensure_sfz_bank(
    name: str,
    *,
    cache_dir: str | Path | None = None,
    force: bool = False,
    on_progress: ProgressCallback | None = None,
    client: httpx.Client | None = None,
    offline: bool | None = None,
) -> Path:
    """Ensure a curated, version-locked multi-sample SFZ bank is downloaded and extracted locally."""
    if name not in SFZ_BANK_REGISTRY:
        raise ParameterValidationError(
            format_unknown_name_error("SFZ bank", name, SFZ_BANK_REGISTRY)
        )

    spec = SFZ_BANK_REGISTRY[name]
    expected_sha256 = _validate_sha256(spec.sha256)
    offline_mode = _is_offline(offline)
    root = get_assets_dir(cache_dir, create=not offline_mode)
    bank_dir = root / "sfz" / name
    with _get_path_lock(bank_dir):
        if not force and _is_sfz_bank_ready(bank_dir, spec):
            return bank_dir

        download_kwargs = (
            {"max_bytes": spec.max_bytes} if spec.max_bytes is not None else {}
        )
        zip_path = root / "sfz" / spec.filename
        if (
            not force
            and zip_path.exists()
            and zip_path.stat().st_size >= spec.min_bytes
            and _sha256_file(zip_path) == expected_sha256
        ):
            digest = expected_sha256
        else:
            if offline_mode:
                raise OfflineAssetError(
                    f"Offline mode is enabled and SFZ bank '{name}' is not cached at {bank_dir}. "
                    f"Disable VIBEWHL_OFFLINE / --offline to download it."
                )
            _, digest = _download_atomic(
                spec.url,
                zip_path,
                min_bytes=spec.min_bytes,
                sha256=expected_sha256,
                mirrors=spec.mirrors,
                timeout=300.0,
                on_progress=on_progress,
                asset_name=name,
                client=client,
                **download_kwargs,
            )

        if bank_dir.exists():
            shutil.rmtree(bank_dir)
        _extract_zip_safe(zip_path, bank_dir, on_progress=on_progress, asset_name=name)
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
    on_progress: ProgressCallback | None = None,
    client: httpx.Client | None = None,
    offline: bool | None = None,
) -> Path:
    """Ensure a curated on-demand OpenAIR convolution impulse response WAV is cached locally."""
    if name not in IR_REGISTRY:
        raise ParameterValidationError(
            format_unknown_name_error("OpenAIR IR", name, IR_REGISTRY)
        )

    spec = IR_REGISTRY[name]
    expected_sha256 = _validate_sha256(spec.sha256)
    offline_mode = _is_offline(offline)
    dest = get_assets_dir(cache_dir, create=not offline_mode) / "irs" / spec.filename

    def valid_audio(path: Path) -> bool:
        try:
            import soundfile as sf

            info = sf.info(str(path))
            return (
                info.frames > 0 and info.channels in (1, 2, 4) and info.samplerate > 0
            )
        except (OSError, RuntimeError, ValueError):
            return False

    with _get_path_lock(dest):
        if (
            not force
            and dest.exists()
            and dest.stat().st_size >= spec.min_bytes
            and _sha256_file(dest) == expected_sha256
            and valid_audio(dest)
        ):
            return dest
        if offline_mode:
            raise OfflineAssetError(
                f"Offline mode is enabled and OpenAIR IR '{name}' is not cached at {dest}. "
                f"Disable VIBEWHL_OFFLINE / --offline to download it."
            )
        dest.parent.mkdir(parents=True, exist_ok=True)
        candidate = (
            dest.parent / f".{dest.name}.{os.getpid()}.{uuid.uuid4().hex}.candidate"
        )
        download_kwargs = (
            {"max_bytes": spec.max_bytes} if spec.max_bytes is not None else {}
        )
        try:
            _download_atomic(
                spec.url,
                candidate,
                min_bytes=spec.min_bytes,
                sha256=expected_sha256,
                mirrors=spec.mirrors,
                on_progress=on_progress,
                asset_name=name,
                client=client,
                **download_kwargs,
            )
            if not valid_audio(candidate):
                raise DSPExecutionError(
                    f"Downloaded OpenAIR IR '{name}' is not a decodable mono/stereo/true-stereo audio file."
                )
            candidate.replace(dest)
            return dest
        finally:
            candidate.unlink(missing_ok=True)


def is_sfz_bank_cached(
    name: str,
    *,
    cache_dir: str | Path | None = None,
) -> Path | None:
    """Return the cached SFZ bank directory if already ready on disk, else ``None`` (never downloads)."""
    spec = SFZ_BANK_REGISTRY.get(name)
    if spec is None:
        return None
    bank_dir = get_assets_dir(cache_dir, create=False) / "sfz" / name
    return bank_dir if _is_sfz_bank_ready(bank_dir, spec) else None


def is_ir_cached(
    name: str,
    *,
    cache_dir: str | Path | None = None,
) -> Path | None:
    """Return the cached OpenAIR IR path if already valid on disk, else ``None`` (never downloads)."""
    spec = IR_REGISTRY.get(name)
    if spec is None:
        return None
    expected_sha256 = _validate_sha256(spec.sha256)
    dest = get_assets_dir(cache_dir, create=False) / "irs" / spec.filename
    if (
        dest.exists()
        and dest.stat().st_size >= spec.min_bytes
        and _sha256_file(dest) == expected_sha256
    ):
        return dest
    return None


def _is_preset_pack_ready(pack_dir: Path, spec: AssetSpec) -> bool:
    if not pack_dir.is_dir():
        return False
    manifest = _read_bank_manifest(pack_dir)
    if manifest is None:
        return False
    expected_sha256 = _validate_sha256(spec.sha256)
    manifest_sha256 = manifest.get("sha256")
    return (
        manifest.get("version") == spec.version
        and isinstance(manifest_sha256, str)
        and manifest_sha256.lower() == expected_sha256
    )


def ensure_preset_pack(
    name: str,
    *,
    cache_dir: str | Path | None = None,
    force: bool = False,
    on_progress: ProgressCallback | None = None,
    client: httpx.Client | None = None,
    offline: bool | None = None,
) -> Path:
    """Ensure a curated, version-locked preset/MIDI pack is downloaded and extracted locally."""
    if name not in PRESET_PACK_REGISTRY:
        raise ParameterValidationError(
            format_unknown_name_error("preset pack", name, PRESET_PACK_REGISTRY)
        )

    spec = PRESET_PACK_REGISTRY[name]
    expected_sha256 = _validate_sha256(spec.sha256)
    offline_mode = _is_offline(offline)
    root = get_assets_dir(cache_dir, create=not offline_mode)
    pack_dir = root / "preset_packs" / name
    with _get_path_lock(pack_dir):
        if not force and _is_preset_pack_ready(pack_dir, spec):
            return pack_dir

        download_kwargs = (
            {"max_bytes": spec.max_bytes} if spec.max_bytes is not None else {}
        )
        zip_path = root / "preset_packs" / spec.filename
        if (
            not force
            and zip_path.exists()
            and zip_path.stat().st_size >= spec.min_bytes
            and _sha256_file(zip_path) == expected_sha256
        ):
            digest = expected_sha256
        else:
            if offline_mode:
                raise OfflineAssetError(
                    f"Offline mode is enabled and preset pack '{name}' is not cached at {pack_dir}. "
                    f"Disable VIBEWHL_OFFLINE / --offline to download it."
                )
            _, digest = _download_atomic(
                spec.url,
                zip_path,
                min_bytes=spec.min_bytes,
                sha256=expected_sha256,
                mirrors=spec.mirrors,
                timeout=300.0,
                on_progress=on_progress,
                asset_name=name,
                client=client,
                **download_kwargs,
            )

        if pack_dir.exists():
            shutil.rmtree(pack_dir)
        _extract_zip_safe(zip_path, pack_dir, on_progress=on_progress, asset_name=name)
        if zip_path.exists():
            zip_path.unlink()

        manifest = {
            "name": spec.name,
            "version": spec.version,
            "sha256": digest,
            "url": spec.url,
        }
        (pack_dir / BANK_MANIFEST_FILENAME).write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        return pack_dir


def is_preset_pack_cached(
    name: str,
    *,
    cache_dir: str | Path | None = None,
) -> Path | None:
    """Return the cached preset pack directory if already ready on disk, else ``None`` (never downloads)."""
    spec = PRESET_PACK_REGISTRY.get(name)
    if spec is None:
        return None
    pack_dir = get_assets_dir(cache_dir, create=False) / "preset_packs" / name
    return pack_dir if _is_preset_pack_ready(pack_dir, spec) else None


def list_preset_pack_files(
    pack_dir: str | Path,
    *,
    extensions: Sequence[str] = AQUANODE_PRESET_EXTENSIONS,
) -> list[Path]:
    """Return sorted file paths matching ``extensions`` (case-insensitive) inside ``pack_dir``."""
    root = Path(pack_dir)
    if not root.is_dir():
        return []
    wanted = {
        ext.lower() if ext.startswith(".") else f".{ext.lower()}" for ext in extensions
    }
    matches = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in wanted]
    matches.sort(key=lambda p: p.as_posix().lower())
    return matches


def locate_aquanode_soundscapes_files(
    pack_dir: str | Path | None = None,
    *,
    cache_dir: str | Path | None = None,
) -> dict[str, list[Path]]:
    """Locate ``.syx``, ``.vital``, ``.fxp``, and ``.mid`` files in an installed ``aquanode-soundscapes`` pack.

    When ``pack_dir`` is omitted, resolves the cached pack directory from ``get_assets_dir(cache_dir)``.
    Returns a dictionary keyed by ``"syx"``, ``"vital"``, ``"fxp"``, and ``"mid"``.
    """
    if pack_dir is not None:
        root = Path(pack_dir)
    else:
        cached = is_preset_pack_cached("aquanode-soundscapes", cache_dir=cache_dir)
        root = (
            cached
            if cached is not None
            else get_assets_dir(cache_dir, create=False)
            / "preset_packs"
            / "aquanode-soundscapes"
        )
    return {
        "syx": list_preset_pack_files(root, extensions=(".syx",)),
        "vital": list_preset_pack_files(root, extensions=(".vital",)),
        "fxp": list_preset_pack_files(root, extensions=(".fxp",)),
        "mid": list_preset_pack_files(root, extensions=(".mid",)),
    }


def _path_disk_bytes(path: Path) -> int:
    """Return total on-disk bytes for a file or directory without creating paths."""
    try:
        if path.is_file():
            return path.stat().st_size
        if path.is_dir():
            total = 0
            for child in path.rglob("*"):
                try:
                    if child.is_file():
                        total += child.stat().st_size
                except OSError:
                    continue
            return total
    except OSError:
        return 0
    return 0


def _dedupe_preserve_order(names: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for name in names:
        if name not in seen:
            seen.add(name)
            ordered.append(name)
    return ordered


def _build_asset_plan_item(
    *,
    key: str,
    kind: str,
    spec: AssetSpec,
    destination: Path,
    cached: bool,
    cached_bytes: int,
    force: bool,
) -> AssetPlanItem:
    will_download = force or not cached
    if spec.expected_download_bytes is not None:
        download_estimate = spec.expected_download_bytes
        size_estimate_kind = "expected"
    else:
        download_estimate = spec.min_bytes
        size_estimate_kind = "min_bytes_lower_bound"

    if spec.expected_unpacked_bytes is not None:
        disk_estimate = spec.expected_unpacked_bytes
    else:
        disk_estimate = download_estimate

    return AssetPlanItem(
        key=key,
        name=spec.name,
        kind=kind,
        version=spec.version,
        license=spec.license,
        url=spec.url,
        destination=destination,
        cached=cached,
        will_download=will_download,
        cached_bytes=cached_bytes,
        min_bytes=spec.min_bytes,
        expected_download_bytes=spec.expected_download_bytes,
        expected_unpacked_bytes=spec.expected_unpacked_bytes,
        estimated_download_bytes=download_estimate if will_download else 0,
        estimated_disk_bytes=disk_estimate if will_download else 0,
        size_estimate_kind=size_estimate_kind,
        sha256_pinned=spec.sha256 is not None,
    )


def plan_assets(
    *,
    soundfonts: Sequence[str] = (),
    sfz_banks: Sequence[str] = (),
    irs: Sequence[str] = (),
    preset_packs: Sequence[str] = (),
    cache_dir: str | Path | None = None,
    force: bool = False,
) -> list[AssetPlanItem]:
    """Build an offline download plan without making network requests or creating directories."""
    root = get_assets_dir(cache_dir, create=False)
    items: list[AssetPlanItem] = []

    for name in _dedupe_preserve_order(soundfonts):
        if name not in SOUNDFONT_REGISTRY:
            valid = ", ".join(sorted(SOUNDFONT_REGISTRY))
            raise ParameterValidationError(
                f"Unknown SoundFont '{name}'. Available: {valid}"
            )
        spec = SOUNDFONT_REGISTRY[name]
        dest = root / "soundfonts" / spec.filename
        cached_bytes = _path_disk_bytes(dest)
        cached = dest.is_file() and cached_bytes >= spec.min_bytes
        items.append(
            _build_asset_plan_item(
                key=f"sf2:{name}",
                kind="sf2",
                spec=spec,
                destination=dest,
                cached=cached,
                cached_bytes=cached_bytes,
                force=force,
            )
        )

    for name in _dedupe_preserve_order(sfz_banks):
        if name not in SFZ_BANK_REGISTRY:
            valid = ", ".join(sorted(SFZ_BANK_REGISTRY))
            raise ParameterValidationError(
                f"Unknown SFZ bank '{name}'. Available: {valid}"
            )
        spec = SFZ_BANK_REGISTRY[name]
        bank_dir = root / "sfz" / name
        cached = _is_sfz_bank_ready(bank_dir, spec)
        cached_bytes = _path_disk_bytes(bank_dir)
        items.append(
            _build_asset_plan_item(
                key=f"sfz:{name}",
                kind="sfz",
                spec=spec,
                destination=bank_dir,
                cached=cached,
                cached_bytes=cached_bytes,
                force=force,
            )
        )

    for name in _dedupe_preserve_order(irs):
        if name not in IR_REGISTRY:
            valid = ", ".join(sorted(IR_REGISTRY))
            raise ParameterValidationError(
                f"Unknown OpenAIR IR '{name}'. Available: {valid}"
            )
        spec = IR_REGISTRY[name]
        dest = root / "irs" / spec.filename
        cached_bytes = _path_disk_bytes(dest)
        cached = dest.is_file() and cached_bytes >= spec.min_bytes
        items.append(
            _build_asset_plan_item(
                key=f"ir:{name}",
                kind="ir",
                spec=spec,
                destination=dest,
                cached=cached,
                cached_bytes=cached_bytes,
                force=force,
            )
        )

    for name in _dedupe_preserve_order(preset_packs):
        if name not in PRESET_PACK_REGISTRY:
            valid = ", ".join(sorted(PRESET_PACK_REGISTRY))
            raise ParameterValidationError(
                f"Unknown preset pack '{name}'. Available: {valid}"
            )
        spec = PRESET_PACK_REGISTRY[name]
        pack_dir = root / "preset_packs" / name
        cached = _is_preset_pack_ready(pack_dir, spec)
        cached_bytes = _path_disk_bytes(pack_dir)
        items.append(
            _build_asset_plan_item(
                key=f"preset-pack:{name}",
                kind="preset-pack",
                spec=spec,
                destination=pack_dir,
                cached=cached,
                cached_bytes=cached_bytes,
                force=force,
            )
        )

    return items


def summarize_asset_plan(
    items: Sequence[AssetPlanItem],
    *,
    assets_dir: Path,
    dry_run: bool,
    genre: str | None = None,
) -> dict[str, object]:
    """Summarize planned or fetched asset items into a structured JSON payload."""
    download_items = [item for item in items if item.will_download]
    all_expected_dl = all(
        item.expected_download_bytes is not None for item in download_items
    )
    all_expected_unpacked = all(
        item.expected_unpacked_bytes is not None for item in download_items
    )
    payload: dict[str, object] = {
        "dry_run": dry_run,
        "assets_dir": str(assets_dir),
        "item_count": len(items),
        "download_count": len(download_items),
        "cached_count": sum(1 for item in items if item.cached),
        "total_cached_bytes": sum(item.cached_bytes for item in items),
        "total_min_bytes": sum(item.min_bytes for item in download_items),
        "total_expected_download_bytes": (
            sum(item.expected_download_bytes or 0 for item in download_items)
            if all_expected_dl
            else None
        ),
        "total_expected_unpacked_bytes": (
            sum(item.expected_unpacked_bytes or 0 for item in download_items)
            if all_expected_unpacked
            else None
        ),
        "total_estimated_download_bytes": sum(
            item.estimated_download_bytes for item in items
        ),
        "total_estimated_disk_bytes": sum(item.estimated_disk_bytes for item in items),
        "has_lower_bound_estimates": any(
            item.size_estimate_kind == "min_bytes_lower_bound"
            for item in download_items
        ),
        "items": [item.to_dict() for item in items],
    }
    if genre is not None:
        payload["genre"] = genre
    return payload


def _spec_metadata(
    spec: AssetSpec,
    *,
    kind: str,
    cached: bool,
    path: Path,
    cached_bytes: int,
) -> dict[str, Any]:
    return {
        "kind": kind,
        "version": spec.version,
        "cached": cached,
        "license": spec.license,
        "path": str(path),
        "min_bytes": spec.min_bytes,
        "expected_download_bytes": spec.expected_download_bytes,
        "expected_unpacked_bytes": spec.expected_unpacked_bytes,
        "cached_bytes": cached_bytes,
        "sha256_pinned": spec.sha256 is not None,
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
    kind: Literal["sfz", "sf2", "ir", "preset-pack"] | None = None,
) -> dict[str, dict[str, Any]]:
    """Return status and fidelity metadata for bundled starter SFZ patches and registered SF2/SFZ/IR/preset-pack assets."""
    root = get_assets_dir(cache_dir, create=False)
    out: dict[str, dict[str, Any]] = {}
    if kind in (None, "sfz") and tier in (None, "starter"):
        for name, path in list_starter_sfz().items():
            out[f"starter-sfz:{name}"] = {
                "kind": "sfz",
                "version": "bundled",
                "cached": True,
                "license": "GPLv2 (Bundled offline starter SFZ wrapping bundled samples)",
                "path": str(path),
                "min_bytes": 0,
                "expected_download_bytes": None,
                "expected_unpacked_bytes": None,
                "cached_bytes": _path_disk_bytes(path),
                "sha256_pinned": False,
                "tier": "starter",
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
            cached_bytes = _path_disk_bytes(p)
            out[f"sf2:{k}"] = _spec_metadata(
                spec,
                kind="sf2",
                cached=p.exists() and cached_bytes >= spec.min_bytes,
                path=p,
                cached_bytes=cached_bytes,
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
                cached_bytes=_path_disk_bytes(d),
            )
    if kind in (None, "ir"):
        for k, spec in IR_REGISTRY.items():
            if tier is not None and spec.tier != tier:
                continue
            p = root / "irs" / spec.filename
            cached_bytes = _path_disk_bytes(p)
            out[f"ir:{k}"] = _spec_metadata(
                spec,
                kind="ir",
                cached=p.exists() and cached_bytes >= spec.min_bytes,
                path=p,
                cached_bytes=cached_bytes,
            )
    if kind in (None, "preset-pack"):
        for k, spec in PRESET_PACK_REGISTRY.items():
            if tier is not None and spec.tier != tier:
                continue
            d = root / "preset_packs" / k
            out[f"preset-pack:{k}"] = _spec_metadata(
                spec,
                kind="preset-pack",
                cached=_is_preset_pack_ready(d, spec),
                path=d,
                cached_bytes=_path_disk_bytes(d),
            )
    return out
