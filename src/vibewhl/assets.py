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

import httpx
from platformdirs import user_data_dir

BANK_MANIFEST_FILENAME = ".vibewhl-bank.json"


@dataclass(frozen=True)
class AssetSpec:
    """Metadata for a downloadable, version-locked soundbank asset."""

    name: str
    filename: str
    url: str
    license: str
    version: str
    sha256: str | None = None
    mirrors: tuple[str, ...] = ()
    min_bytes: int = 1024


SOUNDFONT_REGISTRY: dict[str, AssetSpec] = {
    "generaluser-gs": AssetSpec(
        name="generaluser-gs",
        filename="GeneralUser-GS.sf2",
        url="https://raw.githubusercontent.com/mrbumpy409/GeneralUser-GS/684543d5e5efaef08d02be50dcda8d552478fa60/GeneralUser-GS.sf2",
        license="GeneralUser GS License v2.0 (permissive)",
        version="684543d5e5ef",
        sha256="9575028c7a1f589f5770fccc8cff2734566af40cd26ed836944e9a5152688cfe",
        min_bytes=20_000_000,
    ),
    "fluidr3-gm": AssetSpec(
        name="fluidr3-gm",
        filename="FluidR3_GM.sf2",
        url="https://github.com/pianobooster/fluid-soundfont/releases/download/v3.1/FluidR3_GM.sf2",
        license="MIT",
        version="v3.1",
        min_bytes=100_000_000,
    ),
    "sgm-v2.01": AssetSpec(
        name="sgm-v2.01",
        filename="SGM-V2.01.sf2",
        url="https://archive.org/download/SGM-V2.01/SGM-V2.01.sf2",
        license="SGM-V2.01 Freeware SoundFont",
        version="2.01",
        min_bytes=200_000_000,
    ),
    "musescore-general": AssetSpec(
        name="musescore-general",
        filename="MuseScore_General.sf2",
        url="https://ftp.osuosl.org/pub/musescore/soundfont/MuseScore_General/MuseScore_General.sf2",
        license="MIT",
        version="latest",
        min_bytes=150_000_000,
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
    ),
    "vsco2-ce": AssetSpec(
        name="vsco2-ce",
        filename="VSCO-2-CE-440300901dfe.zip",
        url="https://github.com/sgossner/VSCO-2-CE/archive/440300901dfe9275fd84e0b7763af1f8443ae62e.zip",
        license="CC0 1.0 Public Domain (Versilian Studios Chamber Orchestra CE)",
        version="440300901dfe",
        min_bytes=10_000_000,
    ),
    "salamander-piano": AssetSpec(
        name="salamander-piano",
        filename="SalamanderGrandPiano-3382bf9496bb.zip",
        url="https://github.com/sfzinstruments/SalamanderGrandPiano/archive/3382bf9496bba2486f5ab0de55a264d1dfc38404.zip",
        license="CC-BY 3.0 (Yamaha C5 Concert Grand Piano, 16 velocity layers FLAC)",
        version="3382bf9496bb",
        min_bytes=10_000_000,
    ),
    "splendid-piano": AssetSpec(
        name="splendid-piano",
        filename="SplendidGrandPiano-1c595d827b7f.zip",
        url="https://github.com/sfzinstruments/SplendidGrandPiano/archive/1c595d827b7fd7f0be3134aaed0f90b3662a09cf.zip",
        license="Public Domain (Steinway Concert Grand Piano, multi-velocity FLAC)",
        version="1c595d827b7f",
        min_bytes=10_000_000,
    ),
    "virtuosity-drums": AssetSpec(
        name="virtuosity-drums",
        filename="virtuosity_drums-9f04cf9a7345.zip",
        url="https://github.com/sfzinstruments/virtuosity_drums/archive/9f04cf9a734527edfbb0a4eee1f674e45bbf71bc.zip",
        license="CC0 1.0 Public Domain (Versilian + Karoryfer Acoustic Studio Drum Kit)",
        version="9f04cf9a7345",
        min_bytes=5_000_000,
    ),
    "karoryfer-meatbass": AssetSpec(
        name="karoryfer-meatbass",
        filename="karoryfer.meatbass-ac9e859564bd.zip",
        url="https://github.com/sfzinstruments/karoryfer.meatbass/archive/ac9e859564bda286ab5ec672d00ff1aa2fef2895.zip",
        license="CC0 1.0 Public Domain (Karoryfer Acoustic Upright Double Bass)",
        version="ac9e859564bd",
        min_bytes=5_000_000,
    ),
    "karoryfer-emilyguitar": AssetSpec(
        name="karoryfer-emilyguitar",
        filename="karoryfer.emilyguitar-b4920dc662fd.zip",
        url="https://github.com/sfzinstruments/karoryfer.emilyguitar/archive/b4920dc662fd9cad6dcaccdeecffdd91c8725d8c.zip",
        license="CC0 1.0 Public Domain (Karoryfer Acoustic/Electric Guitar)",
        version="b4920dc662fd",
        min_bytes=5_000_000,
    ),
    "karoryfer-growlybass": AssetSpec(
        name="karoryfer-growlybass",
        filename="karoryfer.growlybass-4f483268fc66.zip",
        url="https://github.com/sfzinstruments/karoryfer.growlybass/archive/4f483268fc66b5a6d5781d421c0d11b8d08d3fc6.zip",
        license="CC0 1.0 Public Domain (Karoryfer Squier Jazz Electric Bass)",
        version="4f483268fc66",
        min_bytes=5_000_000,
    ),
    "karoryfer-shinyguitar": AssetSpec(
        name="karoryfer-shinyguitar",
        filename="karoryfer.shinyguitar-57243cca8527.zip",
        url="https://github.com/sfzinstruments/karoryfer.shinyguitar/archive/57243cca85277dbcc120ce17c6178032f93c80f3.zip",
        license="CC0 1.0 Public Domain (Karoryfer Hollowbody Jazz Archtop Guitar)",
        version="57243cca8527",
        min_bytes=5_000_000,
    ),
    "karoryfer-black-green-guitars": AssetSpec(
        name="karoryfer-black-green-guitars",
        filename="karoryfer.black-and-green-guitars-b3b3249d37dc.zip",
        url="https://github.com/sfzinstruments/karoryfer.black-and-green-guitars/archive/b3b3249d37dc977a1a297bd2dc053e6d9b6b805c.zip",
        license="CC0 1.0 Public Domain (Karoryfer Electric Guitars — Rock/Indie)",
        version="b3b3249d37dc",
        min_bytes=5_000_000,
    ),
    "jrhodes3c": AssetSpec(
        name="jrhodes3c",
        filename="jlearman.jRhodes3c-a61459a0cbf9.zip",
        url="https://github.com/sfzinstruments/jlearman.jRhodes3c/archive/a61459a0cbf9c8f20d269b68693c656ff352de78.zip",
        license="MIT/Open (1977 Fender Rhodes Mark I Stage 73 Electric Piano)",
        version="a61459a0cbf9",
        min_bytes=2_000_000,
    ),
    "freepats-spanish-guitar": AssetSpec(
        name="freepats-spanish-guitar",
        filename="spanish-classical-guitar-6f4eb1b092ac.zip",
        url="https://github.com/freepats/spanish-classical-guitar/archive/6f4eb1b092acc88f5448cea1a0001bd07b971af8.zip",
        license="CC-BY 3.0 (FreePats Nylon-String Classical Acoustic Guitar)",
        version="6f4eb1b092ac",
        min_bytes=2_000_000,
    ),
    "freepats-clean-guitar": AssetSpec(
        name="freepats-clean-guitar",
        filename="electric-guitar-FSBS-clean-192cf0d9bf2c.zip",
        url="https://github.com/freepats/electric-guitar-FSBS-clean/archive/192cf0d9bf2c4ba6ead8e3524ba3f78818e4fe91.zip",
        license="CC0 1.0 Public Domain (FreePats Clean Electric Guitar)",
        version="192cf0d9bf2c",
        min_bytes=2_000_000,
    ),
    "freepats-synth-perc": AssetSpec(
        name="freepats-synth-perc",
        filename="synthesizer-percussion-39bbabce8e0e.zip",
        url="https://github.com/freepats/synthesizer-percussion/archive/39bbabce8e0e10aa259d5d94fca329f668733185.zip",
        license="CC0 1.0 Public Domain (FreePats Vintage Analog Synth Percussion)",
        version="39bbabce8e0e",
        min_bytes=500_000,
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
    ),
    "openair-york-minster": AssetSpec(
        name="openair-york-minster",
        filename="minster1_000_ortf_48k.wav",
        url="https://webfiles.york.ac.uk/OPENAIR/IRs/york-minster/stereo/minster1_000_ortf_48k.wav",
        license="CC-BY 4.0 (University of York OpenAIR — York Minster Cathedral, ORTF 48 kHz)",
        version="openair-v1",
        min_bytes=500_000,
    ),
    "openair-hamilton-mausoleum": AssetSpec(
        name="openair-hamilton-mausoleum",
        filename="hm2_000_ortf_48k.wav",
        url="https://webfiles.york.ac.uk/OPENAIR/IRs/hamilton-mausoleum/stereo/hm2_000_ortf_48k.wav",
        license="CC-BY 4.0 (University of York OpenAIR — Hamilton Mausoleum, ORTF 48 kHz)",
        version="openair-v1",
        min_bytes=500_000,
    ),
    "openair-st-albans-chapel": AssetSpec(
        name="openair-st-albans-chapel",
        filename="stalbans_a_ortf.wav",
        url="https://webfiles.york.ac.uk/OPENAIR/IRs/lady-chapel-st-albans-cathedral/stereo/stalbans_a_ortf.wav",
        license="CC-BY 4.0 (University of York OpenAIR — Lady Chapel, St Albans Cathedral, ORTF)",
        version="openair-v1",
        min_bytes=200_000,
    ),
    "openair-terrys-typing-room": AssetSpec(
        name="openair-terrys-typing-room",
        filename="terrys_typing_ortf.wav",
        url="https://webfiles.york.ac.uk/OPENAIR/IRs/terrys-typing-room/stereo/terrys_typing_ortf.wav",
        license="CC-BY 4.0 (University of York OpenAIR — Terry's Typing Room, ORTF 48 kHz)",
        version="openair-v1",
        min_bytes=500_000,
    ),
}

DEFAULT_SOUNDFONT = "generaluser-gs"
STUDIO_SOUNDFONT = "sgm-v2.01"
BUNDLED_SFZ_DIR: Path = Path(__file__).resolve().parent / "data" / "sfz"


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
    """Ensure the high-resolution studio SoundFont (`SGM-V2.01.sf2`) is cached locally."""
    return ensure_soundfont(STUDIO_SOUNDFONT, cache_dir=cache_dir, force=force)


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


def list_soundbanks(cache_dir: str | Path | None = None) -> dict[str, dict[str, str | bool]]:
    """Return status of bundled starter SFZ patches and registered downloadable SF2/SFZ banks."""
    root = get_assets_dir(cache_dir, create=False)
    out: dict[str, dict[str, str | bool]] = {}
    for name, path in list_starter_sfz().items():
        out[f"starter-sfz:{name}"] = {
            "kind": "sfz",
            "version": "bundled",
            "cached": True,
            "license": "GPLv2 (Bundled offline starter SFZ wrapping bundled samples)",
            "path": str(path),
        }
    for k, spec in SOUNDFONT_REGISTRY.items():
        p = root / "soundfonts" / spec.filename
        out[f"sf2:{k}"] = {
            "kind": "sf2",
            "version": spec.version,
            "cached": p.exists() and p.stat().st_size >= spec.min_bytes,
            "license": spec.license,
            "path": str(p),
        }
    for k, spec in SFZ_BANK_REGISTRY.items():
        d = root / "sfz" / k
        out[f"sfz:{k}"] = {
            "kind": "sfz",
            "version": spec.version,
            "cached": _is_sfz_bank_ready(d, spec),
            "license": spec.license,
            "path": str(d),
        }
    for k, spec in IR_REGISTRY.items():
        p = root / "irs" / spec.filename
        out[f"ir:{k}"] = {
            "kind": "ir",
            "version": spec.version,
            "cached": p.exists() and p.stat().st_size >= spec.min_bytes,
            "license": spec.license,
            "path": str(p),
        }
    return out
