"""Offline tests for the studio-quality sample/SFZ/SF2/IR catalog, defaults, and CLI ergonomics."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import numpy as np
import pytest
import soundfile as sf
from typer.testing import CliRunner

import vibewhl
from vibewhl import (
    IR_REGISTRY,
    SAMPLE_RATE,
    STUDIO_IR_DEFAULTS,
    STUDIO_SFZ_DEFAULTS,
    STUDIO_SOUNDFONT,
    STUDIO_STARTER_PACK,
    NoteEvent,
    Session,
    StudioBundle,
    Timeline,
    configure_genre_console,
    instrument_catalog,
    list_soundbanks,
    soundbank_catalog,
)
from vibewhl.assets import (
    BANK_MANIFEST_FILENAME,
    DEFAULT_SOUNDFONT,
    SFZ_BANK_REGISTRY,
    SOUNDFONT_REGISTRY,
    _download_atomic,
)
from vibewhl.cli import app
from vibewhl.instruments import genres as genres_mod
from vibewhl.instruments.genres import GENRE_PALETTES, ensure_genre_banks

runner = CliRunner()


def test_all_registered_asset_urls_use_https() -> None:
    for registry_name, registry in (
        ("SOUNDFONT_REGISTRY", SOUNDFONT_REGISTRY),
        ("SFZ_BANK_REGISTRY", SFZ_BANK_REGISTRY),
        ("IR_REGISTRY", IR_REGISTRY),
    ):
        for key, spec in registry.items():
            assert spec.url.startswith("https://"), (
                f"{registry_name}[{key!r}] uses non-HTTPS URL: {spec.url}"
            )
            for mirror in spec.mirrors:
                assert mirror.startswith("https://"), (
                    f"{registry_name}[{key!r}] mirror uses non-HTTPS URL: {mirror}"
                )


def test_download_atomic_rejects_plain_http(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="HTTPS"):
        _download_atomic("http://example.com/bank.zip", tmp_path / "bank.zip")
    with pytest.raises(ValueError, match="HTTPS"):
        _download_atomic(
            "https://example.com/bank.zip",
            tmp_path / "bank.zip",
            mirrors=("http://mirror.example.com/bank.zip",),
        )


def test_studio_defaults_and_backward_compatibility() -> None:
    assert DEFAULT_SOUNDFONT == "generaluser-gs"
    assert STUDIO_SOUNDFONT == "musescore-general"
    assert SOUNDFONT_REGISTRY[STUDIO_SOUNDFONT].tier == "studio"
    assert SOUNDFONT_REGISTRY[STUDIO_SOUNDFONT].license == "MIT"
    assert "sgm-v2.01" in SOUNDFONT_REGISTRY
    assert SOUNDFONT_REGISTRY["sgm-v2.01"].tier == "legacy"

    for role, spec in STUDIO_SFZ_DEFAULTS.items():
        assert spec.role == role
        assert spec.bank in SFZ_BANK_REGISTRY
        assert SFZ_BANK_REGISTRY[spec.bank].tier == "studio"
        assert spec.description

    for space, ir_name in STUDIO_IR_DEFAULTS.items():
        assert space
        assert ir_name in IR_REGISTRY
        assert IR_REGISTRY[ir_name].tier == "studio"

    for bank in STUDIO_STARTER_PACK:
        assert bank in SFZ_BANK_REGISTRY
        assert SFZ_BANK_REGISTRY[bank].tier == "studio"


def test_studio_tier_assets_have_complete_metadata() -> None:
    studio_entries = list_soundbanks(tier="studio")
    assert len(studio_entries) >= 20
    for key, info in studio_entries.items():
        assert info["tier"] == "studio", key
        assert info["license"], f"{key} missing license"
        assert info["attribution"], f"{key} missing attribution"
        assert info["description"], f"{key} missing description"
        assert info["category"], f"{key} missing category"
        assert info["audio_format"], f"{key} missing audio_format"
        assert info["sample_rate_hz"] and info["sample_rate_hz"] >= 44100, key
        assert str(info["url"]).startswith("https://"), key

    assert studio_entries["sfz:salamander-piano"]["velocity_layers"] == 16
    assert studio_entries["sfz:salamander-piano"]["sample_rate_hz"] == 48000
    assert studio_entries["sfz:wilkinson-naked-drums"]["round_robins"] == 10


def test_catalog_discovery_exposes_studio_banks_and_roles() -> None:
    inst_cat = instrument_catalog()
    assert "salamander-piano" in inst_cat["SFZInstrument"]["studio_banks"]
    assert "vsco2-ce" in inst_cat["SFZInstrument"]["studio_banks"]
    assert "sm-drums" in inst_cat["SFZInstrument"]["studio_banks"]
    assert inst_cat["SoundFont"]["default_studio_soundfont"] == STUDIO_SOUNDFONT
    assert "musescore-general" in inst_cat["SoundFont"]["studio_presets"]
    assert "grand_piano" in inst_cat["StudioBundle"]["studio_roles"]
    assert "acoustic_drums" in inst_cat["StudioBundle"]["studio_roles"]

    pianos = soundbank_catalog("piano", tier="studio")
    assert "sfz:salamander-piano" in pianos
    assert "sfz:splendid-piano" in pianos
    assert all(v["tier"] == "studio" for v in pianos.values())

    irs = soundbank_catalog(kind="ir")
    assert "ir:openair-usina-symphony" in irs
    assert all(v["kind"] == "ir" for v in irs.values())


def test_studiobundle_load_studio_instrument_offline(tmp_path: Path) -> None:
    cache = tmp_path / "soundbanks"
    bank_dir = cache / "sfz" / "salamander-piano"
    bank_dir.mkdir(parents=True)

    # Create a tiny valid WAV sample + SFZ patch + version-matching manifest
    t = np.arange(SAMPLE_RATE // 8, dtype=np.float32) / SAMPLE_RATE
    tone = (0.35 * np.sin(2.0 * np.pi * 261.63 * t)).astype(np.float32)
    sf.write(bank_dir / "c4.wav", np.stack([tone, tone], axis=1), SAMPLE_RATE)
    (bank_dir / "SalamanderGrandPianoV3.sfz").write_text(
        "<region> sample=c4.wav key=60 lokey=48 hikey=72 pitch_keycenter=60\n",
        encoding="utf-8",
    )
    spec = SFZ_BANK_REGISTRY["salamander-piano"]
    (bank_dir / BANK_MANIFEST_FILENAME).write_text(
        json.dumps({"name": spec.name, "version": spec.version, "sha256": "deadbeef"}),
        encoding="utf-8",
    )

    roles = StudioBundle.studio_roles()
    assert "grand_piano" in roles
    inst = StudioBundle.load_studio_instrument("grand_piano", cache_dir=cache)
    buf = inst.render(
        [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100)],
        timeline=Timeline(bpm=120.0),
        duration_beats=0.5,
    )
    assert buf.num_samples > 0
    assert buf.peak_dbfs() > -30.0

    with pytest.raises(ValueError, match="Unknown studio role"):
        StudioBundle.load_studio_instrument("nonexistent_role", cache_dir=cache)


def test_genre_palettes_reference_valid_studio_banks_and_irs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name, pal in GENRE_PALETTES.items():
        assert pal.ir_name in IR_REGISTRY, f"Genre {name} has invalid IR {pal.ir_name}"
        assert pal.soundfont in SOUNDFONT_REGISTRY
        for bank in pal.sfz_banks:
            assert SFZ_BANK_REGISTRY[bank].tier == "studio", (
                f"Genre {name} references non-studio bank {bank}"
            )

    # Offline-safe default: use_real_ir=False never calls ensure_ir
    called_ir: list[str] = []
    monkeypatch.setattr(
        vibewhl.assets,
        "ensure_ir",
        lambda name, **_kw: called_ir.append(name) or tmp_path / "ir.wav",
    )
    sess = Session(bpm=110.0, bars=1.0)
    configure_genre_console(sess, "orchestral", use_real_ir=False)
    assert called_ir == []

    # ensure_genre_banks(..., include_ir=True) fetches banks + IR via mocked helpers
    fetched_sfz: list[str] = []
    fetched_ir: list[str] = []
    monkeypatch.setattr(
        genres_mod,
        "ensure_sfz_bank",
        lambda name, **_kw: fetched_sfz.append(name) or tmp_path / name,
    )
    monkeypatch.setattr(
        genres_mod,
        "ensure_ir",
        lambda name, **_kw: fetched_ir.append(name) or tmp_path / f"{name}.wav",
    )
    paths = ensure_genre_banks("orchestral", cache_dir=tmp_path, include_ir=True)
    assert fetched_sfz == list(GENRE_PALETTES["orchestral"].sfz_banks)
    assert fetched_ir == ["openair-usina-symphony"]
    assert "ir:openair-usina-symphony" in paths


def test_cli_fetch_assets_only_downloads_requested_asset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vibewhl import cli as cli_mod

    sf2_calls: list[str] = []
    sfz_calls: list[str] = []
    ir_calls: list[str] = []
    studio_calls: list[bool] = []

    def fake_sf2(name: str, **_kw) -> Path:
        sf2_calls.append(name)
        p = tmp_path / f"{name}.sf2"
        p.write_bytes(b"0" * 1024)
        return p

    def fake_sfz(name: str, **_kw) -> Path:
        sfz_calls.append(name)
        d = tmp_path / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "patch.sfz").write_text("<region>\n", encoding="utf-8")
        return d

    def fake_ir(name: str, **_kw) -> Path:
        ir_calls.append(name)
        p = tmp_path / f"{name}.wav"
        p.write_bytes(b"0" * 1024)
        return p

    def fake_studio(**_kw) -> dict[str, Path]:
        studio_calls.append(True)
        return {"salamander-piano": fake_sfz("salamander-piano")}

    monkeypatch.setattr(cli_mod, "ensure_soundfont", fake_sf2)
    monkeypatch.setattr(cli_mod, "ensure_sfz_bank", fake_sfz)
    monkeypatch.setattr(cli_mod, "ensure_ir", fake_ir)
    monkeypatch.setattr(cli_mod, "ensure_studio_pack", fake_studio)

    # 1. --sfz alone must NOT pull DEFAULT_SOUNDFONT
    res = runner.invoke(app, ["fetch-assets", "--sfz", "salamander-piano"])
    assert res.exit_code == 0, res.output
    assert sfz_calls == ["salamander-piano"]
    assert sf2_calls == []
    assert ir_calls == []

    # 2. --ir alone must NOT pull DEFAULT_SOUNDFONT
    sfz_calls.clear()
    res = runner.invoke(app, ["fetch-assets", "--ir", "openair-usina-symphony"])
    assert res.exit_code == 0, res.output
    assert ir_calls == ["openair-usina-symphony"]
    assert sf2_calls == []
    assert sfz_calls == []

    # 3. --studio alone must NOT pull DEFAULT_SOUNDFONT
    ir_calls.clear()
    res = runner.invoke(app, ["fetch-assets", "--studio"])
    assert res.exit_code == 0, res.output
    assert studio_calls == [True]
    assert sf2_calls == []

    # 4. Bare fetch-assets (no flags) falls back to DEFAULT_SOUNDFONT
    res = runner.invoke(app, ["fetch-assets"])
    assert res.exit_code == 0, res.output
    assert sf2_calls == [DEFAULT_SOUNDFONT]


def test_cli_fetch_assets_error_handling_and_discovery(monkeypatch: pytest.MonkeyPatch) -> None:
    from vibewhl import cli as cli_mod

    # Unknown bank -> clean exit 1
    res_bad = runner.invoke(app, ["fetch-assets", "--sfz", "does-not-exist"])
    assert res_bad.exit_code == 1
    assert "Asset fetch failed" in res_bad.output

    # Simulated network failure -> clean exit 1
    def raise_net(_name: str, **_kw) -> Path:
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(cli_mod, "ensure_sfz_bank", raise_net)
    res_net = runner.invoke(app, ["fetch-assets", "--sfz", "salamander-piano"])
    assert res_net.exit_code == 1
    assert "Asset fetch failed" in res_net.output

    # banks --tier studio surfaces studio tier & fidelity specs
    res_banks = runner.invoke(app, ["banks", "--tier", "studio"])
    assert res_banks.exit_code == 0, res_banks.output
    assert "sfz:salamander-piano" in res_banks.output
    assert "[studio" in res_banks.output
    assert "16vel" in res_banks.output
    assert "10xRR" in res_banks.output
    assert "sf2:sgm-v2.01" not in res_banks.output

    # genres surfaces OpenAIR IRs
    res_genres = runner.invoke(app, ["genres"])
    assert res_genres.exit_code == 0, res_genres.output
    assert "openair-usina-symphony" in res_genres.output
