"""Offline tests for the studio-quality sample/SFZ/SF2/IR catalog, defaults, and CLI ergonomics."""

from __future__ import annotations

import contextlib
import hashlib
import json
import re
from pathlib import Path

import httpx
import numpy as np
import pytest
import soundfile as sf
from typer.testing import CliRunner

from vibewhl import SAMPLE_RATE, AudioBuffer, NoteEvent, Session, StudioBundle, Timeline
from vibewhl.assembly.catalog import instrument_catalog, soundbank_catalog
from vibewhl.assets import (
    BANK_MANIFEST_FILENAME,
    DEFAULT_SOUNDFONT,
    IR_REGISTRY,
    SFZ_BANK_REGISTRY,
    SOUNDFONT_REGISTRY,
    STUDIO_IR_DEFAULTS,
    STUDIO_SFZ_DEFAULTS,
    STUDIO_SOUNDFONT,
    STUDIO_STARTER_PACK,
    _download_atomic,
    list_soundbanks,
)
from vibewhl.cli import app
from vibewhl.instruments import configure_genre_console
from vibewhl.instruments import genres as genres_mod
from vibewhl.instruments import studio as studio_mod
from vibewhl.instruments.genres import GENRE_PALETTES, ensure_genre_banks

runner = CliRunner()
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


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
    with pytest.raises(ValueError, match="https://"):
        _download_atomic(
            "http://example.com/bank.zip", tmp_path / "bank.zip", sha256="0" * 64
        )
    with pytest.raises(ValueError, match="https://"):
        _download_atomic(
            "https://example.com/bank.zip",
            tmp_path / "bank.zip",
            mirrors=("http://mirror.example.com/bank.zip",),
            sha256="0" * 64,
        )


def test_download_atomic_rejects_sha256_mismatch_before_moving_part(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"x" * 2048

    class _FakeResp:
        def __init__(self) -> None:
            self.status_code = 200
            self.headers: dict[str, str] = {}

        def raise_for_status(self) -> None:
            return None

        def iter_bytes(self, chunk_size: int = 65536):
            yield payload

    @contextlib.contextmanager
    def _fake_stream(self, _method: str, _url: str, **_kw):
        yield _FakeResp()

    monkeypatch.setattr(httpx.Client, "stream", _fake_stream)

    dest = tmp_path / "verified.sf2"
    bad_hash = "0" * 64
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        _download_atomic(
            "https://example.com/verified.sf2", dest, min_bytes=1024, sha256=bad_hash
        )
    assert not dest.exists()
    assert not dest.with_suffix(".sf2.part").exists()

    good_hash = hashlib.sha256(payload).hexdigest()
    path, digest = _download_atomic(
        "https://example.com/verified.sf2", dest, min_bytes=1024, sha256=good_hash
    )
    assert path == dest
    assert dest.exists()
    assert digest == good_hash


def test_studio_defaults_and_backward_compatibility() -> None:
    assert DEFAULT_SOUNDFONT == "generaluser-gs"
    assert STUDIO_SOUNDFONT == "musescore-general"
    ms_spec = SOUNDFONT_REGISTRY[STUDIO_SOUNDFONT]
    assert ms_spec.tier == "studio"
    assert ms_spec.license == "MIT"
    assert ms_spec.version and ms_spec.version != "latest"
    assert ms_spec.sha256 and len(ms_spec.sha256) == 64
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

    # Studio-scale spaces: drum room, small chamber, and vocal booth
    assert "openair-genesis-drum-room" in IR_REGISTRY
    assert "openair-spokane-chamber" in IR_REGISTRY
    assert "openair-dixon-studio-booth" in IR_REGISTRY
    assert len(IR_REGISTRY) >= 8
    for ir_key, ir_spec in IR_REGISTRY.items():
        assert ir_spec.sha256 and len(ir_spec.sha256) == 64, f"{ir_key} missing SHA-256"

    for bank in STUDIO_STARTER_PACK:
        assert bank in SFZ_BANK_REGISTRY
        assert SFZ_BANK_REGISTRY[bank].tier == "studio"
        assert (
            SFZ_BANK_REGISTRY[bank].sha256 and len(SFZ_BANK_REGISTRY[bank].sha256) == 64
        )


def test_all_registries_have_complete_fidelity_metadata_and_starter_tier() -> None:
    for registry_name, registry in (
        ("SOUNDFONT_REGISTRY", SOUNDFONT_REGISTRY),
        ("SFZ_BANK_REGISTRY", SFZ_BANK_REGISTRY),
        ("IR_REGISTRY", IR_REGISTRY),
    ):
        for key, spec in registry.items():
            assert spec.tier in ("studio", "standard", "legacy"), (
                f"{registry_name}[{key}]"
            )
            assert spec.category, f"{registry_name}[{key}] missing category"
            assert spec.description, f"{registry_name}[{key}] missing description"
            assert spec.sample_rate_hz and spec.sample_rate_hz >= 44100, (
                f"{registry_name}[{key}]"
            )
            assert spec.bit_depth and spec.bit_depth >= 16, f"{registry_name}[{key}]"
            assert spec.audio_format, f"{registry_name}[{key}] missing audio_format"

    starter_entries = list_soundbanks(tier="starter")
    assert len(starter_entries) >= 20
    for key, info in starter_entries.items():
        assert key.startswith("starter-sfz:")
        assert info["tier"] == "starter"
        assert info["cached"] is True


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
        json.dumps(
            {
                "name": spec.name,
                "version": spec.version,
                "sha256": spec.sha256 or "deadbeef",
            }
        ),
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


def _write_fake_sfz_bank(cache: Path, bank_name: str, patch_filename: str) -> None:
    bank_dir = cache / "sfz" / bank_name
    bank_dir.mkdir(parents=True, exist_ok=True)
    t = np.arange(SAMPLE_RATE // 8, dtype=np.float32) / SAMPLE_RATE
    tone = (0.35 * np.sin(2.0 * np.pi * 261.63 * t)).astype(np.float32)
    sf.write(bank_dir / "tone.wav", np.stack([tone, tone], axis=1), SAMPLE_RATE)
    (bank_dir / patch_filename).write_text(
        "<region> sample=tone.wav lokey=0 hikey=127 pitch_keycenter=60\n",
        encoding="utf-8",
    )
    spec = SFZ_BANK_REGISTRY[bank_name]
    (bank_dir / BANK_MANIFEST_FILENAME).write_text(
        json.dumps(
            {"name": spec.name, "version": spec.version, "sha256": spec.sha256 or "ok"}
        ),
        encoding="utf-8",
    )


def test_studiobundle_all_14_methods_route_to_sfz_when_cached_and_fallback_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sf2_calls: list[tuple[int, int]] = []

    class _FakeSoundFont:
        def __init__(self, _path: Path) -> None:
            self.path = _path

        def render(self, _notes, *, programs=None, **_kw) -> AudioBuffer:
            prog = next(iter((programs or {0: 0}).values()))
            ch = next(iter((programs or {0: 0}).keys()))
            sf2_calls.append((ch, prog))
            data = np.full((2, SAMPLE_RATE // 8), 0.1, dtype=np.float32)
            return AudioBuffer(data)

    dummy_sf2 = tmp_path / "MuseScore_General.sf2"
    dummy_sf2.write_bytes(b"SF2")

    ensured_sf2: list[str] = []
    monkeypatch.setattr(studio_mod, "SoundFont", _FakeSoundFont)
    monkeypatch.setattr(
        studio_mod,
        "ensure_soundfont",
        lambda name, **_kw: ensured_sf2.append(name) or dummy_sf2,
    )
    monkeypatch.setattr(
        studio_mod,
        "ensure_sfz_bank",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("Unexpected network download!")
        ),
    )

    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.25, velocity=100)]
    tl = Timeline(bpm=120.0)

    # 1. Offline (empty cache): all 14 methods fall back cleanly to musescore-general SF2
    empty_cache = tmp_path / "empty_cache"
    bundle_offline = StudioBundle(cache_dir=empty_cache)
    assert ensured_sf2 == [STUDIO_SOUNDFONT]
    assert len(StudioBundle.STUDIO_METHOD_ROLES) == 14
    for method_name in StudioBundle.STUDIO_METHOD_ROLES:
        sf2_calls.clear()
        buf = getattr(bundle_offline, method_name)(notes, timeline=tl)
        assert buf.num_samples > 0
        assert len(sf2_calls) >= 1, (
            f"{method_name} did not fall back to SF2 when offline"
        )

    # 2. Cached SFZ banks: all 14 methods render via cached SFZ (zero SF2 fallback calls)
    full_cache = tmp_path / "full_cache"
    for role in set(StudioBundle.STUDIO_METHOD_ROLES.values()):
        spec = STUDIO_SFZ_DEFAULTS[role]
        _write_fake_sfz_bank(full_cache, spec.bank, f"{spec.patch_query}.sfz")

    bundle_cached = StudioBundle(cache_dir=full_cache)
    for method_name in StudioBundle.STUDIO_METHOD_ROLES:
        sf2_calls.clear()
        buf = getattr(bundle_cached, method_name)(notes, timeline=tl)
        assert buf.num_samples > 0
        assert sf2_calls == [], f"{method_name} fell back to SF2 despite cached SFZ"

    # 3. Backward compatibility: custom program override, prefer_sfz=False, and explicit Path
    sf2_calls.clear()
    bundle_cached.strings(notes, timeline=tl, program=49)
    assert sf2_calls == [(0, 49)]

    sf2_calls.clear()
    bundle_cached.rock_drums(notes, timeline=tl, kit_program=0)
    assert sf2_calls == [(9, 0)]

    sf2_calls.clear()
    bundle_sf2_only = StudioBundle(cache_dir=full_cache, prefer_sfz=False)
    bundle_sf2_only.grand_piano(notes, timeline=tl)
    assert sf2_calls == [(0, 0)]

    sf2_calls.clear()
    bundle_explicit_path = StudioBundle(dummy_sf2, cache_dir=full_cache)
    assert bundle_explicit_path.prefer_sfz is False
    bundle_explicit_path.grand_piano(notes, timeline=tl)
    assert sf2_calls == [(0, 0)]


def test_genre_palettes_reference_valid_studio_banks_and_irs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert len(GENRE_PALETTES) == 15
    for name, pal in GENRE_PALETTES.items():
        assert pal.ir_name in IR_REGISTRY, f"Genre {name} has invalid IR {pal.ir_name}"
        assert pal.soundfont in SOUNDFONT_REGISTRY
        assert "sso" not in pal.sfz_banks, f"Genre {name} still depends on legacy sso"
        for bank in pal.sfz_banks:
            assert SFZ_BANK_REGISTRY[bank].tier == "studio", (
                f"Genre {name} references non-studio bank {bank}"
            )

    # Offline-safe default: empty cache never calls ensure_ir and falls back to synthetic preset
    called_ir: list[str] = []
    monkeypatch.setattr(
        genres_mod,
        "ensure_ir",
        lambda name, **_kw: called_ir.append(name) or tmp_path / "ir.wav",
    )
    sess = Session(bpm=110.0, bars=1.0)
    with pytest.warns(DeprecationWarning, match="create_studio_session"):
        configure_genre_console(sess, "orchestral", cache_dir=tmp_path)
    assert called_ir == []

    # When use_real_ir=True fails offline, falls back cleanly to synthetic reverb_preset
    def _fail_ir(_name: str, **_kw) -> Path:
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(genres_mod, "ensure_ir", _fail_ir)
    sess_fallback = Session(bpm=110.0, bars=1.0)
    with pytest.warns(DeprecationWarning, match="create_studio_session"):
        pal_fb = configure_genre_console(
            sess_fallback, "rock", use_real_ir=True, cache_dir=tmp_path
        )
    assert pal_fb.ir_name == "openair-genesis-drum-room"
    assert "space" in sess_fallback.inspect()["buses"]

    # When cached on disk, configure_genre_console automatically binds the cached OpenAIR IR
    from vibewhl.fx.chain import FXChain

    bound_irs: list[tuple[Path | None, str | None]] = []
    orig_conv = FXChain.convolution_reverb

    def _spy_conv(self, preset="concert_hall", **kw):
        bound_irs.append((kw.get("ir_path"), kw.get("ir_name")))
        return orig_conv(self, preset, **kw)

    monkeypatch.setattr(FXChain, "convolution_reverb", _spy_conv)
    cached_ir = tmp_path / "irs" / IR_REGISTRY["openair-genesis-drum-room"].filename
    cached_ir.parent.mkdir(parents=True, exist_ok=True)
    cached_ir.write_bytes(b"RIFF" + b"0" * 16)
    monkeypatch.setattr(
        genres_mod,
        "is_ir_cached",
        lambda name, **_kw: cached_ir if name == "openair-genesis-drum-room" else None,
    )

    sess_cached = Session(bpm=120.0, bars=1.0)
    with pytest.warns(DeprecationWarning, match="create_studio_session"):
        configure_genre_console(sess_cached, "rock", cache_dir=tmp_path)
    assert bound_irs == [(cached_ir, "openair-genesis-drum-room")]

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


def test_cli_fetch_assets_error_handling_and_discovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vibewhl import cli as cli_mod

    # Unknown bank -> clean exit 2 (INVALID_ARGUMENT)
    res_bad = runner.invoke(app, ["fetch-assets", "--sfz", "does-not-exist"])
    assert res_bad.exit_code == 2
    assert "Unknown SFZ bank" in res_bad.output

    # Simulated network failure -> clean exit 1
    def raise_net(_name: str, **_kw) -> Path:
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(cli_mod, "ensure_sfz_bank", raise_net)
    res_net = runner.invoke(app, ["fetch-assets", "--sfz", "salamander-piano"])
    assert res_net.exit_code == 1
    assert "offline" in res_net.output

    # banks --tier studio surfaces studio tier & fidelity specs
    res_banks = runner.invoke(app, ["banks", "--tier", "studio"])
    out_banks = _strip_ansi(res_banks.output)
    assert res_banks.exit_code == 0, out_banks
    assert "sfz:salamander-piano" in out_banks
    assert "[studio" in out_banks
    assert "16vel" in out_banks
    assert "10xRR" in out_banks
    assert "sf2:sgm-v2.01" not in out_banks

    # banks --tier starter surfaces bundled starter patches
    res_starter = runner.invoke(app, ["banks", "--tier", "starter"])
    out_starter = _strip_ansi(res_starter.output)
    assert res_starter.exit_code == 0, out_starter
    assert "starter-sfz:" in out_starter
    assert "[starter" in out_starter
    assert "sfz:salamander-piano" not in out_starter

    # genres surfaces OpenAIR IRs (including studio-scale drum room, chamber, vocal booth)
    res_genres = runner.invoke(app, ["genres"])
    out_genres = _strip_ansi(res_genres.output)
    assert res_genres.exit_code == 0, out_genres
    assert "openair-usina-symphony" in out_genres
    assert "openair-genesis-drum-room" in out_genres
    assert "openair-spokane-chamber" in out_genres
    assert "openair-dixon-studio-booth" in out_genres


def test_http_client_pooling_disables_auto_redirects_and_offline_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vibewhl.assets import (
        OfflineAssetError,
        _get_path_lock,
        create_http_client,
        ensure_ir,
        ensure_sfz_bank,
        ensure_soundfont,
    )
    from vibewhl.instruments.genres import ensure_genre_banks

    with create_http_client() as client:
        assert client.follow_redirects is False

    p = tmp_path / "same.sf2"
    assert _get_path_lock(p) is _get_path_lock(tmp_path / "same.sf2")

    # Offline mode raises OfflineAssetError without creating directories
    missing_dir = tmp_path / "offline_cache"
    monkeypatch.setenv("VIBEWHL_OFFLINE", "1")
    with pytest.raises(OfflineAssetError):
        ensure_soundfont("generaluser-gs", cache_dir=missing_dir)
    with pytest.raises(OfflineAssetError):
        ensure_sfz_bank("salamander-piano", cache_dir=missing_dir)
    with pytest.raises(OfflineAssetError):
        ensure_ir("openair-usina-symphony", cache_dir=missing_dir)
    assert not missing_dir.exists()
    monkeypatch.delenv("VIBEWHL_OFFLINE", raising=False)

    # Parallel ensure_genre_banks passes a shared client and validates max_workers
    seen_clients: list[object] = []

    def _fake_ensure_sfz(name: str, *, client=None, **_kw) -> Path:
        seen_clients.append(client)
        return tmp_path / name

    monkeypatch.setattr("vibewhl.instruments.genres.ensure_sfz_bank", _fake_ensure_sfz)
    out = ensure_genre_banks("electronic", cache_dir=tmp_path, max_workers=2)
    assert len(out) == 3
    assert len(seen_clients) == 3
    assert all(c is seen_clients[0] and c is not None for c in seen_clients)
    with pytest.raises(ValueError, match="max_workers"):
        ensure_genre_banks("electronic", max_workers=0)


def test_download_atomic_retries_transient_503(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"y" * 2048
    good_hash = hashlib.sha256(payload).hexdigest()
    attempts = 0

    class _FakeResp:
        def __init__(self, status_code: int) -> None:
            self.status_code = status_code
            self.headers: dict[str, str] = {}
            self.url = httpx.URL("https://example.com/retry.sf2")

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                req = httpx.Request("GET", str(self.url))
                resp = httpx.Response(self.status_code, request=req)
                raise httpx.HTTPStatusError("transient", request=req, response=resp)

        def iter_bytes(self, chunk_size: int = 65536):
            yield payload

    @contextlib.contextmanager
    def _fake_stream(self, _method: str, _url: str, **_kw):
        nonlocal attempts
        attempts += 1
        yield _FakeResp(503 if attempts == 1 else 200)

    monkeypatch.setattr(httpx.Client, "stream", _fake_stream)
    dest = tmp_path / "retry.sf2"
    path, digest = _download_atomic(
        "https://example.com/retry.sf2",
        dest,
        min_bytes=1024,
        sha256=good_hash,
        max_retries=2,
        backoff_base=0.0,
    )
    assert attempts == 2
    assert path == dest
    assert digest == good_hash
