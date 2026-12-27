"""Acceptance tests for genre console, AudioBuffer.layer, StudioBundle SFZ lookup, and atomic post-master render."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from vibewhl import AudioBuffer, Session, Timeline


def test_configure_genre_console_and_catalogs_importable() -> None:
    from vibewhl.assembly.catalog import effect_catalog, instrument_catalog
    from vibewhl.assembly.workflow import create_studio_session

    assert callable(create_studio_session)
    instruments = instrument_catalog()
    assert "Synth" in instruments
    assert "supersaw" in instruments["Synth"]["presets"]
    # StudioBundle SFZ lookup helpers are not instrument presets.
    studio_presets = set(instruments["StudioBundle"]["presets"])
    assert {"grand_piano", "strings"}.issubset(studio_presets)
    assert studio_presets.isdisjoint(
        {
            "load_sfz",
            "list_sfz_patches",
            "resolve_sfz_patch",
            "find_sfz_patch",
            "get_sfz_patch",
        }
    )
    effects = effect_catalog()
    assert "hard_cut" in effects
    assert "compressor" in effects
    comp_params = {p["name"]: p for p in effects["compressor"]["parameters"]}
    assert comp_params["threshold_db"]["default"] == -18.0
    assert comp_params["threshold_db"]["required"] is False


def _const(value: float, n: int = 480) -> AudioBuffer:
    return AudioBuffer(np.full((2, n), value, dtype=np.float32))


def test_audiobuffer_layer_weighted_blend_class_and_instance() -> None:
    a, b = _const(1.0), _const(0.5)
    # Circus music-box pattern: a*0.72 + b*0.38, no auto-normalization.
    out = AudioBuffer.layer([a, b], weights=[0.72, 0.38])
    assert np.allclose(out.data, 0.72 * 1.0 + 0.38 * 0.5)
    out2 = a.layer(b, weights=[0.72, 0.38])
    assert np.allclose(out2.data, out.data)
    out3 = AudioBuffer.layer(a, b, weights=[0.72, 0.38])
    assert np.allclose(out3.data, out.data)
    # Instance weight/gain_db apply to the other buffer only (mix()-consistent).
    assert np.allclose(a.layer(b, weight=0.5).data, 1.0 + 0.25)
    # Length mismatch pads to the longest buffer.
    short = _const(1.0, 100)
    padded = AudioBuffer.layer([short, b])
    assert padded.num_samples == b.num_samples
    assert np.allclose(padded.data[:, :100], 1.5)
    assert np.allclose(padded.data[:, 100:], 0.5)
    with pytest.raises(ValueError):
        AudioBuffer.layer([])
    with pytest.raises((TypeError, ValueError)):
        AudioBuffer.layer([a, b], weights=[1.0])
    with pytest.raises(TypeError):
        AudioBuffer.layer([a, "bad"])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        AudioBuffer.layer([a, b], gains_db=[0.0, -6.0], weight=0.5)


def test_studiobundle_list_and_resolve_sfz_patches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bank = tmp_path / "soundbanks" / "sfz" / "sso"
    (bank / "Strings - Performance").mkdir(parents=True)
    (bank / "Strings - Performance" / "1st Violins Sustain.sfz").write_text(
        "<region>\n", encoding="utf-8"
    )
    (bank / "Cello Legato.sfz").write_text("<region>\n", encoding="utf-8")
    from vibewhl import StudioBundle, assets

    sso_spec = assets.SFZ_BANK_REGISTRY["sso"]
    (bank / assets.BANK_MANIFEST_FILENAME).write_text(
        json.dumps(
            {
                "name": sso_spec.name,
                "version": sso_spec.version,
                "sha256": sso_spec.sha256,
                "url": sso_spec.url,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("VIBEWHL_ASSETS_DIR", str(tmp_path / "soundbanks"))

    patches = StudioBundle.list_sfz_patches("sso")
    assert len(patches) == 2
    assert all(isinstance(p, Path) for p in patches)
    hit = StudioBundle.resolve_sfz_patch("sso", "1st Violins")
    assert hit.name == "1st Violins Sustain.sfz"
    hit2 = StudioBundle.find_sfz_patch("sso", "cello legato")
    assert hit2 is not None and hit2.name == "Cello Legato.sfz"
    with pytest.raises(FileNotFoundError):
        StudioBundle.resolve_sfz_patch("sso", "no-such-patch-xyz")
    with pytest.raises(ValueError):
        StudioBundle.resolve_sfz_patch("sso", "   ")


def test_registered_sfz_name_ignores_cwd_shadow_and_repairs_incomplete_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vibewhl import StudioBundle, assets

    cache = tmp_path / "managed"
    managed = cache / "sfz" / "sso"
    managed.mkdir(parents=True)
    managed_patch = managed / "Managed Violin.sfz"
    managed_patch.write_text("<region>\n", encoding="utf-8")
    sso_spec = assets.SFZ_BANK_REGISTRY["sso"]
    (managed / assets.BANK_MANIFEST_FILENAME).write_text(
        json.dumps(
            {
                "name": sso_spec.name,
                "version": sso_spec.version,
                "sha256": sso_spec.sha256,
                "url": sso_spec.url,
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.chdir(tmp_path)
    shadow = tmp_path / "sso"
    shadow.mkdir()
    shadow_patch = shadow / "Managed Violin.sfz"
    shadow_patch.write_text("<region>\n", encoding="utf-8")
    assert (
        StudioBundle.resolve_sfz_patch("sso", "Managed Violin", cache_dir=cache)
        == managed_patch
    )

    incomplete = cache / "sfz" / "vsco2-ce"
    incomplete.mkdir(parents=True)
    (incomplete / "Partial patch.sfz").write_text("<region>\n", encoding="utf-8")

    def fail_download(*args, **kwargs):
        raise RuntimeError("installer was invoked for incomplete cache")

    monkeypatch.setattr(assets, "_download_atomic", fail_download)
    with pytest.raises(RuntimeError, match="installer was invoked"):
        assets.ensure_sfz_bank("vsco2-ce", cache_dir=cache)


def test_session_render_post_master_hard_cut_is_exact_silence_and_atomic(
    tmp_path: Path,
) -> None:
    from vibewhl import FXChain

    tl = Timeline(bpm=120.0)
    tone = AudioBuffer(np.full((2, tl.beats_to_samples(4.0)), 0.25, dtype=np.float32))
    session = Session(bpm=120.0, bars=1.0)
    session.add_track("tone", tone)
    out_dir = tmp_path / "render"
    bundle = session.render(
        out_dir,
        post_master_fx=FXChain().hard_cut(cut_beat=2.0, timeline=tl, fade_ms=15.0),
    )
    cut_idx = tl.beats_to_samples(2.0) + round(0.015 * 48000)
    assert np.all(bundle.mix.data[:, cut_idx:] == 0.0)
    from vibewhl import measure_true_peak_dbtp

    assert measure_true_peak_dbtp(bundle.mix) <= -1.0 + 1e-9
    saved = AudioBuffer.load_wav(out_dir / "mix.wav")
    assert np.all(saved.data[:, cut_idx:] == 0.0)
    # Atomic staging: no leftover staging/temp files beside mix.wav.
    leftovers = [p.name for p in out_dir.iterdir() if p.name.startswith(".mix-")]
    assert leftovers == []
    assert (out_dir / "stems" / "tone.wav").exists()


def test_session_render_without_post_master_still_atomic(tmp_path: Path) -> None:
    tone = AudioBuffer(np.full((2, 4800), 0.1, dtype=np.float32))
    session = Session(bpm=120.0, bars=0.25)
    session.add_track("tone", tone)
    bundle = session.render(tmp_path / "r")
    assert bundle.mix_path.exists()
    assert not [p for p in (tmp_path / "r").iterdir() if p.name.startswith(".mix-")]
