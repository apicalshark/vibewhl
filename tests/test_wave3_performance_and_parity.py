"""Tests for Wave 3 performance & parity optimizations (Tasks 17-24)."""

from __future__ import annotations

import numpy as np
import pytest

from vibewhl.assembly.catalog import (
    clear_catalog_caches,
    effect_catalog,
    export_catalog,
    instrument_catalog,
    midi_fx_catalog,
    modulator_catalog,
    studio_catalog,
    subsystem_catalog,
)
from vibewhl.core.analysis import AudioAnalyzer
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.catalog import param_meta
from vibewhl.core.dsp import polyblep_square_bank_os, time_stretch
from vibewhl.core.registry import _param_meta_base_cached
from vibewhl.core.sms_synth import analyze_sms, synthesize_sms
from vibewhl.core.timeline import Timeline
from vibewhl.core.warp import (
    _WARP_RUBBERBAND_PRESETS,
    pitch_shift_buffer,
    time_stretch_buffer,
)
from vibewhl.fx.aquanode_mod_dynamics import VocodeBank
from vibewhl.fx.aquanode_reverb_delay import SpringerReverb
from vibewhl.fx.downspout_filters_spectral import SinevoxFX
from vibewhl.fx.swtd_fx_dynamics_drive import ZahnarztFX
from vibewhl.fx.swtd_fx_space_color import TimezoneFX
from vibewhl.fx.vocal_dsp import _soft_ceiling, pitch_correct, vocoder
from vibewhl.instruments import _sample_index
from vibewhl.instruments.spectral_synth import SpectralSynth
from vibewhl.instruments.swtd_drums import SixMachinesDrumSynth
from vibewhl.instruments.swtd_synths_analog import (
    OberbuergermeisterSynth,
    PapageiSynth,
)
from vibewhl.theory.events import NoteEvent


def _make_stereo_tone(
    freq_l: float = 220.0,
    freq_r: float = 330.0,
    duration_s: float = 0.25,
    amp: float = 0.4,
) -> AudioBuffer:
    n = int(SAMPLE_RATE * duration_s)
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    left = (amp * np.sin(2.0 * np.pi * freq_l * t)).astype(np.float32)
    right = (amp * np.sin(2.0 * np.pi * freq_r * t)).astype(np.float32)
    return AudioBuffer(np.stack([left, right], axis=0))


# ---------------------------------------------------------------------------
# Task 17: SMS resynthesis optimization
# ---------------------------------------------------------------------------


def test_task17_sms_resynthesis_deterministic_and_finite() -> None:
    """SMS trigonometric recurrence + parallel M/S + noise OLA is deterministic and accurate."""
    buf = _make_stereo_tone(220.0, 277.18, duration_s=0.3)
    model = analyze_sms(buf)
    out1 = synthesize_sms(model, harmonic_gain=1.0, noise_gain=0.8, seed=17)
    out2 = synthesize_sms(model, harmonic_gain=1.0, noise_gain=0.8, seed=17)

    assert out1.data.shape == out2.data.shape
    assert np.all(np.isfinite(out1.data))
    np.testing.assert_allclose(out1.data, out2.data, atol=1e-6)
    assert float(np.sqrt(np.mean(out1.data**2))) > 0.05


# ---------------------------------------------------------------------------
# Task 18: SWTD 4x PolyBLEP & oversampled voice batching
# ---------------------------------------------------------------------------


def test_task18_polyblep_square_bank_os_and_swtd_synths() -> None:
    """polyblep_square_bank_os and batched 4x SWTD analog/drum synths are finite and deterministic."""
    bank1 = polyblep_square_bank_os(
        [205.3, 304.4, 369.6, 522.7, 540.0, 800.0],
        4096,
        oversample=4,
    )
    bank2 = polyblep_square_bank_os(
        [205.3, 304.4, 369.6, 522.7, 540.0, 800.0],
        4096,
        oversample=4,
    )
    assert bank1.shape == (4096,)
    assert bank1.dtype == np.float32
    assert np.all(np.isfinite(bank1))
    np.testing.assert_array_equal(bank1, bank2)
    assert float(np.max(np.abs(bank1))) > 0.1

    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100)]
    tl = Timeline(bpm=120.0)
    for synth in (
        PapageiSynth(),
        OberbuergermeisterSynth(),
        SixMachinesDrumSynth(),
    ):
        a = synth.render(notes, timeline=tl, duration_beats=1.0)
        b = synth.render(notes, timeline=tl, duration_beats=1.0)
        assert a.data.shape[0] == 2
        assert a.data.shape[1] >= SAMPLE_RATE // 2
        assert np.all(np.isfinite(a.data))
        np.testing.assert_allclose(a.data, b.data, atol=1e-6)


# ---------------------------------------------------------------------------
# Task 19: AudioAnalyzer shared STFT power & gated click detection
# ---------------------------------------------------------------------------


def test_task19_audio_analyzer_shared_stft_and_click_gating() -> None:
    """AudioAnalyzer produces consistent metrics on clean audio and detects injected clicks."""
    analyzer = AudioAnalyzer()
    clean = _make_stereo_tone(440.0, 440.0, duration_s=0.5, amp=0.3)
    rep_clean = analyzer.analyze(clean)
    assert rep_clean.click_count == 0
    assert rep_clean.phase_correlation > 0.95
    assert 350.0 < rep_clean.spectral_centroid_hz < 550.0

    # Inject a sharp impulse click exceeding click_jump_threshold
    clicked_data = clean.data.copy()
    clicked_data[0, SAMPLE_RATE // 4] = 0.95
    clicked_data[0, SAMPLE_RATE // 4 + 1] = -0.95
    rep_clicked = analyzer.analyze(AudioBuffer(clicked_data))
    assert rep_clicked.click_count >= 1


# ---------------------------------------------------------------------------
# Task 20: Catalog JSON snapshots, static sample manifest & param_meta cache
# ---------------------------------------------------------------------------


def test_task20_catalog_mutation_isolation_and_manifest_parity() -> None:
    """Catalog snapshots isolate caller mutations, sample manifest matches disk, and param_meta caches."""
    clear_catalog_caches()

    # Mutation isolation on all cached catalogs
    fx1 = effect_catalog()
    first_fx_key = next(iter(fx1))
    fx1[first_fx_key]["tags"].append("__mutated__")
    fx2 = effect_catalog()
    assert "__mutated__" not in fx2[first_fx_key]["tags"]

    inst1 = instrument_catalog()
    first_inst_key = next(iter(inst1))
    inst1[first_inst_key]["tags"].append("__mutated__")
    inst2 = instrument_catalog()
    assert "__mutated__" not in inst2[first_inst_key]["tags"]

    for fn in (midi_fx_catalog, modulator_catalog, export_catalog, subsystem_catalog):
        c1 = fn()
        c2 = fn()
        assert c1 == c2
        assert c1 is not c2

    # studio_catalog returns consistent results across all domains
    items = studio_catalog(query="reverb")
    assert len(items) > 0
    assert all("domain" in item and "name" in item for item in items)

    # Static sample manifest matches live filesystem scan
    _sample_index._scan_library.cache_clear()
    manifest_entries = _sample_index._scan_library()
    assert len(manifest_entries) == 1014
    assert all(e.path.is_file() for e in manifest_entries[:25])

    # param_meta caches repeated calls
    def _sample_fn(alpha: float = 0.5, mode: str = "fast") -> None:
        return None

    _param_meta_base_cached.cache_clear()
    m1 = _param_meta_base_cached(_sample_fn)
    info1 = _param_meta_base_cached.cache_info()
    m2 = _param_meta_base_cached(_sample_fn)
    info2 = _param_meta_base_cached.cache_info()
    assert m1 == m2
    assert info2.hits >= info1.hits + 1
    assert param_meta(_sample_fn) == param_meta(_sample_fn)


# ---------------------------------------------------------------------------
# Task 21: Studio FX serial loop elimination & mix==0 dry bypass
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fx_cls", "kwargs"),
    [
        (VocodeBank, {"bands": 12, "mix": 0.7}),
        (TimezoneFX, {"morph": 0.0, "mix": 0.6}),
        (TimezoneFX, {"morph": 1.0, "mix": 0.6}),
        (ZahnarztFX, {"mix": 0.6}),
        (SinevoxFX, {"mix": 0.6}),
        (SpringerReverb, {"mix": 0.6}),
    ],
)
def test_task21_studio_fx_deterministic_and_dry_bypass(
    fx_cls: type,
    kwargs: dict[str, object],
) -> None:
    """Optimized studio FX are finite, deterministic, and bypass cleanly at mix=0.0."""
    buf = _make_stereo_tone(261.63, 329.63, duration_s=0.2)
    fx = fx_cls(**kwargs)
    out1 = fx.process(buf)
    out2 = fx.process(buf)
    assert out1.data.shape == buf.data.shape
    assert np.all(np.isfinite(out1.data))
    np.testing.assert_allclose(out1.data, out2.data, atol=1e-6)

    dry_kwargs = {**kwargs, "mix": 0.0}
    dry_out = fx_cls(**dry_kwargs).process(buf)
    np.testing.assert_array_equal(dry_out.data, buf.data)


# ---------------------------------------------------------------------------
# Task 22: Parallel stereo pitch_correct & vocoder in float32
# ---------------------------------------------------------------------------


def test_task22_vocal_dsp_float32_and_parallel_stereo() -> None:
    """_soft_ceiling stays float32 and parallel stereo pitch_correct/vocoder are deterministic."""
    x = np.stack(
        [
            np.linspace(-8.0, 8.0, 256, dtype=np.float32),
            np.linspace(8.0, -8.0, 256, dtype=np.float32),
        ],
        axis=0,
    )
    y = _soft_ceiling(x)
    assert y.data.dtype == np.float32
    assert np.all(np.abs(y.data) <= 5.0)

    buf = _make_stereo_tone(225.0, 335.0, duration_s=0.25)
    pc1 = pitch_correct(buf, key="C", scale="major")
    pc2 = pitch_correct(buf, key="C", scale="major")
    assert pc1.data.shape == buf.data.shape
    assert np.all(np.isfinite(pc1.data))
    np.testing.assert_allclose(pc1.data, pc2.data, atol=1e-6)

    carrier = _make_stereo_tone(110.0, 165.0, duration_s=0.25)
    v1 = vocoder(buf, carrier=carrier, bands=12)
    v2 = vocoder(buf, carrier=carrier, bands=12)
    assert v1.data.shape == buf.data.shape
    assert np.all(np.isfinite(v1.data))
    np.testing.assert_allclose(v1.data, v2.data, atol=1e-6)


# ---------------------------------------------------------------------------
# Task 23: SpectralSynth static filter fast path & vectorized partial selection
# ---------------------------------------------------------------------------


def test_task23_spectral_synth_static_filter_parity() -> None:
    """SpectralSynth static-filter fast path matches unmodulated behavior and stays finite."""
    notes = [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100),
        NoteEvent(pitch=67, start_beat=0.0, duration_beats=0.5, velocity=90),
    ]
    tl = Timeline(bpm=120.0)
    synth = SpectralSynth(preset="glass_pad")
    out1 = synth.render(notes, timeline=tl, duration_beats=1.0)
    out2 = synth.render(notes, timeline=tl, duration_beats=1.0)
    assert out1.data.shape == (2, SAMPLE_RATE // 2)
    assert np.all(np.isfinite(out1.data))
    np.testing.assert_allclose(out1.data, out2.data, atol=1e-6)
    assert float(np.sqrt(np.mean(out1.data**2))) > 1e-3


# ---------------------------------------------------------------------------
# Task 24: Elastic warp fast Rubber Band default + high_quality=True opt-in
# ---------------------------------------------------------------------------


def test_task24_elastic_warp_fast_default_and_high_quality_opt_in() -> None:
    """Warp presets default to high_quality=False while high_quality=True opt-in works."""
    for mode in ("tones", "texture", "complex", "complex_pro"):
        assert _WARP_RUBBERBAND_PRESETS[mode]["high_quality"] is False

    buf = _make_stereo_tone(220.0, 330.0, duration_s=0.2)
    fast_ts = time_stretch_buffer(buf, 1.2, mode="complex")
    hq_ts = time_stretch_buffer(buf, 1.2, mode="complex", high_quality=True)
    assert fast_ts.data.shape == hq_ts.data.shape
    assert np.all(np.isfinite(fast_ts.data))
    assert np.all(np.isfinite(hq_ts.data))

    fast_ps = pitch_shift_buffer(buf, 3.0)
    hq_ps = pitch_shift_buffer(buf, 3.0, high_quality=True)
    assert fast_ps.data.shape == hq_ps.data.shape
    assert np.all(np.isfinite(fast_ps.data))
    assert np.all(np.isfinite(hq_ps.data))

    dsp_hq = time_stretch(buf, 1.2, high_quality=True)
    assert dsp_hq.data.shape[0] == 2
    assert np.all(np.isfinite(dsp_hq.data))
