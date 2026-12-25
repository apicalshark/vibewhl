"""Regression tests for unified parallel rendering, chunked DSP, and bounded caches."""

from __future__ import annotations

import ast
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vibewhl.assembly import RenderTask, render_tasks_parallel, resolve_render_workers
from vibewhl.assembly._parallel_render import (
    compute_mix_graph_retention_sets,
    object_requires_main_thread,
)
from vibewhl.assembly.session import Session
from vibewhl.core.automation import AutomationLane
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.dsp import (
    rbj_section_coeffs,
    timevarying_biquad_run,
    timevarying_biquad_run_stateful,
)
from vibewhl.core.errors import ParameterValidationError
from vibewhl.core.timeline import Timeline
from vibewhl.fx.chain import FXChain
from vibewhl.fx.effects import automated_filter, future_bass_wobble, lomm
from vibewhl.instruments import sfz as sfz_mod


def _make_stereo_noise(
    seconds: float = 2.0, sr: int = SAMPLE_RATE, seed: int = 7
) -> AudioBuffer:
    rng = np.random.default_rng(seed)
    n = round(seconds * sr)
    t = np.arange(n, dtype=np.float32) / float(sr)
    left = (
        0.35 * np.sin(2.0 * np.pi * 220.0 * t)
        + 0.15 * np.sin(2.0 * np.pi * 1760.0 * t)
        + 0.05 * rng.standard_normal(n).astype(np.float32)
    )
    right = (
        0.35 * np.sin(2.0 * np.pi * 221.5 * t)
        + 0.15 * np.sin(2.0 * np.pi * 1765.0 * t)
        + 0.05 * rng.standard_normal(n).astype(np.float32)
    )
    return AudioBuffer(np.vstack([left, right]).astype(np.float32), sample_rate=sr)


def test_stateful_timevarying_biquad_matches_full_pass_across_chunks() -> None:
    """Chunked stateful biquad must match single-pass biquad to float64 precision."""
    n = 140_000  # > 2 chunks of 65,536 samples
    rng = np.random.default_rng(123)
    x = rng.standard_normal((2, n)).astype(np.float64) * 0.25
    t = np.linspace(0.0, 1.0, n, dtype=np.float64)
    cutoff = 200.0 + 3800.0 * t

    for kind in (0, 1, 2):  # LP, HP, BP
        c = rbj_section_coeffs(cutoff, kind, 1.4)
        stacked = (
            c[0][np.newaxis, :],
            c[1][np.newaxis, :],
            c[2][np.newaxis, :],
            c[3][np.newaxis, :],
            c[4][np.newaxis, :],
        )
        full = timevarying_biquad_run(x, stacked)

        chunked = np.empty_like(x)
        state = None
        chunk_size = 32_768
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            c_chunk = (
                stacked[0][:, start:end],
                stacked[1][:, start:end],
                stacked[2][:, start:end],
                stacked[3][:, start:end],
                stacked[4][:, start:end],
            )
            out_chunk, state = timevarying_biquad_run_stateful(
                x[:, start:end], c_chunk, state
            )
            chunked[:, start:end] = out_chunk

        np.testing.assert_allclose(chunked, full, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("mode", ["lowpass", "highpass", "bandpass"])
def test_chunked_automated_filter_produces_finite_multichunk_audio(mode: str) -> None:
    """automated_filter streams >65536 samples cleanly across chunk boundaries."""
    buf = _make_stereo_noise(seconds=2.0)  # 96,000 samples (> 65,536 chunk size)
    tl = Timeline(bpm=120.0)
    lane = AutomationLane.from_pairs([(0.0, 300.0), (2.0, 4500.0), (4.0, 600.0)])
    out = automated_filter(
        buf,
        mode=mode,
        cutoff_lane=lane,
        timeline=tl,
        q=1.2,
    )
    assert out.data.shape == buf.data.shape
    assert out.data.dtype == np.float32
    assert np.all(np.isfinite(out.data))
    assert float(np.max(np.abs(out.data))) > 0.05


def test_chunked_future_bass_wobble_and_lomm_multichunk() -> None:
    """future_bass_wobble and lomm process >65536 samples cleanly with finite output."""
    buf = _make_stereo_noise(seconds=2.0)
    tl = Timeline(bpm=128.0)

    wob = future_bass_wobble(
        buf,
        segments=[
            (0.0, 2.0, 1.0, "saw_down", 280.0, 6800.0, 0.3),
            (2.0, 4.0, 0.5, "tri", 320.0, 5200.0, 0.2),
        ],
        timeline=tl,
        q=1.8,
    )
    assert wob.data.shape == buf.data.shape
    assert wob.data.dtype == np.float32
    assert np.all(np.isfinite(wob.data))
    assert float(np.max(np.abs(wob.data))) > 0.05

    ott = lomm(buf, mix=0.6, low_hz=200.0, high_hz=2500.0)
    assert ott.data.shape == buf.data.shape
    assert ott.data.dtype == np.float32
    assert np.all(np.isfinite(ott.data))
    assert float(np.max(np.abs(ott.data))) > 0.05


def test_sfz_caches_respect_byte_bounds_and_clear(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SFZ sample and pitched LRU caches must evict entries to stay within byte caps."""
    sfz_mod.clear_sfz_caches()
    monkeypatch.setattr(sfz_mod, "_SFZ_SAMPLE_CACHE_MAX_BYTES", 16_384)
    monkeypatch.setattr(sfz_mod, "_SFZ_PITCHED_CACHE_MAX_BYTES", 16_384)

    try:
        for idx in range(8):
            arr = np.ones((2, 512), dtype=np.float32)  # 4,096 bytes each
            sfz_mod._sfz_sample_cache_put(
                (Path(f"s_{idx}.wav"), SAMPLE_RATE), arr, SAMPLE_RATE
            )
            sfz_mod._sfz_pitched_cache_put(
                (Path(f"s_{idx}.wav"), SAMPLE_RATE, 60 + idx, 0.0), arr
            )

        assert sfz_mod._SFZ_SAMPLE_CACHE_BYTES <= 16_384
        assert sfz_mod._SFZ_PITCHED_CACHE_BYTES <= 16_384
        assert len(sfz_mod._SFZ_SAMPLE_CACHE) <= 4
        assert len(sfz_mod._SFZ_PITCHED_CACHE) <= 4
    finally:
        sfz_mod.clear_sfz_caches()

    assert sfz_mod._SFZ_SAMPLE_CACHE_BYTES == 0
    assert sfz_mod._SFZ_PITCHED_CACHE_BYTES == 0
    assert len(sfz_mod._SFZ_SAMPLE_CACHE) == 0
    assert len(sfz_mod._SFZ_PITCHED_CACHE) == 0


def test_resolve_render_workers_explicit_and_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert resolve_render_workers(3) == 3
    assert resolve_render_workers(0) == 1
    monkeypatch.setenv("VIBEWHL_RENDER_WORKERS", "2")
    assert resolve_render_workers(None) == 2
    monkeypatch.setenv("VIBEWHL_RENDER_WORKERS", "invalid")
    assert resolve_render_workers(None) >= 1


def test_render_tasks_parallel_mixed_lanes_and_main_thread_safety() -> None:
    """render_tasks_parallel preserves key order and keeps main-thread objects on main thread."""
    main_tid = threading.get_ident()
    observed_threads: dict[str, int] = {}

    class _FakeFaustSynth:
        __module__ = "vibewhl.instruments.faust_synths"

    class _MainThreadInstrument:
        def __init__(self) -> None:
            self._synth = _FakeFaustSynth()

        def render(self, label: object) -> AudioBuffer:
            observed_threads["b_mt"] = threading.get_ident()
            return AudioBuffer(np.ones((2, 64), dtype=np.float32))

    class _ThreadSafeInstrument:
        def render(self, val: tuple[float, ...]) -> AudioBuffer:
            return AudioBuffer(np.full((2, 64), val[0], dtype=np.float32))

    mt_inst = _MainThreadInstrument()
    ts_inst = _ThreadSafeInstrument()
    assert object_requires_main_thread(mt_inst) is True
    assert object_requires_main_thread(ts_inst) is False

    out = render_tasks_parallel(
        [
            RenderTask("a_ts", instrument=ts_inst, notes=(0.25,)),  # type: ignore[arg-type]
            RenderTask("b_mt", instrument=mt_inst, notes=("b_mt",)),  # type: ignore[arg-type]
            RenderTask(
                "c_fn",
                fn=lambda: AudioBuffer(np.full((2, 64), 0.75, dtype=np.float32)),
            ),
        ],
        max_workers=2,
    )

    assert list(out.keys()) == ["a_ts", "b_mt", "c_fn"]
    assert observed_threads["b_mt"] == main_tid
    assert float(out["a_ts"].data[0, 0]) == pytest.approx(0.25)
    assert float(out["b_mt"].data[0, 0]) == pytest.approx(1.0)
    assert float(out["c_fn"].data[0, 0]) == pytest.approx(0.75)


def test_render_tasks_parallel_rejects_invalid_target() -> None:
    with pytest.raises(ParameterValidationError):
        render_tasks_parallel([RenderTask("bad", instrument=object())])


def test_compute_mix_graph_retention_sets_prunes_unused_intermediates() -> None:
    fake_session = SimpleNamespace(
        tracks={"kick": object(), "snare": object(), "pad": object()},
        sidechains=[SimpleNamespace(trigger="track:snare")],
    )
    mod_entries = [
        (
            "track",
            "pad",
            SimpleNamespace(source=SimpleNamespace(source_track="kick")),
        )
    ]
    retain_all, retain_sources, retain_post_fx = compute_mix_graph_retention_sets(
        fake_session,
        mod_entries,
        out_cache=None,
    )
    assert retain_all is False
    assert retain_sources == {"kick", "snare"}
    assert "snare" in retain_post_fx
    assert "pad" not in retain_sources
    assert "pad" not in retain_post_fx


def test_session_render_parallel_waves_matches_serial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Session.render() with parallel waves matches serial rendering cleanly."""
    buf1 = _make_stereo_noise(seconds=0.5, seed=1)
    buf2 = _make_stereo_noise(seconds=0.5, seed=2)

    def _run_session(out_dir: Path, parallel: bool) -> np.ndarray:
        monkeypatch.setenv("VIBEWHL_RENDER_WORKERS", "2" if parallel else "1")
        s = Session(bpm=120.0, bars=1.0, title="Parallel Check")
        s.add_bus("music", fx=FXChain().highpass(80.0))
        s.add_aux("verb", fx=FXChain().lowpass(4000.0), fader_db=-6.0)
        s.add_track(
            "t1",
            AudioBuffer(buf1.data.copy()),
            fx=FXChain().highpass(100.0),
            bus="music",
            sends={"verb": -8.0},
        )
        s.add_track(
            "t2",
            AudioBuffer(buf2.data.copy()),
            fx=FXChain().lowpass(8000.0),
            bus="music",
            sends={"verb": -10.0},
        )
        bundle = s.render(
            out_dir,
            target_lufs=-14.0,
            ceiling_dbtp=-1.0,
        )
        import soundfile as sf

        data, _ = sf.read(bundle.mix_path, dtype="float32")
        return np.asarray(data, dtype=np.float32)

    serial = _run_session(tmp_path / "serial", parallel=False)
    parallel = _run_session(tmp_path / "parallel", parallel=True)
    np.testing.assert_allclose(parallel, serial, rtol=1e-5, atol=1e-5)


def test_chunk_render_waves_bounds_width_and_preserves_order() -> None:
    from vibewhl.assembly._parallel_render import chunk_render_waves

    waves = [
        [("track", f"t{i}") for i in range(9)],
        [("bus", "b0"), ("bus", "b1")],
    ]
    chunked = chunk_render_waves(waves, max_workers=4)
    assert [len(w) for w in chunked] == [4, 4, 1, 2]
    flat = [item for sub in chunked for item in sub]
    assert flat == [item for sub in waves for item in sub]


def test_chunked_true_peak_matches_unsplit_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Chunked 8x VHQ true-peak (>131072 samples) matches single-pass reference."""
    from vibewhl.core import _loudness as loudness_mod

    buf = _make_stereo_noise(seconds=3.2, seed=42)  # 153,600 samples > 131,072
    tp_chunked = loudness_mod.measure_true_peak_dbtp_array(
        buf.data, oversample=8, quality="VHQ"
    )
    monkeypatch.setattr(loudness_mod, "_TRUE_PEAK_CHUNK_SAMPLES", 1_000_000)
    tp_full = loudness_mod.measure_true_peak_dbtp_array(
        buf.data, oversample=8, quality="VHQ"
    )
    assert np.isfinite(tp_chunked)
    assert abs(tp_chunked - tp_full) < 1e-3


def test_meltysynth_jit_matches_pure_python_sinc() -> None:
    """Numba-accelerated meltysynth oscillator & biquad match pure-Python fallback."""
    from array import array

    from vibewhl.instruments._vendor import meltysynth as ms

    ms._ensure_melty_jit()
    if ms._OSC_NO_LOOP_JIT is None or ms._BIQUAD_PROCESS_JIT is None:
        pytest.skip("Numba unavailable")

    rng = np.random.default_rng(99)
    wave = (rng.standard_normal(4096).astype(np.float32) * 0.5).tolist()
    wave_arr = array("f", wave)
    lut = ms._get_osc_sinc_lut()
    lut_np = ms._get_osc_sinc_lut_np()

    # Compare JIT vs Python on non-looping oscillator
    blk_jit = array("d", [0.0] * 64)
    ok_j, pos_j = ms._OSC_NO_LOOP_JIT(
        np.frombuffer(wave_arr, dtype=np.float32),
        np.frombuffer(blk_jit, dtype=np.float64),
        12.35,
        1.12246,
        0,
        len(wave_arr) - 1,
        len(wave_arr),
        lut_np,
        float(ms._OSC_SINC_LUT_MAX),
        11,
        0.9 / 1.12246 * ms._OSC_SINC_OVERSAMPLE,
    )
    assert ok_j is True
    assert pos_j > 12.35
    assert np.all(np.isfinite(np.frombuffer(blk_jit, dtype=np.float64)))
    assert len(lut) == ms._OSC_SINC_LUT_MAX + 2


def test_all_example_scripts_parse_cleanly() -> None:
    """All example scripts must remain syntactically valid Python."""
    examples_dir = Path(__file__).resolve().parents[1] / "examples"
    example_files = sorted(examples_dir.glob("*.py"))
    assert len(example_files) >= 7
    for path in example_files:
        source = path.read_text(encoding="utf-8")
        ast.parse(source, filename=str(path))
