"""Regression tests for recursive DawDreamer thread-affinity and shared DSP cache locks."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np

from vibewhl.assembly._session_mix_waves import node_uses_dawdreamer
from vibewhl.assembly.session import Session
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.faust_util import FaustEnginePool, wave_execution_guard
from vibewhl.core.pattern import Pattern
from vibewhl.core.playlist import AudioClip, PatternClip
from vibewhl.core.timeline import NoteEvent, Timeline
from vibewhl.fx.chain import FXChain
from vibewhl.fx.effect_rack import AudioEffectRack, EffectChain
from vibewhl.fx.modular import FrequencySplitFX, MidSideFX
from vibewhl.instruments.aquanode_synths import AliasSynth
from vibewhl.instruments.drum_kit import DrumKit, DrumPad, DrumPadLayer
from vibewhl.instruments.faust_synths import Synth
from vibewhl.instruments.rack import InstrumentRack, RackLayer


def _tone_buffer(seconds: float = 0.25) -> AudioBuffer:
    n = int(SAMPLE_RATE * seconds)
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    s = 0.2 * np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32)
    return AudioBuffer(np.vstack([s, s]))


def test_node_uses_dawdreamer_detects_all_nested_containers_and_allows_pure_numpy() -> (
    None
):
    tl = Timeline(bpm=120.0)
    faust_fx = FXChain().studio_reverb()
    clean_fx = FXChain().highpass(80.0).studio_fx("AquatonReverb")

    s = Session(bpm=120.0, bars=2)

    # 1. Pure-NumPy / Pedalboard / Studio FX track -> False (worker-safe)
    s.add_track("pure_numpy", instrument=AliasSynth(), fx=clean_fx)
    assert (
        node_uses_dawdreamer(s, "track", "pure_numpy", s.tracks["pure_numpy"]) is False
    )

    # 2. ParallelFX containing Faust reverb
    s.add_track(
        "parallel_faust",
        instrument=AliasSynth(),
        fx=FXChain().parallel([clean_fx, faust_fx]),
    )
    assert (
        node_uses_dawdreamer(s, "track", "parallel_faust", s.tracks["parallel_faust"])
        is True
    )

    # 3. MidSideFX mid_chain / side_chain
    s.add_track(
        "mid_side_faust",
        instrument=AliasSynth(),
        fx=FXChain().add_stage(MidSideFX(mid_chain=clean_fx, side_chain=faust_fx)),
    )
    assert (
        node_uses_dawdreamer(s, "track", "mid_side_faust", s.tracks["mid_side_faust"])
        is True
    )

    # 4. FrequencySplitFX band chain
    s.add_track(
        "freq_split_faust",
        instrument=AliasSynth(),
        fx=FXChain().add_stage(
            FrequencySplitFX(crossovers=[400.0], chains=[clean_fx, faust_fx])
        ),
    )
    assert (
        node_uses_dawdreamer(
            s, "track", "freq_split_faust", s.tracks["freq_split_faust"]
        )
        is True
    )

    # 5. AudioEffectRack chain
    rack_chain = AudioEffectRack(chains=[EffectChain(name="wet", fx=faust_fx)])
    s.add_track(
        "rack_chain_faust",
        instrument=AliasSynth(),
        fx=FXChain().effect_rack(rack_chain),
    )
    assert (
        node_uses_dawdreamer(
            s, "track", "rack_chain_faust", s.tracks["rack_chain_faust"]
        )
        is True
    )

    # 6. AudioEffectRack post_fx
    rack_post = AudioEffectRack(
        chains=[EffectChain(name="dry", fx=clean_fx)], post_fx=faust_fx
    )
    s.add_track(
        "rack_post_faust", instrument=AliasSynth(), fx=FXChain().effect_rack(rack_post)
    )
    assert (
        node_uses_dawdreamer(s, "track", "rack_post_faust", s.tracks["rack_post_faust"])
        is True
    )

    # 7. windowed() wrapping Faust reverb (and nested MidSideFX)
    s.add_track(
        "windowed_faust",
        instrument=AliasSynth(),
        fx=FXChain().windowed(
            start_beat=0.0,
            end_beat=2.0,
            timeline=tl,
            fn=FXChain().add_stage(MidSideFX(side_chain=faust_fx)),
        ),
    )
    assert (
        node_uses_dawdreamer(s, "track", "windowed_faust", s.tracks["windowed_faust"])
        is True
    )

    # 8. AudioClip.fx containing Faust reverb
    s.add_track(
        "clip_fx_faust",
        clips=[AudioClip(source=_tone_buffer(), start_beat=0.0, fx=faust_fx)],
    )
    assert (
        node_uses_dawdreamer(s, "track", "clip_fx_faust", s.tracks["clip_fx_faust"])
        is True
    )

    # 9. InstrumentRack.fx and RackLayer.fx
    irack_layer_fx = InstrumentRack(
        layers=[RackLayer(name="a", instrument=AliasSynth(), fx=faust_fx)]
    )
    s.add_track("irack_layer_fx", instrument=irack_layer_fx)
    assert (
        node_uses_dawdreamer(s, "track", "irack_layer_fx", s.tracks["irack_layer_fx"])
        is True
    )

    irack_top_fx = InstrumentRack(
        layers=[RackLayer(name="a", instrument=AliasSynth())], fx=faust_fx
    )
    s.add_track("irack_top_fx", instrument=irack_top_fx)
    assert (
        node_uses_dawdreamer(s, "track", "irack_top_fx", s.tracks["irack_top_fx"])
        is True
    )

    # 10. DrumKit pad FX & DrumPadLayer.generator
    dk_fx = DrumKit(pads={})
    dk_fx._pad_configs[36] = DrumPad(
        layers=[DrumPadLayer(buffer=_tone_buffer(0.05))], fx=faust_fx
    )
    s.add_track("dk_pad_fx", instrument=dk_fx)
    assert node_uses_dawdreamer(s, "track", "dk_pad_fx", s.tracks["dk_pad_fx"]) is True

    dk_gen = DrumKit(pads={})
    dk_gen._pad_configs[36] = DrumPad(layers=[DrumPadLayer(generator=Synth("epiano"))])
    s.add_track("dk_pad_gen", instrument=dk_gen)
    assert (
        node_uses_dawdreamer(s, "track", "dk_pad_gen", s.tracks["dk_pad_gen"]) is True
    )

    # 11. Opaque custom callable fails closed unless marked _worker_safe
    def _opaque_fx(buf: AudioBuffer) -> AudioBuffer:
        return buf

    s.add_track(
        "opaque_fx", instrument=AliasSynth(), fx=FXChain().add_stage(_opaque_fx)
    )
    assert node_uses_dawdreamer(s, "track", "opaque_fx", s.tracks["opaque_fx"]) is True

    def _safe_fx(buf: AudioBuffer) -> AudioBuffer:
        return buf

    _safe_fx._worker_safe = True  # type: ignore[attr-defined]
    s.add_track("safe_fx", instrument=AliasSynth(), fx=FXChain().add_stage(_safe_fx))
    assert node_uses_dawdreamer(s, "track", "safe_fx", s.tracks["safe_fx"]) is False


def test_faust_engine_pool_acquire_rejects_worker_thread_during_wave_execution() -> (
    None
):
    pool = FaustEnginePool(max_size=2)
    errors: list[BaseException] = []

    def _worker() -> None:
        try:
            with pool.acquire("process = _, _;", sample_rate=SAMPLE_RATE):
                pass
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    with wave_execution_guard():
        t = threading.Thread(target=_worker)
        t.start()
        t.join()

    assert len(errors) == 1
    assert isinstance(errors[0], RuntimeError)
    assert "worker thread" in str(errors[0]).lower()


def test_live_multitrack_render_preview_runs_faust_only_on_main_thread() -> None:
    s = Session(bpm=120.0, bars=1)
    pat = Pattern(
        notes=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100)],
        name="p",
    )
    faust_fx = FXChain().studio_reverb()
    s.add_track("np1", instrument=AliasSynth(), fx=FXChain().highpass(80.0))
    s.add_track("np2", instrument=AliasSynth(), fx=FXChain().highpass(100.0))
    s.add_track(
        "nested_faust",
        instrument=AliasSynth(),
        fx=FXChain().parallel([FXChain().highpass(80.0), faust_fx]),
    )
    for tname in ("np1", "np2", "nested_faust"):
        s.add_clip(tname, PatternClip(pattern=pat, start_beat=0.0))

    seen_threads: list[threading.Thread] = []
    orig_acquire = FaustEnginePool.acquire

    def _recording_acquire(self, *args, **kwargs):
        seen_threads.append(threading.current_thread())
        return orig_acquire(self, *args, **kwargs)

    with patch.object(FaustEnginePool, "acquire", _recording_acquire):
        preview = s.render_preview(bars=(0, 1))

    assert preview.audio.num_samples > 0
    assert seen_threads, "Expected FaustEnginePool.acquire() to be called"
    assert all(th is threading.main_thread() for th in seen_threads)


def test_jit_kernel_cache_compiles_once_under_concurrent_threads() -> None:
    from vibewhl.core import dsp

    def _dummy_kernel(x: float) -> float:
        return x + 1.0

    key = _dummy_kernel.__qualname__
    dsp._JIT_KERNEL_CACHE.pop(key, None)

    compile_calls = 0
    compile_lock = threading.Lock()
    barrier = threading.Barrier(4)

    def _fake_njit(*_args, **_kwargs):
        def _decorator(fn):
            nonlocal compile_calls
            with compile_lock:
                compile_calls += 1
            return fn

        return _decorator

    try:
        import numba

        with patch.object(numba, "njit", _fake_njit):

            def _worker(_i: int):
                barrier.wait()
                return dsp._get_jit_kernel(_dummy_kernel)

            with ThreadPoolExecutor(max_workers=4) as ex:
                results = list(ex.map(_worker, range(4)))
        assert compile_calls == 1
        assert all(r is _dummy_kernel for r in results)
    finally:
        dsp._JIT_KERNEL_CACHE.pop(key, None)


def test_session_midi_cache_and_f0_cache_thread_safety() -> None:
    from vibewhl.fx import vocal_dsp

    # 1. Session._render_midi_cache concurrent reads/writes
    s = Session(bpm=120.0, bars=1)
    pat = Pattern(
        notes=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100)],
        name="p",
    )
    s.add_track("t1", instrument=AliasSynth())
    s.add_clip("t1", PatternClip(pattern=pat, start_beat=0.0))
    tl = Timeline(bpm=120.0)
    s._render_midi_cache = {}
    s._render_midi_cache_lock = threading.Lock()
    barrier = threading.Barrier(4)

    def _midi_worker(_i: int):
        barrier.wait()
        return s._resolve_track_midi_events(s.tracks["t1"], tl, total_beats=4.0)

    try:
        with ThreadPoolExecutor(max_workers=4) as ex:
            res = list(ex.map(_midi_worker, range(4)))
        assert len(res) == 4
        assert all(len(r[0]) == 1 for r in res)
    finally:
        s._render_midi_cache = None
        s._render_midi_cache_lock = None

    # 2. vocal_dsp._F0_CACHE concurrent hits + evictions
    saved = dict(vocal_dsp._F0_CACHE)
    try:
        with vocal_dsp._F0_CACHE_LOCK:
            vocal_dsp._F0_CACHE.clear()
        b2 = threading.Barrier(4)

        def _f0_worker(idx: int) -> None:
            b2.wait()
            for j in range(30):
                k = (f"k{(idx + j) % 20}".encode(), 100, 80.0, 800.0, 2048, 512, 10)
                with vocal_dsp._F0_CACHE_LOCK:
                    hit = vocal_dsp._F0_CACHE.get(k)
                    if hit is not None:
                        vocal_dsp._F0_CACHE[k] = vocal_dsp._F0_CACHE.pop(k)
                    else:
                        vocal_dsp._F0_CACHE[k] = (
                            np.zeros(10, dtype=np.float64),
                            np.zeros(10, dtype=bool),
                        )
                        if len(vocal_dsp._F0_CACHE) > vocal_dsp._F0_CACHE_MAX_SIZE:
                            vocal_dsp._F0_CACHE.pop(next(iter(vocal_dsp._F0_CACHE)))

        with ThreadPoolExecutor(max_workers=4) as ex:
            list(ex.map(_f0_worker, range(4)))
        assert len(vocal_dsp._F0_CACHE) <= vocal_dsp._F0_CACHE_MAX_SIZE
    finally:
        with vocal_dsp._F0_CACHE_LOCK:
            vocal_dsp._F0_CACHE.clear()
            vocal_dsp._F0_CACHE.update(saved)


def test_warp_stft_and_onset_caches_are_thread_safe_under_concurrent_eviction() -> None:
    """Wave 1 Task 10: _STFT_CACHE and _ONSET_CACHE are lock-protected and _dynamics shares _denormal cache."""
    from vibewhl.core import _denormal, warp
    from vibewhl.fx import _dynamics, effects

    # Verify JIT kernel cache consolidation
    assert _dynamics._get_jit_kernel is _denormal._get_jit_kernel
    assert not hasattr(effects, "_JIT_KERNEL_CACHE")

    saved_stft = dict(warp._STFT_CACHE)
    saved_onset = dict(warp._ONSET_CACHE)
    try:
        with warp._STFT_CACHE_LOCK:
            warp._STFT_CACHE.clear()
        with warp._ONSET_CACHE_LOCK:
            warp._ONSET_CACHE.clear()

        signals = [
            np.vstack(
                [
                    np.sin(
                        2.0
                        * np.pi
                        * (220.0 + i * 25.0)
                        * np.arange(4096, dtype=np.float32)
                        / float(SAMPLE_RATE)
                    ).astype(np.float32)
                ]
                * 2
            )
            for i in range(16)
        ]

        with patch.object(warp, "_ANALYSIS_CACHE_MAX", 4):
            barrier = threading.Barrier(4)

            def _worker(tid: int) -> None:
                barrier.wait()
                for step in range(12):
                    sig = signals[(tid + step) % len(signals)]
                    s_l, s_r = warp._compute_stft_cached(sig, 512, 128)
                    assert s_l.ndim == 2 and s_r.ndim == 2
                    onset_res = warp.detect_onsets_cached(
                        sig, sample_rate=SAMPLE_RATE, hop_length=128
                    )
                    assert isinstance(onset_res, tuple)

            with ThreadPoolExecutor(max_workers=4) as ex:
                list(ex.map(_worker, range(4)))

            with warp._STFT_CACHE_LOCK:
                assert len(warp._STFT_CACHE) <= 4
            with warp._ONSET_CACHE_LOCK:
                assert len(warp._ONSET_CACHE) <= 4
    finally:
        with warp._STFT_CACHE_LOCK:
            warp._STFT_CACHE.clear()
            warp._STFT_CACHE.update(saved_stft)
        with warp._ONSET_CACHE_LOCK:
            warp._ONSET_CACHE.clear()
            warp._ONSET_CACHE.update(saved_onset)
