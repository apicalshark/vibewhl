"""Chainable studio FX wrapping Pedalboard and DawDreamer Faust DSP."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

import dawdreamer as daw
import numpy as np
from pedalboard import (
    Chorus,
    Compressor,
    Delay,
    Distortion,
    Gain,
    HighpassFilter,
    HighShelfFilter,
    LowpassFilter,
    LowShelfFilter,
    PeakFilter,
    Pedalboard,
    Phaser,
    PitchShift,
    Reverb,
)

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.fx import effects as _ext_fx
from vibewhl.fx.reverb import (
    analog_saturate,
    convolve_reverb,
    mono_below_hz,
    ping_pong_delay,
)

_FAUST_DE_ESSER_DSP = """
declare name "deesser";
import("stdfaust.lib");

split_hz = hslider("split_hz", 4500.0, 2000.0, 10000.0, 10.0);
thresh   = hslider("thresh", -24.0, -60.0, 0.0, 0.5);
ratio    = hslider("ratio", 6.0, 1.0, 20.0, 0.1);
att      = hslider("attack", 0.002, 0.0005, 0.05, 0.0005);
rel      = hslider("release", 0.04, 0.005, 0.25, 0.005);

deess_ch(x) = low + high_comp
with {
    low = x : fi.lowpass(2, split_hz);
    high = x - low;
    gain = high : co.compression_gain_mono(ratio, thresh, att, rel);
    high_comp = high * gain;
};

process = deess_ch, deess_ch;
"""


def _run_faust_de_esser(
    buf: AudioBuffer,
    freq_hz: float,
    threshold_db: float,
    ratio: float,
    attack_ms: float,
    release_ms: float,
) -> AudioBuffer:
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)

    # Set crossover slightly below target sibilance frequency so target sits cleanly in high band.
    split_hz = float(np.clip(freq_hz * 0.65, 2000.0, 10000.0))

    from vibewhl.core.faust_util import make_faust_processor_quiet

    engine = daw.RenderEngine(SAMPLE_RATE, 512)
    playback = engine.make_playback_processor("in", buf.data)
    deess = make_faust_processor_quiet(engine, "deesser")
    deess.set_dsp_string(_FAUST_DE_ESSER_DSP)
    deess.compile()

    params = {
        "split_hz": split_hz,
        "thresh": float(threshold_db),
        "ratio": float(ratio),
        "attack": float(attack_ms) / 1000.0,
        "release": float(release_ms) / 1000.0,
    }
    for desc in deess.get_parameters_description():
        name = desc["name"]
        for key, val in params.items():
            if name.endswith(f"/{key}"):
                deess.set_parameter(name, val)

    engine.load_graph([(playback, []), (deess, ["in"])])
    engine.render(buf.duration_seconds)
    out = engine.get_audio().astype(np.float32)
    return AudioBuffer(out).pad_or_trim(buf.num_samples)


class FXChain:
    """Fluent, ordered studio FX chain operating on canonical AudioBuffers."""

    def __init__(self) -> None:
        # Each stage is either a pedalboard Plugin or a Callable[[AudioBuffer], AudioBuffer]
        self._stages: list[Any] = []

    def add_plugin(self, plugin: Any) -> FXChain:
        self._stages.append(plugin)
        return self

    def add_stage(self, fn: Callable[[AudioBuffer], AudioBuffer]) -> FXChain:
        self._stages.append(fn)
        return self

    def highpass(self, cutoff_hz: float = 80.0) -> FXChain:
        return self.add_plugin(HighpassFilter(cutoff_frequency_hz=cutoff_hz))

    def lowpass(self, cutoff_hz: float = 16000.0) -> FXChain:
        return self.add_plugin(LowpassFilter(cutoff_frequency_hz=cutoff_hz))

    def peak_eq(self, cutoff_hz: float, gain_db: float, q: float = 1.0) -> FXChain:
        return self.add_plugin(PeakFilter(cutoff_frequency_hz=cutoff_hz, gain_db=gain_db, q=q))

    def low_shelf(self, cutoff_hz: float, gain_db: float, q: float = 0.707) -> FXChain:
        return self.add_plugin(LowShelfFilter(cutoff_frequency_hz=cutoff_hz, gain_db=gain_db, q=q))

    def high_shelf(self, cutoff_hz: float, gain_db: float, q: float = 0.707) -> FXChain:
        return self.add_plugin(HighShelfFilter(cutoff_frequency_hz=cutoff_hz, gain_db=gain_db, q=q))

    def compressor(
        self,
        threshold_db: float = -18.0,
        ratio: float = 3.5,
        attack_ms: float = 8.0,
        release_ms: float = 90.0,
    ) -> FXChain:
        return self.add_plugin(
            Compressor(
                threshold_db=threshold_db,
                ratio=ratio,
                attack_ms=attack_ms,
                release_ms=release_ms,
            )
        )

    def chorus(
        self,
        rate_hz: float = 1.0,
        depth: float = 0.2,
        mix: float = 0.2,
    ) -> FXChain:
        return self.add_plugin(Chorus(rate_hz=rate_hz, depth=depth, mix=mix))

    def delay(
        self,
        delay_seconds: float = 0.25,
        feedback: float = 0.25,
        mix: float = 0.15,
    ) -> FXChain:
        return self.add_plugin(Delay(delay_seconds=delay_seconds, feedback=feedback, mix=mix))

    def reverb(
        self,
        room_size: float = 0.5,
        damping: float = 0.5,
        wet_level: float = 0.25,
        dry_level: float = 0.85,
        width: float = 1.0,
    ) -> FXChain:
        return self.add_plugin(
            Reverb(
                room_size=room_size,
                damping=damping,
                wet_level=wet_level,
                dry_level=dry_level,
                width=width,
            )
        )

    def distortion(self, drive_db: float = 12.0) -> FXChain:
        return self.add_plugin(Distortion(drive_db=drive_db))

    def gain(self, gain_db: float = 0.0) -> FXChain:
        return self.add_plugin(Gain(gain_db=gain_db))

    def pitch_shift(self, semitones: float = 0.0) -> FXChain:
        return self.add_plugin(PitchShift(semitones=semitones))

    def de_esser(
        self,
        freq_hz: float = 6500.0,
        threshold_db: float = -24.0,
        ratio: float = 6.0,
        attack_ms: float = 2.0,
        release_ms: float = 40.0,
    ) -> FXChain:
        """Split-band Faust de-esser attenuating sibilance while preserving low/mid body."""
        return self.add_stage(
            lambda b: _run_faust_de_esser(
                b,
                freq_hz=freq_hz,
                threshold_db=threshold_db,
                ratio=ratio,
                attack_ms=attack_ms,
                release_ms=release_ms,
            )
        )

    def convolution_reverb(
        self,
        preset: str = "concert_hall",
        *,
        wet: float = 0.28,
        dry: float = 1.0,
        rt60_sec: float | None = None,
        pre_delay_ms: float | None = None,
        hp_hz: float = 250.0,
        lp_hz: float = 7500.0,
        ir_path: str | Path | None = None,
    ) -> FXChain:
        """True stereo convolution reverb with Abbey Road wet-return filtering."""
        return self.add_stage(
            lambda b: convolve_reverb(
                b,
                preset=preset,
                wet=wet,
                dry=dry,
                rt60_sec=rt60_sec,
                pre_delay_ms=pre_delay_ms,
                hp_hz=hp_hz,
                lp_hz=lp_hz,
                ir_path=ir_path,
            )
        )

    def mono_below(self, cutoff_hz: float = 120.0) -> FXChain:
        """Collapse low frequencies below `cutoff_hz` to mono for tight sub phase coherence."""
        return self.add_stage(lambda b: mono_below_hz(b, cutoff_hz=cutoff_hz))

    def stereo_width(self, width: float = 1.2) -> FXChain:
        """Adjust Mid/Side stereo width (`0.0`=mono, `1.0`=original, `1.5`=wide)."""
        return self.add_stage(lambda b: b.apply_width(width))

    def saturate(self, drive_db: float = 6.0, mix: float = 0.35) -> FXChain:
        """Warm analog soft-clipping saturation with dry/wet blend."""
        return self.add_stage(lambda b: analog_saturate(b, drive_db=drive_db, mix=mix))

    def ping_pong_delay(
        self,
        delay_seconds: float = 0.375,
        feedback: float = 0.32,
        mix: float = 0.22,
        hp_hz: float = 300.0,
        lp_hz: float = 5500.0,
    ) -> FXChain:
        """Filtered stereo ping-pong delay."""
        return self.add_stage(
            lambda b: ping_pong_delay(
                b,
                delay_seconds=delay_seconds,
                feedback=feedback,
                mix=mix,
                hp_hz=hp_hz,
                lp_hz=lp_hz,
            )
        )

    def tempo_delay(
        self,
        note: str = "8n.",
        bpm: float = 120.0,
        *,
        feedback: float = 0.35,
        ping_pong: bool = True,
        mix: float = 0.25,
    ) -> FXChain:
        """Tempo-synced delay using vibewhl note notation (`'8n.'`, `'16n'`, `'4n'`)."""
        sec = _ext_fx.note_value_to_seconds(note, bpm)
        if ping_pong:
            return self.ping_pong_delay(delay_seconds=sec, feedback=feedback, mix=mix)
        return self.delay(delay_seconds=sec, feedback=feedback, mix=mix)

    def eq3(
        self,
        low_db: float = 0.0,
        mid_db: float = 0.0,
        high_db: float = 0.0,
        *,
        low_hz: float = 250.0,
        high_hz: float = 3500.0,
    ) -> FXChain:
        """3-band EQ with adjustable crossover points (vibewhl `eq` / crossover EQ)."""
        mid_hz = float(np.sqrt(max(20.0, low_hz) * max(100.0, high_hz)))
        return (
            self.low_shelf(low_hz, low_db)
            .peak_eq(mid_hz, mid_db, q=0.7)
            .high_shelf(high_hz, high_db)
        )

    def phaser(
        self,
        rate_hz: float = 0.5,
        depth: float = 0.6,
        feedback: float = 0.35,
        mix: float = 0.5,
    ) -> FXChain:
        """Sweeping notch phaser (vibewhl `phaser`)."""
        return self.add_plugin(Phaser(rate_hz=rate_hz, depth=depth, feedback=feedback, mix=mix))

    def bitcrusher(
        self,
        bits: float = 8.0,
        sample_rate_div: int = 1,
        mix: float = 0.5,
    ) -> FXChain:
        """Bit-depth and sample-rate crusher (vibewhl `bitcrusher` / bitcrush)."""
        return self.add_stage(
            lambda b: _ext_fx.bitcrusher(b, bits=bits, sample_rate_div=sample_rate_div, mix=mix)
        )

    def tremolo(
        self,
        rate_hz: float = 4.0,
        depth: float = 0.5,
        stereo_phase_deg: float = 0.0,
    ) -> FXChain:
        """Amplitude tremolo (vibewhl `tremolo`)."""
        return self.add_stage(
            lambda b: _ext_fx.tremolo(
                b, rate_hz=rate_hz, depth=depth, stereo_phase_deg=stereo_phase_deg
            )
        )

    def flanger(
        self,
        rate_hz: float = 0.4,
        depth_ms: float = 3.0,
        delay_ms: float = 2.0,
        feedback: float = 0.35,
        mix: float = 0.5,
    ) -> FXChain:
        """Stereo flanger (stereo flanger)."""
        return self.add_stage(
            lambda b: _ext_fx.flanger(
                b,
                rate_hz=rate_hz,
                depth_ms=depth_ms,
                delay_ms=delay_ms,
                feedback=feedback,
                mix=mix,
            )
        )

    def lofi(
        self,
        wow: float = 0.35,
        tone: float = 0.45,
        noise: float = 0.15,
        mix: float = 1.0,
    ) -> FXChain:
        """Vintage tape wobble + band-limiting + vinyl noise (vibewhl `lofi`)."""
        return self.add_stage(
            lambda b: _ext_fx.lofi(b, wow=wow, tone=tone, noise=noise, mix=mix)
        )

    def resonant_filter(
        self,
        mode: Literal["lowpass", "highpass", "bandpass"] = "lowpass",
        cutoff_hz: float = 1200.0,
        q: float = 1.5,
    ) -> FXChain:
        """Resonant LP/HP/BP filter (vibewhl `filter` / dual filter)."""
        return self.add_stage(
            lambda b: _ext_fx.resonant_filter(b, mode=mode, cutoff_hz=cutoff_hz, q=q)
        )

    def bass_booster(
        self,
        freq_hz: float = 100.0,
        gain_db: float = 6.0,
        ratio: float = 2.0,
    ) -> FXChain:
        """Low-band harmonic bass booster (bass booster)."""
        return self.add_stage(
            lambda b: _ext_fx.bass_booster(b, freq_hz=freq_hz, gain_db=gain_db, ratio=ratio)
        )

    def waveshaper(
        self,
        drive: float = 0.5,
        mode: Literal["tanh", "fold", "hard", "asym"] = "tanh",
        mix: float = 1.0,
    ) -> FXChain:
        """Non-linear waveshaper distortion (waveshaper)."""
        return self.add_stage(
            lambda b: _ext_fx.waveshaper(b, drive=drive, mode=mode, mix=mix)
        )

    def slew_distortion(
        self,
        max_slew: float = 0.15,
        drive: float = 1.5,
        mix: float = 1.0,
    ) -> FXChain:
        """Slew-rate limiter distortion (slew distortion)."""
        return self.add_stage(
            lambda b: _ext_fx.slew_distortion(b, max_slew=max_slew, drive=drive, mix=mix)
        )

    def lomm(
        self,
        depth: float = 0.5,
        low_hz: float = 200.0,
        high_hz: float = 2500.0,
        up_ratio: float = 4.0,
        down_ratio: float = 4.0,
    ) -> FXChain:
        """upward/downward 3-band upward/downward multiband dynamics (multiband dynamics)."""
        return self.add_stage(
            lambda b: _ext_fx.lomm(
                b,
                depth=depth,
                low_hz=low_hz,
                high_hz=high_hz,
                up_ratio=up_ratio,
                down_ratio=down_ratio,
            )
        )

    def dispersion(
        self,
        freq_hz: float = 800.0,
        stages: int = 8,
        amount: float = 0.7,
    ) -> FXChain:
        """Cascaded allpass phase disperser (allpass dispersion)."""
        return self.add_stage(
            lambda b: _ext_fx.dispersion(b, freq_hz=freq_hz, stages=stages, amount=amount)
        )

    def frequency_shifter(
        self,
        shift_hz: float = 5.0,
        mix: float = 0.5,
    ) -> FXChain:
        """Single-sideband Hilbert frequency shifter (SSB frequency shifter)."""
        return self.add_stage(
            lambda b: _ext_fx.frequency_shifter(b, shift_hz=shift_hz, mix=mix)
        )

    def stereo_matrix(
        self,
        ll: float = 1.0,
        lr: float = 0.0,
        rl: float = 0.0,
        rr: float = 1.0,
    ) -> FXChain:
        """2x2 stereo channel routing matrix (stereo matrix)."""
        return self.add_stage(
            lambda b: _ext_fx.stereo_matrix(b, ll=ll, lr=lr, rl=rl, rr=rr)
        )

    def multitap_echo(
        self,
        taps_ms: Sequence[float] = (120.0, 240.0, 360.0),
        gains: Sequence[float] = (0.5, 0.35, 0.2),
        mix: float = 0.3,
    ) -> FXChain:
        """Multi-tap stereo delay (multitap echo)."""
        return self.add_stage(
            lambda b: _ext_fx.multitap_echo(b, taps_ms=taps_ms, gains=gains, mix=mix)
        )

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Process `buf` through all stages in order."""
        if not self._stages or buf.num_samples == 0:
            return AudioBuffer(buf.data.copy())

        current = buf
        pb_batch: list[Any] = []

        def _flush_pb() -> None:
            nonlocal current, pb_batch
            if pb_batch:
                board = Pedalboard(pb_batch)
                out = board(current.data, SAMPLE_RATE).astype(np.float32)
                current = AudioBuffer(out).pad_or_trim(current.num_samples)
                pb_batch = []

        for stage in self._stages:
            if callable(stage) and not hasattr(stage, "process"):
                _flush_pb()
                current = stage(current)
            else:
                pb_batch.append(stage)

        _flush_pb()
        return current

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)
