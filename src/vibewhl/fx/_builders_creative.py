"""Fluent FXChain stage builder methods (part 2)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Annotated, Literal

if TYPE_CHECKING:
    from vibewhl.core.automation import AutomationLane
    from vibewhl.core.timeline import Timeline
import numpy as np
from pedalboard import (
    Delay,
    HighShelfFilter,
    LowShelfFilter,
    PeakFilter,
    Phaser,
)

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.params import Param
from vibewhl.fx import effects as _ext_fx
from vibewhl.fx import racks as _racks
from vibewhl.fx._pedalboard import run_pedalboard
from vibewhl.fx.reverb import (
    analog_saturate,
    ping_pong_delay,
)
from vibewhl.fx.validation import (
    validate_bpm,
    validate_drive_db,
    validate_hz,
    validate_range,
    validate_time,
)

if TYPE_CHECKING:
    from vibewhl.fx.chain import FXChain


class _FXBuilders1Mixin:
    """Mixin providing fluent FXChain stage builder methods."""

    def haas_delay(
        self,
        delay_ms: float = 12.0,
        *,
        channel: Literal["left", "right"] = "right",
        mix: float = 1.0,
    ) -> FXChain:
        """Haas stereo widening delay (0.1..40.0 ms) with fractional-sample interpolation."""
        return self.add_stage(
            lambda b: _racks.haas_delay(b, delay_ms=delay_ms, channel=channel, mix=mix)
        )

    def channel_utility(
        self,
        *,
        dc_block: bool = False,
        swap_lr: bool = False,
        mono: bool = False,
        invert_left: bool = False,
        invert_right: bool = False,
        gain_db: float = 0.0,
    ) -> FXChain:
        """Channel utility: 10 Hz DC blocker, L/R swap, phase invert, mono sum, and trim gain."""
        return self.add_stage(
            lambda b: _racks.channel_utility(
                b,
                dc_block=dc_block,
                swap_lr=swap_lr,
                mono=mono,
                invert_left=invert_left,
                invert_right=invert_right,
                gain_db=gain_db,
            )
        )

    def saturate(
        self,
        drive_db: Annotated[
            float, Param(unit="dB", description="Saturation drive gain")
        ] = 6.0,
        mix: Annotated[
            float,
            Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet saturation mix"),
        ] = 0.35,
        oversample: Annotated[
            int,
            Param(min=1, max=8, unit="x", description="Nonlinear oversampling factor"),
        ] = 4,
    ) -> FXChain:
        """Warm analog soft-clipping saturation with dry/wet blend."""
        drive_db = validate_drive_db("drive_db", drive_db)
        mix = validate_range("mix", mix, min_value=0.0, max_value=1.0)
        return self.add_stage(
            lambda b: analog_saturate(
                b, drive_db=drive_db, mix=mix, oversample=oversample
            )
        )

    def ping_pong_delay(
        self,
        delay_seconds: Annotated[
            float, Param(min=0.0, unit="s", description="Delay time per tap")
        ] = 0.375,
        feedback: Annotated[
            float,
            Param(
                min=0.0,
                max=0.85,
                unit="ratio",
                description="Cross-channel feedback amount",
            ),
        ] = 0.32,
        mix: Annotated[
            float,
            Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet delay mix"),
        ] = 0.22,
        hp_hz: Annotated[
            float,
            Param(
                min=20.0,
                max=21600.0,
                unit="Hz",
                description="Wet high-pass filter frequency",
            ),
        ] = 300.0,
        lp_hz: Annotated[
            float,
            Param(
                min=20.0,
                max=21600.0,
                unit="Hz",
                description="Wet low-pass filter frequency",
            ),
        ] = 5500.0,
    ) -> FXChain:
        """Filtered stereo ping-pong delay."""
        delay_seconds = validate_time(
            "delay_seconds", delay_seconds, allow_zero=False, unit="s"
        )
        feedback = validate_range("feedback", feedback, min_value=0.0, max_value=1.0)
        mix = validate_range("mix", mix, min_value=0.0, max_value=1.0)
        hp_hz = validate_hz("hp_hz", hp_hz, allow_zero=True)
        lp_hz = validate_hz("lp_hz", lp_hz, allow_zero=False)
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
        bpm: Annotated[
            float, Param(min=1.0, unit="BPM", description="Tempo in beats per minute")
        ] = 120.0,
        *,
        feedback: Annotated[
            float,
            Param(min=0.0, max=0.85, unit="ratio", description="Delay feedback amount"),
        ] = 0.35,
        ping_pong: bool = True,
        mix: Annotated[
            float,
            Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet delay mix"),
        ] = 0.25,
    ) -> FXChain:
        """Tempo-synced delay using vibewhl note notation (`'8n.'`, `'16n'`, `'4n'`)."""
        sec = _ext_fx.note_value_to_seconds(note, bpm)
        if ping_pong:
            return self.add_stage(
                lambda b: ping_pong_delay(
                    b, delay_seconds=sec, feedback=feedback, mix=mix
                ),
                name="tempo_delay",
            )
        return self.add_plugin(
            Delay(delay_seconds=sec, feedback=feedback, mix=mix),
            name="tempo_delay",
        )

    def eq3(
        self,
        low_db: Annotated[
            float, Param(unit="dB", description="Low band shelf gain")
        ] = 0.0,
        mid_db: Annotated[
            float, Param(unit="dB", description="Mid band peaking gain")
        ] = 0.0,
        high_db: Annotated[
            float, Param(unit="dB", description="High band shelf gain")
        ] = 0.0,
        *,
        low_hz: Annotated[
            float,
            Param(min=20.0, unit="Hz", description="Low-band crossover frequency"),
        ] = 250.0,
        high_hz: Annotated[
            float,
            Param(min=100.0, unit="Hz", description="High-band crossover frequency"),
        ] = 3500.0,
    ) -> FXChain:
        """3-band EQ with adjustable crossover points (vibewhl `eq` / crossover EQ)."""
        low_hz_f = float(low_hz)
        high_hz_f = float(high_hz)
        mid_hz = float(np.sqrt(max(20.0, low_hz_f) * max(100.0, high_hz_f)))
        board = [
            LowShelfFilter(
                cutoff_frequency_hz=low_hz_f, gain_db=float(low_db), q=0.707
            ),
            PeakFilter(cutoff_frequency_hz=mid_hz, gain_db=float(mid_db), q=0.7),
            HighShelfFilter(
                cutoff_frequency_hz=high_hz_f, gain_db=float(high_db), q=0.707
            ),
        ]

        def _run_eq3(buf: AudioBuffer) -> AudioBuffer:
            if buf.num_samples == 0:
                return AudioBuffer.silence(0)
            out = run_pedalboard(board, buf.data, SAMPLE_RATE)
            return AudioBuffer(out).pad_or_trim(buf.num_samples)

        return self.add_stage(_run_eq3, name="eq3")

    def phaser(
        self,
        rate_hz: Annotated[
            float, Param(min=0.0, unit="Hz", description="Phaser LFO modulation rate")
        ] = 0.5,
        depth: Annotated[
            float,
            Param(
                min=0.0, max=1.0, unit="ratio", description="Phaser modulation depth"
            ),
        ] = 0.6,
        feedback: Annotated[
            float,
            Param(
                min=-1.0, max=1.0, unit="ratio", description="Phaser feedback resonance"
            ),
        ] = 0.35,
        mix: Annotated[
            float,
            Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet phaser mix"),
        ] = 0.5,
    ) -> FXChain:
        """Sweeping notch phaser (vibewhl `phaser`)."""
        rate_hz = validate_hz("rate_hz", rate_hz, allow_zero=True)
        depth = validate_range("depth", depth, min_value=0.0, max_value=1.0)
        feedback = validate_range("feedback", feedback, min_value=-1.0, max_value=1.0)
        mix = validate_range("mix", mix, min_value=0.0, max_value=1.0)
        return self.add_plugin(
            Phaser(rate_hz=rate_hz, depth=depth, feedback=feedback, mix=mix)
        )

    def bitcrusher(
        self,
        bits: Annotated[
            float,
            Param(min=1.0, max=16.0, unit="bits", description="Quantization bit depth"),
        ] = 8.0,
        sample_rate_div: Annotated[
            int, Param(min=1, unit="x", description="Sample-and-hold decimation factor")
        ] = 1,
        mix: Annotated[
            float, Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet mix")
        ] = 0.5,
    ) -> FXChain:
        """Bit-depth and sample-rate crusher (vibewhl `bitcrusher` / bitcrush)."""
        return self.add_stage(
            lambda b: _ext_fx.bitcrusher(
                b, bits=bits, sample_rate_div=sample_rate_div, mix=mix
            )
        )

    def tremolo(
        self,
        rate_hz: Annotated[
            float, Param(min=0.0, unit="Hz", description="Tremolo LFO rate")
        ] = 4.0,
        depth: Annotated[
            float,
            Param(
                min=0.0, max=1.0, unit="ratio", description="Amplitude modulation depth"
            ),
        ] = 0.5,
        stereo_phase_deg: Annotated[
            float, Param(unit="deg", description="L/R LFO phase offset in degrees")
        ] = 0.0,
    ) -> FXChain:
        """Amplitude tremolo (vibewhl `tremolo`)."""
        return self.add_stage(
            lambda b: _ext_fx.tremolo(
                b, rate_hz=rate_hz, depth=depth, stereo_phase_deg=stereo_phase_deg
            )
        )

    def flanger(
        self,
        rate_hz: Annotated[
            float, Param(min=0.0, unit="Hz", description="Flanger LFO rate")
        ] = 0.4,
        depth_ms: Annotated[
            float, Param(min=0.0, unit="ms", description="Delay sweep depth")
        ] = 3.0,
        delay_ms: Annotated[
            float, Param(min=0.0, unit="ms", description="Base comb delay time")
        ] = 2.0,
        feedback: Annotated[
            float,
            Param(
                min=-0.85, max=0.85, unit="ratio", description="Comb feedback amount"
            ),
        ] = 0.35,
        mix: Annotated[
            float,
            Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet flanger mix"),
        ] = 0.5,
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
        wow: Annotated[
            float,
            Param(
                min=0.0, max=1.0, unit="ratio", description="Tape pitch-wobble depth"
            ),
        ] = 0.35,
        tone: Annotated[
            float,
            Param(
                min=0.0,
                max=1.0,
                unit="ratio",
                description="Low-pass brightness control",
            ),
        ] = 0.45,
        noise: Annotated[
            float,
            Param(
                min=0.0, max=1.0, unit="ratio", description="Vinyl hiss/crackle amount"
            ),
        ] = 0.15,
        mix: Annotated[
            float, Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet lofi mix")
        ] = 1.0,
        seed: int = 1337,
    ) -> FXChain:
        """Vintage tape wobble + band-limiting + vinyl noise (vibewhl `lofi`)."""
        return self.add_stage(
            lambda b: _ext_fx.lofi(
                b, wow=wow, tone=tone, noise=noise, mix=mix, seed=seed
            )
        )

    def resonant_filter(
        self,
        mode: Literal["lowpass", "highpass", "bandpass"] = "lowpass",
        cutoff_hz: Annotated[
            float,
            Param(
                min=25.0, max=21600.0, unit="Hz", description="Filter cutoff frequency"
            ),
        ] = 1200.0,
        q: Annotated[
            float, Param(min=0.1, max=18.0, unit="Q", description="Filter resonance Q")
        ] = 1.5,
    ) -> FXChain:
        """Resonant LP/HP/BP filter (vibewhl `filter` / dual filter)."""
        _ext_fx.validate_resonant_filter_params(mode=mode, cutoff_hz=cutoff_hz, q=q)
        return self.add_stage(
            lambda b: _ext_fx.resonant_filter(b, mode=mode, cutoff_hz=cutoff_hz, q=q)
        )

    def bass_booster(
        self,
        freq_hz: Annotated[
            float,
            Param(
                min=30.0, max=400.0, unit="Hz", description="Low-band cutoff frequency"
            ),
        ] = 100.0,
        gain_db: Annotated[
            float, Param(unit="dB", description="Low-band boost gain")
        ] = 6.0,
        ratio: Annotated[
            float, Param(min=0.0, unit="ratio", description="Harmonic saturation ratio")
        ] = 2.0,
    ) -> FXChain:
        """Low-band harmonic bass booster (bass booster)."""
        return self.add_stage(
            lambda b: _ext_fx.bass_booster(
                b, freq_hz=freq_hz, gain_db=gain_db, ratio=ratio
            )
        )

    def waveshaper(
        self,
        drive: Annotated[
            float,
            Param(
                min=0.0, max=2.0, unit="ratio", description="Waveshaper drive amount"
            ),
        ] = 0.5,
        mode: Literal["tanh", "fold", "hard", "asym"] = "tanh",
        mix: Annotated[
            float, Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet mix")
        ] = 1.0,
        oversample: Annotated[
            int,
            Param(min=1, max=8, unit="x", description="Nonlinear oversampling factor"),
        ] = 4,
    ) -> FXChain:
        """Non-linear waveshaper distortion (waveshaper)."""
        _ext_fx.validate_waveshaper_params(mode=mode)
        return self.add_stage(
            lambda b: _ext_fx.waveshaper(
                b, drive=drive, mode=mode, mix=mix, oversample=oversample
            )
        )

    def slew_distortion(
        self,
        max_slew: Annotated[
            float,
            Param(
                min=0.002,
                max=2.0,
                unit="amplitude/sample",
                description="Maximum sample-to-sample delta",
            ),
        ] = 0.15,
        drive: Annotated[
            float, Param(min=0.0, unit="ratio", description="Input drive multiplier")
        ] = 1.5,
        mix: Annotated[
            float, Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet mix")
        ] = 1.0,
        oversample: Annotated[
            int,
            Param(min=1, max=8, unit="x", description="Nonlinear oversampling factor"),
        ] = 4,
    ) -> FXChain:
        """Slew-rate limiter distortion (slew distortion)."""
        return self.add_stage(
            lambda b: _ext_fx.slew_distortion(
                b, max_slew=max_slew, drive=drive, mix=mix, oversample=oversample
            )
        )

    def lomm(
        self,
        depth: Annotated[
            float | None,
            Param(min=0.0, max=1.0, unit="ratio", description="Multiband OTT depth"),
        ] = None,
        low_hz: Annotated[
            float,
            Param(
                min=50.0,
                max=800.0,
                unit="Hz",
                description="Low-mid crossover frequency",
            ),
        ] = 200.0,
        high_hz: Annotated[
            float,
            Param(
                min=100.0,
                max=12000.0,
                unit="Hz",
                description="Mid-high crossover frequency",
            ),
        ] = 2500.0,
        up_ratio: Annotated[
            float, Param(min=1.0, unit="ratio", description="Upward compression ratio")
        ] = 4.0,
        down_ratio: Annotated[
            float,
            Param(min=1.0, unit="ratio", description="Downward compression ratio"),
        ] = 4.0,
        *,
        mix: Annotated[
            float | None,
            Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet OTT mix"),
        ] = None,
    ) -> FXChain:
        """upward/downward 3-band upward/downward multiband dynamics (multiband dynamics)."""
        if mix is not None and depth is not None:
            raise ValueError(
                "FXChain.lomm: cannot specify both 'mix' and legacy 'depth' parameters"
            )
        return self.add_stage(
            lambda b: _ext_fx.lomm(
                b,
                depth=depth,
                mix=mix,
                low_hz=low_hz,
                high_hz=high_hz,
                up_ratio=up_ratio,
                down_ratio=down_ratio,
            )
        )

    def dispersion(
        self,
        freq_hz: Annotated[
            float,
            Param(
                min=40.0, max=21600.0, unit="Hz", description="Allpass center frequency"
            ),
        ] = 800.0,
        stages: Annotated[
            int,
            Param(
                min=1, unit="stages", description="Number of cascaded allpass stages"
            ),
        ] = 8,
        amount: Annotated[
            float | None,
            Param(
                min=0.0,
                max=0.99,
                unit="ratio",
                description="Allpass feedback/dispersion amount",
            ),
        ] = None,
        *,
        mix: Annotated[
            float | None,
            Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet mix"),
        ] = None,
    ) -> FXChain:
        """Cascaded allpass phase disperser (allpass dispersion)."""
        if mix is not None and amount is not None:
            raise ValueError(
                "FXChain.dispersion: cannot specify both 'mix' and legacy 'amount' parameters"
            )
        return self.add_stage(
            lambda b: _ext_fx.dispersion(
                b, freq_hz=freq_hz, stages=stages, amount=amount, mix=mix
            )
        )

    def frequency_shifter(
        self,
        shift_hz: Annotated[
            float, Param(unit="Hz", description="Linear frequency shift in Hz")
        ] = 5.0,
        mix: Annotated[
            float, Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet mix")
        ] = 0.5,
    ) -> FXChain:
        """Single-sideband Hilbert frequency shifter (SSB frequency shifter)."""
        return self.add_stage(
            lambda b: _ext_fx.frequency_shifter(b, shift_hz=shift_hz, mix=mix)
        )

    def stereo_matrix(
        self,
        ll: Annotated[
            float, Param(unit="gain", description="Left-to-left routing gain")
        ] = 1.0,
        lr: Annotated[
            float, Param(unit="gain", description="Right-to-left routing gain")
        ] = 0.0,
        rl: Annotated[
            float, Param(unit="gain", description="Left-to-right routing gain")
        ] = 0.0,
        rr: Annotated[
            float, Param(unit="gain", description="Right-to-right routing gain")
        ] = 1.0,
    ) -> FXChain:
        """2x2 stereo channel routing matrix (stereo matrix)."""
        return self.add_stage(
            lambda b: _ext_fx.stereo_matrix(b, ll=ll, lr=lr, rl=rl, rr=rr)
        )

    def multitap_echo(
        self,
        taps_ms: Sequence[float] = (120.0, 240.0, 360.0),
        gains: Sequence[float] = (0.5, 0.35, 0.2),
        mix: Annotated[
            float, Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet echo mix")
        ] = 0.3,
    ) -> FXChain:
        """Multi-tap stereo delay (multitap echo)."""
        return self.add_stage(
            lambda b: _ext_fx.multitap_echo(b, taps_ms=taps_ms, gains=gains, mix=mix)
        )

    def auto_pan(
        self,
        *,
        bpm: Annotated[
            float | None,
            Param(
                min=1.0, unit="BPM", description="Optional tempo for note-synced pan"
            ),
        ] = None,
        note: str = "2n",
        rate_hz: Annotated[
            float | None,
            Param(min=0.0, unit="Hz", description="Optional free-running LFO rate"),
        ] = None,
        depth: Annotated[
            float,
            Param(min=0.0, max=1.0, unit="ratio", description="Stereo panning depth"),
        ] = 0.85,
        phase_deg: Annotated[
            float, Param(unit="deg", description="Initial LFO phase in degrees")
        ] = 0.0,
    ) -> FXChain:
        """Tempo-synced stereo pendulum auto-panner."""
        if rate_hz is None:
            _ext_fx.note_value_to_seconds(note, float(bpm or 120.0))
        elif not np.isfinite(float(rate_hz)) or float(rate_hz) <= 0.0:
            raise ValueError(f"auto_pan rate_hz must be > 0, got {rate_hz!r}")
        return self.add_stage(
            lambda b: _ext_fx.auto_pan(
                b, bpm=bpm, note=note, rate_hz=rate_hz, depth=depth, phase_deg=phase_deg
            )
        )

    def tape_stop(
        self,
        *,
        start_sec: Annotated[
            float | None,
            Param(min=0.0, unit="s", description="Brake start time in seconds"),
        ] = None,
        duration_sec: Annotated[
            float | None,
            Param(min=0.0, unit="s", description="Brake duration in seconds"),
        ] = None,
        start_beat: Annotated[
            float | None,
            Param(min=0.0, unit="beats", description="Brake start time in beats"),
        ] = None,
        duration_beats: Annotated[
            float | None,
            Param(min=0.0, unit="beats", description="Brake duration in beats"),
        ] = None,
        timeline: Timeline | None = None,
        curve: Annotated[
            float,
            Param(min=0.1, unit="exponent", description="Deceleration curve exponent"),
        ] = 2.0,
        mute_after: bool = False,
        silence_after_beats: Annotated[
            float,
            Param(
                min=0.0, unit="beats", description="Silence gap after brake in beats"
            ),
        ] = 0.0,
        silence_after_sec: Annotated[
            float,
            Param(min=0.0, unit="s", description="Silence gap after brake in seconds"),
        ] = 0.0,
    ) -> FXChain:
        """Vinyl brake / tape power-off pitch-down halt."""
        _ext_fx.validate_tape_stop_params(
            start_sec=start_sec,
            duration_sec=duration_sec,
            start_beat=start_beat,
            duration_beats=duration_beats,
            timeline=timeline,
            curve=curve,
            silence_after_beats=silence_after_beats,
            silence_after_sec=silence_after_sec,
        )
        return self.add_stage(
            lambda b: _ext_fx.tape_stop(
                b,
                start_sec=start_sec,
                duration_sec=duration_sec,
                start_beat=start_beat,
                duration_beats=duration_beats,
                timeline=timeline,
                curve=curve,
                mute_after=mute_after,
                silence_after_beats=silence_after_beats,
                silence_after_sec=silence_after_sec,
            )
        )

    def stutter_glitch(
        self,
        *,
        start_beat: Annotated[
            float, Param(min=0.0, unit="beats", description="Stutter window start beat")
        ],
        duration_beats: Annotated[
            float,
            Param(
                min=0.0, unit="beats", description="Stutter window duration in beats"
            ),
        ],
        timeline: Timeline,
        slice_note: str = "16n",
        accelerate: bool = False,
        bits: Annotated[
            float,
            Param(
                min=1.0,
                max=16.0,
                unit="bits",
                description="Bitcrush quantization depth",
            ),
        ] = 6.0,
        sample_rate_div: Annotated[
            int, Param(min=1, unit="x", description="Sample-rate decimation factor")
        ] = 4,
        mix: Annotated[
            float,
            Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet stutter mix"),
        ] = 1.0,
    ) -> FXChain:
        """Glitch / bitcrush stutter fill within a beat window."""
        _ext_fx.note_value_to_seconds(slice_note, timeline.bpm)
        return self.add_stage(
            lambda b: _ext_fx.stutter_glitch(
                b,
                start_beat=start_beat,
                duration_beats=duration_beats,
                timeline=timeline,
                slice_note=slice_note,
                accelerate=accelerate,
                bits=bits,
                sample_rate_div=sample_rate_div,
                mix=mix,
            )
        )

    def trance_gate(
        self,
        *,
        bpm: Annotated[
            float, Param(min=1.0, unit="BPM", description="Tempo in beats per minute")
        ],
        note: str = "16n",
        duty: Annotated[
            float,
            Param(min=0.05, max=0.98, unit="ratio", description="Gate open duty cycle"),
        ] = 0.55,
        depth: Annotated[
            float,
            Param(min=0.0, max=1.0, unit="ratio", description="Gate attenuation depth"),
        ] = 1.0,
        attack_ms: Annotated[
            float, Param(min=0.0, unit="ms", description="Gate attack ramp time")
        ] = 1.5,
        release_ms: Annotated[
            float, Param(min=0.0, unit="ms", description="Gate release ramp time")
        ] = 3.5,
        pattern: Sequence[float] | None = None,
    ) -> FXChain:
        """Tempo-synced rhythmic gate/chopper."""
        bpm = validate_bpm("bpm", bpm)
        duty = validate_range(
            "duty",
            duty,
            min_value=0.0,
            max_value=1.0,
            min_inclusive=False,
            max_inclusive=True,
        )
        depth = validate_range("depth", depth, min_value=0.0, max_value=1.0)
        attack_ms = validate_time("attack_ms", attack_ms, allow_zero=True, unit="ms")
        release_ms = validate_time("release_ms", release_ms, allow_zero=True, unit="ms")
        _ext_fx.note_value_to_seconds(note, bpm)
        return self.add_stage(
            lambda b: _ext_fx.trance_gate(
                b,
                bpm=bpm,
                note=note,
                duty=duty,
                depth=depth,
                attack_ms=attack_ms,
                release_ms=release_ms,
                pattern=pattern,
            )
        )

    def automated_filter(
        self,
        *,
        mode: Literal["lowpass", "highpass", "bandpass"] = "highpass",
        cutoff_lane: AutomationLane,
        timeline: Timeline,
        high_cutoff_lane: AutomationLane | None = None,
        mix_lane: AutomationLane | None = None,
        q: Annotated[
            float, Param(min=0.1, unit="Q", description="Filter resonance Q")
        ] = 1.6,
        order: Annotated[
            int, Param(min=1, unit="order", description="Filter cascade order")
        ] = 2,
        hop: Annotated[
            int, Param(min=1, unit="samples", description="Coefficient update hop size")
        ] = 512,
    ) -> FXChain:
        """Click-free time-varying LP/HP/BP filter sweep driven by AutomationLane(s)."""
        _ext_fx.validate_automated_filter_params(mode=mode)
        return self.add_stage(
            lambda b: _ext_fx.automated_filter(
                b,
                mode=mode,
                cutoff_lane=cutoff_lane,
                timeline=timeline,
                high_cutoff_lane=high_cutoff_lane,
                mix_lane=mix_lane,
                q=q,
                order=order,
                hop=hop,
            )
        )

    def hard_cut(
        self,
        *,
        cut_sec: Annotated[
            float | None,
            Param(min=0.0, unit="s", description="Mute cut point in seconds"),
        ] = None,
        cut_beat: Annotated[
            float | None,
            Param(min=0.0, unit="beats", description="Mute cut point in beats"),
        ] = None,
        timeline: Timeline | None = None,
        fade_ms: Annotated[
            float,
            Param(
                min=0.0,
                unit="ms",
                description="Fade-out ramp duration before digital silence",
            ),
        ] = 15.0,
    ) -> FXChain:
        """Abruptly mute audio (including all reverb/delay tails) to exact digital silence (0.0)."""
        _ext_fx.validate_hard_cut_params(
            cut_sec=cut_sec,
            cut_beat=cut_beat,
            timeline=timeline,
            fade_ms=fade_ms,
        )
        return self.add_stage(
            lambda b: _ext_fx.hard_cut(
                b,
                cut_sec=cut_sec,
                cut_beat=cut_beat,
                timeline=timeline,
                fade_ms=fade_ms,
            )
        )

    def windowed(
        self,
        *,
        start_beat: Annotated[
            float, Param(min=0.0, unit="beats", description="Window start beat")
        ],
        end_beat: Annotated[
            float, Param(min=0.0, unit="beats", description="Window end beat")
        ],
        timeline: Timeline,
        fn: Callable[[AudioBuffer], AudioBuffer],
        fade_ms: Annotated[
            float,
            Param(min=0.0, unit="ms", description="Crossfade duration at window edges"),
        ] = 10.0,
    ) -> FXChain:
        """Apply `fn` (an FXChain or callable) only within `[start_beat, end_beat)`."""
        if not callable(fn):
            raise TypeError(f"windowed() fn must be callable, got {type(fn).__name__}")
        return self.add_stage(
            lambda b: _ext_fx.windowed_fx(
                b,
                start_beat=start_beat,
                end_beat=end_beat,
                timeline=timeline,
                fn=fn,
                fade_ms=fade_ms,
            )
        )

    def dynamic_eq(
        self,
        freq_hz: Annotated[
            float,
            Param(
                min=30.0,
                max=21600.0,
                unit="Hz",
                description="Target band center frequency",
            ),
        ] = 3200.0,
        *,
        q: Annotated[
            float,
            Param(
                min=0.25, max=16.0, unit="Q", description="Band filter quality factor"
            ),
        ] = 1.4,
        threshold_db: Annotated[
            float, Param(unit="dB", description="Band detection threshold")
        ] = -24.0,
        max_cut_db: Annotated[
            float, Param(min=0.0, unit="dB", description="Maximum dynamic attenuation")
        ] = 5.0,
        ratio: Annotated[
            float, Param(min=1.0, unit="ratio", description="Dynamic attenuation ratio")
        ] = 3.0,
        attack_ms: Annotated[
            float, Param(min=0.0, unit="ms", description="Detector attack time")
        ] = 8.0,
        release_ms: Annotated[
            float, Param(min=0.0, unit="ms", description="Detector release time")
        ] = 90.0,
        trigger: AudioBuffer | None = None,
    ) -> FXChain:
        """Dynamic EQ: attenuates a target band only when `trigger`/input has band energy above `threshold_db`."""
        return self.add_stage(
            lambda b: _ext_fx.dynamic_eq(
                b,
                freq_hz=freq_hz,
                q=q,
                threshold_db=threshold_db,
                max_cut_db=max_cut_db,
                ratio=ratio,
                attack_ms=attack_ms,
                release_ms=release_ms,
                trigger=trigger,
            ),
            name="dynamic_eq",
            params={
                "freq_hz": freq_hz,
                "q": q,
                "threshold_db": threshold_db,
                "max_cut_db": max_cut_db,
                "ratio": ratio,
                "attack_ms": attack_ms,
                "release_ms": release_ms,
                "trigger": trigger,
            },
        )

    def transient_shaper(
        self,
        attack: Annotated[
            float,
            Param(
                min=-1.0,
                max=1.0,
                unit="ratio",
                description="Attack transient boost (>0) or soften (<0)",
            ),
        ] = 0.35,
        sustain: Annotated[
            float,
            Param(
                min=-1.0,
                max=1.0,
                unit="ratio",
                description="Sustain tail boost (>0) or tighten (<0)",
            ),
        ] = 0.0,
        ceiling_db: Annotated[
            float | None,
            Param(unit="dBFS", description="Optional output peak guard ceiling"),
        ] = None,
    ) -> FXChain:
        """Level-independent differential-envelope transient shaper."""
        from vibewhl.fx._studio_dsp import transient_shaper

        return self.add_stage(
            lambda b: transient_shaper(
                b, attack=attack, sustain=sustain, ceiling_db=ceiling_db
            ),
            name="transient_shaper",
        )
