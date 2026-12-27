"""Fluent FXChain stage builder methods (part 5: temporal and dynamic effects)."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Annotated, Any, Literal

from vibewhl.core.buffer import AudioBuffer
from vibewhl.core.errors import VibewhlDeprecationWarning
from vibewhl.core.params import Param
from vibewhl.fx import effects as _ext_fx
from vibewhl.fx.validation import (
    validate_bpm,
    validate_range,
    validate_time,
)

if TYPE_CHECKING:
    from vibewhl.core.automation import AutomationLane
    from vibewhl.core.timeline import Timeline
    from vibewhl.fx.chain import FXChain


_HOP_UNSET: Any = object()


if TYPE_CHECKING:
    from vibewhl.fx._chain_typing import _FXChainMixinHost
else:
    _FXChainMixinHost = object


class _WindowedFXStage:
    """Callable wrapper for ``FXChain.windowed()`` that preserves thread-affinity inspection."""

    def __init__(
        self,
        *,
        start_beat: float,
        end_beat: float,
        timeline: Timeline,
        fn: Callable[[AudioBuffer], AudioBuffer],
        fade_ms: float = 10.0,
    ) -> None:
        self.start_beat = float(start_beat)
        self.end_beat = float(end_beat)
        self.timeline = timeline
        self.fn = fn
        self.fade_ms = float(fade_ms)

    def uses_dawdreamer(self, _seen: set[int] | None = None) -> bool:
        from vibewhl.core.faust_util import object_uses_dawdreamer

        seen = set() if _seen is None else _seen
        seen.add(id(self))
        return object_uses_dawdreamer(self.fn, seen)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return _ext_fx.windowed_fx(
            buf,
            start_beat=self.start_beat,
            end_beat=self.end_beat,
            timeline=self.timeline,
            fn=self.fn,
            fade_ms=self.fade_ms,
        )


class _FXBuilders4Mixin(_FXChainMixinHost):
    """Mixin providing fluent FXChain temporal and dynamic stage builder methods."""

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
            int | None,
            Param(
                min=1,
                unit="samples",
                description="Deprecated; ignored (filter updates per-sample)",
                deprecated=True,
            ),
        ] = _HOP_UNSET,
    ) -> FXChain:
        """Click-free time-varying LP/HP/BP filter sweep driven by AutomationLane(s)."""
        if hop is not _HOP_UNSET:
            warnings.warn(
                "FXChain.automated_filter() argument 'hop' is deprecated and ignored "
                "(coefficients are evaluated per-sample); omit 'hop'.",
                VibewhlDeprecationWarning,
                stacklevel=2,
            )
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
            _WindowedFXStage(
                start_beat=start_beat,
                end_beat=end_beat,
                timeline=timeline,
                fn=fn,
                fade_ms=fade_ms,
            ),
            name="windowed",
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
