"""Universal modulation sources (Phase 2A): LFO, EnvelopeFollower, ADSR, Step, Macro.

Every source evaluates to a deterministic ``float32`` control signal of length
``num_samples`` against a :class:`~vibewhl.core.timeline.Timeline`, so it can
drive Track/Bus parameters (``gain_db``, ``pan``, ``width``, ``send:<aux>``)
or FXChain stage parameters through the same routing path as automation lanes.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.timeline import Timeline

# Mirrors the rhythmic note values used by the FX layer (quarter note = 1 beat).
_NOTE_BEATS: dict[str, float] = {
    "32n": 0.125,
    "16t": 1.0 / 6.0,
    "16n": 0.25,
    "16n.": 0.375,
    "8t": 1.0 / 3.0,
    "8n": 0.5,
    "8n.": 0.75,
    "4t": 2.0 / 3.0,
    "4n": 1.0,
    "4n.": 1.5,
    "2n": 2.0,
    "1n": 4.0,
}


def note_value_to_beats(note: str) -> float:
    """Convert a rhythmic note string (``'4n'``, ``'8n.'``, ``'16t'``) to beats."""
    key = note.strip().lower()
    if key not in _NOTE_BEATS:
        valid = ", ".join(sorted(_NOTE_BEATS))
        raise ValueError(f"Unknown note value '{note}'. Valid: {valid}")
    return _NOTE_BEATS[key]


def _coerce_timeline(tl: Timeline | None) -> Timeline:
    return tl if isinstance(tl, Timeline) else Timeline(bpm=120.0)


def _align_curve(arr: Any, n: int) -> np.ndarray:
    """Coerce a scalar or 1D array to a float64 array of length ``n``."""
    if isinstance(arr, (int, float, np.integer, np.floating)):
        return np.full(n, float(arr), dtype=np.float64)
    vec = np.asarray(arr, dtype=np.float64).reshape(-1)
    if vec.size == 0:
        return np.zeros(n, dtype=np.float64)
    if vec.size < n:
        return np.pad(vec, (0, n - vec.size), mode="edge")
    return vec[:n]


def notes_to_gate_array(
    notes: Sequence[Any],
    timeline: Timeline,
    num_samples: int,
) -> np.ndarray:
    """Convert ``NoteEvent`` objects into a ``(num_samples,)`` float32 gate array.

    Inserts a 1-sample retrigger gap before contiguous or overlapping new note
    onsets (while keeping simultaneous chord notes on the same onset merged) so
    :class:`ADSRModulator` retriggers cleanly on every note onset.
    """
    n = max(0, int(num_samples))
    if n == 0 or not notes:
        return np.zeros(n, dtype=np.float32)

    # Group simultaneous onsets by start sample and take the longest end sample.
    onset_ends: dict[int, int] = {}
    for note in notes:
        start_b = float(getattr(note, "start_beat", 0.0))
        dur_b = max(0.0, float(getattr(note, "duration_beats", 0.0)))
        s0 = max(0, int(timeline.beats_to_samples(start_b)))
        if s0 >= n:
            continue
        s1 = min(n, max(s0 + 1, int(timeline.beats_to_samples(start_b + dur_b))))
        prev = onset_ends.get(s0)
        if prev is None or s1 > prev:
            onset_ends[s0] = s1

    gate = np.zeros(n, dtype=np.float32)
    for s0 in sorted(onset_ends):
        s1 = onset_ends[s0]
        if s0 > 0 and gate[s0 - 1] > 0.5:
            gate[s0 - 1] = 0.0
        gate[s0:s1] = 1.0
    return gate


@dataclass(init=False)
class LFO:
    """Low-frequency oscillator: sine / triangle / saw / square / sample-&-hold.

    Rate is either free-running ``rate_hz`` / ``freq_hz`` or tempo-synced
    ``note`` (e.g. ``'4n'`` = one cycle per beat at 120 BPM gives 2 Hz).
    ``phase`` is in cycles (0.25 = quarter cycle / 90 degrees).
    ``bipolar=True`` emits ``[-depth, +depth]``; ``bipolar=False`` (unipolar)
    emits ``[0, depth]``.
    """

    rate_hz: float | None = None
    note: str | None = None
    waveform: Literal["sine", "tri", "saw", "square", "sh"] = "sine"
    phase: float = 0.0
    depth: float = 1.0
    bipolar: bool = True
    seed: int = 0

    def __init__(
        self,
        *args: Any,
        rate_hz: float | None = None,
        note: str | None = None,
        waveform: Literal["sine", "tri", "saw", "square", "sh"] | None = None,
        phase: float = 0.0,
        depth: float = 1.0,
        bipolar: bool = True,
        seed: int = 0,
        shape: str | None = None,
        wave: str | None = None,
        freq_hz: float | None = None,
        hz: float | None = None,
        freq: float | None = None,
        frequency: float | None = None,
        rate: float | None = None,
        amount: float | None = None,
        unipolar: bool | None = None,
        sync: str | bool | None = None,
    ) -> None:
        aliases = {
            "sin": "sine",
            "sine": "sine",
            "tri": "tri",
            "triangle": "tri",
            "saw": "saw",
            "sawtooth": "saw",
            "ramp": "saw",
            "saw_up": "saw",
            "saw_down": "saw",
            "square": "square",
            "sq": "square",
            "sh": "sh",
            "s&h": "sh",
            "sample_and_hold": "sh",
            "sample-hold": "sh",
            "random": "sh",
        }
        wf = waveform if waveform is not None else (shape or wave)
        rate_aliases = [freq_hz, hz, freq, frequency, rate]
        for value in rate_aliases:
            if value is not None and rate_hz is None:
                rate_hz = value
        # Flexible positional arguments: accept (rate_hz), (waveform),
        # (waveform, rate_hz), (rate_hz, note), (note) without ambiguity.
        if args:
            if len(args) > 2:
                raise TypeError(f"LFO accepts at most 2 positional arguments, got {len(args)}")
            if len(args) == 2:
                first, second = args
                first_is_wave = isinstance(first, str) and str(first).strip().lower() in aliases
                if first_is_wave:
                    if wf is None:
                        wf = str(first)
                    if isinstance(second, str):
                        if note is None:
                            note = second
                    elif rate_hz is None:
                        rate_hz = float(second)
                elif isinstance(first, str) and isinstance(second, str):
                    # e.g. LFO("4n", "sine")
                    if str(first).strip().lower() in aliases:
                        wf = str(first)
                    else:
                        note = str(first)
                    if wf is None:
                        wf = str(second)
                else:
                    if rate_hz is None and isinstance(first, (int, float)):
                        rate_hz = float(first)
                    elif isinstance(first, str) and note is None:
                        note = str(first)
                    if isinstance(second, str):
                        if str(second).strip().lower() in aliases and wf is None:
                            wf = str(second)
                        elif note is None:
                            note = str(second)
                    elif rate_hz is None:
                        rate_hz = float(second)
            else:
                value = args[0]
                if isinstance(value, str):
                    low = str(value).strip().lower()
                    if low in aliases:
                        if wf is None:
                            wf = str(value)
                    elif note is None:
                        note = str(value)
                elif rate_hz is None:
                    rate_hz = float(value)
        if wf is None:
            wf = "sine"
        if note is None and sync is not None:
            if isinstance(sync, bool):
                if sync:
                    note = "4n"
            else:
                note = str(sync)
        if amount is not None:
            depth = amount
        if unipolar is not None:
            bipolar = not bool(unipolar)
        key = str(wf).strip().lower()
        if key not in aliases:
            raise ValueError(
                f"Unknown LFO waveform '{wf}'. Valid: sine, tri, saw, square, sh"
            )
        self.waveform = aliases[key]  # type: ignore[assignment]
        self.rate_hz = None if rate_hz is None else float(rate_hz)
        self.note = None if note is None else str(note).strip().lower()
        if self.rate_hz is not None and self.rate_hz <= 0.0:
            raise ValueError(f"LFO.rate_hz must be > 0, got {self.rate_hz}")
        if self.note is not None:
            note_value_to_beats(self.note)
        if self.rate_hz is None and self.note is None:
            self.rate_hz = 1.0
        self.phase = float(phase)
        self.depth = float(depth)
        self.bipolar = bool(bipolar)
        self.seed = int(seed)

    @property
    def shape(self) -> str:
        return self.waveform

    @shape.setter
    def shape(self, value: str) -> None:
        aliases = {
            "sin": "sine", "sine": "sine", "tri": "tri", "triangle": "tri",
            "saw": "saw", "sawtooth": "saw", "ramp": "saw", "square": "square",
            "sq": "square", "sh": "sh", "s&h": "sh", "sample_and_hold": "sh",
            "sample-hold": "sh", "random": "sh",
        }
        key = str(value).strip().lower()
        if key not in aliases:
            raise ValueError(f"Unknown LFO waveform '{value}'")
        self.waveform = aliases[key]  # type: ignore[assignment]

    @property
    def freq_hz(self) -> float | None:
        return self.rate_hz

    @property
    def unipolar(self) -> bool:
        return not self.bipolar

    @unipolar.setter
    def unipolar(self, value: bool) -> None:
        self.bipolar = not bool(value)

    def rate_seconds(
        self, timeline: Timeline | None = None, *, start_beat: float = 0.0
    ) -> float:
        """Period of one LFO cycle in seconds for the given timeline."""
        if self.rate_hz is not None:
            return 1.0 / self.rate_hz
        tl = _coerce_timeline(timeline)
        assert self.note is not None
        beats = note_value_to_beats(self.note)
        return float(
            tl.beats_to_seconds(float(start_beat) + beats) - tl.beats_to_seconds(float(start_beat))
        )

    def evaluate(
        self,
        timeline: Timeline | int | None = None,
        num_samples: int | None = None,
        *,
        default: float = 0.0,
        param_curves: Mapping[str, np.ndarray] | None = None,
    ) -> np.ndarray:
        """Evaluate the LFO across ``num_samples`` at the timeline's sample rate.

        Accepts ``evaluate(timeline, num_samples)`` or ``evaluate(num_samples)``.
        Optional ``param_curves`` supports time-varying ``depth``, ``rate_hz``
        (or ``freq_hz``), and ``phase``.
        """
        del default
        if isinstance(timeline, (int, np.integer)) and not isinstance(timeline, bool):
            if num_samples is None:
                num_samples = int(timeline)
            timeline = None
        if num_samples is None:
            raise TypeError("LFO.evaluate() requires num_samples")
        num_samples = int(num_samples)
        if num_samples <= 0:
            return np.zeros(0, dtype=np.float32)
        tl = _coerce_timeline(timeline if isinstance(timeline, Timeline) else None)
        sr = int(getattr(tl, "sample_rate", SAMPLE_RATE) or SAMPLE_RATE)
        t = np.arange(num_samples, dtype=np.float64) / float(sr)

        rate_curve = None
        phase_curve = None
        depth_curve = None
        if param_curves:
            for k, v in param_curves.items():
                lk = str(k).lower()
                if lk in ("rate_hz", "freq_hz", "rate", "freq", "frequency", "hz"):
                    rate_curve = np.maximum(0.0, _align_curve(v, num_samples))
                elif lk == "phase":
                    phase_curve = _align_curve(v, num_samples)
                elif lk in ("depth", "amount"):
                    depth_curve = _align_curve(v, num_samples)

        phase_offset: float | np.ndarray = (
            phase_curve if phase_curve is not None else self.phase
        )
        if rate_curve is not None:
            # Instantaneous phase integration for smooth frequency modulation.
            if num_samples == 1:
                p = np.zeros(1, dtype=np.float64) + phase_offset
            else:
                dt_phase = np.empty(num_samples, dtype=np.float64)
                dt_phase[0] = 0.0
                dt_phase[1:] = np.cumsum(0.5 * (rate_curve[:-1] + rate_curve[1:])) / float(sr)
                p = dt_phase + phase_offset
        elif self.rate_hz is not None:
            p = t * float(self.rate_hz) + phase_offset
        else:
            assert self.note is not None
            period_beats = note_value_to_beats(self.note)
            beats = tl.seconds_to_beats_array(t)
            p = beats / max(1e-9, period_beats) + phase_offset
        frac = p - np.floor(p)

        if self.waveform == "sine":
            wave = np.sin(2.0 * np.pi * p)
        elif self.waveform == "tri":
            # Starts at 0, rises to +1 at 0.25, falls to -1 at 0.75.
            wave = 1.0 - 4.0 * np.abs(((p + 0.25) % 1.0) - 0.5)
        elif self.waveform == "saw":
            wave = 2.0 * frac - 1.0
        elif self.waveform == "square":
            wave = np.where(frac < 0.5, 1.0, -1.0)
        else:  # sample and hold: deterministic per-cycle pseudo-random value
            cycle_idx = np.floor(p).astype(np.int64)
            hashed = np.sin(cycle_idx.astype(np.float64) * 12.9898 + float(self.seed) * 78.233)
            frac_hash = hashed * 43758.5453
            frac_hash = frac_hash - np.floor(frac_hash)
            wave = 2.0 * frac_hash - 1.0

        eff_depth: float | np.ndarray = depth_curve if depth_curve is not None else self.depth
        if self.bipolar:
            out = wave * eff_depth
        else:
            out = 0.5 * (wave + 1.0) * eff_depth
        return out.astype(np.float32)


    def value_at(self, seconds: float, timeline: Timeline | None = None) -> float:
        """Convenience scalar sample at ``seconds`` (uses the same deterministic phase)."""
        tl = _coerce_timeline(timeline)
        sr = int(getattr(tl, "sample_rate", SAMPLE_RATE) or SAMPLE_RATE)
        sample_idx = max(0, round(float(seconds) * sr))
        t = sample_idx / float(sr)
        if self.rate_hz is not None:
            phase = t * float(self.rate_hz) + self.phase
        else:
            assert self.note is not None
            period_beats = note_value_to_beats(self.note)
            phase = tl.seconds_to_beats(t) / max(1e-9, period_beats) + self.phase
        frac = phase - np.floor(phase)
        if self.waveform == "sine":
            wave = float(np.sin(2.0 * np.pi * phase))
        elif self.waveform == "tri":
            wave = float(1.0 - 4.0 * abs(((phase + 0.25) % 1.0) - 0.5))
        elif self.waveform == "saw":
            wave = float(2.0 * frac - 1.0)
        elif self.waveform == "square":
            wave = 1.0 if frac < 0.5 else -1.0
        else:
            cycle_idx = int(np.floor(phase))
            hashed = np.sin(float(cycle_idx) * 12.9898 + float(self.seed) * 78.233)
            frac_hash = hashed * 43758.5453
            frac_hash -= np.floor(frac_hash)
            wave = float(2.0 * frac_hash - 1.0)
        return float(wave * self.depth if self.bipolar else 0.5 * (wave + 1.0) * self.depth)

    def at(self, seconds: float, timeline: Timeline | None = None) -> float:
        return self.value_at(seconds, timeline)

    def __call__(self, seconds: float, timeline: Timeline | None = None) -> float:
        return self.value_at(seconds, timeline)

    def samples(self, timeline: Timeline | None, num_samples: int) -> np.ndarray:
        return self.evaluate(timeline, num_samples)


@dataclass(init=False)
class EnvelopeFollower:
    """Audio-to-control envelope follower with asymmetric attack/release ballistics.

    ``process(audio)`` tracks the stereo-linked peak envelope as a linear
    control signal in the amplitude domain (``0.5`` input peak -> ~``0.5``
    envelope). Pass ``trigger=`` in :meth:`evaluate` to key the follower from a
    sidechain buffer; if no trigger is supplied it returns silence of the
    requested length.
    """

    attack_ms: float = 5.0
    release_ms: float = 80.0
    sensitivity_db: float = 0.0
    depth: float = 1.0
    offset: float = 0.0
    normalize: bool = False
    _hop: int = field(default=64, init=False, repr=False, compare=False)

    def __init__(
        self,
        attack_ms: float = 5.0,
        release_ms: float = 80.0,
        sensitivity_db: float = 0.0,
        depth: float = 1.0,
        offset: float = 0.0,
        normalize: bool = False,
        *,
        attack: float | None = None,
        release: float | None = None,
        sensitivity: float | None = None,
        hop: int = 64,
    ) -> None:
        if attack is not None:
            attack_ms = float(attack)
        if release is not None:
            release_ms = float(release)
        if sensitivity is not None:
            sensitivity_db = float(sensitivity)
        self.attack_ms = float(attack_ms)
        self.release_ms = float(release_ms)
        self.sensitivity_db = float(sensitivity_db)
        self.depth = float(depth)
        self.offset = float(offset)
        self.normalize = bool(normalize)
        self._hop = max(1, int(hop))
        if self.attack_ms < 0.0:
            raise ValueError(f"EnvelopeFollower.attack_ms must be >= 0, got {self.attack_ms}")
        if self.release_ms <= 0.0:
            raise ValueError(f"EnvelopeFollower.release_ms must be > 0, got {self.release_ms}")

    def process(self, audio: AudioBuffer) -> np.ndarray:
        """Return the linear envelope control signal for ``audio`` (length N, float32)."""
        if isinstance(audio, AudioBuffer):
            data = audio.data
        elif isinstance(audio, np.ndarray):
            arr = np.asarray(audio, dtype=np.float32)
            if arr.ndim == 1:
                data = np.vstack([arr, arr])
            elif arr.ndim == 2 and arr.shape[0] == 2:
                data = arr
            elif arr.ndim == 2 and arr.shape[1] == 2:
                data = arr.T
            else:
                raise ValueError(f"EnvelopeFollower expects stereo audio, got shape {arr.shape}")
        else:
            raise TypeError(f"EnvelopeFollower.process expects AudioBuffer, got {type(audio).__name__}")
        n = int(data.shape[1])
        if n == 0:
            return np.zeros(0, dtype=np.float32)

        hop = max(1, int(self._hop))
        n_blocks = (n + hop - 1) // hop
        pad_len = n_blocks * hop - n
        abs_sig = np.maximum(np.abs(data[0]), np.abs(data[1])).astype(np.float64)
        if pad_len > 0:
            abs_sig = np.pad(abs_sig, (0, pad_len))
        blk_peak = abs_sig.reshape(n_blocks, hop).max(axis=1)

        dt = hop / float(SAMPLE_RATE)
        att_c = float(np.exp(-dt / max(1e-6, float(self.attack_ms) * 0.001))) if self.attack_ms > 0 else 0.0
        rel_c = float(np.exp(-dt / max(1e-6, float(self.release_ms) * 0.001)))
        env_blk = np.empty(n_blocks, dtype=np.float64)
        cur = 0.0
        for i in range(n_blocks):
            v = float(blk_peak[i])
            if v > cur:
                cur = att_c * cur + (1.0 - att_c) * v
            else:
                cur = rel_c * cur + (1.0 - rel_c) * v
            env_blk[i] = cur

        centers = (np.arange(n_blocks, dtype=np.float64) + 0.5) * hop
        env = np.interp(np.arange(n, dtype=np.float64), centers, env_blk)
        if self.normalize and n > 0:
            peak = float(np.max(env))
            if peak > 1e-12:
                env = env / peak
        env = env * float(10.0 ** (float(self.sensitivity_db) / 20.0)) * float(self.depth) + float(
            self.offset
        )
        return env.astype(np.float32)

    def evaluate(
        self,
        timeline: Timeline | AudioBuffer | None = None,
        num_samples: int | None = None,
        *,
        trigger: AudioBuffer | None = None,
        audio: AudioBuffer | None = None,
        param_curves: Mapping[str, np.ndarray] | None = None,
    ) -> np.ndarray:
        """Evaluate the control signal from ``trigger``/``audio`` (or first argument).

        When no trigger buffer is available, returns zero control of the
        requested length (e.g. an unkeyed sidechain follower).
        """
        src = trigger if trigger is not None else audio
        if src is None and isinstance(timeline, (AudioBuffer, np.ndarray)):
            src = timeline
        if src is not None and isinstance(src, np.ndarray):
            arr = np.asarray(src)
            src_len = arr.shape[1] if arr.ndim == 2 and arr.shape[0] in (1, 2) else arr.shape[0]
        else:
            src_len = src.num_samples if src is not None else 0
        n = int(num_samples) if num_samples is not None else int(src_len)
        if src is None:
            return np.zeros(max(0, n), dtype=np.float32)
        env = self.process(src)
        env = env[:n] if len(env) >= n else np.pad(env, (0, n - len(env))).astype(np.float32)
        if param_curves and n > 0:
            # Undo static depth/offset/sensitivity if those params are modulated.
            base_scale = float(10.0 ** (float(self.sensitivity_db) / 20.0)) * float(self.depth)
            raw_env = (
                (env.astype(np.float64) - float(self.offset)) / base_scale
                if abs(base_scale) > 1e-12
                else env.astype(np.float64)
            )
            sens_c: float | np.ndarray = float(self.sensitivity_db)
            depth_c: float | np.ndarray = float(self.depth)
            offset_c: float | np.ndarray = float(self.offset)
            for k, v in param_curves.items():
                lk = str(k).lower()
                if lk in ("sensitivity_db", "sensitivity"):
                    sens_c = _align_curve(v, n)
                elif lk in ("depth", "amount"):
                    depth_c = _align_curve(v, n)
                elif lk == "offset":
                    offset_c = _align_curve(v, n)
            env = (raw_env * np.power(10.0, np.asarray(sens_c, dtype=np.float64) / 20.0) * depth_c + offset_c).astype(
                np.float32
            )
        return env


@dataclass
class ADSRModulator:
    """Attack-Decay-Sustain-Release envelope modulator.

    Durations are expressed in ``unit`` (beats by default, or seconds).
    Triggering can be driven by a gate array (``gate > 0.5`` = on) or by the
    default one-shot gate starting at ``trigger_beat`` and lasting
    ``gate_beats`` (hold sustain until end when omitted).
    """

    attack: float = 0.01
    decay: float = 0.15
    sustain: float = 0.7
    release: float = 0.25
    trigger_beat: float = 0.0
    gate_beats: float | None = None
    unit: Literal["beats", "seconds"] = "beats"
    depth: float = 1.0

    def __post_init__(self) -> None:
        if self.attack < 0.0 or self.decay < 0.0 or self.release < 0.0:
            raise ValueError("ADSRModulator attack/decay/release must be >= 0")
        if self.unit not in ("beats", "seconds"):
            raise ValueError("ADSRModulator.unit must be 'beats' or 'seconds'")
        self.sustain = float(self.sustain)
        self.depth = float(self.depth)

    def _dur_samples(
        self,
        value: float,
        tl: Timeline,
        unit: str,
        *,
        start_beat: float = 0.0,
    ) -> int:
        if unit == "beats":
            return max(
                0,
                int(tl.beats_to_samples(float(start_beat) + float(value)))
                - int(tl.beats_to_samples(float(start_beat))),
            )
        sr = int(getattr(tl, "sample_rate", SAMPLE_RATE) or SAMPLE_RATE)
        return max(0, round(float(value) * sr))

    def evaluate(
        self,
        timeline: Timeline | AudioBuffer | int | None = None,
        num_samples: int | None = None,
        *,
        gate: np.ndarray | Sequence[float] | None = None,
        trigger_beat: float | None = None,
        gate_beats: float | None = None,
        param_curves: Mapping[str, np.ndarray] | None = None,
    ) -> np.ndarray:
        """Evaluate the ADSR envelope across ``num_samples`` (float32)."""
        if isinstance(timeline, (int, np.integer)) and not isinstance(timeline, bool):
            if num_samples is None:
                num_samples = int(timeline)
            timeline = None
        if isinstance(timeline, AudioBuffer):
            if num_samples is None:
                num_samples = timeline.num_samples
            tl = Timeline(bpm=120.0)
        else:
            tl = _coerce_timeline(timeline if isinstance(timeline, Timeline) else None)
        if num_samples is None:
            if gate is not None:
                num_samples = len(gate)
            else:
                raise ValueError("ADSRModulator.evaluate requires num_samples (or a gate array)")
        n = int(num_samples)
        if n <= 0:
            return np.zeros(0, dtype=np.float32)

        out = np.zeros(n, dtype=np.float64)
        gate_arr: np.ndarray | None = None
        if gate is not None:
            gate_arr = np.asarray(gate, dtype=np.float64).reshape(-1)
            if len(gate_arr) < n:
                gate_arr = np.pad(gate_arr, (0, n - len(gate_arr)))
            gate_arr = gate_arr[:n]

        pulses: list[tuple[int, int, float, float | None]] = []
        if gate_arr is not None:
            on = gate_arr > 0.5
            if not np.any(on):
                return (out * self.depth).astype(np.float32)
            padded = np.empty(n + 2, dtype=bool)
            padded[0] = False
            padded[1:-1] = on
            padded[-1] = False
            starts = np.flatnonzero(~padded[:-1] & padded[1:])
            ends = np.flatnonzero(padded[:-1] & ~padded[1:])
            for s, e in zip(starts, ends, strict=True):
                s_i = int(s)
                e_i = int(e)
                pulses.append(
                    (
                        s_i,
                        e_i,
                        tl.samples_to_beats(s_i),
                        tl.samples_to_beats(e_i) if e_i < n else None,
                    )
                )
        else:
            tb = float(self.trigger_beat if trigger_beat is None else trigger_beat)
            g0 = max(0, int(tl.beats_to_samples(tb)))
            if g0 >= n:
                return (out * self.depth).astype(np.float32)
            gb = self.gate_beats if gate_beats is None else gate_beats
            if gb is None:
                gate_off = n
                off_beat: float | None = None
            else:
                off_beat = tb + float(gb)
                gate_off = min(n, max(g0, int(tl.beats_to_samples(off_beat))))
            pulses.append((g0, gate_off, tb, off_beat))

        for idx, (g0, gate_off, start_b, off_b) in enumerate(pulses):
            seg_end = pulses[idx + 1][0] if idx + 1 < len(pulses) else n
            a_n = self._dur_samples(self.attack, tl, self.unit, start_beat=start_b)
            dec_start_b = start_b + self.attack if self.unit == "beats" else start_b
            d_n = self._dur_samples(self.decay, tl, self.unit, start_beat=dec_start_b)
            rel_start_b = (
                off_b
                if off_b is not None
                else (tl.samples_to_beats(gate_off) if gate_off < n else start_b)
            )
            r_n = self._dur_samples(self.release, tl, self.unit, start_beat=rel_start_b)

            # Attack ramp
            a_end = min(seg_end, g0 + a_n)
            if a_n <= 0:
                if g0 < seg_end:
                    out[g0] = 1.0
                a_end = g0
            else:
                if a_end > g0:
                    ramp_idx = np.arange(g0, a_end, dtype=np.float64) - g0
                    out[g0:a_end] = ramp_idx / float(a_n)
                if g0 + a_n < seg_end:
                    out[g0 + a_n] = 1.0

            # Decay from 1.0 -> sustain
            d_start = g0 + a_n
            d_end = min(seg_end, d_start + d_n)
            if d_n <= 0:
                if d_start < seg_end:
                    out[d_start] = self.sustain
                d_end = d_start
            elif d_end > d_start:
                ramp_idx = np.arange(d_start, d_end, dtype=np.float64) - d_start
                out[d_start:d_end] = 1.0 + (self.sustain - 1.0) * ramp_idx / float(d_n)

            # Sustain hold until gate release
            sus_start = min(seg_end, max(g0, d_end))
            rel_start = min(seg_end, max(sus_start, gate_off))
            if rel_start > sus_start:
                out[sus_start:rel_start] = self.sustain

            # Release current level -> 0
            if gate_off < seg_end:
                if gate_off <= g0:
                    cur = 0.0
                elif a_n > 0 and gate_off < g0 + a_n:
                    cur = (gate_off - g0) / float(a_n)
                elif d_n > 0 and d_start <= gate_off < d_start + d_n:
                    cur = 1.0 + (self.sustain - 1.0) * (gate_off - d_start) / float(d_n)
                else:
                    cur = float(out[gate_off - 1]) if gate_off > 0 else self.sustain
                r_end = min(seg_end, gate_off + r_n)
                if r_n <= 0:
                    out[gate_off:seg_end] = 0.0
                else:
                    if r_end > gate_off:
                        ramp_idx = np.arange(gate_off, r_end, dtype=np.float64) - gate_off
                        out[gate_off:r_end] = cur * (1.0 - ramp_idx / float(r_n))
                    if r_end < seg_end:
                        out[r_end:seg_end] = 0.0

        if param_curves:
            depth_curve = None
            for k, v in param_curves.items():
                if str(k).lower() in ("depth", "amount"):
                    depth_curve = _align_curve(v, n)
            if depth_curve is not None:
                out *= depth_curve
                return out.astype(np.float32)
        out *= self.depth
        return out.astype(np.float32)


class StepModulator:
    """Rhythmic step / sequence modulator emitting piecewise-constant values."""

    def __init__(
        self,
        steps: Sequence[float] | None = None,
        step_beats: float = 0.25,
        *,
        values: Sequence[float] | None = None,
        pattern: Sequence[float] | None = None,
        sequence: Sequence[float] | None = None,
        note: str | None = None,
        rate: str | None = None,
        offset_beat: float = 0.0,
        loop: bool = True,
        depth: float = 1.0,
        default: float = 0.0,
    ) -> None:
        provided = [seq for seq in (steps, values, pattern, sequence) if seq is not None]
        if len(provided) > 1:
            raise ValueError(
                "StepModulator: pass steps, values, pattern, or sequence (not multiple)"
            )
        src = provided[0] if provided else None
        self.steps: list[float] = [float(v) for v in (src or [])]
        if note is None and rate is not None:
            note = rate
        if note is not None:
            step_beats = note_value_to_beats(note)
        self.step_beats = float(step_beats)
        if self.step_beats <= 0.0:
            raise ValueError(f"StepModulator.step_beats must be > 0, got {self.step_beats}")
        self.note = note
        self.offset_beat = float(offset_beat)
        self.loop = bool(loop)
        self.depth = float(depth)
        self.default = float(default)

    @property
    def values(self) -> list[float]:
        return self.steps

    def evaluate(
        self,
        timeline: Timeline | int | None = None,
        num_samples: int | None = None,
        *,
        default: float | None = None,
        param_curves: Mapping[str, np.ndarray] | None = None,
    ) -> np.ndarray:
        if isinstance(timeline, (int, np.integer)) and not isinstance(timeline, bool):
            if num_samples is None:
                num_samples = int(timeline)
            timeline = None
        if num_samples is None:
            raise TypeError("StepModulator.evaluate() requires num_samples")
        num_samples = int(num_samples)
        if num_samples <= 0:
            return np.zeros(0, dtype=np.float32)
        fallback = self.default if default is None else float(default)
        if not self.steps:
            return np.full(num_samples, fallback, dtype=np.float32)
        tl = _coerce_timeline(timeline if isinstance(timeline, Timeline) else None)
        sr = int(getattr(tl, "sample_rate", SAMPLE_RATE) or SAMPLE_RATE)
        t = np.arange(num_samples, dtype=np.float64) / float(sr)
        beats = tl.seconds_to_beats_array(t)
        step_index = np.floor((beats - self.offset_beat) / self.step_beats).astype(np.int64)
        out = np.full(num_samples, fallback, dtype=np.float64)
        n_steps = len(self.steps)
        valid = step_index >= 0
        if self.loop:
            if np.any(valid):
                out[valid] = np.asarray(self.steps, dtype=np.float64)[step_index[valid] % n_steps]
        else:
            valid &= step_index < n_steps
            if np.any(valid):
                out[valid] = np.asarray(self.steps, dtype=np.float64)[step_index[valid]]
        eff_depth: float | np.ndarray = self.depth
        if param_curves:
            for k, v in param_curves.items():
                if str(k).lower() in ("depth", "amount"):
                    eff_depth = _align_curve(v, num_samples)
        return (out * eff_depth).astype(np.float32)


class MacroRouteDisabledError(KeyError):
    """Raised when a MacroKnob has an explicitly disabled route matching a target."""


@dataclass(init=False)
class MacroRoute:
    """One scaled macro-to-parameter connection."""

    target: str
    min_value: float = 0.0
    max_value: float = 1.0
    curve: float = 1.0
    enabled: bool = True

    def __init__(
        self,
        target: str,
        min_value: float | None = None,
        max_value: float | None = None,
        curve: float = 1.0,
        enabled: bool = True,
        *,
        min: float | None = None,
        max: float | None = None,
    ) -> None:
        lo = min if min_value is None and min is not None else (min_value if min_value is not None else 0.0)
        hi = max if max_value is None and max is not None else (max_value if max_value is not None else 1.0)
        if float(curve) <= 0.0:
            raise ValueError(f"MacroRoute curve must be > 0, got {curve}")
        self.target = str(target)
        self.min_value = float(lo)
        self.max_value = float(hi)
        self.curve = float(curve)
        self.enabled = bool(enabled)

    @property
    def min(self) -> float:
        return self.min_value

    @property
    def max(self) -> float:
        return self.max_value


class MacroKnob:
    """1-to-many scaled parameter macro (e.g. one knob controls many targets).

    ``value`` is normalized ``0.0..1.0``. Each route maps the normalized knob
    through an optional power curve to ``[min_value, max_value]``.
    """

    def __init__(
        self,
        name: str = "macro",
        value: Any = 0.0,
        routes: (
            Sequence[MacroRoute]
            | Mapping[str, tuple[float, float] | Mapping[str, Any]]
            | None
        ) = None,
        *,
        initial: float | None = None,
        targets: (
            Sequence[MacroRoute]
            | Mapping[str, tuple[float, float] | Mapping[str, Any]]
            | None
        ) = None,
        automation: Any = None,
        lane: Any = None,
        source: Any = None,
    ) -> None:
        self.name = str(name)
        if automation is None:
            automation = lane if lane is not None else source
        if initial is not None:
            value = initial
        if routes is None and targets is not None:
            routes = targets
        if not isinstance(value, (int, float, np.integer, np.floating)):
            if automation is None:
                automation = value
            self.value = 0.0
        else:
            self.value = float(np.clip(float(value), 0.0, 1.0))
        self.automation: Any = automation
        self.routes: list[MacroRoute] = []
        if routes is not None:
            if isinstance(routes, Mapping):
                for target, spec in routes.items():
                    if isinstance(spec, Mapping):
                        self.add_route(
                            target,
                            float(spec.get("min_value", spec.get("min", 0.0))),
                            float(spec.get("max_value", spec.get("max", 1.0))),
                            curve=float(spec.get("curve", 1.0)),
                        )
                    elif isinstance(spec, MacroRoute):
                        self.add_route(spec)
                    else:
                        lo, hi = spec  # type: ignore[misc]
                        self.add_route(target, float(lo), float(hi))
            else:
                for r in routes:
                    if isinstance(r, Mapping):
                        self.add_route(
                            str(r.get("target", "")),
                            float(r.get("min_value", r.get("min", 0.0))),
                            float(r.get("max_value", r.get("max", 1.0))),
                            curve=float(r.get("curve", 1.0)),
                        )
                    elif isinstance(r, MacroRoute):
                        self.add_route(r)
                    else:
                        raise TypeError(
                            f"MacroKnob routes must be MacroRoute, got {type(r).__name__}"
                        )

    def set(self, value: float) -> MacroKnob:
        """Set the normalized macro value (clamped to ``0..1``)."""
        self.value = float(np.clip(float(value), 0.0, 1.0))
        return self

    def set_automation(self, automation: Any) -> MacroKnob:
        """Attach (or clear with ``None``) an AutomationLane or modulator curve."""
        self.automation = automation
        return self

    def add_route(
        self,
        target: str | MacroRoute,
        min_value: float = 0.0,
        max_value: float = 1.0,
        *,
        curve: float = 1.0,
    ) -> MacroRoute:
        if isinstance(target, MacroRoute):
            route = target
        else:
            if float(curve) <= 0.0:
                raise ValueError(f"MacroKnob route curve must be > 0, got {curve}")
            route = MacroRoute(
                target=str(target),
                min_value=float(min_value),
                max_value=float(max_value),
                curve=float(curve),
            )
        # Replace an existing route to the same target deterministically.
        self.routes = [r for r in self.routes if r.target != route.target]
        self.routes.append(route)
        return route

    route = add_route
    connect = add_route

    def _find_route(self, target: str) -> MacroRoute:
        low = str(target).lower()
        # 1. Exact target match (case-insensitive) has highest specificity.
        exact = [r for r in self.routes if r.target.lower() == low]
        if exact:
            for r in exact:
                if r.enabled:
                    return r
            raise MacroRouteDisabledError(
                f"MacroKnob '{self.name}' route for target '{target}' is disabled"
            )
        # 2. Suffix/prefix target matches (e.g. "pan" matching "pad.pan").
        #    Prefer the most specific match; a disabled match at that specificity
        #    blocks falling back to an unrelated enabled route.
        matches = [
            r
            for r in self.routes
            if (
                low.endswith(("." + r.target.lower(), ":" + r.target.lower()))
                or r.target.lower().endswith("." + low)
            )
        ]
        if matches:
            best_len = max(len(r.target) for r in matches)
            best = [r for r in matches if len(r.target) == best_len]
            for r in best:
                if r.enabled:
                    return r
            raise MacroRouteDisabledError(
                f"MacroKnob '{self.name}' route for target '{target}' is disabled"
            )
        enabled = [r for r in self.routes if r.enabled]
        if len(enabled) == 1:
            return enabled[0]
        raise KeyError(f"MacroKnob '{self.name}' has no enabled route for target '{target}'")

    def map_value(self, target: str | None = None, macro_value: float | None = None) -> float:
        """Return the mapped parameter value for ``target`` (or the raw macro value)."""
        v = self.value if macro_value is None else float(np.clip(float(macro_value), 0.0, 1.0))
        if target is None:
            return v
        r = self._find_route(target)
        shaped = v ** r.curve if v >= 0.0 else -((-v) ** r.curve)
        return r.min_value + (r.max_value - r.min_value) * shaped

    value_for = map_value

    def __getitem__(self, target: str) -> float:
        return self.map_value(target)

    def mapped(self, macro_value: float | None = None) -> dict[str, float]:
        """Return ``{target: mapped_value}`` for every enabled route."""
        return {
            r.target: self.map_value(r.target, macro_value)
            for r in self.routes
            if r.enabled
        }

    def evaluate(
        self,
        timeline: Timeline | None = None,
        num_samples: int = 1,
        *,
        target: str | None = None,
        curve: np.ndarray | Sequence[float] | None = None,
        trigger: AudioBuffer | None = None,
        gate: np.ndarray | Sequence[float] | None = None,
        param_curves: Mapping[str, np.ndarray] | None = None,
    ) -> np.ndarray:
        """Evaluate the raw (or target-mapped) macro value across ``num_samples``.

        When ``param_curves["value"]``, ``curve``, or ``self.automation`` is
        present, evaluates a time-varying normalized ``[0, 1]`` curve and maps
        each sample through the target route's power curve. Otherwise broadcasts
        the static scalar ``self.value``.
        """
        n = max(0, int(num_samples))
        if n == 0:
            return np.zeros(0, dtype=np.float32)

        raw_curve: Any = None
        if param_curves:
            for k, v in param_curves.items():
                if str(k).lower() in ("value", "macro", "knob"):
                    raw_curve = v
                    break
        if raw_curve is None and curve is not None:
            raw_curve = curve
        if raw_curve is None and self.automation is not None:
            tl = _coerce_timeline(timeline)
            raw_curve = evaluate_modulator(
                self.automation, tl, n, trigger=trigger, gate=gate
            )

        if raw_curve is None:
            v = self.map_value(target) if target is not None else self.value
            return np.full(n, float(v), dtype=np.float32)

        v_arr = np.clip(_align_curve(raw_curve, n), 0.0, 1.0)
        if target is None:
            return v_arr.astype(np.float32)
        r = self._find_route(target)
        shaped = np.where(
            v_arr >= 0.0,
            np.power(np.maximum(v_arr, 0.0), r.curve),
            -np.power(np.maximum(-v_arr, 0.0), r.curve),
        )
        out = r.min_value + (r.max_value - r.min_value) * shaped
        return out.astype(np.float32)

    def __call__(self, target: str | None = None) -> float:
        return self.map_value(target)

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return f"MacroKnob(name={self.name!r}, value={self.value:.3f}, routes={len(self.routes)})"


def _modulator_base_param(mod: Any, param: str) -> float:
    """Read the static baseline value of ``param`` on a modulator object."""
    low = str(param).lower()
    alias_map = {
        "amount": "depth",
        "freq_hz": "rate_hz",
        "freq": "rate_hz",
        "frequency": "rate_hz",
        "hz": "rate_hz",
        "rate": "rate_hz",
        "sensitivity": "sensitivity_db",
        "macro": "value",
        "knob": "value",
    }
    attr = alias_map.get(low, low)
    if hasattr(mod, attr):
        val = getattr(mod, attr)
        if val is not None and isinstance(val, (int, float, np.integer, np.floating)):
            return float(val)
    if hasattr(mod, param):
        val = getattr(mod, param)
        if val is not None and isinstance(val, (int, float, np.integer, np.floating)):
            return float(val)
    return 0.0


def _modulator_params(mod: Any) -> list[tuple[str, float, list[str]]]:
    """Return automatable ``(param_name, base_value, aliases)`` tuples for a modulator.

    Every returned ``base_value`` is finite and matches :func:`_modulator_base_param`.
    """
    specs: list[tuple[str, list[str]]]
    if isinstance(mod, LFO):
        specs = [
            ("rate_hz", ["freq", "freq_hz", "frequency", "hz", "rate"]),
            ("phase", []),
            ("depth", ["amount"]),
        ]
    elif isinstance(mod, EnvelopeFollower):
        specs = [
            ("sensitivity_db", ["sensitivity"]),
            ("depth", ["amount"]),
            ("offset", []),
        ]
    elif isinstance(mod, (ADSRModulator, StepModulator)):
        specs = [("depth", ["amount"])]
    elif isinstance(mod, MacroKnob):
        specs = [("value", ["knob", "macro"])]
    else:
        specs = []
        spec_getter = getattr(mod, "parameter_specs", None)
        if callable(spec_getter):
            try:
                raw_specs = spec_getter()
                if isinstance(raw_specs, Mapping):
                    specs = [(str(k), []) for k in raw_specs]
            except Exception:  # noqa: BLE001 - custom modulator probe
                specs = []
        if not specs:
            def_getter = getattr(mod, "parameter_defaults", None)
            if callable(def_getter):
                try:
                    raw_defs = def_getter()
                    if isinstance(raw_defs, Mapping):
                        specs = [(str(k), []) for k in raw_defs]
                except Exception:  # noqa: BLE001 - custom modulator probe
                    specs = []
        if not specs:
            for attr, aliases in (
                ("rate_hz", ["freq", "freq_hz", "frequency", "hz", "rate"]),
                ("phase", []),
                ("sensitivity_db", ["sensitivity"]),
                ("depth", ["amount"]),
                ("offset", []),
                ("value", ["knob", "macro"]),
            ):
                val = getattr(mod, attr, None)
                if isinstance(val, (int, float, np.integer, np.floating)) and not isinstance(
                    val, bool
                ):
                    specs.append((attr, aliases))

    out: list[tuple[str, float, list[str]]] = []
    for name, aliases in specs:
        base = float(_modulator_base_param(mod, name))
        if np.isfinite(base):
            out.append((name, base, list(aliases)))
    return out


def evaluate_modulator(
    source: Any,
    timeline: Timeline,
    num_samples: int,
    *,
    trigger: AudioBuffer | None = None,
    target: str | None = None,
    gate: np.ndarray | Sequence[float] | None = None,
    param_curves: Mapping[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Evaluate any supported modulator source to a ``(num_samples,)`` float32 control array."""
    from vibewhl.core.automation import AutomationLane

    if isinstance(source, AutomationLane):
        return source.evaluate(timeline, num_samples)
    if isinstance(source, EnvelopeFollower):
        return source.evaluate(
            timeline, num_samples, trigger=trigger, param_curves=param_curves
        )
    if isinstance(source, ADSRModulator):
        return source.evaluate(
            timeline, num_samples, gate=gate, param_curves=param_curves
        )
    if isinstance(source, MacroKnob):
        return source.evaluate(
            timeline,
            num_samples,
            target=target,
            trigger=trigger,
            gate=gate,
            param_curves=param_curves,
        )
    if isinstance(source, (LFO, StepModulator)):
        return source.evaluate(timeline, num_samples, param_curves=param_curves)
    if hasattr(source, "evaluate"):
        try:
            out = source.evaluate(timeline, num_samples)
        except TypeError:
            out = source.evaluate(timeline, num_samples, default=0.0)
        arr = np.asarray(out, dtype=np.float32).reshape(-1)
        if arr.size < num_samples:
            arr = np.pad(arr, (0, num_samples - arr.size))
        return arr[:num_samples]
    if isinstance(source, (int, float, np.integer, np.floating)):
        return np.full(max(0, int(num_samples)), float(source), dtype=np.float32)
    if isinstance(source, np.ndarray):
        arr = np.asarray(source, dtype=np.float32).reshape(-1)
        if arr.size > 0:
            if arr.size < num_samples:
                arr = np.pad(arr, (0, num_samples - arr.size), mode="edge")
            return arr[:num_samples]
        return np.zeros(max(0, int(num_samples)), dtype=np.float32)
    raise TypeError(f"Unsupported modulation source type: {type(source).__name__}")


@dataclass
class ModulatorRoute:
    """Directed modulator-to-modulator connection in a :class:`ModulationGraph`."""

    source: Any
    target: Any
    param: str
    depth: float = 1.0
    base: float | None = None
    mode: Literal["add", "replace", "multiply"] | None = None
    enabled: bool = True
    min_value: float | None = None
    max_value: float | None = None
    target_key: str | None = None
    trigger: Any = None
    gate: Any = None


def evaluate_modulation_graph(
    modulators: Mapping[str, Any],
    routes: Sequence[ModulatorRoute],
    timeline: Timeline,
    num_samples: int,
    *,
    triggers: Mapping[str, AudioBuffer | None] | None = None,
    gates: Mapping[str, np.ndarray | Sequence[float] | None] | None = None,
) -> dict[str, np.ndarray]:
    """Topologically evaluate nested modulators with cycle detection.

    ``modulators`` maps modulator name -> modulator instance.
    Each :class:`ModulatorRoute` connects an upstream ``source`` (name or
    registered object, or inline AutomationLane/modulator) to a downstream
    ``target`` modulator's ``param``. Raises ``ValueError`` if any cyclic
    dependency is detected (including via ``MacroKnob.automation``).
    """
    import heapq

    from vibewhl.core.automation import AutomationLane

    names = list(modulators.keys())
    obj_to_name: dict[int, str] = {id(mod): name for name, mod in modulators.items()}
    index = {name: i for i, name in enumerate(names)}
    adj: dict[str, set[str]] = {name: set() for name in names}
    deps: dict[str, set[str]] = {name: set() for name in names}
    incoming: dict[str, list[ModulatorRoute]] = {name: [] for name in names}

    def _resolve_name(ref: Any) -> str | None:
        if isinstance(ref, str) and ref in modulators:
            return ref
        return obj_to_name.get(id(ref))

    def _add_edge(src: str, dst: str) -> None:
        if src == dst:
            raise ValueError(f"Modulation cycle detected: {src} -> {src}")
        if dst not in adj[src]:
            adj[src].add(dst)
            deps[dst].add(src)

    # Implicit dependencies from MacroKnob.automation pointing to another registered modulator.
    for name, mod in modulators.items():
        if isinstance(mod, MacroKnob) and mod.automation is not None:
            auto_name = _resolve_name(mod.automation)
            if auto_name is not None:
                _add_edge(auto_name, name)

    for route in routes:
        if not route.enabled:
            continue
        dst_name = _resolve_name(route.target)
        if dst_name is None:
            raise ValueError(f"Unknown target modulator '{route.target}' in ModulatorRoute")
        src_name = _resolve_name(route.source)
        if src_name is not None:
            _add_edge(src_name, dst_name)
        incoming[dst_name].append(route)

    heap: list[tuple[int, str]] = [
        (index[name], name) for name in names if not deps[name]
    ]
    heapq.heapify(heap)
    order: list[str] = []
    while heap:
        _, name = heapq.heappop(heap)
        order.append(name)
        for nxt in adj[name]:
            deps[nxt].discard(name)
            if not deps[nxt]:
                heapq.heappush(heap, (index[nxt], nxt))

    if len(order) != len(names):
        remaining = [name for name in names if name not in set(order)]
        rem_set = set(remaining)
        color: dict[str, int] = {}
        stack: list[str] = []
        cycle_path: list[str] | None = None

        def _dfs(node: str) -> list[str] | None:
            color[node] = 1
            stack.append(node)
            for nxt in sorted(adj[node], key=lambda x: index[x]):
                if nxt not in rem_set:
                    continue
                state = color.get(nxt, 0)
                if state == 0:
                    found = _dfs(nxt)
                    if found is not None:
                        return found
                elif state == 1:
                    start = stack.index(nxt)
                    return [*stack[start:], nxt]
            stack.pop()
            color[node] = 2
            return None

        for name in remaining:
            if color.get(name, 0) == 0:
                cycle_path = _dfs(name)
                if cycle_path is not None:
                    break
        cycle_nodes = cycle_path if cycle_path is not None else [*remaining, remaining[0]]
        raise ValueError(f"Modulation cycle detected: {' -> '.join(cycle_nodes)}")

    n = max(0, int(num_samples))
    trig_map = triggers or {}
    gate_map = gates or {}
    evaluated: dict[str, np.ndarray] = {}

    for name in order:
        mod = modulators[name]
        param_curves: dict[str, np.ndarray] = {}
        for route in incoming[name]:
            src_name = _resolve_name(route.source)
            src_obj = modulators[src_name] if src_name is not None else route.source
            if src_name is not None and isinstance(src_obj, MacroKnob) and route.target_key is not None:
                # Map the upstream MacroKnob's already-evaluated normalized curve through target_key.
                ctrl = src_obj.evaluate(
                    timeline,
                    n,
                    target=route.target_key,
                    curve=evaluated[src_name],
                )
            elif src_name is not None:
                ctrl = evaluated[src_name]
            else:
                ctrl = evaluate_modulator(
                    src_obj,
                    timeline,
                    n,
                    trigger=route.trigger,
                    target=route.target_key,
                    gate=route.gate,
                )
            ctrl_arr = _align_curve(ctrl, n)
            mode = route.mode
            if mode is None:
                mode = "replace" if isinstance(src_obj, (AutomationLane, MacroKnob)) else "add"
            if mode not in ("add", "replace", "multiply"):
                raise ValueError(
                    f"Unknown modulation mode '{mode}'. Valid: add, replace, multiply"
                )
            param = str(route.param)
            depth = float(route.depth)
            base_default = _modulator_base_param(mod, param)
            if mode == "replace":
                vals = (
                    float(route.base) + depth * ctrl_arr
                    if route.base is not None
                    else depth * ctrl_arr
                )
            elif mode == "multiply":
                prev = (
                    param_curves[param].astype(np.float64)
                    if param in param_curves
                    else np.full(
                        n,
                        base_default if route.base is None else float(route.base),
                        dtype=np.float64,
                    )
                )
                vals = prev * (1.0 + depth * ctrl_arr)
            else:  # add
                prev = (
                    param_curves[param].astype(np.float64)
                    if param in param_curves
                    else np.full(
                        n,
                        base_default if route.base is None else float(route.base),
                        dtype=np.float64,
                    )
                )
                vals = prev + depth * ctrl_arr
            if route.min_value is not None:
                vals = np.maximum(vals, float(route.min_value))
            if route.max_value is not None:
                vals = np.minimum(vals, float(route.max_value))
            param_curves[param] = vals.astype(np.float32)

        # If MacroKnob.automation points to another registered modulator, feed its evaluated curve.
        if (
            isinstance(mod, MacroKnob)
            and mod.automation is not None
            and "value" not in param_curves
        ):
            auto_name = _resolve_name(mod.automation)
            if auto_name is not None:
                param_curves["value"] = evaluated[auto_name]

        evaluated[name] = evaluate_modulator(
            mod,
            timeline,
            n,
            trigger=trig_map.get(name),
            gate=gate_map.get(name),
            param_curves=param_curves or None,
        )

    return evaluated


class ModulationGraph:
    """Reusable cycle-checked DAG for nested modulator-to-modulator routing."""

    def __init__(self) -> None:
        self.modulators: dict[str, Any] = {}
        self.routes: list[ModulatorRoute] = []

    def add_modulator(self, name: str, modulator: Any) -> Any:
        self.modulators[str(name)] = modulator
        return modulator

    def add_route(
        self,
        source: Any,
        target: Any,
        param: str,
        *,
        depth: float = 1.0,
        base: float | None = None,
        mode: Literal["add", "replace", "multiply"] | None = None,
        enabled: bool = True,
        min_value: float | None = None,
        max_value: float | None = None,
        target_key: str | None = None,
        trigger: Any = None,
        gate: Any = None,
    ) -> ModulatorRoute:
        route = ModulatorRoute(
            source=source,
            target=target,
            param=str(param),
            depth=float(depth),
            base=None if base is None else float(base),
            mode=mode,
            enabled=bool(enabled),
            min_value=min_value,
            max_value=max_value,
            target_key=target_key,
            trigger=trigger,
            gate=gate,
        )
        self.routes.append(route)
        return route

    def evaluate(
        self,
        timeline: Timeline,
        num_samples: int,
        *,
        triggers: Mapping[str, AudioBuffer | None] | None = None,
        gates: Mapping[str, np.ndarray | Sequence[float] | None] | None = None,
    ) -> dict[str, np.ndarray]:
        return evaluate_modulation_graph(
            self.modulators,
            self.routes,
            timeline,
            num_samples,
            triggers=triggers,
            gates=gates,
        )
