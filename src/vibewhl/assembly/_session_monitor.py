"""Non-printing Control Room bus and loudness-matched Reference A/B mixin for Session."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from vibewhl.core.analysis import analyze_audio, compare_to_reference
from vibewhl.core.buffer import AudioBuffer
from vibewhl.core.errors import ParameterValidationError, validate_finite_float
from vibewhl.fx.chain import FXChain
from vibewhl.fx.effect_rack import normalize_fx_chain

if TYPE_CHECKING:
    from vibewhl.assembly._session_typing import _SessionMixinHost
else:
    _SessionMixinHost = object


@dataclass
class ControlRoomConfig:
    """Monitoring-only Control Room chain (never printed by ``Session.render``)."""

    fx: FXChain | None = None
    dim_db: float = 0.0
    mono: bool = False
    enabled: bool = True

    def __post_init__(self) -> None:
        self.dim_db = validate_finite_float("ControlRoomConfig.dim_db", self.dim_db)
        self.mono = bool(self.mono)
        self.enabled = bool(self.enabled)


@dataclass(frozen=True)
class ReferenceABResult:
    """Loudness-matched Reference A/B comparison result."""

    mix: AudioBuffer
    reference: AudioBuffer
    reference_matched: AudioBuffer
    mix_lufs: float
    reference_lufs: float
    gain_offset_db: float
    loudness_matched: bool
    comparison: Any


class _SessionMonitorMixin(_SessionMixinHost):
    """Non-printing Control Room monitoring and loudness-matched Reference A/B."""

    def _ensure_monitor_state(self) -> ControlRoomConfig:
        cfg = getattr(self, "_control_room", None)
        if cfg is None:
            cfg = ControlRoomConfig()
            object.__setattr__(self, "_control_room", cfg)
        return cfg

    @property
    def control_room(self) -> ControlRoomConfig:
        """Non-printing Control Room monitoring configuration."""
        return self._ensure_monitor_state()

    @property
    def control_room_fx(self) -> FXChain | None:
        return self._ensure_monitor_state().fx

    @control_room_fx.setter
    def control_room_fx(self, value: Any) -> None:
        self._ensure_monitor_state().fx = normalize_fx_chain(value)

    def set_control_room(
        self,
        *,
        fx: Any = None,
        dim_db: float | None = None,
        mono: bool | None = None,
        enabled: bool | None = None,
    ) -> Any:
        """Configure the non-printing Control Room monitoring bus."""
        cfg = self._ensure_monitor_state()
        if fx is not None:
            cfg.fx = normalize_fx_chain(fx)
        if dim_db is not None:
            cfg.dim_db = validate_finite_float("dim_db", dim_db)
        if mono is not None:
            cfg.mono = bool(mono)
        if enabled is not None:
            cfg.enabled = bool(enabled)
        return self

    def monitor(
        self,
        buf: AudioBuffer | None = None,
        **render_kwargs: Any,
    ) -> AudioBuffer:
        """Audition a rendered mix through the non-printing Control Room bus."""
        if buf is not None:
            out = buf
        else:
            prev = self.render_preview(**render_kwargs)
            out = prev.audio if hasattr(prev, "audio") else prev
        cfg = self._ensure_monitor_state()
        if not cfg.enabled:
            return out
        cur = out
        if cfg.fx is not None:
            cur = cfg.fx.process(cur)
        if cfg.mono:
            cur = cur.apply_width(0.0)
        if abs(cfg.dim_db) > 1e-9:
            cur = cur.apply_gain_db(cfg.dim_db)
        return cur

    @property
    def reference_audio(self) -> AudioBuffer | None:
        return getattr(self, "_reference_audio", None)

    @property
    def reference_name(self) -> str | None:
        return getattr(self, "_reference_name", None)

    def set_reference(
        self,
        audio: AudioBuffer | str | Path,
        *,
        name: str = "reference",
    ) -> Any:
        """Attach a reference track for loudness-matched A/B comparison."""
        buf = audio if isinstance(audio, AudioBuffer) else AudioBuffer.load_wav(audio)
        object.__setattr__(self, "_reference_audio", buf)
        object.__setattr__(self, "_reference_name", str(name))
        return self

    def compare_ab(
        self,
        mix: AudioBuffer | None = None,
        *,
        reference: AudioBuffer | str | Path | None = None,
        match_loudness: bool = True,
        **render_kwargs: Any,
    ) -> ReferenceABResult:
        """Loudness-matched A/B comparison between ``mix`` (or rendered session) and ``reference``."""
        if mix is not None:
            mix_buf = mix
        else:
            prev = self.render_preview(**render_kwargs)
            mix_buf = prev.audio if hasattr(prev, "audio") else prev
        ref_buf: AudioBuffer | None
        if reference is not None:
            ref_buf = (
                reference
                if isinstance(reference, AudioBuffer)
                else AudioBuffer.load_wav(reference)
            )
        else:
            ref_buf = self.reference_audio
        if ref_buf is None:
            raise ParameterValidationError(
                "No reference audio provided. Pass reference=... or call session.set_reference(...).",
                parameter="reference",
                value=None,
                hint="Pass reference=AudioBuffer/path to compare_ab() or call session.set_reference(...).",
            )

        mix_rep = analyze_audio(mix_buf)
        ref_rep = analyze_audio(ref_buf)
        mix_lufs = float(mix_rep.integrated_lufs)
        ref_lufs = float(ref_rep.integrated_lufs)

        gain_offset_db = 0.0
        matched = False
        ref_matched = ref_buf
        if (
            match_loudness
            and np.isfinite(mix_lufs)
            and np.isfinite(ref_lufs)
            and mix_lufs > -70.0
            and ref_lufs > -70.0
        ):
            gain_offset_db = float(np.clip(mix_lufs - ref_lufs, -36.0, 36.0))
            ref_matched = ref_buf.apply_gain_db(gain_offset_db)
            matched = True

        comp = compare_to_reference(mix_buf, reference=ref_matched)
        return ReferenceABResult(
            mix=mix_buf,
            reference=ref_buf,
            reference_matched=ref_matched,
            mix_lufs=round(mix_lufs, 3),
            reference_lufs=round(ref_lufs, 3),
            gain_offset_db=round(gain_offset_db, 3),
            loudness_matched=matched,
            comparison=comp,
        )
