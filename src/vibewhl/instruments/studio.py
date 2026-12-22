"""Professional Studio & Cinematic Instrument Bundle (`StudioBundle`).

Renders dry, bus-ready studio stems from studio-grade SoundFonts (`MuseScore_General.sf2`,
`GeneralUser-GS.sf2`, `FluidR3_GM.sf2`) and pure-Python multi-sample studio SFZ banks
(`salamander-piano`, `vsco2-ce`, `vcsl`, `sm-drums`, `virtuosity-drums`, `jrhodes3c`, etc.),
with full MIDI CC (sustain pedal, modwheel, expression) and pitch-bend support.

By design, instruments render WITHOUT baked-in room reverb so every track can feed
into a Session's shared Convolution Reverb / Delay Aux Buses for a cohesive mix.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import ClassVar

import numpy as np

from vibewhl.assets import (
    SFZ_BANK_REGISTRY,
    STUDIO_SFZ_DEFAULTS,
    STUDIO_SOUNDFONT,
    StudioRoleSpec,
    ensure_sfz_bank,
    ensure_soundfont,
    get_assets_dir,
    is_sfz_bank_cached,
)
from vibewhl.core.buffer import AudioBuffer
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent, Timeline
from vibewhl.fx.chain import FXChain
from vibewhl.instruments.sfz import SFZInstrument
from vibewhl.instruments.soundfont import SoundFont


def _remap_channel(notes: Sequence[NoteEvent], channel: int) -> list[NoteEvent]:
    return [n.model_copy(update={"channel": channel}) for n in notes]


def _humanize_notes(
    notes: Sequence[NoteEvent],
    *,
    seed: int = 101,
    timing_jitter_beats: float = 0.012,
    vel_jitter: int = 5,
) -> list[NoteEvent]:
    rng = np.random.default_rng(seed)
    out: list[NoteEvent] = []
    for n in notes:
        dt = float(rng.uniform(-timing_jitter_beats, timing_jitter_beats))
        dv = int(rng.integers(-vel_jitter, vel_jitter + 1))
        out.append(
            n.model_copy(
                update={
                    "start_beat": max(0.0, n.start_beat + dt),
                    "velocity": int(np.clip(n.velocity + dv, 1, 127)),
                }
            )
        )
    return out


class StudioBundle:
    """Studio & cinematic multi-sampled instrument palette with dry, bus-ready stems."""

    STUDIO_METHOD_ROLES: ClassVar[dict[str, str]] = {
        "rock_drums": "acoustic_drums",
        "timpani": "timpani",
        "grand_piano": "grand_piano",
        "bright_piano": "bright_piano",
        "harp": "harp",
        "strings": "strings",
        "cello_section": "cello",
        "french_horns": "brass",
        "brass_section": "brass_section",
        "choir": "choir",
        "electric_guitar_power": "rock_guitar",
        "electric_guitar_lead": "rock_guitar",
        "electric_bass": "electric_bass",
        "synth_lead": "synth_lead",
    }

    def __init__(
        self,
        soundfont: str | Path = STUDIO_SOUNDFONT,
        *,
        cache_dir: str | Path | None = None,
        prefer_sfz: bool | None = None,
    ) -> None:
        p = Path(soundfont)
        is_explicit_path = p.exists()
        self.cache_dir: str | Path | None = cache_dir
        self.prefer_sfz: bool = (not is_explicit_path) if prefer_sfz is None else bool(prefer_sfz)
        self._sfz_cache: dict[str, SFZInstrument | None] = {}
        if is_explicit_path:
            self.sf = SoundFont(p)
        else:
            self.sf = SoundFont(ensure_soundfont(str(soundfont), cache_dir=cache_dir))

    @staticmethod
    def _sfz_bank_dir(bank_name: str | Path, cache_dir: str | Path | None = None) -> Path:
        """Resolve a bank directory without downloading when it already exists on disk."""
        candidate = Path(bank_name)
        name = str(bank_name)
        if name not in SFZ_BANK_REGISTRY and candidate.is_dir():
            return candidate.resolve()
        if name in SFZ_BANK_REGISTRY:
            # Registry names always refer to the managed, version-checked bank.
            # Pass a directory path explicitly to opt into local patch loading.
            return ensure_sfz_bank(name, cache_dir=cache_dir)
        local = get_assets_dir(cache_dir, create=False) / "sfz" / str(bank_name)
        if local.is_dir() and any(local.rglob("*.sfz")):
            return local
        return ensure_sfz_bank(str(bank_name), cache_dir=cache_dir)

    @staticmethod
    def list_sfz_patches(
        bank_name: str | Path,
        pattern: str = "*.sfz",
        *,
        cache_dir: str | Path | None = None,
    ) -> list[Path]:
        """List ``.sfz`` patches inside a downloaded SFZ bank (sorted absolute paths).

        ``bank_name`` may be a registry name (``"sso"``) or a path to a bank
        directory. An already-downloaded bank is listed in place; only a
        missing bank triggers ``ensure_sfz_bank``.
        """
        bank_dir = StudioBundle._sfz_bank_dir(bank_name, cache_dir=cache_dir)
        return sorted(bank_dir.rglob(pattern))

    @staticmethod
    def resolve_sfz_patch(
        bank_name: str | Path,
        query: str,
        *,
        cache_dir: str | Path | None = None,
    ) -> Path:
        """Fuzzy-resolve a patch inside a bank: case-insensitive substring of stem or relative path.

        Exact stem matches win, then shortest matching path. Raises
        ``FileNotFoundError`` listing available patch stems when nothing matches.
        """
        q = query.strip().lower()
        q = q.removesuffix(".sfz")
        if not q:
            raise ValueError("SFZ patch query must be non-empty")
        bank_dir = StudioBundle._sfz_bank_dir(bank_name, cache_dir=cache_dir)
        patches = sorted(bank_dir.rglob("*.sfz"))

        def _score(p: Path) -> tuple[int, int, str] | None:
            stem = p.stem.lower()
            rel = p.relative_to(bank_dir).as_posix().lower()
            if stem == q:
                return (0, len(rel), rel)
            if rel == q or rel.removesuffix(".sfz") == q:
                return (1, len(rel), rel)
            if q in stem:
                return (2, len(rel), rel)
            if q in rel:
                return (3, len(rel), rel)
            return None

        scored = [(s, p) for p in patches if (s := _score(p)) is not None]
        if not scored:
            available = ", ".join(p.stem for p in patches[:20])
            raise FileNotFoundError(
                f"No SFZ patch matching '{query}' in bank '{bank_name}'. Available: {available}"
            )
        scored.sort(key=lambda item: item[0])
        return scored[0][1]

    @staticmethod
    def find_sfz_patch(
        bank_name: str | Path,
        query: str,
        *,
        cache_dir: str | Path | None = None,
    ) -> Path | None:
        """Like `resolve_sfz_patch` but returns ``None`` instead of raising."""
        try:
            return StudioBundle.resolve_sfz_patch(bank_name, query, cache_dir=cache_dir)
        except FileNotFoundError:
            return None

    # Friendly alias: substring lookup reads naturally as "get this patch".
    get_sfz_patch = resolve_sfz_patch

    @staticmethod
    def studio_roles() -> dict[str, StudioRoleSpec]:
        """Return canonical studio instrument roles mapped to studio-tier SFZ banks."""
        return dict(STUDIO_SFZ_DEFAULTS)

    @staticmethod
    def load_studio_instrument(
        role: str,
        *,
        patch_query: str | None = None,
        cache_dir: str | Path | None = None,
    ) -> SFZInstrument:
        """Load the default studio-tier multi-sample SFZ instrument for a musical role.

        Examples: ``StudioBundle.load_studio_instrument("grand_piano")``,
        ``StudioBundle.load_studio_instrument("acoustic_drums")``,
        ``StudioBundle.load_studio_instrument("strings")``.
        """
        key = role.strip().lower()
        if key not in STUDIO_SFZ_DEFAULTS:
            valid = ", ".join(sorted(STUDIO_SFZ_DEFAULTS))
            raise ValueError(f"Unknown studio role '{role}'. Available: {valid}")
        spec = STUDIO_SFZ_DEFAULTS[key]
        query = patch_query if patch_query is not None else spec.patch_query
        found = StudioBundle.find_sfz_patch(spec.bank, query, cache_dir=cache_dir)
        if found is not None:
            return SFZInstrument(found)
        return StudioBundle.load_sfz(spec.bank, "*.sfz", cache_dir=cache_dir)

    @staticmethod
    def load_sfz(
        bank_name: str,
        pattern: str = "*.sfz",
        *,
        cache_dir: str | Path | None = None,
    ) -> SFZInstrument:
        """Load a multi-sample SFZ instrument from a cached/downloaded SFZ bank.

        ``pattern`` is a glob (default ``"*.sfz"`` = first patch); a plain
        non-glob string is treated as a friendly substring query instead,
        e.g. ``load_sfz("sso", "1st Violins")``.
        """
        if pattern != "*.sfz" and not any(ch in pattern for ch in "*?["):
            return SFZInstrument(StudioBundle.resolve_sfz_patch(bank_name, pattern, cache_dir=cache_dir))
        bank_dir = StudioBundle._sfz_bank_dir(bank_name, cache_dir=cache_dir)
        matches = sorted(bank_dir.rglob(pattern))
        if not matches:
            raise FileNotFoundError(f"No SFZ matching '{pattern}' found in {bank_dir}")
        return SFZInstrument(matches[0])

    def _try_load_cached_role_sfz(self, role: str) -> SFZInstrument | None:
        """Load a cached studio SFZ patch for ``role`` without ever triggering downloads."""
        if role in self._sfz_cache:
            return self._sfz_cache[role]
        spec = STUDIO_SFZ_DEFAULTS.get(role)
        if spec is None:
            self._sfz_cache[role] = None
            return None
        bank_dir = is_sfz_bank_cached(spec.bank, cache_dir=self.cache_dir)
        if bank_dir is None:
            self._sfz_cache[role] = None
            return None
        patch = StudioBundle.find_sfz_patch(bank_dir, spec.patch_query)
        if patch is None:
            matches = sorted(bank_dir.rglob("*.sfz"))
            patch = matches[0] if matches else None
        if patch is None:
            self._sfz_cache[role] = None
            return None
        try:
            inst = SFZInstrument(patch)
        except (OSError, ValueError, RuntimeError):
            self._sfz_cache[role] = None
            return None
        self._sfz_cache[role] = inst
        return inst

    def _render_role_or_prog(
        self,
        role: str,
        notes: Sequence[NoteEvent],
        *,
        program: int,
        default_program: int | None = None,
        channel: int = 0,
        bank: int | None = None,
        timeline: Timeline | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 0.5,
        gain: float = 0.72,
        fx: FXChain | None = None,
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
    ) -> AudioBuffer:
        """Render via cached studio SFZ for ``role`` when available, else fall back to ``self.sf``."""
        if self.prefer_sfz and (default_program is None or program == default_program):
            inst = self._try_load_cached_role_sfz(role)
            if inst is not None:
                buf = inst.render(
                    notes,
                    timeline=timeline,
                    duration_seconds=duration_seconds,
                    tail_seconds=tail_seconds,
                    gain=gain,
                    cc_events=cc_events,
                    pitch_bends=pitch_bends,
                )
                return fx.process(buf) if fx is not None else buf
        return self._render_prog(
            notes,
            program=program,
            channel=channel,
            bank=bank,
            timeline=timeline,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            gain=gain,
            fx=fx,
            cc_events=cc_events,
            pitch_bends=pitch_bends,
        )

    def _render_prog(
        self,
        notes: Sequence[NoteEvent],
        *,
        program: int,
        channel: int = 0,
        bank: int | None = None,
        timeline: Timeline | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 0.5,
        gain: float = 0.72,
        fx: FXChain | None = None,
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
    ) -> AudioBuffer:
        mapped = _remap_channel(notes, channel)
        banks = {channel: bank} if bank is not None else None
        buf = self.sf.render(
            mapped,
            timeline=timeline,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            programs={channel: program},
            banks=banks,
            gain=gain,
            cc_events=cc_events,
            pitch_bends=pitch_bends,
        )
        return fx.process(buf) if fx is not None else buf

    def rock_drums(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_seconds: float | None = None,
        kit_program: int = 16,
    ) -> AudioBuffer:
        """Dry, punchy multi-sampled studio rock/power drum kit (Channel 9)."""
        fx = (
            FXChain()
            .highpass(28.0)
            .low_shelf(80.0, +2.0)
            .peak_eq(320.0, -2.0, q=1.0)
            .peak_eq(4200.0, +2.0, q=0.9)
            .compressor(threshold_db=-14.0, ratio=3.2, attack_ms=10.0, release_ms=70.0)
        )
        return self._render_role_or_prog(
            self.STUDIO_METHOD_ROLES["rock_drums"],
            notes,
            program=kit_program,
            default_program=16,
            channel=9,
            bank=128,
            timeline=timeline,
            duration_seconds=duration_seconds,
            gain=0.85,
            fx=fx,
        )

    def timpani(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_seconds: float | None = None,
    ) -> AudioBuffer:
        """Orchestral Timpani (GM Program 47) with tight cinematic low-end."""
        fx = (
            FXChain()
            .highpass(34.0)
            .low_shelf(95.0, +3.0)
            .peak_eq(280.0, -2.5, q=1.0)
            .compressor(threshold_db=-16.0, ratio=2.8, attack_ms=12.0, release_ms=110.0)
            .mono_below(110.0)
        )
        return self._render_role_or_prog(
            self.STUDIO_METHOD_ROLES["timpani"],
            notes,
            program=47,
            timeline=timeline,
            duration_seconds=duration_seconds,
            gain=0.85,
            fx=fx,
        )

    def grand_piano(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_seconds: float | None = None,
        cc_events: Sequence[CCEvent] | None = None,
    ) -> AudioBuffer:
        """Clean, dry Studio Acoustic Grand Piano (supports CC64 sustain pedal)."""
        fx = (
            FXChain()
            .highpass(65.0)
            .peak_eq(260.0, -1.5, q=1.0)
            .peak_eq(3200.0, +1.8, q=0.8)
            .compressor(threshold_db=-16.0, ratio=2.0, attack_ms=14.0, release_ms=110.0)
        )
        return self._render_role_or_prog(
            self.STUDIO_METHOD_ROLES["grand_piano"],
            notes,
            program=0,
            timeline=timeline,
            duration_seconds=duration_seconds,
            gain=0.74,
            fx=fx,
            cc_events=cc_events,
        )

    def bright_piano(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_seconds: float | None = None,
        cc_events: Sequence[CCEvent] | None = None,
    ) -> AudioBuffer:
        """Crisp Bright Acoustic Piano for rhythmic pop/rock chords."""
        fx = (
            FXChain()
            .highpass(140.0)
            .peak_eq(3800.0, +2.0, q=0.9)
            .compressor(threshold_db=-16.0, ratio=2.4, attack_ms=8.0, release_ms=80.0)
        )
        return self._render_role_or_prog(
            self.STUDIO_METHOD_ROLES["bright_piano"],
            notes,
            program=1,
            timeline=timeline,
            duration_seconds=duration_seconds,
            gain=0.72,
            fx=fx,
            cc_events=cc_events,
        )

    def harp(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_seconds: float | None = None,
    ) -> AudioBuffer:
        """Orchestral Concert Harp (GM Program 46) for shimmering cinema arpeggios."""
        fx = FXChain().highpass(160.0).high_shelf(6500.0, +2.0)
        return self._render_role_or_prog(
            self.STUDIO_METHOD_ROLES["harp"],
            notes,
            program=46,
            timeline=timeline,
            duration_seconds=duration_seconds,
            gain=0.76,
            fx=fx,
        )

    def strings(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_seconds: float | None = None,
        cc_events: Sequence[CCEvent] | None = None,
        program: int = 48,
    ) -> AudioBuffer:
        """Lush orchestral string ensemble (phase-safe stereo width, no comb-filter Haas)."""
        fx = (
            FXChain()
            .highpass(140.0)
            .peak_eq(380.0, -2.0, q=1.0)
            .high_shelf(7500.0, +1.8)
            .lowpass(12000.0)
            .stereo_width(1.25)
        )
        return self._render_role_or_prog(
            self.STUDIO_METHOD_ROLES["strings"],
            notes,
            program=program,
            default_program=48,
            timeline=timeline,
            duration_seconds=duration_seconds,
            gain=0.72,
            fx=fx,
            cc_events=cc_events,
        )

    def cello_section(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_seconds: float | None = None,
        cc_events: Sequence[CCEvent] | None = None,
    ) -> AudioBuffer:
        """Warm, resonant low strings / Cello (GM Program 42) for cinematic foundation."""
        fx = (
            FXChain()
            .highpass(55.0)
            .low_shelf(130.0, +2.0)
            .peak_eq(340.0, -2.0, q=1.0)
            .lowpass(5500.0)
            .mono_below(120.0)
        )
        return self._render_role_or_prog(
            self.STUDIO_METHOD_ROLES["cello_section"],
            notes,
            program=42,
            timeline=timeline,
            duration_seconds=duration_seconds,
            gain=0.78,
            fx=fx,
            cc_events=cc_events,
        )

    def french_horns(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_seconds: float | None = None,
        cc_events: Sequence[CCEvent] | None = None,
    ) -> AudioBuffer:
        """Epic cinematic French Horn section (GM Program 60) with warm brass saturation."""
        fx = (
            FXChain()
            .highpass(90.0)
            .peak_eq(900.0, +2.0, q=0.9)
            .lowpass(6800.0)
            .saturate(drive_db=4.5, mix=0.25)
            .compressor(threshold_db=-16.0, ratio=2.5, attack_ms=18.0, release_ms=120.0)
        )
        return self._render_role_or_prog(
            self.STUDIO_METHOD_ROLES["french_horns"],
            notes,
            program=60,
            timeline=timeline,
            duration_seconds=duration_seconds,
            gain=0.78,
            fx=fx,
            cc_events=cc_events,
        )

    def brass_section(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_seconds: float | None = None,
        cc_events: Sequence[CCEvent] | None = None,
    ) -> AudioBuffer:
        """Full Symphonic Brass Section (GM Program 61) for climactic cinema swells."""
        fx = (
            FXChain()
            .highpass(100.0)
            .peak_eq(1800.0, +2.0, q=0.9)
            .lowpass(8000.0)
            .saturate(drive_db=5.5, mix=0.28)
            .compressor(threshold_db=-15.0, ratio=3.0, attack_ms=12.0, release_ms=100.0)
        )
        return self._render_role_or_prog(
            self.STUDIO_METHOD_ROLES["brass_section"],
            notes,
            program=61,
            timeline=timeline,
            duration_seconds=duration_seconds,
            gain=0.76,
            fx=fx,
            cc_events=cc_events,
        )

    def choir(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_seconds: float | None = None,
        cc_events: Sequence[CCEvent] | None = None,
    ) -> AudioBuffer:
        """Epic Choir Aahs (GM Program 52) for cinematic harmonic lift."""
        fx = (
            FXChain()
            .highpass(180.0)
            .peak_eq(2600.0, +1.5, q=1.0)
            .lowpass(9500.0)
            .stereo_width(1.30)
        )
        return self._render_role_or_prog(
            self.STUDIO_METHOD_ROLES["choir"],
            notes,
            program=52,
            timeline=timeline,
            duration_seconds=duration_seconds,
            gain=0.68,
            fx=fx,
            cc_events=cc_events,
        )

    def electric_guitar_power(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_seconds: float | None = None,
        drive_db: float = 10.0,
    ) -> AudioBuffer:
        """True double-tracked stereo rhythm electric guitar with amp drive & speaker cab EQ."""
        cab_fx = (
            FXChain()
            .highpass(115.0)
            .distortion(drive_db=drive_db)
            .peak_eq(280.0, -3.5, q=1.0)
            .peak_eq(2400.0, +2.5, q=0.9)
            .lowpass(5800.0)
            .compressor(threshold_db=-15.0, ratio=3.0, attack_ms=6.0, release_ms=75.0)
        )
        take_l = self._render_role_or_prog(
            self.STUDIO_METHOD_ROLES["electric_guitar_power"],
            _humanize_notes(notes, seed=101, timing_jitter_beats=0.012),
            program=30,
            timeline=timeline,
            duration_seconds=duration_seconds,
            gain=0.68,
            fx=cab_fx,
        )
        take_r = self._render_role_or_prog(
            self.STUDIO_METHOD_ROLES["electric_guitar_power"],
            _humanize_notes(notes, seed=202, timing_jitter_beats=0.012),
            program=29,
            timeline=timeline,
            duration_seconds=duration_seconds,
            gain=0.68,
            fx=cab_fx,
        )
        n = min(take_l.num_samples, take_r.num_samples)
        l_mono = 0.5 * (take_l.data[0, :n] + take_l.data[1, :n])
        r_mono = 0.5 * (take_r.data[0, :n] + take_r.data[1, :n])
        stereo = np.stack([0.92 * l_mono + 0.14 * r_mono, 0.92 * r_mono + 0.14 * l_mono], axis=0)
        return AudioBuffer(stereo)

    def electric_guitar_lead(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_seconds: float | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
    ) -> AudioBuffer:
        """Singing distortion lead electric guitar (dry, ready for delay/reverb aux sends)."""
        fx = (
            FXChain()
            .highpass(150.0)
            .distortion(drive_db=11.0)
            .peak_eq(2600.0, +3.0, q=0.9)
            .lowpass(6200.0)
        )
        return self._render_role_or_prog(
            self.STUDIO_METHOD_ROLES["electric_guitar_lead"],
            notes,
            program=30,
            timeline=timeline,
            duration_seconds=duration_seconds,
            gain=0.72,
            fx=fx,
            pitch_bends=pitch_bends,
        )

    def electric_bass(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_seconds: float | None = None,
        program: int = 34,
    ) -> AudioBuffer:
        """Punchy picked/fingered studio electric bass with mono sub-end & compression."""
        fx = (
            FXChain()
            .highpass(32.0)
            .low_shelf(105.0, +3.5)
            .peak_eq(300.0, -3.0, q=1.0)
            .peak_eq(1200.0, +2.0, q=1.0)
            .lowpass(2400.0)
            .compressor(threshold_db=-16.0, ratio=4.0, attack_ms=6.0, release_ms=65.0)
            .mono_below(120.0)
        )
        return self._render_role_or_prog(
            self.STUDIO_METHOD_ROLES["electric_bass"],
            notes,
            program=program,
            default_program=34,
            timeline=timeline,
            duration_seconds=duration_seconds,
            gain=0.82,
            fx=fx,
        )

    def synth_lead(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_seconds: float | None = None,
        program: int = 80,
    ) -> AudioBuffer:
        """Dry studio square/saw synth lead ready for Aux delay & reverb."""
        fx = (
            FXChain()
            .highpass(260.0)
            .peak_eq(4200.0, +2.0, q=0.9)
            .lowpass(9500.0)
        )
        return self._render_role_or_prog(
            self.STUDIO_METHOD_ROLES["synth_lead"],
            notes,
            program=program,
            default_program=80,
            timeline=timeline,
            duration_seconds=duration_seconds,
            gain=0.68,
            fx=fx,
        )
