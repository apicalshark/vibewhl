"""Tests for the pure-Python SFZ multi-sample engine (velocity, round-robin, loops, CC)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from vibewhl.assets import get_starter_sfz
from vibewhl.core.buffer import SAMPLE_RATE
from vibewhl.core.timeline import (
    CCEvent,
    NoteEvent,
    Timeline,
    expression_swell,
    sustain_pedal_events,
)
from vibewhl.instruments.sfz import (
    _MAX_SFZ_INCLUDE_DEPTH,
    SFZInstrument,
    _apply_pitch_bend_resample,
    _apply_sfz_filter,
    parse_sfz,
)
from vibewhl.instruments.studio import StudioBundle


def _write_sine_wav(
    path: Path, freq_hz: float, dur_sec: float = 0.5, amp: float = 0.5
) -> None:
    t = np.arange(round(dur_sec * SAMPLE_RATE), dtype=np.float32) / SAMPLE_RATE
    sig = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    sf.write(str(path), np.column_stack([sig, sig]), SAMPLE_RATE)


def test_sfz_velocity_layers_round_robin_and_sustain(tmp_path: Path) -> None:
    _write_sine_wav(tmp_path / "soft_rr1.wav", 440.0, dur_sec=0.4, amp=0.25)
    _write_sine_wav(tmp_path / "soft_rr2.wav", 440.0, dur_sec=0.4, amp=0.35)
    _write_sine_wav(tmp_path / "loud.wav", 440.0, dur_sec=0.4, amp=0.80)

    sfz_file = tmp_path / "piano.sfz"
    sfz_file.write_text(
        """
<global>
ampeg_attack=0.005
ampeg_release=0.12
loop_mode=loop_continuous
loop_start=1000
loop_end=15000

<group>
lokey=c4 hikey=c5 pitch_keycenter=a4
<region> sample=soft_rr1.wav lovel=1 hivel=70 seq_length=2 seq_position=1
<region> sample=soft_rr2.wav lovel=1 hivel=70 seq_length=2 seq_position=2
<region> sample=loud.wav lovel=71 hivel=127
""",
        encoding="utf-8",
    )

    regions = parse_sfz(sfz_file)
    assert len(regions) == 3
    assert regions[0].lokey == 60
    assert regions[0].hikey == 72
    assert regions[0].pitch_keycenter == 69

    inst = SFZInstrument(sfz_file)
    tl = Timeline(bpm=120.0)
    notes = [
        NoteEvent(pitch=69, start_beat=0.0, duration_beats=0.5, velocity=50),
        NoteEvent(pitch=69, start_beat=1.0, duration_beats=0.5, velocity=50),
        NoteEvent(pitch=69, start_beat=2.0, duration_beats=1.5, velocity=115),
    ]
    # Add sustain pedal & expression swell
    ccs = sustain_pedal_events([0.0, 2.0]) + expression_swell(
        0.0, 4.0, start_val=40, peak_val=127
    )
    buf = inst.render(notes, timeline=tl, duration_beats=4.0, cc_events=ccs)
    assert buf.data.shape[0] == 2
    assert buf.rms_dbfs() > -35.0
    # Loud note at beat 2..3.5 should be clearly louder than soft note at beat 0..0.5
    s0, s1 = tl.beats_to_samples(0.0), tl.beats_to_samples(0.5)
    s2, s3 = tl.beats_to_samples(2.0), tl.beats_to_samples(3.0)
    rms_soft = float(np.sqrt(np.mean(buf.data[:, s0:s1] ** 2)))
    rms_loud = float(np.sqrt(np.mean(buf.data[:, s2:s3] ** 2)))
    assert rms_loud > rms_soft * 2.0


def test_sfz_keyswitch_selection(tmp_path: Path) -> None:
    _write_sine_wav(tmp_path / "sustain.wav", 330.0, dur_sec=0.3, amp=0.4)
    _write_sine_wav(tmp_path / "staccato.wav", 660.0, dur_sec=0.1, amp=0.7)

    sfz_file = tmp_path / "strings.sfz"
    sfz_file.write_text(
        """
<global> sw_lokey=24 sw_hikey=25
<region> sample=sustain.wav lokey=48 hikey=84 pitch_keycenter=60 sw_last=24
<region> sample=staccato.wav lokey=48 hikey=84 pitch_keycenter=60 sw_last=25
""",
        encoding="utf-8",
    )
    inst = SFZInstrument(sfz_file)
    tl = Timeline(bpm=120.0)
    notes = [
        NoteEvent(
            pitch=25, start_beat=0.0, duration_beats=0.1, velocity=100
        ),  # select staccato
        NoteEvent(pitch=60, start_beat=0.1, duration_beats=0.5, velocity=100),
    ]
    buf = inst.render(
        notes,
        timeline=tl,
        duration_beats=1.0,
        cc_events=[CCEvent(controller=11, value=127, beat=0.0)],
    )
    assert buf.peak_dbfs() > -12.0


def test_sfz_fil_keytrack_and_keytrack_alias(tmp_path: Path) -> None:
    """fil_keytrack (and keytrack alias) shifts filter cutoff with MIDI pitch."""
    sr = 48000
    t = np.arange(int(0.4 * sr), dtype=np.float32) / sr
    # Rich harmonic saw-like signal so lowpass cutoff differences are clearly measurable
    sig = sum((1.0 / k) * np.sin(2.0 * np.pi * 220.0 * k * t) for k in range(1, 25))
    sig = (sig / np.max(np.abs(sig)) * 0.6).astype(np.float32)
    wav_path = tmp_path / "saw.wav"
    sf.write(str(wav_path), np.stack([sig, sig], axis=1), sr)

    sfz_kt = tmp_path / "kt.sfz"
    sfz_kt.write_text(
        "<region> sample=saw.wav pitch_keycenter=60 lokey=0 hikey=127 "
        "fil_type=lpf_2p cutoff=1200 fil_keycenter=60 fil_keytrack=100\n",
        encoding="utf-8",
    )
    sfz_alias = tmp_path / "alias.sfz"
    sfz_alias.write_text(
        "<region> sample=saw.wav pitch_keycenter=60 lokey=0 hikey=127 "
        "fil_type=lpf_2p cutoff=1200 keytrack=100\n",
        encoding="utf-8",
    )

    inst = SFZInstrument(sfz_kt)
    inst_alias = SFZInstrument(sfz_alias)
    assert inst.regions[0].fil_keytrack == 100.0
    assert inst_alias.regions[0].fil_keytrack == 100.0

    tl = Timeline(bpm=120.0)
    low_buf = inst.render(
        [NoteEvent(pitch=48, start_beat=0.0, duration_beats=0.5, velocity=100)],
        timeline=tl,
        tail_seconds=0.05,
    )
    high_buf = inst.render(
        [NoteEvent(pitch=72, start_beat=0.0, duration_beats=0.5, velocity=100)],
        timeline=tl,
        tail_seconds=0.05,
    )

    def _centroid(buf: object) -> float:
        spec = np.abs(np.fft.rfft(buf.data[0].astype(np.float64)))
        freqs = np.fft.rfftfreq(len(buf.data[0]), 1.0 / sr)
        return float(np.sum(freqs * spec) / (np.sum(spec) + 1e-12))

    # Higher note with positive keytrack must have significantly higher spectral centroid
    assert _centroid(high_buf) > _centroid(low_buf) * 1.6


def test_sfz_fil_veltrack_and_fileg_envelope(tmp_path: Path) -> None:
    """fil_veltrack brightens harder hits; fileg_decay/fileg_depth sweeps cutoff over time."""
    sr = 48000
    t = np.arange(int(0.6 * sr), dtype=np.float32) / sr
    sig = sum((1.0 / k) * np.sin(2.0 * np.pi * 220.0 * k * t) for k in range(1, 30))
    sig = (sig / np.max(np.abs(sig)) * 0.6).astype(np.float32)
    wav_path = tmp_path / "saw.wav"
    sf.write(str(wav_path), np.stack([sig, sig], axis=1), sr)

    sfz_vel = tmp_path / "vel.sfz"
    sfz_vel.write_text(
        "<region> sample=saw.wav pitch_keycenter=60 lokey=0 hikey=127 "
        "fil_type=lpf_2p cutoff=500 fil_veltrack=3600\n",
        encoding="utf-8",
    )
    inst_vel = SFZInstrument(sfz_vel)
    tl = Timeline(bpm=120.0)
    soft = inst_vel.render(
        [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.8, velocity=30)],
        timeline=tl,
        tail_seconds=0.05,
    )
    hard = inst_vel.render(
        [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.8, velocity=127)],
        timeline=tl,
        tail_seconds=0.05,
    )

    def _hf_ratio(x: np.ndarray) -> float:
        spec = np.abs(np.fft.rfft(x.astype(np.float64))) ** 2
        freqs = np.fft.rfftfreq(len(x), 1.0 / sr)
        return float(np.sum(spec[freqs > 1500.0]) / (np.sum(spec) + 1e-12))

    assert _hf_ratio(hard.data[0]) > _hf_ratio(soft.data[0]) * 2.0

    # Filter envelope: bright attack decaying to dark sustain
    sfz_eg = tmp_path / "eg.sfz"
    sfz_eg.write_text(
        "<region> sample=saw.wav pitch_keycenter=60 lokey=0 hikey=127 "
        "fil_type=lpf_2p cutoff=450 fileg_attack=0.0 fileg_decay=0.12 fileg_sustain=0 fileg_depth=4800\n",
        encoding="utf-8",
    )
    inst_eg = SFZInstrument(sfz_eg)
    eg_buf = inst_eg.render(
        [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=120)],
        timeline=tl,
        tail_seconds=0.05,
    )
    early_hf = _hf_ratio(eg_buf.data[0, : int(0.05 * sr)])
    late_hf = _hf_ratio(eg_buf.data[0, int(0.25 * sr) : int(0.40 * sr)])
    assert early_hf > late_hf * 3.0


def test_sfz_rejects_escaped_includes_samples_and_default_path(tmp_path: Path) -> None:
    outside_inc = tmp_path / "outside_marker.sfz"
    outside_inc.write_text(
        "<region> sample=from_outside.wav key=61\n", encoding="utf-8"
    )
    outside_wav = tmp_path / "outside_marker.wav"
    _write_sine_wav(outside_wav, 440.0, dur_sec=0.1, amp=0.5)

    bank_dir = tmp_path / "bank"
    bank_dir.mkdir()

    # 1. Combined relative #include and sample escape (boundary check)
    sfz_both = bank_dir / "instrument.sfz"
    sfz_both.write_text(
        '#include "../outside_marker.sfz"\n<region> sample=../outside_marker.wav key=60\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="escapes allowed root"):
        parse_sfz(sfz_both)

    # 2. Relative #include escape alone
    sfz_rel_inc = bank_dir / "rel_inc.sfz"
    sfz_rel_inc.write_text('#include "../outside_marker.sfz"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="escapes allowed root"):
        parse_sfz(sfz_rel_inc)

    # 3. Absolute #include path
    sfz_abs_inc = bank_dir / "abs_inc.sfz"
    sfz_abs_inc.write_text(f'#include "{outside_inc.as_posix()}"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="must be relative"):
        parse_sfz(sfz_abs_inc)

    # 4. Relative sample= escape alone
    sfz_rel_sample = bank_dir / "rel_sample.sfz"
    sfz_rel_sample.write_text(
        "<region> sample=../outside_marker.wav key=60\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="escapes allowed root"):
        parse_sfz(sfz_rel_sample)

    # 5. Absolute sample= path
    sfz_abs_sample = bank_dir / "abs_sample.sfz"
    sfz_abs_sample.write_text(
        f"<region> sample={outside_wav.as_posix()} key=60\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="must be relative"):
        parse_sfz(sfz_abs_sample)

    # 6. Escaping default_path=../
    sfz_def_path = bank_dir / "def_path.sfz"
    sfz_def_path.write_text(
        "<control>\ndefault_path=../\n<region> sample=outside_marker.wav key=60\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="escapes allowed root"):
        parse_sfz(sfz_def_path)

    # 7. Absolute default_path
    sfz_abs_def = bank_dir / "abs_def.sfz"
    sfz_abs_def.write_text(
        f"<control>\ndefault_path={tmp_path.as_posix()}/\n<region> sample=outside_marker.wav key=60\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="must be relative"):
        parse_sfz(sfz_abs_def)


def test_sfz_rejects_symlinks_escaping_bank_root(tmp_path: Path) -> None:
    outside_inc = tmp_path / "secret.sfz"
    outside_inc.write_text("<region> sample=inside.wav key=60\n", encoding="utf-8")
    outside_wav = tmp_path / "secret.wav"
    _write_sine_wav(outside_wav, 330.0, dur_sec=0.1, amp=0.5)

    bank_dir = tmp_path / "bank"
    bank_dir.mkdir()
    _write_sine_wav(bank_dir / "inside.wav", 440.0, dur_sec=0.1, amp=0.5)

    link_inc = bank_dir / "link.sfz"
    link_inc.symlink_to(outside_inc)
    sfz_inc = bank_dir / "use_inc_link.sfz"
    sfz_inc.write_text('#include "link.sfz"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="escapes allowed root"):
        parse_sfz(sfz_inc)

    link_wav = bank_dir / "link.wav"
    link_wav.symlink_to(outside_wav)
    sfz_wav = bank_dir / "use_wav_link.sfz"
    sfz_wav.write_text("<region> sample=link.wav key=60\n", encoding="utf-8")
    with pytest.raises(ValueError, match="escapes allowed root"):
        parse_sfz(sfz_wav)

    # Direct _load_sample defense-in-depth check
    sfz_ok = bank_dir / "ok.sfz"
    sfz_ok.write_text("<region> sample=inside.wav key=60\n", encoding="utf-8")
    inst = SFZInstrument(sfz_ok)
    with pytest.raises(ValueError, match="escapes allowed root"):
        inst._load_sample(outside_wav)
    with pytest.raises(ValueError, match="escapes allowed root"):
        inst._load_sample(link_wav)


def test_sfz_allows_nested_bank_root_and_bundled_starter_patches(
    tmp_path: Path,
) -> None:
    # Multi-folder third-party bank layout: Programs/*.sfz -> ../Includes/ & ../Samples/
    bank_dir = tmp_path / "nested_bank"
    programs_dir = bank_dir / "Programs"
    includes_dir = bank_dir / "Includes"
    samples_dir = bank_dir / "Samples"
    programs_dir.mkdir(parents=True)
    includes_dir.mkdir(parents=True)
    samples_dir.mkdir(parents=True)

    _write_sine_wav(samples_dir / "note_c4.wav", 261.63, dur_sec=0.25, amp=0.5)
    (includes_dir / "common.sfzh").write_text(
        "<global>\nampeg_attack=0.005\nampeg_release=0.05\n",
        encoding="utf-8",
    )
    sfz_file = programs_dir / "Violin.sfz"
    sfz_file.write_text(
        '<control>\ndefault_path=../Samples/\n#include "../Includes/common.sfzh"\n'
        "<region> sample=note_c4.wav key=60\n",
        encoding="utf-8",
    )

    # Without root_dir, escaping Programs/ is rejected
    with pytest.raises(ValueError, match="escapes allowed root"):
        parse_sfz(sfz_file)

    # With explicit root_dir=bank_dir, nested bank parses and renders cleanly
    tl = Timeline(bpm=120.0)
    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100)]
    inst = SFZInstrument(sfz_file, root_dir=bank_dir)
    assert inst.root_dir == bank_dir.resolve()
    buf = inst.render(notes, timeline=tl, duration_beats=0.5, tail_seconds=0.05)
    assert buf.peak_dbfs() > -20.0

    # StudioBundle.load_sfz passes root_dir=bank_dir for both glob and substring lookup
    inst_glob = StudioBundle.load_sfz(bank_dir)
    assert inst_glob.root_dir == bank_dir.resolve()
    assert (
        inst_glob.render(
            notes, timeline=tl, duration_beats=0.5, tail_seconds=0.05
        ).peak_dbfs()
        > -20.0
    )

    inst_query = StudioBundle.load_sfz(bank_dir, "Violin")
    assert inst_query.root_dir == bank_dir.resolve()
    assert (
        inst_query.render(
            notes, timeline=tl, duration_beats=0.5, tail_seconds=0.05
        ).peak_dbfs()
        > -20.0
    )

    # Escaping bank_dir itself is still rejected even with root_dir=bank_dir
    escaped_sfz = programs_dir / "Escaped.sfz"
    escaped_sfz.write_text(
        "<region> sample=../../outside.wav key=60\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="escapes allowed root"):
        SFZInstrument(escaped_sfz, root_dir=bank_dir)

    # Bundled starter SFZ patches (using default_path=../samples/...) still render without explicit root_dir
    starter = SFZInstrument(get_starter_sfz("piano"))
    starter_buf = starter.render(
        notes, timeline=tl, duration_beats=0.5, tail_seconds=0.05
    )
    assert starter_buf.peak_dbfs() > -30.0


def test_sfz_preprocessor_rejects_diamond_include_dag(tmp_path: Path) -> None:
    """Acyclic diamond #include DAGs must fail fast instead of expanding exponentially."""
    depth = 12
    for i in range(depth):
        (tmp_path / f"f{i}.sfz").write_text(
            f'#include "f{i + 1}.sfz"\n#include "f{i + 1}.sfz"\n',
            encoding="utf-8",
        )
    (tmp_path / f"f{depth}.sfz").write_text(
        "<region> sample=marker.wav\n", encoding="utf-8"
    )

    with pytest.raises(ValueError, match="#include count"):
        parse_sfz(tmp_path / "f0.sfz")


def test_sfz_preprocessor_rejects_deep_include_nesting(tmp_path: Path) -> None:
    """Linear #include chains exceeding the maximum depth cap must raise ValueError."""
    depth = _MAX_SFZ_INCLUDE_DEPTH + 1
    for i in range(depth):
        (tmp_path / f"level_{i}.sfz").write_text(
            f'#include "level_{i + 1}.sfz"\n',
            encoding="utf-8",
        )
    (tmp_path / f"level_{depth}.sfz").write_text(
        "<region> sample=note.wav\n", encoding="utf-8"
    )

    with pytest.raises(ValueError, match="#include depth"):
        parse_sfz(tmp_path / "level_0.sfz")


def test_sfz_preprocessor_rejects_chained_define_expansion(tmp_path: Path) -> None:
    """Chained #define macros without #include must respect the expanded size cap."""
    # Keys have descending lengths so sorted(defines, key=len, reverse=True) chains them.
    lines = ["#define $m1 " + ("x" * 64)]
    for idx in range(2, 10):
        prev_key = "$" + ("m" * (idx - 1)) + str(idx - 1)
        curr_key = "$" + ("m" * idx) + str(idx)
        lines.append(f"#define {curr_key} {prev_key * 8}")
    top_key = "$" + ("m" * 9) + "9"
    lines.append(f"<region> sample={top_key}.wav")

    sfz_file = tmp_path / "macro_bomb.sfz"
    sfz_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="expanded size"):
        parse_sfz(sfz_file)


def test_sfz_preprocessor_allows_direct_cycle_and_valid_multifile_bank(
    tmp_path: Path,
) -> None:
    """Direct #include cycles terminate safely and valid multi-file banks parse normally."""
    # Direct cycle: a.sfz -> b.sfz -> a.sfz
    (tmp_path / "a.sfz").write_text(
        '<region> sample=a.wav key=60\n#include "b.sfz"\n',
        encoding="utf-8",
    )
    (tmp_path / "b.sfz").write_text(
        '<region> sample=b.wav key=62\n#include "a.sfz"\n',
        encoding="utf-8",
    )
    cycle_regions = parse_sfz(tmp_path / "a.sfz")
    assert [r.pitch_keycenter for r in cycle_regions] == [60, 62]

    # Valid multi-file bank with shared macros and nested includes within limits
    sub = tmp_path / "mappings"
    sub.mkdir()
    (sub / "common.sfz").write_text(
        "#define $REL 0.25\n<global> ampeg_release=$REL\n",
        encoding="utf-8",
    )
    (sub / "low.sfz").write_text(
        "<region> sample=low.wav lokey=36 hikey=59 pitch_keycenter=48\n",
        encoding="utf-8",
    )
    (sub / "high.sfz").write_text(
        "<region> sample=high.wav lokey=60 hikey=84 pitch_keycenter=72\n",
        encoding="utf-8",
    )
    root_sfz = tmp_path / "bank.sfz"
    root_sfz.write_text(
        '#include "mappings/common.sfz"\n'
        '#include "mappings/low.sfz"\n'
        '#include "mappings/high.sfz"\n',
        encoding="utf-8",
    )

    regions = parse_sfz(root_sfz)
    assert len(regions) == 2
    assert regions[0].pitch_keycenter == 48
    assert regions[1].pitch_keycenter == 72
    assert all(r.ampeg_release == pytest.approx(0.25) for r in regions)


def test_sfz_pitch_bend_sfdr_and_alias_rejection() -> None:
    """Kaiser-windowed sinc pitch bend achieves >90 dB SFDR (+7 st 4 kHz) and >100 dB alias rejection (14 kHz +12 st)."""
    n_in = SAMPLE_RATE
    t = np.arange(n_in, dtype=np.float64) / SAMPLE_RATE

    # 1. 4 kHz sine bent +7 semitones (both constant and time-varying around +7 st)
    sig_4k = np.sin(2.0 * np.pi * 4000.0 * t).astype(np.float32)
    stereo_4k = np.vstack([sig_4k, sig_4k])
    expected_hz = 4000.0 * (2.0 ** (7.0 / 12.0))

    def _measure_sfdr_db(x: np.ndarray, target_hz: float) -> float:
        seg = x[2048:-2048].astype(np.float64)
        win = np.blackman(len(seg))
        spec = np.abs(np.fft.rfft(seg * win))
        spec_db = 20.0 * np.log10(spec / (np.max(spec) + 1e-15) + 1e-15)
        freqs = np.fft.rfftfreq(len(seg), 1.0 / SAMPLE_RATE)
        spurs = spec_db[np.abs(freqs - target_hz) > 100.0]
        return float(-np.max(spurs))

    pb_const = np.full(24000, 7.0, dtype=np.float32)
    y_const = _apply_pitch_bend_resample(stereo_4k, pb_const, 24000)
    assert _measure_sfdr_db(y_const[0], expected_hz) > 90.0

    # Micro-ramped (+6.9995 -> +7.0005 st) forces the time-varying Kaiser-sinc LUT path
    pb_lut = np.linspace(6.9995, 7.0005, 24000, dtype=np.float32)
    y_lut = _apply_pitch_bend_resample(stereo_4k, pb_lut, 24000)
    assert _measure_sfdr_db(y_lut[0], expected_hz) > 90.0

    # 2. 14 kHz sine bent +12 semitones (28 kHz > 24 kHz Nyquist): foldback must be < -100 dBFS
    sig_14k = np.sin(2.0 * np.pi * 14000.0 * t).astype(np.float32)
    stereo_14k = np.vstack([sig_14k, sig_14k])

    pb_12_const = np.full(16000, 12.0, dtype=np.float32)
    y14_const = _apply_pitch_bend_resample(stereo_14k, pb_12_const, 16000)
    peak_const_db = 20.0 * math.log10(
        float(np.max(np.abs(y14_const[0, 2048:-2048]))) + 1e-15
    )
    assert peak_const_db < -100.0

    # Time-varying bend around +12 st (11.5 -> 12.5 st) through the Kaiser-sinc LUT
    pb_12_var = np.linspace(11.5, 12.5, 16000, dtype=np.float32)
    y14_var = _apply_pitch_bend_resample(stereo_14k, pb_12_var, 16000)
    peak_var_db = 20.0 * math.log10(
        float(np.max(np.abs(y14_var[0, 2048:-2048]))) + 1e-15
    )
    assert peak_var_db < -100.0


def test_sfz_modulated_filter_sweep_smoothness() -> None:
    """Modulated SFZ filter sweeps with 32-sample blocks stay finite and free of large stepping clicks."""
    n = SAMPLE_RATE // 2
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    sig = (
        0.5 * np.sin(2.0 * np.pi * 300.0 * t) + 0.3 * np.sin(2.0 * np.pi * 2400.0 * t)
    ).astype(np.float32)
    seg = np.vstack([sig, sig])
    fc_curve = np.geomspace(300.0, 10000.0, n, dtype=np.float64)
    out = _apply_sfz_filter(
        seg,
        fil_type="lpf_2p",
        cutoff_hz=300.0,
        resonance_db=6.0,
        cutoff_curve_hz=fc_curve,
    )
    assert out.shape == seg.shape
    assert np.all(np.isfinite(out))
    # Verify no zipper click discontinuities at old 256-sample block boundaries
    diffs = np.abs(np.diff(out[0, 256:-256]))
    assert float(np.max(diffs)) < 0.25


def test_sfz_44k1_loop_and_offset_scaling(tmp_path: Path) -> None:
    """44.1 kHz sample loop_start=4410, loop_end=8820 loops at [4800, 9600] in 48 kHz with 0% timing shift."""
    sr_44k = 44100
    n_44k = 13230  # 0.3 s at 44.1 kHz
    sig = np.zeros(n_44k, dtype=np.float32)
    # Place a smooth Gaussian pulse centered at sample 6615 (midpoint of [4410, 8820], i.e. +2205 into loop)
    idx = np.arange(n_44k, dtype=np.float64)
    sig += (0.8 * np.exp(-0.5 * ((idx - 6615.0) / 30.0) ** 2)).astype(np.float32)
    wav_path = tmp_path / "loop44k.wav"
    sf.write(str(wav_path), np.column_stack([sig, sig]), sr_44k, subtype="FLOAT")

    sfz_path = tmp_path / "loop44k.sfz"
    sfz_path.write_text(
        "<region> sample=loop44k.wav lokey=0 hikey=127 pitch_keycenter=60 "
        "loop_mode=loop_continuous loop_start=4410 loop_end=8820 "
        "ampeg_attack=0.001 ampeg_release=0.005\n",
        encoding="utf-8",
    )
    inst = SFZInstrument(sfz_path)
    tl = Timeline(bpm=120.0)
    buf = inst.render(
        [NoteEvent(pitch=60, start_beat=0.0, duration_beats=2.0, velocity=127)],
        timeline=tl,
        duration_seconds=0.8,
        tail_seconds=0.0,
        gain=1.0,
    )
    assert inst._sample_sr_cache[wav_path.resolve()] == sr_44k

    # Expected pulse centers in 48 kHz: first at 7200 (= 6615 * 48000 / 44100), then every 4800 samples (9600 - 4800)
    mono = buf.data[0]
    p0 = 6000 + int(np.argmax(mono[6000:8400]))
    p1 = 10800 + int(np.argmax(mono[10800:13200]))
    p2 = 15600 + int(np.argmax(mono[15600:18000]))
    assert abs(p0 - 7200) <= 1
    assert abs((p1 - p0) - 4800) <= 1
    assert abs((p2 - p1) - 4800) <= 1

    # Also verify `offset` scales from 44.1 kHz to 48 kHz
    sfz_off = tmp_path / "off44k.sfz"
    sfz_off.write_text(
        "<region> sample=loop44k.wav lokey=0 hikey=127 pitch_keycenter=60 "
        "offset=4410 ampeg_attack=0.001 ampeg_release=0.005\n",
        encoding="utf-8",
    )
    inst_off = SFZInstrument(sfz_off)
    buf_off = inst_off.render(
        [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=127)],
        timeline=tl,
        duration_seconds=0.2,
        tail_seconds=0.0,
        gain=1.0,
    )
    # Pulse at 6615 - 4410 = 2205 @ 44.1 kHz => 2400 @ 48 kHz
    p_off = int(np.argmax(buf_off.data[0, :4800]))
    assert abs(p_off - 2400) <= 1


def test_sfz_equal_power_velocity_and_cc_crossfades(tmp_path: Path) -> None:
    """Default xf_velcurve=power yields 0.7071 midpoint gain and 0.0 dB uncorrelated stereo power dip."""
    n = SAMPLE_RATE // 4
    rng = np.random.default_rng(123)
    # Two uncorrelated stereo noise layers with identical RMS = 0.25
    noise_a = rng.standard_normal((n, 2)).astype(np.float32)
    noise_a *= 0.25 / float(np.sqrt(np.mean(noise_a**2)))
    noise_b = rng.standard_normal((n, 2)).astype(np.float32)
    noise_b *= 0.25 / float(np.sqrt(np.mean(noise_b**2)))
    sf.write(str(tmp_path / "a.wav"), noise_a, SAMPLE_RATE, subtype="FLOAT")
    sf.write(str(tmp_path / "b.wav"), noise_b, SAMPLE_RATE, subtype="FLOAT")

    # Single layer at midpoint velocity 64 (range 32..96) with default xf_velcurve=power
    sfz_single = tmp_path / "single_power.sfz"
    sfz_single.write_text(
        "<region> sample=a.wav lokey=0 hikey=127 pitch_keycenter=60 "
        "amp_veltrack=0 xfin_lovel=32 xfin_hivel=96 ampeg_attack=0.001 ampeg_release=0.005\n",
        encoding="utf-8",
    )
    inst_single = SFZInstrument(sfz_single)
    assert inst_single.regions[0].xf_velcurve == "power"
    assert inst_single.regions[0].xf_cccurve == "power"

    tl = Timeline(bpm=120.0)
    buf_full = inst_single.render(
        [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=96)],
        timeline=tl,
        duration_seconds=0.2,
        tail_seconds=0.0,
        gain=1.0,
    )
    buf_mid = inst_single.render(
        [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=64)],
        timeline=tl,
        duration_seconds=0.2,
        tail_seconds=0.0,
        gain=1.0,
    )
    rms_full = float(np.sqrt(np.mean(buf_full.data[:, 1000:7000] ** 2)))
    rms_mid = float(np.sqrt(np.mean(buf_mid.data[:, 1000:7000] ** 2)))
    assert math.isclose(rms_mid / rms_full, math.sqrt(0.5), abs_tol=1e-3)

    # Two complementary crossfading layers: uncorrelated power dip at midpoint must be ~0.0 dB
    sfz_pair = tmp_path / "pair_power.sfz"
    sfz_pair.write_text(
        "<global> lokey=0 hikey=127 pitch_keycenter=60 amp_veltrack=0 ampeg_attack=0.001 ampeg_release=0.005\n"
        "<region> sample=a.wav xfout_lovel=32 xfout_hivel=96\n"
        "<region> sample=b.wav xfin_lovel=32 xfin_hivel=96\n",
        encoding="utf-8",
    )
    inst_pair = SFZInstrument(sfz_pair)
    buf_p_edge = inst_pair.render(
        [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=32)],
        timeline=tl,
        duration_seconds=0.2,
        tail_seconds=0.0,
        gain=1.0,
    )
    buf_p_mid = inst_pair.render(
        [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=64)],
        timeline=tl,
        duration_seconds=0.2,
        tail_seconds=0.0,
        gain=1.0,
    )
    pwr_edge = float(np.mean(buf_p_edge.data[:, 1000:7000] ** 2))
    pwr_mid = float(np.mean(buf_p_mid.data[:, 1000:7000] ** 2))
    dip_db = 10.0 * math.log10(pwr_mid / pwr_edge)
    assert abs(dip_db) < 0.25

    # Explicit linear xf_velcurve=gain and xf_cccurve=gain yield 0.5 midpoint gain
    sfz_lin = tmp_path / "linear.sfz"
    sfz_lin.write_text(
        "<region> sample=a.wav lokey=0 hikey=127 pitch_keycenter=60 amp_veltrack=0 "
        "xf_velcurve=gain xfin_lovel=32 xfin_hivel=96 xf_cccurve=gain xfin_locc1=0 xfin_hicc1=127 "
        "ampeg_attack=0.001 ampeg_release=0.005\n",
        encoding="utf-8",
    )
    inst_lin = SFZInstrument(sfz_lin)
    assert inst_lin.regions[0].xf_velcurve == "gain"
    assert inst_lin.regions[0].xf_cccurve == "gain"
    buf_lin = inst_lin.render(
        [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=64)],
        timeline=tl,
        duration_seconds=0.2,
        tail_seconds=0.0,
        cc_events=[CCEvent(controller=1, value=127, beat=0.0)],
        gain=1.0,
    )
    rms_lin = float(np.sqrt(np.mean(buf_lin.data[:, 1000:7000] ** 2)))
    assert math.isclose(rms_lin / rms_full, 0.5, abs_tol=1e-3)


def test_sfz_round_robin_independent_per_velocity_layer(tmp_path: Path) -> None:
    """Alternating velocity 40 and velocity 100 notes on the same pitch hit all RR slots in both layers."""
    freqs = {
        "soft1.wav": 300.0,
        "soft2.wav": 500.0,
        "loud1.wav": 900.0,
        "loud2.wav": 1500.0,
    }
    for name, f_hz in freqs.items():
        _write_sine_wav(tmp_path / name, f_hz, dur_sec=0.2, amp=0.6)

    sfz_path = tmp_path / "rr_vel.sfz"
    sfz_path.write_text(
        "<global> lokey=0 hikey=127 pitch_keycenter=60 ampeg_attack=0.001 ampeg_release=0.005\n"
        "<region> sample=soft1.wav lovel=1 hivel=64 seq_length=2 seq_position=1\n"
        "<region> sample=soft2.wav lovel=1 hivel=64 seq_length=2 seq_position=2\n"
        "<region> sample=loud1.wav lovel=65 hivel=127 seq_length=2 seq_position=1\n"
        "<region> sample=loud2.wav lovel=65 hivel=127 seq_length=2 seq_position=2\n",
        encoding="utf-8",
    )
    inst = SFZInstrument(sfz_path)
    tl = Timeline(bpm=120.0)
    # Alternating vel 40, 100, 40, 100 on pitch 60
    notes = [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.3, velocity=40),
        NoteEvent(pitch=60, start_beat=0.5, duration_beats=0.3, velocity=100),
        NoteEvent(pitch=60, start_beat=1.0, duration_beats=0.3, velocity=40),
        NoteEvent(pitch=60, start_beat=1.5, duration_beats=0.3, velocity=100),
    ]
    buf = inst.render(
        notes, timeline=tl, duration_beats=2.0, tail_seconds=0.0, gain=1.0
    )

    def _dom_freq(start_b: float) -> float:
        s0 = tl.beats_to_samples(start_b) + 200
        s1 = s0 + 4096
        seg = buf.data[0, s0:s1].astype(np.float64) * np.hanning(4096)
        spec = np.abs(np.fft.rfft(seg))
        return float(np.fft.rfftfreq(len(seg), 1.0 / SAMPLE_RATE)[int(np.argmax(spec))])

    assert abs(_dom_freq(0.0) - 300.0) < 25.0
    assert abs(_dom_freq(0.5) - 900.0) < 25.0
    assert abs(_dom_freq(1.0) - 500.0) < 25.0
    assert abs(_dom_freq(1.5) - 1500.0) < 25.0


def _sfz_sideband_snr_db(
    sig: np.ndarray,
    center_hz: float,
    *,
    half_width_hz: float = 10.0,
    bg_span_hz: float = 50.0,
) -> float:
    """Measure narrowband peak SNR (dB) around `center_hz` relative to adjacent local floor."""
    n = sig.size
    win = np.hanning(n)
    mag = np.abs(np.fft.rfft(sig.astype(np.float64) * win)) + 1e-15
    freqs = np.fft.rfftfreq(n, 1.0 / SAMPLE_RATE)
    peak_mask = np.abs(freqs - center_hz) <= half_width_hz
    bg_mask = (np.abs(freqs - center_hz) > half_width_hz) & (
        np.abs(freqs - center_hz) <= bg_span_hz
    )
    return float(
        20.0 * np.log10(float(np.max(mag[peak_mask])) / float(np.median(mag[bg_mask])))
    )


def test_sfz_resonant_filter_sweeps_have_no_zipper_sidebands(tmp_path: Path) -> None:
    """SFZ fileg_depth and cutoff_cc74 resonant sweeps have no 187.5 Hz (256-sample) sidebands."""
    f0 = 1000.0
    _write_sine_wav(tmp_path / "tone.wav", f0, dur_sec=1.2, amp=0.5)
    tl = Timeline(bpm=120.0)
    note = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=2.0, velocity=115)]

    # 1. fileg_depth resonant sweep
    sfz_eg = tmp_path / "sweep_eg.sfz"
    sfz_eg.write_text(
        "<region> sample=tone.wav pitch_keycenter=60 lokey=0 hikey=127 "
        "fil_type=lpf_2p cutoff=400 resonance=18 "
        "fileg_attack=0.0 fileg_decay=0.8 fileg_sustain=0 fileg_depth=4200\n",
        encoding="utf-8",
    )
    buf_eg = SFZInstrument(sfz_eg).render(note, timeline=tl, duration_beats=2.0)
    assert np.all(np.isfinite(buf_eg.data))
    assert buf_eg.peak_dbfs() > -25.0
    for sb_hz in (f0 - 187.5, f0 + 187.5):
        snr = _sfz_sideband_snr_db(buf_eg.data[0], sb_hz)
        assert snr < 12.0, (
            f"Detected 187.5 Hz zipper sideband at {sb_hz} Hz (fileg): {snr:.1f} dB SNR"
        )

    # 2. cutoff_cc74 resonant sweep
    sfz_cc = tmp_path / "sweep_cc74.sfz"
    sfz_cc.write_text(
        "<region> sample=tone.wav pitch_keycenter=60 lokey=0 hikey=127 "
        "fil_type=lpf_2p cutoff=400 resonance=18 cutoff_cc74=4200\n",
        encoding="utf-8",
    )
    ccs = [
        CCEvent(controller=74, value=round(127 * (1.0 - i / 40.0)), beat=2.0 * i / 40.0)
        for i in range(41)
    ]
    buf_cc = SFZInstrument(sfz_cc).render(
        note, timeline=tl, duration_beats=2.0, cc_events=ccs
    )
    assert np.all(np.isfinite(buf_cc.data))
    assert buf_cc.peak_dbfs() > -25.0
    for sb_hz in (f0 - 187.5, f0 + 187.5):
        snr = _sfz_sideband_snr_db(buf_cc.data[0], sb_hz)
        assert snr < 12.0, (
            f"Detected 187.5 Hz zipper sideband at {sb_hz} Hz (cc74): {snr:.1f} dB SNR"
        )


def test_sfz_all_filter_types_timevarying_and_max_resonance(tmp_path: Path) -> None:
    """All SFZ filter modes (including brf_2p and lpf_4p) run cleanly per-sample up to Q=12."""
    n = SAMPLE_RATE // 2
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    # Multi-tone test signal: 250 Hz + 1200 Hz + 6000 Hz
    sig = (
        0.3 * np.sin(2.0 * np.pi * 250.0 * t)
        + 0.3 * np.sin(2.0 * np.pi * 1200.0 * t)
        + 0.3 * np.sin(2.0 * np.pi * 6000.0 * t)
    ).astype(np.float32)
    seg = np.vstack([sig, sig])
    fc_curve = np.geomspace(4500.0, 300.0, n)

    for fil_type in (
        "lpf_1p",
        "hpf_1p",
        "lpf_2p",
        "lpf_4p",
        "hpf_2p",
        "hpf_4p",
        "bpf_2p",
        "brf_2p",
    ):
        out = _apply_sfz_filter(
            seg,
            fil_type=fil_type,
            cutoff_hz=1200.0,
            resonance_db=30.0,  # clamps to max Q=12.0
            cutoff_curve_hz=fc_curve,
        )
        assert out.shape == seg.shape
        assert out.dtype == np.float32
        assert np.all(np.isfinite(out)), f"Non-finite output for {fil_type}"

    # lpf_4p should attenuate the 6 kHz tone much more strongly than lpf_2p on the tail of the sweep.
    out_2p = _apply_sfz_filter(
        seg,
        fil_type="lpf_2p",
        cutoff_hz=1200.0,
        resonance_db=0.0,
        cutoff_curve_hz=fc_curve,
    )
    out_4p = _apply_sfz_filter(
        seg,
        fil_type="lpf_4p",
        cutoff_hz=1200.0,
        resonance_db=0.0,
        cutoff_curve_hz=fc_curve,
    )
    tail = slice(n // 2, n)
    win = np.hanning(n // 2)
    freqs = np.fft.rfftfreq(n // 2, 1.0 / SAMPLE_RATE)
    hf_mask = np.abs(freqs - 6000.0) < 40.0
    hf_2p = float(np.max(np.abs(np.fft.rfft(out_2p[0, tail] * win))[hf_mask]))
    hf_4p = float(np.max(np.abs(np.fft.rfft(out_4p[0, tail] * win))[hf_mask]))
    assert hf_4p < hf_2p * 0.25

    # brf_2p swept tightly around 1200 Hz should strongly notch 1200 Hz while passing 250 Hz.
    notch_curve = np.linspace(1195.0, 1205.0, n)
    out_notch = _apply_sfz_filter(
        seg,
        fil_type="brf_2p",
        cutoff_hz=1200.0,
        resonance_db=6.0,
        cutoff_curve_hz=notch_curve,
    )
    assert np.all(np.isfinite(out_notch))
    spec_n = np.abs(np.fft.rfft(out_notch[0, n // 4 :]))
    freqs_n = np.fft.rfftfreq(n - n // 4, 1.0 / SAMPLE_RATE)
    tone_250 = float(np.max(spec_n[np.abs(freqs_n - 250.0) < 30.0]))
    tone_1200 = float(np.max(spec_n[np.abs(freqs_n - 1200.0) < 30.0]))
    assert tone_1200 < tone_250 * 0.15

    # Mismatched cutoff_curve_hz lengths remain finite and preserve shape.
    out_short = _apply_sfz_filter(
        seg,
        fil_type="brf_2p",
        cutoff_hz=1200.0,
        resonance_db=6.0,
        cutoff_curve_hz=fc_curve[: n // 2],
    )
    out_long = _apply_sfz_filter(
        seg,
        fil_type="lpf_4p",
        cutoff_hz=1200.0,
        resonance_db=6.0,
        cutoff_curve_hz=np.concatenate([fc_curve, fc_curve[:64]]),
    )
    assert out_short.shape == seg.shape and np.all(np.isfinite(out_short))
    assert out_long.shape == seg.shape and np.all(np.isfinite(out_long))

    # End-to-end SFZInstrument render with brf_2p and lpf_4p + fileg_depth.
    _write_sine_wav(tmp_path / "tone_modes.wav", 1000.0, dur_sec=0.8, amp=0.5)
    tl = Timeline(bpm=120.0)
    note = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.2, velocity=110)]
    for mode in ("brf_2p", "lpf_4p"):
        sfz_mode = tmp_path / f"mode_{mode}.sfz"
        sfz_mode.write_text(
            f"<region> sample=tone_modes.wav pitch_keycenter=60 lokey=0 hikey=127 "
            f"fil_type={mode} cutoff=450 resonance=14 "
            "fileg_attack=0.0 fileg_decay=0.5 fileg_sustain=0 fileg_depth=3600\n",
            encoding="utf-8",
        )
        buf = SFZInstrument(sfz_mode).render(note, timeline=tl, duration_beats=1.2)
        assert np.all(np.isfinite(buf.data))
        for sb_hz in (1000.0 - 187.5, 1000.0 + 187.5):
            assert _sfz_sideband_snr_db(buf.data[0], sb_hz) < 12.0
