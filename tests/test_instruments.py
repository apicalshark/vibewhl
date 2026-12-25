from pathlib import Path

from vibewhl.assets import DEFAULT_SOUNDFONT, SOUNDFONT_REGISTRY, ensure_soundfont
from vibewhl.instruments._vendor import meltysynth


def test_assets_caches_default_soundfont_and_meltysynth_imports() -> None:
    assert DEFAULT_SOUNDFONT in SOUNDFONT_REGISTRY
    assert hasattr(meltysynth, "Synthesizer")

    sf2_path: Path = ensure_soundfont(DEFAULT_SOUNDFONT)
    assert sf2_path.exists()
    assert sf2_path.stat().st_size >= SOUNDFONT_REGISTRY[DEFAULT_SOUNDFONT].min_bytes


def test_soundfont_renders_drums_and_piano_to_canonical_buffer() -> None:
    import numpy as np

    from vibewhl.core.buffer import SAMPLE_RATE
    from vibewhl.core.timeline import NoteEvent, Timeline
    from vibewhl.instruments.soundfont import SoundFont

    tl = Timeline(bpm=120.0, beats_per_bar=4)
    sf = SoundFont.default()

    drum_notes = [
        NoteEvent(
            pitch=36, start_beat=0.0, duration_beats=0.5, velocity=115, channel=9
        ),
        NoteEvent(
            pitch=42, start_beat=0.5, duration_beats=0.25, velocity=90, channel=9
        ),
        NoteEvent(
            pitch=38, start_beat=1.0, duration_beats=0.5, velocity=110, channel=9
        ),
        NoteEvent(
            pitch=42, start_beat=1.5, duration_beats=0.25, velocity=90, channel=9
        ),
    ]
    drums = sf.render(drum_notes, timeline=tl, duration_beats=2.0)
    assert drums.shape == (2, SAMPLE_RATE)
    assert drums.data.dtype == np.float32
    assert float(np.max(np.abs(drums.data))) > 0.05

    piano_notes = [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.5, velocity=95, channel=0),
        NoteEvent(pitch=64, start_beat=0.0, duration_beats=1.5, velocity=95, channel=0),
        NoteEvent(pitch=67, start_beat=0.0, duration_beats=1.5, velocity=95, channel=0),
    ]
    piano = sf.render(piano_notes, timeline=tl, duration_beats=2.0, programs={0: 0})
    assert piano.shape == (2, SAMPLE_RATE)
    assert float(np.max(np.abs(piano.data))) > 0.05


def test_faust_synths_render_all_five_patches() -> None:
    import numpy as np

    from vibewhl.core.buffer import SAMPLE_RATE
    from vibewhl.core.timeline import NoteEvent, Timeline
    from vibewhl.instruments.faust_synths import SYNTH_PRESETS, Synth

    expected = {"supersaw", "reese_bass", "fm_bell", "pluck", "acid_303"}
    assert expected.issubset(set(SYNTH_PRESETS))

    tl = Timeline(bpm=120.0, beats_per_bar=4)
    notes = [
        NoteEvent(pitch=48, start_beat=0.0, duration_beats=0.8, velocity=105),
        NoteEvent(pitch=55, start_beat=0.5, duration_beats=0.8, velocity=100),
    ]

    for preset in sorted(expected):
        synth = Synth(preset)
        buf = synth.render(notes, timeline=tl, duration_beats=2.0)
        assert buf.shape == (2, SAMPLE_RATE), f"{preset}: bad shape {buf.shape}"
        assert buf.data.dtype == np.float32
        peak = float(np.max(np.abs(buf.data)))
        assert peak > 0.01, f"{preset}: silent output (peak={peak})"


def test_faust_sfx_render_all_eight_generators() -> None:
    import numpy as np

    from vibewhl.core.buffer import SAMPLE_RATE
    from vibewhl.instruments.faust_sfx import SFX, SFX_PRESETS

    expected = {
        "riser",
        "downlifter",
        "sub_drop",
        "impact",
        "laser",
        "wind",
        "vinyl_crackle",
        "shimmer",
    }
    assert expected.issubset(set(SFX_PRESETS))

    for kind in sorted(expected):
        buf = SFX.render(kind, duration_seconds=1.5)
        assert buf.shape == (2, int(1.5 * SAMPLE_RATE)), (
            f"{kind}: bad shape {buf.shape}"
        )
        assert buf.data.dtype == np.float32
        peak = float(np.max(np.abs(buf.data)))
        assert peak > 0.005, f"{kind}: silent output (peak={peak})"

    # Envelope direction sanity: riser swells up, downlifter decays down
    riser = SFX.render("riser", duration_seconds=2.0)
    q = riser.num_samples // 4
    rms_start = float(np.sqrt(np.mean(riser.data[:, :q] ** 2)))
    rms_end = float(np.sqrt(np.mean(riser.data[:, -q:] ** 2)))
    assert rms_end > rms_start * 2.0

    down = SFX.render("downlifter", duration_seconds=2.0)
    rms_d_start = float(np.sqrt(np.mean(down.data[:, :q] ** 2)))
    rms_d_end = float(np.sqrt(np.mean(down.data[:, -q:] ** 2)))
    assert rms_d_start > rms_d_end * 2.0


def test_eight_bar_arrangement_mixes_sf2_drums_faust_synths_and_riser(
    tmp_path: Path,
) -> None:
    import numpy as np
    import pyloudnorm as pyln

    from vibewhl import (
        SAMPLE_RATE,
        SFX,
        AudioBuffer,
        FXChain,
        NoteEvent,
        Session,
        SoundFont,
        Synth,
        measure_true_peak_dbtp,
    )

    session = Session(bpm=128.0, bars=8, title="Milestone 2 8-Bar Demo")
    tl = session.timeline

    # 1. SF2 2-bar drum pattern tiled 4x across 8 bars
    sf = SoundFont.default()
    drum_2bar_notes: list[NoteEvent] = []
    for beat in range(8):
        drum_2bar_notes.append(
            NoteEvent(
                pitch=36,
                start_beat=float(beat),
                duration_beats=0.4,
                velocity=118,
                channel=9,
            )
        )
        drum_2bar_notes.append(
            NoteEvent(
                pitch=42,
                start_beat=beat + 0.5,
                duration_beats=0.2,
                velocity=85,
                channel=9,
            )
        )
        if beat % 2 == 1:
            drum_2bar_notes.append(
                NoteEvent(
                    pitch=38,
                    start_beat=float(beat),
                    duration_beats=0.4,
                    velocity=112,
                    channel=9,
                )
            )
    drum_2bar = sf.render(drum_2bar_notes, timeline=tl, duration_beats=8.0)
    drums_8bar = AudioBuffer(np.tile(drum_2bar.data, (1, 4))).pad_or_trim(
        session.total_samples
    )

    # 2. Faust reese_bass across 8 bars (Am - F - C - G, 2 bars each)
    bass_notes = [
        NoteEvent(pitch=33, start_beat=0.0, duration_beats=7.8, velocity=110),
        NoteEvent(pitch=29, start_beat=8.0, duration_beats=7.8, velocity=110),
        NoteEvent(pitch=36, start_beat=16.0, duration_beats=7.8, velocity=110),
        NoteEvent(pitch=31, start_beat=24.0, duration_beats=7.8, velocity=110),
    ]
    bass_buf = Synth("reese_bass").render(bass_notes, timeline=tl, duration_beats=32.0)

    # 3. Faust supersaw lead chords on bars 4..8 (drop section)
    lead_notes = [
        NoteEvent(pitch=57, start_beat=16.0, duration_beats=3.5, velocity=95),
        NoteEvent(pitch=60, start_beat=16.0, duration_beats=3.5, velocity=95),
        NoteEvent(pitch=64, start_beat=16.0, duration_beats=3.5, velocity=95),
        NoteEvent(pitch=62, start_beat=20.0, duration_beats=3.5, velocity=95),
        NoteEvent(pitch=65, start_beat=20.0, duration_beats=3.5, velocity=95),
        NoteEvent(pitch=69, start_beat=20.0, duration_beats=3.5, velocity=95),
        NoteEvent(pitch=60, start_beat=24.0, duration_beats=7.5, velocity=100),
        NoteEvent(pitch=64, start_beat=24.0, duration_beats=7.5, velocity=100),
        NoteEvent(pitch=67, start_beat=24.0, duration_beats=7.5, velocity=100),
    ]
    lead_buf = Synth("supersaw").render(lead_notes, timeline=tl, duration_beats=32.0)

    # 4. 4-bar procedural riser leading into the bar-4 drop
    riser_buf = SFX.render("riser", duration_seconds=tl.bars_to_seconds(4.0))

    session.add_track("drums", drums_8bar, trim_db=0.0)
    session.add_track("bass", bass_buf, trim_db=-2.0, fx=FXChain().highpass(32.0))
    session.add_track(
        "lead",
        lead_buf,
        trim_db=-4.0,
        fx=FXChain().highpass(180.0).reverb(room_size=0.5, mix=0.22),
    )
    session.add_track("riser", riser_buf, trim_db=-6.0, offset_beats=0.0)
    session.add_sidechain(target="bass", trigger="drums", threshold_db=-22.0, ratio=7.0)

    bundle = session.render(
        out_dir=tmp_path / "eight_bar_demo",
        target_lufs=-10.5,
        ceiling_dbtp=-1.0,
    )

    assert bundle.mix_path.exists()
    for stem_name in ("drums", "bass", "lead", "riser"):
        assert (bundle.stems_dir / f"{stem_name}.wav").exists()

    lufs = float(
        pyln.Meter(SAMPLE_RATE).integrated_loudness(
            bundle.mix.to_frames_channels().astype(np.float64)
        )
    )
    tp = measure_true_peak_dbtp(bundle.mix)
    assert abs(lufs - (-10.5)) <= 0.2
    assert tp <= -1.0


def _build_truncated_sf2(
    chunk_id: bytes,
    declared_size: int,
    *,
    inflate_pdta_list: bool = True,
) -> bytes:
    import struct

    info_list = b"LIST" + struct.pack("<I", 4) + b"INFO"
    smpl_chunk = b"smpl" + struct.pack("<I", 2) + b"\x00\x00"
    sdta_list = b"LIST" + struct.pack("<I", 4 + len(smpl_chunk)) + b"sdta" + smpl_chunk
    sub_header = chunk_id + struct.pack("<I", declared_size)
    pdta_declared = 4 + len(sub_header) + (declared_size if inflate_pdta_list else 0)
    pdta_list = b"LIST" + struct.pack("<I", pdta_declared) + b"pdta" + sub_header
    body = b"sfbk" + info_list + sdta_list + pdta_list
    return b"RIFF" + struct.pack("<I", len(body)) + body


def test_meltysynth_binary_reader_raises_eof_on_short_reads() -> None:
    import io

    import pytest

    reader_cls = meltysynth._BinaryReaderEx

    with pytest.raises(EOFError):
        reader_cls.read_int32(io.BytesIO(b"\x01\x02"))
    with pytest.raises(EOFError):
        reader_cls.read_uint32(io.BytesIO(b"\x01\x02\x03"))
    with pytest.raises(EOFError):
        reader_cls.read_int16(io.BytesIO(b"\x01"))
    with pytest.raises(EOFError):
        reader_cls.read_uint16(io.BytesIO(b""))
    with pytest.raises(EOFError):
        reader_cls.read_int8(io.BytesIO(b""))
    with pytest.raises(EOFError):
        reader_cls.read_uint8(io.BytesIO(b""))
    with pytest.raises(EOFError):
        reader_cls.read_int32_big_endian(io.BytesIO(b"\x01\x02"))
    with pytest.raises(EOFError):
        reader_cls.read_int16_big_endian(io.BytesIO(b"\x01"))
    with pytest.raises(EOFError):
        reader_cls.read_four_cc(io.BytesIO(b"RIF"))
    with pytest.raises(EOFError):
        reader_cls.read_fixed_length_string(io.BytesIO(b"abc"), 10)


def test_meltysynth_rejects_truncated_inflated_chunks_without_memory_spike(
    tmp_path: Path,
) -> None:
    import tracemalloc

    import pytest

    from vibewhl.core.timeline import NoteEvent, Timeline
    from vibewhl.instruments.soundfont import SoundFont

    chunk_specs = [
        (b"pgen", 400_000),
        (b"igen", 400_000),
        (b"phdr", 380_000),
        (b"pbag", 400_000),
        (b"inst", 220_000),
        (b"ibag", 400_000),
        (b"shdr", 460_000),
    ]
    tl = Timeline(bpm=120.0, beats_per_bar=4)
    notes = [
        NoteEvent(
            pitch=60, start_beat=0.0, duration_beats=0.25, velocity=100, channel=0
        )
    ]

    for chunk_id, declared_size in chunk_specs:
        for inflate_pdta in (True, False):
            sf2_bytes = _build_truncated_sf2(
                chunk_id,
                declared_size,
                inflate_pdta_list=inflate_pdta,
            )
            sf2_path = (
                tmp_path
                / f"truncated_{chunk_id.decode('ascii')}_{int(inflate_pdta)}.sf2"
            )
            sf2_path.write_bytes(sf2_bytes)

            sf = SoundFont(sf2_path, backend="meltysynth")
            tracemalloc.start()
            try:
                with pytest.raises((EOFError, ValueError)):
                    sf.render(notes, timeline=tl, duration_beats=0.5)
                _, peak_bytes = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()

            assert peak_bytes < 512 * 1024, (
                f"{chunk_id!r} (inflate_pdta={inflate_pdta}) allocated {peak_bytes} bytes"
            )


def test_meltysynth_rejects_zero_sized_pdta_chunks(tmp_path: Path) -> None:
    import pytest

    for chunk_id in (b"pgen", b"igen", b"phdr", b"pbag", b"inst", b"ibag", b"shdr"):
        sf2_bytes = _build_truncated_sf2(chunk_id, 0, inflate_pdta_list=False)
        sf2_path = tmp_path / f"zero_{chunk_id.decode('ascii')}.sf2"
        sf2_path.write_bytes(sf2_bytes)

        with pytest.raises(ValueError):
            meltysynth.SoundFont.from_file(str(sf2_path))


def test_meltysynth_non_seekable_truncated_stream_raises_eof_quickly() -> None:
    import io
    import tracemalloc

    import pytest

    class _NonSeekableStream(io.BufferedIOBase):
        def __init__(self, data: bytes) -> None:
            self._buf = io.BytesIO(data)

        def readable(self) -> bool:
            return True

        def seekable(self) -> bool:
            return False

        def read(self, size: int | None = -1) -> bytes:
            return self._buf.read(-1 if size is None else size)

    sf2_bytes = _build_truncated_sf2(b"pgen", 400_000, inflate_pdta_list=True)
    stream = _NonSeekableStream(sf2_bytes)

    tracemalloc.start()
    try:
        with pytest.raises(EOFError):
            meltysynth.SoundFont(stream)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak_bytes < 512 * 1024


def test_meltysynth_handles_riff_odd_byte_padding_in_info_chunk() -> None:
    import io
    import struct

    # Odd-length INAM ("Odd" -> 3 bytes + 1 zero pad byte) followed by ifil (4 bytes)
    inam = b"INAM" + struct.pack("<I", 3) + b"Odd\x00"
    ifil = b"ifil" + struct.pack("<I", 4) + struct.pack("<HH", 2, 1)
    info_payload = b"INFO" + inam + ifil
    info_list = b"LIST" + struct.pack("<I", len(info_payload)) + info_payload

    info = meltysynth.SoundFontInfo(io.BytesIO(info_list))
    assert info.bank_name == "Odd"
    assert info.version.major == 2
    assert info.version.minor == 1


def test_soundfont_fluidsynth_reuses_instance_and_matches_fresh_renders() -> None:
    import numpy as np
    import pytest

    from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent, Timeline
    from vibewhl.instruments.soundfont import _HAS_FLUIDSYNTH, SoundFont

    if not _HAS_FLUIDSYNTH:
        pytest.skip("libfluidsynth not installed")

    sf2_path = ensure_soundfont(DEFAULT_SOUNDFONT)
    tl = Timeline(bpm=120.0, beats_per_bar=4)

    scenarios: list[dict[str, object]] = [
        {
            "name": "drums_ch9_bank128_non_aligned",
            "notes": [
                NoteEvent(
                    pitch=36,
                    start_beat=0.0,
                    duration_beats=0.5,
                    velocity=115,
                    channel=9,
                ),
                NoteEvent(
                    pitch=38,
                    start_beat=0.5,
                    duration_beats=0.5,
                    velocity=110,
                    channel=9,
                ),
            ],
            "duration_seconds": 0.401,  # non-multiple of 64 samples
            "programs": {9: 0},
            "banks": {9: 128},
            "gain": 0.85,
            "cc_events": None,
            "pitch_bends": None,
        },
        {
            "name": "piano_with_sustain_and_pitch_bend_no_release",
            "notes": [
                NoteEvent(
                    pitch=60,
                    start_beat=0.0,
                    duration_beats=1.0,
                    velocity=110,
                    channel=0,
                ),
                NoteEvent(
                    pitch=64,
                    start_beat=0.0,
                    duration_beats=1.0,
                    velocity=105,
                    channel=0,
                ),
            ],
            "duration_seconds": 0.503,  # non-multiple of 64 samples, notes/pedal held past end
            "programs": {0: 0},
            "banks": {0: 0},
            "gain": 0.35,
            "cc_events": [CCEvent(beat=0.0, controller=64, value=127, channel=0)],
            "pitch_bends": [PitchBendEvent(beat=0.0, semitones=2.0, channel=0)],
        },
        {
            "name": "strings_clean_after_sustain_and_bend",
            "notes": [
                NoteEvent(
                    pitch=60, start_beat=0.0, duration_beats=0.5, velocity=95, channel=0
                ),
            ],
            "duration_seconds": 0.4,
            "programs": {0: 48},
            "banks": {0: 0},
            "gain": 0.75,
            "cc_events": None,
            "pitch_bends": None,
        },
        {
            "name": "bass_ch1_different_gain",
            "notes": [
                NoteEvent(
                    pitch=40,
                    start_beat=0.05,
                    duration_beats=0.5,
                    velocity=100,
                    channel=1,
                ),
            ],
            "duration_seconds": 0.417,
            "programs": {1: 33},
            "banks": {1: 0},
            "gain": 0.50,
            "cc_events": None,
            "pitch_bends": None,
        },
        {
            "name": "silent_render_has_zero_voice_bleed",
            "notes": [],
            "duration_seconds": 0.2,
            "programs": {0: 0},
            "banks": {0: 0},
            "gain": 0.85,
            "cc_events": None,
            "pitch_bends": None,
        },
    ]

    with SoundFont(sf2_path, backend="fluidsynth") as shared_sf:
        for sc in scenarios:
            reused = shared_sf.render(
                sc["notes"],  # type: ignore[arg-type]
                timeline=tl,
                duration_seconds=sc["duration_seconds"],  # type: ignore[arg-type]
                programs=sc["programs"],  # type: ignore[arg-type]
                banks=sc["banks"],  # type: ignore[arg-type]
                gain=sc["gain"],  # type: ignore[arg-type]
                cc_events=sc["cc_events"],  # type: ignore[arg-type]
                pitch_bends=sc["pitch_bends"],  # type: ignore[arg-type]
            )
            with SoundFont(sf2_path, backend="fluidsynth") as fresh_sf:
                fresh = fresh_sf.render(
                    sc["notes"],  # type: ignore[arg-type]
                    timeline=tl,
                    duration_seconds=sc["duration_seconds"],  # type: ignore[arg-type]
                    programs=sc["programs"],  # type: ignore[arg-type]
                    banks=sc["banks"],  # type: ignore[arg-type]
                    gain=sc["gain"],  # type: ignore[arg-type]
                    cc_events=sc["cc_events"],  # type: ignore[arg-type]
                    pitch_bends=sc["pitch_bends"],  # type: ignore[arg-type]
                )

            assert reused.shape == fresh.shape, sc["name"]
            diff = np.abs(reused.data - fresh.data)
            rms_diff = float(np.sqrt(np.mean(diff**2)))
            max_diff = float(np.max(diff))
            assert rms_diff < 5e-4, f"{sc['name']}: rms_diff={rms_diff}"
            assert max_diff < 5e-3, f"{sc['name']}: max_diff={max_diff}"


def test_soundfont_fluidsynth_calls_sfload_once_across_five_renders(
    monkeypatch,
) -> None:
    import pytest

    from vibewhl.core.timeline import NoteEvent, Timeline
    from vibewhl.instruments.soundfont import _HAS_FLUIDSYNTH, SoundFont, _fs

    if not _HAS_FLUIDSYNTH:
        pytest.skip("libfluidsynth not installed")

    sfload_calls = 0
    orig_sfload = _fs.Synth.sfload

    def counting_sfload(self, *args, **kwargs):
        nonlocal sfload_calls
        sfload_calls += 1
        return orig_sfload(self, *args, **kwargs)

    monkeypatch.setattr(_fs.Synth, "sfload", counting_sfload)

    tl = Timeline(bpm=120.0)
    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100)]

    with SoundFont.default(backend="fluidsynth") as sf:
        for prog in range(5):
            buf = sf.render(notes, timeline=tl, duration_beats=1.0, programs={0: prog})
            assert buf.num_samples > 0

    assert sfload_calls == 1


def test_soundfont_close_context_manager_and_lazy_reinit(monkeypatch) -> None:
    import gc

    import numpy as np
    import pytest

    from vibewhl.core.timeline import NoteEvent, Timeline
    from vibewhl.instruments.soundfont import _HAS_FLUIDSYNTH, SoundFont, _fs

    if not _HAS_FLUIDSYNTH:
        pytest.skip("libfluidsynth not installed")

    delete_calls = 0
    sfload_calls = 0
    orig_delete = _fs.Synth.delete
    orig_sfload = _fs.Synth.sfload

    def counting_delete(self, *args, **kwargs):
        nonlocal delete_calls
        delete_calls += 1
        return orig_delete(self, *args, **kwargs)

    def counting_sfload(self, *args, **kwargs):
        nonlocal sfload_calls
        sfload_calls += 1
        return orig_sfload(self, *args, **kwargs)

    monkeypatch.setattr(_fs.Synth, "delete", counting_delete)
    monkeypatch.setattr(_fs.Synth, "sfload", counting_sfload)

    tl = Timeline(bpm=120.0)
    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100)]

    sf = SoundFont.default(backend="fluidsynth")
    # Lazy: no synth created until first render
    assert sf._fs_synth is None
    assert sfload_calls == 0

    buf1 = sf.render(notes, timeline=tl, duration_beats=1.0)
    assert sf._fs_synth is not None
    assert sfload_calls == 1
    assert delete_calls == 0

    # Explicit close deletes native synth and is idempotent
    sf.close()
    assert sf._fs_synth is None
    assert delete_calls == 1
    sf.close()
    assert delete_calls == 1

    # Subsequent render lazily re-initializes cleanly
    buf2 = sf.render(notes, timeline=tl, duration_beats=1.0)
    assert sf._fs_synth is not None
    assert sfload_calls == 2
    assert float(np.max(np.abs(buf2.data))) > 0.01
    assert float(np.max(np.abs(buf2.data - buf1.data))) < 1e-4

    # Dropping references triggers weakref.finalize cleanup on GC
    del sf
    gc.collect()
    assert delete_calls == 2


def test_soundfont_recovers_after_render_exception_and_is_thread_safe(
    monkeypatch,
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    import pytest

    from vibewhl.core.timeline import NoteEvent, Timeline
    from vibewhl.instruments.soundfont import _HAS_FLUIDSYNTH, SoundFont, _fs

    if not _HAS_FLUIDSYNTH:
        pytest.skip("libfluidsynth not installed")

    tl = Timeline(bpm=120.0)
    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100)]

    # 1. Exception during render tears down cached synth so next render succeeds cleanly
    with SoundFont.default(backend="fluidsynth") as sf:
        sf.render(notes, timeline=tl, duration_beats=0.5)
        first_synth = sf._fs_synth
        assert first_synth is not None

        orig_noteon = _fs.Synth.noteon

        def failing_noteon(self, *args, **kwargs):
            raise RuntimeError("injected synth failure")

        monkeypatch.setattr(_fs.Synth, "noteon", failing_noteon)
        with pytest.raises(RuntimeError, match="injected synth failure"):
            sf.render(notes, timeline=tl, duration_beats=0.5)
        assert sf._fs_synth is None

        monkeypatch.setattr(_fs.Synth, "noteon", orig_noteon)
        recovered = sf.render(notes, timeline=tl, duration_beats=0.5)
        assert sf._fs_synth is not None
        assert sf._fs_synth is not first_synth
        assert float(np.max(np.abs(recovered.data))) > 0.01

    # 2. Concurrent renders on one shared SoundFont serialize safely via per-instance lock
    sfload_calls = 0
    orig_sfload = _fs.Synth.sfload

    def counting_sfload(self, *args, **kwargs):
        nonlocal sfload_calls
        sfload_calls += 1
        return orig_sfload(self, *args, **kwargs)

    monkeypatch.setattr(_fs.Synth, "sfload", counting_sfload)

    with SoundFont.default(backend="fluidsynth") as shared_sf:

        def _worker(prog: int) -> float:
            buf = shared_sf.render(
                notes, timeline=tl, duration_beats=0.5, programs={0: prog}
            )
            return float(np.max(np.abs(buf.data)))

        with ThreadPoolExecutor(max_workers=4) as pool:
            peaks = list(pool.map(_worker, range(8)))

    assert all(p > 0.01 for p in peaks)
    assert sfload_calls == 1


def test_soundfont_fluidsynth_7thorder_sinc_and_float32_and_meltysynth_banks(
    tmp_path: Path,
) -> None:
    """SoundFont enables INTERP_7THORDER + fluid_synth_write_float on FluidSynth and forwards banks on MeltySynth."""
    import ctypes
    from unittest.mock import patch

    import numpy as np

    from vibewhl.core.timeline import NoteEvent, Timeline
    from vibewhl.instruments import soundfont as sf_mod
    from vibewhl.instruments.soundfont import INTERP_7THORDER, SoundFont

    dummy_sf2 = tmp_path / "dummy.sf2"
    dummy_sf2.write_bytes(b"RIFF")

    # 1. Verify FluidSynth configures INTERP_7THORDER and renders float32 via fluid_synth_write_float
    interp_calls: list[tuple[object, int, int]] = []
    write_float_calls: list[int] = []
    get_samples_called = False

    class _FakeFL:
        @staticmethod
        def fluid_synth_set_interp_method(
            synth_ptr: object, chan: int, method: int
        ) -> int:
            interp_calls.append((synth_ptr, chan, method))
            return 0

        @staticmethod
        def fluid_synth_write_float(
            _synth_ptr: object,
            length: int,
            lout: int,
            _loff: int,
            _lincr: int,
            rout: int,
            _roff: int,
            _rincr: int,
        ) -> int:
            write_float_calls.append(length)
            l_arr = (ctypes.c_float * length).from_address(lout)
            r_arr = (ctypes.c_float * length).from_address(rout)
            for i in range(length):
                l_arr[i] = 0.25
                r_arr[i] = -0.25
            return 0

    class _FakeFluidSynth:
        def __init__(self, gain: float = 0.65, samplerate: float = 48000.0) -> None:
            self.synth = 0x1234
            self.gain = gain
            self.samplerate = samplerate

        def setting(self, _key: str, _val: object) -> None:
            return None

        def sfload(self, _path: str) -> int:
            return 1

        def program_select(self, _ch: int, _sfid: int, _bank: int, _prog: int) -> None:
            return None

        def noteon(self, _ch: int, _pitch: int, _vel: int) -> None:
            return None

        def noteoff(self, _ch: int, _pitch: int) -> None:
            return None

        def cc(self, _ch: int, _ctrl: int, _val: int) -> None:
            return None

        def pitch_bend(self, _ch: int, _val: int) -> None:
            return None

        def get_samples(self, _chunk: int) -> np.ndarray:
            nonlocal get_samples_called
            get_samples_called = True
            return np.zeros(_chunk * 2, dtype=np.int16)

        def delete(self) -> None:
            return None

    class _FakeFSModule:
        _fl = _FakeFL()
        Synth = _FakeFluidSynth

    with (
        patch.object(sf_mod, "_fs", _FakeFSModule()),
        patch.object(sf_mod, "_HAS_FLUIDSYNTH", True),
    ):
        inst_fs = SoundFont(dummy_sf2, backend="fluidsynth")
        tl = Timeline(bpm=120.0)
        buf_fs = inst_fs.render(
            [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.25, velocity=100)],
            timeline=tl,
            duration_seconds=0.05,
        )
        assert interp_calls == [(0x1234, -1, INTERP_7THORDER)]
        assert sum(write_float_calls) == buf_fs.num_samples
        assert not get_samples_called
        assert buf_fs.data.dtype == np.float32
        assert np.allclose(buf_fs.data[0], 0.25)
        assert np.allclose(buf_fs.data[1], -0.25)

    # 2. Verify MeltySynth accepts and applies `banks` via MIDI CC0 Bank Select
    midi_msgs: list[tuple[int, int, int, int]] = []

    class _FakeMeltySynth:
        def __init__(self, _sf: object, _settings: object) -> None:
            return None

        def process_midi_message(
            self, ch: int, cmd: int, data1: int, data2: int
        ) -> None:
            midi_msgs.append((ch, cmd, data1, data2))

        def note_on(self, _ch: int, _pitch: int, _vel: int) -> None:
            return None

        def note_off(self, _ch: int, _pitch: int) -> None:
            return None

        def render(self, _l_arr: object, _r_arr: object) -> None:
            return None

    with (
        patch.object(sf_mod, "_load_meltysynth_cached", return_value=object()),
        patch.object(sf_mod.ms, "Synthesizer", _FakeMeltySynth),
    ):
        inst_ms = SoundFont(dummy_sf2, backend="meltysynth")
        tl = Timeline(bpm=120.0)
        inst_ms.render(
            [
                NoteEvent(
                    pitch=60,
                    start_beat=0.0,
                    duration_beats=0.25,
                    velocity=100,
                    channel=0,
                )
            ],
            timeline=tl,
            duration_seconds=0.05,
            programs={0: 5},
            banks={0: 2, 9: 128},
        )
        # Bank select CC0 must be sent before program change
        assert (0, 0xB0, 0x00, 2) in midi_msgs
        assert (9, 0xB0, 0x00, 0) in midi_msgs
        assert (0, 0xC0, 5, 0) in midi_msgs
        assert midi_msgs.index((0, 0xB0, 0x00, 2)) < midi_msgs.index((0, 0xC0, 5, 0))


def test_soundfont_defaults_to_meltysynth_even_when_fluidsynth_available(
    tmp_path: Path, monkeypatch
) -> None:
    """Default SoundFont(sf2_path) selects 'meltysynth' even when host libfluidsynth is present."""
    from vibewhl.instruments import soundfont as sf_mod
    from vibewhl.instruments.soundfont import SoundFont

    dummy_sf2 = tmp_path / "dummy.sf2"
    dummy_sf2.write_bytes(b"RIFF")

    monkeypatch.setattr(sf_mod, "_HAS_FLUIDSYNTH", True)
    sf_default = SoundFont(dummy_sf2)
    assert sf_default.backend == "meltysynth"

    sf_auto = SoundFont(dummy_sf2, backend="auto")
    assert sf_auto.backend == "fluidsynth"

    monkeypatch.setattr(sf_mod, "_HAS_FLUIDSYNTH", False)
    sf_auto_fallback = SoundFont(dummy_sf2, backend="auto")
    assert sf_auto_fallback.backend == "meltysynth"


def test_soundfont_explicit_fluidsynth_raises_when_unavailable(
    tmp_path: Path, monkeypatch
) -> None:
    """Explicit backend='fluidsynth' raises a clear error instead of silently falling back."""
    import pytest

    from vibewhl.instruments import soundfont as sf_mod
    from vibewhl.instruments.soundfont import SoundFont

    dummy_sf2 = tmp_path / "dummy.sf2"
    dummy_sf2.write_bytes(b"RIFF")

    monkeypatch.setattr(sf_mod, "_HAS_FLUIDSYNTH", False)
    with pytest.raises(RuntimeError, match="fluidsynth") as exc_info:
        SoundFont(dummy_sf2, backend="fluidsynth")
    msg = str(exc_info.value).lower()
    assert "--extra fluidsynth" in msg
    assert "apt install" not in msg
    assert "brew install" not in msg


def test_sfz_sample_loading_disables_ffmpeg_by_default(
    tmp_path: Path, monkeypatch
) -> None:
    """SFZInstrument sample loading fails with LibsndfileError unless allow_ffmpeg=True."""
    import os
    import shutil
    import subprocess

    import numpy as np
    import pytest
    import soundfile as sf

    from vibewhl.instruments.sfz import SFZInstrument

    bad_sample = tmp_path / "unsupported.m4a"
    bad_sample.write_bytes(b"not a valid libsndfile audio stream")
    sfz_file = tmp_path / "patch.sfz"
    sfz_file.write_text(
        "<region> sample=unsupported.m4a lokey=60 hikey=60 pitch_keycenter=60\n",
        encoding="utf-8",
    )

    ffmpeg_called = False

    def _spy_which(name: str) -> str | None:
        nonlocal ffmpeg_called
        if name == "ffmpeg":
            ffmpeg_called = True
            return "/usr/bin/ffmpeg"
        return None

    class _FakePopen:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            r_fd, w_fd = os.pipe()
            pcm = np.array([0.25, -0.25, 0.5, -0.5], dtype=np.float32).tobytes()
            os.write(w_fd, pcm)
            os.close(w_fd)
            self.stdout = os.fdopen(r_fd, "rb")
            self.returncode = 0

        def poll(self) -> int:
            return self.returncode

        def wait(self, timeout: float | None = None) -> int:
            return self.returncode

        def kill(self) -> None:
            self.returncode = -9

    monkeypatch.setattr(shutil, "which", _spy_which)
    monkeypatch.setattr(subprocess, "Popen", _FakePopen)

    inst = SFZInstrument(sfz_file)
    assert inst.allow_ffmpeg is False
    with pytest.raises(sf.LibsndfileError):
        inst._load_sample(bad_sample)
    assert not ffmpeg_called

    loaded = inst._load_sample(bad_sample, allow_ffmpeg=True)
    assert ffmpeg_called
    assert loaded.shape == (2, 2)
    assert np.allclose(loaded[0], [0.25, 0.5])
    assert np.allclose(loaded[1], [-0.25, -0.5])
