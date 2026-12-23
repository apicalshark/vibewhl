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
        NoteEvent(pitch=36, start_beat=0.0, duration_beats=0.5, velocity=115, channel=9),
        NoteEvent(pitch=42, start_beat=0.5, duration_beats=0.25, velocity=90, channel=9),
        NoteEvent(pitch=38, start_beat=1.0, duration_beats=0.5, velocity=110, channel=9),
        NoteEvent(pitch=42, start_beat=1.5, duration_beats=0.25, velocity=90, channel=9),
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
        assert buf.shape == (2, int(1.5 * SAMPLE_RATE)), f"{kind}: bad shape {buf.shape}"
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


def test_eight_bar_arrangement_mixes_sf2_drums_faust_synths_and_riser(tmp_path: Path) -> None:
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
        drum_2bar_notes.append(NoteEvent(pitch=36, start_beat=float(beat), duration_beats=0.4, velocity=118, channel=9))
        drum_2bar_notes.append(NoteEvent(pitch=42, start_beat=beat + 0.5, duration_beats=0.2, velocity=85, channel=9))
        if beat % 2 == 1:
            drum_2bar_notes.append(NoteEvent(pitch=38, start_beat=float(beat), duration_beats=0.4, velocity=112, channel=9))
    drum_2bar = sf.render(drum_2bar_notes, timeline=tl, duration_beats=8.0)
    drums_8bar = AudioBuffer(np.tile(drum_2bar.data, (1, 4))).pad_or_trim(session.total_samples)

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

    session.add_track("drums", drums_8bar, gain_db=0.0)
    session.add_track("bass", bass_buf, gain_db=-2.0, fx=FXChain().highpass(32.0))
    session.add_track(
        "lead",
        lead_buf,
        gain_db=-4.0,
        fx=FXChain().highpass(180.0).reverb(room_size=0.5, wet_level=0.22, dry_level=0.85),
    )
    session.add_track("riser", riser_buf, gain_db=-6.0, offset_beats=0.0)
    session.add_sidechain(target="bass", trigger="drums", threshold_db=-22.0, ratio=7.0)

    bundle = session.render(
        out_dir=tmp_path / "eight_bar_demo",
        target_lufs=-10.5,
        ceiling_dbtp=-1.0,
    )

    assert bundle.mix_path.exists()
    for stem_name in ("drums", "bass", "lead", "riser"):
        assert (bundle.stems_dir / f"{stem_name}.wav").exists()

    lufs = float(pyln.Meter(SAMPLE_RATE).integrated_loudness(bundle.mix.to_frames_channels().astype(np.float64)))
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


def test_meltysynth_rejects_truncated_inflated_chunks_without_memory_spike(tmp_path: Path) -> None:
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
    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.25, velocity=100, channel=0)]

    for chunk_id, declared_size in chunk_specs:
        for inflate_pdta in (True, False):
            sf2_bytes = _build_truncated_sf2(
                chunk_id,
                declared_size,
                inflate_pdta_list=inflate_pdta,
            )
            sf2_path = tmp_path / f"truncated_{chunk_id.decode('ascii')}_{int(inflate_pdta)}.sf2"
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





