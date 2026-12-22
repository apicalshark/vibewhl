"""Offline 4-bar starter script using only bundled vibewhl synths, drums, SFX, and FXChain."""

from pathlib import Path

from vibewhl import (
    SFX,
    DrumKit,
    FXChain,
    NoteEvent,
    Session,
    Synth,
    note_to_midi,
    voice_lead,
)


def main(out_dir: Path = Path("outputs/quickstart_offline")) -> None:
    session = Session(bpm=124.0, bars=4.0, title="Offline Quickstart")
    tl = session.timeline
    total_beats = 16.0

    # 1. Procedural four-on-the-floor drums (zero external downloads)
    kit = DrumKit()
    drum_notes: list[NoteEvent] = []
    for bar in range(4):
        base = bar * 4.0
        for beat in range(4):
            drum_notes.append(
                NoteEvent(pitch=36, start_beat=base + beat, duration_beats=0.5, velocity=112)
            )
        drum_notes.append(NoteEvent(pitch=38, start_beat=base + 1.0, duration_beats=0.5, velocity=98))
        drum_notes.append(NoteEvent(pitch=38, start_beat=base + 3.0, duration_beats=0.5, velocity=100))
        for step in range(8):
            drum_notes.append(
                NoteEvent(pitch=42, start_beat=base + step * 0.5, duration_beats=0.25, velocity=76)
            )
    drums_buf = kit.render(drum_notes, timeline=tl, duration_beats=total_beats)

    # 2. Voice-led supersaw chords
    prog = voice_lead(["Am9", "Fmaj7", "Cmaj7", "G6"], register=(57, 76))
    pad_notes = [
        NoteEvent(pitch=midi, start_beat=i * 4.0, duration_beats=3.8, velocity=86)
        for i, voicing in enumerate(prog)
        for midi in voicing
    ]
    pad_buf = Synth("supersaw").render(pad_notes, timeline=tl, duration_beats=total_beats)

    # 3. Sub bass
    bass_notes = [
        NoteEvent(pitch=note_to_midi(root), start_beat=i * 4.0, duration_beats=3.75, velocity=100)
        for i, root in enumerate(["A1", "F1", "C2", "G1"])
    ]
    bass_buf = Synth("reese_bass").render(bass_notes, timeline=tl, duration_beats=total_beats)

    # 4. Procedural transition riser on bar 4
    riser_buf = SFX.render("riser", duration_seconds=tl.beats_to_seconds(4.0))

    # 5. Mix, sidechain ducking, and mastering
    session.add_track("drums", drums_buf, gain_db=-1.0)
    session.add_track(
        "pad",
        pad_buf,
        gain_db=-8.0,
        fx=FXChain().highpass(160.0).reverb(room_size=0.6, wet_level=0.25),
    )
    session.add_track("bass", bass_buf, gain_db=-6.0, fx=FXChain().lowpass(240.0))
    session.add_track("riser", riser_buf, gain_db=-10.0, offset_beats=12.0)
    session.add_sidechain(target="pad", trigger="drums", threshold_db=-24.0, ratio=4.0)
    session.add_sidechain(target="bass", trigger="drums", threshold_db=-22.0, ratio=5.0)

    bundle = session.render(out_dir, target_lufs=-14.0, ceiling_dbtp=-1.0)
    print(f"Mastered mix: {bundle.mix_path}")
    print(f"Stems:        {sorted(bundle.stems.keys())}")


if __name__ == "__main__":
    main()
