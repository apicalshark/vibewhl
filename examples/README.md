# `vibewhl` Examples

Starter scripts and full-length production benchmarks for `vibewhl`. Run any script from the repository root with `uv run python examples/<script>.py`.

| Script | Mode | Description |
| :--- | :--- | :--- |
| [`quickstart_offline.py`](quickstart_offline.py) | **Offline** | Concise (< 80 lines) 4-bar starter mix using bundled procedural drums, `supersaw` chords, `reese_bass`, `SFX` riser, `FXChain`, sidechain ducking, and mastering. Zero downloads required. |
| [`mochi_starlight_kawaii_bass.py`](mochi_starlight_kawaii_bass.py) | **Offline** | Full-length 84-bar Kawaii Future Bass production benchmark (150 BPM) built with bundled synths, procedural drums, and offline starter SFZ patches. |
| [`cinema_showcase.py`](cinema_showcase.py) | **Download-backed** | 100% acoustic orchestral cinema piece ("Letters in Autumn", F Major, 3/4, 78 BPM rubato) using `StudioBundle` orchestral SFZ banks. |
| [`roc_flag_anthem_symphony.py`](roc_flag_anthem_symphony.py) | **Download-backed** | Acoustic symphonic military orchestra & grand choir arrangement using `StudioBundle` SFZ banks. |
| [`medieval_jrpg_symphony.py`](medieval_jrpg_symphony.py) | **Download-backed** | Acoustic medieval JRPG orchestral symphony ("Crown of the Dawnlit Realm") using `StudioBundle` SFZ banks. |
| [`aether_and_ember.py`](aether_and_ember.py) | **Download-backed** | 3-minute acoustic symphonic score ("Aether & Ember") using `StudioBundle` SFZ banks and downloaded SoundFont2 assets. |
| [`compose_renaissance_hardcore.py`](compose_renaissance_hardcore.py) | **Download-backed** | Renaissance Hardcore / Symphonic Artcore / J-Core showcase (183.5 BPM) combining `StudioBundle` SFZ banks, SoundFont2, and Faust synths. |
| [`circus_rave_benchmark.py`](circus_rave_benchmark.py) | **Download-backed** | Circus Rave / Happy Hardcore / Denpa 185 BPM benchmark combining `StudioBundle` SFZ banks with hardcore DSP chains. |

## Quick Start (Offline)

```bash
uv run python examples/quickstart_offline.py
```

Outputs are written to `outputs/quickstart_offline/mix.wav` and `outputs/quickstart_offline/stems/*.wav`.
