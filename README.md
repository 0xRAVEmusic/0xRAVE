# 0xRAVE — Techno Coded in Pure Python

**0 DAW · 0 Samples · 0% AI Audio · 100% Python-Coded DSP (`NumPy` / `SciPy` / `Numba`) + 60 FPS ModernGL GLSL Shaders**

[![License: MIT](https://img.shields.io/badge/License-MIT-FFB224.svg)](LICENSE)

Every track on **0xRAVE** is deterministically synthesized from floating-point DSP equations in Python — zero Ableton, zero FL Studio, zero sample packs, and zero generative AI audio models or neural weights.

---

## Quick Start — Standalone 4-Bar Loop (`0x001 — NEON PROTOCOL`)

Run the self-contained standalone DSP core locally (requires only `numpy` and `scipy`; `numba` is optional and accelerates filter/FDN loops):

```bash
pip install numpy scipy numba
python tracks/track_0x001_neon_protocol.py
```

### Standalone Script CLI Flags & Outputs
- `python tracks/track_0x001_neon_protocol.py` → renders `0x001_4bar_loop.wav` (4-bar 6.96s stereo 48 kHz / 16-bit WAV, SciPy/NumPy 4x-oversampled soft-knee peak limiting at `-9.2 dBFS` pre-limiter RMS target / `-1.25 dBTP`)
- `python tracks/track_0x001_neon_protocol.py --fakeout` → enables the 1-bar Bar-3 kick/sub/acid fakeout preview
- `python tracks/track_0x001_neon_protocol.py --arrangement` → renders `0x001_16bar_demo.wav` (16-bar compact Intro → Build → Drop → Fakeout arrangement)
- `python tracks/track_0x001_neon_protocol.py --verify --no-wav` → runs the standalone 22-symbol/mix DSP self-check (and automatically verifies `code_events_long.json` / `code_events_short.json` when placed beside the script; full CI HUD block verification runs via `python -m pytest tests/test_hud_code_exec.py`)

### Interactive REPL (Matches Channel Banner Code 1:1)
```bash
python -c "import sys; sys.path.insert(0, 'tracks'); from track_0x001_neon_protocol import *; kick = synth_kick(f0=43.65, drive=1.55); acid = zdf_ladder(saw_b, (820, 1780)); print(kick.shape, acid.shape)"
```

---

## Reproduce the Full 120-Bar Master & 60 FPS GLSL Video

### System Prerequisites
- **Python 3.10+**
- **`ffmpeg`** in system `PATH` (required for `0xrave.py doctor`, 320 kbps MP3 export in `--audio-only`, and MP4 muxing)
- **OpenGL 3.3+ GPU context** (required for `0xrave.py doctor` shader checks and 60 FPS ModernGL video rendering; NVIDIA `h264_nvenc` used automatically with CPU `libx264` fallback)

### Commands
To render the complete 3:28 48 kHz / 24-bit studio master (`-9.19 LUFS / -1.20 dBTP` via pure-Numba 192 kHz lookahead true-peak limiting & closed-loop LUFS bisection in [`engine/audio/mastering.py`](engine/audio/mastering.py)) plus 1080p60 GPU raymarched visuals ([`engine/visual/shaders/`](engine/visual/shaders/)):

```bash
pip install -r requirements.txt
python -m pytest tests/ -q
python 0xrave.py doctor
python 0xrave.py render configs/tracks/0x001_neon_protocol.yaml --audio-only
python 0xrave.py render configs/tracks/0x001_neon_protocol.yaml
```

---

## Release Catalog

| ID | Track | Subgenre | BPM | Key | Watch | Standalone 16-bit Script |
|---|---|---|---:|---|---|---|
| `0x001` | **NEON PROTOCOL** | Berlin Dark Techno | 138 | F Phrygian (`43.65 Hz`) | [1080p60](https://www.youtube.com/watch?v=exlskznMCQU) · [Short](https://youtube.com/shorts/YpyFPypU-MM) | [`tracks/track_0x001_neon_protocol.py`](tracks/track_0x001_neon_protocol.py) |
| `0x002` | **BRUTE FORCE** | Raw Gym Hardstyle | 152 | E Harmonic Minor (`41.20 Hz`) | [1080p60](https://www.youtube.com/watch?v=nK0H6Jxu3Ww) · [Short](https://youtube.com/shorts/j623YpLi8j0) | [`tracks/track_0x002_brute_force.py`](tracks/track_0x002_brute_force.py) |
| `0x003` | **TURAN PULSE** | Steppe Ethno Rave | 124 | G Aeolian (`49.00 Hz`) | [1080p60](https://www.youtube.com/watch?v=Ys5DxD5PQ1E) · [Short](https://youtube.com/shorts/B98OQZO7Yvo) | [`tracks/track_0x003_turan_pulse.py`](tracks/track_0x003_turan_pulse.py) |
| `0x004` | **BOOST CUT** | Night Drive Drift Phonk | 140 | F# Phrygian (`46.25 Hz`) | [1080p60](https://www.youtube.com/watch?v=gBmcriLI07g) · [Short](https://youtube.com/shorts/SPRIzUWFXfA) | [`tracks/track_0x004_boost_cut.py`](tracks/track_0x004_boost_cut.py) |

---

## DSP & Visual Architecture

- **Oscillators & Acid (`engine/audio/dsp/`, `tracks/`):** 2nd-order PolyBLEP anti-aliased oscillators, asymmetric pre-filter diode saturation (`diode_sat`), and a 4x-oversampled (192 kHz) 4-pole zero-delay feedback (ZDF/TPT) nonlinear ladder filter (`zdf_ladder`)
- **Lead & Chords:** 5-voice detuned wavefolded industrial brass hoover (`hoover_wavefold`), diatonic modal warehouse chords (`modal_chord`), and 4-stage Schroeder allpass stereo decorrelation (`allpass_stab`)
- **Physical-Modeling Drums:** Phase-locked F1 (`43.65 Hz`) Berlin kick, HPF-swept mono sub-rumble (`<120 Hz` correlation `1.00`), 24-mode bronze cymbals, 16-mode forged-steel anvils, Bessel-ratio modal toms, and 58% MPC 16th-note swing
- **Space & Mastering:** 8-channel LFO-modulated Hadamard FDN reverb, 3 ms lookahead sidechain ducking (`duck`), and 4x-oversampled (192 kHz) true-peak limiting (`engine/audio/mastering.py` uses Numba lookahead limiting + LUFS bisection; standalone scripts use lightweight SciPy/NumPy soft-knee limiting)
- **Visuals (`engine/visual/shaders/`):** Custom 60 FPS ModernGL 3D raymarched brutalist warehouse GLSL shaders (`raymarch_warehouse.glsl`) driven directly by post-mix stem envelopes and 32-band logarithmic FFT

---

## Provenance & Determinism

- **"0% AI Audio"** means zero generative audio models, zero neural vocoders, and zero learned weights — every audio sample is deterministically computed from open mathematical DSP equations (`seed=2002`) with zero DAW post-processing.
- The shared engine keeps evolving between releases, so check out a track's release commit to reproduce its published master bit-for-bit (`git checkout <commit>`): `0x001` → `809041b`, `0x002` → `aa56adf`, `0x003` → `d91c9bd`, `0x004` → `c0bfc68`. Rendering an older track with the latest code gives a different master.
- Verify deterministic reproduction and zero-sample integrity locally with `python -m pytest tests/ -q` and `python 0xrave.py render configs/tracks/0x001_neon_protocol.yaml --audio-only`.

---

## License & Links

Released under the [MIT License](LICENSE).

- **YouTube (16:9 1080p60 + Shorts):** https://www.youtube.com/@0xRAVEmusic
- **Instagram:** https://instagram.com/0xRAVE
- **TikTok:** https://tiktok.com/@0xRAVE
