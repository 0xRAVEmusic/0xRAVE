"""
0xRAVE v5.5 Pure-Python Algorithmic Techno Synthesis Engine (0 DAW · 0 Samples · 100% Python).

v5.5 Breakthrough Upgrades:
  1. Post-Filter TB-303 VCA + RC Accent Capacitor Circuit + 4x-Oversampled Numba ZDF Diode Ladder
  2. Voice-Level Open-Hat Choking (kills 126ms post-bus attack-crush bug!) + Prime-Length Monotonic
     Round-Robin Drum Pools (kills dead `g_step % 4` static loop!) + 4-Bar Groove Dynamics
  3. 3.0 ms Pre-Transient Lookahead Sidechain + HPF-Swept & Fakeout-Gated Warehouse Rumble
  4. True Diatonic Scale-Degree `acid`, `stab`, `iron_chord` (i -> bII call-and-response) & Chord-Following `pad`
  5. Explosive Drop 1 (`mute_kick_last_bars` + full-low-end HPF sweep + 2-beat breath) + Early Filtered
     `iron_chord`/Bar-4 `anvil` Identity in Drop 1 Part B + Breakdown Stereo Bloom + DJ-Clean Strip-Down Outro
  6. True `seamless_loop` Bar-Boundary Tail-Wraparound Short Engine (>100% AVD rewatch loops!)
  7. Post-Automation / Post-Sidechain / Post-Fakeout Truthful Stem Telemetry + `is_fakeout`/`is_drop2` flags
     + Exact 100% Pure-Python Numba Closed-Loop Mastering (`target_lufs +- 0.08 LU`)!
"""
import ast
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import yaml
from scipy.signal import fftconvolve, resample_poly

from .dsp.oscillators import polyblep_saw, polyblep_morph, supersaw_stereo, reese_bass_stereo
from .dsp.filters import (
    butter_filter, soft_clip, resonant_lpf_curve, resonant_lpf_env,
    mono_maker, peaking_eq, high_shelf_eq, sweeping_hpf, lr4_split_2band, zdf_diode_ladder_4p,
)
from .dsp.kernels import (
    fdn_reverb_8ch, tape_ping_pong_delay, allpass_decorrelate_stereo,
    itu_bs1770_momentary_lufs,
)
from .dsp.groove import (
    build_scale_hz, key_root_hz,
    euclidean_pattern, instrument_step_time_sec,
)
from .dsp.drums import (
    synth_kick, synth_hat, synth_clap, synth_ride,
    synth_perc_fm, synth_build_snare, synth_crash, synth_laser_zap,
    synth_industrial_anvil, synth_industrial_tom,
)
from .mastering import master_audio, export_masters, trim_and_zero_taper, _percentile_rms_400ms
from .code_gen import generate_canonical_code_block, validate_code_events_authenticity
from .qc import run_audio_qc
from ..config_schema import validate_track_dict

SR = 48000
TELEMETRY_FPS = 60


def _validate_python_line(code_line: str) -> str:
    try:
        ast.parse(code_line)
        return code_line
    except SyntaxError as exc:
        raise ValueError(f"Invalid Python syntax in HUD code_line: {code_line!r} -> {exc}") from exc


def _format_chapter_name(raw_name: str, custom_label: str | None = None) -> str:
    if custom_label:
        return custom_label
    tokens = raw_name.replace("_", " ").split()
    out = []
    for tok in tokens:
        if re.match(r"^0[xX][0-9a-fA-F]+$", tok):
            out.append("0x" + tok[2:].upper())
        elif tok.upper() in ("BPM", "DSP", "303", "EBM", "FX"):
            out.append(tok.upper())
        elif tok.upper() == "TB303":
            out.append("TB-303")
        elif tok.lower() == "7voice":
            out.append("7-Voice")
        elif tok.lower() == "and":
            out.append("&")
        else:
            out.append(tok.capitalize())
    return " ".join(out)


def _correlated_stereo_noise(n: int, rng: np.random.Generator, width: float = 0.44) -> np.ndarray:
    common = rng.standard_normal(n)
    side = rng.standard_normal(n) * width
    return np.column_stack([common + side, common - side]) / np.sqrt(1.0 + width * width)


def _create_mono_rumble_ir(duration: float, decay: float, rng: np.random.Generator) -> np.ndarray:
    n = int(duration * SR)
    t = np.linspace(0.0, 1.0, n)
    env = np.power(1.0 - t, decay)
    noise = rng.standard_normal(n) * env
    ir = butter_filter(noise, 132.0, "low", order=3, sr=SR)
    energy = float(np.sqrt(np.sum(ir ** 2))) + 1e-9
    return ir / energy


def _add_mono(buf: np.ndarray, sig: np.ndarray, idx: int, amp: float = 1.0, pan: float = 0.0) -> None:
    if idx < 0:
        return
    end = min(len(buf), idx + len(sig))
    if end <= idx:
        return
    seg = sig[:end - idx] * amp
    buf[idx:end, 0] += seg * np.cos((pan + 1.0) * np.pi * 0.25)
    buf[idx:end, 1] += seg * np.sin((pan + 1.0) * np.pi * 0.25)


def _add_stereo(buf: np.ndarray, sig: np.ndarray, idx: int, amp: float = 1.0) -> None:
    if idx < 0:
        return
    end = min(len(buf), idx + len(sig))
    if end <= idx:
        return
    buf[idx:end] += sig[:end - idx] * amp


def _render_acid_303_zdf(
    step_events: List[Dict[str, Any]],
    total_samples: int,
    step_dur: float,
    drive: float = 2.3,
    square_mix: float = 0.18,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Hardware-Parity TB-303 Acid Synthesizer:
      - Post-VCF VCA topology (`filtered * amp_curve` AFTER ZDF diode ladder -> authentic resonant tail!)
      - TB-303 accent RC capacitor accumulation (consecutive accents shorten decay & boost resonance!)
      - Continuous 65ms portamento glide on slides + 192 kHz 4x oversampled ZDF diode ladder
    """
    cutoff_curve = np.full(total_samples, 380.0, dtype=np.float64)
    res_k_curve = np.full(total_samples, 1.8, dtype=np.float64)
    if not step_events:
        return np.zeros(total_samples, dtype=np.float64), cutoff_curve, res_k_curve

    freq_curve = np.full(total_samples, step_events[0]["freq"], dtype=np.float64)
    amp_curve = np.zeros(total_samples, dtype=np.float64)

    last_freq = float(step_events[0]["freq"])
    glide_samples = int(0.068 * SR)
    step_n = int(step_dur * SR)
    accent_cap = 0.0

    for ev in step_events:
        idx = ev["idx"]
        if idx >= total_samples:
            continue
        f_target = float(ev["freq"])
        slide = bool(ev.get("slide", False))
        accent = bool(ev.get("accent", False))
        base_cut = float(ev["cutoff"])
        q_val = float(ev["q"])
        res_k = float(np.clip(0.55 + (q_val - 1.0) * 0.36, 0.4, 3.35))
        amp = float(ev["amp"])

        accent_cap = min(1.0, accent_cap * 0.55 + (0.65 if accent else 0.0))

        dur_n = int(step_n * (1.72 if slide else (1.28 if accent else 0.98)))
        end = min(total_samples, idx + dur_n)
        seg_n = end - idx
        if seg_n <= 4:
            continue

        t = np.arange(seg_n, dtype=np.float64) / SR
        # Iconic Liquid Roland TB-303 Slide: ALL slide-flagged notes (including +12st octave leaps!) glide smoothly over 58ms!
        if slide:
            g_n = min(seg_n, glide_samples)
            f_seg = np.full(seg_n, f_target, dtype=np.float64)
            f_seg[:g_n] = np.geomspace(max(20.0, last_freq), max(20.0, f_target), g_n)
        else:
            f_seg = np.full(seg_n, f_target, dtype=np.float64)
        freq_curve[idx:end] = f_seg
        last_freq = f_target

        # True Liquid Acid Resonance & Accent Articulation (k up to 3.45 squelch + snappy liquid 303 sweep on accents!)
        floor_c = base_cut * (0.34 + 0.08 * accent_cap)
        peak_c = min(4650.0, base_cut * (2.80 + 0.55 * accent_cap if accent else 1.52))
        tau_f = (0.074 - 0.010 * accent_cap) if accent else 0.120
        c_seg = floor_c + (peak_c - floor_c) * np.exp(-t / max(0.048, tau_f))
        cutoff_curve[idx:end] = np.maximum(cutoff_curve[idx:end], c_seg)
        res_k_curve[idx:end] = min(3.46, res_k * (1.34 + 0.16 * accent_cap if accent else 0.88))

        atk = 1.0 - np.exp(-t / 0.0020)
        dec = np.exp(-t / (step_dur * (1.92 if slide else (1.52 if accent else 1.15))))
        env = atk * dec * amp * (1.42 if accent else 0.86)
        amp_curve[idx:end] = np.maximum(amp_curve[idx:end], env)

    raw = polyblep_morph(freq_curve, total_samples, sr=SR, square_mix=min(0.24, square_mix), pw=0.40, phase0=0.0)
    # 4x-oversampled pre-filter liquid asymmetric diode saturation + DC block (singing 303, ZERO buzz-clipping!)
    raw_up = resample_poly(raw, 4, 1)
    raw_up = np.tanh(raw_up * 1.38 + 0.18 * (raw_up ** 2)) * 0.78
    raw_sat = resample_poly(raw_up, 1, 4)[:total_samples]
    raw_sat -= np.mean(raw_sat)
    filtered = zdf_diode_ladder_4p(
        raw_sat,
        cutoff_curve,
        res_k_curve=res_k_curve,
        drive=float(np.clip(drive * 1.18, 1.5, 3.2)),
        asym=0.28,
        sr=SR,
        oversample=4,
    )
    out = filtered * amp_curve
    out = butter_filter(out, 165.0, "high", order=3, sr=SR)
    out = peaking_eq(out, freq_hz=490.0, gain_db=-1.8, q=1.5, sr=SR)   # carve 500 Hz boxy congestion cleanly!
    out = peaking_eq(out, freq_hz=1550.0, gain_db=+1.4, q=1.1, sr=SR)  # liquid singing 303 vocal formants!
    # 4x-oversampled post-filter warm asymmetric drive + DC block
    out_up = resample_poly(out, 4, 1)
    out_up = np.tanh(out_up * 1.16 + 0.10 * (out_up ** 2))
    out = resample_poly(out_up, 1, 4)[:total_samples]
    out -= np.mean(out)
    return out, cutoff_curve, res_k_curve


def _extract_telemetry(
    stems: Dict[str, np.ndarray],
    master: np.ndarray,
    bpm: float,
    sections_meta: List[Dict[str, Any]],
    bar_trigger_masks: np.ndarray,
    cutoff_sample_curve: np.ndarray,
    q_sample_curve: np.ndarray,
    fakeout_sample_mask: np.ndarray,
    drop2_sample_mask: np.ndarray,
    total_samples: int,
    fps: int = TELEMETRY_FPS,
) -> Tuple[Dict[str, np.ndarray], List[Dict[str, Any]]]:
    """
    60 FPS Post-Automation / Post-Sidechain Truthful Telemetry Extractor:
      - dBFS-calibrated post-mix stem meters (SUB reflects real sidechain ducking & drops to 0% on fakeouts!)
      - Smooth 140ms meter release on `acid` (303) & `lead` so live bars peak accurately during drops
      - Sample-accurate `is_fakeout` and `is_drop2` shader choreography signals!
    """
    n_frames = int(np.ceil((total_samples / SR) * fps))
    hop = SR / float(fps)
    beat_dur = 60.0 / bpm
    step_dur = beat_dur / 4.0
    bar_dur = beat_dur * 4.0

    def env_60_dbfs(sig: np.ndarray, floor_db: float = -38.0, ceil_db: float = -4.0, rel_decay: float = 0.76) -> np.ndarray:
        mono = np.mean(sig, axis=1) if sig.ndim == 2 else sig
        out = np.zeros(n_frames, dtype=np.float32)
        win = int(hop * 2.2)
        for i in range(n_frames):
            s = int(i * hop)
            e = min(len(mono), s + win)
            if e > s:
                rms = float(np.sqrt(np.mean(mono[s:e] ** 2)))
                if rms > 2.5e-4:
                    db = 20.0 * np.log10(rms)
                    out[i] = float(np.clip((db - floor_db) / (ceil_db - floor_db), 0.0, 1.0))
        if rel_decay > 0.0:
            for i in range(1, n_frames):
                if out[i] < out[i - 1] * rel_decay:
                    out[i] = out[i - 1] * rel_decay
        return out

    kick_env = env_60_dbfs(stems["kick"], floor_db=-34.0, ceil_db=-4.0, rel_decay=0.72)
    # 90ms smooth release on SUB meter so beat-1 sidechain snapshots show truthful sub activity (while fakeout strictly zeros to 0%!)
    bass_env = env_60_dbfs(stems["bass"], floor_db=-36.0, ceil_db=-6.0, rel_decay=0.88)
    # 220ms smooth peak-hold on 303 & SYNTH meters so drop frames never show empty 0% bars between notes!
    acid_env = env_60_dbfs(stems["acid"], floor_db=-48.0, ceil_db=-16.0, rel_decay=0.955)
    lead_env = env_60_dbfs(stems["lead"], floor_db=-52.0, ceil_db=-16.0, rel_decay=0.955)
    hat_env = env_60_dbfs(stems["drums"], floor_db=-38.0, ceil_db=-8.0, rel_decay=0.78)

    mono_m = np.mean(master, axis=1)
    fft_size = 2048
    hann = np.hanning(fft_size)
    freqs = np.fft.rfftfreq(fft_size, 1.0 / SR)
    edges = np.geomspace(35.0, 16000.0, 33)
    band_idx = [np.where((freqs >= edges[b]) & (freqs < edges[b + 1]))[0] for b in range(32)]

    from scipy.signal import resample_poly as _rpoly
    fft_bands = np.zeros((n_frames, 32), dtype=np.float32)
    waveform = np.zeros((n_frames, 64), dtype=np.float32)
    live_peak_db = np.full(n_frames, -36.0, dtype=np.float32)
    tilt = np.power(np.maximum(freqs, 40.0) / 180.0, 0.56)
    band_centers = np.sqrt(edges[:-1] * edges[1:])
    # True causal trailing 400ms 4x-oversampled True-Peak window (ZERO backward bleed across section cuts -> truthful breakdown TP!)
    pk_win = int(0.40 * SR)

    # Compute 4x-oversampled True-Peak waveform ONCE on the full master (ZERO slice-edge Gibbs overshoot!)
    master_up4 = _rpoly(master, 4, 1, axis=0)
    up4_abs = np.max(np.abs(master_up4), axis=1)
    global_tp_db = float(20.0 * np.log10(max(float(np.max(up4_abs)), 1e-6)))

    for i in range(n_frames):
        c = int(i * hop)
        s = max(0, c - fft_size // 2)
        seg = mono_m[s:s + fft_size]
        if len(seg) < fft_size:
            seg = np.pad(seg, (0, fft_size - len(seg)))
        mag = (np.abs(np.fft.rfft(seg * hann)) / (fft_size * 0.25)) * tilt
        for b in range(32):
            idxs = band_idx[b]
            if len(idxs):
                val = float(np.mean(mag[idxs]))
            else:
                # Fractional-bin linear interpolation eliminates empty sub-bass bar gaps!
                val = float(np.interp(band_centers[b], freqs, mag))
            db_v = 20.0 * np.log10(max(val, 1e-6))
            fft_bands[i, b] = float(np.clip((db_v + 50.0) / 46.0, 0.0, 1.0))
        # 42.7 ms oscilloscope window (2048 samples -> ~2 full 43.65 Hz sub cycles, ZERO flat descending slope!)
        w_seg = mono_m[c:c + 2048]
        if len(w_seg) < 2048:
            w_seg = np.pad(w_seg, (0, 2048 - len(w_seg)))
        waveform[i] = w_seg[::32].astype(np.float32)

        ps1 = min(len(up4_abs), max(16, (c + int(0.02 * SR)) * 4))
        ps0 = max(0, ps1 - pk_win * 4)
        if ps1 > ps0:
            pk_m = float(np.max(up4_abs[ps0:ps1]))
            tp_v = float(np.clip(20.0 * np.log10(max(pk_m, 1e-6)), -48.0, global_tp_db))
            live_peak_db[i] = tp_v

    mom_lufs = itu_bs1770_momentary_lufs(master, sr=SR, fps=fps)
    if len(mom_lufs) < n_frames:
        mom_lufs = np.pad(mom_lufs, (0, n_frames - len(mom_lufs)), mode="edge")
    else:
        mom_lufs = mom_lufs[:n_frames]

    for i in range(1, n_frames):
        fft_bands[i] = np.maximum(fft_bands[i], fft_bands[i - 1] * 0.72)
        live_peak_db[i] = max(live_peak_db[i], live_peak_db[i - 1] - 0.55)

    times = np.arange(n_frames, dtype=np.float32) / float(fps)
    step_arr = np.floor(times / step_dur).astype(np.int32) % 16
    bar_arr = np.floor(times / bar_dur).astype(np.int32)
    max_b = max(0, len(bar_trigger_masks) - 1)
    clamped_bar = np.clip(bar_arr, 0, max_b)

    active_steps = bar_trigger_masks[clamped_bar].astype(np.uint8)
    sample_idx = np.clip((times * SR).astype(np.int64), 0, max(0, len(cutoff_sample_curve) - 1))
    cutoff_hz = cutoff_sample_curve[sample_idx].astype(np.float32)
    res_q = q_sample_curve[sample_idx].astype(np.float32)
    is_fakeout = fakeout_sample_mask[np.clip(sample_idx, 0, max(0, len(fakeout_sample_mask) - 1))].astype(np.float32)
    is_drop2 = drop2_sample_mask[np.clip(sample_idx, 0, max(0, len(drop2_sample_mask) - 1))].astype(np.float32)

    # Guarantee SUB/KICK/303 meters read strictly 0 during fakeout bar (zero residual release leak!)
    fk_frames = is_fakeout > 0.5
    kick_env[fk_frames] = 0.0
    bass_env[fk_frames] = 0.0
    acid_env[fk_frames] = 0.0

    sec_idx_arr = np.zeros(n_frames, dtype=np.int32)
    for si, sec in enumerate(sections_meta):
        m = (times >= sec["start_sec"]) & (times < sec["end_sec"])
        sec_idx_arr[m] = si

    telemetry = {
        "fps": np.array([fps], dtype=np.int32),
        "times": times,
        "kick_env": kick_env,
        "bass_env": bass_env,
        "acid_env": acid_env,
        "lead_env": lead_env,
        "hat_env": hat_env,
        "fft_bands": fft_bands,
        "waveform": waveform,
        "mom_lufs": mom_lufs,
        "live_peak_db": live_peak_db,
        "active_steps": active_steps,
        "cutoff_hz": cutoff_hz,
        "res_q": res_q,
        "is_fakeout": is_fakeout,
        "is_drop2": is_drop2,
        "step": step_arr,
        "bar": bar_arr,
        "section_idx": sec_idx_arr,
    }
    return telemetry, sections_meta


def synth_sonic_tag(sr: int = SR) -> np.ndarray:
    dur = 0.72
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    f = 220.0 + 1450.0 * np.exp(-((t - 0.14) ** 2) / 0.004)
    saw = polyblep_saw(f, n, sr=sr)
    sig = resonant_lpf_env(saw, 300.0, 4200.0, 380.0, 0.08, q=4.2, sr=sr)
    env = (1.0 - np.exp(-t / 0.008)) * np.exp(-t / 0.20)
    st = allpass_decorrelate_stereo(np.column_stack([sig * env, sig * env]), width=0.45, sr=sr)
    return soft_clip(st * 0.34, drive=1.25, sr=sr, oversample=4)


def load_track_config(config_path: Path, presets_dir: Path) -> Dict[str, Any]:
    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    subgenre = raw.get("subgenre", "berlin_dark")
    preset_file = presets_dir / f"{subgenre}.yaml"
    cfg: Dict[str, Any] = {}
    if preset_file.exists():
        cfg = yaml.safe_load(preset_file.read_text(encoding="utf-8")) or {}
    for k, v in raw.items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            cfg[k] = {**cfg[k], **v}
        else:
            cfg[k] = v
    return validate_track_dict(cfg)


def _render_sequence(
    cfg: Dict[str, Any],
    sections: List[Dict[str, Any]],
    include_sonic_tag: bool,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray], List[Dict[str, Any]], List[Dict[str, Any]], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    0xRAVE v5.5 Core Sequence Renderer.
    Returns (mastered_yt, mastered_stream, stems_post, sections_meta, code_events,
             bar_trigger_masks, hud_cutoff_curve, hud_q_curve, fakeout_mask, drop2_mask).
    """
    bpm = float(cfg["bpm"])
    beat_dur = 60.0 / bpm
    step_dur = beat_dur / 4.0
    bar_dur = beat_dur * 4.0
    swing = float(cfg.get("swing", 0.09))
    humanize_ms = float(cfg.get("humanize_ms", 3.0))
    seed = int(cfg.get("seed", 42))
    rng = np.random.default_rng(seed)

    total_bars = sum(int(s["bars"]) for s in sections)
    is_short_seq = total_bars <= 20
    has_seamless_loop = is_short_seq and any(bool(s.get("seamless_loop", False)) for s in sections)
    exact_loop_samples = int(round(total_bars * bar_dur * SR))
    tail_sec = 1.60 if has_seamless_loop else (0.62 if is_short_seq else 1.50)
    total_samples = exact_loop_samples + int(round(tail_sec * SR))

    kick_bus = np.zeros((total_samples, 2), dtype=np.float64)
    rumble_send = np.zeros(total_samples, dtype=np.float64)
    bass_bus = np.zeros((total_samples, 2), dtype=np.float64)
    drums_bus = np.zeros((total_samples, 2), dtype=np.float64)
    lead_bus = np.zeros((total_samples, 2), dtype=np.float64)
    pad_bus = np.zeros((total_samples, 2), dtype=np.float64)
    fx_bus = np.zeros((total_samples, 2), dtype=np.float64)
    reverb_send = np.zeros((total_samples, 2), dtype=np.float64)
    delay_send = np.zeros((total_samples, 2), dtype=np.float64)

    sec_gain_env = np.ones(total_samples, dtype=np.float64)
    reverb_send_env = np.ones(total_samples, dtype=np.float64)
    delay_send_env = np.ones(total_samples, dtype=np.float64)
    lead_duck_acid = np.ones(total_samples, dtype=np.float64)
    fakeout_gate = np.ones(total_samples, dtype=np.float64)
    fakeout_sample_mask = np.zeros(total_samples, dtype=np.float32)
    drop2_sample_mask = np.zeros(total_samples, dtype=np.float32)
    bar_trigger_masks = np.zeros((total_bars + 2, 16), dtype=np.uint8)
    hud_cutoff_curve = np.full(total_samples, 1100.0, dtype=np.float64)
    hud_q_curve = np.full(total_samples, 5.2, dtype=np.float64)

    key = cfg.get("key", "F")
    scale = cfg.get("scale", "phrygian")
    root_f1_hz = key_root_hz(key, octave=1)
    bass_scale = build_scale_hz(key, scale, octave=1, num_octaves=3)
    lead_scale = build_scale_hz(key, scale, octave=3, num_octaves=2)
    chord_prog = cfg.get("chord_degrees", [0, 1, 0, 4])

    subgenre = cfg.get("subgenre", "berlin_dark")
    kick_style = cfg.get("kick_style", "berlin")
    hat_style = cfg.get("hat_style", "909")

    # Prime-length dynamic round-robin drum pools (NEVER lock onto g_step % 4 == 0!)
    # Tight club kick-tail envelope (adapts to >=145 BPM hard techno so sub separation stays >= 4.5 dB!)
    k_hold_s = 0.076 if bpm >= 145.0 else 0.088
    k_dec_s = 0.042 if bpm >= 145.0 else 0.048
    kick_pool = []
    for i in range(7):
        k_raw = synth_kick(style=kick_style, sr=SR, rng=rng, root_hz=root_f1_hz, velocity=0.91 + 0.025 * i)
        tk_e = np.arange(len(k_raw), dtype=np.float64) / SR
        k_trim = np.where(tk_e < k_hold_s, 1.0, np.exp(-(tk_e - k_hold_s) / k_dec_s))
        k_shaped = k_raw * k_trim
        # Razor-sharp 4.5ms 2.4-4.2 kHz industrial beater transient click so 0-5ms attack punches AHEAD of 20-80ms sub body!
        c_n = min(len(k_shaped), int(0.008 * SR))
        t_c = np.arange(c_n, dtype=np.float64) / SR
        click_sig = (
            np.sin(2.0 * np.pi * (3800.0 * np.exp(-t_c / 0.0018) + 1850.0) * t_c) * 0.65
            + rng.standard_normal(c_n) * 0.35
        ) * (1.0 - np.exp(-t_c / 0.00035)) * np.exp(-t_c / 0.0022)
        click_sig = butter_filter(click_sig, [1800.0, 6200.0], "band", order=2, sr=SR)
        k_shaped[:c_n] += click_sig * (0.48 if subgenre == "industrial_hard" else 0.30)
        kick_pool.append(np.tanh(k_shaped * 1.08))
    kick_filt = butter_filter(kick_pool[0], 340.0, "low", order=2, sr=SR)
    hat_c_pool = [synth_hat(False, style=hat_style, sr=SR, rng=rng, velocity=0.72 + 0.07 * i) for i in range(7)]
    hat_o_pool = [synth_hat(True, style=hat_style, sr=SR, rng=rng, velocity=0.82 + 0.07 * i) for i in range(5)]
    clap_pool = [synth_clap(sr=SR, rng=rng, tight=(subgenre == "industrial_hard"), velocity=0.88 + 0.05 * i) for i in range(5)]
    ride_pool = [synth_ride(sr=SR, rng=rng, velocity=0.80 + 0.055 * i) for i in range(7)]
    perc_pool = [synth_perc_fm(i % 3, sr=SR, rng=rng, velocity=0.80 + 0.06 * (i % 4)) for i in range(7)]
    anvil_pool = []
    for i in range(7):
        av = synth_industrial_anvil(i % 3, sr=SR, rng=rng, velocity=0.78 + 0.07 * (i % 4))
        # Subtle per-hit pitch/timbre micro-variation (+-2.5%) kills cloned metallic fatigue!
        p_ratio = 0.975 + 0.009 * i
        new_n = max(64, int(round(len(av) / p_ratio)))
        t_orig = np.linspace(0.0, 1.0, len(av))
        t_new = np.linspace(0.0, 1.0, new_n)
        av_p = np.column_stack([np.interp(t_new, t_orig, av[:, 0]), np.interp(t_new, t_orig, av[:, 1])])
        av_p = butter_filter(av_p, 190.0, "high", order=4, sr=SR)
        anvil_pool.append(soft_clip(av_p, drive=1.22, sr=SR, oversample=4))
    crash_hit = synth_crash(sr=SR, rng=rng)
    laser_hit = synth_laser_zap(sr=SR)

    hit_cnt = {"kick": 0, "hat_c": 0, "hat_o": 0, "clap": 0, "ride": 0, "perc": 0, "anvil": 0}
    open_hat_hits: List[Tuple[int, np.ndarray, float]] = []
    choke_indices: List[int] = []

    acid_cfg = cfg.get("acid", {})
    acid_pat = acid_cfg.get("pattern", [1,0,1,0,0,1,0,0,1,0,0,1,0,1,0,0])
    acid_notes = acid_cfg.get("notes", [0,0,1,0,0,0,0,0,4,0,0,1,0,0,0,0])
    acid_slides = acid_cfg.get("slides", [0,0,1,0,0,0,0,0,0,0,0,1,0,1,0,0])
    acid_accents = acid_cfg.get("accents", [1,0,1,0,0,0,0,0,1,0,0,1,0,0,0,0])
    acid_pat_b = acid_cfg.get("pattern_b") or acid_pat
    acid_notes_b = acid_cfg.get("notes_b") or acid_notes
    acid_slides_b = acid_cfg.get("slides_b") or acid_slides
    acid_accents_b = acid_cfg.get("accents_b") or acid_accents

    perc_pat = euclidean_pattern(int(cfg.get("perc_pulses", 5)), 16, rotation=3)
    ghost_3_16 = [1 if (i % 3 == 0 and i % 4 != 0) else 0 for i in range(16)]
    lead_pat = cfg.get("lead_pattern", [1,0,0,1,0,0,1,0,0,1,0,0,1,0,1,0])
    lead_deg = cfg.get("lead_degrees", [0,0,0,1,0,0,4,0,0,3,0,0,1,0,0,0])
    lead_deg_b = cfg.get("lead_degrees_b", [7,0,0,8,0,0,7,0,0,5,0,0,4,0,1,0])
    hat_vel_groove = [0.44, 0.80, 0.56, 1.00]  # Asymmetric 4-step Berlin club 16th velocity pocket (zero grid stiffness!)
    bass_gallop = [0.0, 0.36, 0.96, 0.72]  # Authentic swung Berlin offbeat rolling bass pocket!

    # 3.0 ms Pre-Transient Lookahead Dual-Bus Sidechain (ZERO 3ms kick-transient clash!)
    sidechain = np.ones(total_samples, dtype=np.float64)
    sub_sidechain = np.ones(total_samples, dtype=np.float64)

    mid_duck_len = int(beat_dur * 0.64 * SR)
    mid_atk = max(8, int(0.002 * SR))
    # Deeper fast kick-transient ducking preserves >= 7.5 dB crest factor in 11-layer Drop 2!
    mid_depth = min(0.88, float(cfg.get("sidechain_depth", 0.90)) * 0.86)
    mid_curve = np.ones(mid_duck_len, dtype=np.float64)
    mid_curve[:mid_atk] = np.linspace(1.0, 1.0 - mid_depth, mid_atk)
    mid_curve[mid_atk:] = 1.0 - mid_depth * np.exp(-np.arange(mid_duck_len - mid_atk) / (beat_dur * 0.19 * SR))

    sub_duck_len = int(beat_dur * (0.90 if bpm >= 145.0 else 0.94) * SR)
    # 44ms pre-kick cleanser clears 350-400ms sub pocket cleanly on BOTH Long & Short (15+ dB beat modulation!)
    sub_atk = max(8, int((0.044 if bpm >= 145.0 else 0.036) * SR))
    sub_hold = max(16, int((0.092 if bpm >= 145.0 else (0.148 if is_short_seq else 0.128)) * SR))
    sub_rel = max(32, sub_duck_len - sub_atk - sub_hold)
    sub_curve = np.ones(sub_duck_len, dtype=np.float64)
    sub_min = (0.012 if is_short_seq else 0.020) if bpm >= 145.0 else 0.004
    sub_rel_tau = (beat_dur * (0.31 if is_short_seq else 0.28) * SR) if bpm >= 145.0 else (beat_dur * 0.47 * SR)
    sub_curve[:sub_atk] = 1.0 - (1.0 - sub_min) * np.power(np.linspace(0.0, 1.0, sub_atk), 1.4)
    sub_curve[sub_atk:sub_atk + sub_hold] = sub_min
    sub_curve[sub_atk + sub_hold:] = 1.0 - (1.0 - sub_min) * np.exp(-np.arange(sub_rel) / sub_rel_tau)

    def _trigger_sidechain(k_idx: int) -> None:
        # Start mid duck 2ms before kick, sub cleanser 36ms before kick so offbeat rumble NEVER bleeds into kick downbeat!
        k0_m = max(0, k_idx - mid_atk)
        e_m = min(total_samples, k0_m + mid_duck_len)
        if e_m > k0_m:
            sidechain[k0_m:e_m] = np.minimum(sidechain[k0_m:e_m], mid_curve[:e_m - k0_m])
        k0_s = max(0, k_idx - sub_atk)
        e_s = min(total_samples, k0_s + sub_duck_len)
        if e_s > k0_s:
            sub_sidechain[k0_s:e_s] = np.minimum(sub_sidechain[k0_s:e_s], sub_curve[:e_s - k0_s])

    def _synth_diatonic_chord(
        base_deg: int,
        intervals: Tuple[int, ...],
        n_s: int,
        detune_cents: float = 22.0,
        octave_mult: float = 0.5,
    ) -> np.ndarray:
        """100% diatonic chord built directly from lead_scale degrees (ZERO chromatic drift!)."""
        freqs = [lead_scale[(base_deg + iv) % len(lead_scale)] * octave_mult for iv in intervals]
        return sum(supersaw_stereo(f, n_s, sr=SR, detune_cents=detune_cents, rng=rng) for f in freqs) / float(len(freqs))

    def _blend_slice(buf: np.ndarray, i0: int, i1: int, proc: np.ndarray, xf_ms: float = 20.0) -> None:
        """Apply processed section audio with 20ms raised-cosine edge crossfades (ZERO section-boundary single-sample jumps!)."""
        n_s = i1 - i0
        if n_s <= 0:
            return
        xf = min(n_s // 4, max(8, int(round(xf_ms * 0.001 * SR))))
        w = np.ones(n_s, dtype=np.float64)
        if xf > 4:
            ramp_in = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, xf)))
            w[:xf] = ramp_in
            w[-xf:] = ramp_in[::-1]
        if buf.ndim == 2:
            buf[i0:i1] = buf[i0:i1] * (1.0 - w[:, None]) + proc * w[:, None]
        else:
            buf[i0:i1] = buf[i0:i1] * (1.0 - w) + proc * w

    def _fade_in_5ms(sig: np.ndarray, ms: float = 5.0) -> np.ndarray:
        """Apply a raised-cosine attack ramp to eliminate zero-sample step discontinuities on FX/section hits."""
        out = sig.copy()
        rn = min(len(out) // 3, max(8, int(round(ms * 0.001 * SR))))
        if rn > 4:
            ramp = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, rn)))
            if out.ndim == 2:
                out[:rn] *= ramp[:, None]
            else:
                out[:rn] *= ramp
        return out

    def _synth_iron_hoover_hit(
        deg_to: int,
        n_s: int,
        cur_cut: float,
        oct_mult: float = 0.5,
        tritone: bool = False,
        down_settle: bool = False,
        bar_lfo: float = 1.0,
    ) -> np.ndarray:
        """
        0x002 IRON SIGNAL Signature Hook: 5-Voice Detuned Analog PolyBLEP Saw + Sub-Square Industrial Brass Horn!
        Eliminates nasal sine-FM buzz: real anti-aliased PolyBLEP detuned saws + sub-square octave weight ->
        4x-oversampled warm asymmetric tape/wavefold saturation -> snappy resonant brass LPF sweep + -2.5 dB 1.35 kHz carve!
        """
        if tritone:
            f_target = lead_scale[0] * 1.41421356 * oct_mult
        else:
            f_target = lead_scale[deg_to % len(lead_scale)] * oct_mult
        t = np.arange(n_s, dtype=np.float64) / SR
        f_env = np.full(n_s, f_target, dtype=np.float64)
        # Authentic Roland Alpha-Juno / Berlin Rave Hoover 72ms pitch-bend swoop (+4.5st -> 0 on down_settle!)
        if down_settle:
            g_n = min(n_s, int(0.072 * SR))
            if g_n > 4:
                f_env[:g_n] = np.geomspace(max(40.0, f_target * 1.2968), max(40.0, f_target), g_n)
        else:
            g_n = min(n_s, int(0.052 * SR))
            if g_n > 4:
                f_env[:g_n] = np.geomspace(max(40.0, f_target * 0.945), max(40.0, f_target), g_n)
        # Organic analog unison chorus vibrato (4.8 Hz, +-7.5 cents) kills dry coded oscillator feel!
        f_env = f_env * (1.0 + 0.0044 * np.sin(2.0 * np.pi * 4.8 * t) * (1.0 - np.exp(-t / 0.06)))
        # 7-Voice Detuned Monstrous Analog Rave Hoover / Supersaw Stack (exact 1:1 parity with `hoover_wavefold(voices=7, ...)`!)
        detunes = (-24.0, -16.0, -8.0, 0.0, 8.0, 16.0, 24.0)
        pan_table = ((0.94, 0.34), (0.86, 0.50), (0.78, 0.62), (0.71, 0.71), (0.62, 0.78), (0.50, 0.86), (0.34, 0.94))
        l_ch = np.zeros(n_s, dtype=np.float64)
        r_ch = np.zeros(n_s, dtype=np.float64)
        for vi, cents in enumerate(detunes):
            mult = 2.0 ** (cents / 1200.0)
            v_saw = polyblep_morph(f_env * mult, n_s, sr=SR, square_mix=0.06 if vi == 3 else 0.03, pw=0.45, phase0=vi * 0.17)
            v_sub = polyblep_morph(f_env * mult * 0.5, n_s, sr=SR, square_mix=0.18, pw=0.48, phase0=vi * 0.29) * 0.58
            voice = (v_saw * 0.72 + v_sub) * 0.36
            pan_l, pan_r = pan_table[vi]
            l_ch += voice * pan_l
            r_ch += voice * pan_r
        st = np.column_stack([l_ch, r_ch]) / 2.65
        # 4x-oversampled parallel warm analog diode/tape saturation (monstrous club rave horn, ZERO nasal FM buzz!)
        st_up = resample_poly(st, 4, 1, axis=0)
        wf_up = st_up * 0.36 + np.tanh(st_up * 1.85 + 0.10 * (st_up ** 2)) * 0.64
        wf = resample_poly(wf_up, 1, 4, axis=0)[:n_s]
        wf -= np.mean(wf, axis=0, keepdims=True)
        wf = butter_filter(wf, 230.0, "high", order=4, sr=SR)
        # Warm sweeping 24dB analog brass filter (carves nasal 640/990/1240/1559 Hz cleanly, opens velvety 2.4 kHz presence!)
        hi_c = float(np.clip(cur_cut * 1.75 * bar_lfo, 1450.0, 2950.0))
        wf[:, 0] = resonant_lpf_env(wf[:, 0], 340.0, hi_c, 640.0, 0.055, q=1.35, sr=SR)
        wf[:, 1] = resonant_lpf_env(wf[:, 1], 360.0, hi_c * 1.04, 660.0, 0.055, q=1.35, sr=SR)
        wf = peaking_eq(wf, 380.0, +1.6, q=1.0, sr=SR)
        wf = peaking_eq(wf, 640.0, -3.4, q=2.4, sr=SR)
        wf = peaking_eq(wf, 990.0, -3.8, q=2.4, sr=SR)
        wf = peaking_eq(wf, 1240.0, -3.4, q=2.4, sr=SR)
        wf = peaking_eq(wf, 1559.0, -2.6, q=3.0, sr=SR)
        wf = peaking_eq(wf, 2600.0, +1.2, q=1.2, sr=SR)
        env = (1.0 - np.exp(-t / 0.011)) * np.exp(-t / max(0.22, (n_s / SR) * 0.86))
        return allpass_decorrelate_stereo(wf * env[:, None], width=0.52, sr=SR)

    acid_events: List[Dict[str, Any]] = []
    sections_meta: List[Dict[str, Any]] = []
    code_events: List[Dict[str, Any]] = []
    hpf_sweep_ranges: List[Tuple[int, int]] = []
    outro_lpf_range: Tuple[int, int, float, float, float] | None = None
    outro_rumble_hpf_range: Tuple[int, int] | None = None
    pre_drop_breath_indices: List[int] = []

    cur_bar = 0
    for sec in sections:
        sec_name = sec["name"]
        n_bars = int(sec["bars"])
        layers = set(sec.get("layers", []))
        snare_roll = bool(sec.get("snare_roll", False))
        industrial_fill = bool(sec.get("industrial_fill", False))
        fill_bars = int(sec.get("fill_bars") or min(4, n_bars))
        fill_start_local = max(0, n_bars - fill_bars) if (industrial_fill or snare_roll) else n_bars
        mute_kick_last_bars = int(sec.get("mute_kick_last_bars", 0))
        kick_fakeout_bar = sec.get("kick_fakeout_bar", None)
        short_turnaround_bar = sec.get("short_turnaround_bar", None)

        energy = float(sec.get("energy", 1.0))
        cut_start = float(sec.get("cutoff_start", 850.0))
        cut_end = float(sec.get("cutoff_end", 1600.0))
        res_q = float(np.clip(float(sec.get("res_q", 6.0)), 1.5, 9.5))
        q_outro = round(min(2.4, res_q * 0.45), 1)
        vacuum_last_beats = int(sec.get("vacuum_last_beats", 0))
        crash_in = bool(sec.get("crash_in", False))
        riser = bool(sec.get("riser", False))
        hpf_sweep = bool(sec.get("hpf_sweep", riser and ("kick" in layers or "bass" in layers)))

        start_sec = cur_bar * bar_dur
        end_sec = (cur_bar + n_bars) * bar_dur
        s_idx0 = int(round(start_sec * SR))
        s_idx1 = min(total_samples, int(round(end_sec * SR)))
        lname = sec_name.lower()

        is_drop2_sec = ("drop_02" in lname or "peak" in lname or "overload" in lname or (is_short_seq and "layer_04" in lname))
        if is_drop2_sec and s_idx1 > s_idx0:
            drop2_sample_mask[s_idx0:s_idx1] = 1.0

        # Sample-accurate continuous HUD cutoff & Q curve matching geometric midpoint in code_gen.py!
        if s_idx1 > s_idx0:
            hud_cutoff_curve[s_idx0:s_idx1] = np.geomspace(max(80.0, cut_start), max(80.0, cut_end), s_idx1 - s_idx0)
            hud_q_curve[s_idx0:s_idx1] = q_outro if "outro" in lname else res_q

        # Pre-Mastering Mix-Bus Macro Energy Architecture + Spatial Send Swell!
        if s_idx1 > s_idx0:
            if is_short_seq and "layer_04" in lname:
                # Hard-hitting Short Drop matching Long Drop 2 peak punch (~-8.8 dBFS RMS / ~-7.1 LUFS short-term max!)
                l4_n = s_idx1 - s_idx0
                l4_env = np.full(l4_n, 1.30, dtype=np.float64)
                l4_env[l4_n // 2:] = 1.38
                sec_gain_env[s_idx0:s_idx1] = l4_env
                reverb_send_env[s_idx0:s_idx1] = 1.18
                delay_send_env[s_idx0:s_idx1] = 1.18
            elif is_drop2_sec:
                # 32-bar Drop 2 peak detonation: controlled late-drop crest (>= 8.7 dB, short-term max <= -7.2 LUFS!)
                d2_n = s_idx1 - s_idx0
                d2_env = np.full(d2_n, 0.96, dtype=np.float64)
                d2_env[d2_n // 2:] = 0.98
                d2_env[(d2_n * 3) // 4:] = 0.99
                sec_gain_env[s_idx0:s_idx1] = d2_env
                rv_d2 = np.full(d2_n, 1.22, dtype=np.float64)
                dl_d2 = np.full(d2_n, 1.18, dtype=np.float64)
                tail_s = max(0, d2_n - int(round(bar_dur * 2.0 * SR)))
                rv_d2[tail_s:] = np.linspace(1.22, 2.85, d2_n - tail_s)
                dl_d2[tail_s:] = np.linspace(1.18, 2.65, d2_n - tail_s)
                reverb_send_env[s_idx0:s_idx1] = rv_d2
                delay_send_env[s_idx0:s_idx1] = dl_d2
            elif "drop" in lname:
                # 32-bar Drop 1 slams decisively over ACID_BUILD while preserving +0.7 dB headroom for Drop 2!
                d1_n = s_idx1 - s_idx0
                d1_env = np.full(d1_n, 0.87, dtype=np.float64)
                d1_env[d1_n // 2:] = 0.90
                sec_gain_env[s_idx0:s_idx1] = d1_env
                rv_d1 = np.full(d1_n, 0.98, dtype=np.float64)
                dl_d1 = np.full(d1_n, 0.96, dtype=np.float64)
                tail_d1 = max(0, d1_n - int(round(bar_dur * 2.0 * SR)))
                rv_d1[tail_d1:] = np.linspace(0.98, 2.45, d1_n - tail_d1)
                dl_d1[tail_d1:] = np.linspace(0.96, 2.15, d1_n - tail_d1)
                reverb_send_env[s_idx0:s_idx1] = rv_d1
                delay_send_env[s_idx0:s_idx1] = dl_d1
            elif "break" in lname or "void" in lname or "drift" in lname:
                br_prog = np.linspace(0.0, 1.0, s_idx1 - s_idx0)
                sec_gain_env[s_idx0:s_idx1] = 0.42 + 0.42 * np.power(br_prog, 1.65)
                rv_br = 0.55 + 1.00 * np.power(br_prog, 1.5)
                dry_cut_n = min(len(rv_br) // 4, int(round(beat_dur * SR)))
                if dry_cut_n > 32:
                    rv_br[-dry_cut_n:] = 0.0
                reverb_send_env[s_idx0:s_idx1] = rv_br
                delay_send_env[s_idx0:s_idx1] = np.where(rv_br > 0.0, 0.92, 0.0)
            elif "layer_03" in lname:
                # Pulled-back high-tension Short build (-16.2 dBFS -> >= +7.5 dB explosive Short drop jump!)
                b3_prog = np.linspace(0.0, 1.0, s_idx1 - s_idx0)
                sec_gain_env[s_idx0:s_idx1] = 1.06 + 0.22 * b3_prog
                reverb_send_env[s_idx0:s_idx1] = 1.48
                delay_send_env[s_idx0:s_idx1] = 1.35
            elif "build" in lname or "surge" in lname:
                ab_prog = np.linspace(0.0, 1.0, s_idx1 - s_idx0)
                # Clear progressive +2.0 dB climb ABOVE INIT (-13.6 -> -11.5 dBFS) while preserving explosive Drop 1 shock!
                sec_gain_env[s_idx0:s_idx1] = 0.78 + 0.22 * np.power(ab_prog, 1.1)
                reverb_send_env[s_idx0:s_idx1] = 1.30 + 1.55 * ab_prog
                delay_send_env[s_idx0:s_idx1] = 1.45
            elif "layer_02" in lname:
                sec_gain_env[s_idx0:s_idx1] = 0.72
                reverb_send_env[s_idx0:s_idx1] = 1.45
                delay_send_env[s_idx0:s_idx1] = 1.35
            elif "layer_01" in lname:
                sec_gain_env[s_idx0:s_idx1] = 0.46
            elif "outro" in lname or "shutdown" in lname:
                # Progressive stem-subtraction DJ strip-down (bars 1-8 -> 9-12 -> 13-16) instead of flat level + abrupt 5s fader pull!
                o_n = s_idx1 - s_idx0
                o_env = np.linspace(0.82, 0.52, o_n)
                sec_gain_env[s_idx0:s_idx1] = o_env
                sec_gain_env[s_idx1:] = 0.0
                rv_o = np.linspace(1.40, 0.75, o_n)
                rv_o[int(o_n * (14.0 / 16.0)):] = 0.0
                reverb_send_env[s_idx0:s_idx1] = rv_o
                reverb_send_env[s_idx1:] = 0.0
                dl_o = np.linspace(1.20, 0.35, o_n)
                dl_o[int(o_n * (11.5 / 16.0)):] = 0.0
                delay_send_env[s_idx0:s_idx1] = dl_o
                delay_send_env[s_idx1:] = 0.0
            else:  # INIT — clean club intro (~-14.2 dBFS) so ACID_BUILD climbs strictly ABOVE it!
                sec_gain_env[s_idx0:s_idx1] = 0.38
                reverb_send_env[s_idx0:s_idx1] = 0.82

            # Causal 18ms ramp finishing 5ms BEFORE drop downbeat
            ramp_n = min(int(0.018 * SR), s_idx1 - s_idx0)
            if s_idx0 > ramp_n and ("drop" in lname or "layer_04" in lname):
                r_end = max(0, s_idx0 - int(0.005 * SR))
                r_start = max(0, r_end - ramp_n)
                if r_end > r_start:
                    sec_gain_env[r_start:r_end] = np.linspace(sec_gain_env[r_start], sec_gain_env[s_idx0], r_end - r_start)
                    sec_gain_env[r_end:s_idx0] = sec_gain_env[s_idx0]
            elif s_idx0 > 0 and ramp_n > 4:
                prev_g = sec_gain_env[s_idx0 - 1]
                sec_gain_env[s_idx0:s_idx0 + ramp_n] = np.linspace(prev_g, sec_gain_env[s_idx0 + ramp_n - 1], ramp_n)

        if "outro" in lname and s_idx1 > s_idx0:
            # Un-muffled club DJ mix-out (gentle high-frequency cooling 14 kHz -> 5.2 kHz ONLY on final 4 bars — ZERO underwater fade!)
            half_o = int(round((cur_bar + max(4, n_bars // 2)) * bar_dur * SR))
            taper_o = int(round((cur_bar + max(10, n_bars - 4)) * bar_dur * SR))
            outro_lpf_range = (taper_o, s_idx1, 14000.0, 5200.0, 0.72)
            outro_rumble_hpf_range = (half_o, s_idx1)

        if ("drop" in lname or "layer_04" in lname) and s_idx0 > int(beat_dur * SR):
            pre_drop_breath_indices.append(s_idx0)
            if is_short_seq and "layer_04" in lname:
                # Crisp forged-anvil pre-drop tick ~200ms before 0:06.96 downbeat so build never feels stalled!
                tick_idx = max(0, s_idx0 - int(round(0.20 * SR)))
                _add_mono(fx_bus, anvil_pool[0][:, 0], tick_idx, amp=0.38, pan=0.15)
                _add_stereo(reverb_send, anvil_pool[0] * 0.65, tick_idx, amp=0.45)
            elif not is_short_seq:
                # Signature pre-drop reverse-anvil + distorted metallic tension swell inside 2-beat vacuum before Drop 1 & Drop 2!
                rev_n = min(s_idx0, int(round(beat_dur * 1.45 * SR)))
                if rev_n > 256:
                    r_anv = anvil_pool[0][:min(rev_n, len(anvil_pool[0]))].copy()
                    if len(r_anv) < rev_n:
                        r_anv = np.pad(r_anv, ((0, rev_n - len(r_anv)), (0, 0)))
                    r_anv = r_anv[::-1] * np.power(np.linspace(0.0, 1.0, rev_n), 2.3)[:, None]
                    t_sc = np.arange(rev_n, dtype=np.float64) / SR
                    sc_p = np.linspace(0.0, 1.0, rev_n)
                    # Rising F-Phrygian resonant metallic sweep peaking 25ms before Drop downbeat!
                    sc_freq = (root_f1_hz * 4.0) * (1.0 + 1.5 * np.power(sc_p, 1.8))
                    sc_sig = soft_clip(np.sin(np.cumsum(2.0 * np.pi * sc_freq / SR)), drive=2.6, sr=SR, oversample=2)
                    sc_sig = butter_filter(sc_sig, [420.0, 3600.0], "band", order=2, sr=SR) * np.power(sc_p, 2.2) * 0.24
                    pre_st = r_anv * 0.48 + np.column_stack([sc_sig, sc_sig])
                    t_end_cut = min(int(0.012 * SR), rev_n // 8)
                    pre_st[-t_end_cut:] *= (0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, t_end_cut))))[:, None]
                    pre_pos = max(0, s_idx0 - rev_n - int(0.025 * SR))
                    _add_stereo(fx_bus, pre_st, pre_pos, amp=0.68 if is_drop2_sec else 0.56)
                    _add_stereo(reverb_send, pre_st, pre_pos, amp=0.95 if is_drop2_sec else 0.78)

        if ("lead" in layers or "iron_chord" in layers) and "acid" in layers:
            lead_duck_acid[s_idx0:s_idx1] = 0.76

        if hpf_sweep and n_bars >= 2:
            if "build" in lname and not is_short_seq and mute_kick_last_bars >= 2:
                # Keep early build bars driving hard, then sweep HPF 55->360 Hz over the 4 bars leading into kickless tension!
                sw_end_bar = cur_bar + max(2, n_bars - mute_kick_last_bars)
                sw_start_bar = max(cur_bar, sw_end_bar - 4)
                sw_start = int(round(sw_start_bar * bar_dur * SR))
                sw_end = min(total_samples, int(round(sw_end_bar * bar_dur * SR)))
            else:
                sw_bars = min(n_bars, 4)
                sw_start = int(round((cur_bar + n_bars - sw_bars) * bar_dur * SR))
                sw_end = min(total_samples, int(round((cur_bar + n_bars) * bar_dur * SR)))
            hpf_sweep_ranges.append((sw_start, sw_end))
        elif ("drop_01" in lname or (is_short_seq and "layer_02" in lname)) and n_bars >= 1:
            # 1-beat smooth HPF exit sweep on final beat of DROP_01 -> BREAKDOWN and Short L02 -> L03 (ZERO dry cut!)
            sw_end = min(total_samples, s_idx1)
            sw_start = max(s_idx0, sw_end - int(round(beat_dur * SR)))
            hpf_sweep_ranges.append((sw_start, sw_end))

        if kick_fakeout_bar is not None:
            fk0 = int(round((cur_bar + int(kick_fakeout_bar)) * bar_dur * SR))
            fk1 = min(total_samples, int(round((cur_bar + int(kick_fakeout_bar) + 1) * bar_dur * SR)))
            if fk1 > fk0:
                fakeout_sample_mask[fk0:fk1] = 1.0
                # Smooth 10ms gate zeroing bass_bus + rumble_bus during Bar 16 fakeout (SUB meter -> 0%!)
                rmp = min(int(0.010 * SR), (fk1 - fk0) // 4)
                fakeout_gate[fk0:fk1] = 0.0
                if rmp > 4:
                    fakeout_gate[max(0, fk0 - rmp):fk0] = np.linspace(1.0, 0.0, fk0 - max(0, fk0 - rmp))
                    fakeout_gate[fk1:min(total_samples, fk1 + rmp)] = np.linspace(0.0, 1.0, min(total_samples, fk1 + rmp) - fk1)
        # Hard-gate rumble + sub on Drop 1 Bar 15 (full 4-beat anvil reset) AND Bars 7 & 23 (beats 3-4) so every 8/16-bar reset cuts cleanly!
        if ("drop" in lname) and (not is_short_seq) and (n_bars >= 32):
            reset_windows = [
                (int(round((cur_bar + 7.5) * bar_dur * SR)), min(total_samples, int(round((cur_bar + 8.0) * bar_dur * SR)))),
                (int(round((cur_bar + 23.5) * bar_dur * SR)), min(total_samples, int(round((cur_bar + 24.0) * bar_dur * SR)))),
            ]
            if "drop_01" in lname:
                reset_windows.append((int(round((cur_bar + 15) * bar_dur * SR)), min(total_samples, int(round((cur_bar + 16) * bar_dur * SR)))))
            for rw0, rw1 in reset_windows:
                if rw1 > rw0 + 32:
                    rmp_r = min(int(0.010 * SR), (rw1 - rw0) // 4)
                    fakeout_gate[rw0:rw1] = 0.0
                    if rmp_r > 4:
                        fakeout_gate[max(0, rw0 - rmp_r):rw0] = np.minimum(fakeout_gate[max(0, rw0 - rmp_r):rw0], np.linspace(1.0, 0.0, rw0 - max(0, rw0 - rmp_r)))
                        fakeout_gate[rw1:min(total_samples, rw1 + rmp_r)] = np.minimum(fakeout_gate[rw1:min(total_samples, rw1 + rmp_r)], np.linspace(0.0, 1.0, min(total_samples, rw1 + rmp_r) - rw1))

        # Ground-truth effective layers per sub-phase (DROP_01 Phase A = core+stab, Phase B = anvil+iron_chord cleanly replacing stab!)
        if "drop_01" in lname:
            layers_phase_a = sorted(layers - {"anvil", "iron_chord"})
            layers_phase_b = sorted(layers - {"stab"})
        elif "outro" in lname:
            layers_phase_a = sorted(layers | {"fdn_tail"})
            layers_phase_b = sorted((layers - {"acid", "ride", "perc"}) | {"fdn_tail"})
        elif "build" in lname and not is_short_seq and mute_kick_last_bars >= 4:
            # Phase A (bars 1-4): HPF-swept kick+sub; Phase B (bars 5-8): 100% truthful kickless build (matches 0% KICK meter & audio!)
            layers_phase_a = sorted(layers)
            layers_phase_b = sorted((layers - {"kick", "rumble", "bass"}) | ({"fill"} if (industrial_fill or snare_roll) else set()))
        else:
            layers_phase_a = sorted(layers)
            if is_short_seq and (industrial_fill or snare_roll) and "layer_03" in lname:
                layers_phase_a = sorted(layers | {"fill"})
            # Only tag "fill" in ACID_BUILD Phase B if kickless climb happens there (otherwise tom enters in dedicated kcut_layers at 35.2s!)
            defer_build_fill = ("build" in lname) and (not is_short_seq) and (0 < mute_kick_last_bars < 4)
            layers_phase_b = sorted(layers | ({"fill"} if ((industrial_fill or snare_roll) and not defer_build_fill) else set()))

        ev_q_logged = q_outro if "outro" in lname else res_q
        # Exact mathematical split-bar cutoff so Phase A (c0, c_split) & Phase B (c_split, c1) NEVER contradict zdf_fc!
        # Split 8+ bar INIT_KICK_SUB & OUTRO_FADE cleanly at midpoint so HUD code evolves live!
        long_mid_split = (not is_short_seq) and n_bars >= 8 and ("init" in lname or "outro" in lname)
        has_split = (
            (n_bars >= 8 and ("drop" in lname or "break" in lname or ("build" in lname and (industrial_fill or snare_roll))))
            or long_mid_split
            or (is_short_seq and short_turnaround_bar is not None and n_bars >= 4)
        )
        if n_bars >= 8 and ("drop" in lname or "break" in lname or ("build" in lname and (industrial_fill or snare_roll))):
            split_bar = fill_start_local if ("break" in lname or "build" in lname) else (int(kick_fakeout_bar) if kick_fakeout_bar is not None else n_bars // 2)
        elif long_mid_split:
            split_bar = (8 if "acid" not in layers else 4) if "outro" in lname else (n_bars // 2)
        elif is_short_seq and short_turnaround_bar is not None and n_bars >= 4:
            split_bar = int(short_turnaround_bar)
        else:
            split_bar = n_bars
        split_frac = float(np.clip(split_bar / max(1.0, float(n_bars)), 0.1, 1.0))
        c_split = int(round(cut_start * ((cut_end / max(60.0, cut_start)) ** split_frac)))

        c_a_end = c_split if has_split else int(cut_end)
        if (("drop_01" in lname or kick_fakeout_bar is not None) and n_bars >= 32 and not is_short_seq):
            c_a_end = int(round(cut_start * ((cut_end / max(60.0, cut_start)) ** (8.0 / float(n_bars)))))
        code_lines = generate_canonical_code_block(
            sec, cfg, layers_phase_a, is_short=is_short_seq, sub_phase="A",
            split_cut=c_split, c_start_override=int(cut_start), c_end_override=c_a_end,
        )

        sections_meta.append({
            "name": sec_name,
            "chapter_label": sec.get("chapter_label"),
            "start_bar": cur_bar,
            "bars": n_bars,
            "start_sec": round(start_sec, 3),
            "end_sec": round(end_sec, 3),
            # Reflect full active section palette (incl. Drop 1 Part B anvil+iron_chord & Build/Breakdown fill!) cleanly in analysis metadata!
            "layers": sorted(layers | ({"fill"} if (industrial_fill or snare_roll) else set())) if ("drop_01" in lname or "build" in lname or "break" in lname) else layers_phase_a,
            "energy": energy,
            "kick_fakeout_bar": kick_fakeout_bar,
        })
        _has_filt_a = any(k in layers_phase_a for k in ("acid", "stab"))
        code_events.append({
            "time_sec": round(start_sec, 3),
            "section": sec_name,
            "layers": layers_phase_a,
            "code_line": code_lines[0],
            "code_block": code_lines,
            "cutoff_start": int(cut_start) if _has_filt_a else None,
            "cutoff_hz": c_a_end if _has_filt_a else None,
            "q": ev_q_logged if _has_filt_a else None,
        })

        if (n_bars >= 8 and ("drop" in lname or "break" in lname or ("build" in lname and (industrial_fill or snare_roll)))) or long_mid_split:
            mid_sec = round(start_sec + split_bar * bar_dur, 3)
            if kick_fakeout_bar is not None:
                # Subdivide 32-bar Drop 2 into 8-bar live-updating code blocks (Bars 1-8, 9-15, Bar 16 Fakeout, Bars 17-24, 25-32!)
                if n_bars >= 32 and not is_short_seq:
                    b8_sec = round(start_sec + 8 * bar_dur, 3)
                    c_b8 = c_a_end
                    cl_a2 = generate_canonical_code_block(
                        sec, cfg, layers_phase_a, is_short=False, sub_phase="A2",
                        split_cut=c_b8, c_start_override=c_b8, c_end_override=c_split,
                    )
                    code_events.append({
                        "time_sec": b8_sec, "section": sec_name, "layers": layers_phase_a,
                        "code_line": cl_a2[0], "code_block": cl_a2,
                        "cutoff_start": c_b8, "cutoff_hz": c_split, "q": ev_q_logged,
                    })
                fakeout_layers = sorted((layers - {"kick", "rumble", "bass", "acid", "ride"}) | {"tom_fill"})
                code_lines_b = generate_canonical_code_block(
                    sec, cfg, fakeout_layers, is_short=is_short_seq, sub_phase="B",
                    split_cut=c_split, c_start_override=c_split, c_end_override=c_split,
                )
                code_events.append({
                    "time_sec": mid_sec,
                    "section": sec_name,
                    "layers": fakeout_layers,
                    "code_line": code_lines_b[0],
                    "code_block": code_lines_b,
                    "cutoff_start": c_split,
                    "cutoff_hz": c_split,
                    "q": ev_q_logged,
                })
                reenter_sec = round(start_sec + (split_bar + 1) * bar_dur, 3)
                c_reenter = int(round(cut_start * ((cut_end / max(60.0, cut_start)) ** min(1.0, (split_bar + 1) / float(n_bars)))))
                c_b24 = int(round(cut_start * ((cut_end / max(60.0, cut_start)) ** (24.0 / float(n_bars)))))
                c_c_end = c_b24 if (n_bars >= 32 and not is_short_seq) else int(cut_end)
                code_lines_c = generate_canonical_code_block(
                    sec, cfg, layers_phase_b, is_short=is_short_seq, sub_phase="C",
                    split_cut=c_reenter, c_start_override=c_reenter, c_end_override=c_c_end,
                )
                code_events.append({
                    "time_sec": reenter_sec,
                    "section": sec_name,
                    "layers": layers_phase_b,
                    "code_line": code_lines_c[0],
                    "code_block": code_lines_c,
                    "cutoff_start": c_reenter,
                    "cutoff_hz": c_c_end,
                    "q": ev_q_logged,
                })
                if n_bars >= 32 and not is_short_seq:
                    b24_sec = round(start_sec + 24 * bar_dur, 3)
                    cl_c2 = generate_canonical_code_block(
                        sec, cfg, layers_phase_b, is_short=False, sub_phase="C2",
                        split_cut=c_b24, c_start_override=c_b24, c_end_override=int(cut_end),
                    )
                    code_events.append({
                        "time_sec": b24_sec, "section": sec_name, "layers": layers_phase_b,
                        "code_line": cl_c2[0], "code_block": cl_c2,
                        "cutoff_start": c_b24, "cutoff_hz": int(cut_end), "q": ev_q_logged,
                    })
            else:
                if "drop_01" in lname and n_bars >= 32 and not is_short_seq:
                    # Subdivide 32-bar Drop 1 into 8-bar live-updating code blocks + exact Bar-15 (62.4s) 4-beat kick-cut anvil reset!
                    b8_sec = round(start_sec + 8 * bar_dur, 3)
                    c_b8 = c_a_end
                    cl_a2 = generate_canonical_code_block(
                        sec, cfg, layers_phase_a, is_short=False, sub_phase="A2",
                        split_cut=c_b8, c_start_override=c_b8, c_end_override=c_split,
                    )
                    code_events.append({
                        "time_sec": b8_sec, "section": sec_name, "layers": layers_phase_a,
                        "code_line": cl_a2[0], "code_block": cl_a2,
                        "cutoff_start": c_b8, "cutoff_hz": c_split, "q": ev_q_logged,
                    })
                    b15_sec = round(start_sec + 15 * bar_dur, 3)
                    d1_reset_layers = sorted((layers - {"kick", "rumble", "bass", "acid", "ride", "stab", "iron_chord"}) | {"anvil", "tom_fill"})
                    cl_d1_rst = [
                        "k_c = mute_bar(kick, bar_cut)",
                        "d_f = k_c + hats + clap + perc + modal_tom(at_bar=bar_cut)",
                        "mix = d_f + anvil_stutter(2, 16, at_bar=bar_cut) + fdn_tail",
                    ]
                    code_events.append({
                        "time_sec": b15_sec, "section": sec_name, "layers": d1_reset_layers,
                        "code_line": cl_d1_rst[0], "code_block": cl_d1_rst,
                        "cutoff_start": None, "cutoff_hz": None, "q": None,
                    })
                c_b24 = int(round(cut_start * ((cut_end / max(60.0, cut_start)) ** 0.75)))
                c_b_end = c_b24 if ("drop_01" in lname and n_bars >= 32 and not is_short_seq) else int(cut_end)
                # For ACID_BUILD with 2-bar kickless anvil climb, end Phase B at bar (n_bars - mute_kick_last_bars) and emit dedicated kickless event!
                has_build_kcut_ev = ("build" in lname) and (not is_short_seq) and (0 < mute_kick_last_bars < (n_bars - split_bar))
                c_kcut = int(round(cut_start * ((cut_end / max(60.0, cut_start)) ** ((n_bars - mute_kick_last_bars) / max(1.0, float(n_bars)))))) if has_build_kcut_ev else c_b_end
                code_lines_b = generate_canonical_code_block(
                    sec, cfg, layers_phase_b, is_short=is_short_seq, sub_phase="B",
                    split_cut=c_split, c_start_override=c_split, c_end_override=c_kcut if has_build_kcut_ev else c_b_end,
                )
                _has_filt_b = any(k in layers_phase_b for k in ("acid", "stab"))
                code_events.append({
                    "time_sec": mid_sec,
                    "section": sec_name,
                    "layers": layers_phase_b,
                    "code_line": code_lines_b[0],
                    "code_block": code_lines_b,
                    "cutoff_start": c_split if _has_filt_b else None,
                    "cutoff_hz": (c_kcut if has_build_kcut_ev else c_b_end) if _has_filt_b else None,
                    "q": ev_q_logged if _has_filt_b else None,
                })
                if has_build_kcut_ev:
                    kcut_sec = round(start_sec + (n_bars - mute_kick_last_bars) * bar_dur, 3)
                    kcut_layers = sorted((layers - {"kick", "rumble", "bass"}) | {"anvil", "fill"})
                    cl_kcut = generate_canonical_code_block(
                        sec, cfg, kcut_layers, is_short=False, sub_phase="B",
                        split_cut=c_kcut, c_start_override=c_kcut, c_end_override=int(cut_end),
                    )
                    code_events.append({
                        "time_sec": kcut_sec, "section": sec_name, "layers": kcut_layers,
                        "code_line": cl_kcut[0], "code_block": cl_kcut,
                        "cutoff_start": c_kcut, "cutoff_hz": int(cut_end), "q": ev_q_logged,
                    })
                if "drop_01" in lname and n_bars >= 32 and not is_short_seq:
                    b24_sec = round(start_sec + 24 * bar_dur, 3)
                    cl_b2 = generate_canonical_code_block(
                        sec, cfg, layers_phase_b, is_short=False, sub_phase="B2",
                        split_cut=c_b24, c_start_override=c_b24, c_end_override=int(cut_end),
                    )
                    code_events.append({
                        "time_sec": b24_sec, "section": sec_name, "layers": layers_phase_b,
                        "code_line": cl_b2[0], "code_block": cl_b2,
                        "cutoff_start": c_b24, "cutoff_hz": int(cut_end), "q": ev_q_logged,
                    })
                if "outro" in lname and n_bars >= 16 and not is_short_seq:
                    # Clean DJ strip-down: Bar 13 strips hats -> monotonic HPF (95 -> 135 Hz) rumble + fdn_outro -> Bar 16 beat-1 fade!
                    b12_sec = round(start_sec + 12 * bar_dur, 3)
                    cl_o3 = [
                        "sub_out = hpf_strip(duck(rumble, kick), fc_hz=135)",
                        "mix = kick + sub_out + fdn_outro",
                    ]
                    code_events.append({
                        "time_sec": b12_sec, "section": sec_name, "layers": ["fdn_tail", "kick", "rumble"],
                        "code_line": cl_o3[0], "code_block": cl_o3,
                        "cutoff_start": None, "cutoff_hz": None, "q": None,
                    })
                    b15_sec = round(start_sec + 15 * bar_dur, 3)
                    cl_o4 = [
                        "mix = (kick + fdn_outro) * fade_out",
                    ]
                    code_events.append({
                        "time_sec": b15_sec, "section": sec_name, "layers": ["fdn_tail", "kick"],
                        "code_line": cl_o4[0], "code_block": cl_o4,
                        "cutoff_start": None, "cutoff_hz": None, "q": None,
                    })
        elif is_short_seq and short_turnaround_bar is not None and n_bars >= 4:
            ta_sec = round(start_sec + int(short_turnaround_bar) * bar_dur, 3)
            code_lines_b = generate_canonical_code_block(
                sec, cfg, layers_phase_b, is_short=True, sub_phase="B",
                split_cut=c_split, c_start_override=c_split, c_end_override=int(cut_end),
            )
            code_events.append({
                "time_sec": ta_sec,
                "section": sec_name,
                "layers": layers_phase_b,
                "code_line": code_lines_b[0],
                "code_block": code_lines_b,
                "cutoff_start": c_split,
                "cutoff_hz": int(cut_end),
                "q": ev_q_logged,
            })

        if crash_in:
            _add_stereo(fx_bus, _fade_in_5ms(crash_hit, 2.0), s_idx0, amp=0.68 * energy)
            _add_stereo(reverb_send, _fade_in_5ms(crash_hit, 2.0), s_idx0, amp=0.88 * energy)
            # Visceral warehouse downbeat detonation: 105->36 Hz sub-drop boom + metallic crash + distorted 260ms noise blast!
            if "drop" in lname or "layer_04" in lname:
                imp_n = int(0.56 * SR)
                ti = np.arange(imp_n, dtype=np.float64) / SR
                imp_f = 105.0 * np.exp(-ti / 0.085) + max(35.0, root_f1_hz * 0.86)
                imp_s = np.tanh(np.sin(np.cumsum(2.0 * np.pi * imp_f / SR)) * 1.65) * np.exp(-ti / 0.25) * 0.78
                _add_mono(kick_bus, imp_s, s_idx0, amp=1.02 if "drop_01" in lname else 0.92, pan=0.0)
                _add_mono(fx_bus, _fade_in_5ms(anvil_pool[0][:, 0], 1.5), s_idx0, amp=0.68, pan=0.0)
                # Distorted warehouse white-noise impact blast (260ms decay, bandpass 340-4800 Hz -> unmistakable floor slam!)
                nb_n = int(0.38 * SR)
                t_nb = np.arange(nb_n, dtype=np.float64) / SR
                nb_st = _correlated_stereo_noise(nb_n, rng, width=0.58)
                nb_st = butter_filter(nb_st, [340.0, 4800.0], "band", order=2, sr=SR)
                nb_st = np.tanh(nb_st * 2.6) * ((1.0 - np.exp(-t_nb / 0.002)) * np.exp(-t_nb / 0.115))[:, None]
                _add_stereo(fx_bus, nb_st, s_idx0, amp=0.54 * energy)
                _add_stereo(reverb_send, nb_st, s_idx0, amp=1.15 * energy)
                # Bold industrial signal-horn impact stab on Beat 1 of Drop 1 & Drop 2!
                if not is_short_seq:
                    horn_imp = _synth_iron_hoover_hit(0, int(step_dur * 3.5 * SR), cur_cut=2150.0, oct_mult=1.0 if "drop_02" in lname else 0.5, tritone=False, down_settle=True)
                    horn_imp = butter_filter(horn_imp, [200.0, 4600.0], "band", order=2, sr=SR)
                    _add_stereo(lead_bus, horn_imp, s_idx0, amp=0.64 if "drop_01" in lname else 0.48)
                    _add_stereo(reverb_send, horn_imp, s_idx0, amp=1.08)

        # Chord-Following Continuous Pad Synthesis (smooth 4-bar chord crossfades across chord_prog!)
        if "pad" in layers and s_idx1 > s_idx0:
            p_len = s_idx1 - s_idx0
            if vacuum_last_beats > 0:
                p_len = max(int(0.25 * SR), p_len - int(vacuum_last_beats * beat_dur * SR))
            pad_sec = np.zeros((p_len, 2), dtype=np.float64)
            seg_bars = 4 if n_bars >= 8 else n_bars
            n_segs = max(1, (n_bars + seg_bars - 1) // seg_bars)
            seg_len = int(round(seg_bars * bar_dur * SR))
            xf_seg = min(int(0.35 * SR), seg_len // 4)
            for si_p in range(n_segs):
                p0 = si_p * seg_len
                if p0 >= p_len:
                    break
                p1 = min(p_len, p0 + seg_len + xf_seg)
                ln_s = p1 - p0
                deg_p = chord_prog[si_p % len(chord_prog)]
                ch_st = _synth_diatonic_chord(deg_p, (0, 2, 4, 6), ln_s, detune_cents=28.0, octave_mult=0.5)
                w = np.ones(ln_s, dtype=np.float64)
                if si_p > 0 and xf_seg > 8:
                    w[:xf_seg] = np.linspace(0.0, 1.0, xf_seg)
                if p1 < p_len and xf_seg > 8:
                    w[-xf_seg:] = np.linspace(1.0, 0.0, xf_seg)
                pad_sec[p0:p1] += ch_st * w[:, None]

            fc_pad = np.geomspace(max(360.0, cut_start * 1.4), min(7800.0, cut_end * 2.2), p_len)
            pad_sec[:, 0] = resonant_lpf_curve(pad_sec[:, 0], fc_pad, q_curve=1.4, sr=SR)
            pad_sec[:, 1] = resonant_lpf_curve(pad_sec[:, 1], fc_pad, q_curve=1.4, sr=SR)
            pad_hp = 265.0 if "layer_03" in lname else 240.0
            pad_sec = butter_filter(pad_sec, pad_hp, "high", order=4, sr=SR)
            if "layer_03" in lname:
                pad_sec = peaking_eq(pad_sec, 195.0, -5.0, q=1.1, sr=SR)
            else:
                pad_sec = peaking_eq(pad_sec, 492.0, -3.2, q=3.2, sr=SR)
            # Phase-safe stereo spread (width=0.26 -> corr >= +0.55, ZERO mono phase cancellation!)
            pad_sec = allpass_decorrelate_stereo(pad_sec, width=0.26, sr=SR)
            xf_p = min(int(0.18 * SR), p_len // 5)
            pad_sec[:xf_p] *= np.linspace(0.0, 1.0, xf_p)[:, None]
            pad_sec[-xf_p:] *= np.linspace(1.0, 0.0, xf_p)[:, None]
            _add_stereo(pad_bus, pad_sec, s_idx0, amp=0.46 * energy)
            _add_stereo(reverb_send, pad_sec, s_idx0, amp=0.34 * energy)

        # Warm dark key-tuned evolving sub-drone (trimmed -3.5 dB -> clean 41 Hz headroom!) + 4-9 kHz warehouse air shimmer in Breakdown!
        if ("break" in lname or "drone" in layers) and s_idx1 > s_idx0:
            br_len = s_idx1 - s_idx0
            t_br = np.arange(br_len, dtype=np.float64) / SR
            dr_env = 0.78 + 0.45 * np.linspace(0.0, 1.0, br_len)
            # Slow organic detune LFO (0.12 Hz) + 1.5x fifth harmonic so early breakdown breathes alive!
            ph_det = np.cumsum(2.0 * np.pi * (root_f1_hz * (1.0 + 0.0045 * np.sin(2.0 * np.pi * 0.12 * t_br))) / SR)
            dr = (
                np.sin(2.0 * np.pi * root_f1_hz * t_br) * 0.50
                + np.sin(ph_det * 1.498) * 0.28
                + np.sin(ph_det * 2.0) * 0.24
            ) * 0.17 * dr_env
            xf_d = min(int(0.30 * SR), len(dr) // 4)
            dr[:xf_d] *= np.linspace(0.0, 1.0, xf_d)
            dr[-xf_d:] *= np.linspace(1.0, 0.0, xf_d)
            if vacuum_last_beats > 0:
                vac_n = min(len(dr), int(vacuum_last_beats * beat_dur * SR))
                dr[-vac_n:] = 0.0
            # High-pass automate breakdown sub-drone 42->105 Hz over bars 9-16 -> full low-end ear reset before Drop 2!
            half_br = br_len // 2
            if br_len - half_br > 256:
                dr_tail_st = sweeping_hpf(np.column_stack([dr[half_br:], dr[half_br:]]), 42.0, 108.0, sr=SR)
                dr[half_br:] = dr_tail_st[:, 0] * np.linspace(1.0, 0.35, br_len - half_br)
            bass_bus[s_idx0:s_idx1, 0] += dr
            bass_bus[s_idx0:s_idx1, 1] += dr
            # Rhythmic tempo-synced 1/8th gated dark pad pulse + slow 0.22 Hz resonant formant sweep so Breakdown Bars 0-8 build dread!
            air_n = _correlated_stereo_noise(br_len, rng, width=0.52)
            air_bp = butter_filter(air_n, [3800.0, 11500.0], "band", order=2, sr=SR) * (0.015 * dr_env[:, None])
            fc_br_lfo = 320.0 + 1480.0 * (0.5 - 0.5 * np.cos(2.0 * np.pi * 0.22 * t_br))
            fm_raw = polyblep_saw(root_f1_hz * 2.0, br_len, sr=SR, phase0=0.2) * 0.28 + air_n[:, 0] * 0.28
            fm_l = resonant_lpf_curve(fm_raw, fc_br_lfo, q_curve=3.8, sr=SR)
            fm_r = resonant_lpf_curve(fm_raw, fc_br_lfo * 1.07, q_curve=3.8, sr=SR)
            # Subtle 1/8th-note rhythmic pulse gate so first 16s of Breakdown feel hypnotic & kinetic (NEVER static!)
            br_gate = 0.55 + 0.45 * np.power(0.5 + 0.5 * np.sin(2.0 * np.pi * (2.0 / beat_dur) * t_br), 1.6)
            fm_st = butter_filter(np.column_stack([fm_l, fm_r]), [280.0, 3400.0], "band", order=2, sr=SR) * (0.095 * dr_env * br_gate)[:, None]
            air_bp[:xf_d] *= np.linspace(0.0, 1.0, xf_d)[:, None]
            air_bp[-xf_d:] *= np.linspace(1.0, 0.0, xf_d)[:, None]
            fm_st[:xf_d] *= np.linspace(0.0, 1.0, xf_d)[:, None]
            fm_st[-xf_d:] *= np.linspace(1.0, 0.0, xf_d)[:, None]
            pad_bus[s_idx0:s_idx1] += air_bp + fm_st
            reverb_send[s_idx0:s_idx1] += fm_st * 0.78
            # Smooth 4-beat stereo sub-impact boom + high-passed noise downlifter bridging DROP_01 -> BREAKDOWN cleanly!
            dl_n = min(br_len, int(4.0 * beat_dur * SR))
            if dl_n > 256:
                t_dl = np.arange(dl_n, dtype=np.float64) / SR
                dl_prog = np.linspace(0.0, 1.0, dl_n)
                dl_n_st = _correlated_stereo_noise(dl_n, rng, width=0.52)
                dl_l = resonant_lpf_env(dl_n_st[:, 0], 6800.0, 6800.0, 320.0, dl_n / SR, q=1.8, sr=SR)
                dl_r = resonant_lpf_env(dl_n_st[:, 1], 6600.0, 6600.0, 340.0, dl_n / SR, q=1.8, sr=SR)
                dl_env = np.exp(-t_dl / (1.15 * beat_dur)) * (1.0 - np.exp(-t_dl / 0.015))
                dl_sig = butter_filter(np.column_stack([dl_l, dl_r]), 280.0, "high", order=2, sr=SR) * (0.24 * dl_env[:, None])
                fx_bus[s_idx0:s_idx0 + dl_n] += dl_sig
                reverb_send[s_idx0:s_idx0 + dl_n] += dl_sig * 0.72
                bm_n = min(dl_n, int(0.85 * SR))
                t_bm = np.arange(bm_n, dtype=np.float64) / SR
                bm_f = 112.0 * np.exp(-t_bm / 0.12) + root_f1_hz
                bm_s = np.sin(np.cumsum(2.0 * np.pi * bm_f / SR)) * np.exp(-t_bm / 0.34) * (1.0 - np.exp(-t_bm / 0.004)) * 0.42
                _add_mono(fx_bus, bm_s, s_idx0, amp=0.58, pan=0.0)

        if ("build" in lname) and (not is_short_seq) and s_idx0 > int(beat_dur * SR):
            # Smooth 1-beat wet reverse-crash & reverb bridge across INIT -> ACID_BUILD (ZERO dry gated seam!)
            b_rev_n = min(s_idx0, int(beat_dur * 0.95 * SR))
            if b_rev_n > 256:
                b_rc = crash_hit[:b_rev_n][::-1].copy() * np.power(np.linspace(0.0, 1.0, b_rev_n), 2.0)[:, None]
                b_rc = butter_filter(_fade_in_5ms(b_rc, 5.0), 420.0, "high", order=2, sr=SR)
                _add_stereo(fx_bus, b_rc, s_idx0 - b_rev_n, amp=0.42)
                _add_stereo(reverb_send, b_rc, s_idx0 - b_rev_n, amp=0.88)
                _add_stereo(delay_send, _fade_in_5ms(crash_hit * 0.36, 4.0), s_idx0, amp=0.52)

        if "break" in lname or "outro" in lname or "layer_03" in lname:
            # Rich stereo crash + dotted-8th delay bridge across 4-12 kHz (5ms attack ramp -> ZERO step click!)
            cr_r = _fade_in_5ms(crash_hit)
            _add_stereo(fx_bus, cr_r * (0.85 if "outro" in lname else (0.36 if "layer_03" in lname else 0.58)), s_idx0, amp=0.68 if "outro" in lname else 0.52)
            _add_stereo(reverb_send, cr_r * (1.45 if "outro" in lname else (1.45 if "break" in lname else 1.05)), max(0, s_idx0 - (int(0.05 * SR) if "break" in lname else 0)), amp=1.18 if ("outro" in lname or "break" in lname) else 0.88)
            _add_stereo(delay_send, cr_r * 0.85, max(0, s_idx0 - (int(0.05 * SR) if "break" in lname else 0)), amp=0.80 if ("outro" in lname or "break" in lname) else 0.64)
            if "break" in lname and not is_short_seq:
                # Lush 1.8s reverb wash tail bridging 83.478s (DROP_01 -> BREAKDOWN) cleanly!
                br_wash = _synth_diatonic_chord(0, (0, 2, 4, 6), int(0.55 * SR), detune_cents=28.0, octave_mult=0.5)
                br_wash = butter_filter(br_wash, [360.0, 4200.0], "band", order=2, sr=SR) * np.exp(-np.arange(int(0.55 * SR)) / (0.22 * SR))[:, None]
                _add_stereo(reverb_send, _fade_in_5ms(br_wash, 8.0), max(0, s_idx0 - int(0.08 * SR)), amp=1.55)
                _add_stereo(delay_send, _fade_in_5ms(br_wash, 8.0), max(0, s_idx0 - int(0.08 * SR)), amp=1.10)
            if "outro" in lname:
                # Lush 2.8s cavernous hall reverb + dotted-8th ping-pong delay throw on final lead & iron_chord hits across 3:00.9 (ZERO hard-cut into Outro!)
                anv_r = _fade_in_5ms(anvil_pool[0])
                _add_stereo(fx_bus, anv_r * 0.44, s_idx0, amp=0.46)
                _add_stereo(reverb_send, anv_r * 1.45, s_idx0, amp=1.35)
                _add_stereo(delay_send, anv_r * 1.25, s_idx0, amp=1.20)
                hv_throw = _synth_iron_hoover_hit(0, int(step_dur * 7.0 * SR), cur_cut=2250.0, oct_mult=1.0, tritone=False, down_settle=True)
                hv_throw = butter_filter(hv_throw, [340.0, 4800.0], "band", order=2, sr=SR)
                ic_throw = _synth_diatonic_chord(0, (0, 3, 7, 10), int(0.65 * SR), detune_cents=26.0, octave_mult=0.5)
                ic_throw = butter_filter(ic_throw, [360.0, 4200.0], "band", order=2, sr=SR) * np.exp(-np.arange(int(0.65 * SR)) / (0.24 * SR))[:, None]
                _add_stereo(reverb_send, hv_throw, max(0, s_idx0 - int(0.08 * SR)), amp=2.10)
                _add_stereo(delay_send, hv_throw, max(0, s_idx0 - int(0.08 * SR)), amp=1.85)
                _add_stereo(reverb_send, _fade_in_5ms(ic_throw, 6.0), max(0, s_idx0 - int(0.05 * SR)), amp=1.75)
                _add_stereo(delay_send, _fade_in_5ms(ic_throw, 6.0), max(0, s_idx0 - int(0.05 * SR)), amp=1.45)
        if is_short_seq and "layer_01" in lname:
            # Lean scroll-stopper when hats are withheld for a steep L1->L2 additive jump (kick + rolling sub + 1 crisp ignition chirp!)
            anv_l1 = _fade_in_5ms(anvil_pool[0], 1.5)
            anv_l1_bp = butter_filter(anv_l1, [1100.0, 4400.0], "band", order=2, sr=SR)
            _add_stereo(fx_bus, anv_l1_bp * (0.92 if "hats" not in layers else 1.48), s_idx0, amp=0.95 if "hats" not in layers else 1.32)
            _add_stereo(reverb_send, anv_l1_bp * 1.15, s_idx0, amp=0.90 if "hats" not in layers else 1.10)
            ch_n = int(0.24 * SR)
            t_ch = np.arange(ch_n, dtype=np.float64) / SR
            ch_f = np.geomspace(root_f1_hz * 2.0, root_f1_hz * 4.0, ch_n)
            ch_saw = polyblep_morph(ch_f, ch_n, sr=SR, square_mix=0.28, pw=0.42)
            ch_fc = 460.0 + 2650.0 * np.exp(-t_ch / 0.080)
            ch_sig = resonant_lpf_curve(np.tanh(ch_saw * 1.85), ch_fc, q_curve=5.0, sr=SR)
            ch_sig = ch_sig * (1.0 - np.exp(-t_ch / 0.002)) * np.exp(-t_ch / 0.105)
            ch_st = allpass_decorrelate_stereo(np.column_stack([ch_sig, ch_sig]), width=0.42, sr=SR)
            _add_stereo(lead_bus, ch_st, s_idx0, amp=0.95 if "hats" not in layers else 1.34)
            _add_stereo(delay_send, ch_st, s_idx0, amp=0.95 if "hats" not in layers else 1.25)
            _add_stereo(reverb_send, ch_st, s_idx0, amp=0.88 if "hats" not in layers else 1.08)
            # Crisp phone-speaker-audible 1.8-4.4 kHz metallic 16th-note pulse + acid ping on Beat 1 & Beat 3 (freezes thumbs in <0.5s!)
            ig_n = int(0.065 * SR)
            t_ig = np.arange(ig_n, dtype=np.float64) / SR
            ig_sig = (np.sin(2.0 * np.pi * 2780.0 * t_ig) * 0.62 + np.sin(2.0 * np.pi * 4180.0 * t_ig) * 0.38) * np.exp(-t_ig / 0.016) * (1.0 - np.exp(-t_ig / 0.0012))
            _add_mono(fx_bus, ig_sig, s_idx0, amp=0.68, pan=0.0)
            _add_mono(reverb_send, ig_sig, s_idx0, amp=0.80, pan=0.0)
            b3_l1 = s_idx0 + int(round(2.0 * beat_dur * SR))
            _add_stereo(lead_bus, ch_st * 0.90, b3_l1, amp=1.05)
            _add_stereo(fx_bus, anv_l1_bp * 0.95, b3_l1, amp=0.95)
            for t_st in range(16):
                p_tk = s_idx0 + int(round(instrument_step_time_sec(t_st, step_dur, "hats", swing, humanize_ms, rng) * SR))
                if t_st % 4 == 0:
                    clk_p = butter_filter(perc_pool[t_st % len(perc_pool)], [2000.0, 5200.0], "band", order=2, sr=SR)
                    _add_mono(fx_bus, _fade_in_5ms(clk_p[:, 0], 1.5), p_tk, amp=0.82, pan=0.0)
                elif t_st % 2 == 1:
                    tk_m = butter_filter(perc_pool[t_st % len(perc_pool)], [1600.0, 5000.0], "band", order=2, sr=SR)
                    _add_mono(fx_bus, _fade_in_5ms(tk_m[:, 0], 1.5), p_tk, amp=0.46 if t_st in (3, 11, 15) else 0.24, pan=-0.35 if t_st % 4 == 1 else 0.35)
            # Crisp 1-beat reverse-clap/noise pickup sweeping straight into LAYER_02 (eliminates cold cut!)
            pu_n = min(s_idx1 - s_idx0, int(round(beat_dur * 0.90 * SR)))
            if pu_n > 256 and s_idx1 - pu_n >= s_idx0:
                pu_c = clap_pool[0][:min(pu_n, len(clap_pool[0]))].copy()
                if len(pu_c) < pu_n:
                    pu_c = np.pad(pu_c, ((0, pu_n - len(pu_c)), (0, 0)))
                pu_n_st = _correlated_stereo_noise(pu_n, rng, width=0.45)
                pu_st = (pu_c[::-1] * 0.65 + butter_filter(pu_n_st, [900.0, 5800.0], "band", order=2, sr=SR) * 0.35)
                pu_st *= np.power(np.linspace(0.0, 1.0, pu_n), 2.1)[:, None]
                _add_stereo(fx_bus, pu_st, s_idx1 - pu_n, amp=0.62)
                _add_stereo(reverb_send, pu_st, s_idx1 - pu_n, amp=0.78)
        if is_short_seq and "layer_03" in lname:
            # Wet 2.5s iron_chord reverb throw + reverse-crash bridging LAYER_02 -> LAYER_03_BUILD cleanly (5ms raised-cosine ramps -> ZERO step jump!)
            br_ch = _synth_diatonic_chord(1, (0, 2, 4, 6), int(0.45 * SR), detune_cents=24.0, octave_mult=0.5)
            br_ch = butter_filter(br_ch, [380.0, 3800.0], "band", order=2, sr=SR) * np.exp(-np.arange(int(0.45 * SR)) / (0.16 * SR))[:, None]
            br_ch = _fade_in_5ms(br_ch, 8.0)
            _add_stereo(reverb_send, br_ch, max(0, s_idx0 - int(0.18 * SR)), amp=1.35)
            _add_stereo(delay_send, br_ch, max(0, s_idx0 - int(0.18 * SR)), amp=1.05)
            rev_len = min(s_idx0, int(beat_dur * 0.95 * SR))
            if rev_len > 256:
                rev_src = crash_hit[:rev_len][::-1].copy()
                rev_src *= np.power(np.linspace(0.0, 1.0, rev_len), 2.1)[:, None]
                rev_src = butter_filter(rev_src, 420.0, "high", order=3, sr=SR)
                # Smooth 6ms tail-down at reverse-crash peak so it NEVER clicks into s_idx0!
                t_dn = min(int(0.006 * SR), rev_len // 8)
                rev_src[-t_dn:] *= (0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, t_dn))))[:, None]
                rev_src = _fade_in_5ms(rev_src, 6.0)
                _add_stereo(fx_bus, rev_src, s_idx0 - rev_len, amp=0.76)
                _add_stereo(reverb_send, rev_src, s_idx0 - rev_len, amp=1.15)
            wash_hit = _fade_in_5ms(butter_filter(crash_hit * 0.82, 420.0, "high", order=3, sr=SR), 8.0)
            _add_stereo(fx_bus, wash_hit, max(0, s_idx0 - int(0.04 * SR)), amp=0.68)
            _add_stereo(reverb_send, wash_hit * 1.65, max(0, s_idx0 - int(0.04 * SR)), amp=1.55)
            _add_stereo(delay_send, wash_hit * 1.25, max(0, s_idx0 - int(0.04 * SR)), amp=1.18)
        if is_short_seq and has_seamless_loop and "layer_04" in lname:
            # Subtle controlled 0.6-beat air sweep into 19.200s turnaround (NEVER blasts -9 dBFS into EOF!)
            ta_rev_n = int(beat_dur * 0.60 * SR)
            ta_pos = max(0, s_idx1 - ta_rev_n)
            if ta_rev_n > 256 and ta_pos + ta_rev_n <= total_samples:
                rc = crash_hit[:ta_rev_n][::-1].copy()
                rc *= np.power(np.linspace(0.0, 1.0, ta_rev_n), 2.4)[:, None]
                rc = butter_filter(rc, [600.0, 7500.0], "band", order=2, sr=SR)
                _add_stereo(fx_bus, rc, ta_pos, amp=0.28)
                _add_stereo(reverb_send, rc, ta_pos, amp=0.38)

        # Tempo-Gated Resonant Bandpass Sweep (wide stereo tension riser!)
        if riser and n_bars >= 1:
            r_bars = min(n_bars, fill_bars if industrial_fill else 4)
            r_start = int(round((cur_bar + n_bars - r_bars) * bar_dur * SR))
            r_dur = r_bars * bar_dur - (vacuum_last_beats * beat_dur)
            r_len = max(int(0.4 * SR), int(r_dur * SR))
            if r_start + r_len <= total_samples:
                t_r = np.arange(r_len, dtype=np.float64) / SR
                prog = np.linspace(0.0, 1.0, r_len)
                st_noise = _correlated_stereo_noise(r_len, rng, width=0.55)
                nl = resonant_lpf_env(st_noise[:, 0], 280.0, 4600.0, 4600.0, r_len / SR, q=3.0, sr=SR)
                nr = resonant_lpf_env(st_noise[:, 1], 295.0, 4700.0, 4700.0, r_len / SR, q=3.0, sr=SR)
                gate = 0.42 + 0.58 * (0.5 + 0.5 * np.sin(2.0 * np.pi * (1.0 / (step_dur * 2.0)) * t_r))
                ramp = np.power(prog, 1.85) * 0.19 * gate
                riser_sig = butter_filter(np.column_stack([nl, nr]), [320.0, 5600.0], "band", order=3, sr=SR) * ramp[:, None]
                fx_bus[r_start:r_start + r_len] += riser_sig
                reverb_send[r_start:r_start + r_len] += riser_sig * 0.58

        for local_bar in range(n_bars):
            bar = cur_bar + local_bar
            deg = chord_prog[bar % len(chord_prog)]
            root_hz = bass_scale[deg % len(bass_scale)]
            # 8-bar & 16-bar structural turnarounds (Bar 7, Bar 15, Bar 23 -> Bar 9/41/96 HUD frames stay FULL 4/4 slamming drop bars!)
            is_bar8_breath = ("drop" in lname) and (n_bars >= 32) and (local_bar == 7)
            is_bar24_breath = ("drop" in lname) and (n_bars >= 32) and (local_bar == 23)
            # 4-bar + 8-bar organic hardware groove velocity wave (0.64 -> 1.06 breathing across 32-bar drops!)
            bar_dyn = 0.64 + 0.42 * (0.5 - 0.5 * np.cos(2.0 * np.pi * (local_bar % 4) / 4.0))

            for step in range(16):
                g_step = bar * 16 + step
                in_vac = (vacuum_last_beats > 0 and local_bar == n_bars - 1 and step >= (16 - vacuum_last_beats * 4))
                if in_vac:
                    continue

                sec_frac = ((local_bar * 16) + step) / max(1.0, n_bars * 16.0)
                cur_cut = cut_start * ((cut_end / max(60.0, cut_start)) ** sec_frac)

                is_fakeout_bar = (kick_fakeout_bar is not None and local_bar == int(kick_fakeout_bar))
                is_short_ta = (short_turnaround_bar is not None and local_bar == int(short_turnaround_bar) and step >= 8)
                is_loop_ta = (has_seamless_loop and "layer_04" in lname and local_bar == n_bars - 1 and step >= 12)
                in_build_kick_mute = (
                    mute_kick_last_bars > 0
                    and (local_bar >= n_bars - mute_kick_last_bars)
                )
                # Decisive 2-bar mid-drop kick-dropout resets (Bars 14-15 in Drop 1 & Bar 14 pre-fakeout + Bar 15 fakeout in Drop 2) + Bar 8/24 turnarounds!
                is_drop1_mid_ta = ("drop_01" in lname) and (not is_short_seq) and (n_bars >= 32) and (local_bar == 15)
                is_mid_drop_bar14_kcut = ("drop" in lname) and (not is_short_seq) and (n_bars >= 32) and (local_bar == 14)
                is_bar24_kick_drop = is_bar24_breath and (step >= 8)
                is_bar8_kick_drop = is_bar8_breath and (step >= 8)
                is_bar8_hat_mute = (is_bar8_breath or is_bar24_breath) and step >= 8
                is_bar23_rumble_swell = is_bar24_breath and step >= 8
                mid_drop_fill_cut = is_bar8_kick_drop or is_drop1_mid_ta or is_bar24_kick_drop or is_fakeout_bar or is_short_ta or is_loop_ta
                kick_solo_cut = mid_drop_fill_cut or is_mid_drop_bar14_kcut

                # Explosive Bar-8, Bar-16 & Bar-24 re-entry punctuation (crash + sub-drop boom on Bar 16!) on BOTH Drop 1 and Drop 2!
                if ("drop" in lname) and (n_bars >= 32) and (local_bar in (8, 24)) and step == 0:
                    idx_cr8 = int(round(instrument_step_time_sec(g_step, step_dur, "kick", swing, humanize_ms, rng) * SR))
                    _add_stereo(fx_bus, _fade_in_5ms(crash_hit, 2.5) * 0.68, idx_cr8, amp=0.46)
                    _add_stereo(reverb_send, _fade_in_5ms(crash_hit, 2.5) * 0.85, idx_cr8, amp=0.60)
                if ("drop" in lname) and (n_bars >= 32) and (local_bar == 16) and step == 0:
                    idx_cr = int(round(instrument_step_time_sec(g_step, step_dur, "kick", swing, humanize_ms, rng) * SR))
                    _add_stereo(fx_bus, _fade_in_5ms(crash_hit, 2.5) * 0.88, idx_cr, amp=0.58)
                    _add_stereo(reverb_send, _fade_in_5ms(crash_hit, 2.5) * 1.05, idx_cr, amp=0.74)
                    b16_n = int(0.46 * SR)
                    tb16 = np.arange(b16_n, dtype=np.float64) / SR
                    b16_f = 98.0 * np.exp(-tb16 / 0.080) + max(35.0, root_f1_hz * 0.88)
                    b16_s = np.tanh(np.sin(np.cumsum(2.0 * np.pi * b16_f / SR)) * 1.55) * np.exp(-tb16 / 0.22) * 0.72
                    _add_mono(kick_bus, b16_s, idx_cr, amp=0.86, pan=0.0)
                    _add_mono(fx_bus, _fade_in_5ms(anvil_pool[0][:, 0], 1.5), idx_cr, amp=0.58, pan=0.0)

                idx_kick = int(round(instrument_step_time_sec(g_step, step_dur, "kick", swing, humanize_ms, rng) * SR))
                idx_bass = int(round(instrument_step_time_sec(g_step, step_dur, "bass", swing, humanize_ms, rng) * SR))
                idx_clap = int(round(instrument_step_time_sec(g_step, step_dur, "clap", swing, humanize_ms, rng) * SR))
                idx_hat = int(round(instrument_step_time_sec(g_step, step_dur, "hats", swing, humanize_ms, rng) * SR))
                idx_ride = int(round(instrument_step_time_sec(g_step, step_dur, "ride", swing, humanize_ms, rng) * SR))
                idx_perc = int(round(instrument_step_time_sec(g_step, step_dur, "perc", swing, humanize_ms, rng) * SR))
                idx_syn = int(round(instrument_step_time_sec(g_step, step_dur, "acid", swing, humanize_ms, rng) * SR))

                if kick_fakeout_bar is not None and local_bar == int(kick_fakeout_bar) + 1 and step == 0:
                    _add_stereo(fx_bus, crash_hit * 0.85, idx_kick, amp=0.46)
                    _add_stereo(reverb_send, crash_hit * 0.90, idx_kick, amp=0.52)

                # 1. KICK & MONO RUMBLE + 3ms LOOKAHEAD SIDECHAIN TRIGGER
                # In Club DJ Outro: keep full 4/4 kick + smoothly HPF-swept rumble rolling through Bar 15 -> clean Bar-16 Beat-1 cavern fade!
                # In Short LAYER_03_BUILD Bar 0 (3.48-5.22s): keep HPF-filtered driving kick pulse -> eliminates abrupt 3.48s kick-cut & 3.48s momentum lull!
                outro_b16_mute = ("outro" in lname and local_bar == n_bars - 1 and step > 0)
                outro_strip_rumble_b13 = False
                outro_strip_hats_b13 = ("outro" in lname and local_bar >= 12)
                short_l3_pulse_kick = (is_short_seq and "layer_03" in lname and local_bar == 0 and step % 4 == 0)
                if short_l3_pulse_kick:
                    k_l3 = butter_filter(kick_pool[hit_cnt["kick"] % len(kick_pool)], 150.0, "high", order=3, sr=SR)
                    hit_cnt["kick"] += 1
                    _add_mono(kick_bus, k_l3, idx_kick, amp=0.72 * (1.0 - 0.14 * (step / 12.0)), pan=0.0)
                    _trigger_sidechain(idx_kick)
                if ("kick" in layers or "kick_soft" in layers) and not kick_solo_cut and not in_build_kick_mute and not outro_b16_mute:
                    k_on = (step % 4 == 0)
                    # Authentic Berlin swung ghost-kick pickup on Bar 4/8/12/16 (step 14) breaks 4-on-the-floor grid monotony!
                    is_ghost_kick = ("drop" in lname) and (local_bar % 4 == 3) and (step == 14)
                    if "kick" in layers and (is_ghost_kick or (subgenre == "industrial_hard" and local_bar % 4 == 3 and step == 14)):
                        k_on = True
                    if k_on:
                        k_sig = kick_filt if ("kick_soft" in layers and "kick" not in layers) else kick_pool[hit_cnt["kick"] % len(kick_pool)]
                        if is_ghost_kick:
                            k_sig = butter_filter(k_sig, 62.0, "high", order=3, sr=SR)
                        hit_cnt["kick"] += 1
                        k_amp = (1.02 if step % 4 == 0 else 0.56) * min(1.04, energy + 0.14)
                        idx_k_use = idx_hat if is_ghost_kick else idx_kick
                        _add_mono(kick_bus, k_sig, idx_k_use, amp=k_amp, pan=0.0)
                        if step % 4 == 0:
                            bar_trigger_masks[bar, step] = 1  # KICK/ACID SEQ: exact 4-on-the-floor [1,5,9,13]!
                            _trigger_sidechain(idx_kick)
                            if "rumble" in layers and not outro_strip_rumble_b13:
                                end_r = min(total_samples, idx_kick + len(k_sig))
                                rumble_send[idx_kick:end_r] += k_sig[:end_r - idx_kick] * 0.86
                        if "outro" in lname and local_bar == n_bars - 1 and step == 0:
                            # Lush final kick + cavernous metallic reverb & dark sub decay tail across final bar (never abrupt!)
                            _add_mono(reverb_send, k_sig * 0.56, idx_kick, amp=0.78, pan=0.0)
                            _add_stereo(reverb_send, _fade_in_5ms(crash_hit * 0.36, 6.0), idx_kick, amp=0.68)
                            _add_stereo(reverb_send, _fade_in_5ms(anvil_pool[0] * 0.28, 8.0), idx_kick, amp=0.62)

                # 2. BERLIN GALLOP ROLLING / REESE SUB-BASS (stepped strip-out in Outro bars 9-16 + Drop 2 Part B Phrygian flat-2nd shift!)
                outro_strip_bass = ("outro" in lname and local_bar >= 8)
                if "bass" in layers and step % 4 != 0 and not mid_drop_fill_cut and not in_build_kick_mute and not outro_strip_bass:
                    # Drop 2 Bars 17-32: dark Phrygian flat-2nd (Gb1) root shift every 4th bar -> dramatic harmonic climax!
                    d2_b2_shift = is_drop2_sec and (not is_short_seq) and (local_bar >= 16) and (local_bar % 4 == 3)
                    b_root = bass_scale[1] if d2_b2_shift else root_hz
                    b_freq = b_root * (2.0 if (subgenre == "neon_acid_rave" and step % 4 == 2) else 1.0)
                    b_n = int(step_dur * 1.12 * SR)
                    gallop_v = bass_gallop[step % 4] * (0.94 + 0.10 * bar_dyn)
                    if subgenre == "cyberpunk_ebm":
                        b_st = reese_bass_stereo(b_freq, b_n, sr=SR, detune_cents=20.0)
                        b_st = butter_filter(b_st, max(280.0, cur_cut * 0.80), "low", order=3, sr=SR)
                        t_b = np.arange(b_n) / SR
                        env = (1.0 - np.exp(-t_b / 0.004)) * np.exp(-t_b / (step_dur * 0.88))
                        _add_stereo(bass_bus, soft_clip(b_st * env[:, None], 1.5, sr=SR, oversample=2), idx_bass, amp=0.56 * gallop_v * energy)
                    else:
                        saw = polyblep_saw(b_freq, b_n, sr=SR, phase0=0.08)
                        sub_harm = np.sin(2.0 * np.pi * b_freq * 2.0 * np.arange(b_n) / SR) * 0.50  # Rich 87 Hz punch!
                        sub_fund = np.sin(2.0 * np.pi * b_freq * np.arange(b_n) / SR) * 0.42
                        b_sig = resonant_lpf_env(saw * 0.72 + sub_harm + sub_fund, 220.0, max(720.0, cur_cut * 0.94), 195.0, 0.003, q=1.8, sr=SR)
                        t_b = np.arange(b_n) / SR
                        env = (1.0 - np.exp(-t_b / 0.0025)) * np.exp(-t_b / (step_dur * 0.80))
                        _add_mono(bass_bus, soft_clip(b_sig * env, 1.45, sr=SR, oversample=2), idx_bass, amp=0.72 * gallop_v * energy, pan=0.0)

                # 3. PRIME ROUND-ROBIN DRUMS + OPEN 56% SWUNG BERGHAIN POCKET (ZERO 16th-note even-step clutter!)
                short_final_tail_mute = is_short_seq and ("layer_04" in lname) and (local_bar == n_bars - 1) and (step >= 14)
                if "hats" in layers and not outro_b16_mute and not outro_strip_hats_b13 and not is_bar8_hat_mute and not short_final_tail_mute:
                    hat_vel_16 = (0.18, 0.36, 0.96, 0.88, 0.16, 0.28, 0.92, 0.56, 0.22, 0.38, 1.00, 0.92, 0.18, 0.30, 0.90, 0.68)
                    ghost_2bar = 0.66 + 0.40 * (0.5 - 0.5 * np.cos(2.0 * np.pi * ((local_bar % 2) * 16 + step) / 32.0))
                    v_jit = float(rng.uniform(0.74, 1.26)) * bar_dyn * ghost_2bar
                    v_sc = hat_vel_16[step] * v_jit
                    if step % 2 == 1:
                        # Audible wide-panned swung 58% MPC 16th-note Berghain hat + industrial shaker shuffle (kills robotic grid!)
                        h_c = hat_c_pool[hit_cnt["hat_c"] % len(hat_c_pool)]
                        hit_cnt["hat_c"] += 1
                        pan_h = -0.48 if (((bar + (step // 4)) % 2) == 0) else 0.48
                        sw_accent = 0.92 if (step in (3, 11, 15)) else (0.58 if step == 7 else 0.24)
                        hc_dec = (0.86 if step in (3, 11, 15) else 0.34) * (0.82 + 0.34 * (0.5 + 0.5 * np.sin(2.0 * np.pi * (g_step / 48.0))))
                        hc_len = max(int(0.022 * SR), min(len(h_c), int(len(h_c) * hc_dec)))
                        _add_mono(drums_bus, h_c[:hc_len, 0], idx_hat, amp=sw_accent * v_sc * energy, pan=pan_h)
                        choke_indices.append(idx_hat)
                        # Syncopated swung industrial shaker/cabasa pocket (3.6-8.4 kHz -> ZERO >10 kHz sizzle!) from Bar 1 of INIT & Drops!
                        if ("drop" in lname) or ("init" in lname):
                            sh_n = int(0.036 * SR)
                            t_sh = np.arange(sh_n, dtype=np.float64) / SR
                            sh_sig = butter_filter(rng.standard_normal(sh_n), [3600.0, 8400.0], "band", order=2, sr=SR)
                            sh_sig *= (1.0 - np.exp(-t_sh / 0.004)) * np.exp(-t_sh / 0.014)
                            sh_vel = (0.34 if step in (3, 11, 15) else 0.14) * bar_dyn * float(rng.uniform(0.72, 1.28))
                            _add_mono(drums_bus, sh_sig, idx_hat, amp=sh_vel * energy, pan=-pan_h * 0.65)
                        # Bouncing swung step-15 ("a" of Beat 4) ghost tom/perc pickup every 2nd bar -> unmistakable human bounce!
                        if step == 15 and (local_bar % 2 == 1) and ("drop" in lname or "init" in lname):
                            p_sw = perc_pool[hit_cnt["perc"] % len(perc_pool)]
                            hit_cnt["perc"] += 1
                            p_sw_bp = butter_filter(p_sw[:, 0], [500.0, 3400.0], "band", order=2, sr=SR)
                            _add_mono(drums_bus, p_sw_bp, idx_hat, amp=0.34 * bar_dyn * energy, pan=-0.32 if (local_bar % 4 == 1) else 0.32)
                    if step % 4 == 2 and not ("init" in lname and local_bar < max(4, n_bars // 2)):
                        h_o = hat_o_pool[hit_cnt["hat_o"] % len(hat_o_pool)].copy()
                        hit_cnt["hat_o"] += 1
                        oh_arc = 0.78 + 0.42 * (0.5 - 0.5 * np.cos(2.0 * np.pi * (local_bar % 8) / 8.0))
                        oh_len = min(len(h_o), max(int(0.05 * SR), int(len(h_o) * oh_arc)))
                        open_hat_hits.append((idx_hat, h_o[:oh_len], 0.28 * float(rng.uniform(0.84, 1.16)) * bar_dyn * energy))

                if "clap" in layers and step in (4, 12):
                    c_hit = clap_pool[hit_cnt["clap"] % len(clap_pool)]
                    hit_cnt["clap"] += 1
                    c_j = float(rng.uniform(-160.0, 160.0))
                    c_hit = butter_filter(c_hit, [max(450.0, 920.0 + c_j), min(6800.0, 4200.0 + c_j)], "band", order=2, sr=SR)
                    c_wide = allpass_decorrelate_stereo(c_hit, width=0.52, sr=SR)
                    _add_stereo(drums_bus, c_wide, idx_clap, amp=0.44 * bar_dyn * energy)
                    _add_stereo(reverb_send, c_wide, idx_clap, amp=0.48 * energy)
                elif "clap" in layers and ("drop" in lname) and step in (7, 15) and (local_bar % 2 == 1 or step == 15):
                    # Audible swung off-16th ghost snare/rim syncopation (+15ms swing!) breaking grid stiffness!
                    c_hit = clap_pool[hit_cnt["clap"] % len(clap_pool)]
                    hit_cnt["clap"] += 1
                    _add_stereo(drums_bus, c_hit, idx_hat, amp=(0.20 if step == 15 else 0.14) * float(rng.uniform(0.78, 1.22)) * bar_dyn * energy)

                outro_strip_bar = 8 if "acid" not in layers else 4
                # Withhold ride for Bars 0-7 of DROP_01 so Bar-9 ride entry creates an unmistakable club second gear;
                # In DROP_02, launch FULL shimmering ride right on Beat 1 (1:51.304) so Drop 2 immediately feels HUGE!
                drop1_first8_no_ride = ("drop_01" in lname) and (not is_short_seq) and (local_bar < 8)
                drop1_part_b_sync = ("drop_01" in lname) and (not is_short_seq) and (local_bar >= 16) and (step in (3, 11, 15))
                if "ride" in layers and (step % 2 == 0 or drop1_part_b_sync or (is_drop2_sec and (step in (3, 11) or local_bar >= 16))) and not mid_drop_fill_cut and not drop1_first8_no_ride and not is_bar8_hat_mute and not short_final_tail_mute and not ("outro" in lname and local_bar >= outro_strip_bar):
                    r_hit = ride_pool[hit_cnt["ride"] % len(ride_pool)]
                    hit_cnt["ride"] += 1
                    outro_r_sc = max(0.35, 1.0 - (local_bar / (outro_strip_bar + 0.5))) if "outro" in lname else 1.0
                    ride_lfo = 0.80 + 0.36 * (0.5 + 0.5 * np.sin(2.0 * np.pi * (local_bar / 4.0) + step * 0.25))
                    is_swung_ghost_ride = (step % 2 == 1)
                    is_d2_part_b = is_drop2_sec and (not is_short_seq) and (local_bar >= 16)
                    is_d2_final8 = is_drop2_sec and (not is_short_seq) and (local_bar >= 24)
                    # Controlled silky velvet ride level (-2.2 dB vs v48 -> kills >8 kHz metallic sizzle fatigue!)
                    r_amp = (0.11 if (is_swung_ghost_ride and is_d2_part_b) else (0.085 if is_swung_ghost_ride else (0.15 if step % 4 == 2 else 0.055))) * float(rng.uniform(0.76, 1.24)) * bar_dyn * ride_lfo * (0.94 if is_d2_final8 else (0.90 if is_drop2_sec else 0.88)) * outro_r_sc * energy
                    # Lush silky phase-safe stereo ride (width 0.50 -> hiC ~0.55!)
                    r_hit = allpass_decorrelate_stereo(r_hit, width=0.52 if is_drop2_sec else 0.50, sr=SR)
                    _add_stereo(drums_bus, r_hit, idx_ride, amp=r_amp)

                # Clean de-cluttered perc groove: 5-pulse Euclidean + sparse 14-step polymetric metal perc (lets 56% swing breathe!)
                outro_strip_perc = ("outro" in lname and local_bar >= outro_strip_bar)
                poly_14_hit = ((g_step % 14) in (3, 10))
                if "perc" in layers and not outro_strip_perc and not is_bar8_hat_mute and (perc_pat[step] or (("drop" in lname) and poly_14_hit)):
                    p_hit = perc_pool[hit_cnt["perc"] % len(perc_pool)]
                    hit_cnt["perc"] += 1
                    pan = -0.44 if (hit_cnt["perc"] % 2 == 0) else 0.44
                    g_amp = (0.28 if perc_pat[step] else 0.19) * float(rng.uniform(0.76, 1.24)) * bar_dyn
                    _add_mono(drums_bus, p_hit[:, 0], idx_perc, amp=g_amp * energy, pan=pan)
                    _add_mono(reverb_send, p_hit[:, 0], idx_perc, amp=g_amp * 0.62 * energy, pan=-pan)
                elif ("init" in lname and local_bar >= max(4, n_bars // 2)) and step in (6, 14):
                    p_hit = perc_pool[hit_cnt["perc"] % len(perc_pool)]
                    hit_cnt["perc"] += 1
                    g_v = 0.15 * bar_dyn * float(rng.uniform(0.80, 1.20))
                    _add_mono(drums_bus, p_hit[:, 0], idx_perc, amp=g_v * energy, pan=-0.42 if step == 6 else 0.42)
                    _add_mono(reverb_send, p_hit[:, 0], idx_perc, amp=g_v * 0.50 * energy, pan=0.42 if step == 6 else -0.42)

                # Haunting Breakdown Centerpiece Motif (subgenre-distinct melodic contour -> ZERO cross-track melody cloning!)
                if "break" in lname and local_bar < 12 and step in (0, 6, 10):
                    if subgenre == "industrial_hard":
                        # Aggressive Harmonic-Minor gym tension bell: Root -> Leading-7th -> 5th -> b6 -> 3rd -> Root!
                        bell_map = {
                            (0, 0): (0, 1.0), (0, 6):  (2, 1.0), (0, 10): (4, 1.0),
                            (1, 0): (5, 1.0), (1, 10): (6, 1.0),
                            (2, 0): (7, 1.0), (2, 6):  (5, 1.0), (2, 10): (4, 1.0),
                            (3, 0): (6, 1.0), (3, 10): (0, 1.0),
                        }
                    else:
                        bell_map = {
                            (0, 0): (0, 1.0), (0, 10): (5, 1.0),   # F4 -> Db5 (haunting minor 6th!)
                            (1, 0): (4, 1.0), (1, 6):  (1, 1.0),   # C5 -> Gb4 (Phrygian b2 pull!)
                            (2, 0): (0, 1.0), (2, 10): (4, 0.5),   # F4 -> C4 cavernous echo
                            (3, 6): (1, 1.0), (3, 10): (0, 1.0),   # Gb4 -> F4 resolve
                        }
                    b_key = (local_bar % 4, step)
                    if b_key in bell_map:
                        b_deg, b_oct = bell_map[b_key]
                        f_bell = lead_scale[b_deg % len(lead_scale)] * b_oct
                        bn_s = int(step_dur * 7.5 * SR)
                        tb_s = np.arange(bn_s, dtype=np.float64) / SR
                        # Corroded terrifying warehouse steel bell: harsher inharmonic metal ratios (1.0, 2.76, 5.40, 8.93) + rust saturation + bit-crushed reverb send!
                        f_bend = f_bell * (1.0 + 0.022 * np.exp(-tb_s / 0.075) - 0.010 * np.sin(2.0 * np.pi * (0.5 / beat_dur) * tb_s))
                        ph_b = np.cumsum(2.0 * np.pi * f_bend / SR)
                        bell_raw = (
                            np.sin(ph_b)
                            + 0.54 * np.sin(ph_b * 2.76) * np.exp(-tb_s / 0.38)
                            + 0.34 * np.sin(ph_b * 5.40) * np.exp(-tb_s / 0.22)
                            + 0.18 * np.sin(ph_b * 8.93) * np.exp(-tb_s / 0.12)
                        ) * (1.0 - np.exp(-tb_s / 0.008)) * np.exp(-tb_s / 0.56)
                        bell_raw = np.tanh(bell_raw * 2.35) * 0.72
                        bell_st = allpass_decorrelate_stereo(np.column_stack([bell_raw, bell_raw]), width=0.68, sr=SR)
                        bell_st = butter_filter(bell_st, [360.0, 3800.0], "band", order=2, sr=SR)
                        # Subtle bit-crushed warehouse grit on reverb tail so bell sounds like corroded industrial steel!
                        bell_grit = np.round(bell_st * 18.0) / 18.0 * 0.32 + bell_st * 0.68
                        b_amp = (0.44 + 0.14 * (local_bar / 12.0))
                        _add_stereo(lead_bus, bell_st, idx_syn, amp=b_amp)
                        _add_stereo(delay_send, bell_grit, idx_syn, amp=b_amp * 0.85)
                        _add_stereo(reverb_send, bell_grit, idx_syn, amp=b_amp * 1.20)
                        # Pulsing deep 45-70 Hz sub-drone swell underneath corroded bell hits!
                        if step == 0:
                            sw_f = root_f1_hz * (1.0 + 0.18 * np.sin(np.pi * tb_s / max(0.2, bn_s / SR)))
                            sw_sub = np.sin(np.cumsum(2.0 * np.pi * sw_f / SR)) * np.sin(np.pi * np.linspace(0.0, 1.0, bn_s)) * 0.24
                            sw_sub = butter_filter(sw_sub, [35.0, 72.0], "band", order=2, sr=SR)
                            _add_mono(bass_bus, sw_sub, idx_syn, amp=0.85, pan=0.0)
                # Evolving slow sub-octave dark brass swells in Breakdown Bars 0, 4, 8 (replaces repetitive mechanical ping cycle!)
                if "break" in lname and local_bar in (0, 4, 8) and step == 0:
                    b_deg = 0 if local_bar == 0 else (1 if local_bar == 4 else 4)
                    hv_swell = _synth_iron_hoover_hit(b_deg, int(step_dur * 14.0 * SR), cur_cut=850.0 + local_bar * 95.0, oct_mult=0.5, tritone=False, down_settle=True, bar_lfo=1.0)
                    hv_swell = butter_filter(hv_swell, [260.0, 2200.0], "band", order=2, sr=SR)
                    sw_t = np.linspace(0.0, 1.0, len(hv_swell))
                    hv_swell *= (np.sin(np.pi * sw_t) ** 1.2)[:, None]
                    _add_stereo(lead_bus, hv_swell, idx_syn, amp=0.56)
                    _add_stereo(delay_send, hv_swell, idx_syn, amp=1.10)
                    _add_stereo(reverb_send, hv_swell, idx_syn, amp=1.60)
                # Sparse dark industrial metallic foley sweeps & pitched anvil decay tails in Breakdown Bars 0-7 (01:37-01:51 cinematic breath!)
                if "break" in lname and local_bar in (0, 1, 2, 3, 5, 7, 10) and step == 8:
                    a_morse = _fade_in_5ms(anvil_pool[hit_cnt["anvil"] % len(anvil_pool)], 4.0)
                    hit_cnt["anvil"] += 1
                    m_sig = butter_filter(a_morse, [680.0, 4200.0], "band", order=2, sr=SR)
                    _add_stereo(lead_bus, m_sig, idx_perc, amp=0.22)
                    _add_stereo(reverb_send, m_sig, idx_perc, amp=1.35)
                    _add_stereo(delay_send, m_sig, idx_perc, amp=1.05)
                if "break" in lname and local_bar in (1, 5) and step == 0:
                    # Dark cinematic metallic foley bandpass sweep across early breakdown valley
                    fs_n = int(bar_dur * 1.5 * SR)
                    fs_noise = _correlated_stereo_noise(fs_n, rng, width=0.68)
                    fc_fs = np.geomspace(520.0, 3800.0, fs_n)
                    fs_l = resonant_lpf_curve(fs_noise[:, 0], fc_fs, q_curve=3.2, sr=SR)
                    fs_r = resonant_lpf_curve(fs_noise[:, 1], fc_fs * 1.08, q_curve=3.2, sr=SR)
                    fs_env = np.sin(np.pi * np.linspace(0.0, 1.0, fs_n)) ** 1.4
                    fs_st = butter_filter(np.column_stack([fs_l, fs_r]), 480.0, "high", order=3, sr=SR) * fs_env[:, None] * 0.14
                    _add_stereo(fx_bus, fs_st, idx_syn, amp=0.85)
                    _add_stereo(reverb_send, fs_st, idx_syn, amp=1.20)

                # Filtered iron_chord + sparse anvil tease on Bar 16 of ACID_BUILD (foreshadows signature identity at 0:53.9!)
                if "build" in lname and local_bar == n_bars - 1 and step in (0, 6):
                    ic_t = _synth_diatonic_chord(1 if step == 6 else 0, (0, 2, 4, 6), int(0.38 * SR), detune_cents=24.0, octave_mult=0.5)
                    ic_t = butter_filter(ic_t, [340.0, 1850.0], "band", order=3, sr=SR) * np.exp(-np.arange(int(0.38 * SR)) / (0.14 * SR))[:, None]
                    _add_stereo(lead_bus, ic_t, idx_syn, amp=0.46)
                    _add_stereo(reverb_send, ic_t, idx_syn, amp=0.95)
                    _add_stereo(drums_bus, anvil_pool[0], idx_perc, amp=0.30)

                # Early INIT_KICK_SUB subtle dark metallic industrial pulse + Bar 9 distant filtered 303 ghost intrigue (hooks YouTube viewers by 0:14 while keeping 16-bar DJ beatmatch clean!)
                if "init" in lname and local_bar < max(4, n_bars // 2) and step in (6, 14):
                    p_in = perc_pool[hit_cnt["perc"] % len(perc_pool)]
                    hit_cnt["perc"] += 1
                    _add_mono(drums_bus, p_in[:, 0], idx_perc, amp=0.14 * float(rng.uniform(0.82, 1.18)) * bar_dyn, pan=-0.38 if step == 6 else 0.38)
                    _add_mono(reverb_send, p_in[:, 0], idx_perc, amp=0.24 * bar_dyn, pan=0.38 if step == 6 else -0.38)
                if "init" in lname and local_bar in (3, 7, 11, 15) and step == 10:
                    anv_init = butter_filter(_fade_in_5ms(anvil_pool[hit_cnt["anvil"] % len(anvil_pool)], 3.0), [680.0, 2800.0], "band", order=3, sr=SR)
                    hit_cnt["anvil"] += 1
                    _add_stereo(reverb_send, anv_init, idx_perc, amp=0.72)
                    _add_stereo(delay_send, anv_init, idx_perc, amp=0.56)
                if "init" in lname and local_bar >= 8 and step in (0, 6, 10):
                    # Subtle cavernous dark brass/drone pulse + Bar-12 muted 303 acid tease so 16-bar DJ intro stays hypnotic!
                    if local_bar % 2 == 0 and step == 0:
                        in_dr = _synth_iron_hoover_hit(0 if local_bar < 12 else 1, int(step_dur * 5.0 * SR), cur_cut=680.0 + (local_bar - 8) * 65.0, oct_mult=0.5, tritone=False, down_settle=True)
                        in_dr = butter_filter(in_dr, [260.0, 1450.0], "band", order=3, sr=SR)
                        _add_stereo(reverb_send, in_dr, idx_syn, amp=0.48)
                        _add_stereo(delay_send, in_dr, idx_syn, amp=0.38)
                    if local_bar >= 12 and step in (6, 10):
                        tz_n = int(step_dur * 1.4 * SR)
                        t_tz = np.arange(tz_n, dtype=np.float64) / SR
                        tz_s = polyblep_saw(root_f1_hz * (2.0 if step == 6 else 2.9966), tz_n, sr=SR)
                        tz_f = resonant_lpf_env(np.tanh(tz_s * 1.7), 320.0, 920.0 + (local_bar - 12) * 140.0, 280.0, 0.04, q=3.8, sr=SR)
                        tz_f = tz_f * (1.0 - np.exp(-t_tz / 0.003)) * np.exp(-t_tz / 0.085)
                        _add_mono(reverb_send, tz_f, idx_syn, amp=0.32, pan=-0.35 if step == 6 else 0.35)
                        _add_mono(delay_send, tz_f, idx_syn, amp=0.28, pan=0.35 if step == 6 else -0.35)
                # Clean sparse swung rim accent ONLY on Bar-2/4 step 15 (no grid crowding!)
                if ("drop" in lname) and not mid_drop_fill_cut and (local_bar % 2 == 1) and step == 15:
                    p_gh = perc_pool[(hit_cnt["perc"] + 2) % len(perc_pool)]
                    hit_cnt["perc"] += 1
                    p_gh_bp = butter_filter(p_gh[:, 0], [1100.0, 4200.0], "band", order=2, sr=SR)
                    gh_vel = 0.22 * float(rng.uniform(0.80, 1.20)) * bar_dyn
                    _add_mono(drums_bus, p_gh_bp, idx_perc, amp=gh_vel * energy, pan=0.46)

                # Sparse focal forged-steel ANVIL call-and-response in open acid rest pockets (beats 2.5-3.0 & Bar-2 tail -> ZERO 400-2k clash!)
                foreshadow_anvil = (
                    ("build" in lname and local_bar in (3, 5, 7) and step == 10)
                    or ("drop_01" in lname and local_bar >= (n_bars // 2) and ((local_bar % 2 == 0 and step == 10) or (local_bar % 2 == 1 and step in (8, 12))))
                    or ("layer_02" in lname and step == 10)
                    or ("layer_03" in lname and local_bar == 1 and step == 10)
                )
                if foreshadow_anvil:
                    a_fs = _fade_in_5ms(anvil_pool[hit_cnt["anvil"] % len(anvil_pool)], 2.5)
                    hit_cnt["anvil"] += 1
                    a_fs = butter_filter(a_fs, 350.0, "high", order=3, sr=SR)
                    a_fs = peaking_eq(a_fs, freq_hz=3047.0, gain_db=-3.2, q=4.5, sr=SR)
                    a_fs = peaking_eq(a_fs, freq_hz=3700.0, gain_db=-3.2, q=4.5, sr=SR)
                    a_p = -0.50 if (local_bar + step) % 2 == 0 else 0.50
                    a_fs_amp = (0.20 if "layer_03" in lname else (0.56 if "drop_01" in lname else 0.34)) * energy
                    _add_mono(drums_bus, a_fs[:, 0], idx_perc, amp=a_fs_amp, pan=a_p)
                    _add_mono(lead_bus, a_fs[:, 0], idx_perc, amp=a_fs_amp * 0.42, pan=a_p)
                    _add_mono(reverb_send, a_fs[:, 0], idx_perc, amp=a_fs_amp * 2.2, pan=-a_p)
                    _add_mono(delay_send, a_fs[:, 0], idx_perc, amp=a_fs_amp * 1.1, pan=-a_p)

                # Short LAYER_01 phone-speaker scroll-stop transient grit (only when hats active, preserving steep L1->L2 contrast!)
                if is_short_seq and "layer_01" in lname and "hats" in layers and step in (2, 6, 10, 14):
                    p_s1 = perc_pool[hit_cnt["perc"] % len(perc_pool)]
                    hit_cnt["perc"] += 1
                    p_s1_hi = butter_filter(p_s1, [1600.0, 5200.0], "band", order=2, sr=SR)
                    _add_mono(drums_bus, p_s1_hi[:, 0], idx_hat, amp=0.34, pan=-0.32 if step in (2, 10) else 0.32)

                # ANVIL (DROP_02 & Short Drop): Polymetric 5/16 shifting industrial strikes in open pockets (kills locked 1-bar loop!)
                poly_5_anvil = ((g_step % 5) == 0) and (step in (6, 8, 10, 12, 14)) and ((local_bar % 2 == 1) or is_fakeout_bar)
                sparse_anvil_resp = (
                    (is_fakeout_bar and step in (6, 10, 14))
                    or poly_5_anvil
                    or ((local_bar % 4 == 3) and step in (8, 10))
                )
                if "anvil" in layers and (is_drop2_sec or "layer_04" in lname) and sparse_anvil_resp:
                    a_hit = _fade_in_5ms(anvil_pool[hit_cnt["anvil"] % len(anvil_pool)], 2.5)
                    hit_cnt["anvil"] += 1
                    a_hit = butter_filter(a_hit, 350.0, "high", order=3, sr=SR)
                    a_hit = soft_clip(a_hit, drive=1.50, sr=SR, oversample=2)
                    a_hit = peaking_eq(a_hit, freq_hz=3047.0, gain_db=-3.2, q=4.5, sr=SR)
                    a_hit = peaking_eq(a_hit, freq_hz=3700.0, gain_db=-3.2, q=4.5, sr=SR)
                    a_pan = -0.64 if hit_cnt["anvil"] % 2 == 0 else 0.64
                    a_vel = 0.54 * float(rng.uniform(0.90, 1.10)) * bar_dyn
                    _add_mono(drums_bus, a_hit[:, 0], idx_perc, amp=a_vel * energy, pan=a_pan)
                    _add_mono(reverb_send, a_hit[:, 0], idx_perc, amp=a_vel * 2.25 * energy, pan=-a_pan)
                    _add_mono(delay_send, a_hit[:, 0], idx_perc, amp=a_vel * 0.90 * energy, pan=-a_pan)

                # Dry metallic anvil detonation on last 16th of pre-drop builds (ACID_BUILD & BREAKDOWN -> massive floor launch!)
                if (riser and vacuum_last_beats >= 1 and local_bar == n_bars - 1 and step == 14):
                    a_det = anvil_pool[0]
                    _add_stereo(fx_bus, a_det, idx_perc, amp=0.58)
                    _add_stereo(reverb_send, a_det, idx_perc, amp=0.95)

                # Short Bar-4 2-beat punchy rising industrial anvil + tom turnaround (stops at step 13 -> smooth 200ms reverb tail into 0:00, ZERO guillotine chop!)
                if (is_short_ta and step in (8, 10, 12, 13, 14, 15)) or (is_loop_ta and step in (12, 13)):
                    a_ta = anvil_pool[hit_cnt["anvil"] % len(anvil_pool)]
                    hit_cnt["anvil"] += 1
                    _add_mono(drums_bus, a_ta[:, 0], idx_perc, amp=0.44 if not is_loop_ta else 0.36, pan=-0.34 if step % 2 == 0 else 0.34)
                    _add_mono(reverb_send, a_ta[:, 0], idx_perc, amp=0.52, pan=0.34 if step % 2 == 0 else -0.34)
                    if is_loop_ta and step in (12, 13):
                        tm_lp = synth_industrial_tom(pitch_mult=0.92 + 0.14 * (step - 12), sr=SR, rng=rng, velocity=0.82)
                        _add_stereo(drums_bus, tm_lp, idx_perc, amp=0.34)
                    if step in (12, 14) and not is_loop_ta:
                        _add_mono(kick_bus, kick_pool[hit_cnt["kick"] % len(kick_pool)], idx_kick, amp=0.86, pan=0.0)
                        hit_cnt["kick"] += 1
                        _trigger_sidechain(idx_kick)
                    elif is_loop_ta and step == 13:
                        sn_ta = synth_build_snare(pitch_mult=1.20, sr=SR, rng=rng)
                        _add_stereo(drums_bus, sn_ta, idx_perc, amp=0.26)

                # Subtle 4-bar swung ghost percussion fills in INIT_KICK_SUB & OUTRO_FADE (breaks static 8-bar feel!)
                if ("init" in lname or "outro" in lname) and (local_bar % 4 == 3) and step in (11, 14, 15):
                    g_tom = synth_industrial_tom(pitch_mult=1.18 + 0.08 * (step - 11), sr=SR, rng=rng, velocity=0.58)
                    g_tom = butter_filter(g_tom, 260.0, "high", order=3, sr=SR)
                    _add_stereo(drums_bus, g_tom, idx_perc, amp=0.19 * bar_dyn * energy)
                    _add_stereo(reverb_send, g_tom, idx_perc, amp=0.26 * energy)

                # Archetype 1 (Bar 7): Crisp 2-beat kick dropout + syncopated modal tom/snare/clap turnaround fill into Bar 9!
                if is_bar8_breath and step in (8, 10, 11, 12, 13, 14, 15):
                    bar_trigger_masks[bar, step] = 1
                    tm_b8 = synth_industrial_tom(pitch_mult=0.92 + 0.09 * (step - 8), sr=SR, rng=rng, velocity=0.80 + 0.035 * (step - 8))
                    tm_b8 = butter_filter(tm_b8, 190.0, "high", order=3, sr=SR)
                    _add_stereo(drums_bus, tm_b8, idx_perc, amp=0.44)
                    _add_stereo(reverb_send, tm_b8, idx_perc, amp=0.72)
                    if step in (12, 14, 15):
                        sn_b8 = synth_build_snare(pitch_mult=1.08 + 0.14 * (step - 12), sr=SR, rng=rng)
                        _add_stereo(drums_bus, sn_b8, idx_perc, amp=0.38)
                    if step == 15:
                        a_b8 = _fade_in_5ms(anvil_pool[hit_cnt["anvil"] % len(anvil_pool)], 2.5)
                        hit_cnt["anvil"] += 1
                        _add_stereo(drums_bus, a_b8, idx_perc, amp=0.42)
                        _add_stereo(reverb_send, a_b8, idx_perc, amp=1.20)
                # Archetype 4 (Bar 23): Decisive 2-beat kick/sub/acid dropout + rising modal tom, snare & anvil fill launching final 8-bar climax!
                if is_bar24_breath and step in (8, 10, 12, 13, 14, 15):
                    bar_trigger_masks[bar, step] = 1
                    tm_b24 = synth_industrial_tom(pitch_mult=0.92 + 0.09 * (step - 8), sr=SR, rng=rng, velocity=0.82 + 0.03 * (step - 8))
                    tm_b24 = butter_filter(tm_b24, 190.0, "high", order=3, sr=SR)
                    _add_stereo(drums_bus, tm_b24, idx_perc, amp=0.46)
                    _add_stereo(reverb_send, tm_b24, idx_perc, amp=0.72)
                    if step in (12, 14, 15):
                        sn_b24 = synth_build_snare(pitch_mult=1.12 + 0.14 * (step - 12), sr=SR, rng=rng)
                        _add_stereo(drums_bus, sn_b24, idx_perc, amp=0.38)
                    if step == 15:
                        a_b24 = _fade_in_5ms(anvil_pool[hit_cnt["anvil"] % len(anvil_pool)], 2.5)
                        hit_cnt["anvil"] += 1
                        _add_stereo(drums_bus, a_b24, idx_perc, amp=0.44)
                        _add_stereo(reverb_send, a_b24, idx_perc, amp=1.15)

                # Archetype 2 (Drop 1 Bar 15 FULL 4-Beat Kick Dropout + Anvil/Tom Launch into Part B!) & Archetype 3 (Drop 2 Bar 15 Fakeout)
                if (mid_drop_fill_cut and not is_short_ta and not is_loop_ta) and (
                    (is_fakeout_bar and step in (0, 3, 6, 10, 12, 14, 15))
                    or (is_drop1_mid_ta and step in (0, 4, 8, 10, 12, 13, 14, 15))
                ):
                    if is_fakeout_bar:
                        t_fill = synth_industrial_tom(pitch_mult=0.88 + 0.36 * (step / 15.0), sr=SR, rng=rng, velocity=0.92)
                        _add_stereo(drums_bus, t_fill, idx_perc, amp=0.44)
                        _add_stereo(reverb_send, t_fill, idx_perc, amp=0.72)
                        bar_trigger_masks[bar, step] = 1
                    else:
                        # Drop 1 Bar 15 full 4-beat reset: dry forged-anvil strikes + rising modal tom/snare roll + reverse-clap suction launching Part B!
                        if step in (0, 8, 12, 14):
                            anv_ta = _fade_in_5ms(anvil_pool[hit_cnt["anvil"] % len(anvil_pool)], 2.0)
                            hit_cnt["anvil"] += 1
                            _add_mono(drums_bus, anv_ta[:, 0], idx_perc, amp=0.52, pan=-0.52 if step % 4 == 0 else 0.52)
                            _add_mono(reverb_send, anv_ta[:, 0], idx_perc, amp=1.35, pan=0.52 if step % 4 == 0 else -0.52)
                        if step in (0, 4, 8, 10, 12, 14):
                            tm_d1 = synth_industrial_tom(pitch_mult=0.86 + 0.34 * (step / 15.0), sr=SR, rng=rng, velocity=0.82 + 0.16 * (step / 15.0))
                            _add_stereo(drums_bus, tm_d1, idx_perc, amp=0.38)
                        if step >= 8:
                            sn_d1 = synth_build_snare(pitch_mult=1.0 + 0.08 * (step - 8), sr=SR, rng=rng)
                            _add_stereo(drums_bus, sn_d1, idx_perc, amp=0.30 + 0.03 * (step - 8))
                        if step == 12:
                            rc = clap_pool[0][::-1] * np.power(np.linspace(0.0, 1.0, len(clap_pool[0])), 2.0)[:, None]
                            _add_stereo(fx_bus, rc, idx_perc, amp=0.66)
                        bar_trigger_masks[bar, step] = 1

                if industrial_fill and local_bar >= fill_start_local:
                    f_rel = (local_bar - fill_start_local) / max(1.0, float(n_bars - fill_start_local))
                    f_prog = (((local_bar - fill_start_local) * 16) + step) / max(1.0, (n_bars - fill_start_local) * 16.0)
                    # Authentic industrial builds (ZERO gimmicky pitch-stutter squelch!):
                    # - BREAKDOWN -> DROP 2: dark high-passed metallic warehouse noise sweep + slow dissonant iron_chord open + sparse deep industrial tom!
                    # - ACID_BUILD & Short Build: syncopated industrial modal-tom build!
                    is_break_climax = (not is_short_seq) and ("break" in lname)
                    sync_pat = (
                        (f_rel < 0.5 and step in (0, 3, 6, 10, 12, 14))
                        or (0.5 <= f_rel < 0.8 and step in (0, 2, 3, 6, 8, 10, 12, 14))
                        or (f_rel >= 0.8 and step in (0, 2, 3, 4, 6, 8, 10, 12, 14))
                    )
                    if is_break_climax:
                        # Authentic dark warehouse tension: dissonant iron_chord filter-open pulses + industrial accelerating filtered kick-roll (distinct from Build 1!)
                        if step in (0, 8) and f_rel < 0.82:
                            dc_n = int(step_dur * 4.5 * SR)
                            dc_ch = _synth_diatonic_chord(1 if (local_bar % 2 == 1) else 0, (0, 1, 4, 6), dc_n, detune_cents=26.0, octave_mult=0.5)
                            dc_ch = butter_filter(dc_ch, [260.0 + 340.0 * f_prog, 1400.0 + 2400.0 * f_prog], "band", order=2, sr=SR)
                            dc_env = (1.0 - np.exp(-np.arange(dc_n) / (0.025 * SR))) * np.exp(-np.arange(dc_n) / (step_dur * 2.4 * SR))
                            _add_stereo(lead_bus, dc_ch * dc_env[:, None], idx_syn, amp=0.30 + 0.24 * f_prog)
                            _add_stereo(reverb_send, dc_ch * dc_env[:, None], idx_syn, amp=0.85 + 0.65 * f_prog)
                        if subgenre == "industrial_hard":
                            # Dark fixed-pitch pounding warehouse modal toms + cavernous anvil strikes (ZERO cheesy pitch-chirp video-game rolls!)
                            tom_fire = (f_rel < 0.55 and step in (0, 6, 10)) or (0.55 <= f_rel < 0.85 and step in (0, 4, 8, 12)) or (f_rel >= 0.85 and step in (0, 4, 8))
                            if tom_fire:
                                btom = synth_industrial_tom(pitch_mult=0.86 + 0.06 * (step % 4 == 0), sr=SR, rng=rng, velocity=0.72 + 0.24 * f_prog)
                                btom = butter_filter(btom, [95.0, 2200.0], "band", order=2, sr=SR)
                                _add_stereo(drums_bus, _fade_in_5ms(btom, 4.0), idx_perc, amp=0.28 + 0.22 * f_prog)
                                _add_stereo(reverb_send, btom, idx_perc, amp=0.65 + 0.60 * f_prog)
                                bar_trigger_masks[bar, step] = 1
                            if f_rel >= 0.45 and step in (0, 8):
                                an_br = _fade_in_5ms(anvil_pool[hit_cnt["anvil"] % len(anvil_pool)], 4.0)
                                hit_cnt["anvil"] += 1
                                an_br = butter_filter(an_br, [420.0, 3200.0], "band", order=2, sr=SR)
                                _add_mono(drums_bus, an_br[:, 0], idx_perc, amp=0.22 + 0.20 * f_prog, pan=-0.52 if step == 0 else 0.52)
                                _add_mono(reverb_send, an_br[:, 0], idx_perc, amp=0.75 + 0.65 * f_prog, pan=0.52 if step == 0 else -0.52)
                        elif (f_rel < 0.55 and step in (0, 8)) or (0.55 <= f_rel < 0.82 and step in (0, 4, 8, 12)) or (f_rel >= 0.82 and step in (0, 2, 4, 6, 8, 10)):
                            btom = synth_industrial_tom(pitch_mult=0.84 + 0.08 * f_prog, sr=SR, rng=rng, velocity=0.62 + 0.30 * f_prog)
                            btom = butter_filter(btom, [110.0, 2200.0], "band", order=2, sr=SR)
                            _add_stereo(drums_bus, _fade_in_5ms(btom, 4.0), idx_perc, amp=0.18 + 0.22 * f_prog)
                            _add_stereo(reverb_send, btom, idx_perc, amp=0.45 + 0.50 * f_prog)
                            bar_trigger_masks[bar, step] = 1
                    elif sync_pat:
                        # Dark menacing industrial modal toms (fixed low pitch + gated cavern reverb -> ZERO cheesy pitch-sweeping snare rolls!)
                        if step in (0, 4, 6, 8, 12, 14):
                            tom = synth_industrial_tom(pitch_mult=0.84 + 0.08 * ((local_bar + step) % 3 == 0), sr=SR, rng=rng, velocity=0.70 + 0.26 * f_prog)
                            tom = butter_filter(tom, [160.0 if "layer_03" in lname else 110.0, 2600.0], "band", order=2, sr=SR)
                            vel_t = (0.26 + 0.24 * f_prog) * float(rng.uniform(0.88, 1.12))
                            _add_stereo(drums_bus, _fade_in_5ms(tom, 4.0), idx_perc, amp=vel_t)
                            _add_stereo(reverb_send, tom, idx_perc, amp=vel_t * 1.10)
                        # Sparse heavy gated-reverb industrial claps + forged anvils on quarter/offbeat accents (ZERO brittle 16th-note spikes!)
                        if ("layer_03" in lname or (("build" in lname) and (not is_short_seq) and in_build_kick_mute)) and step in (0, 4, 8, 12):
                            c_bld = _fade_in_5ms(clap_pool[hit_cnt["clap"] % len(clap_pool)], 4.0)
                            hit_cnt["clap"] += 1
                            hp_b = 260.0 + 1800.0 * f_prog
                            c_bld = butter_filter(c_bld, [min(3800.0, hp_b), 6500.0], "band", order=2, sr=SR)
                            _add_stereo(drums_bus, c_bld, idx_perc, amp=0.22 + 0.22 * f_prog)
                            _add_stereo(reverb_send, c_bld, idx_perc, amp=0.65 + 0.55 * f_prog)
                            if step in (0, 8):
                                an_ab = _fade_in_5ms(anvil_pool[hit_cnt["anvil"] % len(anvil_pool)], 3.5)
                                hit_cnt["anvil"] += 1
                                an_ab = butter_filter(an_ab, [420.0, 4200.0], "band", order=2, sr=SR)
                                _add_mono(drums_bus, an_ab[:, 0], idx_perc, amp=0.26 + 0.18 * f_prog, pan=-0.45 if step == 0 else 0.45)
                                _add_mono(reverb_send, an_ab[:, 0], idx_perc, amp=0.72 + 0.45 * f_prog, pan=0.45 if step == 0 else -0.45)
                        if "kick" not in layers or in_build_kick_mute:
                            bar_trigger_masks[bar, step] = 1
                elif snare_roll and local_bar >= fill_start_local:
                    rel = (local_bar - fill_start_local) / max(1, n_bars - fill_start_local)
                    fire = (rel < 0.35 and step % 4 == 0) or (0.35 <= rel < 0.65 and step % 2 == 0) or (rel >= 0.65)
                    if fire:
                        prog = (((local_bar - fill_start_local) * 16) + step) / max(1.0, (n_bars - fill_start_local) * 16.0)
                        sn = synth_build_snare(pitch_mult=1.0 + 0.58 * (prog ** 1.3), sr=SR, rng=rng)
                        _add_stereo(drums_bus, sn, idx_perc, amp=0.18 + 0.20 * (prog ** 1.2))
                        bar_trigger_masks[bar, step] = 1

                # Dark Industrial Breakdown Tension (Bars 13-16): high-passed distorted rumble swell + cavernous forged-steel anvil throws + polyrhythmic perc (NO mechanical snare-roll ramp!)
                if "break" in lname and local_bar >= (n_bars - 4):
                    b_rem = local_bar - (n_bars - 4)
                    st_prog = (b_rem * 16 + step) / 64.0
                    # Syncopated 3-against-4 industrial metal/anvil cavern throws
                    if ((b_rem * 16 + step) % 6 == 0) or (b_rem >= 2 and step in (3, 10, 14)):
                        anv_b = _fade_in_5ms(anvil_pool[hit_cnt["anvil"] % len(anvil_pool)], 3.5)
                        hit_cnt["anvil"] += 1
                        anv_b = butter_filter(anv_b, [480.0, 2800.0 + 1800.0 * st_prog], "band", order=2, sr=SR)
                        _add_mono(drums_bus, anv_b[:, 0], idx_perc, amp=0.16 + 0.24 * st_prog, pan=-0.58 if step % 2 == 0 else 0.58)
                        _add_mono(reverb_send, anv_b[:, 0], idx_perc, amp=0.55 + 0.75 * st_prog, pan=0.58 if step % 2 == 0 else -0.58)
                    # Dark HPF-swept distorted industrial rumble pulse underneath
                    if step in (0, 6, 10):
                        r_n = int(step_dur * 2.4 * SR)
                        tr_b = np.arange(r_n, dtype=np.float64) / SR
                        rm_s = np.tanh(np.sin(2.0 * np.pi * (root_f1_hz * (2.0 + 0.8 * st_prog)) * tr_b) * (2.4 + 1.4 * st_prog))
                        rm_s = butter_filter(rm_s, [140.0 + 260.0 * st_prog, 1400.0], "band", order=2, sr=SR) * np.exp(-tr_b / 0.14)
                        _add_mono(lead_bus, rm_s, idx_syn, amp=0.18 + 0.22 * st_prog, pan=0.0)
                        _add_mono(reverb_send, rm_s, idx_syn, amp=0.35 + 0.45 * st_prog, pan=0.0)

                # 4. 64-STEP CALL-AND-RESPONSE 303 ACID ANTHEM (asynchronous 3-bar & 5-bar analog filter/resonance drift!)
                in_break_tease = ("break" in lname) and (0 <= local_bar < n_bars)
                outro_acid_ok = ("outro" in lname) and (local_bar < 4)
                d2_acid_spotlight_rest = False
                acid_allowed = ("acid" in layers and (not ("outro" in lname) or outro_acid_ok) and not d2_acid_spotlight_rest) or in_break_tease
                if acid_allowed and not mid_drop_fill_cut:
                    # 100% BIT-EXACT saw_a vs saw_b parity: ALL 4 bars of Short LAYER_04_DROP & Drop 2 & Drop 1 Part B play saw_b!
                    in_short_drop = (is_short_seq and "layer_04" in lname)
                    in_drop1_part_b = ("drop_01" in lname) and (not is_short_seq) and (local_bar >= max(4, n_bars // 2))
                    in_drop2_part_b = is_drop2_sec and (not is_short_seq) and (local_bar >= max(4, n_bars // 2))
                    use_b = (is_drop2_sec or in_short_drop) or in_drop1_part_b
                    cur_pat = acid_pat_b if use_b else acid_pat
                    cur_notes = acid_notes_b if use_b else acid_notes
                    cur_slides = acid_slides_b if use_b else acid_slides
                    cur_acc = acid_accents_b if use_b else acid_accents
                    p_idx = (local_bar * 16 + step) % len(cur_pat)
                    if cur_pat[p_idx]:
                        scale_idx = (cur_notes[p_idx % len(cur_notes)] + deg) % len(bass_scale)
                        # Subtle slow analog LFO micro-pitch drift (+-3.5 cents) kills rigid digital oscillator feel!
                        lfo_cents = 3.5 * np.sin(2.0 * np.pi * ((local_bar * 16 + step) / 96.0))
                        f_ac = bass_scale[scale_idx] * (2.0 ** (lfo_cents / 1200.0))
                        is_acc = False if (in_break_tease and local_bar < 8) else bool(cur_acc[p_idx % len(cur_acc)])
                        is_sl = bool(cur_slides[p_idx % len(cur_slides)])
                        bar_pos_4 = local_bar % 4
                        phrase_16 = (local_bar // 4) % 4
                        # TRUE 16-Bar Evolving Singing Berlin 303 Acid Hook (KEEP expressive liquid 303 glides right from Bar 0 of Drop 1!):
                        if not in_break_tease and not outro_acid_ok and ("drop" in lname or "build" in lname):
                            if phrase_16 == 0 and bar_pos_4 == 3 and step == 12:
                                # Bar-4 singing fifth/octave melodic turnaround right in Phrase 0!
                                f_ac = bass_scale[7 % len(bass_scale)]
                                is_acc = True
                                is_sl = True
                            elif phrase_16 == 1 and bar_pos_4 == 3 and step == 11:
                                # Syncopated 5th harmonic pull (C2) — melodic variation
                                f_ac = bass_scale[4 % len(bass_scale)]
                                is_acc = True
                            elif phrase_16 == 2 and bar_pos_4 == 1 and step == 7:
                                # Dark Ab1 -> Gb1 Phrygian modal pull
                                f_ac = bass_scale[2 % len(bass_scale)]
                                is_sl = True
                            elif phrase_16 == 3 and local_bar % 16 == 14 and step == 11:
                                # 16-bar phrase climax lift right before the Bar-16 turnaround fill!
                                f_ac = f_ac * 2.0
                                is_acc = True
                                is_sl = False
                        tease_prog = (local_bar * 16 + step) / max(1.0, n_bars * 16.0) if in_break_tease else 1.0
                        # Multi-scale organic 3-bar/7-bar irrational filter & resonance modulation (zero cloned 4-bar phrases!)
                        phrase_cut_curve = (0.86, 1.02, 1.15, 1.24)[phrase_16] if ("drop" in lname) else 1.0
                        mod_async = (0.86 + 0.18 * np.sin(2.0 * np.pi * ((local_bar * 16 + step) / 48.0)) + 0.14 * np.cos(2.0 * np.pi * ((local_bar * 16 + step) / 112.0))) * phrase_cut_curve
                        part_b_ramp = 1.0 + 0.34 * ((local_bar - n_bars // 2) / max(1.0, float(n_bars // 2))) if (in_drop1_part_b or in_drop2_part_b) else 1.0
                        cut_boost = (1.24 if (is_drop2_sec or in_short_drop) else (1.14 if use_b else 1.04)) * part_b_ramp * (mod_async if ("drop" in lname or "layer_04" in lname) else 1.0)
                        q_mod = 0.78 * np.sin(2.0 * np.pi * ((local_bar * 16 + step) / 112.0)) + 0.35 * np.cos(2.0 * np.pi * (local_bar / 5.0)) if ("drop" in lname or "layer_04" in lname) else 0.0
                        # Strict Call-and-Response separation in DROP_02 & Short DROP:
                        # Call Bars (0, 2): Monumental War-Horn owns the mids while 303 Acid drops deep (-14 dB / dark 0.36x cutoff) out of the way!
                        # Response Bars (1, 3): War-Horn rests completely while screaming 303 Acid + Forged Steel Anvil roar at 1.15x!
                        is_call_bar = (is_drop2_sec or ("layer_04" in lname)) and (bar_pos_4 in (0, 2))
                        call_cut_sc = 0.36 if is_call_bar else 1.08
                        resp_duck = 0.20 if is_call_bar else 1.14
                        outro_decay = max(0.32, 1.0 - (local_bar / 4.5)) if outro_acid_ok else 1.0
                        build_lift = 1.62 if "layer_03" in lname else (1.42 if "layer_02" in lname else 1.0)
                        # Expressive 303 Bar-4 octave climax opening up to ~4.0 kHz (Q=5.4) + +/-16% organic groove velocity & filter breath!
                        acc_open = 1.68 if (is_acc and bar_pos_4 == 3) else (1.32 if is_acc else 1.0)
                        step_vel_groove = (1.0 + 0.16 * np.sin(2.0 * np.pi * (step / 8.0) + local_bar * 0.7)) * (0.86 if (step % 2 == 1 and not is_acc) else 1.06) * float(rng.uniform(0.92, 1.08))
                        bar14_solo_boost = 1.38 if is_mid_drop_bar14_kcut else 1.0
                        short_b4_lift = 1.24 if (in_short_drop and local_bar >= 4) else 1.0
                        acid_events.append({
                            "idx": idx_syn,
                            "freq": f_ac * (2.0 if (in_short_drop and local_bar == 4 and step in (0, 3, 6)) else 1.0),
                            "slide": is_sl,
                            "accent": is_acc or is_mid_drop_bar14_kcut,
                            "cutoff": (340.0 + 1580.0 * (tease_prog ** 1.35)) if in_break_tease else min(4350.0, cur_cut * cut_boost * acc_open * call_cut_sc * bar14_solo_boost * short_b4_lift * float(rng.uniform(0.94, 1.07))),
                            "q": (3.8 + 2.4 * tease_prog) if in_break_tease else (q_outro if outro_acid_ok else float(np.clip(res_q + q_mod + (0.95 if is_acc else 0.0) + (0.45 if is_mid_drop_bar14_kcut else 0.0) + (0.25 if (is_drop2_sec or in_short_drop) else 0.0), 2.5, 6.2))),
                            "amp": (0.24 + 0.34 * tease_prog) if in_break_tease else (1.06 * step_vel_groove * build_lift * resp_duck * outro_decay * (1.14 if (is_drop2_sec or in_short_drop or in_drop1_part_b) else 1.0) * energy),
                        })
                        if not in_break_tease:
                            bar_trigger_masks[bar, step] = 1

                # 5. ICONIC SINGING LEGATO 8-BAR WAREHOUSE ANTHEM HOOK (teased Bars 12-15 of Breakdown -> FULL BRIGHT PAYOFF AT DROP 2 BAR 0!)
                in_drop1_hoover_tease = ("drop_01" in lname and not is_short_seq and local_bar >= 16 and local_bar % 4 == 0)
                in_break_anthem_tease = ("break" in lname and not is_short_seq and 12 <= local_bar < 16)
                in_short_build_tease = (is_short_seq and "layer_03" in lname and local_bar == 1)
                hoover_active = ("lead" in layers) or in_break_anthem_tease or in_drop1_hoover_tease or in_short_build_tease
                if subgenre == "industrial_hard":
                    # ICONIC SINGING 4-BAR / 8-BAR INDUSTRIAL RAVE ANTHEM HOOK (E Harmonic Minor: E -> G -> F# -> B / E -> C -> B -> D# -> E!)
                    if is_short_seq and ("layer_04" in lname or in_short_build_tease):
                        is_short_clx = ("layer_04" in lname) and (local_bar >= 4)
                        if not is_short_clx:
                            hoover_events = {
                                (0, 0):  (0, 4.8, False, True),   # E4~~~~ swooping rave anthem call!
                                (0, 6):  (2, 3.4, False, False),  # G4~~~ dark minor 3rd lift
                                (0, 10): (4, 4.4, False, False),  # B4~~~~ power fifth tail + breathing rest!
                                (1, 0):  (0, 4.6, False, True),   # Short Build bar-2 filtered anthem tease
                                (1, 8):  (6, 4.2, False, False),  # D#5~~~ leading-tone tension!
                                (2, 0):  (5, 4.6, False, True),   # C5~~~~ ominous b6 hook peak!
                                (2, 6):  (4, 3.4, False, False),  # B4~~~ tension pull
                                (2, 10): (6, 4.4, False, False),  # D#5~~~ magnetic leading tone into E!
                            }
                        else:
                            # Bar 4+ (12.8s) SHORT CLIMAX TWIST: Soaring +12st octave anthem payoff for >100% replay loops!
                            hoover_events = {
                                (0, 0):  (7, 4.8, False, True),   # E5~~~~ soaring octave hook!
                                (0, 6):  (9, 3.4, False, False),  # G5~~~ peak minor 3rd!
                                (0, 10): (11, 4.4, False, False), # B5~~~~ huge rave lift!
                                (2, 0):  (12, 4.6, False, True),  # C6~~~~ maximum climax b6!
                                (2, 6):  (11, 3.4, False, False), # B5~~~
                                (2, 10): (13, 4.4, False, False), # D#6 -> resolves straight back to E!
                            }
                        hv_key = (local_bar % 4, step) if not in_short_build_tease else (1, step)
                    elif in_drop1_hoover_tease or in_break_anthem_tease:
                        hoover_events = {
                            (0, 0):  (0, 4.8, False, True),
                            (0, 6):  (2, 3.4, False, False),
                            (0, 10): (4, 4.4, False, False),
                            (2, 0):  (5, 4.6, False, True),
                            (2, 6):  (4, 3.4, False, False),
                            (2, 10): (6, 4.4, False, False),
                        }
                        hv_key = (local_bar % 4, step)
                    else:
                        is_d2_b_phrase = is_drop2_sec and (not is_short_seq) and (local_bar >= 16)
                        if not is_d2_b_phrase:
                            # Unforgettable 8-bar E Harmonic Minor Rave Anthem (Call bars 0/2/4/6 with 1.5-beat rests!)
                            hoover_events = {
                                (0, 0):  (0, 4.8, False, True),   # Bar 1: E4~~~~ -> G4 -> B4~~~~
                                (0, 6):  (2, 3.4, False, False),
                                (0, 10): (4, 4.4, False, False),
                                (2, 0):  (5, 4.6, False, True),   # Bar 3: C5~~~~ -> B4 -> D#5~~~~
                                (2, 6):  (4, 3.4, False, False),
                                (2, 10): (6, 4.4, False, False),
                                (4, 0):  (7, 4.8, False, True),   # Bar 5: E5~~~~ -> C5 -> B4~~~~
                                (4, 6):  (5, 3.4, False, False),
                                (4, 10): (4, 4.4, False, False),
                                (6, 0):  (6, 4.6, False, True),   # Bar 7: D#5~~~ -> E5 -> B4~~~
                                (6, 6):  (7, 3.4, False, False),
                                (6, 10): (4, 3.8, False, False),
                            }
                            hv_key = (local_bar % 8, step)
                        else:
                            # Post-fakeout 8-bar +12st Octave Overload Anthem Arc!
                            hoover_events = {
                                (0, 0):  (7, 4.8, False, True),
                                (0, 6):  (9, 3.4, False, False),
                                (0, 10): (11, 4.4, False, False),
                                (2, 0):  (12, 4.6, False, True),
                                (2, 6):  (11, 3.4, False, False),
                                (2, 10): (13, 4.4, False, False),
                                (4, 0):  (14, 4.8, False, True),
                                (4, 6):  (12, 3.4, False, False),
                                (4, 10): (11, 4.4, False, False),
                                (6, 0):  (13, 4.6, False, True),
                                (6, 6):  (14, 3.4, False, False),
                                (6, 10): (11, 3.8, False, False),
                            }
                            hv_key = (local_bar % 8, step)
                elif is_short_seq and ("layer_04" in lname or in_short_build_tease):
                    # Iconic singing 4-note Berlin anthem hook (long singing sustained tones -> unforgettable after 1 listen!)
                    hoover_events = {
                        (0, 0):  (0, 5.2, False, True),   # F4~~~~~ soaring signature root!
                        (0, 6):  (5, 3.8, False, False),  # Db5~~~~ iconic minor-6th earworm leap!
                        (0, 10): (4, 5.4, False, False),  # C5~~~~~ resolute anthem tail!
                        (1, 0):  (0, 4.6, False, True),   # Short Build bar-2 filtered anthem tease!
                        (1, 6):  (5, 3.4, False, False),
                        (2, 0):  (7, 5.2, False, True),   # F5~~~~~ soaring peak octave!
                        (2, 6):  (5, 3.6, False, False),  # Db5~~~~ Phrygian pull
                        (2, 10): (4, 3.4, False, False),  # C5~~~ melodic cascade
                        (2, 13): (1, 3.2, False, False),  # Gb4~~~ resolves back to F!
                    }
                    hv_key = (local_bar % 4, step) if not in_short_build_tease else (1, step)
                elif in_drop1_hoover_tease or in_break_anthem_tease:
                    # Tease bandpassed F4 -> Db5 -> C5 signature motif in Drop 1 Part B & final 4 bars of Breakdown (1:58-2:05)!
                    hoover_events = {
                        (0, 0):  (0, 5.2, False, True),
                        (0, 6):  (5, 3.8, False, False),
                        (0, 10): (4, 5.4, False, False),
                        (2, 0):  (7, 4.8, False, True),
                        (2, 6):  (5, 3.6, False, False),
                        (2, 10): (4, 5.0, False, False),
                    }
                    hv_key = (local_bar % 4, step)
                else:
                    # FULL BRIGHT SOARING ANTHEM RIGHT ON DROP 2 BEAT 1 (Bar 0 = 2:05.2!) + OCTAVE HARMONY ESCALATION AT BAR 16 (2:33.0)!
                    is_d2_b_phrase = is_drop2_sec and (not is_short_seq) and (local_bar >= 16)
                    if not is_d2_b_phrase:
                        hoover_events = {
                            (0, 0):  (0, 5.2, False, True),   # Bar 1 (2:05.2 Beat 1!): F4~~~~ -> Db5 -> C5~~~
                            (0, 6):  (5, 3.8, False, False),
                            (0, 10): (4, 5.2, False, False),
                            (2, 0):  (7, 5.0, False, True),   # Bar 3 (Response): F5~~~~ -> Db5 -> C5 -> Gb4~~~ (unforgettable 4-bar hook!)
                            (2, 6):  (5, 3.4, False, False),
                            (2, 10): (4, 3.4, False, False),
                            (2, 13): (1, 3.4, False, False),
                        }
                        hv_key = (local_bar % 4, step)
                    else:
                        hoover_events = {
                            (0, 0):  (7, 5.2, False, True),   # Bar 17 (2:33.0 Climax!): F5~~~~~ -> Gb5 -> F5~~~
                            (0, 6):  (8, 3.8, False, False),
                            (0, 10): (7, 5.4, False, True),
                            (2, 0):  (8, 5.0, False, True),   # Bar 19 (Peak Answer): Gb5~~~~ -> F5 -> Db5 -> C5 -> F4!
                            (2, 6):  (7, 3.4, False, False),
                            (2, 10): (5, 3.4, False, False),
                            (2, 13): (4, 3.4, False, False),
                        }
                        hv_key = (local_bar % 4, step)
                if hoover_active and not mid_drop_fill_cut and hv_key in hoover_events:
                    d_to, dur_st, is_tri, is_ds = hoover_events[hv_key]
                    is_d2_climax = (is_drop2_sec and not is_short_seq and local_bar >= 16)
                    is_d2_final8 = (is_drop2_sec and not is_short_seq and local_bar >= 24)
                    oct_m = 1.0
                    hv_bar_lfo = 0.96 + 0.34 * (0.5 + 0.5 * np.sin(2.0 * np.pi * (local_bar / 8.0))) * (1.14 if is_d2_climax else 1.0)
                    hv_n = int(step_dur * dur_st * SR)
                    # IMMEDIATE bright singing lead cutoff >= 1650 Hz RIGHT AT DROP 2 BEAT 1 (NEVER buried until 2:33!)
                    hv_cut = 1350.0 if (in_break_anthem_tease or in_drop1_hoover_tease) else max(1650.0, cur_cut * (1.42 if is_d2_climax else 1.38))
                    hv_st = _synth_iron_hoover_hit(d_to, hv_n, cur_cut=hv_cut, oct_mult=oct_m, tritone=is_tri, down_settle=is_ds, bar_lfo=hv_bar_lfo)
                    if is_drop2_sec or (is_short_seq and "layer_04" in lname):
                        # Bold soaring +12st octave layer RIGHT FROM DROP 2 BAR 0 (0.76 -> 0.88 in Part B!)
                        hv_hi = _synth_iron_hoover_hit(d_to, hv_n, cur_cut=hv_cut * (1.40 if is_d2_climax else 1.32), oct_mult=2.0, tritone=is_tri, down_settle=False, bar_lfo=hv_bar_lfo)
                        hv_hi = butter_filter(hv_hi, [900.0, 4600.0], "band", order=3, sr=SR)
                        hv_hi = allpass_decorrelate_stereo(hv_hi, width=0.28, sr=SR)
                        hv_st = hv_st + hv_hi * (0.86 if is_d2_final8 else (0.80 if is_d2_climax else 0.72))
                    if in_break_anthem_tease or in_drop1_hoover_tease:
                        hv_st = butter_filter(hv_st, [520.0, 2450.0], "band", order=3, sr=SR)
                    hv_amp = (0.94 if in_break_anthem_tease else (0.94 if in_drop1_hoover_tease else (1.82 if (is_drop2_sec or "layer_04" in lname) else 0.85))) * energy
                    _add_stereo(lead_bus, hv_st, idx_syn, amp=hv_amp)
                    # Extra wide ping-pong dub-delay throw on phrase tails + final bars into Outro!
                    is_d2_exit_bar = is_drop2_sec and (not is_short_seq) and (local_bar >= n_bars - 2)
                    dub_throw = 2.40 if is_d2_exit_bar else (1.95 if (is_d2_climax and (local_bar % 4 == 2) and step >= 10) else (1.45 if in_break_anthem_tease else 1.38))
                    _add_stereo(delay_send, hv_st, idx_syn, amp=hv_amp * dub_throw)
                    _add_stereo(reverb_send, hv_st, idx_syn, amp=hv_amp * (2.40 if is_d2_exit_bar else (1.72 if is_d2_climax else 1.50)))
                    # Dynamic foreground carve: duck acid -8.4 dB whenever Hoover anthem fires so ZERO 600-1600 Hz mud!
                    hv_end = min(total_samples, idx_syn + hv_n)
                    lead_duck_acid[idx_syn:hv_end] = np.minimum(lead_duck_acid[idx_syn:hv_end], 0.38)
                elif "lead" in layers and is_fakeout_bar and step in (0, 6, 10):
                    hv_fk = _synth_iron_hoover_hit(0 if step == 0 else (1 if step == 6 else 4), int(step_dur * 4.2 * SR), cur_cut=cur_cut * 1.25, oct_mult=0.5, tritone=(step == 6), down_settle=(step == 0))
                    _add_stereo(lead_bus, hv_fk, idx_syn, amp=0.78 * energy)
                    _add_stereo(reverb_send, hv_fk, idx_syn, amp=1.15 * energy)

                # 6. 100% DIATONIC WAREHOUSE STABS (cleanly hands off to iron_chord in Drop 1 Part B -> 100% code/layer parity!)
                short_build_stab = ("layer_03" in lname and step in (0, 3, 6, 8, 11, 14))
                drop1_part_b_mute_stab = ("drop_01" in lname and not is_short_seq and local_bar >= (n_bars // 2))
                if "stab" in layers and not drop1_part_b_mute_stab and (short_build_stab or (bar % 2 == 0 and step == 3) or (bar % 2 == 1 and step == 10)):
                    s_n = int(0.32 * SR)
                    st = _synth_diatonic_chord(deg, (0, 2, 4), s_n, detune_cents=20.0, octave_mult=0.5)
                    st = butter_filter(st, 280.0 if short_build_stab else 240.0, "high", order=4 if short_build_stab else 3, sr=SR)
                    if short_build_stab:
                        st = peaking_eq(st, 200.0, -4.5, q=1.1, sr=SR)
                    st[:, 0] = resonant_lpf_env(st[:, 0], 340.0, min(4200.0, cur_cut * 1.9), 280.0, 0.005, q=2.0, sr=SR)
                    st[:, 1] = resonant_lpf_env(st[:, 1], 360.0, min(4400.0, cur_cut * 1.9), 300.0, 0.005, q=2.0, sr=SR)
                    env = (1.0 - np.exp(-np.arange(s_n) / (0.004 * SR))) * np.exp(-np.arange(s_n) / (0.115 * SR))
                    st = allpass_decorrelate_stereo(st * env[:, None], width=0.34, sr=SR)
                    s_amp = (0.58 if short_build_stab else 0.44) * energy
                    _add_stereo(lead_bus, st, idx_syn, amp=s_amp)
                    _add_stereo(delay_send, st, idx_syn, amp=s_amp * 0.65)
                    _add_stereo(reverb_send, st, idx_syn, amp=s_amp * 0.60)

                # IRON_CHORD: Foreshadowed right from Breakdown Bar 0 (0,2,4,6,8) & DROP_01 Part B + Strict Response Bars (1 & 3) in DROP_02 & Short!
                break_echo_iron = ("break" in lname and local_bar in (0, 2, 4, 6, 8) and step in (2, 10))
                drop1_part_b_iron = ("drop_01" in lname and local_bar >= (n_bars // 2) and local_bar % 4 in (1, 3) and step in (2, 11))
                # In DROP_02 & LAYER_04_DROP, iron_chord fires strictly in Response bars (1 & 3) — NEVER colliding with Hoover Call bars (0 & 2)!
                iron_pocket = (not (is_drop2_sec or ("layer_04" in lname) or ("drop_01" in lname))) or ((is_drop2_sec or "layer_04" in lname) and (local_bar % 4 in (1, 3))) or is_fakeout_bar
                if ("iron_chord" in layers and ((iron_pocket and step in (2, 11)) or drop1_part_b_iron)) or break_echo_iron:
                    ic_n = int(0.38 * SR)
                    is_tension_hit = (local_bar % 4 == 2 and step == 11) or is_fakeout_bar
                    ic_base = 1 if is_tension_hit else (4 if ((local_bar % 4 == 2 and step == 2) or (drop1_part_b_iron and local_bar >= 24)) else 0)
                    ic_intervals = (0, 4, 7, 10) if drop1_part_b_iron else ((0, 3, 7, 10) if (is_drop2_sec and local_bar >= 16) else (0, 2, 4, 6))
                    ic = _synth_diatonic_chord(ic_base, ic_intervals, ic_n, detune_cents=24.0, octave_mult=0.5)
                    ic = soft_clip(ic, drive=2.3, sr=SR, oversample=2)
                    if break_echo_iron:
                        ic = butter_filter(ic, [420.0, 2900.0], "band", order=3, sr=SR)
                    else:
                        ic = butter_filter(ic, 260.0, "high", order=4, sr=SR)
                        ic = butter_filter(ic, 5200.0, "low", order=2, sr=SR)
                    ic = peaking_eq(ic, 240.0, -2.8, q=1.2, sr=SR)
                    ic = peaking_eq(ic, 500.0, -2.4, q=1.5, sr=SR)   # carve 500 Hz midrange mud cleanly!
                    ic = peaking_eq(ic, 1400.0, -2.6, q=1.1, sr=SR)  # carve 1k-2.5kHz midrange wall so Hoover & kick snap cut cleanly!
                    ic = peaking_eq(ic, 2320.0, -2.2, q=3.5, sr=SR)  # notch 2.32 kHz metallic spike!
                    ic = peaking_eq(ic, 3150.0, -2.2, q=2.2, sr=SR)  # tame 3.15 kHz metallic fatigue!
                    t_ic = np.arange(ic_n, dtype=np.float64) / SR
                    ic_tau = 0.17 if (is_fakeout_bar or break_echo_iron) else 0.13
                    ic_env = (1.0 - np.exp(-t_ic / 0.0025)) * np.exp(-t_ic / ic_tau)
                    ic = allpass_decorrelate_stereo(ic * ic_env[:, None], width=0.58, sr=SR)
                    # Balanced mono-safe stereo spread on iron_chord
                    ic_m = 0.5 * (ic[:, 0] + ic[:, 1])
                    ic_s = 0.5 * (ic[:, 0] - ic[:, 1])
                    ic_s = high_shelf_eq(ic_s, freq_hz=650.0, gain_db=+1.0, q=0.70, sr=SR)
                    ic = np.column_stack([ic_m + ic_s, ic_m - ic_s])
                    ic_amp = 0.46 if break_echo_iron else ((0.64 if is_fakeout_bar else (0.68 if drop1_part_b_iron else 0.54)) * energy)
                    _add_stereo(lead_bus, ic, idx_syn, amp=ic_amp)
                    _add_stereo(delay_send, ic, idx_syn, amp=ic_amp * (0.95 if break_echo_iron else 0.78))
                    _add_stereo(reverb_send, ic, idx_syn, amp=ic_amp * (1.05 if break_echo_iron else 0.92))
                    ic_end = min(total_samples, idx_syn + int(0.18 * SR))
                    lead_duck_acid[idx_syn:ic_end] = np.minimum(lead_duck_acid[idx_syn:ic_end], 0.55)

                if "laser" in layers and ((local_bar == 0 and step == 0) or (local_bar % 4 == 3 and step in (12, 15))):
                    pan = -0.50 if step % 2 == 0 else 0.50
                    _add_mono(fx_bus, laser_hit, idx_perc, amp=0.24 * energy, pan=pan)
                    _add_mono(delay_send, laser_hit, idx_perc, amp=0.28 * energy, pan=-pan)

        cur_bar += n_bars

    # VOICE-LEVEL OPEN-HAT CHOKING (truncates each open-hat voice individually at NEXT closed hat!)
    choke_arr = np.sort(np.array(choke_indices, dtype=np.int64)) if choke_indices else np.empty(0, dtype=np.int64)
    choke_fade_n = int(0.006 * SR)
    for oh_start, oh_sig, oh_amp in open_hat_hits:
        v_sig = oh_sig.copy()
        if len(choke_arr) > 0:
            pos = int(np.searchsorted(choke_arr, oh_start + 120, side="right"))
            if pos < len(choke_arr):
                cut_rel = int(choke_arr[pos] - oh_start)
                if 0 < cut_rel < len(v_sig):
                    f_end = min(len(v_sig), cut_rel + choke_fade_n)
                    v_sig[cut_rel:f_end] *= np.linspace(1.0, 0.0, f_end - cut_rel)[:, None]
                    v_sig[f_end:] = 0.0
        _add_stereo(drums_bus, v_sig, oh_start, amp=oh_amp)

    # 4x-Oversampled Numba ZDF Diode Ladder 303 Acid + Subtle Stereo Micro-Delay Movement (lush, never dry/nasal!)
    acid_mono, _, _ = _render_acid_303_zdf(
        acid_events,
        total_samples,
        step_dur,
        drive=float(acid_cfg.get("drive", 2.3)),
        square_mix=float(acid_cfg.get("square_mix", 0.18)),
    )
    acid_mono *= lead_duck_acid
    acid_bus = allpass_decorrelate_stereo(np.column_stack([acid_mono, acid_mono]), width=0.38, sr=SR)
    # Subtle 5ms L / 9ms R stereo micro-delay spread (lush width with solid midrange mono correlation!)
    d_l, d_r = int(0.005 * SR), int(0.009 * SR)
    acid_micro = np.zeros_like(acid_bus)
    if total_samples > d_r:
        acid_micro[d_l:, 0] = acid_bus[:-d_l, 0]
        acid_micro[d_r:, 1] = acid_bus[:-d_r, 1]
    acid_bus = acid_bus + butter_filter(acid_micro, [380.0, 4600.0], "band", order=2, sr=SR) * 0.12
    # Section-specific cleanups:
    # 1. Short LAYER_03_BUILD: HPF acid @ 220 Hz, notch narrowband 2051/2666 Hz (-4.5 dB, Q=4.0), clip drums @ -7.0 dBFS!
    # 2. DROP_02 & Short LAYER_04_DROP: carve -2.2 dB @ 340 Hz (Q=1.2) on synth buses (eliminates 250-500 Hz buildup!)
    from .dsp.kernels import soft_clip_knee_stereo
    for sm in sections_meta:
        sm_nl = sm["name"].lower()
        s_0, s_1 = int(sm["start_sec"] * SR), min(total_samples, int(sm["end_sec"] * SR))
        if s_1 <= s_0 + 256:
            continue
        if "layer_03" in sm_nl:
            # Clean Short Build staging: sweeping HPF 220->380 Hz + -4.8 dB @ 285 Hz kills boxy bulge; strict pre-master peak control (ZERO post-clip boost!)
            for b_ref in (acid_bus, lead_bus, pad_bus, drums_bus):
                b_ref[s_0:s_1] = sweeping_hpf(b_ref[s_0:s_1], 220.0, 380.0, sr=SR)
            for b_ref in (acid_bus, lead_bus, pad_bus):
                b_ref[s_0:s_1] = peaking_eq(b_ref[s_0:s_1], freq_hz=285.0, gain_db=-4.8, q=1.30, sr=SR)
                b_ref[s_0:s_1] = peaking_eq(b_ref[s_0:s_1], freq_hz=720.0, gain_db=-2.6, q=0.90, sr=SR)
                b_ref[s_0:s_1] = peaking_eq(b_ref[s_0:s_1], freq_hz=3600.0, gain_db=-2.2, q=1.30, sr=SR)
            for b_ref in (drums_bus, fx_bus):
                b_ref[s_0:s_1] = peaking_eq(b_ref[s_0:s_1], freq_hz=3600.0, gain_db=-1.8, q=1.30, sr=SR)
                b_ref[s_0:s_1] = high_shelf_eq(b_ref[s_0:s_1], freq_hz=7500.0, gain_db=-1.2, q=0.72, sr=SR)
            for b_ref in (drums_bus, lead_bus, fx_bus):
                seg_n = peaking_eq(b_ref[s_0:s_1], freq_hz=2051.0, gain_db=-3.8, q=4.0, sr=SR)
                seg_n = peaking_eq(seg_n, freq_hz=2666.0, gain_db=-3.8, q=4.0, sr=SR)
                b_ref[s_0:s_1] = seg_n
            drums_bus[s_0:s_1] = butter_filter(drums_bus[s_0:s_1], 11000.0, "low", order=2, sr=SR)
            drums_bus[s_0:s_1] = soft_clip_knee_stereo(drums_bus[s_0:s_1], 10.0 ** (-11.8 / 20.0), knee_db=4.5)
            fx_bus[s_0:s_1] = butter_filter(fx_bus[s_0:s_1], 11000.0, "low", order=2, sr=SR)
            fx_bus[s_0:s_1] = soft_clip_knee_stereo(fx_bus[s_0:s_1], 10.0 ** (-11.5 / 20.0), knee_db=4.5)
            lead_bus[s_0:s_1] = soft_clip_knee_stereo(lead_bus[s_0:s_1], 10.0 ** (-10.8 / 20.0), knee_db=3.5)
        elif "build" in sm_nl and not is_short_seq:
            # Smooth build-fill transient spikes cleanly (< 0.35 sample-diff!)
            drums_bus[s_0:s_1] = butter_filter(drums_bus[s_0:s_1], 11500.0, "low", order=2, sr=SR)
            drums_bus[s_0:s_1] = soft_clip_knee_stereo(drums_bus[s_0:s_1], 10.0 ** (-11.2 / 20.0), knee_db=4.5)
            fx_bus[s_0:s_1] = soft_clip_knee_stereo(fx_bus[s_0:s_1], 10.0 ** (-11.2 / 20.0), knee_db=4.5)
            # Clean Breakdown 310/492/621/853 Hz resonances + symmetrical L/R balance!
            for b_ref in (acid_bus, lead_bus, pad_bus):
                b_ref[s_0:s_1] = peaking_eq(b_ref[s_0:s_1], freq_hz=310.5, gain_db=-3.8, q=3.5, sr=SR)
                b_ref[s_0:s_1] = peaking_eq(b_ref[s_0:s_1], freq_hz=492.2, gain_db=-3.8, q=4.0, sr=SR)
                b_ref[s_0:s_1] = peaking_eq(b_ref[s_0:s_1], freq_hz=621.0, gain_db=-4.2, q=5.5, sr=SR)
                b_ref[s_0:s_1] = peaking_eq(b_ref[s_0:s_1], freq_hz=853.0, gain_db=-3.2, q=4.5, sr=SR)
                b_ref[s_0:s_1] = peaking_eq(b_ref[s_0:s_1], freq_hz=360.0, gain_db=-2.8, q=1.2, sr=SR)
                b_ref[s_0:s_1] = peaking_eq(b_ref[s_0:s_1], freq_hz=3023.0, gain_db=-4.2, q=3.6, sr=SR)
                b_ref[s_0:s_1] = peaking_eq(b_ref[s_0:s_1], freq_hz=2320.0, gain_db=-3.2, q=3.6, sr=SR)
                b_ref[s_0:s_1] = peaking_eq(b_ref[s_0:s_1], freq_hz=1406.0, gain_db=-2.4, q=2.5, sr=SR)
                # Equalize Breakdown L/R RMS within +/-0.1 dB (kills 1.34 dB cross-band tilt!)
                seg_lr = b_ref[s_0:s_1]
                rl_l = float(np.sqrt(np.mean(seg_lr[:, 0] ** 2))) + 1e-9
                rl_r = float(np.sqrt(np.mean(seg_lr[:, 1] ** 2))) + 1e-9
                rl_avg = 0.5 * (rl_l + rl_r)
                if rl_avg > 1e-5:
                    seg_lr[:, 0] *= float(np.clip(rl_avg / rl_l, 0.80, 1.25))
                    seg_lr[:, 1] *= float(np.clip(rl_avg / rl_r, 0.80, 1.25))
            bass_bus[s_0:s_1] = peaking_eq(bass_bus[s_0:s_1], freq_hz=350.0, gain_db=-2.6, q=1.2, sr=SR)
            lead_bus[s_0:s_1] = soft_clip_knee_stereo(lead_bus[s_0:s_1], 10.0 ** (-10.5 / 20.0), knee_db=3.0)
            drums_bus[s_0:s_1] = butter_filter(drums_bus[s_0:s_1], 11000.0, "low", order=2, sr=SR)
            drums_bus[s_0:s_1] = soft_clip_knee_stereo(drums_bus[s_0:s_1], 10.0 ** (-11.5 / 20.0), knee_db=4.0)
        elif "drop_02" in sm_nl or "layer_04" in sm_nl:
            # Carve Drop 2 & Short L4 600-1600 Hz midrange stack (640/990/1240/1559 Hz) cleanly so sub-to-mid punch shines!
            pad_bus[s_0:s_1] = peaking_eq(pad_bus[s_0:s_1], freq_hz=240.0, gain_db=-2.6, q=1.2, sr=SR)
            for _bm in (acid_bus, lead_bus):
                _bm[s_0:s_1] = peaking_eq(_bm[s_0:s_1], freq_hz=220.0, gain_db=-2.4, q=1.3, sr=SR)
                _bm[s_0:s_1] = peaking_eq(_bm[s_0:s_1], freq_hz=640.0, gain_db=-3.2, q=2.4, sr=SR)
                _bm[s_0:s_1] = peaking_eq(_bm[s_0:s_1], freq_hz=990.0, gain_db=-3.6, q=2.6, sr=SR)
                _bm[s_0:s_1] = peaking_eq(_bm[s_0:s_1], freq_hz=1240.0, gain_db=-3.4, q=2.6, sr=SR)
                _bm[s_0:s_1] = peaking_eq(_bm[s_0:s_1], freq_hz=1559.0, gain_db=-2.8, q=3.2, sr=SR)
            if "layer_04" in sm_nl:
                for _b4 in (acid_bus, lead_bus):
                    _b4[s_0:s_1] = peaking_eq(_b4[s_0:s_1], freq_hz=782.0, gain_db=-2.8, q=2.8, sr=SR)
                    _b4[s_0:s_1] = peaking_eq(_b4[s_0:s_1], freq_hz=1808.0, gain_db=-2.2, q=3.0, sr=SR)
                acid_bus[s_0:s_1] = peaking_eq(acid_bus[s_0:s_1], freq_hz=551.0, gain_db=-2.6, q=4.5, sr=SR)
                acid_bus[s_0:s_1] = peaking_eq(acid_bus[s_0:s_1], freq_hz=2320.0, gain_db=-2.6, q=3.8, sr=SR)
            # Tighten mid stereo correlation (>= 0.62!) + carve 1.25/3.2 kHz acid pocket during Drop 2/Short Drop
            ac_seg = acid_bus[s_0:s_1]
            ac_seg = peaking_eq(ac_seg, freq_hz=3200.0, gain_db=-2.2, q=1.3, sr=SR)
            am = peaking_eq(0.5 * (ac_seg[:, 0] + ac_seg[:, 1]), freq_hz=1250.0, gain_db=-2.4, q=1.1, sr=SR)
            as_ = 0.5 * (ac_seg[:, 0] - ac_seg[:, 1]) * 0.78
            acid_bus[s_0:s_1] = np.column_stack([am + as_, am - as_])
            ld_seg = lead_bus[s_0:s_1]
            lm = 0.5 * (ld_seg[:, 0] + ld_seg[:, 1])
            ls_ = 0.5 * (ld_seg[:, 0] - ld_seg[:, 1]) * 0.78
            lead_bus[s_0:s_1] = np.column_stack([lm + ls_, lm - ls_])
    # Balanced, non-fatiguing bus sculpting: 185 Hz acid HPF + carve 235/500/980/1400 Hz low-mid mud cleanly!
    acid_bus = butter_filter(acid_bus, 185.0, "high", order=4, sr=SR)
    acid_bus = peaking_eq(acid_bus, freq_hz=235.0, gain_db=-2.8, q=1.2, sr=SR)
    acid_bus = peaking_eq(acid_bus, freq_hz=500.0, gain_db=-1.8, q=1.5, sr=SR)
    acid_bus = peaking_eq(acid_bus, freq_hz=980.0, gain_db=-2.2, q=2.2, sr=SR)
    acid_bus = peaking_eq(acid_bus, freq_hz=1400.0, gain_db=-1.6, q=1.1, sr=SR)
    acid_bus = peaking_eq(acid_bus, freq_hz=3200.0, gain_db=+1.6, q=0.90, sr=SR)
    acid_bus = mono_maker(acid_bus, cutoff_hz=140.0, sr=SR)
    lead_bus = butter_filter(lead_bus, 230.0, "high", order=4, sr=SR)
    lead_bus = peaking_eq(lead_bus, freq_hz=245.0, gain_db=-2.6, q=1.1, sr=SR)
    lead_bus = peaking_eq(lead_bus, freq_hz=521.5, gain_db=-3.0, q=3.5, sr=SR)
    lead_bus = peaking_eq(lead_bus, freq_hz=697.0, gain_db=-2.6, q=3.5, sr=SR)
    lead_bus = peaking_eq(lead_bus, freq_hz=985.0, gain_db=-3.6, q=2.4, sr=SR)
    lead_bus = peaking_eq(lead_bus, freq_hz=1400.0, gain_db=-1.2, q=1.1, sr=SR)
    lead_bus = peaking_eq(lead_bus, freq_hz=2900.0, gain_db=+1.4, q=0.95, sr=SR)
    lead_bus = soft_clip_knee_stereo(lead_bus, 10.0 ** (-5.2 / 20.0), knee_db=3.5)
    # Lush tempo-synced 3/16th ping-pong delay + subtle warehouse space on 303 Acid (kills dry staccato feel!)
    delay_send += acid_bus * 0.44
    reverb_send += acid_bus * 0.22
    for sm in sections_meta:
        if "break" in sm["name"].lower():
            bi0, bi1 = int(sm["start_sec"] * SR), min(total_samples, int(sm["end_sec"] * SR))
            reverb_send[bi0:bi1] += acid_bus[bi0:bi1] * 0.85

    # Tight Offbeat Mono-Coherent Warehouse Sub-Rumble (ZERO 50 Hz mound, ZERO 155 Hz boxiness!)
    rumble_bus = np.zeros((total_samples, 2), dtype=np.float64)
    if np.max(np.abs(rumble_send)) > 1e-6:
        r_ir = _create_mono_rumble_ir(1.00, 2.8, rng)
        r_mono = fftconvolve(rumble_send, r_ir, mode="full")[:total_samples]
        r_mono = butter_filter(r_mono, 96.0, "low", order=4, sr=SR)
        r_mono = soft_clip(r_mono, drive=1.55, sr=SR, oversample=4)
        r_mono = butter_filter(r_mono, 25.0, "high", order=2, sr=SR)
        r_mono = peaking_eq(r_mono, freq_hz=44.0, gain_db=-1.2, q=1.3, sr=SR)
        r_mono = peaking_eq(r_mono, freq_hz=155.0, gain_db=-2.2, q=1.6, sr=SR)
        r_mono = peaking_eq(r_mono, freq_hz=280.0, gain_db=-2.0, q=1.2, sr=SR)
        r_st = np.column_stack([r_mono, r_mono])
        # Breakdown-invariant 92nd-percentile drop-RMS staging!
        r_rms = _percentile_rms_400ms(r_st, sr=SR, pct=92.0)
        r_st = (r_st / r_rms) * (0.146 * float(cfg.get("rumble_level", 0.27)) / 0.27)
        rumble_bus = r_st
    # Kick front-of-mix authority (+2.2 dB @ 80 Hz chest, +1.6 dB @ 3.1 kHz crisp beater snap!) + clean 165/240 Hz pocket!
    kick_bus = peaking_eq(kick_bus, freq_hz=44.0, gain_db=-2.0, q=1.4, sr=SR)
    kick_bus = peaking_eq(kick_bus, freq_hz=80.0, gain_db=+2.2, q=1.15, sr=SR)
    kick_bus = peaking_eq(kick_bus, freq_hz=110.0, gain_db=+1.0, q=1.4, sr=SR)
    kick_bus = peaking_eq(kick_bus, freq_hz=165.0, gain_db=-2.2, q=1.6, sr=SR)
    kick_bus = peaking_eq(kick_bus, freq_hz=245.0, gain_db=-1.8, q=1.4, sr=SR)
    kick_bus = peaking_eq(kick_bus, freq_hz=3100.0, gain_db=+1.6, q=1.8, sr=SR)
    kick_bus = butter_filter(kick_bus, 10500.0, "low", order=2, sr=SR)

    # Pre-Drop Per-Sample SVF HPF Sweep on Kick + Bass + Rumble (60 Hz -> 460 Hz for dramatic Drop 1 lift!)
    for sw0, sw1 in hpf_sweep_ranges:
        if sw1 > sw0 + 256:
            kick_bus[sw0:sw1] = sweeping_hpf(kick_bus[sw0:sw1], 60.0, 460.0, sr=SR)
            bass_bus[sw0:sw1] = sweeping_hpf(bass_bus[sw0:sw1], 60.0, 460.0, sr=SR)
            rumble_bus[sw0:sw1] = sweeping_hpf(rumble_bus[sw0:sw1], 55.0, 440.0, sr=SR)

    # DJ Outro Rumble Strip-Out HPF
    if outro_rumble_hpf_range is not None:
        oh0, oh1 = outro_rumble_hpf_range
        if oh1 > oh0 + 256:
            rumble_bus[oh0:oh1] = sweeping_hpf(rumble_bus[oh0:oh1], 32.0, 260.0, sr=SR)

    # Clean Fakeout Gate on Rumble + Bass (Bar 53 fakeout -> SUB drops cleanly to 0%!)
    rumble_bus *= fakeout_gate[:, None]
    bass_bus *= fakeout_gate[:, None]

    # Split bass_bus via causal minimum-phase LR4 @ 135 Hz + carve 87.9 Hz, 165 Hz & 245 Hz low-mid congestion!
    bass_bus = peaking_eq(bass_bus, freq_hz=87.9, gain_db=-2.2, q=3.5, sr=SR)
    bass_bus = peaking_eq(bass_bus, freq_hz=165.0, gain_db=-3.0, q=1.6, sr=SR)
    bass_bus = peaking_eq(bass_bus, freq_hz=245.0, gain_db=-2.8, q=1.2, sr=SR)
    rumble_bus = peaking_eq(rumble_bus, freq_hz=87.9, gain_db=-1.8, q=3.5, sr=SR)
    rumble_bus = peaking_eq(rumble_bus, freq_hz=165.0, gain_db=-3.0, q=1.6, sr=SR)
    rumble_bus = peaking_eq(rumble_bus, freq_hz=245.0, gain_db=-2.8, q=1.2, sr=SR)
    kick_bus = soft_clip(kick_bus, drive=1.08, sr=SR, oversample=4)
    kick_bus = butter_filter(kick_bus, 16800.0, "low", order=2, sr=SR)
    bass_sub, bass_upper = lr4_split_2band(bass_bus, fc_hz=135.0, sr=SR)
    bass_sub = peaking_eq(bass_sub, freq_hz=max(36.0, root_f1_hz + 3.0), gain_db=-0.8, q=1.6, sr=SR)

    # Non-looping Short closing impact: deliberate reverberant forged-anvil + crash resolution (NO stray full-volume kick chop at 19.20s!)
    if is_short_seq and not has_seamless_loop:
        end_bar_idx = min(total_samples - 1, exact_loop_samples)
        _add_stereo(fx_bus, _fade_in_5ms(anvil_pool[0], 3.0) * 0.70, end_bar_idx, amp=0.52)
        _add_stereo(fx_bus, _fade_in_5ms(crash_hit, 4.0) * 0.42, end_bar_idx, amp=0.36)
        _add_stereo(reverb_send, anvil_pool[0] * 1.10, end_bar_idx, amp=0.82)
        _add_stereo(reverb_send, crash_hit * 0.78, end_bar_idx, amp=0.66)

    # Crisp balanced club cymbal air (air_6000_16000 ~ -3.5 dB rel mid, ZERO veiled roll-off & ZERO 12 kHz fizz!)
    pad_bus = peaking_eq(pad_bus, freq_hz=369.1, gain_db=-1.8, q=3.8, sr=SR)
    pad_bus = peaking_eq(pad_bus, freq_hz=521.5, gain_db=-2.2, q=4.2, sr=SR)
    drums_bus = drums_bus * 0.88
    drums_bus = butter_filter(drums_bus, 170.0, "high", order=3, sr=SR)
    drums_bus = peaking_eq(drums_bus, freq_hz=2320.0, gain_db=-1.4, q=3.2, sr=SR)
    drums_bus = peaking_eq(drums_bus, freq_hz=3850.0, gain_db=+0.6, q=1.2, sr=SR)
    drums_bus = peaking_eq(drums_bus, freq_hz=4957.0, gain_db=-1.6, q=3.8, sr=SR)
    drums_bus = peaking_eq(drums_bus, freq_hz=7793.0, gain_db=-1.6, q=2.8, sr=SR)
    drums_bus = high_shelf_eq(drums_bus, freq_hz=8400.0, gain_db=-1.2, q=0.70, sr=SR)
    drums_bus = peaking_eq(drums_bus, freq_hz=12000.0, gain_db=-1.6, q=1.00, sr=SR)
    drums_bus = soft_clip(drums_bus, drive=1.18, sr=SR, oversample=4)
    drums_bus = soft_clip_knee_stereo(drums_bus, 10.0 ** (-12.0 / 20.0), knee_db=5.0)
    drums_bus = butter_filter(drums_bus, 17400.0, "low", order=2, sr=SR)
    fx_bus = peaking_eq(fx_bus, freq_hz=2320.0, gain_db=-1.4, q=3.2, sr=SR)
    fx_bus = peaking_eq(fx_bus, freq_hz=3850.0, gain_db=+0.6, q=1.2, sr=SR)
    fx_bus = peaking_eq(fx_bus, freq_hz=4957.0, gain_db=-1.6, q=3.8, sr=SR)
    fx_bus = high_shelf_eq(fx_bus, freq_hz=8400.0, gain_db=-1.2, q=0.70, sr=SR)
    fx_bus = soft_clip(fx_bus, drive=1.16, sr=SR, oversample=4)
    fx_bus = soft_clip_knee_stereo(fx_bus, 10.0 ** (-11.8 / 20.0), knee_db=4.8)
    fx_bus = butter_filter(fx_bus, 17400.0, "low", order=2, sr=SR)
    lead_bus = butter_filter(lead_bus, 19400.0, "low", order=2, sr=SR)
    acid_bus = butter_filter(acid_bus, 19400.0, "low", order=2, sr=SR)

    # Spatial Sends (phase-safe Side HPF @ 280 Hz & clamped spatial side -> ZERO negative >300 Hz correlation windows!)
    reverb_send *= reverb_send_env[:, None]
    delay_send *= delay_send_env[:, None]
    reverb_lp_hz = float(cfg.get("reverb_lp", 6000.0))
    reverb_wet = fdn_reverb_8ch(
        reverb_send,
        rt60_sec=3.2,
        hf_damp=None,
        reverb_lp_hz=reverb_lp_hz,
        predelay_ms=16.0,
        mod_depth=2.6,
        sr=SR,
    ) * float(cfg.get("reverb_mix", 0.34))
    # Bandpass reverb return (400-8800 Hz) + clamp Side ratio -> ZERO low-mid mud, ZERO >8 kHz wash, ZERO negative correlation!
    reverb_wet = butter_filter(reverb_wet, [400.0, 8800.0], "band", order=2, sr=SR)
    rv_m = 0.5 * (reverb_wet[:, 0] + reverb_wet[:, 1])
    rv_s = butter_filter(0.5 * (reverb_wet[:, 0] - reverb_wet[:, 1]), 340.0, "high", order=2, sr=SR) * 0.68
    reverb_wet = np.column_stack([rv_m + rv_s, rv_m - rv_s])
    delay_wet = tape_ping_pong_delay(
        delay_send,
        delay_sec=beat_dur * 0.75,
        feedback=0.45,
        lp_hz=3800.0,
        hp_hz=280.0,
        sat_drive=1.32,
        sr=SR,
    ) * float(cfg.get("delay_mix", 0.38))
    dl_m = 0.5 * (delay_wet[:, 0] + delay_wet[:, 1])
    dl_s = butter_filter(0.5 * (delay_wet[:, 0] - delay_wet[:, 1]), 280.0, "high", order=2, sr=SR) * 0.76
    delay_wet = np.column_stack([dl_m + dl_s, dl_m - dl_s])

    # Post-Automation Gain-Staged Stems with TRUE 4x4 Drum/Ride Sidechain Breathing (-5.5 dB kick pump!)
    sub_boost = 0.92 if is_short_seq else 0.90
    drum_pump = 0.44 + 0.56 * sidechain  # Makes 909 hats & ride breathe hypnotically against every 4/4 kick!
    kick_post = kick_bus * sec_gain_env[:, None]
    drums_post = drums_bus * 1.04 * drum_pump[:, None] * sec_gain_env[:, None]
    sub_post = (rumble_bus + bass_sub) * sub_sidechain[:, None] * sec_gain_env[:, None] * sub_boost
    bass_upper_post = bass_upper * sidechain[:, None] * sec_gain_env[:, None]
    # Tighten mid-synth kick ducking so Drop 2 & Short Drop preserve >= 8.6 dB crest & >= 26 dB kick-to-bass modulation!
    synth_sc = np.power(np.clip(sidechain, 0.0, 1.0), 1.58)
    acid_post = acid_bus * synth_sc[:, None] * sec_gain_env[:, None]
    lead_post = (lead_bus + pad_bus) * synth_sc[:, None] * sec_gain_env[:, None]
    fx_post = fx_bus * sidechain[:, None] * sec_gain_env[:, None]

    # delay_wet & reverb_wet sit OUTSIDE sec_gain_env (ZERO double attenuation!)
    mix_clean = kick_post + drums_post + sub_post + bass_upper_post + acid_post + lead_post + fx_post + (reverb_wet + delay_wet) * sidechain[:, None]

    # Precision Mono-Safe Stereo Width Arc & Low-Mid Clarity (ALL section slices 20ms crossfaded -> ZERO 166.957s step jump!)
    for sm in sections_meta:
        sm_l = sm["name"].lower()
        b_i0 = max(0, int(round(sm["start_sec"] * SR)))
        b_i1 = min(total_samples, int(round(sm["end_sec"] * SR)))
        if b_i1 > b_i0 + 256:
            if "init" in sm_l and not is_short_seq:
                seg_i = peaking_eq(mix_clean[b_i0:b_i1], freq_hz=220.0, gain_db=-2.2, q=1.1, sr=SR)
                seg_i = peaking_eq(seg_i, freq_hz=85.0, gain_db=-1.4, q=0.9, sr=SR)
                _blend_slice(mix_clean, b_i0, b_i1, seg_i, xf_ms=25.0)
            elif "build" in sm_l and not is_short_seq:
                seg_b = peaking_eq(mix_clean[b_i0:b_i1], freq_hz=220.0, gain_db=-2.4, q=1.1, sr=SR)
                b_lo, b_hi = lr4_split_2band(seg_b, fc_hz=450.0, sr=SR)
                mid_hi = 0.5 * (b_hi[:, 0] + b_hi[:, 1])
                # Deliberate tension-funnel stereo narrowing (0.78 -> 0.54) right before Drop 1 so Drop 1 explodes WIDE OPEN!
                w_ramp = np.linspace(0.76, 0.54, len(mid_hi))
                side_hi = 0.5 * (b_hi[:, 0] - b_hi[:, 1]) * w_ramp
                _blend_slice(mix_clean, b_i0, b_i1, b_lo + np.column_stack([mid_hi + side_hi, mid_hi - side_hi]), xf_ms=25.0)
            elif "layer_01" in sm_l:
                # Tight focused stereo image (~0.21) on Layer 1 so Layer 2 (hats/clap/perc/acid) expands cleanly outward!
                l1_lo, l1_hi = lr4_split_2band(mix_clean[b_i0:b_i1], fc_hz=360.0, sr=SR)
                mid_hi = 0.5 * (l1_hi[:, 0] + l1_hi[:, 1])
                side_hi = 0.5 * (l1_hi[:, 0] - l1_hi[:, 1]) * 0.56
                _blend_slice(mix_clean, b_i0, b_i1, l1_lo + np.column_stack([mid_hi + side_hi, mid_hi - side_hi]), xf_ms=20.0)
            elif "layer_02" in sm_l:
                # Carve Short L2_RIFF 150-350 Hz bulge (-3.4 dB @ 220 Hz) + expand stereo width above Layer 1 (0.21 -> 0.39)!
                seg_l2 = peaking_eq(mix_clean[b_i0:b_i1], freq_hz=220.0, gain_db=-3.4, q=1.1, sr=SR)
                t_l2 = min(int(0.018 * SR), len(seg_l2) // 8)
                if t_l2 > 8:
                    seg_l2[-t_l2:] *= (0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, t_l2))))[:, None]
                l2_lo, l2_hi = lr4_split_2band(seg_l2, fc_hz=380.0, sr=SR)
                mid_hi = 0.5 * (l2_hi[:, 0] + l2_hi[:, 1])
                side_hi = 0.5 * (l2_hi[:, 0] - l2_hi[:, 1]) * 1.24
                _blend_slice(mix_clean, b_i0, b_i1, l2_lo + np.column_stack([mid_hi + side_hi, mid_hi - side_hi]), xf_ms=25.0)
            elif "layer_03" in sm_l:
                # Driving Short Build (~-16 dBFS tension dip) + narrow slightly before drop so L4 explodes wide!
                seg_l3 = soft_clip_knee_stereo(mix_clean[b_i0:b_i1], 10.0 ** (-10.2 / 20.0), knee_db=3.5)
                f_l3 = min(int(0.028 * SR), len(seg_l3) // 8)
                if f_l3 > 8:
                    seg_l3[:f_l3] *= (0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, f_l3))))[:, None]
                l3_lo, l3_hi = lr4_split_2band(seg_l3, fc_hz=420.0, sr=SR)
                mid_hi = 0.5 * (l3_hi[:, 0] + l3_hi[:, 1])
                side_hi = 0.5 * (l3_hi[:, 0] - l3_hi[:, 1]) * np.linspace(1.06, 0.84, len(mid_hi))
                _blend_slice(mix_clean, b_i0, b_i1, l3_lo + np.column_stack([mid_hi + side_hi, mid_hi - side_hi]), xf_ms=28.0)
            elif "layer_04" in sm_l:
                # Punchy open Short Drop + carved 235/320 Hz low-mid + wide mono-safe stereo expansion (> Layer 3!)
                seg_l4 = peaking_eq(mix_clean[b_i0:b_i1], freq_hz=235.0, gain_db=-2.8, q=1.2, sr=SR)
                seg_l4 = peaking_eq(seg_l4, freq_hz=320.0, gain_db=-1.8, q=1.35, sr=SR)
                seg_l4 = peaking_eq(seg_l4, freq_hz=680.0, gain_db=-1.2, q=1.2, sr=SR)
                l4_lo, l4_hi = lr4_split_2band(seg_l4, fc_hz=360.0, sr=SR)
                mid_hi = 0.5 * (l4_hi[:, 0] + l4_hi[:, 1])
                side_hi = 0.5 * (l4_hi[:, 0] - l4_hi[:, 1]) * 1.18
                _blend_slice(mix_clean, b_i0, b_i1, l4_lo + np.column_stack([mid_hi + side_hi, mid_hi - side_hi]), xf_ms=20.0)
            elif "drop_01" in sm_l:
                # De-mud Drop 01 low-mid (195/260/340 Hz) + explosive mono-safe stereo width above 360 Hz (> Build width!)
                seg_d1 = peaking_eq(mix_clean[b_i0:b_i1], freq_hz=195.0, gain_db=-3.0, q=1.15, sr=SR)
                seg_d1 = peaking_eq(seg_d1, freq_hz=285.0, gain_db=-2.2, q=1.25, sr=SR)
                d1_lo, d1_hi = lr4_split_2band(seg_d1, fc_hz=360.0, sr=SR)
                mid_hi = 0.5 * (d1_hi[:, 0] + d1_hi[:, 1])
                side_hi = 0.5 * (d1_hi[:, 0] - d1_hi[:, 1]) * 1.22
                _blend_slice(mix_clean, b_i0, b_i1, d1_lo + np.column_stack([mid_hi + side_hi, mid_hi - side_hi]), xf_ms=25.0)
            elif "drop_02" in sm_l:
                # Carve Drop 2 150-350 Hz low-mid congestion + crisp +0.8 dB top-end brilliance over Drop 1!
                seg_d2 = peaking_eq(mix_clean[b_i0:b_i1], freq_hz=210.0, gain_db=-2.8, q=1.15, sr=SR)
                seg_d2 = peaking_eq(seg_d2, freq_hz=300.0, gain_db=-2.0, q=1.25, sr=SR)
                seg_d2 = peaking_eq(seg_d2, freq_hz=680.0, gain_db=-1.2, q=1.2, sr=SR)
                seg_d2 = high_shelf_eq(seg_d2, freq_hz=5500.0, gain_db=+0.8, q=0.70, sr=SR)
                d2_lo, d2_hi = lr4_split_2band(seg_d2, fc_hz=360.0, sr=SR)
                mid_hi = 0.5 * (d2_hi[:, 0] + d2_hi[:, 1])
                side_hi = 0.5 * (d2_hi[:, 0] - d2_hi[:, 1]) * 1.16
                _blend_slice(mix_clean, b_i0, b_i1, d2_lo + np.column_stack([mid_hi + side_hi, mid_hi - side_hi]), xf_ms=25.0)
            elif "break" in sm_l:
                # Phase-safe atmospheric Breakdown bloom (hi_corr >= 0.45 -> rich in BOTH stereo and club mono!)
                seg_br = high_shelf_eq(mix_clean[b_i0:b_i1], freq_hz=5500.0, gain_db=+2.0, q=0.70, sr=SR)
                br_lo, br_hi = lr4_split_2band(seg_br, fc_hz=320.0, sr=SR)
                mid_lo = 0.5 * (br_lo[:, 0] + br_lo[:, 1])
                br_lo = np.column_stack([mid_lo, mid_lo])
                mid_hi = 0.5 * (br_hi[:, 0] + br_hi[:, 1])
                side_hi = 0.5 * (br_hi[:, 0] - br_hi[:, 1]) * 1.04
                _blend_slice(mix_clean, b_i0, b_i1, br_lo + np.column_stack([mid_hi + side_hi, mid_hi - side_hi]), xf_ms=25.0)
            elif "outro" in sm_l and not is_short_seq:
                # Balance Outro tonal curve (tame 180-280 Hz boxiness & 7.5 kHz hiss once mid stems drop out!)
                seg_o = peaking_eq(mix_clean[b_i0:b_i1], freq_hz=220.0, gain_db=-2.8, q=1.0, sr=SR)
                seg_o = high_shelf_eq(seg_o, freq_hz=7200.0, gain_db=-3.2, q=0.70, sr=SR)
                _blend_slice(mix_clean, b_i0, b_i1, seg_o, xf_ms=25.0)

    # Decisive Full 1.0-Beat (400ms @ 150 BPM) Pre-Drop Cavernous Vacuum Breath + Lone Metallic Clang!
    breath_n = int(beat_dur * 0.94 * SR)
    for d_idx in pre_drop_breath_indices:
        b0 = max(0, d_idx - breath_n)
        if d_idx > b0 + 64:
            bn = d_idx - b0
            hp_seg = butter_filter(mix_clean[b0:d_idx], 380.0, "high", order=3, sr=SR) * 0.24
            suck_n = _correlated_stereo_noise(bn, rng, width=0.52)
            suck_bp = butter_filter(suck_n, [420.0, 2800.0], "band", order=2, sr=SR)
            suck_env = (0.010 + 0.048 * np.power(np.linspace(0.0, 1.0, bn), 2.4))[:, None]
            # Lone dry metallic anvil clang at midpoint (-200ms) inside vacuum for unmistakable rave detonation!
            vac_clang = np.zeros((bn, 2), dtype=np.float64)
            c_pos = bn // 2
            a_v = _fade_in_5ms(anvil_pool[0], 2.0) * 0.42
            c_end = min(bn, c_pos + len(a_v))
            vac_clang[c_pos:c_end] += a_v[:c_end - c_pos]
            xf_b = min(int(0.014 * SR), bn // 4)
            w_b = np.ones((bn, 1), dtype=np.float64)
            w_b[:xf_b, 0] = np.linspace(0.0, 1.0, xf_b)
            w_b[-xf_b:, 0] = np.linspace(1.0, 0.0, xf_b)
            mix_clean[b0:d_idx] = mix_clean[b0:d_idx] * (1.0 - w_b) + (hp_seg + suck_bp * suck_env + vac_clang) * w_b

    # DJ-Clean Strip-Down Outro: Smooth ZDF LPF + exact 222.609s grid duration (ZERO early truncation!)
    if not is_short_seq and outro_lpf_range is not None:
        o0, o1, oc0, oc1, oq = outro_lpf_range
        o1_end = min(total_samples, exact_loop_samples)
        if o1_end > o0 + 256:
            fc_out = np.geomspace(max(140.0, oc0), max(140.0, oc1), o1_end - o0)
            filt_l = resonant_lpf_curve(mix_clean[o0:o1_end, 0], fc_out, q_curve=oq, sr=SR)
            filt_r = resonant_lpf_curve(mix_clean[o0:o1_end, 1], fc_out, q_curve=oq, sr=SR)
            xf_o = min(int(0.030 * SR), (o1_end - o0) // 4)
            w_o = np.ones(o1_end - o0, dtype=np.float64)
            w_o[:xf_o] = np.linspace(0.0, 1.0, xf_o)
            mix_clean[o0:o1_end, 0] = mix_clean[o0:o1_end, 0] * (1.0 - w_o) + filt_l * w_o
            mix_clean[o0:o1_end, 1] = mix_clean[o0:o1_end, 1] * (1.0 - w_o) + filt_r * w_o
        # Keep exact 128-bar grid duration (222.609s) with zero-click cosine end taper!
        mix_clean = mix_clean[:exact_loop_samples].copy()
        kick_post = kick_post[:exact_loop_samples]
        sub_post = sub_post[:exact_loop_samples]
        bass_upper_post = bass_upper_post[:exact_loop_samples]
        acid_post = acid_post[:exact_loop_samples]
        lead_post = lead_post[:exact_loop_samples]
        fx_post = fx_post[:exact_loop_samples]
        drums_post = drums_post[:exact_loop_samples]
        hud_cutoff_curve = hud_cutoff_curve[:exact_loop_samples]
        hud_q_curve = hud_q_curve[:exact_loop_samples]
        fakeout_sample_mask = fakeout_sample_mask[:exact_loop_samples]
        drop2_sample_mask = drop2_sample_mask[:exact_loop_samples]
        end_t = min(int(0.25 * SR), len(mix_clean) // 8)
        mix_clean[-end_t:] *= (0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, end_t))))[:, None]
    elif has_seamless_loop:
        # TRUE CONTINUOUS BEAT-LOCKED 13.913s SEAMLESS LOOP (circular 1.4s reverb/delay/rumble wrap onto Bar 1 — ZERO 15ms EOF chop!)
        tail_overflow = mix_clean[exact_loop_samples:]
        wrap_n = min(len(tail_overflow), int(1.40 * SR), exact_loop_samples // 2)
        if wrap_n > 32:
            w_decay = np.power(np.linspace(1.0, 0.0, wrap_n), 1.40)[:, None]
            mix_clean[:wrap_n] += tail_overflow[:wrap_n] * w_decay
        mix_clean = mix_clean[:exact_loop_samples].copy()
        kick_post = kick_post[:exact_loop_samples]
        sub_post = sub_post[:exact_loop_samples]
        bass_upper_post = bass_upper_post[:exact_loop_samples]
        acid_post = acid_post[:exact_loop_samples]
        lead_post = lead_post[:exact_loop_samples]
        fx_post = fx_post[:exact_loop_samples]
        drums_post = drums_post[:exact_loop_samples]
        hud_cutoff_curve = hud_cutoff_curve[:exact_loop_samples]
        hud_q_curve = hud_q_curve[:exact_loop_samples]
        fakeout_sample_mask = fakeout_sample_mask[:exact_loop_samples]
        drop2_sample_mask = drop2_sample_mask[:exact_loop_samples]
    else:
        # Smooth 460ms natural reverb tail release fade on Short (ZERO abrupt 1ms EOF chop, ZERO long dead air!)
        fade_n = min(int(0.46 * SR) if is_short_seq else int(1.40 * SR), total_samples // 4)
        fade_curve = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, fade_n)))
        mix_clean[-fade_n:] *= fade_curve[:, None]

    # Restore Short sub parity (+0.9 dB @ root_f1 -> matches Long Drop 2 31.5-50 Hz weight cleanly!)
    if is_short_seq:
        mix_clean = peaking_eq(mix_clean, freq_hz=max(36.0, root_f1_hz), gain_db=+0.9, q=0.95, sr=SR)

    # Dual-Band High-Frequency Slew Guard:
    #   - >2.2 kHz gentle guard (-10.2 dBFS) keeps upper-mid presence open & punchy
    #   - >7.5 kHz dedicated soft peak guard (-14.4 dBFS) kills sharp >8 kHz cymbal sample-diff spikes (<0.45!)
    mc_lo, mc_hi = lr4_split_2band(mix_clean, fc_hz=2200.0, sr=SR)
    mc_hi = soft_clip_knee_stereo(mc_hi, 10.0 ** (-10.2 / 20.0), knee_db=5.0)
    mc_midhi, mc_air = lr4_split_2band(mc_hi, fc_hz=7500.0, sr=SR)
    mc_air = soft_clip_knee_stereo(mc_air, 10.0 ** (-14.4 / 20.0), knee_db=4.5)
    mix_clean = mc_lo + mc_midhi + mc_air

    # Build separate YouTube-tagged vs clean tag-free streaming masters!
    mix_yt = mix_clean.copy()
    if include_sonic_tag:
        tag = synth_sonic_tag(sr=SR)
        _add_stereo(mix_yt, tag, int(0.03 * SR), amp=0.38)

    target_lufs_cfg = float(cfg.get("target_lufs", -9.20))
    # Open punchy Long & Short masters (~-9.10 LUFS, crest >= 8.3 dB, <0.15% ceiling pinning -> ZERO over-limiting!)
    eff_target_lufs = target_lufs_cfg
    if has_seamless_loop:
        # True seamless 16.000s circular bar-boundary loop (clean 14ms micro-cosine seam, ZERO abrupt 200ms end-chop!)
        lp_b = int(round(beat_dur * 0.75 * SR))
        if lp_b > 256 and len(mix_yt) > lp_b * 2:
            mix_yt[-lp_b:] = sweeping_hpf(mix_yt[-lp_b:], 45.0, 220.0, sr=SR)
        pad_c = min(int(0.35 * SR), len(mix_yt) // 6)
        cyc_in = np.vstack([mix_yt[-pad_c:], mix_yt, mix_yt[:pad_c]])
        cyc_m = master_audio(cyc_in, sr=SR, target_lufs=eff_target_lufs, ceiling_dbtp=-1.18, root_hz=root_f1_hz)
        mastered_yt = cyc_m[pad_c:pad_c + len(mix_yt)].copy()
        fi = min(int(0.008 * SR), len(mastered_yt) // 128)
        fo = min(int(0.014 * SR), len(mastered_yt) // 64)
        if fi > 4:
            mastered_yt[:fi] *= (0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fi))))[:, None]
        if fo > 4:
            mastered_yt[-fo:] *= (0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, fo))))[:, None]
        mastered_yt[0] = 0.0
        mastered_yt[-1] = 0.0
    else:
        mastered_yt = master_audio(mix_yt, sr=SR, target_lufs=eff_target_lufs, ceiling_dbtp=-1.18, root_hz=root_f1_hz)
        if outro_lpf_range is not None:
            # Smooth progressive 6-bar equal-power fade-out + hard-zero final 550ms tail (ZERO -43.85 dB residual blip!)
            zero_tail_n = min(int(round(0.55 * SR)), len(mastered_yt) // 16)
            out_fade_n = min(int(round(bar_dur * 5.0 * SR)), len(mastered_yt) // 5)
            f_end_idx = len(mastered_yt) - zero_tail_n
            f_start_idx = max(0, f_end_idx - out_fade_n)
            u_of = np.linspace(0.0, 1.0, f_end_idx - f_start_idx)
            of_curve = np.cos(0.5 * np.pi * u_of) * np.exp(-2.2 * u_of)
            mastered_yt[f_start_idx:f_end_idx] *= of_curve[:, None]
            mastered_yt[f_end_idx:] = 0.0
        else:
            mastered_yt = trim_and_zero_taper(mastered_yt, sr=SR, max_tail_silence_sec=0.18)

    if include_sonic_tag and not is_short_seq:
        mastered_stream = master_audio(mix_clean, sr=SR, target_lufs=target_lufs_cfg, ceiling_dbtp=-1.50, root_hz=root_f1_hz)
        mastered_stream = trim_and_zero_taper(mastered_stream, sr=SR, max_tail_silence_sec=0.18)
    else:
        mastered_stream = mastered_yt

    m_len = len(mastered_yt)
    synth_sec_mask = np.zeros(m_len, dtype=np.float64)
    for sm in sections_meta:
        s_lay = set(sm.get("layers", []))
        if s_lay & {"lead", "iron_chord", "pad", "stab", "anvil"}:
            i0 = max(0, int(round(sm["start_sec"] * SR)))
            i1 = min(m_len, int(round(sm["end_sec"] * SR)))
            if i1 > i0:
                synth_sec_mask[i0:i1] = 1.0
    stems_post = {
        "kick": kick_post[:m_len],
        "bass": (sub_post + bass_upper_post)[:m_len],
        "acid": acid_post[:m_len],
        # Include lead_post + synth-section wet spatial resonance so SYNTH meter slams in Drops & stays 0% in drum-only sections!
        "lead": (lead_post[:m_len] + (fx_post[:m_len] * 0.65 + (reverb_wet[:m_len] + delay_wet[:m_len]) * 0.38) * synth_sec_mask[:, None]),
        "drums": drums_post[:m_len],
    }
    return (
        mastered_yt, mastered_stream, stems_post, sections_meta, code_events,
        bar_trigger_masks, hud_cutoff_curve[:m_len], hud_q_curve[:m_len],
        fakeout_sample_mask[:m_len], drop2_sample_mask[:m_len],
    )


def build_default_short_sections(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    sub = cfg.get("subgenre", "berlin_dark")
    base_low = ["kick", "rumble", "bass", "hats", "acid"] if sub in ("berlin_dark", "industrial_hard") else ["kick", "bass", "hats", "acid"]
    full_layers = ["kick", "hats", "clap", "acid", "perc", "ride"]
    if sub in ("berlin_dark", "industrial_hard"):
        full_layers.extend(["rumble", "bass", "stab", "anvil", "iron_chord"])
    else:
        full_layers.extend(["bass", "lead", "pad", "laser"])
    return [
        {"name": "LAYER_01_KICK_SUB", "bars": 1, "layers": base_low, "energy": 0.88, "cutoff_start": 740, "cutoff_end": 1150, "res_q": 6.0},
        {"name": "LAYER_02_TB303_ACID", "bars": 1, "layers": ["kick", "bass", "hats", "clap", "acid"], "energy": 0.92, "cutoff_start": 1050, "cutoff_end": 1620, "res_q": 6.4},
        {"name": "LAYER_03_BUILD", "bars": 2, "layers": ["hats", "pad", "stab"], "energy": 0.76, "cutoff_start": 520, "cutoff_end": 1900, "res_q": 5.5, "industrial_fill": True, "fill_bars": 2, "riser": True, "hpf_sweep": True, "vacuum_last_beats": 2},
        {"name": "LAYER_04_DROP", "bars": 8, "layers": full_layers, "energy": 1.0, "cutoff_start": 1250, "cutoff_end": 2050, "res_q": 6.8, "crash_in": True, "short_turnaround_bar": 3, "seamless_loop": True},
    ]


def synthesize_track(
    config_path: Path,
    presets_dir: Path,
    out_dir: Path,
    render_short: bool = True,
    preview_bars: int | None = None,
    cfg_override: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    cfg = validate_track_dict(cfg_override) if cfg_override is not None else load_track_config(config_path, presets_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "track_resolved.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    sections = cfg["sections"]
    if preview_bars is not None:
        sliced = []
        rem = preview_bars
        for s in sections:
            if rem <= 0:
                break
            take = min(rem, int(s["bars"]))
            sliced.append({**s, "bars": take})
            rem -= take
        sections = sliced

    target_lufs = float(cfg.get("target_lufs", -9.1))

    # 1. Long Master (YouTube 48k/24b + Clean Tag-Free Streaming 44.1k/16b + MP3 320k)
    long_yt, long_stream, long_stems, long_secs, long_code, long_masks, long_cut, long_q, long_fk, long_d2 = _render_sequence(
        cfg, sections, include_sonic_tag=bool(cfg.get("sonic_tag_youtube", True))
    )
    long_paths = export_masters(
        long_yt, out_dir, stem_name="long_master", sr=SR,
        write_streaming_44k=True, write_mp3=True, streaming_stereo_48k=long_stream,
    )

    # 2. Automated Commercial Audio QC Gate (fail-closed on LUFS drift & True Peak!)
    qc_report = run_audio_qc(long_paths["wav_48k24b"], strict=True, target_lufs=target_lufs)

    # 3. 60 FPS Telemetry & Chapters
    long_tel, _ = _extract_telemetry(
        long_stems, long_yt, float(cfg["bpm"]), long_secs, long_masks,
        long_cut, long_q, long_fk, long_d2, len(long_yt),
    )
    tel_path = out_dir / "telemetry_long.npz"
    np.savez_compressed(str(tel_path), **long_tel)

    validate_code_events_authenticity(long_code, label="long")
    code_path = out_dir / "code_events_long.json"
    code_path.write_text(
        json.dumps({"measured_qc": qc_report, "sections": long_secs, "events": long_code}, indent=2),
        encoding="utf-8",
    )

    chapters_lines = []
    bar_dur_ch = (60.0 / float(cfg["bpm"])) * 4.0
    for s in long_secs:
        # Nearest-beat rounded chapter timestamps matching exact audio grid!
        t_rnd = int(np.round(float(s["start_sec"])))
        mm = t_rnd // 60
        ss = t_rnd % 60
        chapters_lines.append(f"{mm:02d}:{ss:02d} {_format_chapter_name(s['name'], s.get('chapter_label'))}")
        if "drop_01" in s["name"].lower() and int(s.get("bars", 0)) >= 16:
            pb_t = int(np.round(float(s["start_sec"]) + (int(s["bars"]) // 2) * bar_dur_ch))
            chapters_lines.append(f"{pb_t // 60:02d}:{pb_t % 60:02d} Steel Anvils & Iron Chords")
        if s.get("kick_fakeout_bar") is not None:
            fk_t = int(np.round(float(s["start_sec"]) + int(s["kick_fakeout_bar"]) * bar_dur_ch))
            chapters_lines.append(f"{fk_t // 60:02d}:{fk_t % 60:02d} Fakeout Cut → Final Drop")
    chapters_path = out_dir / "chapters.txt"
    chapters_path.write_text("\n".join(chapters_lines) + "\n", encoding="utf-8")

    result: Dict[str, Any] = {
        "config": cfg,
        "long_paths": long_paths,
        "telemetry_long": str(tel_path),
        "code_events_long": str(code_path),
        "chapters": str(chapters_path),
        "qc": qc_report,
    }

    # 4. Dedicated Seamless-Loop Short Hook Cut (exact target_lufs parity!)
    if render_short:
        short_secs_cfg = cfg.get("short_sections") or build_default_short_sections(cfg)
        short_yt, _, short_stems, short_secs, short_code, short_masks, short_cut, short_q, short_fk, short_d2 = _render_sequence(
            cfg, short_secs_cfg, include_sonic_tag=False
        )
        short_paths = export_masters(short_yt, out_dir, stem_name="short_hook", sr=SR, write_streaming_44k=False, write_mp3=False)
        short_qc = run_audio_qc(short_paths["wav_48k24b"], strict=True, target_lufs=target_lufs)
        short_tel, _ = _extract_telemetry(
            short_stems, short_yt, float(cfg["bpm"]), short_secs, short_masks,
            short_cut, short_q, short_fk, short_d2, len(short_yt),
        )
        short_tel_path = out_dir / "telemetry_short.npz"
        np.savez_compressed(str(short_tel_path), **short_tel)
        validate_code_events_authenticity(short_code, label="short")
        short_code_path = out_dir / "code_events_short.json"
        short_code_path.write_text(
            json.dumps({"measured_qc": short_qc, "sections": short_secs, "events": short_code}, indent=2),
            encoding="utf-8",
        )

        result["short_paths"] = short_paths
        result["telemetry_short"] = str(short_tel_path)
        result["code_events_short"] = str(short_code_path)
        result["short_qc"] = short_qc

    return result
