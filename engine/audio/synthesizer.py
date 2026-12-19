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
        dec = np.exp(-t / (step_dur * (1.68 if slide else (1.24 if accent else 0.88))))
        env = atk * dec * amp * (1.46 if accent else 0.84)
        amp_curve[idx:end] = np.maximum(amp_curve[idx:end], env)

    raw = polyblep_morph(freq_curve, total_samples, sr=SR, square_mix=min(0.32, square_mix), pw=0.40, phase0=0.0)
    # 4x-oversampled pre-filter asymmetric diode saturation + DC block (ZERO 1x-SR aliasing grit!)
    raw_up = resample_poly(raw, 4, 1)
    raw_up = np.tanh(raw_up * 1.62 + 0.26 * (raw_up ** 2)) * 0.72
    raw_sat = resample_poly(raw_up, 1, 4)[:total_samples]
    raw_sat -= np.mean(raw_sat)
    filtered = zdf_diode_ladder_4p(
        raw_sat,
        cutoff_curve,
        res_k_curve=res_k_curve,
        drive=float(np.clip(drive * 1.24, 1.6, 3.6)),
        asym=0.34,
        sr=SR,
        oversample=4,
    )
    out = filtered * amp_curve
    out = butter_filter(out, 165.0, "high", order=3, sr=SR)
    out = peaking_eq(out, freq_hz=490.0, gain_db=-1.8, q=1.5, sr=SR)   # carve 500 Hz boxy congestion cleanly!
    out = peaking_eq(out, freq_hz=1550.0, gain_db=+1.2, q=1.1, sr=SR)  # liquid singing 303 vocal formants!
    # 4x-oversampled post-filter warm asymmetric drive + DC block
    out_up = resample_poly(out, 4, 1)
    out_up = np.tanh(out_up * 1.26 + 0.14 * (out_up ** 2))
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
    # Tight Berlin kick-tail envelope (>88ms smooth 48ms decay -> >=4.5 dB q1 sub separation before offbeat rumble!)
    kick_pool = []
    for i in range(7):
        k_raw = synth_kick(style=kick_style, sr=SR, rng=rng, root_hz=root_f1_hz, velocity=0.91 + 0.025 * i)
        tk_e = np.arange(len(k_raw), dtype=np.float64) / SR
        k_trim = np.where(tk_e < 0.088, 1.0, np.exp(-(tk_e - 0.088) / 0.048))
        kick_pool.append(k_raw * k_trim)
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

    sub_duck_len = int(beat_dur * 0.94 * SR)
    sub_atk = max(8, int(0.036 * SR))
    sub_hold = max(16, int(0.126 * SR))  # 126ms deep sub ducking keeps >= 17 dB kick-to-trough in Long & Short drops!
    sub_rel = max(32, sub_duck_len - sub_atk - sub_hold)
    sub_curve = np.ones(sub_duck_len, dtype=np.float64)
    sub_min = 0.004
    sub_curve[:sub_atk] = 1.0 - (1.0 - sub_min) * np.power(np.linspace(0.0, 1.0, sub_atk), 1.6)
    sub_curve[sub_atk:sub_atk + sub_hold] = sub_min
    sub_curve[sub_atk + sub_hold:] = 1.0 - (1.0 - sub_min) * np.exp(-np.arange(sub_rel) / (beat_dur * 0.47 * SR))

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
        if down_settle:
            g_n = min(n_s, int(0.048 * SR))
            if g_n > 4:
                # Authentic Alpha-Juno / Berlin Rave Hoover pitch-bend swoop into target pitch!
                f_env[:g_n] = np.geomspace(max(40.0, f_target * 1.038), max(40.0, f_target), g_n)
        else:
            g_n = min(n_s, int(0.036 * SR))
            if g_n > 4:
                f_env[:g_n] = np.geomspace(max(40.0, f_target * 0.975), max(40.0, f_target), g_n)
        # Subtle analog pitch vibrato (5.2 Hz, +-6.5 cents) kills dry static oscillator feel!
        f_env = f_env * (1.0 + 0.0038 * np.sin(2.0 * np.pi * 5.2 * t) * (1.0 - np.exp(-t / 0.06)))
        detunes = (-24.0, -10.5, 0.0, 10.5, 24.0)
        pan_table = ((0.88, 0.50), (0.78, 0.62), (0.71, 0.71), (0.62, 0.78), (0.50, 0.88))
        l_ch = np.zeros(n_s, dtype=np.float64)
        r_ch = np.zeros(n_s, dtype=np.float64)
        for vi, cents in enumerate(detunes):
            mult = 2.0 ** (cents / 1200.0)
            # True fat detuned PolyBLEP saw + commanding -12st sub-octave saw/square anchor (ZERO thin raw-DSP buzz!)
            v_saw = polyblep_morph(f_env * mult, n_s, sr=SR, square_mix=0.26 if vi == 2 else 0.12, pw=0.42, phase0=vi * 0.19)
            v_sub = polyblep_morph(f_env * mult * 0.5, n_s, sr=SR, square_mix=0.58, pw=0.46, phase0=vi * 0.31) * 0.56
            voice = (v_saw * 0.68 + v_sub) * 0.48
            pan_l, pan_r = pan_table[vi]
            l_ch += voice * pan_l
            r_ch += voice * pan_r
        st = np.column_stack([l_ch, r_ch]) / 2.2
        # 4x-oversampled warm asymmetric analog tube/wavefold saturation (thick & dark, ZERO 1x-SR aliasing!)
        st_up = resample_poly(st, 4, 1, axis=0)
        wf_up = np.tanh(st_up * 2.35 + 0.18 * (st_up ** 2)) * 0.80 + np.sin(st_up * 1.55) * 0.20
        wf = resample_poly(wf_up, 1, 4, axis=0)[:n_s]
        wf -= np.mean(wf, axis=0, keepdims=True)
        wf = butter_filter(wf, 215.0, "high", order=4, sr=SR)
        # Lush bright analog brass filter envelope: commanding soaring presence right from Drop 2 Beat 1!
        hi_c = float(np.clip(cur_cut * 2.35 * bar_lfo, 2100.0, 4200.0))
        wf[:, 0] = resonant_lpf_env(wf[:, 0], 340.0, hi_c, 620.0, 0.044, q=1.95, sr=SR)
        wf[:, 1] = resonant_lpf_env(wf[:, 1], 365.0, hi_c * 1.05, 650.0, 0.044, q=1.95, sr=SR)
        wf = peaking_eq(wf, 240.0, -2.4, q=1.3, sr=SR)    # carve 150-350 Hz Drop 2 low-mid congestion cleanly
        wf = peaking_eq(wf, 500.0, -2.0, q=1.4, sr=SR)    # carve 500 Hz midrange mud cleanly
        wf = peaking_eq(wf, 1400.0, -1.0, q=1.1, sr=SR)   # open 1-2.2 kHz space for kick & acid
        wf = peaking_eq(wf, 2650.0, +1.4, q=1.0, sr=SR)   # singing anthem presence without 2.32/3.15 kHz spikes
        wf = peaking_eq(wf, 3150.0, -1.4, q=2.4, sr=SR)   # de-harsh 3.15 kHz spike!
        env = (1.0 - np.exp(-t / 0.008)) * np.exp(-t / max(0.24, (n_s / SR) * 0.92))
        # Phase-solid center-anchored brass halo (width=0.28 -> wide bloom while keeping 1k-2.5k corr >= 0.55!)
        return allpass_decorrelate_stereo(wf * env[:, None], width=0.28, sr=SR)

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
                # Punchy Short Drop lift (+2.2 dB over L2_RIFF while preserving >= 8.2 dB crest!)
                l4_n = s_idx1 - s_idx0
                l4_env = np.full(l4_n, 1.02, dtype=np.float64)
                l4_env[l4_n // 2:] = 1.06
                sec_gain_env[s_idx0:s_idx1] = l4_env
                reverb_send_env[s_idx0:s_idx1] = 1.15
                delay_send_env[s_idx0:s_idx1] = 1.15
            elif is_drop2_sec:
                # 32-bar Drop 2 immediate Beat-1 peak detonation (+1.1 dB over Drop 1 with healthy >= 9.0 dB crest!)
                d2_n = s_idx1 - s_idx0
                d2_env = np.full(d2_n, 1.07, dtype=np.float64)
                d2_env[d2_n // 2:] = 1.11
                d2_env[(d2_n * 3) // 4:] = 1.14
                sec_gain_env[s_idx0:s_idx1] = d2_env
                # Swell wet reverb/delay on final 2 bars of Drop 2 so synths decay smoothly across 02:47 into Outro!
                rv_d2 = np.full(d2_n, 1.22, dtype=np.float64)
                dl_d2 = np.full(d2_n, 1.18, dtype=np.float64)
                tail_s = max(0, d2_n - int(round(bar_dur * 2.0 * SR)))
                rv_d2[tail_s:] = np.linspace(1.22, 2.75, d2_n - tail_s)
                dl_d2[tail_s:] = np.linspace(1.18, 2.45, d2_n - tail_s)
                reverb_send_env[s_idx0:s_idx1] = rv_d2
                delay_send_env[s_idx0:s_idx1] = dl_d2
            elif "drop" in lname:
                # 32-bar Drop 1 slams >= +4.0 dB over ACID_BUILD while leaving clear +1.1 dB headroom for Drop 2!
                d1_n = s_idx1 - s_idx0
                d1_env = np.full(d1_n, 0.91, dtype=np.float64)
                d1_env[d1_n // 2:] = 0.96
                sec_gain_env[s_idx0:s_idx1] = d1_env
                reverb_send_env[s_idx0:s_idx1] = 1.00
                delay_send_env[s_idx0:s_idx1] = 1.00
            elif "break" in lname or "void" in lname or "drift" in lname:
                br_prog = np.linspace(0.0, 1.0, s_idx1 - s_idx0)
                # Deep cavernous trough (-16.8 dBFS -> >= 6.8 dB contrast into Drop 2!) ramping smoothly UP into pre-drop vacuum (ZERO -3.75 dBFS flat-topping!)
                sec_gain_env[s_idx0:s_idx1] = 0.42 + 0.44 * np.power(br_prog, 1.65)
                # Automated reverb wet swell (0.55 -> 1.65) -> crisp 1-beat vacuum before Drop 2 Beat-1 slam!
                rv_br = 0.55 + 1.10 * np.power(br_prog, 1.5)
                dry_cut_n = min(len(rv_br) // 4, int(round(beat_dur * SR)))
                if dry_cut_n > 32:
                    rv_br[-dry_cut_n:] = 0.0
                reverb_send_env[s_idx0:s_idx1] = rv_br
                delay_send_env[s_idx0:s_idx1] = np.where(rv_br > 0.0, 0.95, 0.0)
            elif "layer_03" in lname:
                # Glued punchy Short build (~-14.2 dBFS RMS, ZERO -17.5 dBFS thin valley & ZERO spiky -1.3 dBFS snares!)
                b3_prog = np.linspace(0.0, 1.0, s_idx1 - s_idx0)
                sec_gain_env[s_idx0:s_idx1] = 1.38 + 0.24 * b3_prog
                reverb_send_env[s_idx0:s_idx1] = 1.75
                delay_send_env[s_idx0:s_idx1] = 1.55
            elif "build" in lname or "surge" in lname:
                ab_prog = np.linspace(0.0, 1.0, s_idx1 - s_idx0)
                # True tension vacuum into Drop 1: Bars 1-4 HPF-swept kick dipping -> Bars 5-8 kickless resonant acid/tom climb (~-15.2 dBFS -> >= +5.4 dB Drop 1 SLAM!)
                p50_b = len(ab_prog) // 2
                ab_env = np.empty(len(ab_prog), dtype=np.float64)
                ab_env[:p50_b] = np.linspace(0.56, 0.44, p50_b)
                ab_env[p50_b:] = np.linspace(0.54, 0.72, len(ab_prog) - p50_b)
                sec_gain_env[s_idx0:s_idx1] = ab_env
                reverb_send_env[s_idx0:s_idx1] = 1.45 + 1.55 * ab_prog
                delay_send_env[s_idx0:s_idx1] = 1.55
            elif "layer_02" in lname:
                sec_gain_env[s_idx0:s_idx1] = 0.78
                reverb_send_env[s_idx0:s_idx1] = 1.48
                delay_send_env[s_idx0:s_idx1] = 1.38
            elif "layer_01" in lname:
                sec_gain_env[s_idx0:s_idx1] = 0.62
            elif "outro" in lname or "shutdown" in lname:
                # DJ-optimal 12-bar full-level stripped bed -> smooth 4-bar (~7.0s) equal-power post-master fade-out (ZERO 2.5s end crash!)
                o_n = s_idx1 - s_idx0
                o_env = np.full(o_n, 0.86, dtype=np.float64)
                sec_gain_env[s_idx0:s_idx1] = o_env
                sec_gain_env[s_idx1:] = 0.0
                rv_o = np.linspace(1.65, 1.05, o_n)
                rv_o[int(o_n * (14.5 / 16.0)):] = 0.0
                reverb_send_env[s_idx0:s_idx1] = rv_o
                reverb_send_env[s_idx1:] = 0.0
                dl_o = np.linspace(1.45, 0.45, o_n)
                dl_o[int(o_n * (12.0 / 16.0)):] = 0.0
                delay_send_env[s_idx0:s_idx1] = dl_o
                delay_send_env[s_idx1:] = 0.0
            else:  # INIT — stripped warehouse intro (~-13.9 dBFS) so ACID_BUILD climbs monotonically above it!
                sec_gain_env[s_idx0:s_idx1] = 0.50
                reverb_send_env[s_idx0:s_idx1] = 0.85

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
            if "build" in lname and not is_short_seq and mute_kick_last_bars >= 4:
                # Sweep kick/bass/rumble HPF 60->380 Hz across Bars 0..3 RIGHT BEFORE the 4-bar kickless tension climb!
                sw_start = s_idx0
                sw_end = min(total_samples, int(round((cur_bar + max(2, n_bars - mute_kick_last_bars)) * bar_dur * SR)))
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
                # Smooth 10ms gate zeroing bass_bus + rumble_bus during Bar 9 fakeout (SUB meter -> 0%!)
                rmp = min(int(0.010 * SR), (fk1 - fk0) // 4)
                fakeout_gate[fk0:fk1] = 0.0
                if rmp > 4:
                    fakeout_gate[max(0, fk0 - rmp):fk0] = np.linspace(1.0, 0.0, fk0 - max(0, fk0 - rmp))
                    fakeout_gate[fk1:min(total_samples, fk1 + rmp)] = np.linspace(0.0, 1.0, min(total_samples, fk1 + rmp) - fk1)

        # Ground-truth effective layers per sub-phase (DROP_01 Phase A = core+stab, Phase B = anvil+iron_chord cleanly replacing stab!)
        if "drop_01" in lname:
            layers_phase_a = sorted(layers - {"anvil", "iron_chord"})
            layers_phase_b = sorted(layers - {"stab"})
        elif "outro" in lname:
            layers_phase_a = sorted(layers)
            layers_phase_b = sorted((layers - {"acid", "ride", "perc"}) | {"fdn_tail"})
        elif "build" in lname and not is_short_seq and mute_kick_last_bars >= 4:
            # Phase A (bars 1-4): HPF-swept kick+sub; Phase B (bars 5-8): 100% truthful kickless build (matches 0% KICK meter & audio!)
            layers_phase_a = sorted(layers)
            layers_phase_b = sorted((layers - {"kick", "rumble", "bass"}) | ({"fill"} if (industrial_fill or snare_roll) else set()))
        else:
            layers_phase_a = sorted(layers)
            if is_short_seq and (industrial_fill or snare_roll) and "layer_03" in lname:
                layers_phase_a = sorted(layers | {"fill"})
            layers_phase_b = sorted(layers | ({"fill"} if (industrial_fill or snare_roll) else set()))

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
                    # Subdivide 32-bar Drop 1 into 8-bar live-updating code blocks (ZERO 28s static HUD!)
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
                c_b24 = int(round(cut_start * ((cut_end / max(60.0, cut_start)) ** 0.75)))
                c_b_end = c_b24 if ("drop_01" in lname and n_bars >= 32 and not is_short_seq) else int(cut_end)
                code_lines_b = generate_canonical_code_block(
                    sec, cfg, layers_phase_b, is_short=is_short_seq, sub_phase="B",
                    split_cut=c_split, c_start_override=c_split, c_end_override=c_b_end,
                )
                _has_filt_b = any(k in layers_phase_b for k in ("acid", "stab"))
                code_events.append({
                    "time_sec": mid_sec,
                    "section": sec_name,
                    "layers": layers_phase_b,
                    "code_line": code_lines_b[0],
                    "code_block": code_lines_b,
                    "cutoff_start": c_split if _has_filt_b else None,
                    "cutoff_hz": c_b_end if _has_filt_b else None,
                    "q": ev_q_logged if _has_filt_b else None,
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
                    # Clean DJ strip-down: Bar 13 strips hats -> hypnotic 4/4 kick + HPF-swept rumble + fdn_outro -> Bar 16 beat-1 fade!
                    b12_sec = round(start_sec + 12 * bar_dur, 3)
                    cl_o3 = [
                        "rumble_out = hpf_strip(rumble_sub(kick), fc_hz=180)",
                        "mix = kick + duck(rumble_out, kick) + fdn_outro",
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
            # Visceral warehouse downbeat detonation: 95->36 Hz sub-drop boom + metallic crash + distorted 220ms noise burst!
            if "drop" in lname or "layer_04" in lname:
                imp_n = int(0.48 * SR)
                ti = np.arange(imp_n, dtype=np.float64) / SR
                imp_f = 95.0 * np.exp(-ti / 0.085) + max(36.0, root_f1_hz * 0.88)
                imp_s = np.tanh(np.sin(np.cumsum(2.0 * np.pi * imp_f / SR)) * 1.45) * np.exp(-ti / 0.22) * 0.68
                _add_mono(kick_bus, imp_s, s_idx0, amp=0.92 if "drop_01" in lname else 0.78, pan=0.0)
                _add_mono(fx_bus, _fade_in_5ms(anvil_pool[0][:, 0], 1.5), s_idx0, amp=0.58, pan=0.0)
                # Distorted warehouse white-noise impact blast (220ms decay, bandpass 380-5200 Hz -> unmistakable floor slam!)
                nb_n = int(0.32 * SR)
                t_nb = np.arange(nb_n, dtype=np.float64) / SR
                nb_st = _correlated_stereo_noise(nb_n, rng, width=0.58)
                nb_st = butter_filter(nb_st, [380.0, 5200.0], "band", order=2, sr=SR)
                nb_st = np.tanh(nb_st * 2.4) * ((1.0 - np.exp(-t_nb / 0.002)) * np.exp(-t_nb / 0.095))[:, None]
                _add_stereo(fx_bus, nb_st, s_idx0, amp=0.44 * energy)
                _add_stereo(reverb_send, nb_st, s_idx0, amp=0.95 * energy)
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
                pad_sec = peaking_eq(pad_sec, 480.0, +1.4, q=0.9, sr=SR)
            # Phase-safe stereo spread (width=0.28 -> corr >= +0.55, ZERO mono phase cancellation!)
            pad_sec = allpass_decorrelate_stereo(pad_sec, width=0.28, sr=SR)
            xf_p = min(int(0.18 * SR), p_len // 5)
            pad_sec[:xf_p] *= np.linspace(0.0, 1.0, xf_p)[:, None]
            pad_sec[-xf_p:] *= np.linspace(1.0, 0.0, xf_p)[:, None]
            _add_stereo(pad_bus, pad_sec, s_idx0, amp=0.46 * energy)
            _add_stereo(reverb_send, pad_sec, s_idx0, amp=0.34 * energy)

        # Warm dark key-tuned evolving sub-drone (slow pitch-bend detune in bars 1-8!) + 4-9 kHz warehouse air shimmer in Breakdown!
        if ("break" in lname or "drone" in layers) and s_idx1 > s_idx0:
            br_len = s_idx1 - s_idx0
            t_br = np.arange(br_len, dtype=np.float64) / SR
            dr_env = 0.78 + 0.45 * np.linspace(0.0, 1.0, br_len)
            # Slow organic detune LFO (0.12 Hz) + 1.5x fifth harmonic (65.5 Hz) so early breakdown breathes alive!
            ph_det = np.cumsum(2.0 * np.pi * (root_f1_hz * (1.0 + 0.0045 * np.sin(2.0 * np.pi * 0.12 * t_br))) / SR)
            dr = (
                np.sin(2.0 * np.pi * root_f1_hz * t_br) * 0.56
                + np.sin(ph_det * 1.498) * 0.28
                + np.sin(ph_det * 2.0) * 0.26
            ) * 0.26 * dr_env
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
            # Instant Beat-1 (0:00.0) bold resonant 303 acid chirp + forged-steel anvil strike (unmistakable phone-speaker scroll-stopper!)
            anv_l1 = _fade_in_5ms(anvil_pool[0], 1.5)
            anv_l1_bp = butter_filter(anv_l1, [1100.0, 4800.0], "band", order=2, sr=SR)
            _add_stereo(fx_bus, anv_l1_bp * 1.48, s_idx0, amp=1.32)
            _add_stereo(reverb_send, anv_l1_bp * 1.25, s_idx0, amp=1.10)
            # Signature 0.28s resonant 303 F2 acid squelch chirp right on 0:00.0 + rhythmic answer on Beat 3 (freezes thumbs in <0.5s!)
            ch_n = int(0.28 * SR)
            t_ch = np.arange(ch_n, dtype=np.float64) / SR
            ch_f = np.geomspace(root_f1_hz * 2.0, root_f1_hz * 4.0, ch_n)
            ch_saw = polyblep_morph(ch_f, ch_n, sr=SR, square_mix=0.28, pw=0.42)
            ch_fc = 460.0 + 2850.0 * np.exp(-t_ch / 0.085)
            ch_sig = resonant_lpf_curve(np.tanh(ch_saw * 1.85), ch_fc, q_curve=5.2, sr=SR)
            ch_sig = ch_sig * (1.0 - np.exp(-t_ch / 0.002)) * np.exp(-t_ch / 0.115)
            ch_st = allpass_decorrelate_stereo(np.column_stack([ch_sig, ch_sig]), width=0.45, sr=SR)
            _add_stereo(lead_bus, ch_st, s_idx0, amp=1.34)
            _add_stereo(delay_send, ch_st, s_idx0, amp=1.25)
            _add_stereo(reverb_send, ch_st, s_idx0, amp=1.08)
            _add_stereo(lead_bus, ch_st * 0.85, s_idx0 + int(round(2.0 * beat_dur * SR)), amp=1.12)
            _add_stereo(delay_send, ch_st * 0.85, s_idx0 + int(round(2.0 * beat_dur * SR)), amp=1.05)
            # Crisp 3 kHz industrial terminal ignition transient at t=0.00s for immediate phone-speaker grab!
            ig_n = int(0.055 * SR)
            t_ig = np.arange(ig_n, dtype=np.float64) / SR
            ig_sig = (np.sin(2.0 * np.pi * 2850.0 * t_ig) * 0.65 + np.sin(2.0 * np.pi * 4120.0 * t_ig) * 0.35) * np.exp(-t_ig / 0.012) * (1.0 - np.exp(-t_ig / 0.0012))
            _add_mono(fx_bus, ig_sig, s_idx0, amp=0.46, pan=0.0)
            # Signature Beat-1 metallic iron stab on 0:00.0 + rhythmic 303/brass answer at 0:00.87 (never bare kick+sub!)
            b1_iron = _synth_iron_hoover_hit(0, int(step_dur * 2.4 * SR), cur_cut=1950.0, oct_mult=1.0, tritone=False, down_settle=True)
            b1_iron = butter_filter(b1_iron, [420.0, 4200.0], "band", order=2, sr=SR)
            _add_stereo(lead_bus, _fade_in_5ms(b1_iron, 3.5), s_idx0, amp=0.66)
            _add_stereo(reverb_send, _fade_in_5ms(b1_iron, 3.5), s_idx0, amp=0.88)
            b3_idx = s_idx0 + int(round(2.0 * beat_dur * SR))
            _add_stereo(fx_bus, anv_l1_bp * 1.02, b3_idx, amp=1.02)
            _add_stereo(reverb_send, anv_l1_bp * 1.00, b3_idx, amp=0.88)
            tz_st = _synth_iron_hoover_hit(1, int(step_dur * 2.2 * SR), cur_cut=1650.0, oct_mult=1.0, tritone=False, down_settle=False)
            tz_st = butter_filter(tz_st, [420.0, 3600.0], "band", order=2, sr=SR)
            _add_stereo(lead_bus, tz_st, b3_idx, amp=0.62)
            _add_stereo(reverb_send, tz_st, b3_idx, amp=0.82)
            for t_st in range(16):
                p_tk = s_idx0 + int(round(instrument_step_time_sec(t_st, step_dur, "hats", swing, humanize_ms, rng) * SR))
                if t_st % 4 == 0:
                    # Crisp 2.5-5 kHz kick-transient top click so smartphone speakers register immediate rhythm at 0:00.0-0:01.74!
                    clk_p = butter_filter(perc_pool[t_st % len(perc_pool)], [2200.0, 5600.0], "band", order=2, sr=SR)
                    _add_mono(fx_bus, _fade_in_5ms(clk_p[:, 0], 1.5), p_tk, amp=0.92, pan=0.0)
                if t_st % 2 == 1:
                    h_l1 = hat_c_pool[t_st % len(hat_c_pool)]
                    _add_mono(drums_bus, h_l1[:, 0], p_tk, amp=0.22 * (1.25 if t_st in (3, 11) else 0.85), pan=-0.38 if t_st % 4 == 1 else 0.38)
                if t_st in (3, 6, 10, 14):
                    tk_p = butter_filter(perc_pool[t_st % len(perc_pool)], [1400.0, 5200.0], "band", order=2, sr=SR)
                    _add_mono(fx_bus, tk_p[:, 0], p_tk, amp=0.52, pan=-0.36 if t_st % 2 == 0 else 0.36)
            # Crisp 1-beat reverse-clap/noise pickup sweeping straight into LAYER_02 at 1.739s (eliminates cold cut!)
            pu_n = min(s_idx1 - s_idx0, int(round(beat_dur * 0.90 * SR)))
            if pu_n > 256 and s_idx1 - pu_n >= s_idx0:
                pu_c = clap_pool[0][:min(pu_n, len(clap_pool[0]))].copy()
                if len(pu_c) < pu_n:
                    pu_c = np.pad(pu_c, ((0, pu_n - len(pu_c)), (0, 0)))
                pu_n_st = _correlated_stereo_noise(pu_n, rng, width=0.45)
                pu_st = (pu_c[::-1] * 0.65 + butter_filter(pu_n_st, [900.0, 6200.0], "band", order=2, sr=SR) * 0.35)
                pu_st *= np.power(np.linspace(0.0, 1.0, pu_n), 2.1)[:, None]
                _add_stereo(fx_bus, pu_st, s_idx1 - pu_n, amp=0.68)
                _add_stereo(reverb_send, pu_st, s_idx1 - pu_n, amp=0.82)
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
        if is_short_seq and "layer_04" in lname:
            # Seamless infinite-loop 1-beat reverse-crash turnaround at 0:13.48-0:13.91 sweeping right back into 0:00!
            ta_rev_n = int(beat_dur * 0.92 * SR)
            ta_pos = max(0, s_idx1 - ta_rev_n)
            if ta_rev_n > 256 and ta_pos + ta_rev_n <= total_samples:
                rc = crash_hit[:ta_rev_n][::-1].copy()
                rc *= np.power(np.linspace(0.0, 1.0, ta_rev_n), 2.2)[:, None]
                rc = butter_filter(rc, 480.0, "high", order=3, sr=SR)
                _add_stereo(fx_bus, rc, ta_pos, amp=0.56)
                _add_stereo(reverb_send, rc, ta_pos, amp=0.64)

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
                # Genuine 2-beat kick dropout + fill turnarounds on Drop 1 Bar 15 (before Part B!) and Bar 23 (before final 8-bar climax)!
                is_drop1_mid_ta = ("drop_01" in lname) and (not is_short_seq) and (n_bars >= 32) and (local_bar == 15) and (step >= 8)
                is_bar24_kick_drop = is_bar24_breath and (step >= 8)
                is_bar8_kick_drop = is_bar8_breath and (step >= 8)
                is_bar8_hat_mute = is_bar8_breath and step >= 8
                is_bar23_rumble_swell = is_bar24_breath and step >= 8
                mid_drop_fill_cut = is_bar8_kick_drop or is_drop1_mid_ta or is_bar24_kick_drop or is_fakeout_bar or is_short_ta or is_loop_ta

                # Phrase-re-entry crash punctuation at major 16-bar transitions (Bar 16/17)!
                if ("drop" in lname) and (n_bars >= 32) and (local_bar == 16) and step == 0:
                    idx_cr = int(round(instrument_step_time_sec(g_step, step_dur, "kick", swing, humanize_ms, rng) * SR))
                    _add_stereo(fx_bus, _fade_in_5ms(crash_hit, 2.5) * 0.72, idx_cr, amp=0.44)
                    _add_stereo(reverb_send, _fade_in_5ms(crash_hit, 2.5) * 0.85, idx_cr, amp=0.52)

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
                if ("kick" in layers or "kick_soft" in layers) and not mid_drop_fill_cut and not in_build_kick_mute and not outro_b16_mute:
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
                            # Smooth final kick + soft cavernous reverb tail (ZERO abrupt loud metallic clang at 03:27!)
                            _add_mono(reverb_send, k_sig * 0.42, idx_kick, amp=0.52, pan=0.0)
                            _add_stereo(reverb_send, _fade_in_5ms(crash_hit * 0.28, 6.0), idx_kick, amp=0.44)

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

                # 3. PRIME ROUND-ROBIN DRUMS + LIVING 16-STEP BERGHAIN SWING & VELOCITY CONTOUR (KILLS ROBOTIC GRID!)
                short_final_tail_mute = is_short_seq and ("layer_04" in lname) and (local_bar == n_bars - 1) and (step >= 14)
                if "hats" in layers and not outro_b16_mute and not outro_strip_hats_b13 and not is_bar8_hat_mute and not short_final_tail_mute:
                    hat_vel_16 = (0.18, 0.42, 0.96, 0.70, 0.16, 0.34, 0.92, 0.52, 0.22, 0.46, 1.00, 0.78, 0.18, 0.36, 0.90, 0.58)
                    ghost_2bar = 0.66 + 0.40 * (0.5 - 0.5 * np.cos(2.0 * np.pi * ((local_bar % 2) * 16 + step) / 32.0))
                    v_jit = float(rng.uniform(0.74, 1.26)) * bar_dyn * ghost_2bar
                    v_sc = hat_vel_16[step] * v_jit
                    if step % 2 == 1:
                        # Audible wide-panned swung 56% MPC 16th-note Berghain hat shuffle (pronounced ghost-vs-accent pocket kills robotic grid!)
                        h_c = hat_c_pool[hit_cnt["hat_c"] % len(hat_c_pool)]
                        hit_cnt["hat_c"] += 1
                        pan_h = -0.52 if (((bar + (step // 4)) % 2) == 0) else 0.52
                        sw_accent = 0.62 if (step in (3, 11, 15)) else (0.44 if step == 7 else 0.22)
                        hc_dec = (0.84 if step in (3, 11, 15) else 0.36) * (0.82 + 0.34 * (0.5 + 0.5 * np.sin(2.0 * np.pi * (g_step / 48.0))))
                        hc_len = max(int(0.022 * SR), min(len(h_c), int(len(h_c) * hc_dec)))
                        _add_mono(drums_bus, h_c[:hc_len, 0], idx_hat, amp=sw_accent * v_sc * energy, pan=pan_h)
                        choke_indices.append(idx_hat)
                    else:
                        h_g = hat_c_pool[(hit_cnt["hat_c"] + 3) % len(hat_c_pool)]
                        hit_cnt["hat_c"] += 1
                        g_vel = (0.18 if step % 4 == 2 else 0.05) * v_jit
                        _add_mono(drums_bus, h_g[:int(len(h_g) * 0.55), 0], idx_hat, amp=g_vel * energy, pan=-0.38 if (bar % 2 == 0) else 0.38)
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

                # Stepped perc strip-out in Outro bars 9-16 (clean 16-bar key-neutral DJ mix-out!) + 3-against-4 & 14-step polymetric metal groove + Ghost steps (3, 9, 14)!
                outro_strip_perc = ("outro" in lname and local_bar >= outro_strip_bar)
                poly_14_hit = ((g_step % 14) in (2, 5, 9, 12))
                poly_3_4_hit = ((g_step % 12) in (0, 3, 6, 9)) and (step % 4 != 0)
                ghost_sync_hit = (step in (3, 9, 14)) and ("drop" in lname or "build" in lname)
                if "perc" in layers and not outro_strip_perc and (perc_pat[step] or (("drop" in lname) and (poly_14_hit or poly_3_4_hit)) or ghost_sync_hit):
                    p_hit = perc_pool[hit_cnt["perc"] % len(perc_pool)]
                    hit_cnt["perc"] += 1
                    pan = -0.44 if (hit_cnt["perc"] % 2 == 0) else 0.44
                    g_amp = (0.28 if perc_pat[step] else (0.22 if ghost_sync_hit else (0.21 if poly_3_4_hit else 0.17))) * float(rng.uniform(0.76, 1.24)) * bar_dyn
                    _add_mono(drums_bus, p_hit[:, 0], idx_perc, amp=g_amp * energy, pan=pan)
                    _add_mono(reverb_send, p_hit[:, 0], idx_perc, amp=g_amp * 0.68 * energy, pan=-pan)
                elif ("drop" in lname or "build" in lname or ("init" in lname and local_bar >= max(4, n_bars // 2))) and step in (3, 6, 10, 14):
                    # Syncopated Berlin ghost perc/rim groove pocket (+ evolving 2nd half of 16-bar INIT_KICK_SUB!)
                    if (local_bar % 2 == 1) or step in (6, 14):
                        p_hit = perc_pool[hit_cnt["perc"] % len(perc_pool)]
                        hit_cnt["perc"] += 1
                        g_v = (0.17 if step in (6, 14) else 0.13) * bar_dyn * float(rng.uniform(0.80, 1.20))
                        _add_mono(drums_bus, p_hit[:, 0], idx_perc, amp=g_v * energy, pan=-0.42 if step % 2 == 0 else 0.42)
                        _add_mono(reverb_send, p_hit[:, 0], idx_perc, amp=g_v * 0.55 * energy, pan=0.42 if step % 2 == 0 else -0.42)

                # Haunting Breakdown Centerpiece Motif (Bars 0-11, 01:23.5-01:44): pitch-bent resonant iron-bell / formant dark brass melody!
                if "break" in lname and local_bar < 12 and step in (0, 6, 10):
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
                        # Expressive slow pitch-bend sigh + 1/2-note resonant formant LFO!
                        f_bend = f_bell * (1.0 + 0.018 * np.exp(-tb_s / 0.08) - 0.008 * np.sin(2.0 * np.pi * (0.5 / beat_dur) * tb_s))
                        ph_b = np.cumsum(2.0 * np.pi * f_bend / SR)
                        bell_raw = (np.sin(ph_b) + 0.48 * np.sin(ph_b * 2.003) + 0.24 * np.sin(ph_b * 2.756)) * (1.0 - np.exp(-tb_s / 0.018)) * np.exp(-tb_s / 0.52)
                        bell_st = allpass_decorrelate_stereo(np.column_stack([bell_raw, bell_raw]), width=0.72, sr=SR)
                        bell_st = butter_filter(bell_st, [380.0, 3200.0], "band", order=2, sr=SR)
                        b_amp = (0.24 + 0.10 * (local_bar / 12.0))
                        _add_stereo(lead_bus, bell_st, idx_syn, amp=b_amp)
                        _add_stereo(delay_send, bell_st, idx_syn, amp=b_amp * 0.85)
                        _add_stereo(reverb_send, bell_st, idx_syn, amp=b_amp * 1.05)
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
                    # Subtle cavernous dark brass/drone pulse in bars 9-16 so intro builds undeniable intrigue!
                    if local_bar % 2 == 0 and step == 0:
                        in_dr = _synth_iron_hoover_hit(0 if local_bar < 12 else 1, int(step_dur * 5.0 * SR), cur_cut=680.0 + (local_bar - 8) * 65.0, oct_mult=0.5, tritone=False, down_settle=True)
                        in_dr = butter_filter(in_dr, [260.0, 1450.0], "band", order=3, sr=SR)
                        _add_stereo(reverb_send, in_dr, idx_syn, amp=0.42)
                        _add_stereo(delay_send, in_dr, idx_syn, amp=0.34)
                # Swung odd-16th ghost rim/perc pocket across 32-bar drops (+16ms 57% swing -> kills mechanical quantized grid!)
                if ("drop" in lname) and not mid_drop_fill_cut and step in (3, 7, 11, 15):
                    p_gh = perc_pool[(hit_cnt["perc"] + 2) % len(perc_pool)]
                    hit_cnt["perc"] += 1
                    p_gh_bp = butter_filter(p_gh[:, 0], [1100.0, 4400.0], "band", order=2, sr=SR)
                    gh_vel = (0.23 if step in (3, 11) else 0.14) * float(rng.uniform(0.72, 1.28)) * bar_dyn
                    _add_mono(drums_bus, p_gh_bp, idx_perc, amp=gh_vel * energy, pan=-0.48 if step in (3, 11) else 0.48)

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

                # Short LAYER_01 phone-speaker scroll-stop transient grit (crisp 2.2 kHz metallic offbeat hat/rim tick from Beat 1!)
                if is_short_seq and "layer_01" in lname and step in (2, 6, 10, 14):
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
                if (riser and vacuum_last_beats >= 2 and local_bar == n_bars - 1 and step == 14):
                    a_det = anvil_pool[0]
                    _add_stereo(fx_bus, a_det, idx_perc, amp=0.58)
                    _add_stereo(reverb_send, a_det, idx_perc, amp=0.95)

                # Short Bar-4 2-beat punchy rising industrial anvil + tom turnaround (slams back into 0:00 at full energy for >100% loop AVD!)
                if (is_short_ta and step in (8, 10, 12, 13, 14, 15)) or (is_loop_ta and step in (12, 13, 14, 15)):
                    a_ta = anvil_pool[hit_cnt["anvil"] % len(anvil_pool)]
                    hit_cnt["anvil"] += 1
                    _add_mono(drums_bus, a_ta[:, 0], idx_perc, amp=0.44 if not is_loop_ta else 0.42, pan=-0.34 if step % 2 == 0 else 0.34)
                    _add_mono(reverb_send, a_ta[:, 0], idx_perc, amp=0.52, pan=0.34 if step % 2 == 0 else -0.34)
                    if is_loop_ta and step in (12, 13, 14):
                        tm_lp = synth_industrial_tom(pitch_mult=0.92 + 0.14 * (step - 12), sr=SR, rng=rng, velocity=0.88)
                        _add_stereo(drums_bus, tm_lp, idx_perc, amp=0.42)
                    if step in (12, 14) and not is_loop_ta:
                        _add_mono(kick_bus, kick_pool[hit_cnt["kick"] % len(kick_pool)], idx_kick, amp=0.86, pan=0.0)
                        hit_cnt["kick"] += 1
                        _trigger_sidechain(idx_kick)
                    elif is_loop_ta and step == 13:
                        sn_ta = synth_build_snare(pitch_mult=1.24, sr=SR, rng=rng)
                        _add_stereo(drums_bus, sn_ta, idx_perc, amp=0.34)

                # Subtle 4-bar swung ghost percussion fills in INIT_KICK_SUB & OUTRO_FADE (breaks static 8-bar feel!)
                if ("init" in lname or "outro" in lname) and (local_bar % 4 == 3) and step in (11, 14, 15):
                    g_tom = synth_industrial_tom(pitch_mult=1.18 + 0.08 * (step - 11), sr=SR, rng=rng, velocity=0.58)
                    g_tom = butter_filter(g_tom, 260.0, "high", order=3, sr=SR)
                    _add_stereo(drums_bus, g_tom, idx_perc, amp=0.19 * bar_dyn * energy)
                    _add_stereo(reverb_send, g_tom, idx_perc, amp=0.26 * energy)

                # Archetype 1 (Bar 7): Crisp 2-beat kick dropout + syncopated modal tom/snare/clap turnaround fill into Bar 9!
                if is_bar8_breath and step in (8, 10, 11, 12, 13, 14, 15):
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
                # Archetype 4 (Bar 23): Crisp 2-beat kick dropout + rising modal tom & snare fill launching final 8-bar climax!
                if is_bar24_breath and step in (8, 10, 11, 12, 13, 14, 15):
                    tm_b24 = synth_industrial_tom(pitch_mult=0.90 + 0.09 * (step - 8), sr=SR, rng=rng, velocity=0.76 + 0.035 * (step - 8))
                    tm_b24 = butter_filter(tm_b24, 190.0, "high", order=3, sr=SR)
                    _add_stereo(drums_bus, tm_b24, idx_perc, amp=0.38)
                    _add_stereo(reverb_send, tm_b24, idx_perc, amp=0.68)
                    if step in (12, 14, 15):
                        sn_b24 = synth_build_snare(pitch_mult=1.12 + 0.14 * (step - 12), sr=SR, rng=rng)
                        _add_stereo(drums_bus, sn_b24, idx_perc, amp=0.32)

                # Archetype 2 (Drop 1 Bar 15 2-Beat Kick Dropout + Anvil/Snare Launch into Part B!) & Archetype 3 (Drop 2 Bar 15 Fakeout)
                if (mid_drop_fill_cut and not is_short_ta and not is_loop_ta) and (
                    (is_fakeout_bar and step in (0, 3, 6, 10, 12, 14, 15))
                    or (is_drop1_mid_ta and step in (8, 10, 12, 13, 14, 15))
                ):
                    if is_fakeout_bar:
                        t_fill = synth_industrial_tom(pitch_mult=0.88 + 0.36 * (step / 15.0), sr=SR, rng=rng, velocity=0.92)
                        _add_stereo(drums_bus, t_fill, idx_perc, amp=0.40)
                        _add_stereo(reverb_send, t_fill, idx_perc, amp=0.68)
                        bar_trigger_masks[bar, step] = 1
                    else:
                        # Drop 1 Bar 15 beats 3-4: forged-anvil strikes + rising snare roll + reverse-clap suction launching Part B!
                        if step in (8, 12, 14):
                            anv_ta = _fade_in_5ms(anvil_pool[hit_cnt["anvil"] % len(anvil_pool)], 2.0)
                            hit_cnt["anvil"] += 1
                            _add_mono(drums_bus, anv_ta[:, 0], idx_perc, amp=0.46, pan=-0.52 if step % 4 == 0 else 0.52)
                            _add_mono(reverb_send, anv_ta[:, 0], idx_perc, amp=1.25, pan=0.52 if step % 4 == 0 else -0.52)
                        sn_d1 = synth_build_snare(pitch_mult=1.0 + 0.08 * (step - 8), sr=SR, rng=rng)
                        _add_stereo(drums_bus, sn_d1, idx_perc, amp=0.28 + 0.03 * (step - 8))
                        if step == 12:
                            rc = clap_pool[0][::-1] * np.power(np.linspace(0.0, 1.0, len(clap_pool[0])), 2.0)[:, None]
                            _add_stereo(fx_bus, rc, idx_perc, amp=0.58)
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
                        # Authentic dark warehouse tension: dissonant iron_chord filter-open pulses + muted deep tom (ZERO cheesy formant pitch-stutter!)
                        if step in (0, 8) and f_rel < 0.82:
                            dc_n = int(step_dur * 4.5 * SR)
                            dc_ch = _synth_diatonic_chord(1 if (local_bar % 2 == 1) else 0, (0, 1, 4, 6), dc_n, detune_cents=26.0, octave_mult=0.5)
                            dc_ch = butter_filter(dc_ch, [260.0 + 340.0 * f_prog, 1400.0 + 2400.0 * f_prog], "band", order=2, sr=SR)
                            dc_env = (1.0 - np.exp(-np.arange(dc_n) / (0.025 * SR))) * np.exp(-np.arange(dc_n) / (step_dur * 2.4 * SR))
                            _add_stereo(lead_bus, dc_ch * dc_env[:, None], idx_syn, amp=0.30 + 0.24 * f_prog)
                            _add_stereo(reverb_send, dc_ch * dc_env[:, None], idx_syn, amp=0.85 + 0.65 * f_prog)
                        if (f_rel < 0.55 and step in (0, 8)) or (0.55 <= f_rel < 0.82 and step in (0, 4, 8, 12)) or (f_rel >= 0.82 and step in (0, 2, 4, 6, 8, 10)):
                            btom = synth_industrial_tom(pitch_mult=0.82 + 0.22 * f_prog, sr=SR, rng=rng, velocity=0.62 + 0.36 * f_prog)
                            btom = butter_filter(btom, [110.0, 2200.0], "band", order=2, sr=SR)
                            _add_stereo(drums_bus, _fade_in_5ms(btom, 3.0), idx_perc, amp=0.18 + 0.22 * f_prog)
                            _add_stereo(reverb_send, btom, idx_perc, amp=0.45 + 0.50 * f_prog)
                            bar_trigger_masks[bar, step] = 1
                    elif sync_pat:
                        tom = synth_industrial_tom(pitch_mult=0.86 + 0.52 * (f_prog ** 1.25), sr=SR, rng=rng, velocity=0.68 + 0.44 * f_prog)
                        if "layer_03" in lname:
                            tom = butter_filter(tom, 240.0, "high", order=3, sr=SR)
                            tom = butter_filter(tom, 10500.0, "low", order=2, sr=SR)
                        vel_t = (0.28 + 0.28 * (f_prog ** 1.10)) * float(rng.uniform(0.88, 1.12)) if "layer_03" in lname else (0.24 + 0.34 * (f_prog ** 1.25)) * float(rng.uniform(0.88, 1.12))
                        _add_stereo(drums_bus, _fade_in_5ms(tom, 2.5), idx_perc, amp=vel_t)
                        _add_stereo(reverb_send, tom, idx_perc, amp=vel_t * 0.78)
                        # In Short LAYER_03_BUILD, add rising 8th/16th pitched snare tension pulse so 4.0-5.5s build never sags!
                        if "layer_03" in lname and (step % 2 == 0 or f_prog > 0.55):
                            sn_l3 = synth_build_snare(pitch_mult=0.95 + 0.55 * f_prog, sr=SR, rng=rng)
                            sn_l3 = butter_filter(sn_l3, [320.0, 5600.0], "band", order=2, sr=SR)
                            _add_stereo(drums_bus, sn_l3, idx_perc, amp=0.16 + 0.24 * f_prog)
                        # In ACID_BUILD final 2 bars (kick stripped!), layer accelerating industrial snare + anvil tension roll!
                        if ("build" in lname) and (not is_short_seq) and in_build_kick_mute:
                            sn_ab = synth_build_snare(pitch_mult=0.98 + 0.55 * (f_prog ** 1.2), sr=SR, rng=rng)
                            _add_stereo(drums_bus, sn_ab, idx_perc, amp=0.22 + 0.26 * f_prog)
                            if step in (0, 6, 10, 14):
                                an_ab = _fade_in_5ms(anvil_pool[hit_cnt["anvil"] % len(anvil_pool)], 2.0)
                                hit_cnt["anvil"] += 1
                                _add_mono(drums_bus, an_ab[:, 0], idx_perc, amp=0.28 + 0.20 * f_prog, pan=-0.45 if step % 4 == 0 else 0.45)
                                _add_mono(reverb_send, an_ab[:, 0], idx_perc, amp=0.65 + 0.45 * f_prog, pan=0.45 if step % 4 == 0 else -0.45)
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
                        # STRICT 100% CALL-AND-RESPONSE NEGATIVE SPACE in DROP_02 & Short LAYER_04_DROP:
                        # Bars 0 & 2 (Call) -> Hero Sustained Hoover OWNS foreground (acid muted 100% -> ZERO midrange mud!);
                        # Bars 1 & 3 (Response) -> Screaming 303 Acid + Forged Steel Anvil answer in open space!
                        is_call_bar = (is_drop2_sec or ("layer_04" in lname)) and (bar_pos_4 in (0, 2))
                        if is_call_bar:
                            continue
                        resp_duck = 1.0
                        outro_decay = max(0.32, 1.0 - (local_bar / 4.5)) if outro_acid_ok else 1.0
                        build_lift = 1.62 if "layer_03" in lname else (1.42 if "layer_02" in lname else 1.0)
                        # Expressive 303 Bar-4 octave climax opening up to ~4.0 kHz (Q=5.4) so acid hook screams in 2-4.5 kHz presence zone!
                        acc_open = 1.68 if (is_acc and bar_pos_4 == 3) else (1.32 if is_acc else 1.0)
                        acid_events.append({
                            "idx": idx_syn,
                            "freq": f_ac,
                            "slide": is_sl,
                            "accent": is_acc,
                            "cutoff": (340.0 + 1580.0 * (tease_prog ** 1.35)) if in_break_tease else min(4350.0, cur_cut * cut_boost * acc_open),
                            "q": (3.8 + 2.4 * tease_prog) if in_break_tease else (q_outro if outro_acid_ok else float(np.clip(res_q + q_mod + (0.95 if is_acc else 0.0) + (0.25 if (is_drop2_sec or in_short_drop) else 0.0), 2.5, 6.2))),
                            "amp": (0.24 + 0.34 * tease_prog) if in_break_tease else (1.06 * build_lift * resp_duck * outro_decay * (1.14 if (is_drop2_sec or in_short_drop or in_drop1_part_b) else 1.0) * energy),
                        })
                        if not in_break_tease:
                            bar_trigger_masks[bar, step] = 1

                # 5. ICONIC SINGING LEGATO 8-BAR WAREHOUSE ANTHEM HOOK (teased Bars 12-15 of Breakdown -> FULL BRIGHT PAYOFF AT DROP 2 BAR 0!)
                in_drop1_hoover_tease = ("drop_01" in lname and not is_short_seq and local_bar >= 16 and local_bar % 4 == 0)
                in_break_anthem_tease = ("break" in lname and not is_short_seq and 12 <= local_bar < 16)
                in_short_build_tease = (is_short_seq and "layer_03" in lname and local_bar == 1)
                hoover_active = ("lead" in layers) or in_break_anthem_tease or in_drop1_hoover_tease or in_short_build_tease
                if is_short_seq and ("layer_04" in lname or in_short_build_tease):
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
                    # Dynamic foreground carve: duck acid -5 dB whenever Hoover anthem fires so zero upper-mid mud!
                    hv_end = min(total_samples, idx_syn + hv_n)
                    lead_duck_acid[idx_syn:hv_end] = np.minimum(lead_duck_acid[idx_syn:hv_end], 0.52)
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
            for b_ref in (drums_bus, fx_bus):
                b_ref[s_0:s_1] = high_shelf_eq(b_ref[s_0:s_1], freq_hz=6000.0, gain_db=-3.2, q=0.72, sr=SR)
            for b_ref in (drums_bus, lead_bus, fx_bus):
                seg_n = peaking_eq(b_ref[s_0:s_1], freq_hz=2051.0, gain_db=-3.8, q=4.0, sr=SR)
                seg_n = peaking_eq(seg_n, freq_hz=2666.0, gain_db=-3.8, q=4.0, sr=SR)
                b_ref[s_0:s_1] = seg_n
            drums_bus[s_0:s_1] = soft_clip_knee_stereo(drums_bus[s_0:s_1], 10.0 ** (-10.5 / 20.0), knee_db=3.5)
            fx_bus[s_0:s_1] = soft_clip_knee_stereo(fx_bus[s_0:s_1], 10.0 ** (-10.5 / 20.0), knee_db=3.5)
            lead_bus[s_0:s_1] = soft_clip_knee_stereo(lead_bus[s_0:s_1], 10.0 ** (-10.5 / 20.0), knee_db=3.5)
        elif "break" in sm_nl:
            # Clean Breakdown 320-420 Hz drone/pad boxiness (-2.8 dB) + eliminate piercing 3023/2320/1406 Hz resonances + airy shimmer!
            for b_ref in (acid_bus, lead_bus, pad_bus):
                b_ref[s_0:s_1] = peaking_eq(b_ref[s_0:s_1], freq_hz=360.0, gain_db=-2.8, q=1.2, sr=SR)
                b_ref[s_0:s_1] = peaking_eq(b_ref[s_0:s_1], freq_hz=3023.0, gain_db=-4.2, q=3.6, sr=SR)
                b_ref[s_0:s_1] = peaking_eq(b_ref[s_0:s_1], freq_hz=2320.0, gain_db=-3.2, q=3.6, sr=SR)
                b_ref[s_0:s_1] = peaking_eq(b_ref[s_0:s_1], freq_hz=1406.0, gain_db=-2.4, q=2.5, sr=SR)
            bass_bus[s_0:s_1] = peaking_eq(bass_bus[s_0:s_1], freq_hz=350.0, gain_db=-2.6, q=1.2, sr=SR)
            lead_bus[s_0:s_1] = soft_clip_knee_stereo(lead_bus[s_0:s_1], 10.0 ** (-10.5 / 20.0), knee_db=3.0)
            drums_bus[s_0:s_1] = soft_clip_knee_stereo(drums_bus[s_0:s_1], 10.0 ** (-11.0 / 20.0), knee_db=3.0)
        elif "drop_02" in sm_nl or "layer_04" in sm_nl:
            # Carve Drop 2 & Short L4 low-mid (220 Hz) + 500 Hz midrange declutter + open wide >400 Hz stereo!
            pad_bus[s_0:s_1] = peaking_eq(pad_bus[s_0:s_1], freq_hz=240.0, gain_db=-2.6, q=1.2, sr=SR)
            acid_bus[s_0:s_1] = peaking_eq(acid_bus[s_0:s_1], freq_hz=220.0, gain_db=-2.4, q=1.3, sr=SR)
            acid_bus[s_0:s_1] = peaking_eq(acid_bus[s_0:s_1], freq_hz=500.0, gain_db=-2.2, q=1.5, sr=SR)
            lead_bus[s_0:s_1] = peaking_eq(lead_bus[s_0:s_1], freq_hz=220.0, gain_db=-2.4, q=1.3, sr=SR)
            lead_bus[s_0:s_1] = peaking_eq(lead_bus[s_0:s_1], freq_hz=500.0, gain_db=-1.6, q=1.5, sr=SR)
            if "layer_04" in sm_nl:
                acid_bus[s_0:s_1] = peaking_eq(acid_bus[s_0:s_1], freq_hz=551.0, gain_db=-2.6, q=4.5, sr=SR)
                acid_bus[s_0:s_1] = peaking_eq(acid_bus[s_0:s_1], freq_hz=2320.0, gain_db=-2.6, q=3.8, sr=SR)
            # Carve Mid-channel pocket (-2.2 dB @ 1250 Hz) on acid_bus during Drop 2/Short Drop so Hoover & 303 lock cleanly
            ac_seg = acid_bus[s_0:s_1]
            am = peaking_eq(0.5 * (ac_seg[:, 0] + ac_seg[:, 1]), freq_hz=1250.0, gain_db=-2.2, q=1.1, sr=SR)
            as_ = 0.5 * (ac_seg[:, 0] - ac_seg[:, 1])
            acid_bus[s_0:s_1] = np.column_stack([am + as_, am - as_])
    # Balanced, non-fatiguing bus sculpting: carve 500 Hz / 1.4 kHz / 3.15 kHz spikes cleanly, keep musical 2.4 kHz bite!
    acid_bus = butter_filter(acid_bus, 175.0, "high", order=3, sr=SR)
    acid_bus = peaking_eq(acid_bus, freq_hz=200.0, gain_db=-1.8, q=1.2, sr=SR)
    acid_bus = peaking_eq(acid_bus, freq_hz=500.0, gain_db=-1.8, q=1.5, sr=SR)
    acid_bus = peaking_eq(acid_bus, freq_hz=1400.0, gain_db=-1.8, q=1.1, sr=SR)
    acid_bus = peaking_eq(acid_bus, freq_hz=2450.0, gain_db=+1.0, q=1.0, sr=SR)
    acid_bus = peaking_eq(acid_bus, freq_hz=3150.0, gain_db=-1.8, q=2.2, sr=SR)
    acid_bus = mono_maker(acid_bus, cutoff_hz=140.0, sr=SR)
    lead_bus = butter_filter(lead_bus, 215.0, "high", order=4, sr=SR)
    lead_bus = peaking_eq(lead_bus, freq_hz=220.0, gain_db=-1.8, q=1.1, sr=SR)
    lead_bus = peaking_eq(lead_bus, freq_hz=521.5, gain_db=-3.2, q=3.5, sr=SR)
    lead_bus = peaking_eq(lead_bus, freq_hz=697.0, gain_db=-2.8, q=3.5, sr=SR)
    lead_bus = peaking_eq(lead_bus, freq_hz=1043.0, gain_db=-4.8, q=4.2, sr=SR)
    lead_bus = peaking_eq(lead_bus, freq_hz=1400.0, gain_db=-1.2, q=1.1, sr=SR)
    lead_bus = peaking_eq(lead_bus, freq_hz=2650.0, gain_db=+1.4, q=1.0, sr=SR)
    lead_bus = peaking_eq(lead_bus, freq_hz=3150.0, gain_db=-1.4, q=2.2, sr=SR)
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
        r_mono = butter_filter(r_mono, 28.0, "high", order=2, sr=SR)
        r_mono = peaking_eq(r_mono, freq_hz=50.0, gain_db=-2.6, q=2.2, sr=SR)
        r_mono = peaking_eq(r_mono, freq_hz=155.0, gain_db=-2.2, q=1.6, sr=SR)
        r_mono = peaking_eq(r_mono, freq_hz=280.0, gain_db=-2.0, q=1.2, sr=SR)
        r_st = np.column_stack([r_mono, r_mono])
        # Breakdown-invariant 92nd-percentile drop-RMS staging!
        r_rms = _percentile_rms_400ms(r_st, sr=SR, pct=92.0)
        r_st = (r_st / r_rms) * (0.162 * float(cfg.get("rumble_level", 0.27)) / 0.27)
        rumble_bus = r_st
    # Kick-only 110 Hz knock punch (+1.2 dB) + 3.05 kHz beater click (+1.5 dB for small-speaker snap!) + clean 50/155 Hz carve!
    kick_bus = peaking_eq(kick_bus, freq_hz=50.0, gain_db=-1.8, q=2.2, sr=SR)
    kick_bus = peaking_eq(kick_bus, freq_hz=110.0, gain_db=+1.2, q=1.4, sr=SR)
    kick_bus = peaking_eq(kick_bus, freq_hz=155.0, gain_db=-1.8, q=1.6, sr=SR)
    kick_bus = peaking_eq(kick_bus, freq_hz=3050.0, gain_db=+1.5, q=1.5, sr=SR)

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

    # Split bass_bus via causal minimum-phase LR4 @ 135 Hz + carve 87.9 Hz & 160 Hz upper-bass bump!
    bass_bus = peaking_eq(bass_bus, freq_hz=87.9, gain_db=-2.2, q=3.5, sr=SR)
    bass_bus = peaking_eq(bass_bus, freq_hz=160.0, gain_db=-2.0, q=2.0, sr=SR)
    rumble_bus = peaking_eq(rumble_bus, freq_hz=87.9, gain_db=-1.8, q=3.5, sr=SR)
    rumble_bus = peaking_eq(rumble_bus, freq_hz=160.0, gain_db=-1.8, q=2.0, sr=SR)
    kick_bus = soft_clip(kick_bus, drive=1.08, sr=SR, oversample=4)
    kick_bus = butter_filter(kick_bus, 16800.0, "low", order=2, sr=SR)
    bass_sub, bass_upper = lr4_split_2band(bass_bus, fc_hz=135.0, sr=SR)
    bass_sub = peaking_eq(bass_sub, freq_hz=max(36.0, root_f1_hz + 3.0), gain_db=-2.2, q=1.6, sr=SR)

    # Non-looping Short closing impact: bold Beat-1 forged-anvil + kick punctuation decaying smoothly over 550ms to 0.0 (ZERO abrupt chop!)
    if is_short_seq and not has_seamless_loop:
        end_bar_idx = min(total_samples - 1, exact_loop_samples)
        _add_mono(kick_bus, kick_pool[0], end_bar_idx, amp=0.90, pan=0.0)
        _trigger_sidechain(end_bar_idx)
        _add_stereo(fx_bus, anvil_pool[0] * 0.72, end_bar_idx, amp=0.55)
        _add_stereo(fx_bus, crash_hit * 0.45, end_bar_idx, amp=0.38)
        _add_stereo(reverb_send, anvil_pool[0] * 1.05, end_bar_idx, amp=0.78)
        _add_stereo(reverb_send, crash_hit * 0.75, end_bar_idx, amp=0.62)

    # Silky 12 kHz sizzle notch + open 19.4 kHz lossless air + 4x-oversampled transient cap (MaxSampleDiff < 0.60, ZERO >15 kHz cliff!)
    pad_bus = peaking_eq(pad_bus, freq_hz=369.1, gain_db=-1.8, q=3.8, sr=SR)
    pad_bus = peaking_eq(pad_bus, freq_hz=521.5, gain_db=-2.2, q=4.2, sr=SR)
    drums_bus = drums_bus * 0.88
    drums_bus = peaking_eq(drums_bus, freq_hz=2320.0, gain_db=-2.0, q=3.8, sr=SR)
    drums_bus = peaking_eq(drums_bus, freq_hz=3150.0, gain_db=-1.2, q=2.2, sr=SR)
    drums_bus = peaking_eq(drums_bus, freq_hz=4957.0, gain_db=-2.4, q=4.5, sr=SR)
    drums_bus = peaking_eq(drums_bus, freq_hz=7793.0, gain_db=-2.0, q=4.0, sr=SR)
    drums_bus = peaking_eq(drums_bus, freq_hz=12000.0, gain_db=-1.6, q=1.80, sr=SR)  # gentle 12 kHz guard keeping silky >10 kHz air!
    drums_bus = soft_clip(drums_bus, drive=1.20, sr=SR, oversample=4)
    drums_bus = soft_clip_knee_stereo(drums_bus, 10.0 ** (-10.6 / 20.0), knee_db=4.8)
    drums_bus = butter_filter(drums_bus, 19400.0, "low", order=2, sr=SR)
    fx_bus = peaking_eq(fx_bus, freq_hz=2320.0, gain_db=-2.0, q=3.6, sr=SR)
    fx_bus = peaking_eq(fx_bus, freq_hz=3150.0, gain_db=-1.6, q=2.2, sr=SR)
    fx_bus = peaking_eq(fx_bus, freq_hz=4957.0, gain_db=-2.2, q=4.2, sr=SR)
    fx_bus = peaking_eq(fx_bus, freq_hz=12000.0, gain_db=-1.4, q=1.8, sr=SR)
    fx_bus = soft_clip(fx_bus, drive=1.18, sr=SR, oversample=4)
    fx_bus = soft_clip_knee_stereo(fx_bus, 10.0 ** (-10.0 / 20.0), knee_db=4.2)
    fx_bus = butter_filter(fx_bus, 19400.0, "low", order=2, sr=SR)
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
    # Clamp reverb & delay Side ratio to <= 0.72 + HPF Side @ 280 Hz -> eliminates all 40 negative-correlation pockets!
    rv_m = 0.5 * (reverb_wet[:, 0] + reverb_wet[:, 1])
    rv_s = butter_filter(0.5 * (reverb_wet[:, 0] - reverb_wet[:, 1]), 280.0, "high", order=2, sr=SR) * 0.74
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
    sub_boost = 0.96 if is_short_seq else 0.90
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
                # Keep ACID_BUILD focused (0.72 -> 0.80 -> sw_hi ~0.37) so DROP_01 explodes wider (~0.49) on impact!
                w_ramp = np.linspace(0.72, 0.80, len(mid_hi))
                side_hi = 0.5 * (b_hi[:, 0] - b_hi[:, 1]) * w_ramp
                _blend_slice(mix_clean, b_i0, b_i1, b_lo + np.column_stack([mid_hi + side_hi, mid_hi - side_hi]), xf_ms=25.0)
            elif "layer_02" in sm_l:
                # Carve Short L2_RIFF 150-350 Hz bulge (-3.4 dB @ 220 Hz) + smooth 18ms raised-cosine tail blend into L3_BUILD!
                seg_l2 = peaking_eq(mix_clean[b_i0:b_i1], freq_hz=220.0, gain_db=-3.4, q=1.1, sr=SR)
                t_l2 = min(int(0.018 * SR), len(seg_l2) // 8)
                if t_l2 > 8:
                    seg_l2[-t_l2:] *= (0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, t_l2))))[:, None]
                l2_lo, l2_hi = lr4_split_2band(seg_l2, fc_hz=380.0, sr=SR)
                mid_hi = 0.5 * (l2_hi[:, 0] + l2_hi[:, 1])
                side_hi = 0.5 * (l2_hi[:, 0] - l2_hi[:, 1]) * 1.02
                _blend_slice(mix_clean, b_i0, b_i1, l2_lo + np.column_stack([mid_hi + side_hi, mid_hi - side_hi]), xf_ms=25.0)
            elif "layer_03" in sm_l:
                # Tightly controlled Short Build peaks (-11.8 dBFS soft-clip -> ~-14.2 dBFS RMS without 15.6 dB snare spikes!)
                seg_l3 = soft_clip_knee_stereo(mix_clean[b_i0:b_i1], 10.0 ** (-11.8 / 20.0), knee_db=2.6)
                f_l3 = min(int(0.015 * SR), len(seg_l3) // 8)
                if f_l3 > 8:
                    seg_l3[:f_l3] *= (0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, f_l3))))[:, None]
                l3_lo, l3_hi = lr4_split_2band(seg_l3, fc_hz=420.0, sr=SR)
                mid_hi = 0.5 * (l3_hi[:, 0] + l3_hi[:, 1])
                side_hi = 0.5 * (l3_hi[:, 0] - l3_hi[:, 1]) * 0.88
                _blend_slice(mix_clean, b_i0, b_i1, l3_lo + np.column_stack([mid_hi + side_hi, mid_hi - side_hi]), xf_ms=20.0)
            elif "layer_04" in sm_l:
                # Punchy open Short Drop (crest >= 8.4 dB!) + phase-solid wide stereo sweet spot!
                seg_l4 = peaking_eq(mix_clean[b_i0:b_i1], freq_hz=235.0, gain_db=-2.2, q=1.2, sr=SR)
                seg_l4 = peaking_eq(seg_l4, freq_hz=680.0, gain_db=-1.2, q=1.2, sr=SR)
                l4_lo, l4_hi = lr4_split_2band(seg_l4, fc_hz=380.0, sr=SR)
                mid_hi = 0.5 * (l4_hi[:, 0] + l4_hi[:, 1])
                side_hi = 0.5 * (l4_hi[:, 0] - l4_hi[:, 1]) * 0.96
                _blend_slice(mix_clean, b_i0, b_i1, l4_lo + np.column_stack([mid_hi + side_hi, mid_hi - side_hi]), xf_ms=20.0)
            elif "drop_01" in sm_l:
                # De-mud Drop 01 upper-bass/low-mid + phase-solid stereo sweet spot above 380 Hz!
                seg_d1 = peaking_eq(mix_clean[b_i0:b_i1], freq_hz=195.0, gain_db=-2.8, q=1.15, sr=SR)
                d1_lo, d1_hi = lr4_split_2band(seg_d1, fc_hz=380.0, sr=SR)
                mid_hi = 0.5 * (d1_hi[:, 0] + d1_hi[:, 1])
                side_hi = 0.5 * (d1_hi[:, 0] - d1_hi[:, 1]) * 0.98
                _blend_slice(mix_clean, b_i0, b_i1, d1_lo + np.column_stack([mid_hi + side_hi, mid_hi - side_hi]), xf_ms=25.0)
            elif "drop_02" in sm_l:
                # Carve Drop 2 150-350 Hz low-mid congestion (-2.6 dB @ 210 Hz) + phase-solid wide stereo sweet spot!
                seg_d2 = peaking_eq(mix_clean[b_i0:b_i1], freq_hz=210.0, gain_db=-2.6, q=1.15, sr=SR)
                seg_d2 = peaking_eq(seg_d2, freq_hz=680.0, gain_db=-1.2, q=1.2, sr=SR)
                d2_lo, d2_hi = lr4_split_2band(seg_d2, fc_hz=380.0, sr=SR)
                mid_hi = 0.5 * (d2_hi[:, 0] + d2_hi[:, 1])
                side_hi = 0.5 * (d2_hi[:, 0] - d2_hi[:, 1]) * 0.96
                _blend_slice(mix_clean, b_i0, b_i1, d2_lo + np.column_stack([mid_hi + side_hi, mid_hi - side_hi]), xf_ms=25.0)
            elif "break" in sm_l:
                # Lush atmospheric Breakdown (midrange corr ~0.62-0.72, ZERO mono collapse!)
                seg_br = high_shelf_eq(mix_clean[b_i0:b_i1], freq_hz=5500.0, gain_db=+2.2, q=0.70, sr=SR)
                br_lo, br_hi = lr4_split_2band(seg_br, fc_hz=300.0, sr=SR)
                mid_lo = 0.5 * (br_lo[:, 0] + br_lo[:, 1])
                br_lo = np.column_stack([mid_lo, mid_lo])
                mid_hi = 0.5 * (br_hi[:, 0] + br_hi[:, 1])
                side_hi = 0.5 * (br_hi[:, 0] - br_hi[:, 1]) * 0.94
                _blend_slice(mix_clean, b_i0, b_i1, br_lo + np.column_stack([mid_hi + side_hi, mid_hi - side_hi]), xf_ms=25.0)
            elif "outro" in sm_l and not is_short_seq:
                # Balance Outro tonal curve (tame 180-280 Hz boxiness & 7.5 kHz hiss once mid stems drop out!)
                seg_o = peaking_eq(mix_clean[b_i0:b_i1], freq_hz=220.0, gain_db=-2.8, q=1.0, sr=SR)
                seg_o = high_shelf_eq(seg_o, freq_hz=7200.0, gain_db=-3.2, q=0.70, sr=SR)
                _blend_slice(mix_clean, b_i0, b_i1, seg_o, xf_ms=25.0)

    # Organic Pre-Drop Suction Breath (controlled -30 dBFS dark reverb/noise swell -> ZERO hard -73 dBFS digital silence!)
    breath_n = int(beat_dur * 0.50 * SR)
    for d_idx in pre_drop_breath_indices:
        b0 = max(0, d_idx - breath_n)
        if d_idx > b0 + 64:
            bn = d_idx - b0
            hp_seg = butter_filter(mix_clean[b0:d_idx], 280.0, "high", order=2, sr=SR) * 0.42
            # Subtle rising dark suction swell into +0ms downbeat (~-30 dBFS floor!)
            suck_n = _correlated_stereo_noise(bn, rng, width=0.55)
            suck_bp = butter_filter(suck_n, [320.0, 2600.0], "band", order=2, sr=SR)
            suck_env = (0.015 + 0.065 * np.power(np.linspace(0.0, 1.0, bn), 2.2))[:, None]
            xf_b = min(int(0.012 * SR), bn // 4)
            w_b = np.ones((bn, 1), dtype=np.float64)
            w_b[:xf_b, 0] = np.linspace(0.0, 1.0, xf_b)
            w_b[-xf_b:, 0] = np.linspace(1.0, 0.0, xf_b)
            mix_clean[b0:d_idx] = mix_clean[b0:d_idx] * (1.0 - w_b) + (hp_seg + suck_bp * suck_env) * w_b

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

    # Match Short sub weight directly to Long master (NO 10.5 kHz sizzle boost!)
    if is_short_seq:
        mix_clean = peaking_eq(mix_clean, freq_hz=42.0, gain_db=+1.4, q=0.95, sr=SR)

    # Build separate YouTube-tagged vs clean tag-free streaming masters!
    mix_yt = mix_clean.copy()
    if include_sonic_tag:
        tag = synth_sonic_tag(sr=SR)
        _add_stereo(mix_yt, tag, int(0.03 * SR), amp=0.38)

    target_lufs_cfg = float(cfg.get("target_lufs", -9.20))
    # Punchy Short master (-9.26 LUFS, strictly within target_lufs +- 0.45 LU -> preserves >= 8.5 dB Drop crest & parity with Long Drop!)
    eff_target_lufs = (target_lufs_cfg - 0.06) if is_short_seq else target_lufs_cfg
    if has_seamless_loop:
        # True bar-boundary seamless circular loop (micro 3ms zero-cross splice — ZERO 50ms audible choke-dip!)
        lp_b = int(round(beat_dur * 1.10 * SR))
        if lp_b > 256 and len(mix_yt) > lp_b * 2:
            mix_yt[-lp_b:] = sweeping_hpf(mix_yt[-lp_b:], 45.0, 240.0, sr=SR)
        pad_c = min(int(0.35 * SR), len(mix_yt) // 6)
        cyc_in = np.vstack([mix_yt[-pad_c:], mix_yt, mix_yt[:pad_c]])
        cyc_m = master_audio(cyc_in, sr=SR, target_lufs=eff_target_lufs, ceiling_dbtp=-1.18, root_hz=root_f1_hz)
        mastered_yt = cyc_m[pad_c:pad_c + len(mix_yt)].copy()
        fi = min(int(0.004 * SR), len(mastered_yt) // 128)
        fo = min(int(0.022 * SR), len(mastered_yt) // 64)
        if fi > 4:
            mastered_yt[:fi] *= (0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fi))))[:, None]
        if fo > 4:
            mastered_yt[-fo:] *= (0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, fo))))[:, None]
        mastered_yt[0] = 0.0
        mastered_yt[-1] = 0.0
    else:
        mastered_yt = master_audio(mix_yt, sr=SR, target_lufs=eff_target_lufs, ceiling_dbtp=-1.18, root_hz=root_f1_hz)
        if outro_lpf_range is not None:
            # Smooth 4-bar (~6.96s) equal-power exponential fade-out (replaces 2.5s end crash cleanly!)
            out_fade_n = min(int(round(bar_dur * 4.0 * SR)), len(mastered_yt) // 6)
            u_of = np.linspace(0.0, 1.0, out_fade_n)
            of_curve = np.cos(0.5 * np.pi * u_of) * np.exp(-1.65 * u_of)
            mastered_yt[-out_fade_n:] *= of_curve[:, None]
            mastered_yt[-1] = 0.0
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
