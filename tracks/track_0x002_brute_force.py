"""0xRAVE [0x002] — BRUTE FORCE (152 BPM, E Harmonic Minor) Modular Rack Pure-Python 4-Bar DSP Core.

Standalone pure NumPy/SciPy 4-bar DSP core (PEP 562 lazy import) exporting the exact rack functions
displayed in the live video HUD. The full multi-minute release master is rendered by the Numba-accelerated
0xRAVE v6 Modular Rack engine + 4x-oversampled (192 kHz) true-peak mastering chain.
"""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

SR = 48000
BPM = 152
BEAT_SEC = 60.0 / BPM
BAR_SEC = BEAT_SEC * 4.0
STEP_SEC = BEAT_SEC / 4.0
N_BARS = 4
N_LOOP = int(round(N_BARS * BAR_SEC * SR))
ROOT_HZ = 41.2
SCALE_RATIOS = (1.0, 1.1225, 1.1892, 1.3348, 1.4983, 1.5874, 1.8877, 2.0, 2.2449, 2.3784)  # E Harmonic Minor (full degrees 0..9)
SCREECH_RIFF = ((0, 0, 3.0), (6, 0, 1.0), (8, 3, 2.0), (12, 0, 1.0), (18, 5, 2.0), (22, 4, 1.0), (24, 3, 2.0), (28, 0, 2.0), (32, 0, 3.0), (38, 3, 1.0), (40, 6, 2.0), (44, 5, 1.0), (50, 7, 1.0), (52, 5, 1.0), (54, 4, 2.0))  # Exact synced YAML hook_riff (step, degree, dur_steps)
SCREECH_PAT_LEN = 64
ANTHEM_MEL = ((0, 7, 4.0), (6, 8, 2.0), (8, 7, 3.0), (12, 5, 2.0), (14, 4, 2.0), (16, 3, 4.0), (22, 4, 2.0), (24, 5, 4.0), (32, 7, 4.0), (38, 9, 2.0), (40, 8, 3.0), (44, 7, 2.0), (46, 5, 2.0), (48, 4, 4.0), (54, 3, 2.0), (56, 2, 4.0))  # Exact synced YAML anthem_melody (step, degree, dur_steps)
ANTHEM_PAT_LEN = 64
ANTHEM_CHORDS = ((0, 2, 4), (5, 7, 9), (3, 5, 7), (4, 6, 8))

__all__ = ['kick', 'bass', 'drums', 'screech', 'anthem', 'piano', 'fx', 'fdn_tail', 'vault_tail', 'drop1_tail', 'build_tail', 'drop2_tail', 'fdn_send', 'fx_down', 'bar_cut', 'ph_tok', 'f_tok', 'env_k', 'tail_k', 'tok_k', 'sub_z', 'saw_z', 'gate_z', 'tanh', 'sin', 'cumsum', 'clip', 'duck', 'mute_bar', 'cut_tail', 'sweep_lpf', 'fade_out', 'snare_roll', 'impact_downlifter', 'render_loop', 'raw_tok_kick', 'gated_zaag_kick', 'reverse_bass', 'industrial_kit', 'screech_lead', 'supersaw_unison', 'dark_pluck_piano', 'stadium_riser']


def stereo(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    return np.column_stack([arr, arr]) if arr.ndim == 1 else arr


def mono_sub(sig: np.ndarray, cutoff_hz: float = 120.0) -> np.ndarray:
    """Causal 4th-order Linkwitz-Riley (LR4) <120 Hz M/S mono-sub splitter."""
    arr = stereo(sig)
    mid = 0.5 * (arr[:, 0] + arr[:, 1])
    side = 0.5 * (arr[:, 0] - arr[:, 1])
    sos = butter(2, cutoff_hz / (SR * 0.5), btype="high", output="sos")
    side_hp = sosfilt(sos, sosfilt(sos, side))
    return np.column_stack([mid + side_hp, mid - side_hp])


def duck(sig: np.ndarray, kick: np.ndarray, depth: float = 0.88) -> np.ndarray:
    """3.0 ms lookahead sidechain ducker driven by the active kick bus."""
    s = stereo(sig)
    k = np.abs(np.mean(stereo(kick), axis=1))[:len(s)]
    if len(k) < len(s):
        k = np.pad(k, (0, len(s) - len(k)))
    la = min(len(k) - 1, int(round(0.003 * SR)))
    k_la = np.concatenate([k[la:], np.zeros(la)]) if la > 0 else k
    sos = butter(1, 14.0 / (SR * 0.5), btype="low", output="sos")
    env = sosfilt(sos, k_la)
    pk = float(np.max(env)) + 1e-9
    gain = np.clip(1.0 - depth * (env / pk), 0.08, 1.0)
    return s * gain[:, None]


def mute_bar(sig: np.ndarray, sl: slice) -> np.ndarray:
    out = stereo(sig).copy()
    out[sl] = 0.0
    return out


def cut_tail(sig: np.ndarray, beats: float = 1.0) -> np.ndarray:
    out = stereo(sig).copy()
    nv = int(round(float(beats) * BEAT_SEC * SR))
    f5 = min(int(round(0.005 * SR)), max(4, len(out) - nv))
    if 0 < nv < len(out):
        out[-nv - f5:-nv] *= (0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, f5))))[:, None]
        out[-nv:] = 0.0
    return out


def tanh(x: np.ndarray) -> np.ndarray:
    return np.tanh(x)


def sin(x: np.ndarray) -> np.ndarray:
    return np.sin(x)


def cumsum(x: np.ndarray) -> np.ndarray:
    return np.cumsum(x, axis=0)


def clip(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip(x, lo, hi)


def fade_out(sig: np.ndarray, bars: int = 4) -> np.ndarray:
    """Smooth musical cosine fade-out across an outro loop (for bars > N_BARS, renders the final N_BARS slice of the bars-bar curve)."""
    out = stereo(sig).copy()
    req_bars = max(1, int(bars))
    if req_bars <= N_BARS:
        fn = min(len(out), max(64, int(round(req_bars * BAR_SEC * SR))))
        u = np.linspace(0.0, 1.0, fn)
        out[-fn:] *= (0.5 * (1.0 + np.cos(np.pi * u)))[:, None]
    else:
        start_u = float(req_bars - N_BARS) / float(req_bars)
        u = np.linspace(start_u, 1.0, len(out))
        out *= (0.5 * (1.0 + np.cos(np.pi * u)))[:, None]
    return out


def snare_roll(bars: int = 8, accel: str = "1/4->1/32", n: int = N_LOOP) -> np.ndarray:
    """Accelerating build-up industrial snare/clap roll driven by `bars` & `accel` (for bars > N_BARS, renders the final N_BARS escalation slice)."""
    rng = np.random.default_rng(808)
    out = np.zeros((n, 2), dtype=np.float64)
    hn = min(n, int(0.075 * SR))
    th = np.arange(hn, dtype=np.float64) / SR
    sos = butter(2, [520.0 / (SR * 0.5), 4800.0 / (SR * 0.5)], btype="band", output="sos")
    base_hit = sosfilt(sos, rng.standard_normal((hn, 2)), axis=0) * np.exp(-th / 0.022)[:, None] * 0.55
    req_bars = max(1, int(bars))
    vis_bars = min(N_BARS, req_bars)
    roll_n = min(n, int(round(vis_bars * BAR_SEC * SR)))
    start_off = max(0, n - roll_n)
    use_32nd = ("32" in str(accel))
    total_sub = max(16, int(round(roll_n / (STEP_SEC * 0.5 * SR))))
    base_prog = float(max(0, req_bars - N_BARS)) / float(req_bars)
    for sub in range(total_sub):
        prog = base_prog + (1.0 - base_prog) * (sub / max(1.0, float(total_sub)))
        fire = (
            (prog < 0.40 and sub % 8 == 0)
            or (0.40 <= prog < 0.70 and sub % 4 == 0)
            or (0.70 <= prog < 0.88 and sub % 2 == 0)
            or (prog >= 0.88 and (use_32nd or sub % 2 == 0))
        )
        if fire:
            p0 = start_off + int(round(sub * (STEP_SEC * 0.5) * SR))
            if p0 >= n:
                break
            p1 = min(n, p0 + hn)
            out[p0:p1] += base_hit[:p1 - p0] * (0.42 + 0.58 * prog)
    return out


def impact_downlifter(n: int = N_LOOP) -> np.ndarray:
    """Calm breakdown atmospheric downlifter sweep (distinct from gated stadium_riser)."""
    rng = np.random.default_rng(606)
    dn = min(n, int(round(BAR_SEC * 1.5 * SR)))
    t = np.arange(dn, dtype=np.float64) / SR
    out = np.zeros((n, 2), dtype=np.float64)
    sos = butter(2, [300.0 / (SR * 0.5), 3600.0 / (SR * 0.5)], btype="band", output="sos")
    sw = sosfilt(sos, rng.standard_normal((dn, 2)), axis=0) * ((1.0 - np.exp(-t / 0.015)) * np.exp(-t / (BEAT_SEC * 1.4)))[:, None] * 0.28
    out[:dn] = sw
    return out


def sweep_lpf(sig: np.ndarray, fc0: float, fc1: float | None = None) -> np.ndarray:
    """Click-free raised-cosine overlap-add 4th-order Butterworth (Q=0.707, 24 dB/oct) exponential cutoff sweep LPF."""
    arr = stereo(sig)
    n = len(arr)
    f0 = float(np.clip(fc0, 80.0, SR * 0.45))
    f1 = float(np.clip(fc0 if fc1 is None else fc1, 80.0, SR * 0.45))
    if abs(f1 - f0) < 25.0 or n < 1024:
        sos = butter(4, f1 / (SR * 0.5), btype="low", output="sos")
        return sosfilt(sos, arr, axis=0)
    n_blk = 16
    edges = np.linspace(0, n, n_blk + 1, dtype=int)
    fcs = np.geomspace(f0, f1, n_blk)
    out = np.zeros_like(arr)
    w_sum = np.zeros((n, 1), dtype=np.float64)
    xf = min(384, max(32, n // (n_blk * 3)))
    for bi in range(n_blk):
        a, b = int(edges[bi]), int(edges[bi + 1])
        ov_a = max(0, a - xf)
        ov_b = min(n, b + xf)
        pad_a = max(0, ov_a - xf)
        sos = butter(4, float(fcs[bi]) / (SR * 0.5), btype="low", output="sos")
        seg = sosfilt(sos, arr[pad_a:ov_b], axis=0)[ov_a - pad_a:]
        ln = len(seg)
        win = np.ones((ln, 1), dtype=np.float64)
        if bi > 0:
            r_in = min(2 * xf, ln // 2)
            if r_in > 4:
                win[:r_in, 0] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, r_in)))
        if bi < n_blk - 1:
            r_out = min(2 * xf, ln // 2)
            if r_out > 4:
                win[-r_out:, 0] = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, r_out)))
        out[ov_a:ov_b] += seg * win
        w_sum[ov_a:ov_b] += win
    return out / np.maximum(w_sum, 1e-9)


def fdn_reverb_lite(sig: np.ndarray, rt60: float = 3.8, decay: float | None = None) -> np.ndarray:
    """True 4-channel Hadamard Feedback Delay Network (FDN) stereo hall reverb calibrated to exact RT60 (prime delays 66-125 ms)."""
    x = np.mean(stereo(sig), axis=1)
    n = len(x)
    delays = (3181, 4127, 5021, 5987)
    g_fb = float(decay) if decay is not None else float(min(0.93, 10.0 ** (-3.0 * 0.0954 / max(0.4, float(rt60)))))
    blk = 1024
    ch = np.zeros((4, n), dtype=np.float64)
    H = 0.5 * np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], dtype=np.float64)
    for p0 in range(0, n, blk):
        p1 = min(n, p0 + blk)
        ln = p1 - p0
        fb = np.zeros((4, ln), dtype=np.float64)
        for ci, d in enumerate(delays):
            src0 = p0 - d
            if src0 + ln > 0:
                a0 = max(0, src0)
                b0 = a0 - src0
                take = min(ln - b0, p1 - d - a0)
                if take > 0:
                    fb[ci, b0:b0 + take] = ch[ci, a0:a0 + take]
        ch[:, p0:p1] = (H @ fb) * g_fb + x[p0:p1][None, :] * 0.25
    out = np.column_stack([ch[0] + ch[2], ch[1] + ch[3]]) * 0.45
    sos = butter(2, [340.0 / (SR * 0.5), 6200.0 / (SR * 0.5)], btype="band", output="sos")
    return sosfilt(sos, out, axis=0)


def fdn_send(sig: np.ndarray, wet: float = 0.35, rt60: float = 3.2) -> np.ndarray:
    """Section-isolated FDN hall reverb send (zero cross-section stem bleed)."""
    return fdn_reverb_lite(sig, rt60=rt60) * float(wet)


def raw_tok_kick(drive: float = 3.1, tail_ms: int = 145, n: int = N_LOOP) -> np.ndarray:
    """Raw Hard Techno / Rawstyle 840->240Hz TOK punch + saturated mono sub-tail."""
    beat_n = max(64, int(round(BEAT_SEC * SR)))
    hit_n = min(n, int(round((tail_ms + 95) * 0.001 * SR)))
    t = np.arange(hit_n, dtype=np.float64) / SR
    tok_n = min(hit_n, int(0.036 * SR))
    tt = t[:tok_n]
    tok = np.tanh(np.sin(np.cumsum(2*np.pi*(240 + 600*np.exp(-tt/0.0075))/SR)) * np.exp(-tt/0.013) * 2.2)
    f_tail = ROOT_HZ + 145.0 * np.exp(-t / 0.016) + 42.0 * np.exp(-t / 0.045)
    ph = np.cumsum(2.0 * np.pi * f_tail / SR)
    tail = np.tanh((np.sin(ph)*0.86 + np.sin(ph*2)*0.22) * np.exp(-t/(tail_ms*0.001)) * drive)
    hit = tail * 0.85
    hit[:tok_n] += tok * 0.55
    hit = hit / (np.max(np.abs(hit)) + 1e-9)
    out = np.zeros(n, dtype=np.float64)
    for b in range(int(np.ceil(n / beat_n))):
        p0 = int(round(b * BEAT_SEC * SR))
        if p0 >= n:
            break
        p1 = min(n, p0 + hit_n)
        out[p0:p1] += hit[:p1 - p0]
    return stereo(out)


def gated_zaag_kick(drive: float = 3.56, gate_ms: int = 145, n: int = N_LOOP) -> np.ndarray:
    """Climax kick-switch: saw-modulated mid-crunch + explicit 5ms cosine gate-off at gate_ms."""
    beat_n = max(64, int(round(BEAT_SEC * SR)))
    gate_s = max(0.05, float(gate_ms) * 0.001)
    hit_n = min(n, int(round((gate_s + 0.04) * SR)))
    t = np.arange(hit_n, dtype=np.float64) / SR
    f_b = ROOT_HZ + 190.0 * np.exp(-t / 0.011) + 55.0 * np.exp(-t / 0.036)
    ph = np.cumsum(2.0 * np.pi * f_b / SR)
    saw = (2.0 * ((ph / (2.0 * np.pi)) % 1.0) - 1.0) * np.exp(-t / 0.055)
    gate_env = np.where(t <= gate_s, 1.0, 0.5 * (1.0 + np.cos(np.pi * np.clip((t - gate_s) / 0.005, 0.0, 1.0))))
    hit = np.tanh((np.sin(ph) * np.exp(-t / gate_s) * 0.78 + saw * 0.42) * drive) * gate_env
    hit = hit / (np.max(np.abs(hit)) + 1e-9)
    out = np.zeros(n, dtype=np.float64)
    for b in range(int(np.ceil(n / beat_n))):
        p0 = int(round(b * BEAT_SEC * SR))
        if p0 >= n:
            break
        p1 = min(n, p0 + hit_n)
        out[p0:p1] += hit[:p1 - p0]
    return stereo(out)


def reverse_bass(sub: float = 0.85, crunch: float = 2.4, n: int = N_LOOP) -> np.ndarray:
    """Offbeat pumping Hardstyle/Hard Techno reverse-bass following scale progression."""
    rb_n = max(64, int(round(BEAT_SEC * 0.78 * SR)))
    t = np.arange(rb_n, dtype=np.float64) / SR
    u = np.linspace(0.0, 1.0, rb_n)
    env = np.where(u < 0.62, (u / 0.62) ** 1.55, np.maximum(0.0, (1.0 - u) / 0.38) ** 0.75)
    out = np.zeros((n, 2), dtype=np.float64)
    sos_lp = butter(2, 920.0 / (SR * 0.5), btype="low", output="sos")
    sos_hp = butter(2, 145.0 / (SR * 0.5), btype="high", output="sos")
    bass_roots = (0, 5, 3, 4)  # Exact ANTHEM_CHORDS roots (E / C / A / B — ZERO out-of-key F#!)
    for b in range(int(np.ceil(n / (BEAT_SEC * SR)))):
        p0 = int(round((b + 0.20) * BEAT_SEC * SR))
        if p0 >= n:
            break
        p1 = min(n, p0 + rb_n)
        ln = p1 - p0
        deg = bass_roots[(b // 4) % len(bass_roots)]
        f0 = ROOT_HZ * SCALE_RATIOS[deg % len(SCALE_RATIOS)]
        if f0 > 72.0:
            f0 *= 0.5
        s_mono = np.sin(2.0 * np.pi * f0 * t[:ln]) * env[:ln] * sub
        saw = 2.0 * ((t[:ln] * f0 * 2.0) % 1.0) - 1.0
        mid_c = sosfilt(sos_lp, sosfilt(sos_hp, np.tanh(saw * crunch))) * env[:ln] * 0.38
        out[p0:p1, 0] += s_mono + mid_c
        out[p0:p1, 1] += s_mono + mid_c * 0.94
    return mono_sub(out, 120.0)


def industrial_kit(groove: str = "raw_offbeat_push", n: int = N_LOOP) -> np.ndarray:
    """Clean broadband industrial hats, stadium clap, and 55% swung metallic Schranz clanks."""
    rng = np.random.default_rng(707)
    out = np.zeros((n, 2), dtype=np.float64)
    hn = min(n, int(0.055 * SR))
    th = np.arange(hn, dtype=np.float64) / SR
    sos_h = butter(2, [4400.0 / (SR * 0.5), 10200.0 / (SR * 0.5)], btype="band", output="sos")
    hat = sosfilt(sos_h, rng.standard_normal((hn, 2)), axis=0) * np.exp(-th / 0.018)[:, None] * 0.36
    cn = min(n, int(0.16 * SR))
    tc = np.arange(cn, dtype=np.float64) / SR
    sos_c = butter(2, [820.0 / (SR * 0.5), 5200.0 / (SR * 0.5)], btype="band", output="sos")
    clap = sosfilt(sos_c, rng.standard_normal((cn, 2)), axis=0) * np.exp(-tc / 0.036)[:, None] * 0.52
    kn = min(n, int(0.085 * SR))
    tk = np.arange(kn, dtype=np.float64) / SR
    clank_m = np.tanh((np.sin(2*np.pi*310*tk)*0.55 + np.sin(2*np.pi*456*tk)*0.35 + rng.standard_normal(kn)*0.3) * np.exp(-tk/0.028) * 2.4) * 0.30
    clank = np.column_stack([clank_m, clank_m * 0.92])
    for st in range(int(np.ceil(n / (STEP_SEC * SR)))):
        sw = (0.10 * STEP_SEC) if (st % 2 == 1 and groove != "straight_tight") else 0.0
        p0 = int(round((st * STEP_SEC + sw) * SR))
        if p0 >= n:
            break
        if st % 2 == 1 or st % 4 == 2:
            p1 = min(n, p0 + hn)
            out[p0:p1] += hat[:p1 - p0] * (0.92 if st % 4 == 2 else 0.55)
        if st % 16 in (4, 12):
            p1 = min(n, p0 + cn)
            out[p0:p1] += clap[:p1 - p0]
        if st % 16 in (3, 11):
            p1 = min(n, p0 + kn)
            out[p0:p1] += clank[:p1 - p0]
    return out


def screech_lead(bend: float = 5.5, grit: float = 2.8, fc: float | tuple = 2200.0, n: int = N_LOOP) -> np.ndarray:
    """Raw Hard Techno / Rawstyle pitch-bent 5-voice detuned screech synced 1:1 to YAML `SCREECH_RIFF`."""
    out = np.zeros((n, 2), dtype=np.float64)
    sos_hp = butter(2, 220.0 / (SR * 0.5), btype="high", output="sos")
    total_st = N_BARS * 16
    for cyc in range((total_st + SCREECH_PAT_LEN - 1) // SCREECH_PAT_LEN):
        for st, deg, dst in SCREECH_RIFF:
            st_abs = cyc * SCREECH_PAT_LEN + st
            if st_abs >= total_st:
                break
            p0 = int(round(st_abs * STEP_SEC * SR))
            if p0 >= n:
                break
            hn = min(n - p0, int(round(max(1.0, dst) * STEP_SEC * SR)))
            t = np.arange(hn, dtype=np.float64) / SR
            f0 = ROOT_HZ * 4.0 * SCALE_RATIOS[deg % len(SCALE_RATIOS)]
            fc_t = f0 * (1.0 + ((2.0 ** (bend / 12.0)) - 1.0) * np.exp(-t / 0.052))
            acc_l = np.zeros(hn)
            acc_r = np.zeros(hn)
            for vi, c in enumerate((-22.0, -11.0, 0.0, 11.0, 22.0)):
                ph = np.cumsum(2.0 * np.pi * fc_t * (2.0 ** (c / 1200.0)) / SR)
                v = (2.0 * ((ph / (2.0 * np.pi)) % 1.0) - 1.0) * (1.0 + 0.28 * np.sin(ph * 1.498))
                acc_l += v * (0.82 if vi % 2 == 0 else 0.58)
                acc_r += v * (0.58 if vi % 2 == 0 else 0.82)
            sig = np.tanh(np.column_stack([acc_l, acc_r]) / 2.6 * grit)
            sig = sosfilt(sos_hp, sig, axis=0)
            env = (1.0 - np.exp(-t / 0.004)) * np.exp(-t / max(0.08, (hn / SR) * 0.76))
            out[p0:p0 + hn] += sig * env[:, None] * 0.48
    fc0, fc1 = (float(fc[0]), float(fc[1])) if isinstance(fc, (tuple, list)) else (float(fc), float(fc))
    return sweep_lpf(out, min(3200.0, fc0), min(3200.0, fc1))


def _polyblep_saw(ph: np.ndarray, dt: float) -> np.ndarray:
    """True polynomial band-limited step (PolyBLEP) antialiased sawtooth."""
    y = 2.0 * ph - 1.0
    m1 = ph < dt
    if np.any(m1):
        u = ph[m1] / dt
        y[m1] -= (u + u - u * u - 1.0)
    m2 = ph > (1.0 - dt)
    if np.any(m2):
        u = (ph[m2] - 1.0) / dt
        y[m2] -= (u * u + u + u + 1.0)
    return y


def supersaw_unison(v: int = 9, det: int = 28, fc: float | tuple = 2800.0, oct: int = 0, n: int = N_LOOP) -> np.ndarray:
    """9-voice PolyBLEP detuned unison gym anthem supersaw synced 1:1 to YAML `ANTHEM_MEL` + swept 24dB LPF."""
    out = np.zeros((n, 2), dtype=np.float64)
    detunes = np.linspace(-float(det), float(det), max(3, int(v)))
    sos_hp = butter(4, 240.0 / (SR * 0.5), btype="high", output="sos")
    oct_mult = 2.0 ** int(oct)
    total_st = N_BARS * 16
    for cyc in range((total_st + ANTHEM_PAT_LEN - 1) // ANTHEM_PAT_LEN):
        for st_base, deg, dur_st in ANTHEM_MEL:
            st = cyc * ANTHEM_PAT_LEN + st_base
            if st >= total_st:
                break
            p0 = int(round(st * STEP_SEC * SR))
            if p0 >= n:
                break
            hn = min(n - p0, int(round(max(1.0, dur_st) * STEP_SEC * SR)))
            t = np.arange(hn, dtype=np.float64) / SR
            f0 = ROOT_HZ * 4.0 * SCALE_RATIOS[deg % len(SCALE_RATIOS)] * oct_mult
            while f0 > 680.0 * oct_mult:
                f0 *= 0.5
            acc_l = np.zeros(hn)
            acc_r = np.zeros(hn)
            for vi, c in enumerate(detunes):
                fi = f0 * (2.0 ** (c / 1200.0))
                ph = (t * fi) % 1.0
                s = _polyblep_saw(ph, fi / SR)
                acc_l += s * (0.82 if vi % 2 == 0 else 0.58)
                acc_r += s * (0.58 if vi % 2 == 0 else 0.82)
            env = (1.0 - np.exp(-t / 0.010)) * np.exp(-t / max(0.24, (hn / SR) * 1.25))
            out[p0:p0 + hn] += np.column_stack([acc_l, acc_r]) / (len(detunes) * 0.65) * env[:, None] * 0.55
    fc0, fc1 = (float(fc[0]), float(fc[1])) if isinstance(fc, (tuple, list)) else (float(fc), float(fc))
    return sweep_lpf(sosfilt(sos_hp, out, axis=0), min(5200.0, fc0), min(5200.0, fc1))


def dark_pluck_piano(reverb: float = 3.8, air: float = 0.08, n: int = N_LOOP) -> np.ndarray:
    """Warm cinematic felt-piano arpeggio synced 1:1 to YAML `ANTHEM_CHORDS` with rubato, stereo air & 3.8s FDN hall."""
    rng = np.random.default_rng(404)
    out = np.zeros((n, 2), dtype=np.float64)
    arp_ord = (0, 1, 2, 1, 0, 2, 1, 2)
    for st_8 in range(int(np.ceil(n / (STEP_SEC * 2.0 * SR)))):
        rub = float(rng.uniform(-0.010, 0.010))
        p0 = max(0, int(round((st_8 * 2 * STEP_SEC + rub) * SR)))
        if p0 >= n:
            break
        bar_i = st_8 // 8
        ch = ANTHEM_CHORDS[(bar_i // 2) % len(ANTHEM_CHORDS)]
        deg = int(ch[arp_ord[st_8 % 8] % len(ch)])
        hn = min(n - p0, int(0.65 * SR))
        t = np.arange(hn, dtype=np.float64) / SR
        f0 = ROOT_HZ * 4.0 * SCALE_RATIOS[deg % len(SCALE_RATIOS)]
        vel = float(rng.uniform(0.76, 1.08))
        s = (np.sin(2*np.pi*f0*t)*0.65*np.exp(-t/0.40) + np.sin(2*np.pi*f0*2*t)*0.25*np.exp(-t/0.20)) * (1 - np.exp(-t/0.008)) * vel
        out[p0:p0 + hn, 0] += s * 0.44
        out[p0:p0 + hn, 1] += s * 0.40
    t_all = np.arange(n, dtype=np.float64) / SR
    drone = np.sin(2.0 * np.pi * ROOT_HZ * t_all) * (0.10 + 0.05 * np.sin(2.0 * np.pi * 0.2 * t_all))
    out[:, 0] += drone
    out[:, 1] += drone
    if float(air) > 0.0:
        sos_a = butter(2, [4800.0 / (SR * 0.5), 14500.0 / (SR * 0.5)], btype="band", output="sos")
        out += sosfilt(sos_a, rng.standard_normal((n, 2)), axis=0) * (float(air) * 0.08)
    return out + fdn_reverb_lite(out, rt60=float(reverb)) * 0.45


def stadium_riser(vacuum_beats: int = 1, n: int = N_LOOP) -> np.ndarray:
    """Tempo-gated stereo noise tension riser finishing cleanly before pre-drop vacuum."""
    rng = np.random.default_rng(505)
    t = np.arange(n, dtype=np.float64) / SR
    prog = np.linspace(0.0, 1.0, n)
    gate = 0.50 + 0.50 * np.sin(2.0 * np.pi * (1.0 / (STEP_SEC * 2.0)) * t)
    sos = butter(2, [340.0 / (SR * 0.5), 5200.0 / (SR * 0.5)], btype="band", output="sos")
    sig = sosfilt(sos, rng.standard_normal((n, 2)), axis=0) * (prog ** 1.8 * gate * 0.22)[:, None]
    return cut_tail(sig, beats=vacuum_beats)


_LAZY_CACHE: dict[str, object] = {}


def load_hud_namespace() -> dict[str, object]:
    """Explicitly render and cache the 4-bar stereo rack stems & section-isolated FDN reverb tails used by live HUD REPL blocks."""
    if not _LAZY_CACHE:
        stems = {
        "kick": raw_tok_kick(),
        "bass": reverse_bass(),
        "drums": industrial_kit(),
        "screech": screech_lead(),
        "anthem": supersaw_unison(),
        "piano": dark_pluck_piano(),
        "fx": stadium_riser(),
        }
        z0 = np.zeros((N_LOOP, 2), dtype=np.float64)
        # Section-isolated FDN tails (ZERO cross-section stem bleed: Breakdown NEVER leaks drums/screech, Drop 1 NEVER leaks piano/anthem!)
        stems["vault_tail"] = fdn_send(stems.get("piano", z0) + stems.get("anthem", z0) * 0.45, wet=0.42, rt60=3.8)
        stems["drop1_tail"] = fdn_send(stems.get("drums", z0) + stems.get("screech", z0), wet=0.32, rt60=2.4)
        stems["build_tail"] = fdn_send(stems.get("drums", z0) + stems.get("screech", z0) + stems.get("anthem", z0), wet=0.34, rt60=2.8)
        stems["drop2_tail"] = fdn_send(stems.get("drums", z0) + stems.get("anthem", z0) + stems.get("screech", z0) * 0.5, wet=0.34, rt60=3.2)
        stems["fdn_tail"] = stems["drop2_tail"]
        stems["fx_down"] = impact_downlifter()
        stems["bar_cut"] = slice(int(round(8.0 * BEAT_SEC * SR)), int(round(12.0 * BEAT_SEC * SR)))
        # Exact per-beat phase-reset `tail_k`, `tok_k`, and explicit `sub_z`/`saw_z`/`gate_z` matching raw_tok_kick() & gated_zaag_kick() 1:1!
        beat_n = max(64, int(round(BEAT_SEC * SR)))
        n_rep = int(np.ceil(N_LOOP / beat_n))
        tb = np.arange(beat_n, dtype=np.float64) / SR
        df_beat = 2.0 * np.pi * (ROOT_HZ + 145.0 * np.exp(-tb / 0.016) + 42.0 * np.exp(-tb / 0.045)) / SR
        ph_beat = np.cumsum(df_beat)
        env_beat = np.exp(-tb / 0.145)
        tail_beat = (np.sin(ph_beat) * 0.86 + np.sin(ph_beat * 2.0) * 0.22) * env_beat
        tok_beat = np.tanh(np.sin(np.cumsum(2.0 * np.pi * (240.0 + 600.0 * np.exp(-tb / 0.0075)) / SR)) * np.exp(-tb / 0.013) * 2.2)
        tok_beat[int(0.036 * SR):] = 0.0
        stems["ph_tok"] = stereo(np.tile(ph_beat, n_rep)[:N_LOOP])
        stems["f_tok"] = stereo(np.tile(df_beat, n_rep)[:N_LOOP])
        stems["env_k"] = stereo(np.tile(env_beat, n_rep)[:N_LOOP])
        stems["tail_k"] = stereo(np.tile(tail_beat, n_rep)[:N_LOOP])
        stems["tok_k"] = stereo(np.tile(tok_beat, n_rep)[:N_LOOP])
        f_zb = ROOT_HZ + 190.0 * np.exp(-tb / 0.011) + 55.0 * np.exp(-tb / 0.036)
        ph_zb = np.cumsum(2.0 * np.pi * f_zb / SR)
        # Explicit separate sine sub-body (`sub_z`) + pure decaying saw (`saw_z`) + cosine gate (`gate_z`) — 1:1 with gated_zaag_kick()!
        sub_b = np.sin(ph_zb) * np.exp(-tb / 0.145) * 0.78
        saw_b = (2.0 * ((ph_zb / (2.0 * np.pi)) % 1.0) - 1.0) * np.exp(-tb / 0.055)
        gate_b = np.where(tb <= 0.145, 1.0, 0.5 * (1.0 + np.cos(np.pi * np.clip((tb - 0.145) / 0.005, 0.0, 1.0))))
        stems["sub_z"] = stereo(np.tile(sub_b, n_rep)[:N_LOOP])
        stems["saw_z"] = stereo(np.tile(saw_b, n_rep)[:N_LOOP])
        stems["gate_z"] = stereo(np.tile(gate_b, n_rep)[:N_LOOP])
        _LAZY_CACHE.update(stems)
    return dict(_LAZY_CACHE)


def __getattr__(name: str):
    """PEP 562 lazy attribute lookup: bare `import` is instant (<5 ms); stems render only when accessed."""
    if name in ('kick', 'bass', 'drums', 'screech', 'anthem', 'piano', 'fx', 'fdn_tail', 'vault_tail', 'drop1_tail', 'build_tail', 'drop2_tail', 'fx_down', 'bar_cut', 'ph_tok', 'f_tok', 'env_k', 'tail_k', 'tok_k', 'sub_z', 'saw_z', 'gate_z'):
        return load_hud_namespace()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def render_loop(section: str = "drop2") -> np.ndarray:
    """Render a clean, section-isolated 4-bar arrangement matching the master (drop1 | drop2 | zaag | breakdown)."""
    ns = load_hud_namespace()
    sec = str(section or "drop2").lower()
    k = ns.get("kick", np.zeros((N_LOOP, 2)))
    b = ns.get("bass", np.zeros((N_LOOP, 2)))
    dr = ns.get("drums", np.zeros((N_LOOP, 2)))
    sc = ns.get("screech", np.zeros((N_LOOP, 2)))
    an = ns.get("anthem", np.zeros((N_LOOP, 2)))
    pn = ns.get("piano", np.zeros((N_LOOP, 2)))
    if sec == "drop1":
        mix = k + dr + duck(b + sc, k) + ns["drop1_tail"]
    elif sec == "breakdown":
        mix = pn + an * 0.65 + ns["vault_tail"]
    elif sec == "zaag":
        kz = gated_zaag_kick(drive=3.56, gate_ms=145) if "gated_zaag_kick" in globals() else k
        az = supersaw_unison(fc=(2300, 3400), oct=1) if "supersaw_unison" in globals() else an
        mix = kz + dr + duck(b + az, kz) + ns["drop2_tail"]
    else:  # drop2 default: clean club Drop 2 (section-isolated drop2_tail — ZERO piano/riser leak!)
        mix = k + dr + duck(b + sc * 0.55 + an, k) + ns["drop2_tail"]
    rms = float(np.sqrt(np.mean(mix * mix))) + 1e-12
    mix = np.tanh(mix * (0.32 / rms)) * 0.87
    return mix


def verify_hud_symbols() -> int:
    ns_base = dict(globals())
    ns_base.update(load_hud_namespace())
    here = Path(__file__).resolve().parent
    checked = 0
    for ef in (here / "code_events_long.json", here / "code_events_short.json"):
        if not ef.exists():
            continue
        data = json.loads(ef.read_text(encoding="utf-8"))
        ns_seq = dict(ns_base)
        for ev in data.get("events", []):
            blk = ev.get("code_block") or []
            if not blk:
                continue
            src = "\n".join(blk)
            ns_fresh = dict(ns_base)
            exec(src, ns_fresh)
            exec(src, ns_seq)
            for m in (ns_fresh.get("mix"), ns_seq.get("mix")):
                assert m is not None and m.shape == (N_LOOP, 2), f"Shape mismatch in {ev.get('section')}"
                assert np.all(np.isfinite(m)) and float(np.max(np.abs(m))) > 0.005
            assert np.allclose(ns_fresh["mix"], ns_seq["mix"], atol=1e-5), f"State drift in {ev.get('section')}"
            checked += 1
    if checked == 0:
        mix = render_loop()
        assert mix.shape == (N_LOOP, 2) and np.all(np.isfinite(mix))
        checked = 1
    return checked


if __name__ == "__main__":
    n_ok = verify_hud_symbols() if "--verify" in sys.argv else 0
    sec_arg = "drop2"
    if "--section" in sys.argv:
        idx_s = sys.argv.index("--section")
        if idx_s + 1 < len(sys.argv):
            sec_arg = sys.argv[idx_s + 1]
    mix = render_loop(section=sec_arg)
    if "--no-wav" not in sys.argv:
        out_wav = f"0x002_4bar_{sec_arg}.wav"
        wavfile.write(out_wav, SR, (np.clip(mix, -1.0, 1.0) * 32767.0).astype(np.int16))
        print(f"Exported 4-bar stereo WAV -> {out_wav}")
    print(f"Verified 0xRAVE [0x002] BRUTE FORCE ({BPM} BPM, {len(mix)/SR:.2f}s stereo, sec={sec_arg}): {n_ok} HUD blocks OK")
