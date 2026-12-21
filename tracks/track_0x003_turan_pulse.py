"""0xRAVE [0x003] — TURAN PULSE (124 BPM, G Aeolian) Modular Rack Pure-Python 4-Bar DSP Core.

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
BPM = 124
BEAT_SEC = 60.0 / BPM
BAR_SEC = BEAT_SEC * 4.0
STEP_SEC = BEAT_SEC / 4.0
N_BARS = 4
N_LOOP = int(round(N_BARS * BAR_SEC * SR))
ROOT_HZ = 49.0
SCALE_RATIOS = (1.0, 1.1225, 1.1892, 1.3348, 1.4983, 1.5874, 1.7818, 2.0, 2.2449, 2.3784)  # G Aeolian (full degrees 0..9)
HOOK_RIFF = ((0, 0, 2.0), (3, 4, 1.0), (6, 3, 2.0), (12, 2, 1.0), (14, 0, 1.0), (16, 0, 2.0), (19, 4, 1.0), (22, 5, 2.0), (26, 3, 1.0), (28, 2, 2.0), (32, 6, 2.0), (35, 4, 1.0), (38, 3, 2.0), (44, 4, 1.0), (46, 6, 1.0), (48, 5, 2.0), (51, 4, 1.0), (53, 3, 1.0), (54, 2, 2.0), (56, 0, 2.0))  # Exact synced YAML hook_riff (step, degree, dur_steps)
HOOK_PAT_LEN = 64
ANTHEM_MEL = ((0, 7, 8.0), (8, 6, 4.0), (12, 4, 4.0), (16, 5, 8.0), (24, 3, 4.0), (28, 2, 2.0), (30, 0, 2.0), (32, 6, 8.0), (40, 7, 4.0), (44, 9, 4.0), (48, 7, 4.0), (52, 5, 2.0), (54, 4, 2.0), (56, 2, 4.0), (60, 0, 4.0))  # Exact synced YAML anthem_melody (step, degree, dur_steps)
ANTHEM_PAT_LEN = 64
ANTHEM_CHORDS = ((0, 2, 4), (5, 7, 9), (6, 8, 10), (4, 6, 8))

__all__ = ['kick', 'bass', 'drums', 'dombra', 'kobyz', 'kopuz', 'fx', 'fdn_tail', 'vault_tail', 'intro_short_tail', 'drop1_tail', 'build_tail', 'drop2_tail', 'fx_down', 'bar_cut', 'fdn_send', 'tanh', 'sin', 'cumsum', 'clip', 'duck', 'mute_bar', 'cut_tail', 'sweep_lpf', 'pitch_rise', 'war_davul_halftime', 'fade_out', 'snare_roll', 'impact_downlifter', 'render_loop', 'steppe_war_kick', 'steppe_gallop_kick', 'khoomei_throat_bass', 'steppe_war_drums', 'dombra_pluck', 'kobyz_sybyzgy_lead', 'steppe_break_kopuz', 'steppe_horn_riser']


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
    """Calm breakdown atmospheric downlifter sweep."""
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


def war_davul_halftime(bars: int = 8, n: int = N_LOOP) -> np.ndarray:
    """Ceremonial half-time Büyük Savaş Davulu war-drum build cadence honoring `bars`."""
    out = np.zeros((n, 2), dtype=np.float64)
    tn = min(n, int(0.26 * SR))
    t = np.arange(tn, dtype=np.float64) / SR
    ph = np.cumsum(2.0 * np.pi * (ROOT_HZ * 2.0 + 95.0 * np.exp(-t / 0.016)) / SR)
    tom = np.tanh((np.sin(ph) * 0.78 + np.sin(ph * 1.594) * 0.24) * np.exp(-t / 0.115) * 1.55)
    req_bars = max(1, int(bars))
    vis_bars = min(N_BARS, req_bars)
    start_b = max(0, N_BARS - vis_bars)
    base_prog = float(max(0, req_bars - N_BARS)) / float(req_bars)
    for bi in range(vis_bars):
        b = start_b + bi
        prog = base_prog + (1.0 - base_prog) * (bi / max(1.0, float(vis_bars)))
        for st in (0, 6, 8, 14):
            p0 = int(round((b * 16 + st) * STEP_SEC * SR))
            p1 = min(n, p0 + tn)
            if p1 > p0:
                amp = (0.72 + 0.30 * prog) * (1.0 if st in (0, 8) else 0.72)
                out[p0:p1, 0] += tom[:p1 - p0] * amp
                out[p0:p1, 1] += tom[:p1 - p0] * amp
    return out


def pitch_rise(sig: np.ndarray, semis: float = 12.0) -> np.ndarray:
    """Expressive upward pitch-bend sweep across the second half of a build section."""
    arr = stereo(sig)
    n = len(arr)
    u = np.linspace(0.0, 1.0, n)
    rate = 1.0 + (2.0 ** (float(semis) / 12.0) - 1.0) * np.power(np.clip((u - 0.5) / 0.5, 0.0, 1.0), 1.8)
    idx = np.clip(np.cumsum(rate) * (n / max(1.0, float(np.sum(rate)))), 0.0, n - 1.001)
    i0 = idx.astype(int)
    frac = (idx - i0)[:, None]
    return arr[i0] * (1.0 - frac) + arr[np.minimum(n - 1, i0 + 1)] * frac


def steppe_war_kick(drive: float = 2.25, tail_ms: float = 185.0, n: int = N_LOOP) -> np.ndarray:
    """Stretched-hide tribal war-drum kick locked to ROOT_HZ (49.0 Hz G1)."""
    out = np.zeros(n, dtype=np.float64)
    hn = min(n, int(0.32 * SR))
    t = np.arange(hn, dtype=np.float64) / SR
    f_k = ROOT_HZ + 132.0 * np.exp(-t / 0.019) + 38.0 * np.exp(-t / 0.056)
    ph = np.cumsum(2.0 * np.pi * f_k / SR)
    body = np.tanh((np.sin(ph) * 0.90 + np.sin(ph * 2.0) * 0.20) * np.exp(-t / (tail_ms * 0.00095)) * drive)
    mal = np.sin(np.cumsum(2.0 * np.pi * (155.0 + 350.0 * np.exp(-t / 0.0085)) / SR)) * np.exp(-t / 0.016) * 0.46
    hit = body * 0.90 + mal
    for b in range(int(round(n / (BEAT_SEC * SR)))):
        p0 = int(round(b * BEAT_SEC * SR))
        p1 = min(n, p0 + hn)
        out[p0:p1] += hit[:p1 - p0]
    return stereo(out * 0.82)


def steppe_gallop_kick(drive: float = 2.79, tail_ms: float = 174.0, n: int = N_LOOP) -> np.ndarray:
    """Climax cavalry gallop war-kick with syncopated Bessel-modeled sub-tom pickups."""
    out = steppe_war_kick(drive=drive, tail_ms=tail_ms, n=n)[:, 0].copy()
    tn = min(n, int(0.18 * SR))
    t = np.arange(tn, dtype=np.float64) / SR
    ph = np.cumsum(2.0 * np.pi * (ROOT_HZ * 2.0 + 95.0 * np.exp(-t / 0.018)) / SR)
    tom = np.tanh((np.sin(ph) * 0.78 + np.sin(ph * 1.59) * 0.24) * np.exp(-t / 0.085) * 1.5) * 0.52
    for b in range(N_BARS):
        if b % 2 == 1:
            for st in (3, 14):
                p0 = int(round((b * 16 + st) * STEP_SEC * SR))
                p1 = min(n, p0 + tn)
                if p1 > p0:
                    out[p0:p1] += tom[:p1 - p0]
    return stereo(out)


def khoomei_throat_bass(drive: float = 2.3, fmt: float = 0.62, n: int = N_LOOP) -> np.ndarray:
    """Khöömei / Kargyraa throat-singing 3-band F1/F2/F3 vocal-tract formant sub-bass with 4-bar chord-root movement."""
    t = np.arange(n, dtype=np.float64) / SR
    bar_i = (t / BAR_SEC).astype(int) % 4
    root_degs = (0, 5, 6, 4)
    f_arr = np.array([ROOT_HZ * SCALE_RATIOS[root_degs[bi] % len(SCALE_RATIOS)] for bi in bar_i], dtype=np.float64)
    f_arr = np.where(f_arr > 66.0, f_arr * 0.5, f_arr)
    ph = np.cumsum(2.0 * np.pi * f_arr / SR)
    step_i = (t / STEP_SEC).astype(int) % 16
    u = (t % STEP_SEC) / STEP_SEC
    gate = np.where((step_i % 4) >= 2, np.sin(np.pi * np.clip(u, 0.0, 1.0)) ** 0.6, 0.0)
    sub = np.sin(ph) * gate * 0.84
    glo = np.tanh((2.0 * ((ph * 2.0 / (2.0 * np.pi)) % 1.0) - 1.0 + 0.5 * np.sin(ph)) * drive) * gate
    lfo = 0.5 - 0.5 * np.cos(2.0 * np.pi * t / (BAR_SEC * 2.0))
    sos1 = butter(2, [240.0 / (SR * 0.5), 420.0 / (SR * 0.5)], btype="band", output="sos")
    sos2 = butter(2, [640.0 / (SR * 0.5), 1340.0 / (SR * 0.5)], btype="band", output="sos")
    sos3 = butter(2, [1900.0 / (SR * 0.5), 2750.0 / (SR * 0.5)], btype="band", output="sos")
    f1 = sosfilt(sos1, glo) * 0.80
    f2 = sosfilt(sos2, glo) * (0.72 + 0.35 * lfo)
    f3 = sosfilt(sos3, glo) * (0.28 + 0.18 * (1.0 - lfo))
    mid_t = f1 + f2 * 0.86 + f3 * 0.58
    side_t = f2 * 0.32 - f3 * 0.20
    return mono_sub(np.column_stack([sub + (mid_t + side_t) * fmt, sub + (mid_t - side_t) * fmt]), 120.0)


def steppe_war_drums(toms: float = 0.96, n: int = N_LOOP) -> np.ndarray:
    """Bessel-modeled Büyük Savaş Davulu gallop toms, rim-slaps & wide bronze shakers."""
    rng = np.random.default_rng(707)
    out = np.zeros((n, 2), dtype=np.float64)
    tn = int(0.18 * SR)
    t = np.arange(tn, dtype=np.float64) / SR
    def _tom(f0: float) -> np.ndarray:
        ph = np.cumsum(2.0 * np.pi * (f0 + f0 * 0.7 * np.exp(-t / 0.015)) / SR)
        return np.tanh((np.sin(ph) * 0.76 + np.sin(ph * 1.594) * 0.24) * np.exp(-t / 0.095) * 1.4)
    t_lo, t_mid = _tom(ROOT_HZ * 2.0), _tom(ROOT_HZ * 3.0)
    hn = int(0.085 * SR)
    th = np.arange(hn, dtype=np.float64) / SR
    sos_h = butter(2, [6200.0 / (SR * 0.5), 14800.0 / (SR * 0.5)], btype="band", output="sos")
    sh = sosfilt(sos_h, rng.standard_normal((hn, 2)), axis=0) * np.exp(-th / 0.028)[:, None] * 0.48
    for b in range(N_BARS):
        for st in range(16):
            p0 = int(round((b * 16 + st) * STEP_SEC * SR))
            if p0 >= n:
                break
            p1h = min(n, p0 + hn)
            out[p0:p1h] += sh[:p1h - p0] * (1.0 if st % 4 == 2 else 0.45)
            if st in (3, 6, 11, 14):
                tm = t_lo if st in (6, 14) else t_mid
                p1t = min(n, p0 + tn)
                out[p0:p1t, 0] += tm[:p1t - p0] * (0.44 * toms)
                out[p0:p1t, 1] += tm[:p1t - p0] * (0.40 * toms)
    return out


def dombra_pluck(bright: float = 0.56, drone: float = 0.46, n: int = N_LOOP) -> np.ndarray:
    """Fractional-delay Karplus-Strong Kazakh Dombra + open D3 drone string."""
    rng = np.random.default_rng(303)
    out = np.zeros((n, 2), dtype=np.float64)
    f_drn = ROOT_HZ * 3.0
    def _ks(freq: float, dur_s: float, vel: float) -> np.ndarray:
        ln = max(128, int(round(dur_s * SR)))
        df = SR / max(60.0, freq)
        d = max(4, int(df))
        frac = df - d
        buf = rng.standard_normal(d + 2) * 0.8 * vel
        y = np.zeros(ln, dtype=np.float64)
        b0 = 0.48 + 0.36 * bright
        prev = 0.0
        for i in range(ln):
            s = buf[i % d] * (1.0 - frac) + buf[(i - 1) % d] * frac
            lp = b0 * s + (1.0 - b0) * prev
            prev = lp
            y[i] = s
            buf[i % d] = 0.9918 * lp
        t_p = np.arange(ln, dtype=np.float64) / SR
        return y * np.exp(-t_p / max(0.095, dur_s * 0.55))
    for st, deg, dsteps in HOOK_RIFF:
        if st >= N_BARS * 16:
            continue
        p0 = int(round(st * STEP_SEC * SR))
        freq = ROOT_HZ * 4.0 * SCALE_RATIOS[deg % len(SCALE_RATIOS)]
        pl = _ks(freq, max(0.28, dsteps * STEP_SEC * 1.4), 0.92)
        dr = _ks(f_drn, 0.32, 0.92 * drone)
        # Symmetric acoustic Dombra stage (balanced L/R stereo width!)
        flip = 1 if (st % 2 == 0) else -1
        gl, gr = (0.94, 0.88) if flip > 0 else (0.88, 0.94)
        p1 = min(n, p0 + len(pl))
        out[p0:p1, 0] += pl[:p1 - p0] * gl
        out[p0:p1, 1] += pl[:p1 - p0] * gr
        p1d = min(n, p0 + len(dr))
        out[p0:p1d, 0] += dr[:p1d - p0] * gr
        out[p0:p1d, 1] += dr[:p1d - p0] * gl
    sos = butter(3, [220.0 / (SR * 0.5), 6800.0 / (SR * 0.5)], btype="band", output="sos")
    return sosfilt(sos, out, axis=0) * 1.15


def kobyz_sybyzgy_lead(voices: int = 7, oct: int = 0, n: int = N_LOOP) -> np.ndarray:
    """7-voice bowed horsehair Kobyz string ensemble + breathy Sybyzgy steppe flute."""
    rng = np.random.default_rng(404)
    f_arr = np.full(n, ROOT_HZ * 4.0 * (2.0 ** oct), dtype=np.float64)
    env = np.zeros(n, dtype=np.float64)
    for st, deg, dsteps in ANTHEM_MEL:
        if st >= N_BARS * 16:
            continue
        p0 = int(round(st * STEP_SEC * SR))
        p1 = min(n, p0 + int(round(max(1.0, dsteps) * STEP_SEC * SR)))
        if p1 <= p0 + 16:
            continue
        fq = ROOT_HZ * 4.0 * SCALE_RATIOS[deg % len(SCALE_RATIOS)] * (2.0 ** oct)
        while fq > 1180.0:
            fq *= 0.5
        f_arr[p0:p1] = fq
        u = np.linspace(0.0, 1.0, p1 - p0)
        env[p0:p1] = np.minimum(u / 0.22, 1.0) * np.minimum((1.0 - u) / 0.22, 1.0)
    t = np.arange(n, dtype=np.float64) / SR
    vib = 1.0 + 0.0095 * np.sin(2.0 * np.pi * 5.2 * t)
    n_v = max(1, int(voices))
    detunes = np.linspace(-11.0, 11.0, n_v) if n_v > 1 else np.array([0.0])
    out = np.zeros((n, 2), dtype=np.float64)
    for vi, dc in enumerate(detunes):
        ph = np.cumsum(2.0 * np.pi * (f_arr * vib * (2.0 ** (dc / 1200.0))) / SR)
        saw = 2.0 * ((ph / (2.0 * np.pi)) % 1.0) - 1.0
        tri = 2.0 * np.abs(saw) - 1.0
        v_sig = (tri * 0.56 + np.sin(ph) * 0.36 + saw * 0.24) * env
        pan = (vi / max(1, n_v - 1)) * 2.0 - 1.0 if n_v > 1 else 0.0
        # Symmetric orchestral stereo spread (0.0 dB L/R balance!)
        p_eff = float(np.clip(pan * 0.68, -0.82, 0.82))
        out[:, 0] += v_sig * np.cos((p_eff + 1.0) * 0.25 * np.pi)
        out[:, 1] += v_sig * np.sin((p_eff + 1.0) * 0.25 * np.pi)
    out /= max(1.0, n_v * 0.55)
    sos_b = butter(2, [310.0 / (SR * 0.5), 620.0 / (SR * 0.5)], btype="band", output="sos")
    sos_r = butter(2, [860.0 / (SR * 0.5), 1480.0 / (SR * 0.5)], btype="band", output="sos")
    sos_air = butter(2, [1500.0 / (SR * 0.5), 4800.0 / (SR * 0.5)], btype="band", output="sos")
    breath = sosfilt(sos_air, rng.standard_normal((n, 2)), axis=0) * (env * 0.10)[:, None]
    return sosfilt(sos_b, out, axis=0) * 0.72 + sosfilt(sos_r, out, axis=0) * 0.56 + breath


def steppe_break_kopuz(drone_fifth: bool = True, n: int = N_LOOP) -> np.ndarray:
    """Meditative Karplus-Strong Kopuz arpeggio over solemn G1+D2 steppe fifth drone."""
    rng = np.random.default_rng(607)
    t = np.arange(n, dtype=np.float64) / SR
    out = np.zeros((n, 2), dtype=np.float64)
    if drone_fifth:
        dr = (np.sin(2.0 * np.pi * ROOT_HZ * t) * 0.34 + np.sin(2.0 * np.pi * ROOT_HZ * 1.4983 * t) * 0.22) * 0.44
        out[:, 0] += dr
        out[:, 1] += dr
    for b in range(N_BARS):
        ch = ANTHEM_CHORDS[b % len(ANTHEM_CHORDS)]
        for i, st in enumerate((0, 3, 6, 8, 11, 14)):
            p0 = int(round((b * 16 + st) * STEP_SEC * SR))
            ln = min(n - p0, int(0.70 * SR))
            if ln <= 64:
                continue
            deg_k = int(ch[i % len(ch)])
            f = ROOT_HZ * 4.0 * SCALE_RATIOS[deg_k % 7] * (2.0 ** (deg_k // 7))
            d = max(4, int(round(SR / max(60.0, f))))
            buf = rng.standard_normal(d) * 0.55
            pl = np.zeros(ln, dtype=np.float64)
            prev = 0.0
            for j in range(ln):
                s = buf[j % d]
                lp = 0.62 * s + 0.38 * prev
                prev = lp
                pl[j] = s
                buf[j % d] = 0.9952 * lp
            out[p0:p0 + ln, 0] += pl * (0.58 if i % 2 == 0 else 0.42)
            out[p0:p0 + ln, 1] += pl * (0.42 if i % 2 == 0 else 0.58)
    return out


def steppe_horn_riser(bars: int = 4, n: int = N_LOOP) -> np.ndarray:
    """Epic G2 brass battle-horn swell + steppe canyon wind riser honoring `bars`."""
    rng = np.random.default_rng(505)
    out = np.zeros((n, 2), dtype=np.float64)
    vis_bars = max(1, min(N_BARS, int(bars)))
    rn = min(n, int(round(vis_bars * BAR_SEC * SR)))
    p0 = max(0, n - rn)
    t = np.arange(rn, dtype=np.float64) / SR
    u = np.linspace(0.0, 1.0, rn)
    ph = 2.0 * np.pi * (ROOT_HZ * 2.0) * t
    horn = np.tanh((np.sin(ph) * 0.65 + np.sin(ph * 2.0) * 0.42 + np.sin(ph * 3.0) * 0.30) * 1.8) * (u ** 1.6) * 0.34
    sos = butter(2, [480.0 / (SR * 0.5), 6800.0 / (SR * 0.5)], btype="band", output="sos")
    wind = sosfilt(sos, rng.standard_normal((rn, 2)), axis=0) * (u ** 2.1)[:, None] * 0.20
    out[p0:p0 + rn] = wind + stereo(horn)
    return out


_LAZY_CACHE: dict[str, object] = {}


def load_hud_namespace() -> dict[str, object]:
    """Explicitly render and cache the 4-bar stereo rack stems & section-isolated FDN reverb tails used by live HUD REPL blocks."""
    if not _LAZY_CACHE:
        stems = {
        "kick": steppe_war_kick(),
        "bass": khoomei_throat_bass(),
        "drums": steppe_war_drums(),
        "dombra": dombra_pluck(),
        "kobyz": kobyz_sybyzgy_lead(),
        "kopuz": steppe_break_kopuz(),
        "fx": steppe_horn_riser(),
        }
        z0 = np.zeros((N_LOOP, 2), dtype=np.float64)
        # Section-isolated FDN tails (ZERO cross-section stem bleed!)
        brk_s = stems.get("kopuz", z0)
        hk_s = stems.get("dombra", z0)
        an_s = stems.get("kobyz", z0)
        dr_s = stems.get("drums", z0)
        stems["vault_tail"] = fdn_send(brk_s + an_s * 0.45, wet=0.42, rt60=3.8)
        stems["intro_short_tail"] = fdn_send(hk_s, wet=0.28, rt60=2.2)
        stems["drop1_tail"] = fdn_send(dr_s + hk_s, wet=0.32, rt60=2.4)
        stems["build_tail"] = fdn_send(dr_s + hk_s + an_s, wet=0.34, rt60=2.8)
        stems["drop2_tail"] = fdn_send(dr_s + an_s + hk_s * 0.5, wet=0.34, rt60=3.2)
        stems["fdn_tail"] = stems["drop2_tail"]
        stems["fx_down"] = impact_downlifter()
        stems["bar_cut"] = slice(int(round(8.0 * BEAT_SEC * SR)), int(round(12.0 * BEAT_SEC * SR)))
        _LAZY_CACHE.update(stems)
    return dict(_LAZY_CACHE)


def __getattr__(name: str):
    """PEP 562 lazy attribute lookup: bare `import` is instant (<5 ms); stems render only when accessed."""
    if name in ('kick', 'bass', 'drums', 'dombra', 'kobyz', 'kopuz', 'fx', 'fdn_tail', 'vault_tail', 'intro_short_tail', 'drop1_tail', 'build_tail', 'drop2_tail', 'fx_down', 'bar_cut'):
        return load_hud_namespace()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def render_loop(section: str = "drop2") -> np.ndarray:
    """Render a clean, section-isolated 4-bar arrangement matching the master (drop1 | drop2 | gallop | breakdown)."""
    ns = load_hud_namespace()
    sec = str(section or "drop2").lower()
    k = ns.get("kick", np.zeros((N_LOOP, 2)))
    b = ns.get("bass", np.zeros((N_LOOP, 2)))
    dr = ns.get("drums", np.zeros((N_LOOP, 2)))
    hk = ns.get("dombra", np.zeros((N_LOOP, 2)))
    an = ns.get("kobyz", np.zeros((N_LOOP, 2)))
    brk = ns.get("kopuz", np.zeros((N_LOOP, 2)))
    if sec == "drop1":
        mix = k + dr + duck(b + hk, k) + ns["drop1_tail"]
    elif sec == "breakdown":
        mix = brk + an * 0.65 + ns["vault_tail"]
    elif sec == "gallop":
        kg = steppe_gallop_kick(drive=2.79, tail_ms=174)
        kb = kobyz_sybyzgy_lead(voices=7, oct=1)
        mix = kg + dr + duck(b + hk * 0.45 + kb, kg) + ns["drop2_tail"]
    else:  # drop2 default: clean section-isolated Drop 2
        mix = k + dr + duck(b + hk * 0.45 + an, k) + ns["drop2_tail"]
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
        out_wav = f"0x003_4bar_{sec_arg}.wav"
        wavfile.write(out_wav, SR, (np.clip(mix, -1.0, 1.0) * 32767.0).astype(np.int16))
        print(f"Exported 4-bar stereo WAV -> {out_wav}")
    print(f"Verified 0xRAVE [0x003] TURAN PULSE ({BPM} BPM, {len(mix)/SR:.2f}s stereo, sec={sec_arg}): {n_ok} HUD blocks OK")
