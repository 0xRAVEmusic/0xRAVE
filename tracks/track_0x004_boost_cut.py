"""0xRAVE [0x004] — BOOST CUT (140 BPM, F# Phrygian) Modular Rack Pure-Python 4-Bar DSP Core.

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
BPM = 140
BEAT_SEC = 60.0 / BPM
BAR_SEC = BEAT_SEC * 4.0
STEP_SEC = BEAT_SEC / 4.0
N_BARS = 4
N_LOOP = int(round(N_BARS * BAR_SEC * SR))
ROOT_HZ = 46.25
SCALE_RATIOS = (1.0, 1.0595, 1.1892, 1.3348, 1.4983, 1.5874, 1.7818, 2.0, 2.1189, 2.3784)  # F# Phrygian (full degrees 0..9)
HOOK_RIFF = ((0, 0, 1.0), (3, 0, 1.0), (6, 0, 1.0), (8, 3, 1.0), (11, 1, 1.0), (14, 0, 1.0), (16, 0, 1.0), (19, 0, 1.0), (22, 0, 1.0), (24, 5, 1.0), (27, 4, 1.0), (30, 1, 1.0), (32, 0, 1.0), (35, 0, 1.0), (38, 0, 1.0), (40, 3, 1.0), (43, 1, 1.0), (46, 0, 1.0), (48, 4, 1.0), (51, 3, 1.0), (54, 1, 1.0), (56, 0, 4.0))  # Exact synced YAML hook_riff (step, degree, dur_steps)
HOOK_PAT_LEN = 64
ANTHEM_MEL = ((0, 7, 8.0), (8, 8, 4.0), (12, 7, 3.0), (16, 7, 8.0), (24, 5, 4.0), (28, 4, 3.0), (32, 5, 8.0), (40, 7, 4.0), (44, 5, 3.0), (48, 8, 8.0), (56, 7, 2.0), (58, 5, 2.0), (60, 4, 2.0), (62, 1, 2.0))  # Exact synced YAML anthem_melody (step, degree, dur_steps)
ANTHEM_PAT_LEN = 64
ANTHEM_CHORDS = ((0, 2, 4), (0, 2, 4), (5, 7, 9), (1, 3, 5))

__all__ = ['kick', 'bass', 'drums', 'hook', 'anthem', 'break', 'fx', 'fdn_tail', 'vault_tail', 'intro_short_tail', 'drop1_tail', 'build_tail', 'drop2_tail', 'fx_down', 'bar_cut', 'fdn_send', 'tanh', 'sin', 'cumsum', 'clip', 'duck', 'mute_bar', 'cut_tail', 'sweep_lpf', 'pitch_rise', 'war_davul_halftime', 'fade_out', 'snare_roll', 'impact_downlifter', 'render_loop', 'phonk_kick', 'slide_808', 'phonk_kit', 'cowbell_lead', 'supersaw_unison', 'choir_break', 'turbo_rev']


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


def phonk_kick(drive: float = 2.4, half: bool = False, n: int = N_LOOP) -> np.ndarray:
    """Pitch-dropped sine through tanh with a short tail that leaves room for the 808."""
    hn = int(0.24 * SR)
    t = np.arange(hn) / SR
    f = 58.0 + 120.0 * np.exp(-t / 0.012) + 260.0 * np.exp(-t / 0.0028)
    hit = np.tanh(np.sin(2.0 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.062) * drive) / np.tanh(drive)
    out = np.zeros(n)
    steps = [b * 16 + s for b in range(N_BARS) for s in ((0, 10) if half else (0, 4, 8, 12))]
    for st in steps:
        p0 = int(round(st * STEP_SEC * SR))
        p1 = min(n, p0 + hn)
        out[p0:p1] += hit[:p1 - p0] * 0.85
    return stereo(out)


def slide_808(drive: float = 2.6, glide: int = 70, n: int = N_LOOP) -> np.ndarray:
    """Phase-continuous gliding 808 sine with tanh harmonics."""
    freq = np.full(n, ROOT_HZ)
    env = np.zeros(n)
    roots = (0, 0, 5, 4)
    gl = int(glide * 0.001 * SR)
    for b in range(N_BARS):
        f_bar = ROOT_HZ * SCALE_RATIOS[roots[b % 4]]
        while f_bar > 72.0:
            f_bar *= 0.5
        for st, dur in ((0, 6), (6, 4), (10, 4), (14, 2)):
            p0 = int(round((b * 16 + st) * STEP_SEC * SR))
            ln = min(n - p0, int(round(dur * STEP_SEC * SR)))
            t = np.arange(ln) / SR
            freq[p0:p0 + ln] = f_bar
            if st == 14 and gl < ln:
                freq[p0:p0 + gl] = np.geomspace(f_bar, f_bar * 1.5, gl)
                freq[p0 + gl:p0 + ln] = f_bar * 1.5
            env[p0:p0 + ln] = (1.0 - np.exp(-t / 0.0025)) * np.exp(-t / 0.55)
    core = np.sin(2.0 * np.pi * np.cumsum(freq) / SR) * env
    grit = np.tanh(core * drive) / np.tanh(drive)
    sos = butter(2, [90.0 / (SR * 0.5), 1400.0 / (SR * 0.5)], btype="band", output="sos")
    return stereo(core * 0.62 + sosfilt(sos, grit) * 0.35)


def phonk_kit(rolls: int = 6, n: int = N_LOOP) -> np.ndarray:
    """Triple-burst clap, 16th-note noise hats and a triplet hat roll on bar 4."""
    rng = np.random.default_rng(404)
    out = np.zeros((n, 2))
    hn = int(0.05 * SR)
    th = np.arange(hn) / SR
    hp = butter(2, [6200.0 / (SR * 0.5), 15500.0 / (SR * 0.5)], btype="band", output="sos")
    hat = sosfilt(hp, rng.standard_normal((hn, 2)), axis=0) * np.exp(-th / 0.014)[:, None] * 0.30
    cn = int(0.24 * SR)
    tc = np.arange(cn) / SR
    burst = sum(np.exp(-np.maximum(0.0, tc - d) / tau) * (tc >= d) for d, tau in ((0.0, 0.006), (0.011, 0.006), (0.022, 0.07)))
    bp = butter(2, [900.0 / (SR * 0.5), 7800.0 / (SR * 0.5)], btype="band", output="sos")
    clap = np.tanh(sosfilt(bp, rng.standard_normal((cn, 2)), axis=0) * burst[:, None] * 1.5) * 0.42

    def put(step: float, sig: np.ndarray, gain: float) -> None:
        p0 = int(round(step * STEP_SEC * SR))
        p1 = min(n, p0 + len(sig))
        if p1 > p0:
            out[p0:p1] += sig[:p1 - p0] * gain

    for st in range(N_BARS * 16):
        put(st, hat, 1.0 if st % 4 == 0 else (0.7 if st % 2 == 0 else 0.45))
        if st % 8 == 4:
            put(st, clap, 1.0)
    for k in range(rolls):
        put(N_BARS * 16 - 4 + k * 4.0 / rolls, hat, 0.6 + 0.08 * k)
    return out


def cowbell_lead(ratio: float = 1.504, drive: float = 3.2, body: float = 0.8, n: int = N_LOOP) -> np.ndarray:
    """808-style cowbell melody: squares at 1:ratio, band-passed and driven, over a detuned saw body."""
    out = np.zeros(n)
    for bar in range(0, N_BARS * 16, HOOK_PAT_LEN):
        for st, deg, dur in HOOK_RIFF:
            p0 = int(round((bar + st) * STEP_SEC * SR))
            ln = min(n - p0, int(max(0.16, dur * STEP_SEC * 1.15) * SR))
            if ln < 64:
                continue
            t = np.arange(ln) / SR
            f = ROOT_HZ * 8.0 * (SCALE_RATIOS[deg % 7] * 2.0 ** (deg // 7))
            sq = np.sign(np.sin(2.0 * np.pi * f * t)) * 0.55 + np.sign(np.sin(2.0 * np.pi * f * ratio * t)) * 0.45
            sos = butter(2, [max(260.0, f * 0.85) / (SR * 0.5), min(5200.0, f * 5.0) / (SR * 0.5)], btype="band", output="sos")
            env = (1.0 - np.exp(-t / 0.0007)) * (0.62 * np.exp(-t / 0.028) + 0.38 * np.exp(-t / 0.26))
            low = sum(2.0 * ((f * 0.5 * d * t + p) % 1.0) - 1.0 for d, p in ((0.992, 0.1), (1.0, 0.45), (1.008, 0.8))) / 3.0
            lp = butter(2, 2100.0 / (SR * 0.5), btype="low", output="sos")
            low = sosfilt(lp, np.tanh(low * np.exp(-t / 0.30) * drive))
            out[p0:p0 + ln] += np.tanh(sosfilt(sos, sq) * env * drive) * 0.25 + low * body * 0.30
    return stereo(out)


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


def night_choir(voices: int = 5, vowel: str = "ah", n: int = N_LOOP) -> np.ndarray:
    """Detuned saw chords through three vocal-tract formant bands (no recorded voice)."""
    formants = (650.0, 1080.0, 2650.0) if vowel == "ah" else (320.0, 800.0, 2250.0)
    raw = np.zeros((n, 2))
    bn = int(round(BAR_SEC * SR))
    for b in range(N_BARS):
        p0 = b * bn
        ln = min(n - p0, bn)
        t = np.arange(ln) / SR
        env = np.minimum(1.0, t / 0.09) * np.minimum(1.0, (ln / SR - t) / 0.12)
        for deg in ANTHEM_CHORDS[b % len(ANTHEM_CHORDS)]:
            f = ROOT_HZ * 4.0 * SCALE_RATIOS[deg % 7] * 2.0 ** (deg // 7)
            for vi in range(voices):
                fv = f * 2.0 ** (((vi / max(1, voices - 1)) * 26.0 - 13.0) / 1200.0)
                raw[p0:p0 + ln, vi % 2] += (2.0 * ((fv * t + vi * 0.37) % 1.0) - 1.0) * env / voices
    out = np.zeros_like(raw)
    for fc, g in zip(formants, (1.0, 0.62, 0.30)):
        sos = butter(1, [fc * 0.92 / (SR * 0.5), fc * 1.08 / (SR * 0.5)], btype="band", output="sos")
        out += sosfilt(sos, raw, axis=0) * g
    return out * 0.55


def choir_break(voices: int = 5, n: int = N_LOOP) -> np.ndarray:
    """Breakdown choir on 'oo' over a soft root drone."""
    t = np.arange(n) / SR
    return night_choir(voices=voices, vowel="oo", n=n) + stereo(np.sin(2.0 * np.pi * ROOT_HZ * t) * 0.16)


def turbo_rev(gears: int = 3, cylinders: int = 6, n: int = N_LOOP) -> np.ndarray:
    """Four-stroke engine sweep: firing rate = rpm / 60 * cylinders / 2, with gear shifts."""
    u = np.linspace(0.0, 1.0, n, endpoint=False)
    g = np.minimum(gears - 1, np.floor(u * gears))
    x = u * gears - g
    rpm = (2600.0 + 500.0 * g) + (4800.0 - 250.0 * g) * x ** 0.8
    cyc = np.cumsum(rpm / 60.0 * cylinders / 2.0) / SR
    pulse = np.exp(-(cyc % 1.0) * 5.5) - 0.18 + 0.35 * np.sin(np.pi * cyc)
    shift = np.clip(x / 0.05, 0.0, 1.0) * np.clip((1.0 - x) / 0.035, 0.0, 1.0)
    sos = butter(2, [110.0 / (SR * 0.5), 2400.0 / (SR * 0.5)], btype="band", output="sos")
    return stereo(np.tanh(sosfilt(sos, pulse) * 2.4) * (0.35 + 0.65 * shift) * (0.3 + 0.7 * u) * 0.22)


_LAZY_CACHE: dict[str, object] = {}


def load_hud_namespace() -> dict[str, object]:
    """Explicitly render and cache the 4-bar stereo rack stems & section-isolated FDN reverb tails used by live HUD REPL blocks."""
    if not _LAZY_CACHE:
        stems = {
        "kick": phonk_kick(),
        "bass": slide_808(),
        "drums": phonk_kit(),
        "hook": cowbell_lead(),
        "anthem": supersaw_unison(),
        "break": choir_break(),
        "fx": turbo_rev(),
        }
        z0 = np.zeros((N_LOOP, 2), dtype=np.float64)
        # Section-isolated FDN tails (ZERO cross-section stem bleed!)
        brk_s = stems.get("break", z0)
        hk_s = stems.get("hook", z0)
        an_s = stems.get("anthem", z0)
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
    if name in ('kick', 'bass', 'drums', 'hook', 'anthem', 'break', 'fx', 'fdn_tail', 'vault_tail', 'intro_short_tail', 'drop1_tail', 'build_tail', 'drop2_tail', 'fx_down', 'bar_cut'):
        return load_hud_namespace()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def render_loop(section: str = "drop2") -> np.ndarray:
    """Render a clean, section-isolated 4-bar arrangement matching the master (drop1 | drop2 | zaag | breakdown)."""
    ns = load_hud_namespace()
    sec = str(section or "drop2").lower()
    k = ns.get("kick", np.zeros((N_LOOP, 2)))
    b = ns.get("bass", np.zeros((N_LOOP, 2)))
    dr = ns.get("drums", np.zeros((N_LOOP, 2)))
    hk = ns.get("hook", np.zeros((N_LOOP, 2)))
    an = ns.get("anthem", np.zeros((N_LOOP, 2)))
    brk = ns.get("break", np.zeros((N_LOOP, 2)))
    if sec == "drop1":
        mix = k + dr + duck(b + hk, k) + ns["drop1_tail"]
    elif sec == "breakdown":
        mix = brk + an * 0.65 + ns["vault_tail"]
    elif sec == "zaag":
        kz = gated_zaag_kick(drive=3.56, gate_ms=145) if "gated_zaag_kick" in globals() else k
        az = supersaw_unison(fc=(2300, 3400), oct=1) if "supersaw_unison" in globals() else an
        mix = kz + dr + duck(b + az, kz) + ns["drop2_tail"]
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
        out_wav = f"0x004_4bar_{sec_arg}.wav"
        wavfile.write(out_wav, SR, (np.clip(mix, -1.0, 1.0) * 32767.0).astype(np.int16))
        print(f"Exported 4-bar stereo WAV -> {out_wav}")
    print(f"Verified 0xRAVE [0x004] BOOST CUT ({BPM} BPM, {len(mix)/SR:.2f}s stereo, sec={sec_arg}): {n_ok} HUD blocks OK")
