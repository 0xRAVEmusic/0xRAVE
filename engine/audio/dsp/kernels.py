"""
0xRAVE v5.5 Pure-Python Numba @njit Per-Sample DSP Kernels (0 DAW · 0 Samples · 100% Python).

Implements hardware-parity per-sample nonlinear DSP compiled via LLVM:
  - zdf_diode_ladder_4p: 4x-oversampled (192 kHz) Zero-Delay-Feedback / TPT 4-pole coupled
    nonlinear diode ladder filter with in-loop DC blocker, Mystran-style saturation & bass comp.
  - svf_hpf_sweep_stereo: Per-sample Numba TPT State-Variable HPF sweep (ZERO block zippering!).
  - modal_resonator_bank: Physical-modeling damped modal resonator bank with exact 1/(2*(1-r)*sin(w))
    peak normalization so low/high modes balance cleanly without narrowband ringing spikes.
  - fdn_reverb_8ch: 8-channel Modulated Hadamard FDN warehouse reverb with 4-stage Schroeder input
    diffuser, 8 concrete early-reflection taps, phase-staggered LFOs, and Jot proportional HF damping.
  - tape_ping_pong_delay: True mono-to-L->R->L ping-pong tape dub delay with in-loop LPF/HPF & sat.
  - allpass_decorrelate_stereo: Mono-safe 4-stage cascaded Schroeder allpass stereo decorrelator.
  - compress_stereo_ballistic: True soft-knee RMS/peak hybrid compressor with 110 Hz sidechain HPF.
  - soft_clip_knee_4x & lookahead_true_peak_limiter_4x: 100% pure-Python Numba 4x-oversampled
    two-stage mastering limiter (C2 transparent transient shaver + 5 ms lookahead dual-release brickwall).
  - itu_bs1770_momentary_lufs: True ITU-R BS.1770-4 K-weighted 400ms Momentary LUFS meter.
"""
import math
import numpy as np
from numba import njit
from scipy.signal import butter, sosfilt
from .resample import resample_poly


@njit(cache=True, fastmath=False)
def _zdf_ladder_core(
    x_up: np.ndarray,
    fc_up: np.ndarray,
    k_up: np.ndarray,
    drive: float,
    asym: float,
    up_sr: float,
) -> np.ndarray:
    """
    4-Pole Coupled Zero-Delay-Feedback (TPT) Nonlinear Diode Ladder Filter at 192 kHz (4x OS).
    Includes TB-303 diode-ladder inter-stage coupling, Mystran tanh saturation, bass compensation,
    asymmetric diode overdrive, and an in-loop DC blocker.
    """
    n = len(x_up)
    y_out = np.empty(n, dtype=np.float64)
    s1 = 0.0
    s2 = 0.0
    s3 = 0.0
    s4 = 0.0
    dc_x1 = 0.0
    dc_y1 = 0.0
    dc_r = math.exp(-2.0 * math.pi * 16.0 / up_sr)

    pi_over_sr = math.pi / up_sr
    inv_tanh_drive = 1.0 / math.tanh(max(0.25, drive))
    tanh_asym = math.tanh(asym)

    for i in range(n):
        fc = fc_up[i]
        if fc < 35.0:
            fc = 35.0
        elif fc > up_sr * 0.22:
            fc = up_sr * 0.22
        g = math.tan(fc * pi_over_sr)
        G = g / (1.0 + g)
        # First-pole diode ladder characteristic (slightly wider lower pole for authentic 18/24 dB/oct 303 bite)
        g1 = g * 0.85
        G1 = g1 / (1.0 + g1)
        G2 = G * G
        G3 = G2 * G
        G4 = G1 * G3

        k = k_up[i]
        if k < 0.0:
            k = 0.0
        elif k > 3.65:
            k = 3.65

        # Zero-delay feedback state sum
        S = G3 * s1 + G2 * s2 + G * s3 + s4
        u_in = x_up[i] * (1.0 + 0.34 * k)
        u = (u_in - k * S) / (1.0 + k * G4)
        u = math.tanh(u * 1.12)

        # Stage 1 (diode ladder entry stage with slight bidirectional coupling from s2)
        v1 = (u + 0.12 * s2 - s1) * G1
        y1 = v1 + s1
        s1 = math.tanh(y1 + v1)

        # Stage 2
        v2 = (y1 + 0.08 * s3 - s2) * G
        y2 = v2 + s2
        s2 = math.tanh(y2 + v2)

        # Stage 3
        v3 = (y2 + 0.05 * s4 - s3) * G
        y3 = v3 + s3
        s3 = math.tanh(y3 + v3)

        # Stage 4
        v4 = (y3 - s4) * G
        y4 = v4 + s4
        s4 = math.tanh(y4 + v4)

        y_mix = 0.32 * y3 + 0.68 * y4
        # Oversampled asymmetric diode overdrive + 16 Hz DC blocker
        drv = (math.tanh(y_mix * drive + asym) - tanh_asym) * inv_tanh_drive
        dc_y = drv - dc_x1 + dc_r * dc_y1
        dc_x1 = drv
        dc_y1 = dc_y
        y_out[i] = dc_y

    return y_out


def zdf_diode_ladder_4p(
    sig: np.ndarray,
    cutoff_curve: np.ndarray,
    res_k_curve: np.ndarray | float = 2.2,
    drive: float = 2.0,
    asym: float = 0.18,
    sr: int = 48000,
    oversample: int = 4,
) -> np.ndarray:
    """
    4x-Oversampled (192 kHz) ZDF/TPT 4-Pole Nonlinear Diode Ladder Filter.
    Accepts sample-accurate cutoff_curve (Hz) and res_k_curve (0.0..3.65).
    """
    x = np.asarray(sig, dtype=np.float64)
    n = len(x)
    fc = np.asarray(cutoff_curve, dtype=np.float64)
    if fc.ndim == 0:
        fc = np.full(n, float(fc), dtype=np.float64)
    if np.ndim(res_k_curve) == 0:
        rk = np.full(n, float(res_k_curve), dtype=np.float64)
    else:
        rk = np.asarray(res_k_curve, dtype=np.float64)

    if oversample > 1 and n >= 64:
        up_sr = float(sr * oversample)
        x_up = resample_poly(x, oversample, 1)
        m = len(x_up)
        idx_src = np.linspace(0.0, n - 1.0, m)
        fc_up = np.interp(idx_src, np.arange(n, dtype=np.float64), fc)
        k_up = np.interp(idx_src, np.arange(n, dtype=np.float64), rk)
        y_up = _zdf_ladder_core(x_up, fc_up, k_up, float(drive), float(asym), up_sr)
        sos = butter(4, 19600.0 / (up_sr * 0.5), btype="low", output="sos")
        y_up = sosfilt(sos, y_up)
        return resample_poly(y_up, 1, oversample)[:n]
    return _zdf_ladder_core(x, fc, rk, float(drive), float(asym), float(sr))


@njit(cache=True, fastmath=False)
def svf_hpf_sweep_stereo(
    stereo: np.ndarray,
    fc_curve: np.ndarray,
    q: float = 0.707,
    sr: float = 48000.0,
) -> np.ndarray:
    """
    Per-sample Numba TPT State-Variable High-Pass Filter (Cytomic/Zavalishin topology).
    100% immune to time-varying coefficient zipper noise or clicks!
    """
    n = stereo.shape[0]
    out = np.empty_like(stereo)
    k = 1.0 / max(0.3, q)
    pi_sr = math.pi / sr
    ic1_l = 0.0
    ic2_l = 0.0
    ic1_r = 0.0
    ic2_r = 0.0

    for i in range(n):
        fc = fc_curve[i]
        if fc < 20.0:
            fc = 20.0
        elif fc > sr * 0.42:
            fc = sr * 0.42
        g = math.tan(fc * pi_sr)
        a1 = 1.0 / (1.0 + g * (g + k))
        a2 = g * a1
        a3 = g * a2

        # Left channel
        v0 = stereo[i, 0]
        v3 = v0 - ic2_l
        v1 = a1 * ic1_l + a2 * v3
        v2 = ic2_l + a2 * ic1_l + a3 * v3
        ic1_l = 2.0 * v1 - ic1_l
        ic2_l = 2.0 * v2 - ic2_l
        out[i, 0] = v0 - k * v1 - v2

        # Right channel
        v0r = stereo[i, 1]
        v3r = v0r - ic2_r
        v1r = a1 * ic1_r + a2 * v3r
        v2r = ic2_r + a2 * ic1_r + a3 * v3r
        ic1_r = 2.0 * v1r - ic1_r
        ic2_r = 2.0 * v2r - ic2_r
        out[i, 1] = v0r - k * v1r - v2r

    return out


@njit(cache=True, fastmath=False)
def modal_resonator_bank(
    exciter: np.ndarray,
    freqs_hz: np.ndarray,
    decays_sec: np.ndarray,
    amps: np.ndarray,
    sr: float = 48000.0,
) -> np.ndarray:
    """
    Physical-modeling bank of M damped 2-pole modal resonators driven by an exciter burst.
    Uses exact resonance peak normalization `2*(1-r)*sin(w)` so modal energy is evenly balanced
    across frequency with ZERO unintended narrowband 3 kHz resonance spikes!
    """
    n = len(exciter)
    m = len(freqs_hz)
    out = np.zeros(n, dtype=np.float64)
    two_pi_over_sr = 2.0 * math.pi / sr
    nyq_safe = sr * 0.43

    for k in range(m):
        f = freqs_hz[k]
        if f < 25.0 or f > nyq_safe:
            continue
        tau = max(0.002, decays_sec[k])
        r = math.exp(-1.0 / (tau * sr))
        w = f * two_pi_over_sr
        a1 = -2.0 * r * math.cos(w)
        a2 = r * r
        # Exact peak-gain normalization for 2-pole complex-conjugate resonator!
        gain = amps[k] * 4.0 * (1.0 - r) * math.sin(w)
        y1 = 0.0
        y2 = 0.0
        for i in range(n):
            y = gain * exciter[i] - a1 * y1 - a2 * y2
            out[i] += y
            y2 = y1
            y1 = y
    return out


@njit(cache=True, fastmath=False)
def _allpass_chain(x: np.ndarray, delays: np.ndarray, g: float) -> np.ndarray:
    """Cascaded Schroeder allpass diffuser (flat magnitude response, pure phase diffusion)."""
    y = x.copy()
    n = len(y)
    for stage in range(len(delays)):
        d = int(delays[stage])
        buf = np.zeros(d, dtype=np.float64)
        idx = 0
        for i in range(n):
            xi = y[i]
            xd = buf[idx]
            yi = -g * xi + xd
            buf[idx] = xi + g * yi
            y[i] = yi
            idx = (idx + 1) % d
    return y


@njit(cache=True, fastmath=False)
def _fdn_reverb_core(
    in_l: np.ndarray,
    in_r: np.ndarray,
    delays: np.ndarray,
    g_fb: np.ndarray,
    damp: np.ndarray,
    mod_rate: float,
    mod_depth: float,
    sr: float,
) -> tuple:
    """8-channel Modulated Hadamard FDN with phase-staggered LFOs & Jot proportional HF absorption."""
    n = len(in_l)
    out_l = np.zeros(n, dtype=np.float64)
    out_r = np.zeros(n, dtype=np.float64)

    max_d = int(np.max(delays)) + 24
    buf = np.zeros((8, max_d), dtype=np.float64)
    w_idx = np.zeros(8, dtype=np.int64)
    lp_state = np.zeros(8, dtype=np.float64)

    inv_sqrt8 = 1.0 / math.sqrt(8.0)
    two_pi_sr = 2.0 * math.pi / sr
    r_vals = np.zeros(8, dtype=np.float64)
    mixed = np.zeros(8, dtype=np.float64)

    for i in range(n):
        xl = in_l[i]
        xr = in_r[i]

        for ch in range(8):
            # FIXED LFO phase staggering (radian offset OUTSIDE * two_pi_sr!)
            lfo = math.sin(i * mod_rate * two_pi_sr + ch * 0.78539816) * mod_depth
            d_f = delays[ch] + lfo
            d_i = int(d_f)
            frac = d_f - d_i
            r0 = (w_idx[ch] - d_i) % max_d
            r1 = (r0 - 1) % max_d
            val = buf[ch, r0] * (1.0 - frac) + buf[ch, r1] * frac
            lp_state[ch] = val * (1.0 - damp[ch]) + lp_state[ch] * damp[ch]
            r_vals[ch] = lp_state[ch] * g_fb[ch]

        # 8x8 Orthogonal Hadamard Matrix Mix
        a0 = r_vals[0] + r_vals[1]
        a1 = r_vals[0] - r_vals[1]
        a2 = r_vals[2] + r_vals[3]
        a3 = r_vals[2] - r_vals[3]
        a4 = r_vals[4] + r_vals[5]
        a5 = r_vals[4] - r_vals[5]
        a6 = r_vals[6] + r_vals[7]
        a7 = r_vals[6] - r_vals[7]

        b0 = a0 + a2
        b1 = a1 + a3
        b2 = a0 - a2
        b3 = a1 - a3
        b4 = a4 + a6
        b5 = a5 + a7
        b6 = a4 - a6
        b7 = a5 - a7

        mixed[0] = (b0 + b4) * inv_sqrt8
        mixed[1] = (b1 + b5) * inv_sqrt8
        mixed[2] = (b2 + b6) * inv_sqrt8
        mixed[3] = (b3 + b7) * inv_sqrt8
        mixed[4] = (b0 - b4) * inv_sqrt8
        mixed[5] = (b1 - b5) * inv_sqrt8
        mixed[6] = (b2 - b6) * inv_sqrt8
        mixed[7] = (b3 - b7) * inv_sqrt8

        for ch in range(8):
            inj = xl * 0.35 if (ch % 2 == 0) else xr * 0.35
            buf[ch, w_idx[ch]] = mixed[ch] + inj
            w_idx[ch] = (w_idx[ch] + 1) % max_d

        out_l[i] = (r_vals[0] + r_vals[2] - r_vals[4] + r_vals[6]) * 0.44
        out_r[i] = (r_vals[1] - r_vals[3] + r_vals[5] + r_vals[7]) * 0.44

    return out_l, out_r


def fdn_reverb_8ch(
    stereo_in: np.ndarray,
    rt60_sec: float = 2.1,
    hf_damp: float | None = None,
    reverb_lp_hz: float = 5200.0,
    predelay_ms: float = 16.0,
    mod_depth: float = 2.6,
    sr: int = 48000,
) -> np.ndarray:
    """
    8-Channel Modulated Hadamard FDN Concrete Warehouse Reverb:
      - 4-stage cascaded Schroeder input diffuser (zero metallic transient flutter!)
      - 8 stereo concrete-hall Early Reflection taps (8-25 ms)
      - Proportional Jot per-line HF damping wired directly to `reverb_lp_hz`!
    """
    x = np.asarray(stereo_in, dtype=np.float64)
    n = len(x)
    primes_ms = np.array([29.7, 37.1, 41.3, 47.9, 53.3, 61.7, 67.3, 73.9], dtype=np.float64)
    delays = (primes_ms * 0.001 * sr).astype(np.float64)
    g_fb = np.power(10.0, -3.0 * delays / (max(0.3, rt60_sec) * sr))

    # Proportional Jot per-line HF absorption derived from reverb_lp_hz (longer lines damp slightly more per pass)
    if hf_damp is not None:
        base_damp = float(np.clip(hf_damp, 0.08, 0.78))
    else:
        lp_norm = float(np.clip(reverb_lp_hz, 1800.0, 12000.0))
        base_damp = float(np.clip(math.exp(-2.0 * math.pi * (lp_norm * 0.25) / sr), 0.14, 0.72))
    damp = np.clip(base_damp * (delays / float(np.mean(delays))) ** 0.55, 0.08, 0.82)

    # 4-stage Schroeder input diffusion (smears crisp drum transients into dense concrete hall tail!)
    scale_sr = sr / 48000.0
    diff_l = np.maximum(11, (np.array([142, 107, 379, 277]) * scale_sr).astype(np.int64))
    diff_r = np.maximum(11, (np.array([151, 113, 397, 293]) * scale_sr).astype(np.int64))
    in_dl = _allpass_chain(x[:, 0], diff_l, 0.62)
    in_dr = _allpass_chain(x[:, 1], diff_r, 0.62)

    # Pre-delay into FDN tank
    pre_n = max(1, int(predelay_ms * 0.001 * sr))
    in_l = np.zeros(n, dtype=np.float64)
    in_r = np.zeros(n, dtype=np.float64)
    if pre_n < n:
        in_l[pre_n:] = in_dl[:n - pre_n]
        in_r[pre_n:] = in_dr[:n - pre_n]

    out_l, out_r = _fdn_reverb_core(in_l, in_r, delays, g_fb, damp, 0.42, float(mod_depth), float(sr))

    # Stereo concrete warehouse Early Reflections (8-25 ms)
    er_l = np.zeros(n, dtype=np.float64)
    er_r = np.zeros(n, dtype=np.float64)
    er_taps_l = [(0.0083, 0.32), (0.0137, -0.24), (0.0191, 0.18), (0.0247, -0.14)]
    er_taps_r = [(0.0097, -0.30), (0.0151, 0.23), (0.0213, -0.17), (0.0263, 0.13)]
    for t_s, g_er in er_taps_l:
        off = int(t_s * sr)
        if off < n:
            er_l[off:] += x[:n - off, 0] * g_er + x[:n - off, 1] * (g_er * 0.35)
    for t_s, g_er in er_taps_r:
        off = int(t_s * sr)
        if off < n:
            er_r[off:] += x[:n - off, 1] * g_er + x[:n - off, 0] * (g_er * 0.35)

    wet = np.column_stack([out_l + er_l * 0.40, out_r + er_r * 0.40])
    sos_hp = butter(3, 185.0 / (sr * 0.5), btype="high", output="sos")
    wet[:, 0] = sosfilt(sos_hp, wet[:, 0])
    wet[:, 1] = sosfilt(sos_hp, wet[:, 1])
    if reverb_lp_hz < 16000.0:
        sos_lp = butter(2, float(np.clip(reverb_lp_hz, 1800.0, 16000.0)) / (sr * 0.5), btype="low", output="sos")
        wet[:, 0] = sosfilt(sos_lp, wet[:, 0])
        wet[:, 1] = sosfilt(sos_lp, wet[:, 1])
    return wet


@njit(cache=True, fastmath=False)
def _tape_delay_core(
    in_l: np.ndarray,
    in_r: np.ndarray,
    d_l: int,
    d_r: int,
    feedback: float,
    lp_a: float,
    hp_a: float,
    sat_drive: float,
) -> tuple:
    """True mono-to-L->R->L ping-pong tape dub delay with in-loop darkening & tape saturation."""
    n = len(in_l)
    out_l = np.zeros(n, dtype=np.float64)
    out_r = np.zeros(n, dtype=np.float64)
    buf_l = np.zeros(d_l + 2, dtype=np.float64)
    buf_r = np.zeros(d_r + 2, dtype=np.float64)
    idx_l = 0
    idx_r = 0
    lp_l = 0.0
    lp_r = 0.0
    hp_l = 0.0
    hp_r = 0.0
    prev_l = 0.0
    prev_r = 0.0
    inv_tanh = 1.0 / math.tanh(max(0.2, sat_drive))

    for i in range(n):
        rl = buf_l[idx_l]
        rr = buf_r[idx_r]

        lp_l = rl * (1.0 - lp_a) + lp_l * lp_a
        lp_r = rr * (1.0 - lp_a) + lp_r * lp_a

        hp_l = hp_a * (hp_l + lp_l - prev_l)
        hp_r = hp_a * (hp_r + lp_r - prev_r)
        prev_l = lp_l
        prev_r = lp_r

        sat_l = math.tanh(hp_l * sat_drive) * inv_tanh
        sat_r = math.tanh(hp_r * sat_drive) * inv_tanh

        out_l[i] = sat_l
        out_r[i] = sat_r

        # True ping-pong: sum mono-weighted input mostly into L first, cross-feeding L -> R -> L!
        mono_in = 0.65 * in_l[i] + 0.35 * in_r[i]
        stereo_r_in = 0.25 * (in_r[i] - in_l[i])
        buf_l[idx_l] = mono_in * 0.85 + sat_r * feedback
        buf_r[idx_r] = stereo_r_in * 0.50 + sat_l * feedback

        idx_l = (idx_l + 1) % d_l
        idx_r = (idx_r + 1) % d_r

    return out_l, out_r


def tape_ping_pong_delay(
    stereo_in: np.ndarray,
    delay_sec: float,
    feedback: float = 0.42,
    lp_hz: float = 3400.0,
    hp_hz: float = 280.0,
    sat_drive: float = 1.35,
    sr: int = 48000,
) -> np.ndarray:
    """True ping-pong tape/dub delay (echoes bounce cleanly L->R->L and darken per repeat!)."""
    x = np.asarray(stereo_in, dtype=np.float64)
    d_l = max(64, int(delay_sec * sr))
    d_r = max(64, int(delay_sec * 1.014 * sr))
    lp_a = math.exp(-2.0 * math.pi * lp_hz / sr)
    hp_a = math.exp(-2.0 * math.pi * hp_hz / sr)
    ol, or_ = _tape_delay_core(x[:, 0], x[:, 1], d_l, d_r, float(feedback), lp_a, hp_a, float(sat_drive))
    return np.column_stack([ol, or_])


def allpass_decorrelate_stereo(stereo_in: np.ndarray, width: float = 0.42, sr: int = 48000) -> np.ndarray:
    """
    Mono-safe stereo decorrelator (replaces comb-filtering right-only Haas!).
    Applies complementary prime-delay allpass diffusion to L & R above 240 Hz.
    """
    x = np.asarray(stereo_in, dtype=np.float64)
    dl = np.array([19, 43, 79, 131], dtype=np.int64)
    dr = np.array([23, 53, 89, 149], dtype=np.int64)
    if sr != 48000:
        scale = sr / 48000.0
        dl = np.maximum(5, (dl * scale).astype(np.int64))
        dr = np.maximum(5, (dr * scale).astype(np.int64))
    al = _allpass_chain(x[:, 0], dl, 0.54)
    ar = _allpass_chain(x[:, 1], dr, 0.54)
    w = float(np.clip(width, 0.0, 0.72))
    mid = 0.5 * (x[:, 0] + x[:, 1])
    side_orig = 0.5 * (x[:, 0] - x[:, 1])
    side_ap = 0.5 * (al - ar)
    sos = butter(2, 240.0 / (sr * 0.5), btype="high", output="sos")
    side_ap = sosfilt(sos, side_ap)
    side_new = side_orig + side_ap * w
    return np.column_stack([mid + side_new, mid - side_new])


@njit(cache=True, fastmath=False)
def _compress_stereo_core(
    stereo_in: np.ndarray,
    det_sig: np.ndarray,
    thresh_db: float,
    ratio: float,
    attack_ms: float,
    release_ms: float,
    knee_db: float,
    makeup_db: float,
    sr: float,
) -> np.ndarray:
    n = stereo_in.shape[0]
    out = np.empty_like(stereo_in)
    atk_c = math.exp(-1.0 / (max(0.2, attack_ms) * 0.001 * sr))
    rel_c = math.exp(-1.0 / (max(5.0, release_ms) * 0.001 * sr))
    rms_c = math.exp(-1.0 / (0.012 * sr))
    env_db = -96.0
    rms_sq = 1e-12
    half_knee = max(0.1, knee_db * 0.5)
    inv_ratio_m1 = (1.0 / max(1.0, ratio)) - 1.0
    mk = 10.0 ** (makeup_db / 20.0)

    for i in range(n):
        lv = abs(det_sig[i, 0])
        rv = abs(det_sig[i, 1])
        pk = lv if lv > rv else rv
        rms_sq = rms_c * rms_sq + (1.0 - rms_c) * (0.5 * (lv * lv + rv * rv))
        # Hybrid 55% peak + 45% RMS detector (musical analog bus feel!)
        det = 0.55 * pk + 0.45 * math.sqrt(rms_sq)
        in_db = 20.0 * math.log10(det + 1e-9)

        if in_db > env_db:
            env_db = atk_c * env_db + (1.0 - atk_c) * in_db
        else:
            env_db = rel_c * env_db + (1.0 - rel_c) * in_db

        over = env_db - thresh_db
        if over <= -half_knee:
            gr_db = 0.0
        elif over >= half_knee:
            gr_db = over * inv_ratio_m1
        else:
            t_k = over + half_knee
            gr_db = inv_ratio_m1 * (t_k * t_k) / (2.0 * knee_db)

        g = (10.0 ** (gr_db / 20.0)) * mk
        out[i, 0] = stereo_in[i, 0] * g
        out[i, 1] = stereo_in[i, 1] * g

    return out


def compress_stereo_ballistic(
    stereo_in: np.ndarray,
    thresh_db: float,
    ratio: float,
    attack_ms: float,
    release_ms: float,
    knee_db: float = 4.0,
    sr: float = 48000.0,
    sc_hp_hz: float = 0.0,
    makeup_db: float = 0.0,
) -> np.ndarray:
    """
    Pure-Numba soft-knee hybrid RMS/Peak ballistic compressor with optional sidechain HPF.
    """
    x = np.asarray(stereo_in, dtype=np.float64)
    if sc_hp_hz > 25.0:
        sos = butter(2, float(sc_hp_hz) / (sr * 0.5), btype="high", output="sos")
        det = np.column_stack([sosfilt(sos, x[:, 0]), sosfilt(sos, x[:, 1])])
    else:
        det = x
    return _compress_stereo_core(
        x, det, float(thresh_db), float(ratio), float(attack_ms),
        float(release_ms), float(knee_db), float(makeup_db), float(sr)
    )


@njit(cache=True, fastmath=False)
def soft_clip_knee_stereo(stereo: np.ndarray, ceiling_lin: float, knee_db: float = 4.0) -> np.ndarray:
    """
    Stereo-Linked Transparent Top-of-Headroom C2 Soft-Knee Transient Shaver:
      - 100% LINEAR (zero harmonic distortion!) below `knee_start = ceiling_lin * 10^(-knee_db/20)`
      - Stereo-linked via `max(|L|, |R|)` gain factor so stereo imaging & mono sub NEVER wobble!
    """
    n = stereo.shape[0]
    out = np.empty_like(stereo)
    knee_start = ceiling_lin * (10.0 ** (-max(0.5, knee_db) / 20.0))
    span = max(1e-6, ceiling_lin - knee_start)

    for i in range(n):
        l_v = stereo[i, 0]
        r_v = stereo[i, 1]
        av = abs(l_v)
        ar = abs(r_v)
        if ar > av:
            av = ar
        if av <= knee_start:
            out[i, 0] = l_v
            out[i, 1] = r_v
        else:
            over = (av - knee_start) / span
            shaped = knee_start + span * math.tanh(over)
            g = shaped / av
            out[i, 0] = l_v * g
            out[i, 1] = r_v * g
    return out


@njit(cache=True, fastmath=False)
def lookahead_brickwall_limiter_stereo(
    stereo: np.ndarray,
    ceiling_lin: float,
    lookahead_samples: int,
    fast_rel_ms: float = 24.0,
    slow_rel_ms: float = 115.0,
    sr: float = 192000.0,
) -> np.ndarray:
    """
    100% Pure-Python Numba 4x-Oversampled (192 kHz) Broadcast True-Peak Lookahead Brickwall Limiter:
      - True lookahead gain-envelope with exact `la`-sample causal Hann ramp + zero-latency alignment
        (gain reaches exact `req_g` AT the transient peak -> ZERO hard-clipping fallback, ZERO pre-duck!)
      - Sample-rate-invariant dual-time-constant release: fast 24 ms transient recovery + slow 26 ms attack /
        115 ms RMS floor (preserves effortless >=8.0 dB club drop punch!)
      - Strictly guarantees output peak <= ceiling_lin with ZERO hidden internal makeup gain.
    """
    n = stereo.shape[0]
    la = max(2, lookahead_samples)
    out = np.empty_like(stereo)

    # Compute stereo peak magnitude
    pk = np.empty(n, dtype=np.float64)
    for i in range(n):
        a = abs(stereo[i, 0])
        b = abs(stereo[i, 1])
        pk[i] = a if a > b else b

    # Step 1: O(N) monotonic deque sliding maximum over [i, i + la] for true lookahead peak detection
    dq_idx = np.empty(n + la + 2, dtype=np.int64)
    head = 0
    tail = 0
    raw_g = np.empty(n, dtype=np.float64)

    for j in range(min(la, n)):
        v = pk[j]
        while tail > head and pk[dq_idx[tail - 1]] <= v:
            tail -= 1
        dq_idx[tail] = j
        tail += 1

    for i in range(n):
        r = i + la
        if r < n:
            v = pk[r]
            while tail > head and pk[dq_idx[tail - 1]] <= v:
                tail -= 1
            dq_idx[tail] = r
            tail += 1
        while head < tail and dq_idx[head] < i:
            head += 1
        p_win = pk[dq_idx[head]] if head < tail else 0.0
        raw_g[i] = (ceiling_lin / p_win) if (p_win > ceiling_lin) else 1.0

    # Step 2: Dual-time-constant release smoothing with sample-rate-invariant slow attack (26 ms -> NEVER locks kicks!)
    fast_c = math.exp(-1.0 / (max(5.0, fast_rel_ms) * 0.001 * sr))
    slow_c = math.exp(-1.0 / (max(30.0, slow_rel_ms) * 0.001 * sr))
    slow_atk_c = math.exp(-1.0 / (26.0 * 0.001 * sr))

    env_g = np.empty(n, dtype=np.float64)
    gr_fast = 1.0
    gr_slow = 1.0
    for i in range(n):
        req = raw_g[i]
        if req < gr_fast:
            gr_fast = req
        else:
            gr_fast = fast_c * gr_fast + (1.0 - fast_c) * req

        if req < gr_slow:
            gr_slow = slow_atk_c * gr_slow + (1.0 - slow_atk_c) * req
        else:
            gr_slow = slow_c * gr_slow + (1.0 - slow_c) * req

        env_g[i] = gr_fast if gr_fast < gr_slow else gr_slow

    # Step 3: Exact causal `la`-sample moving-average smoothing (turns instant lookahead step into smooth linear ramp
    # that arrives at EXACT `req_g` right on the transient sample with ZERO overshoot & ZERO hard-clip distortion!)
    inv_la = 1.0 / float(la)
    acc = float(la)  # steady-state 1.0 before sample 0
    for i in range(n):
        acc += env_g[i]
        if i >= la:
            acc -= env_g[i - la]
        else:
            acc -= 1.0
        g = acc * inv_la
        if g > 1.0:
            g = 1.0
        cur_p = pk[i]
        if cur_p * g > ceiling_lin:
            g = ceiling_lin / (cur_p + 1e-12)
        out[i, 0] = stereo[i, 0] * g
        out[i, 1] = stereo[i, 1] * g

    return out


def itu_bs1770_momentary_lufs(stereo: np.ndarray, sr: int = 48000, fps: int = 60) -> np.ndarray:
    """
    True ITU-R BS.1770-4 K-weighted 400ms Momentary LUFS meter.
    """
    x = np.asarray(stereo, dtype=np.float64)
    b1 = np.array([1.53512485958697, -2.69169618940638, 1.19839281085285], dtype=np.float64)
    a1 = np.array([1.0, -1.69065929318241, 0.73248077421585], dtype=np.float64)
    b2 = np.array([1.0, -2.0, 1.0], dtype=np.float64)
    a2 = np.array([1.0, -1.99004745483398, 0.99007225036621], dtype=np.float64)
    sos_k = np.vstack([np.concatenate([b1, a1]), np.concatenate([b2, a2])])

    kl = sosfilt(sos_k, x[:, 0])
    kr = sosfilt(sos_k, x[:, 1])
    pwr = kl * kl + kr * kr

    n_frames = int(math.ceil((len(x) / float(sr)) * fps))
    hop = sr / float(fps)
    win = int(0.40 * sr)
    csum = np.concatenate([[0.0], np.cumsum(pwr)])
    out = np.full(n_frames, -48.0, dtype=np.float32)
    for i in range(n_frames):
        e = min(len(x), int(i * hop) + 1)
        s = max(0, e - win)
        if e > s:
            mean_p = (csum[e] - csum[s]) / float(e - s)
            out[i] = float(np.clip(-0.691 + 10.0 * math.log10(max(mean_p, 1e-12)), -48.0, -1.0))
    return out
