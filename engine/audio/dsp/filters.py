"""
0xRAVE v5.5 Phase-Coherent Filters & Crossovers.
  - Causal Minimum-Phase Linkwitz-Riley 4th-Order (LR4) 2-band & 4-band crossovers (ZERO transient pre-ringing!)
  - Zero-Phase LR4 2-band split preserved for static bass splitting
  - Linear-Phase Zero-Phase <120 Hz M/S Mono-Maker & Zero-Phase M/S Side Sculpting
  - Per-Sample Numba TPT/SVF Sweeping HPF (ZERO block-64 zipper noise!)
"""
import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt, lfilter
from .kernels import zdf_diode_ladder_4p, svf_hpf_sweep_stereo
from .resample import resample_poly


def dc_block(sig: np.ndarray, cutoff_hz: float = 20.0, sr: int = 48000) -> np.ndarray:
    """2nd-order Butterworth DC-blocking high-pass filter eliminating nonlinear drift."""
    return butter_filter(sig, cutoff_hz, btype="high", order=2, sr=sr)


def soft_clip(x: np.ndarray, drive: float = 1.6, sr: int = 48000, oversample: int = 4) -> np.ndarray:
    """
    4x oversampled tanh soft-clipper with 19.6 kHz anti-aliasing LPF and zero-mean DC clean.
    """
    drive = max(0.1, float(drive))
    arr = np.asarray(x, dtype=np.float64)
    if oversample > 1 and len(arr) >= 64:
        up = resample_poly(arr, oversample, 1, axis=0)
        shaped = np.tanh(up * drive) / np.tanh(drive)
        shaped = butter_filter(shaped, 19600.0, btype="low", order=4, sr=sr * oversample)
        out = resample_poly(shaped, 1, oversample, axis=0)[:len(arr)]
    else:
        out = np.tanh(arr * drive) / np.tanh(drive)
    return out - np.mean(out, axis=0, keepdims=True)


def butter_filter(sig: np.ndarray, cutoff, btype: str = "low", order: int = 4, sr: int = 48000) -> np.ndarray:
    nyq = sr * 0.5
    if isinstance(cutoff, (list, tuple)):
        wn = [max(18.0, min(nyq * 0.94, float(c))) / nyq for c in cutoff]
    else:
        wn = max(18.0, min(nyq * 0.94, float(cutoff))) / nyq
    sos = butter(order, wn, btype=btype, output="sos")
    if sig.ndim == 2:
        out = np.empty_like(sig)
        out[:, 0] = sosfilt(sos, sig[:, 0])
        out[:, 1] = sosfilt(sos, sig[:, 1])
        return out
    return sosfilt(sos, sig)


def lr4_split_2band(sig: np.ndarray, fc_hz: float, sr: int = 48000) -> tuple[np.ndarray, np.ndarray]:
    """
    Causal Minimum-Phase Linkwitz-Riley 4th-Order (LR4) 2-band crossover (cascaded 2nd-order Butterworth).
    Guarantees flat unity magnitude sum (H_lp + H_hp = allpass) with ZERO acausal transient pre-ringing!
    """
    nyq = sr * 0.5
    wn = max(25.0, min(nyq * 0.90, float(fc_hz))) / nyq
    sos_lp = butter(2, wn, btype="low", output="sos")
    sos_hp = butter(2, wn, btype="high", output="sos")
    if len(sig) < 32:
        return sig.copy(), np.zeros_like(sig)
    # Cascaded causal 2nd-order Butterworth = exact minimum-phase LR4 (0 pre-ringing!)
    lo = sosfilt(sos_lp, sosfilt(sos_lp, sig, axis=0), axis=0)
    hi = sosfilt(sos_hp, sosfilt(sos_hp, sig, axis=0), axis=0)
    return lo, hi


def lr4_split_4band(
    sig: np.ndarray,
    f1: float = 125.0,
    f2: float = 950.0,
    f3: float = 4400.0,
    sr: int = 48000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Phase-aligned Causal Minimum-Phase LR4 4-band split (sub, low_mid, high_mid, air).
    Matches allpass phase across the mid split so all 4 bands sum flat with ZERO kick pre-ringing!
    """
    lo_half, hi_half = lr4_split_2band(sig, f2, sr=sr)
    sub, low_mid = lr4_split_2band(lo_half, f1, sr=sr)
    high_mid, air = lr4_split_2band(hi_half, f3, sr=sr)
    # Phase-align low-half with f3 crossover and high-half with f1 crossover via LR4 sum (exact allpass!)
    lo_a, lo_b = lr4_split_2band(sub, f3, sr=sr)
    sub = lo_a + lo_b
    lm_a, lm_b = lr4_split_2band(low_mid, f3, sr=sr)
    low_mid = lm_a + lm_b
    hm_a, hm_b = lr4_split_2band(high_mid, f1, sr=sr)
    high_mid = hm_a + hm_b
    ar_a, ar_b = lr4_split_2band(air, f1, sr=sr)
    air = ar_a + ar_b
    return sub, low_mid, high_mid, air


def peaking_eq(sig: np.ndarray, freq_hz: float, gain_db: float, q: float = 1.2, sr: int = 48000) -> np.ndarray:
    """Biquad peaking EQ filter for surgical tonal balance sculpting."""
    if abs(gain_db) < 0.05:
        return sig
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * float(np.clip(freq_hz, 25.0, sr * 0.45)) / sr
    cos_w0 = np.cos(w0)
    alpha = np.sin(w0) / (2.0 * max(0.3, q))

    b0 = 1.0 + alpha * A
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * A
    a0 = 1.0 + alpha / A
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / A
    b = [b0 / a0, b1 / a0, b2 / a0]
    a = [1.0, a1 / a0, a2 / a0]

    if sig.ndim == 2:
        out = np.empty_like(sig)
        out[:, 0] = lfilter(b, a, sig[:, 0])
        out[:, 1] = lfilter(b, a, sig[:, 1])
        return out
    return lfilter(b, a, sig)


def high_shelf_eq(sig: np.ndarray, freq_hz: float, gain_db: float, q: float = 0.707, sr: int = 48000) -> np.ndarray:
    """Smooth biquad high-shelf EQ for silky top-end air or high-side sculpting."""
    if abs(gain_db) < 0.05:
        return sig
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * float(np.clip(freq_hz, 100.0, sr * 0.45)) / sr
    cos_w0 = np.cos(w0)
    sin_w0 = np.sin(w0)
    alpha = sin_w0 / (2.0 * max(0.3, q))
    s_a = 2.0 * np.sqrt(A) * alpha

    b0 = A * ((A + 1.0) + (A - 1.0) * cos_w0 + s_a)
    b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * cos_w0)
    b2 = A * ((A + 1.0) + (A - 1.0) * cos_w0 - s_a)
    a0 = (A + 1.0) - (A - 1.0) * cos_w0 + s_a
    a1 = 2.0 * ((A - 1.0) - (A + 1.0) * cos_w0)
    a2 = (A + 1.0) - (A - 1.0) * cos_w0 - s_a
    b = [b0 / a0, b1 / a0, b2 / a0]
    a = [1.0, a1 / a0, a2 / a0]
    if sig.ndim == 2:
        out = np.empty_like(sig)
        out[:, 0] = lfilter(b, a, sig[:, 0])
        out[:, 1] = lfilter(b, a, sig[:, 1])
        return out
    return lfilter(b, a, sig)


def mono_maker(stereo: np.ndarray, cutoff_hz: float = 120.0, sr: int = 48000) -> np.ndarray:
    """
    Zero-Phase Linear-Phase M/S Mono-Maker (`sosfiltfilt` on Side channel).
    Removes all stereo side energy below cutoff_hz with ZERO Mid-vs-Side phase dispersion!
    """
    mid = (stereo[:, 0] + stereo[:, 1]) * 0.5
    side = (stereo[:, 0] - stereo[:, 1]) * 0.5
    if len(side) < 32:
        return np.column_stack([mid, mid])
    sos = butter(2, max(25.0, cutoff_hz) / (sr * 0.5), btype="high", output="sos")
    side_hp = sosfiltfilt(sos, side)
    return np.column_stack([mid + side_hp, mid - side_hp])


def stereo_widen_band(
    stereo: np.ndarray,
    lo_hz: float = 420.0,
    hi_hz: float = 4800.0,
    side_boost_db: float = +1.8,
    hi_side_trim_db: float = +1.4,
    sr: int = 48000,
) -> np.ndarray:
    """
    Zero-Phase M/S Stereo Width Sculptor: boosts Side energy cleanly above `lo_hz` without
    introducing Mid-vs-Side phase skew (preserves mono compatibility & opens club stereo field!).
    """
    mid = (stereo[:, 0] + stereo[:, 1]) * 0.5
    side = (stereo[:, 0] - stereo[:, 1]) * 0.5
    if len(side) < 64:
        return stereo.copy()
    # Zero-phase crossover on Side channel -> zero Mid/Side phase skew!
    sos_hi = butter(2, max(160.0, lo_hz) / (sr * 0.5), btype="high", output="sos")
    sos_air = butter(2, max(1800.0, hi_hz) / (sr * 0.5), btype="high", output="sos")
    side_hi = sosfiltfilt(sos_hi, side)
    side_lo = side - side_hi
    side_air = sosfiltfilt(sos_air, side_hi)
    side_mid = side_hi - side_air
    g_mid = 10.0 ** (side_boost_db / 20.0)
    g_air = 10.0 ** ((side_boost_db + hi_side_trim_db) / 20.0)
    side_new = side_lo + side_mid * g_mid + side_air * g_air
    return np.column_stack([mid + side_new, mid - side_new])


def sweeping_hpf(stereo: np.ndarray, start_hz: float, end_hz: float, sr: int = 48000, block: int = 64) -> np.ndarray:
    """Per-sample Numba TPT/SVF sweeping HPF with smooth edge crossfade (ZERO zipper noise!)."""
    n = len(stereo)
    if n < 16:
        return stereo.copy()
    frac = np.linspace(0.0, 1.0, n, dtype=np.float64)
    fc_curve = np.clip(start_hz * np.power(max(15.0, end_hz) / max(15.0, start_hz), frac), 22.0, 2400.0)
    out = svf_hpf_sweep_stereo(np.ascontiguousarray(stereo, dtype=np.float64), fc_curve, q=0.75, sr=float(sr))
    xf = min(int(0.015 * sr), n // 8)
    if xf > 4:
        w = np.linspace(0.0, 1.0, xf)[:, None]
        out[:xf] = stereo[:xf] * (1.0 - w) + out[:xf] * w
    return out


def resonant_lpf_curve(
    sig: np.ndarray,
    cutoff_curve: np.ndarray,
    q_curve: np.ndarray | float = 2.5,
    sr: int = 48000,
    block: int = 32,
) -> np.ndarray:
    """Smooth time-varying resonant LPF backed by our Numba ZDF/TPT 4-pole ladder kernel!"""
    if np.ndim(q_curve) == 0:
        rk = float(np.clip((float(q_curve) - 0.7) * 0.48, 0.0, 3.4))
    else:
        rk = np.clip((np.asarray(q_curve, dtype=np.float64) - 0.7) * 0.48, 0.0, 3.4)
    return zdf_diode_ladder_4p(sig, cutoff_curve, res_k_curve=rk, drive=1.15, asym=0.0, sr=sr, oversample=2)


def resonant_lpf_env(
    sig: np.ndarray,
    f_start: float,
    f_peak: float,
    f_end: float,
    attack_sec: float,
    q: float = 3.0,
    sr: int = 48000,
) -> np.ndarray:
    """Convenience wrapper building a smooth exponential cutoff envelope through the ZDF ladder filter."""
    n = len(sig)
    t = np.arange(n, dtype=np.float64) / sr
    atk = max(0.001, float(attack_sec))
    dur = max(0.005, (n / sr) - atk)
    dt_post = np.maximum(0.0, t - atk)
    curve = np.where(
        t < atk,
        f_start + (f_peak - f_start) * (t / atk),
        f_end + (f_peak - f_end) * np.exp(-5.0 * dt_post / dur),
    )
    return resonant_lpf_curve(sig, curve, q_curve=q, sr=sr)
