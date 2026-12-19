import numpy as np
from scipy.signal import resample_poly


def _polyblep(t: np.ndarray, dt: np.ndarray) -> np.ndarray:
    """Vectorized 2nd-order PolyBLEP residual for anti-aliased oscillators."""
    out = np.zeros_like(t, dtype=np.float64)
    m1 = t < dt
    if np.any(m1):
        x = t[m1] / dt[m1]
        out[m1] = x + x - x * x - 1.0
    m2 = t > (1.0 - dt)
    if np.any(m2):
        x = (t[m2] - 1.0) / dt[m2]
        out[m2] = x * x + x + x + 1.0
    return out


def polyblep_saw(freq: np.ndarray | float, n_samples: int, sr: int = 48000, phase0: float = 0.0) -> np.ndarray:
    """Anti-aliased PolyBLEP sawtooth oscillator supporting constant or per-sample frequency."""
    if np.ndim(freq) == 0:
        dt = np.full(n_samples, float(freq) / sr, dtype=np.float64)
    else:
        dt = np.asarray(freq, dtype=np.float64)[:n_samples] / sr
    dt = np.clip(dt, 1e-6, 0.45)
    phase = (phase0 + np.cumsum(dt)) % 1.0
    saw = 2.0 * phase - 1.0
    saw -= _polyblep(phase, dt)
    return saw


def polyblep_square(
    freq: np.ndarray | float,
    n_samples: int,
    sr: int = 48000,
    pw: np.ndarray | float = 0.5,
    phase0: float = 0.0,
) -> np.ndarray:
    """Anti-aliased PolyBLEP pulse/square oscillator supporting audio-rate PWM."""
    if np.ndim(freq) == 0:
        dt = np.full(n_samples, float(freq) / sr, dtype=np.float64)
    else:
        dt = np.asarray(freq, dtype=np.float64)[:n_samples] / sr
    dt = np.clip(dt, 1e-6, 0.45)
    pw_arr = np.clip(pw, 0.08, 0.92) if np.ndim(pw) > 0 else float(np.clip(pw, 0.08, 0.92))
    phase = (phase0 + np.cumsum(dt)) % 1.0
    sq = np.where(phase < pw_arr, 1.0, -1.0)
    sq += _polyblep(phase, dt)
    sq -= _polyblep((phase - pw_arr) % 1.0, dt)
    return sq


def polyblep_morph(
    freq: np.ndarray | float,
    n_samples: int,
    sr: int = 48000,
    square_mix: float = 0.25,
    pw: float = 0.42,
    phase0: float = 0.0,
) -> np.ndarray:
    """TB-303 hybrid saw/pulse morph oscillator with zero aliasing."""
    s = polyblep_saw(freq, n_samples, sr=sr, phase0=phase0)
    if square_mix <= 0.001:
        return s
    q = polyblep_square(freq, n_samples, sr=sr, pw=pw, phase0=phase0)
    return s * (1.0 - square_mix) + q * square_mix


def supersaw_stereo(
    freq: np.ndarray | float,
    n_samples: int,
    sr: int = 48000,
    detune_cents: float = 24.0,
    rng: np.random.Generator | None = None,
    drift_hz: float = 0.35,
) -> np.ndarray:
    """
    7-voice stereo-spread PolyBLEP supersaw with per-voice slow analog pitch-drift LFOs
    and full per-sample frequency modulation support.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    offsets = (-1.0, -0.66, -0.33, 0.0, 0.33, 0.66, 1.0)
    pans = (-0.82, 0.70, -0.46, 0.0, 0.46, -0.70, 0.82)
    weights = (0.65, 0.80, 0.90, 1.0, 0.90, 0.80, 0.65)
    t = np.arange(n_samples, dtype=np.float64) / sr
    f_base = np.full(n_samples, float(freq), dtype=np.float64) if np.ndim(freq) == 0 else np.asarray(freq, dtype=np.float64)[:n_samples]

    left = np.zeros(n_samples, dtype=np.float64)
    right = np.zeros(n_samples, dtype=np.float64)
    for i, (off, pan, w) in enumerate(zip(offsets, pans, weights)):
        # Subtle analog pitch drift (+-2.5 cents per voice) prevents static phase cancellation!
        lfo = np.sin(2.0 * np.pi * (drift_hz * (0.7 + 0.13 * i)) * t + float(rng.uniform(0.0, 6.283))) * 2.5
        cents = off * detune_cents + lfo
        f_v = f_base * np.power(2.0, cents / 1200.0)
        s = polyblep_saw(f_v, n_samples, sr=sr, phase0=float(rng.uniform(0.0, 1.0))) * w
        lg = np.cos((pan + 1.0) * np.pi * 0.25)
        rg = np.sin((pan + 1.0) * np.pi * 0.25)
        left += s * lg
        right += s * rg
    norm = sum(weights) * 0.62
    return np.column_stack([left / norm, right / norm])


def reese_bass_stereo(
    freq: np.ndarray | float,
    n_samples: int,
    sr: int = 48000,
    detune_cents: float = 18.0,
) -> np.ndarray:
    """Dark detuned continuous-phase Reese bass with mono-locked fundamental sub."""
    ratio = 2.0 ** (detune_cents / 1200.0)
    f_arr = np.full(n_samples, float(freq)) if np.ndim(freq) == 0 else np.asarray(freq, dtype=np.float64)[:n_samples]
    s1 = polyblep_saw(f_arr * ratio, n_samples, sr=sr, phase0=0.13)
    s2 = polyblep_saw(f_arr / ratio, n_samples, sr=sr, phase0=0.61)
    sub = np.sin(np.cumsum(2.0 * np.pi * f_arr / sr)) * 0.55
    left = (s1 * 0.62 + s2 * 0.38) * 0.65 + sub
    right = (s1 * 0.38 + s2 * 0.62) * 0.65 + sub
    return np.column_stack([left, right])


def fm_metallic(
    carrier_hz: float,
    mod_hz: float,
    mod_index: float,
    n_samples: int,
    sr: int = 48000,
    decay_sec: float = 0.04,
) -> np.ndarray:
    """4-operator industrial through-zero FM metallic synthesizer (2x oversampled internally)."""
    n2 = n_samples * 2
    sr2 = sr * 2
    t = np.arange(n2, dtype=np.float64) / sr2
    e1 = np.exp(-t / max(0.004, decay_sec * 0.55))
    e2 = np.exp(-t / max(0.005, decay_sec * 0.80))
    amp_env = (1.0 - np.exp(-t / 0.0006)) * np.exp(-t / max(0.005, decay_sec))
    op4 = np.sin(2.0 * np.pi * (mod_hz * 1.414) * t) * (mod_index * 0.55) * e1
    op3 = np.sin(2.0 * np.pi * mod_hz * t + op4) * mod_index * e2
    op2 = np.sin(2.0 * np.pi * (carrier_hz * 1.618) * t + op3 * 0.45) * 0.45 * e2
    out2 = np.sin(2.0 * np.pi * carrier_hz * t + op3 + op2) * amp_env
    return resample_poly(out2, 1, 2)[:n_samples]
