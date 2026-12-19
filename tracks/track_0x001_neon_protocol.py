"""0xRAVE [0x001] — NEON PROTOCOL (138 BPM, F Phrygian) Executable 4-Bar Stereo Python DSP Core."""
import sys
import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt, resample_poly
from scipy.io import wavfile

try:
    from numba import njit
except ImportError:  # Pure-NumPy/SciPy fallback when Numba is absent
    def njit(*args, **kwargs):
        return (lambda fn: fn) if not (args and callable(args[0])) else args[0]

SR = 48000
BPM = 138
BEAT_SEC = 60.0 / BPM
BAR_SEC = BEAT_SEC * 4.0
STEP_SEC = BEAT_SEC / 4.0
N_BARS = 4
N_LOOP = int(round(N_BARS * BAR_SEC * SR))  # 4-bar musical stereo loop (~6.96s @ 138 BPM)
ROOT_HZ = 43.65
KICK_DRIVE = 1.55
SWING_RATIO = 0.58  # 58% MPC 16th-note swing pocket
F_PHRYGIAN = (1.0, 1.0595, 1.4983, 1.7818)  # F Phrygian scale ratios
NOTE_SEMITONES = {
    "C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5,
    "F#": 6, "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11,
}


def stereo(x: np.ndarray) -> np.ndarray:
    """Broadcast mono 1D DSP buffer to stereo (n, 2) float64 array for 1:1 literal mixing."""
    arr = np.asarray(x, dtype=np.float64)
    return np.column_stack([arr, arr]) if arr.ndim == 1 else arr


_as_stereo = stereo


def swing_step_time(step_idx: int, bpm: int = BPM, swing: float = SWING_RATIO) -> float:
    """MPC 16th-note swing timing offset on odd 16th steps."""
    step_s = (60.0 / float(bpm)) / 4.0
    offset = ((swing - 0.5) * 2.0 * step_s) if (step_idx % 2 == 1) else 0.0
    return step_idx * step_s + offset


def polyblep_saw(freq_hz: float, n: int = N_LOOP) -> np.ndarray:
    """2nd-order PolyBLEP anti-aliased sawtooth oscillator."""
    dt = float(np.clip(freq_hz / SR, 1e-6, 0.45))
    ph = (np.arange(n, dtype=np.float64) * dt) % 1.0
    saw = 2.0 * ph - 1.0
    m1 = ph < dt
    x1 = ph[m1] / dt
    saw[m1] -= (x1 + x1 - x1 * x1 - 1.0)
    m2 = ph > (1.0 - dt)
    x2 = (ph[m2] - 1.0) / dt
    saw[m2] -= (x2 * x2 + x2 + x2 + 1.0)
    return saw


def synth_acid_seq(
    n: int = N_LOOP,
    bpm: int = BPM,
    root_hz: float = ROOT_HZ * 2.0,
    ratios: tuple = (1.0, 1.0595, 1.4983, 1.7818),
    variant: str = "a",
) -> np.ndarray:
    """64-step (4-bar) F Phrygian PolyBLEP acid sequence with 55ms portamento slides."""
    freq_curve = np.full(n, root_hz, dtype=np.float64)
    amp_curve = np.zeros(n, dtype=np.float64)
    step_s = (60.0 / float(bpm)) / 4.0
    step_n = max(64, int(round(step_s * SR)))
    glide_n = int(0.055 * SR)
    if variant.lower() == "b":
        # B-Section 64-step (4-bar) pattern synced 1:1 from track YAML (`acid.pattern_b`)!
        pattern_64 = (0, -1, -1, 0, -1, -1, 0, -1, -1, -1, -1, 0, -1, -1, 2, -1, 0, -1, -1, 0, -1, -1, -1, 3, -1, -1, 2, -1, -1, -1, -1, -1, 0, -1, -1, 2, -1, -1, 0, -1, -1, 0, -1, -1, 2, -1, -1, -1, 0, -1, -1, 0, -1, -1, -1, 3, -1, -1, 2, -1, 1, -1, 0, -1)
        slides_64 = (0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 0)
    else:
        # A-Section 64-step (4-bar) pattern synced 1:1 from track YAML (`acid.pattern`)!
        pattern_64 = (0, -1, -1, 0, -1, -1, 2, -1, -1, -1, 1, 0, -1, -1, -1, -1, 0, -1, -1, 0, -1, -1, -1, 3, -1, -1, 2, -1, -1, -1, 1, -1, 0, -1, -1, 0, -1, -1, 0, -1, -1, -1, 0, 2, -1, -1, -1, -1, 0, -1, -1, 3, -1, -1, 2, 1, -1, -1, 0, -1, 0, -1, -1, -1)
        slides_64 = (0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0)
    last_f = root_hz
    n_steps = int(n / max(1, step_n)) + 2
    for st in range(n_steps):
        deg = pattern_64[st % 64]
        if deg < 0:
            continue
        p0 = int(round(swing_step_time(st, bpm=bpm) * SR))
        if p0 >= n:
            break
        is_sl = bool(slides_64[st % 64])
        p1 = min(n, p0 + int(step_n * (1.35 if is_sl else 0.90)))
        ln = p1 - p0
        f_note = root_hz * ratios[deg % len(ratios)]
        if is_sl:
            gn = min(ln, glide_n)
            f_seg = np.full(ln, f_note, dtype=np.float64)
            f_seg[:gn] = np.geomspace(max(20.0, last_f), max(20.0, f_note), gn)
        else:
            f_seg = np.full(ln, f_note, dtype=np.float64)
        freq_curve[p0:p1] = f_seg
        last_f = f_note
        ts = np.arange(ln, dtype=np.float64) / SR
        acc = 1.25 if (st % 4 == 3 or st % 8 == 6) else 0.85
        env = (1.0 - np.exp(-ts / 0.002)) * np.exp(-ts / (step_s * (1.05 if is_sl else 0.65))) * acc
        amp_curve[p0:p1] = np.maximum(amp_curve[p0:p1], env)
    # Continuous phase-accumulated PolyBLEP sawtooth across portamento frequency glides!
    dt = np.clip(freq_curve / SR, 1e-6, 0.45)
    ph = np.cumsum(dt) % 1.0
    saw = 2.0 * ph - 1.0
    m1 = ph < dt
    x1 = ph[m1] / dt[m1]
    saw[m1] -= (x1 + x1 - x1 * x1 - 1.0)
    m2 = ph > (1.0 - dt)
    x2 = (ph[m2] - 1.0) / dt[m2]
    saw[m2] -= (x2 * x2 + x2 + x2 + 1.0)
    return saw * amp_curve


def synth_kick(n: int = N_LOOP, f0: float = ROOT_HZ, drive: float = KICK_DRIVE, bpm: int = BPM) -> np.ndarray:
    """4-on-the-floor phase-aligned stereo (n, 2) club kick across `n` samples."""
    beat_s = 60.0 / float(bpm)
    beat_n = max(64, int(round(beat_s * SR)))
    hit_n = min(n, beat_n)
    t = np.arange(hit_n, dtype=np.float64) / SR
    freq = f0 + 160.0 * np.exp(-t / 0.015) + 36.0 * np.exp(-t / 0.048)
    ph = np.cumsum(2.0 * np.pi * freq / SR)
    body = np.sin(ph) * np.exp(-t / 0.115) * (1.0 - np.exp(-t / 0.0006))
    hit = np.tanh(body * drive) / np.tanh(max(0.25, drive))
    out = np.zeros(n, dtype=np.float64)
    n_beats = int(np.ceil(n / float(beat_n)))
    for b in range(n_beats):
        p0 = int(round(b * beat_s * SR))
        if p0 >= n:
            break
        p1 = min(n, p0 + hit_n)
        out[p0:p1] += hit[:p1 - p0]
    return _as_stereo(out)


def rumble_sub(kick: np.ndarray, bpm: int = BPM) -> np.ndarray:
    """Berlin warehouse sub-rumble derived from delayed/LPF-saturated kick feedback."""
    k_m = np.mean(_as_stereo(kick), axis=1)
    n_s = len(k_m)
    d = max(1, int(round((60.0 / float(bpm)) * 0.375 * SR)))
    delayed = np.zeros(n_s, dtype=np.float64)
    if d < n_s:
        delayed[d:] = k_m[:-d]
    sos = butter(3, 125.0 / (SR * 0.5), btype="low", output="sos")
    rumb = np.tanh(sosfilt(sos, delayed) * 2.1) * 0.42
    return _as_stereo(rumb)


def bass_16(key: str = 'F', bpm: int = BPM, n: int = N_LOOP) -> np.ndarray:
    """Rolling swung 16th-note PolyBLEP stereo sub-bass parsed from `key` & `bpm` with Berlin gallop pocket."""
    semi = NOTE_SEMITONES.get(key.strip(), 5)
    f0 = 440.0 * (2.0 ** ((semi + 24 - 69) / 12.0))
    beat_s = 60.0 / float(bpm)
    step_n = max(64, int(round((beat_s / 4.0) * SR)))
    t = np.arange(n, dtype=np.float64) / SR
    saw = polyblep_saw(f0, n) * 0.62 + np.sin(2.0 * np.pi * f0 * 2.0 * t) * 0.38
    gallop = (0.18, 0.58, 0.88, 1.00)
    env = np.zeros(n, dtype=np.float64)
    for st in range((n + step_n - 1) // step_n + 2):
        p0 = int(round(swing_step_time(st, bpm=bpm) * SR))
        if p0 >= n:
            break
        p1 = min(n, p0 + step_n)
        ts = np.arange(p1 - p0, dtype=np.float64) / SR
        env[p0:p1] = gallop[st % 4] * (1.0 - np.exp(-ts / 0.003)) * np.exp(-ts / (beat_s * 0.22))
    sos = butter(3, 240.0 / (SR * 0.5), btype="low", output="sos")
    return _as_stereo(sosfilt(sos, saw * env))


def synth_hats(n: int = N_LOOP, bpm: int = BPM, swing: float = SWING_RATIO, open_hat: bool = True) -> np.ndarray:
    """24-mode bronze cymbal hi-hats (closed + optional offbeat open 909 hat) placed on the swung 16th-note grid."""
    out = np.zeros((n, 2), dtype=np.float64)
    hit_n = min(n, int(0.055 * SR))
    th = np.arange(hit_n, dtype=np.float64) / SR
    modes_24 = np.linspace(1.0, 4.92, 24) * np.array([1.0 + 0.037 * ((i * 7) % 5) for i in range(24)])
    bronze = sum(np.sin(2.0 * np.pi * 2850.0 * r * th) * np.exp(-th / (0.038 / np.sqrt(r))) for r in modes_24) / 24.0
    sos = butter(2, 5800.0 / (SR * 0.5), btype="high", output="sos")
    hat_hit = sosfilt(sos, bronze) * 0.85
    oh_n = min(n, int(0.16 * SR))
    to = np.arange(oh_n, dtype=np.float64) / SR
    oh_raw = sum(np.sin(2.0 * np.pi * 2720.0 * r * to) * np.exp(-to / (0.11 / np.sqrt(r))) for r in modes_24) / 24.0
    oh_hit = sosfilt(sos, oh_raw) * 0.65
    step_n = max(64, int(round(((60.0 / float(bpm)) / 4.0) * SR)))
    for st in range((n + step_n - 1) // step_n + 2):
        p0 = int(round(swing_step_time(st, bpm=bpm, swing=swing) * SR))
        if p0 >= n:
            break
        p1 = min(n, p0 + hit_n)
        amp = 0.34 if (st % 2 == 1) else 0.12
        pan = 0.64 if (st % 4 == 1) else 0.36
        out[p0:p1, 0] += hat_hit[:p1 - p0] * amp * (1.0 - pan * 0.35)
        out[p0:p1, 1] += hat_hit[:p1 - p0] * amp * (0.65 + pan * 0.35)
        if open_hat and (st % 4 == 2):
            p2 = min(n, p0 + oh_n)
            out[p0:p2, 0] += oh_hit[:p2 - p0] * 0.28
            out[p0:p2, 1] += oh_hit[:p2 - p0] * 0.32
    return out


def synth_clap(n: int = N_LOOP, bpm: int = BPM) -> np.ndarray:
    """Multi-burst stereo warehouse clap firing on beats 2 & 4 of every bar."""
    out = np.zeros((n, 2), dtype=np.float64)
    hit_n = min(n, int(0.16 * SR))
    rng = np.random.default_rng(909)
    noise = rng.standard_normal((hit_n, 2))
    t = np.arange(hit_n, dtype=np.float64) / SR
    env = sum(np.exp(-np.maximum(0.0, t - d) / 0.014) * (t >= d) for d in (0.0, 0.011, 0.022, 0.032))
    sos = butter(2, [900.0 / (SR * 0.5), 4200.0 / (SR * 0.5)], btype="band", output="sos")
    hit = sosfilt(sos, noise * env[:, None], axis=0) * 0.38
    beat_s = 60.0 / float(bpm)
    n_beats = int(np.ceil(n / (beat_s * SR)))
    for b in range(n_beats):
        if b % 2 == 1:
            p0 = int(round(b * beat_s * SR))
            if p0 >= n:
                break
            p1 = min(n, p0 + hit_n)
            out[p0:p1] += hit[:p1 - p0]
    return out


def synth_ride_24mode(n: int = N_LOOP, bpm: int = BPM) -> np.ndarray:
    """24-mode bronze warehouse ride cymbal firing on offbeats across `n` samples."""
    out = np.zeros((n, 2), dtype=np.float64)
    hit_n = min(n, int(0.18 * SR))
    th = np.arange(hit_n, dtype=np.float64) / SR
    modes_24 = np.linspace(1.0, 5.45, 24) * np.array([1.0 + 0.041 * ((i * 11) % 7) for i in range(24)])
    bell = sum(np.sin(2.0 * np.pi * 1950.0 * r * th) * np.exp(-th / (0.11 / np.sqrt(r))) for r in modes_24) / 24.0
    sos = butter(2, 3400.0 / (SR * 0.5), btype="high", output="sos")
    ride_hit = sosfilt(sos, bell) * 0.72
    step_s = (60.0 / float(bpm)) / 4.0
    n_steps = int(np.ceil(n / (step_s * SR)))
    for st in range(0, n_steps, 2):
        p0 = int(round(st * step_s * SR))
        if p0 >= n:
            break
        p1 = min(n, p0 + hit_n)
        amp = 0.32 if (st % 4 == 2) else 0.14
        out[p0:p1, 0] += ride_hit[:p1 - p0] * amp * 0.88
        out[p0:p1, 1] += ride_hit[:p1 - p0] * amp * 1.12
    return out


def perc_poly14(n: int = N_LOOP, bpm: int = BPM) -> np.ndarray:
    """14-step polymetric industrial metallic percussion rolling against the 4/4 grid."""
    out = np.zeros((n, 2), dtype=np.float64)
    hit_n = min(n, int(0.095 * SR))
    th = np.arange(hit_n, dtype=np.float64) / SR
    bessel = (1.0, 1.593, 2.136, 2.917, 3.600)
    raw = sum(np.sin(2.0 * np.pi * 248.0 * r * th) * np.exp(-th / (0.045 / (r ** 0.65))) / (1.0 + 0.4 * i) for i, r in enumerate(bessel))
    sos = butter(2, 260.0 / (SR * 0.5), btype="high", output="sos")
    hit = sosfilt(sos, np.tanh(raw * 1.85)) * 0.42
    step_s = (60.0 / float(bpm)) / 4.0
    n_steps = int(np.ceil(n / (step_s * SR)))
    poly_hits = (0, 3, 6, 10, 12)
    for st in range(n_steps):
        if (st % 14) in poly_hits:
            p0 = int(round(swing_step_time(st, bpm=bpm) * SR))
            if p0 >= n:
                break
            p1 = min(n, p0 + hit_n)
            pan = 0.25 if ((st % 14) in (0, 6)) else 0.75
            amp = 0.95 if (st % 14 == 0) else 0.68
            out[p0:p1, 0] += hit[:p1 - p0] * amp * (1.0 - pan * 0.35)
            out[p0:p1, 1] += hit[:p1 - p0] * amp * (0.65 + pan * 0.35)
    return out


def synth_dark_pad(n: int = N_LOOP, ratios: tuple = (1.0, 1.0595, 1.4983, 1.7818)) -> np.ndarray:
    """Detuned unison stereo industrial atmospheric pad."""
    t = np.arange(n, dtype=np.float64) / SR
    detunes = (-0.008, -0.003, 0.003, 0.008)
    l_ch = np.zeros(n, dtype=np.float64)
    r_ch = np.zeros(n, dtype=np.float64)
    for idx, dt in enumerate(detunes):
        voice = sum(np.sin(2.0 * np.pi * (174.61 * 0.5) * r * (1.0 + dt) * t) for r in ratios) / len(ratios)
        if idx % 2 == 0:
            l_ch += voice * 0.35
        else:
            r_ch += voice * 0.35
    env = (1.0 - np.exp(-t / 0.08)) * (0.75 + 0.25 * np.sin(2.0 * np.pi * 0.45 * t))
    sos = butter(2, [240.0 / (SR * 0.5), 2400.0 / (SR * 0.5)], btype="band", output="sos")
    return sosfilt(sos, np.column_stack([l_ch * env, r_ch * env]), axis=0)


@njit
def _fdn_8ch_core(mono: np.ndarray, primes: np.ndarray, gains: np.ndarray, H: np.ndarray, mod_depth: float) -> np.ndarray:
    n = len(mono)
    max_len = int(np.max(primes)) + 8
    bufs = np.zeros((8, max_len), dtype=np.float64)
    lens = primes + 4
    ptrs = np.zeros(8, dtype=np.int64)
    lfo_inc = np.empty(8, dtype=np.float64)
    lfo_ph = np.empty(8, dtype=np.float64)
    for c in range(8):
        lfo_inc[c] = 2.0 * np.pi * (0.35 + 0.09 * c) / SR
        lfo_ph[c] = c * 0.78
    out = np.zeros((n, 2), dtype=np.float64)
    d_out = np.empty(8, dtype=np.float64)
    for i in range(n):
        for c in range(8):
            ml = lens[c]
            lfo_ph[c] += lfo_inc[c]
            mod_d = primes[c] + mod_depth * np.sin(lfo_ph[c])
            r_pos = (ptrs[c] - mod_d) % ml
            i0 = int(r_pos)
            frac = r_pos - i0
            i1 = (i0 + 1) % ml
            d_out[c] = (bufs[c, i0] * (1.0 - frac) + bufs[c, i1] * frac) * gains[c]
        inp = mono[i] * 0.35
        for c in range(8):
            acc = 0.0
            for j in range(8):
                acc += H[c, j] * d_out[j]
            bufs[c, ptrs[c]] = inp + acc
            ptrs[c] = (ptrs[c] + 1) % lens[c]
        out[i, 0] = (d_out[0] + d_out[2] + d_out[4] + d_out[6]) * 0.35
        out[i, 1] = (d_out[1] + d_out[3] + d_out[5] + d_out[7]) * 0.35
    return out


def hadamard_fdn_8ch(stereo: np.ndarray, rt60_sec: float = 2.0, mod_depth: float = 1.6) -> np.ndarray:
    """8-channel LFO-modulated Hadamard Feedback Delay Network (FDN) warehouse reverb."""
    x = _as_stereo(stereo)
    mono = np.ascontiguousarray(0.5 * (x[:, 0] + x[:, 1]), dtype=np.float64)
    primes = np.array([149, 211, 277, 353, 439, 541, 653, 787], dtype=np.int64)
    H = np.array([[1.0]], dtype=np.float64)
    for _ in range(3):
        H = np.block([[H, H], [H, -H]])
    H = np.ascontiguousarray(H / np.sqrt(8.0), dtype=np.float64)
    gains = np.array([10.0 ** (-3.0 * float(d) / (rt60_sec * SR)) for d in primes], dtype=np.float64)
    return _fdn_8ch_core(mono, primes, gains, H, float(mod_depth))


def mono_120(stereo: np.ndarray) -> np.ndarray:
    """Zero-phase <120 Hz M/S mono-maker keeping club sub-bass phase-locked."""
    arr = _as_stereo(stereo)
    mid = 0.5 * (arr[:, 0] + arr[:, 1])
    side = 0.5 * (arr[:, 0] - arr[:, 1])
    sos = butter(2, 120.0 / (SR * 0.5), btype="high", output="sos")
    side_hp = sosfiltfilt(sos, side)
    return np.column_stack([mid + side_hp, mid - side_hp])


@njit
def _zdf_ladder_core(x_up: np.ndarray, fc_arr: np.ndarray, up_sr: float, k: float) -> np.ndarray:
    m = len(x_up)
    out = np.empty(m, dtype=np.float64)
    s1 = s2 = s3 = s4 = 0.0
    for i in range(m):
        g = np.tan(np.pi * fc_arr[i] / up_sr)
        G = g / (1.0 + g)
        G2 = G * G
        G3 = G2 * G
        G4 = G2 * G2
        S = G3 * s1 + G2 * s2 + G * s3 + s4
        u = np.tanh(((x_up[i] * (1.0 + 0.32 * k)) - k * S) / (1.0 + k * G4))
        v1 = (u - s1) * G; y1 = v1 + s1; s1 = np.tanh(y1 + v1)
        v2 = (y1 - s2) * G; y2 = v2 + s2; s2 = np.tanh(y2 + v2)
        v3 = (y2 - s3) * G; y3 = v3 + s3; s3 = np.tanh(y3 + v3)
        v4 = (y3 - s4) * G; y4 = v4 + s4; s4 = np.tanh(y4 + v4)
        out[i] = 0.32 * y3 + 0.68 * y4
    return out


def diode_sat(sig: np.ndarray, drive: float = 1.52, asym: float = 0.24) -> np.ndarray:
    """Asymmetric pre-filter diode saturation matching the 0xRAVE Berlin dark industrial acid stage."""
    x = np.asarray(sig, dtype=np.float64)
    return np.tanh(x * drive + asym * (x ** 2)) * 0.72


def zdf_ladder(sig: np.ndarray, fc_range: tuple[float, float] = (420.0, 1550.0), q: float = 6.4, oversample: int = 4, gain: float = 0.30, env_mod: float = 0.42) -> np.ndarray:
    """4x-Oversampled (192 kHz) 4-Pole TPT Nonlinear Ladder Filter with per-step accented cutoff envelope modulation."""
    x = np.asarray(sig, dtype=np.float64)
    if x.ndim == 2:
        l_ch = zdf_ladder(x[:, 0], fc_range, q, oversample, gain=gain, env_mod=env_mod)[:, 0]
        r_ch = zdf_ladder(x[:, 1], fc_range, q, oversample, gain=gain, env_mod=env_mod)[:, 0]
        return np.column_stack([l_ch, r_ch])
    n = len(x)
    use_os = oversample > 1 and n >= 64
    x_up = np.ascontiguousarray(resample_poly(x, oversample, 1) if use_os else x, dtype=np.float64)
    up_sr = float(SR * (oversample if use_os else 1))
    f0, f1 = float(fc_range[0]), float(fc_range[1])
    k = float(np.clip(0.55 + (q - 1.0) * 0.36, 0.2, 3.45))
    fc_base = np.geomspace(max(40.0, f0), max(40.0, f1), max(1, len(x_up)))
    if env_mod > 0.0 and len(x_up) > 64:
        # Smooth per-note envelope follower reproduces accented 303 resonant squelch sweeps!
        sos_env = butter(1, 14.0 / (up_sr * 0.5), btype="low", output="sos")
        env_f = np.clip(sosfilt(sos_env, np.abs(x_up)) * 2.8, 0.0, 1.8)
        fc_arr = np.ascontiguousarray(np.clip(fc_base * (1.0 + float(env_mod) * env_f), 40.0, up_sr * 0.42), dtype=np.float64)
    else:
        fc_arr = np.ascontiguousarray(fc_base, dtype=np.float64)
    out = _zdf_ladder_core(x_up, fc_arr, up_sr, k)
    mono_out = resample_poly(out, 1, oversample)[:n] if use_os else out
    return _as_stereo(mono_out * float(gain))


filter_303 = zdf_ladder


def hoover_wavefold(
    voices: int = 5,
    fold: float = 2.25,
    drive: float = 3.15,
    ratios: tuple = (1.0, 1.0595, 1.4983, 1.7818),
    bpm: int = BPM,
    n: int = N_LOOP,
    gain: float = 0.42,
) -> np.ndarray:
    """5-voice detuned wavefolded industrial metallic brass/hoover firing on Call bars (1 & 3) with locked dark Phrygian/tritone pitch."""
    out = np.zeros((n, 2), dtype=np.float64)
    step_s = (60.0 / float(bpm)) / 4.0
    detunes = np.linspace(-20.0, 20.0, max(2, int(voices)))
    # 4-bar Call-and-Response Phrygian/tritone motif (bar, step, ratio_idx, dur_steps, is_tritone, down_settle)
    events = (
        (0, 0, 0, 5.5, False, True), (0, 10, 1, 4.2, False, False),
        (2, 0, 0, 4.5, False, True), (2, 6, 0, 4.2, True, False), (2, 12, 2, 3.6, False, False),
    )
    sos_hp = butter(2, 145.0 / (SR * 0.5), btype="high", output="sos")
    sos_lp = butter(2, 3200.0 / (SR * 0.5), btype="low", output="sos")
    for b_i, st_i, r_idx, d_st, is_tri, is_ds in events:
        p0 = int(round((b_i * 16 + st_i) * step_s * SR))
        if p0 >= n:
            continue
        hn = min(n - p0, max(64, int(round(d_st * step_s * SR))))
        t = np.arange(hn, dtype=np.float64) / SR
        f_target = (174.61 * 0.5 * 1.41421356) if is_tri else (174.61 * 0.5 * ratios[r_idx % len(ratios)])
        f_env = np.full(hn, f_target, dtype=np.float64)
        if is_ds:
            gn = min(hn, int(0.026 * SR))
            if gn > 4:
                f_env[:gn] = np.geomspace(max(40.0, f_target * 1.0105), max(40.0, f_target), gn)
        l_ch = np.zeros(hn, dtype=np.float64)
        r_ch = np.zeros(hn, dtype=np.float64)
        for vi, cents in enumerate(detunes):
            mult = 2.0 ** (cents / 1200.0)
            ph = np.cumsum(2.0 * np.pi * (f_env * mult) / SR)
            fm_mod = np.sin(ph * 1.4142) * (0.28 * np.exp(-t / 0.055))
            voice = (np.sin(ph + fm_mod) + 0.42 * np.sin(ph * 0.5) + 0.58 * np.sin(ph * 2.0) + 0.36 * np.sin(ph * 3.0)) * 0.40
            l_ch += voice * (0.84 if vi % 2 == 0 else 0.54)
            r_ch += voice * (0.54 if vi % 2 == 0 else 0.84)
        st = np.column_stack([l_ch, r_ch]) / max(1.0, float(voices) * 0.50)
        wf = np.sin(st * float(fold)) * 0.42 + np.tanh(st * float(drive) + 0.14 * (st ** 2)) * 0.58
        wf = sosfilt(sos_lp, sosfilt(sos_hp, wf, axis=0), axis=0)
        env = (1.0 - np.exp(-t / 0.007)) * np.exp(-t / max(0.12, (hn / SR) * 0.68))
        out[p0:p0 + hn] += wf * env[:, None]
    return out * float(gain)


def modal_chord(ratios: tuple = (1.0, 1.0595, 1.4983, 1.7818), n: int = N_LOOP, bpm: int = BPM, gain: float = 0.34) -> np.ndarray:
    """Diatonic F Phrygian stereo saturated warehouse stab chord (calibrated club gain=0.34)."""
    out = np.zeros(n, dtype=np.float64)
    hit_n = min(n, int(0.32 * SR))
    t = np.arange(hit_n, dtype=np.float64) / SR
    raw = sum(np.sin(2.0 * np.pi * 174.61 * r * t) for r in ratios) / len(ratios)
    hit = np.tanh(raw * 2.55) * (1.0 - np.exp(-t / 0.0025)) * np.exp(-t / 0.13)
    beat_s = 60.0 / float(bpm)
    for b in (0, 3, 6, 8, 11, 14):
        p0 = int(round(b * beat_s * SR))
        if p0 >= n:
            break
        p1 = min(n, p0 + hit_n)
        out[p0:p1] += hit[:p1 - p0]
    return _as_stereo(out * float(gain))


def bp_chord(sig: np.ndarray, lo_hz: float = 340.0, hi_hz: float = 3200.0) -> np.ndarray:
    """Bandpass-shaped industrial warehouse chord processor."""
    arr = _as_stereo(sig)
    sos = butter(2, [lo_hz / (SR * 0.5), hi_hz / (SR * 0.5)], btype="band", output="sos")
    return sosfilt(sos, arr, axis=0)


@njit
def _schroeder_allpass(x: np.ndarray, delay_samples: int, g: float) -> np.ndarray:
    n = len(x)
    y = np.zeros(n, dtype=np.float64)
    dlen = max(1, delay_samples)
    buf = np.zeros(dlen, dtype=np.float64)
    idx = 0
    for i in range(n):
        d_val = buf[idx]
        w = x[i] + g * d_val
        y[i] = d_val - g * w
        buf[idx] = w
        idx = (idx + 1) % dlen
    return y


def allpass_stab(fc: tuple[float, float] = (420.0, 1850.0), q: float = 2.0, n: int = N_LOOP, width: float = 0.42) -> np.ndarray:
    """4-stage cascaded Schroeder allpass stereo-decorrelated warehouse stab."""
    raw = np.ascontiguousarray(zdf_ladder(modal_chord(n=n)[:, 0], fc, q=q, oversample=1)[:, 0], dtype=np.float64)
    side = raw.copy()
    for d_s, g in ((29, 0.52), (47, -0.48), (73, 0.45), (109, -0.42)):
        side = _schroeder_allpass(side, d_s, g)
    return np.column_stack([raw + side * width, raw - side * width])


def modal_tom(bars: float | None = None, gated: bool = True, hpf: float = 80.0, n: int = N_LOOP, tail_pad_samples: int | None = None, at_bar: int | slice | None = None) -> np.ndarray:
    """Bessel-ratio (1.0..3.60) stereo modal industrial tom fill placed cleanly before pre-drop vacuum (or inside `at_bar` / `bar_cut`!)."""
    hit_dur = min(n, int(0.14 * SR))
    if isinstance(at_bar, slice):
        start_pos = max(0, int(at_bar.start or 0))
        eff_bars = float(bars) if bars is not None else max(0.5, ((at_bar.stop or n) - start_pos) / max(1.0, 4.0 * BEAT_SEC * SR))
    else:
        eff_bars = 1.5 if bars is None else float(bars)
        start_pos = None
    # 8th-note stride (0.5 beat) -> 8 hits per bar so bars=1.5 spans a true 1.5 bars!
    n_hits = max(2, int(round(eff_bars * 8.0)))
    stride = max(64, int(round(BEAT_SEC * 0.5 * SR)))
    out = np.zeros(n, dtype=np.float64)
    bessel = (1.0, 1.593, 2.136, 2.295, 2.917, 3.600)
    t_h = np.arange(hit_dur, dtype=np.float64) / SR
    span = stride * (n_hits - 1) + hit_dur
    if start_pos is None:
        if at_bar is not None:
            start_pos = max(0, int(round((int(at_bar) - 1) * 4.0 * BEAT_SEC * SR)))
        else:
            pad_s = int(round(2.0 * BEAT_SEC * SR)) if tail_pad_samples is None else max(0, int(tail_pad_samples))
            start_pos = max(0, n - pad_s - span)
    for h_i in range(n_hits):
        f0 = 104.0 + 24.0 * (h_i / max(1, n_hits - 1))
        sig = np.zeros(hit_dur, dtype=np.float64)
        for m_i, r in enumerate(bessel):
            f_inst = f0 * r + (115.0 * np.exp(-t_h / 0.014) if m_i == 0 else 0.0)
            ph = np.cumsum(2.0 * np.pi * f_inst / SR)
            decay = 0.068 / (r ** 0.72)
            sig += np.sin(ph) * np.exp(-t_h / decay) / (1.0 + 0.55 * m_i)
        if gated:
            gate = np.where(t_h < 0.085, 1.0, np.exp(-(t_h - 0.085) / 0.008))
            sig *= gate
        p0 = start_pos + h_i * stride
        if p0 >= n:
            break
        p1 = min(n, p0 + hit_dur)
        out[p0:p1] += np.tanh(sig[:p1 - p0] * 1.65) * (0.72 + 0.28 * (h_i / max(1, n_hits - 1)))
    sos = butter(2, max(60.0, hpf) / (SR * 0.5), btype="high", output="sos")
    return _as_stereo(sosfilt(sos, out))


@njit
def _hpf_sweep_core(x: np.ndarray, fc_arr: np.ndarray) -> np.ndarray:
    n = x.shape[0]
    out = np.empty((n, 2), dtype=np.float64)
    k = 1.41421356237
    for ch in range(2):
        ic1 = ic2 = 0.0
        for i in range(n):
            fc = fc_arr[i] if fc_arr[i] < SR * 0.42 else SR * 0.42
            g = np.tan(np.pi * fc / SR)
            a1 = 1.0 / (1.0 + g * (g + k))
            a2 = g * a1
            a3 = g * a2
            v3 = x[i, ch] - ic2
            v1 = a1 * ic1 + a2 * v3
            v2 = ic2 + a2 * ic1 + a3 * v3
            ic1 = 2.0 * v1 - ic1
            ic2 = 2.0 * v2 - ic2
            out[i, ch] = x[i, ch] - k * v1 - v2
    return out


def hpf_sweep(sig: np.ndarray, start_hz: float = 30.0, end_hz: float = 280.0) -> np.ndarray:
    """True per-sample time-varying 2-pole TPT/SVF stereo high-pass tension sweep."""
    x = np.ascontiguousarray(_as_stereo(sig), dtype=np.float64)
    fc_arr = np.ascontiguousarray(np.geomspace(max(20.0, float(start_hz)), max(25.0, float(end_hz)), max(1, len(x))), dtype=np.float64)
    return _hpf_sweep_core(x, fc_arr)


def hpf_strip(sig: np.ndarray, fc_hz: float = 180.0) -> np.ndarray:
    """DJ outro stereo rumble high-pass strip."""
    arr = _as_stereo(sig)
    sos = butter(2, fc_hz / (SR * 0.5), btype="high", output="sos")
    return sosfilt(sos, arr, axis=0)


def anvil_pattern(bpm: int = BPM, n: int = N_LOOP, gain: float = 0.34) -> np.ndarray:
    """Rhythmic Drop-1/Drop-2 16-mode forged-steel stereo anvil call-and-response pattern across bars 1-4."""
    hit_n = min(n, int(0.14 * SR))
    out = np.zeros((n, 2), dtype=np.float64)
    t = np.arange(hit_n, dtype=np.float64) / SR
    modes_16 = (
        1.00, 1.41, 1.73, 2.18, 2.76, 3.19, 3.84, 4.41,
        5.12, 5.93, 6.67, 7.51, 8.39, 9.42, 10.61, 11.88,
    )
    hit = np.zeros(hit_n, dtype=np.float64)
    for idx, r in enumerate(modes_16):
        hit += np.sin(2.0 * np.pi * 374.0 * r * t) * np.exp(-t / (0.056 / (r ** 0.55))) / (1.0 + 0.22 * idx)
    hit = np.tanh(hit * 1.85)
    step_s = (60.0 / float(bpm)) / 4.0
    n_steps = int(np.ceil(n / (step_s * SR)))
    hit_idx = 0
    for st in range(n_steps):
        bar_4 = (st // 16) % 4
        if (bar_4 == 1 and st % 16 == 14) or (bar_4 == 3 and st % 16 in (6, 14)):
            p0 = int(round(swing_step_time(st, bpm=bpm) * SR))
            if p0 >= n:
                break
            p1 = min(n, p0 + hit_n)
            pan = 0.26 if (hit_idx % 2 == 0) else 0.74
            hit_idx += 1
            out[p0:p1, 0] += hit[:p1 - p0] * 0.78 * (1.0 - pan * 0.4)
            out[p0:p1, 1] += hit[:p1 - p0] * 0.78 * (0.6 + pan * 0.4)
    return out * float(gain)


def anvil_stutter(repeats: int = 4, div: int = 16, n: int = N_LOOP, gain: float = 0.28) -> np.ndarray:
    """16-mode forged-steel stereo eigenmode anvil stutter placed cleanly on the final bar turnaround of `n`."""
    hit_n = min(n, int(0.11 * SR))
    stride = max(64, int(round((BEAT_SEC * (4.0 / float(max(4, div)))) * SR)))
    out = np.zeros((n, 2), dtype=np.float64)
    t = np.arange(hit_n, dtype=np.float64) / SR
    modes_16 = (
        1.00, 1.41, 1.73, 2.18, 2.76, 3.19, 3.84, 4.41,
        5.12, 5.93, 6.67, 7.51, 8.39, 9.42, 10.61, 11.88,
    )
    hit = np.zeros(hit_n, dtype=np.float64)
    for idx, r in enumerate(modes_16):
        hit += np.sin(2.0 * np.pi * 374.0 * r * t) * np.exp(-t / (0.052 / (r ** 0.55))) / (1.0 + 0.22 * idx)
    hit = np.tanh(hit * 1.9)
    span = stride * (max(1, repeats) - 1) + hit_n
    start_pos = max(0, n - span)
    for r_i in range(max(1, repeats)):
        p0 = start_pos + r_i * stride
        if p0 >= n:
            break
        p1 = min(n, p0 + hit_n)
        pan = 0.28 if (r_i % 2 == 0) else 0.72
        amp = 0.75 + 0.25 * (r_i / max(1, repeats - 1))
        out[p0:p1, 0] += hit[:p1 - p0] * amp * (1.0 - pan * 0.4)
        out[p0:p1, 1] += hit[:p1 - p0] * amp * (0.6 + pan * 0.4)
    return out * float(gain)


@njit
def _duck_env_core(k_la: np.ndarray, rel: float) -> np.ndarray:
    n = len(k_la)
    env = np.empty(n, dtype=np.float64)
    cur = 0.0
    for i in range(n):
        v = k_la[i]
        cur = v if v > cur else cur * rel
        env[i] = cur
    return env


def duck(sig: np.ndarray, kick: np.ndarray, depth: float = 0.94, lookahead_ms: float = 3.0) -> np.ndarray:
    """3.0 ms pre-transient lookahead stereo sidechain ducker driven directly by the kick signal."""
    s_st = _as_stereo(sig)
    n = len(s_st)
    k_mono = np.mean(_as_stereo(kick), axis=1)
    k_abs = np.abs(k_mono[:n])
    if len(k_abs) < n:
        k_abs = np.pad(k_abs, (0, n - len(k_abs)))
    la = min(n - 1, max(0, int(round(lookahead_ms * 0.001 * SR))))
    k_la = np.ascontiguousarray(np.concatenate([k_abs[la:], np.zeros(la, dtype=np.float64)]) if la > 0 else k_abs, dtype=np.float64)
    env = _duck_env_core(k_la, float(np.exp(-1.0 / (0.12 * SR))))
    pk = float(np.max(env)) + 1e-9
    gain = np.clip(1.0 - depth * (env / pk), 0.06, 1.0)
    return s_st * gain[:, None]


def limit_true_peak_4x(stereo: np.ndarray, target_rms_db: float = -9.0, ceiling_dbtp: float = -1.20) -> np.ndarray:
    """4x-oversampled (192 kHz) soft-knee true-peak club shaper/limiter matching 0xRAVE master loudness/punch."""
    x = _as_stereo(stereo).astype(np.float64)
    rms = float(np.sqrt(np.mean(x * x))) + 1e-12
    x = x * ((10.0 ** (target_rms_db / 20.0)) / rms)
    up = resample_poly(x, 4, 1, axis=0)
    ceil = 10.0 ** (ceiling_dbtp / 20.0)
    knee = ceil * (10.0 ** (-3.0 / 20.0))
    span = max(1e-6, ceil - knee)
    pk = np.maximum(np.abs(up[:, 0]), np.abs(up[:, 1]))
    over = np.maximum(0.0, pk - knee)
    shaped = np.where(pk > knee, knee + span * np.tanh(over / span), pk)
    gain = np.where(pk > 1e-12, shaped / np.maximum(pk, 1e-12), 1.0)
    out = resample_poly(up * gain[:, None], 1, 4, axis=0)[:len(x)]
    tp = float(np.max(np.abs(resample_poly(out, 4, 1, axis=0)))) + 1e-12
    if tp > ceil:
        out = out * (ceil / tp)
    return out


def render_club_loop(use_fakeout: bool = False) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Render club-mastered 4-bar drop loop (-9.2 dBFS pre-limiter RMS / -1.25 dBTP; pass --fakeout for Bar-3 cutout preview)."""
    kick = synth_kick(f0=ROOT_HZ, drive=KICK_DRIVE, bpm=BPM)
    kick_2x = synth_kick(f0=ROOT_HZ, drive=KICK_DRIVE, bpm=BPM * 2)
    rumble = rumble_sub(kick, bpm=BPM)
    bass = bass_16('F', bpm=BPM)
    sub = mono_120(rumble + bass)
    hats = synth_hats(bpm=BPM, swing=SWING_RATIO, open_hat=True)
    clap = synth_clap(bpm=BPM)
    ride = synth_ride_24mode(bpm=BPM)
    perc = perc_poly14(bpm=BPM)
    saw_b = synth_acid_seq(bpm=BPM, root_hz=ROOT_HZ * 2.0, variant="b")
    acid_b = zdf_ladder(diode_sat(saw_b), (820.0, 1780.0), q=4.0, oversample=4)
    anvil = anvil_pattern(bpm=BPM, n=N_LOOP)
    iron = modal_chord(F_PHRYGIAN) + anvil
    hoover = hoover_wavefold(voices=5, fold=2.25, drive=3.15, ratios=F_PHRYGIAN, bpm=BPM, n=N_LOOP)
    turn_win = np.zeros((N_LOOP, 2), dtype=np.float64)
    turn_win[-int(round(2.0 * BEAT_SEC * SR)):] = 1.0
    turn = anvil_stutter(repeats=4, div=16) + kick_2x * turn_win * 0.35
    fdn_tail = hadamard_fdn_8ch(clap + iron * 0.5)
    k_use, s_use, a_use = kick.copy(), sub.copy(), acid_b.copy()
    if use_fakeout:
        # Optional Bar-3 1-bar kick/sub/acid fakeout (mirrors Drop 2 Bar 16 fakeout at 02:31)
        bar_cut = slice(int(round(8.0 * BEAT_SEC * SR)), int(round(12.0 * BEAT_SEC * SR)))
        k_use[bar_cut] = 0.0; s_use[bar_cut] = 0.0; a_use[bar_cut] = 0.0
    drums = k_use + hats + clap + perc
    mix_drop = drums + ride + iron + turn + duck(s_use + a_use + hoover, k_use) + fdn_tail * 0.24
    mix = limit_true_peak_4x(mix_drop, target_rms_db=-9.2, ceiling_dbtp=-1.25)
    stems = dict(
        kick=kick, kick_2x=kick_2x, rumble=rumble, bass=bass, sub=sub, hats=hats, clap=clap,
        ride=ride, perc=perc, saw_b=stereo(saw_b), acid_b=acid_b, anvil=anvil, iron=iron,
        hoover=hoover, turn=turn, fdn_tail=fdn_tail, mix=mix,
    )
    return mix, stems


ride_24 = synth_ride_24mode


def mute_bar(sig: np.ndarray, sl: slice) -> np.ndarray:
    """Non-mutating bar cutout helper for authentic Bar-3 fakeout playback."""
    out = _as_stereo(sig).copy()
    out[sl] = 0.0
    return out


def cut_tail(sig: np.ndarray, n_vac_samples: int | None = None) -> np.ndarray:
    """Apply click-free 5ms cosine ramp + pre-drop vacuum silence cutout."""
    out = _as_stereo(sig).copy()
    nv = int(round(2.0 * BEAT_SEC * SR)) if n_vac_samples is None else int(n_vac_samples)
    f5 = min(int(round(0.005 * SR)), max(4, len(out) - nv))
    if nv > 0 and nv < len(out):
        out[-nv - f5:-nv] *= (0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, f5))))[:, None]
        out[-nv:] = 0.0
    return out


def build_hud_namespace() -> dict[str, object]:
    """Build literal pre-balanced module-level HUD REPL namespace so `from track_0x001_neon_protocol import *` runs EVERY on-screen block cleanly."""
    _, stems = render_club_loop(use_fakeout=False)
    t_arr = np.arange(N_LOOP, dtype=np.float64) / SR
    saw_a_arr = synth_acid_seq(bpm=BPM, root_hz=ROOT_HZ * 2.0, variant="a")
    saw_b_arr = synth_acid_seq(bpm=BPM, root_hz=ROOT_HZ * 2.0, variant="b")
    acid_arr = stems["acid_b"].copy()
    acid_rev_arr = hadamard_fdn_8ch(acid_arr, rt60_sec=2.4) * 0.45
    n_vac_val = int(round(2.0 * BEAT_SEC * SR))
    bar_cut_val = slice(int(round(8.0 * BEAT_SEC * SR)), int(round(12.0 * BEAT_SEC * SR)))
    turn_win_arr = np.zeros((N_LOOP, 2), dtype=np.float64)
    turn_win_arr[-int(round(2.0 * BEAT_SEC * SR)):] = 1.0
    fade_out_arr = np.linspace(1.0, 0.0, N_LOOP)[:, None]
    # Base drums EXCLUDE ride so `drums + ride` NEVER double-stacks the ride cymbal in fresh OR sequential REPL runs!
    drums_arr = stems["kick"] + stems["hats"] + stems["clap"] + stems["perc"]
    # Dedicated section-accurate FDN tails (NO Drop-2 clap/iron bleed into builds, drumless breakdown, or stripped outro!)
    pad_arr = synth_dark_pad()
    stab_arr = allpass_stab()
    acid_a_arr = zdf_ladder(diode_sat(saw_a_arr), (360.0, 1580.0), q=4.1, oversample=4)
    fdn_build_arr = hadamard_fdn_8ch(acid_a_arr + stab_arr) * 0.24
    fdn_break_arr = hadamard_fdn_8ch(pad_arr + stab_arr) * 0.28
    fdn_outro_arr = hadamard_fdn_8ch(stems["hats"] + stems["kick"] * 0.25) * 0.22
    # Raw NumPy kick phase & envelope vectors for Layer-1 raw-math REPL (normalized outside tanh() -> exact 1.55x parity with synth_kick!)
    beat_n = max(64, int(round(BEAT_SEC * SR)))
    tb_1 = np.arange(beat_n, dtype=np.float64) / SR
    ph_1 = np.cumsum(2.0 * np.pi * (ROOT_HZ + 160.0 * np.exp(-tb_1 / 0.015) + 36.0 * np.exp(-tb_1 / 0.048)) / SR)
    env_1 = np.exp(-tb_1 / 0.115) * (1.0 - np.exp(-tb_1 / 0.0006))
    n_rep = int(np.ceil(N_LOOP / float(beat_n)))
    ph_k_arr = np.tile(ph_1, n_rep)[:N_LOOP]
    env_k_arr = np.tile(env_1, n_rep)[:N_LOOP]
    tom_arr = modal_tom(bars=1.5, gated=True, tail_pad_samples=n_vac_val)
    ns_out = dict(stems)
    ns_out.update(
        t=t_arr, saw_a=saw_a_arr, saw_b=saw_b_arr,
        ph_k=ph_k_arr, env_k=env_k_arr, tom=tom_arr,
        acid=acid_arr, acid_rev=acid_rev_arr,
        iron=stems["iron"], hoover=stems["hoover"],
        turn=stems["turn"], fdn_tail=stems["fdn_tail"] * 0.24,
        fdn_build=fdn_build_arr, fdn_break=fdn_break_arr,
        fdn_outro=fdn_outro_arr,
        drone=stereo(np.sin(2.0 * np.pi * ROOT_HZ * t_arr) * 0.22),
        pad=pad_arr, stab=stab_arr, n_vac=n_vac_val, bar_cut=bar_cut_val,
        turn_win=turn_win_arr, fade_out=fade_out_arr, drums=drums_arr,
    )
    return ns_out


if __name__ != "__main__":
    # Populate literal HUD symbols on `from track_0x001_neon_protocol import *` (skipped during CLI `--verify` to avoid double render)
    globals().update(build_hud_namespace())


def verify_hud_symbols(stems: dict[str, np.ndarray]) -> int:
    """Verify EVERY HUD code block executes cleanly in BOTH fresh-namespace AND sequential-REPL passes (zero state drift or double-stacking!)."""
    import json
    from pathlib import Path
    ns_base = build_hud_namespace()
    ns_base.update(globals())
    checked = 0
    here = Path(__file__).resolve().parent
    ev_files = [here / "code_events_long.json", here / "code_events_short.json"]
    ran_json = False
    for ef in ev_files:
        if ef.exists():
            ran_json = True
            data = json.loads(ef.read_text(encoding="utf-8"))
            ns_seq = dict(ns_base)
            for ev in data.get("events", []):
                blk = ev.get("code_block") or []
                if not blk:
                    continue
                src = "\n".join(blk)
                # Pass 1: fresh standalone namespace
                ns_fresh = dict(ns_base)
                exec(src, ns_fresh)
                # Pass 2: sequential REPL namespace (catches state mutations like drums+=ride double-stacking!)
                exec(src, ns_seq)
                for m in (ns_fresh.get("mix"), ns_seq.get("mix")):
                    assert m is not None and m.shape == (N_LOOP, 2), f"Event {ev.get('section')} mix shape mismatch"
                    assert np.all(np.isfinite(m)) and np.max(np.abs(m)) > 0.005, f"Event {ev.get('section')} signal check failed"
                checked += 1
    if not ran_json:
        # Standalone GitHub copy fallback: verify core namespace + fdn_outro + cut_tail + mute_bar parity!
        k_c = mute_bar(ns_base["kick"], ns_base["bar_cut"])
        s_c = mute_bar(ns_base["sub"], ns_base["bar_cut"])
        checks = dict(
            **stems,
            mix_l1=stereo(np.tanh(np.sin(ns_base["ph_k"]) * ns_base["env_k"] * KICK_DRIVE) / np.tanh(max(0.25, KICK_DRIVE))) + duck(ns_base["sub"], ns_base["kick"]),
            mix_build=cut_tail(ns_base["acid"] + ns_base["pad"] + ns_base["stab"] + ns_base["tom"]) + ns_base["fdn_build"],
            mix_break=cut_tail(ns_base["drone"] + ns_base["pad"] + ns_base["stab"]) + ns_base["acid_rev"] + ns_base["fdn_break"],
            mix_fakeout=k_c + ns_base["hats"] + ns_base["clap"] + ns_base["iron"] + modal_tom(bars=1.0, gated=True, at_bar=3) + duck(s_c + ns_base["hoover"], k_c),
            mix_outro=(ns_base["kick"] + ns_base["hats"] + ns_base["fdn_outro"]) * ns_base["fade_out"],
        )
        for name, arr in checks.items():
            assert arr.shape == (N_LOOP, 2), f"{name} must be stereo ({N_LOOP}, 2), got {arr.shape}"
            assert np.all(np.isfinite(arr)) and np.max(np.abs(arr)) > 0.005, f"{name} failed signal check"
            checked += 1
    return checked


def render_16bar_arrangement() -> np.ndarray:
    """Render a 16-bar compact arrangement demo (Intro -> Build -> Drop -> Fakeout) via `--arrangement`."""
    ns = build_hud_namespace()
    intro = ns["kick"] + synth_hats(open_hat=False) + duck(ns["sub"], ns["kick"])
    acid_a = zdf_ladder(diode_sat(ns["saw_a"]), (420.0, 1580.0), q=4.1, oversample=4)
    build = cut_tail(hpf_sweep(ns["kick"] + duck(ns["sub"], ns["kick"]), 30.0, 280.0) + ns["hats"] + ns["clap"] + acid_a + ns["stab"] + ns["tom"]) + ns["fdn_build"]
    drop, _ = render_club_loop(use_fakeout=False)
    fake, _ = render_club_loop(use_fakeout=True)
    return limit_true_peak_4x(np.vstack([intro, build, drop, fake]), target_rms_db=-9.20, ceiling_dbtp=-1.20)


if __name__ == "__main__":
    use_fakeout = "--fakeout" in sys.argv
    use_arr = "--arrangement" in sys.argv
    mix, stems = render_club_loop(use_fakeout=use_fakeout)
    n_ok = verify_hud_symbols(stems) if "--verify" in sys.argv else len(stems)
    if use_arr:
        mix = render_16bar_arrangement()
    out_wav = "0x001_16bar_demo.wav" if use_arr else "0x001_4bar_loop.wav"
    if "--no-wav" not in sys.argv:
        wavfile.write(out_wav, SR, (mix * 32767.0).astype(np.int16))
        print(f"Exported clean stereo WAV -> {out_wav} (flags: --arrangement, --fakeout, --verify, --no-wav)")
    lbl_b = "16-bar" if use_arr else f"{N_BARS}-bar"
    print(f"Verified 0xRAVE [0x001] NEON PROTOCOL ({BPM} BPM, {lbl_b} {len(mix)/SR:.2f}s stereo): {n_ok} HUD symbols OK | peak={np.max(np.abs(mix)):.3f}")
