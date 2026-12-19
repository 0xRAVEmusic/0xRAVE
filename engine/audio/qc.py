from pathlib import Path
from typing import Any, Dict, List
import numpy as np
import soundfile as sf
import pyloudnorm as pyln
from .dsp.filters import butter_filter
from .mastering import measure_true_peak_dbtp


def _band_corr(data: np.ndarray, cutoff, btype: str, sr: int) -> float:
    b = butter_filter(data, cutoff, btype=btype, order=3, sr=sr)
    l_s, r_s = b[:, 0], b[:, 1]
    denom = float(np.sqrt(np.sum(l_s ** 2) * np.sum(r_s ** 2)) + 1e-12)
    return float(np.sum(l_s * r_s) / denom)


def _short_term_lufs_stats(data: np.ndarray, sr: int) -> tuple[float, float]:
    """Compute 3-second Short-Term max LUFS and EBU R128 approximate LRA (95th - 10th pct)."""
    meter = pyln.Meter(sr)
    win = int(3.0 * sr)
    hop = int(0.5 * sr)
    if len(data) <= win:
        val = float(meter.integrated_loudness(data))
        return (val if np.isfinite(val) else -14.0), 0.0
    vals = []
    for s in range(0, len(data) - win + 1, hop):
        v = float(meter.integrated_loudness(data[s:s + win]))
        if np.isfinite(v) and v > -60.0:
            vals.append(v)
    if not vals:
        return -14.0, 0.0
    arr = np.array(vals, dtype=np.float64)
    active = arr[arr > (float(np.max(arr)) - 20.0)]
    lra = float(np.percentile(active, 95) - np.percentile(active, 10)) if len(active) >= 4 else 0.0
    return float(np.max(arr)), lra


def run_audio_qc(
    wav_path: Path | str,
    strict: bool = True,
    target_lufs: float | None = None,
    expected_sr: int = 48000,
) -> Dict[str, Any]:
    """
    0xRAVE v5.5 Zero-Loophole Commercial Automated Audio QC Gate:
      - Finite values (no NaN / Inf), expected_sr stereo
      - Integrated LUFS in [-12.0, -7.5] AND |LUFS - target_lufs| <= 0.45 LU (HARD FAIL!)
      - 4x Oversampled True Peak <= -1.00 dBTP (HARD FAIL!)
      - Sub-bass (< 120 Hz) stereo correlation >= 0.94 (HARD FAIL!)
      - Midrange (120-2000 Hz) correlation >= 0.35 & High (>2000 Hz) >= 0.15 (HARD FAIL!)
      - Mono-sum power loss <= 2.2 dB & L/R balance <= 0.6 dB (HARD FAIL!)
      - DC Offset < 0.002, zero unintended AC silence > 2.0s, zero consecutive clipped samples
    """
    wav_path = Path(wav_path)
    data, sr = sf.read(str(wav_path), always_2d=True)
    data = data.astype(np.float64)

    failures: List[str] = []
    warnings: List[str] = []

    duration = len(data) / float(sr)
    if sr != expected_sr:
        failures.append(f"Sample rate is {sr} Hz (required: {expected_sr} Hz)")
    if data.shape[1] != 2:
        failures.append(f"Channel count is {data.shape[1]} (required: 2 stereo)")

    if not np.all(np.isfinite(data)):
        failures.append("Signal contains NaN or Inf values")
        return {"passed": False, "failures": failures, "warnings": warnings}

    # 1. DC Offset
    dc_offset = float(np.max(np.abs(np.mean(data, axis=0))))
    if dc_offset > 0.002:
        failures.append(f"DC offset too high: {dc_offset:.5f} (> 0.002)")

    # 2. Integrated LUFS, Target Accuracy & Short-Term Stats
    meter = pyln.Meter(sr)
    lufs = float(meter.integrated_loudness(data))
    st_max_lufs, lra_lu = _short_term_lufs_stats(data, sr)
    if not (-12.0 <= lufs <= -7.5):
        failures.append(f"Integrated LUFS {lufs:.2f} outside [-12.0, -7.5]")
    if target_lufs is not None and abs(lufs - target_lufs) > 0.45:
        failures.append(
            f"Integrated LUFS {lufs:.2f} drifted from target {target_lufs:.2f} by {abs(lufs - target_lufs):.2f} LU (> 0.45 LU)"
        )

    # 3. 4x Oversampled True Peak (strict <= -1.00 dBTP!)
    true_peak_dbtp = measure_true_peak_dbtp(data, sr=sr)
    if true_peak_dbtp > -1.00:
        failures.append(f"True Peak {true_peak_dbtp:.2f} dBTP exceeds -1.00 dBTP limit")

    # Clipped sample check
    clipped_samples = int(np.sum(np.abs(data) >= 0.999))
    if clipped_samples > 0:
        failures.append(f"Hard-clipped samples detected: {clipped_samples}")

    # 4. Multi-Band Stereo Correlation, Mono-Sum Loss & L/R Balance
    sub = butter_filter(data, 120.0, "low", order=4, sr=sr)
    l_sub, r_sub = sub[:, 0], sub[:, 1]
    sub_corr = float(np.sum(l_sub * r_sub) / (np.sqrt(np.sum(l_sub ** 2) * np.sum(r_sub ** 2)) + 1e-12))
    mid_e = float(np.sqrt(np.mean(((l_sub + r_sub) * 0.5) ** 2)) + 1e-12)
    side_e = float(np.sqrt(np.mean(((l_sub - r_sub) * 0.5) ** 2)))
    sub_side_ratio = side_e / mid_e
    if sub_corr < 0.94:
        failures.append(f"Sub-bass correlation (<120Hz) too low: {sub_corr:.3f} (< 0.94)")

    mid_corr = _band_corr(data, [120.0, 2000.0], "band", sr)
    hi_corr = _band_corr(data, 2000.0, "high", sr)
    if mid_corr < 0.35:
        failures.append(f"Midrange correlation (120-2000Hz) too low: {mid_corr:.3f} (< 0.35)")
    if hi_corr < 0.15:
        failures.append(f"High-band correlation (>2000Hz) too low: {hi_corr:.3f} (< 0.15)")

    stereo_pwr = float(np.mean(0.5 * (data[:, 0] ** 2 + data[:, 1] ** 2)) + 1e-12)
    mono_sig = 0.5 * (data[:, 0] + data[:, 1])
    mono_pwr = float(np.mean(mono_sig ** 2) + 1e-12)
    mono_loss_db = float(10.0 * np.log10(stereo_pwr / mono_pwr))
    if mono_loss_db > 2.2:
        failures.append(f"Mono-sum power loss too high: {mono_loss_db:.2f} dB (> 2.2 dB)")

    l_rms = float(np.sqrt(np.mean(data[:, 0] ** 2)) + 1e-12)
    r_rms = float(np.sqrt(np.mean(data[:, 1] ** 2)) + 1e-12)
    lr_balance_db = float(abs(20.0 * np.log10(l_rms / r_rms)))
    if lr_balance_db > 0.6:
        failures.append(f"L/R channel imbalance too high: {lr_balance_db:.2f} dB (> 0.6 dB)")

    # High-frequency (>4 kHz) L/R balance check so mono sub never masks right/left hi-hat skew!
    hf_4k = butter_filter(data, 4000.0, "high", order=4, sr=sr)
    hf_l = float(np.sqrt(np.mean(hf_4k[:, 0] ** 2)) + 1e-12)
    hf_r = float(np.sqrt(np.mean(hf_4k[:, 1] ** 2)) + 1e-12)
    hf_lr_balance_db = float(abs(20.0 * np.log10(hf_l / hf_r)))
    if hf_lr_balance_db > 0.55:
        failures.append(f"High-frequency (>4kHz) L/R skew too high: {hf_lr_balance_db:.2f} dB (> 0.55 dB)")

    # Crest factor
    rms_all = float(np.sqrt(np.mean(data ** 2)) + 1e-12)
    pk_all = float(np.max(np.abs(data)) + 1e-12)
    crest_factor_db = float(20.0 * np.log10(pk_all / rms_all))

    # 5. AC silence check (DC-removed!)
    ac_data = data - np.mean(data, axis=0, keepdims=True)
    trim_start = min(len(ac_data), int(0.8 * sr))
    trim_end = max(trim_start, len(ac_data) - int(0.8 * sr))
    body = ac_data[trim_start:trim_end]
    win = int(0.1 * sr)
    max_silent_sec = 0.0
    if len(body) > win:
        n_win = len(body) // win
        rms_blocks = np.sqrt(np.mean(body[:n_win * win].reshape(n_win, win, 2) ** 2, axis=(1, 2)))
        silent_mask = rms_blocks < 3e-4
        curr = 0
        for s in silent_mask:
            curr = curr + 1 if s else 0
            max_silent_sec = max(max_silent_sec, curr * 0.1)
    if max_silent_sec > 2.0:
        failures.append(f"Unintended AC silence detected: {max_silent_sec:.2f}s (> 2.0s)")

    # 6. Spectral balance ratio (Parseval integrated RMS energy!)
    fft_pwr = np.abs(np.fft.rfft(mono_sig)) ** 2
    freqs = np.fft.rfftfreq(len(mono_sig), 1.0 / sr)
    high_e = float(np.sqrt(np.sum(fft_pwr[(freqs >= 4000) & (freqs <= 12000)])) + 1e-12)
    mid_spec = float(np.sqrt(np.sum(fft_pwr[(freqs >= 300) & (freqs <= 2500)])) + 1e-12)
    high_mid_ratio = high_e / mid_spec

    passed = len(failures) == 0 if strict else True
    return {
        "passed": passed,
        "file": str(wav_path),
        "sample_rate": sr,
        "duration_sec": round(duration, 2),
        "lufs": round(lufs, 2),
        "short_term_max_lufs": round(st_max_lufs, 2),
        "lra_lu": round(lra_lu, 2),
        "true_peak_dbtp": round(true_peak_dbtp, 2),
        "clipped_samples": clipped_samples,
        "crest_factor_db": round(crest_factor_db, 2),
        "sub_corr": round(sub_corr, 4),
        "sub_side_ratio": round(sub_side_ratio, 4),
        "mid_corr": round(mid_corr, 4),
        "hi_corr": round(hi_corr, 4),
        "mono_loss_db": round(mono_loss_db, 2),
        "lr_balance_db": round(lr_balance_db, 3),
        "hf_lr_balance_db": round(hf_lr_balance_db, 3),
        "dc_offset": round(dc_offset, 6),
        "max_silent_sec": round(max_silent_sec, 2),
        "high_mid_ratio": round(high_mid_ratio, 3),
        "failures": failures,
        "warnings": warnings,
    }
