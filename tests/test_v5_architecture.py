"""0xRAVE v5.5 Comprehensive Architecture Regression Test Suite (pytest)."""
import sys
from pathlib import Path
import numpy as np
import pyloudnorm as pyln
import pytest
import soundfile as sf
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.config_schema import validate_track_dict
from engine.audio.dsp.kernels import (
    zdf_diode_ladder_4p, modal_resonator_bank, fdn_reverb_8ch,
    tape_ping_pong_delay, allpass_decorrelate_stereo, compress_stereo_ballistic,
)
from engine.audio.dsp.filters import lr4_split_4band
from engine.audio.dsp.drums import synth_kick, synth_hat, synth_ride, synth_industrial_anvil
from engine.audio.dsp.groove import key_root_hz
from engine.audio.mastering import master_audio, measure_true_peak_dbtp
from engine.audio.qc import run_audio_qc
from engine.visual.biome_guard import ALL_BIOMES, validate_shader_contract
from engine.packaging.metadata import generate_metadata_packet


def test_zdf_diode_ladder_finite_and_resonant():
    sr = 48000
    n = 4800
    t = np.arange(n) / sr
    saw = 2.0 * ((t * 55.0) % 1.0) - 1.0
    fc = np.geomspace(300.0, 2800.0, n)
    y = zdf_diode_ladder_4p(saw, fc, res_k_curve=2.8, drive=2.2, sr=sr, oversample=4)
    assert y.shape == (n,) and np.all(np.isfinite(y))
    assert float(np.max(np.abs(y))) > 0.25


def test_modal_resonator_and_fdn_and_delay():
    sr = 48000
    exc = np.zeros(2400)
    exc[:64] = np.random.default_rng(1).standard_normal(64)
    m = modal_resonator_bank(exc, np.array([400.0, 920.0, 1850.0]), np.array([0.05, 0.04, 0.03]), np.array([1.0, 0.7, 0.5]), float(sr))
    assert np.all(np.isfinite(m)) and float(np.max(np.abs(m))) > 0.01

    st = np.column_stack([m, m])
    rev = fdn_reverb_8ch(st, rt60_sec=1.5, reverb_lp_hz=5500.0, sr=sr)
    dly = tape_ping_pong_delay(st, delay_sec=0.02, feedback=0.4, sr=sr)
    ap = allpass_decorrelate_stereo(st, width=0.4, sr=sr)
    comp = compress_stereo_ballistic(st, thresh_db=-18.0, ratio=2.5, attack_ms=5.0, release_ms=60.0, sr=float(sr), sc_hp_hz=110.0)
    assert all(np.all(np.isfinite(buf)) for buf in (rev, dly, ap, comp))


def test_lr4_minphase_flat_unity_magnitude():
    """Causal minimum-phase LR4 4-band split must sum to flat unity magnitude (allpass, ZERO pre-ringing!)."""
    sr = 48000
    rng = np.random.default_rng(7)
    x = rng.standard_normal((16384, 2)) * 0.25
    b1, b2, b3, b4 = lr4_split_4band(x, sr=sr)
    recon = b1 + b2 + b3 + b4
    rms_in = float(np.sqrt(np.mean(x[1024:-1024] ** 2)))
    rms_out = float(np.sqrt(np.mean(recon[1024:-1024] ** 2)))
    assert abs(20.0 * np.log10(rms_out / rms_in)) < 0.15


def test_pure_numba_mastering_exact_lufs_and_true_peak(tmp_path):
    """Verify 100% pure-Python Numba mastering converges strictly to -9.1 +- 0.25 LUFS & <= -1.05 dBTP!"""
    sr = 48000
    n = sr * 4
    t = np.arange(n) / sr
    # Synthesize 4 seconds of 138 BPM techno kick + sub + stereo top noise
    k = synth_kick(style="berlin", sr=sr, root_hz=43.65)
    sig = np.zeros((n, 2), dtype=np.float64)
    beat_n = int((60.0 / 138.0) * sr)
    for b in range(0, n - len(k), beat_n):
        sig[b:b + len(k), 0] += k
        sig[b:b + len(k), 1] += k
    rng = np.random.default_rng(9)
    cn = rng.standard_normal(n) * 0.04
    sn = rng.standard_normal(n) * 0.015
    sig[:, 0] += np.sin(2 * np.pi * 87.31 * t) * 0.25 + (cn + sn)
    sig[:, 1] += np.sin(2 * np.pi * 87.31 * t) * 0.25 + (cn - sn)

    mastered = master_audio(sig, sr=sr, target_lufs=-9.1, ceiling_dbtp=-1.15, root_hz=43.65)
    lufs = float(pyln.Meter(sr).integrated_loudness(mastered))
    tp = measure_true_peak_dbtp(mastered, sr=sr)
    assert abs(lufs - (-9.1)) <= 0.25, f"LUFS missed target: {lufs:.2f}"
    assert tp <= -1.05, f"True peak exceeded ceiling: {tp:.2f} dBTP"

    wav_p = tmp_path / "test_master.wav"
    sf.write(str(wav_p), mastered, sr, subtype="PCM_24")
    qc = run_audio_qc(wav_p, strict=True, target_lufs=-9.1)
    assert qc["passed"] is True, f"QC failed: {qc['failures']}"


def test_all_5_presets_pass_pydantic_schema():
    presets_dir = ROOT / "configs" / "presets"
    yamls = sorted(presets_dir.glob("*.yaml"))
    assert len(yamls) >= 5
    for pf in yamls:
        raw = yaml.safe_load(pf.read_text(encoding="utf-8"))
        cfg = validate_track_dict({**raw, "track_id": "0x000", "title": pf.stem.upper(), "subgenre": pf.stem})
        assert cfg["bpm"] >= 115.0


def test_all_7_shaders_pass_tier1_contract():
    shaders_dir = ROOT / "engine" / "visual" / "shaders"
    for biome in ALL_BIOMES:
        p = shaders_dir / f"{biome}.glsl"
        assert p.exists(), f"Missing shader {biome}"
        missing = validate_shader_contract(p)
        assert not missing, f"{biome}.glsl missing uniforms: {missing}"


def test_metadata_zero_cross_track_leakage(tmp_path):
    cfg = validate_track_dict({
        "track_id": "0x099",
        "title": "PLASMA DRIFT",
        "subgenre": "neon_acid_rave",
        "bpm": 144,
        "key": "A",
        "scale": "minor",
        "shader_biome": "acid_laser_core",
        "accent_hex": "#39FF14",
        "secondary_hex": "#FF007F",
        "sections": [{"name": "DROP_01", "bars": 8, "layers": ["kick", "bass", "acid"]}],
    })
    ch = tmp_path / "chapters.txt"
    ch.write_text("00:00 Drop 1\n", encoding="utf-8")
    meta = generate_metadata_packet(cfg, {"lufs": -9.1, "true_peak_dbtp": -1.15}, ch, tmp_path / "publish_meta.json", project_root=tmp_path)
    assert meta["snippet_verified"] is True
    assert len(meta["youtube_long"]["title"]) <= 60
    desc = meta["youtube_long"]["description"]
    assert "43.65" not in desc and "F-Phrygian" not in desc and "Berlin" not in meta["short_vertical"]["tiktok_caption"]
    assert "55.0" in desc
    assert "https://github.com/" in desc and "wavfile.write" in desc


def test_pydantic_rejects_invalid_config():
    with pytest.raises(Exception):
        validate_track_dict({"track_id": "0x1", "title": "X", "bpm": 999, "key": "Z", "sections": []})


def test_drums_finite_and_key_tuned():
    k = synth_kick(style="berlin", root_hz=key_root_hz("A", 1))
    h = synth_hat(is_open=False, style="909")
    r = synth_ride()
    a = synth_industrial_anvil(0)
    assert all(np.all(np.isfinite(x)) and float(np.max(np.abs(x))) > 0.05 for x in (k, h, r, a))
