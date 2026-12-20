import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
import soundfile as sf
import yaml

from ..audio.dsp.filters import butter_filter
from ..audio.qc import run_audio_qc
from ..catalog import CatalogDB


def _sha256_file(p: Path) -> str:
    if not p.exists():
        return ""
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_frame(video_path: Path, timestamp_sec: float, out_png: Path) -> bool:
    if not video_path.exists():
        return False
    out_png.parent.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-ss", f"{max(0.0, timestamp_sec):.2f}",
            "-i", str(video_path),
            "-vframes", "1",
            str(out_png),
        ],
        capture_output=True,
    )
    return res.returncode == 0 and out_png.exists()


def _analyze_audio_deep(wav_path: Path, sections: List[Dict[str, Any]], target_lufs: float | None = None) -> Dict[str, Any]:
    """Objective psychoacoustic & Parseval-accurate mix-engineering profile for blind critics."""
    data, sr = sf.read(str(wav_path), always_2d=True)
    data = data.astype(np.float64)
    mono = np.mean(data, axis=1)

    # 6-band Parseval integrated band RMS energy profile (dB relative to mid 400-2000Hz!)
    n = len(mono)
    mag_sq = np.abs(np.fft.rfft(mono)) ** 2
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    bands_def = {
        "sub_20_60": (20, 60),
        "bass_60_140": (60, 140),
        "low_mid_140_400": (140, 400),
        "mid_400_2000": (400, 2000),
        "high_mid_2000_6000": (2000, 6000),
        "air_6000_16000": (6000, 16000),
    }
    raw_band_e = {}
    for name, (lo, hi) in bands_def.items():
        m = (freqs >= lo) & (freqs < hi)
        raw_band_e[name] = float(np.sqrt(np.sum(mag_sq[m])) + 1e-12) if np.any(m) else 1e-12

    ref = raw_band_e["mid_400_2000"]
    spectral_rel_db = {k: round(float(20.0 * np.log10(v / ref)), 2) for k, v in raw_band_e.items()}

    rms_all = float(np.sqrt(np.mean(mono ** 2)) + 1e-12)
    peak_all = float(np.max(np.abs(mono)) + 1e-12)
    crest_db = round(float(20.0 * np.log10(peak_all / rms_all)), 2)

    hi_st = butter_filter(data, 300.0, "high", order=3, sr=sr)
    hi_mid = (hi_st[:, 0] + hi_st[:, 1]) * 0.5
    hi_side = (hi_st[:, 0] - hi_st[:, 1]) * 0.5
    stereo_width_hi = round(float(np.sqrt(np.mean(hi_side ** 2)) / (np.sqrt(np.mean(hi_mid ** 2)) + 1e-12)), 3)

    sec_stats = []
    drop_rms_vals = []
    break_rms_vals = []
    for s in sections:
        s0 = max(0, int(s["start_sec"] * sr))
        s1 = min(n, int(s["end_sec"] * sr))
        if s1 > s0:
            seg = mono[s0:s1]
            s_rms = round(float(20.0 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-12)), 2)
            seg_hi = hi_st[s0:s1]
            sm_w = round(
                float(np.sqrt(np.mean(((seg_hi[:, 0] - seg_hi[:, 1]) * 0.5) ** 2)) / (np.sqrt(np.mean(((seg_hi[:, 0] + seg_hi[:, 1]) * 0.5) ** 2)) + 1e-12)),
                3,
            )
            sec_stats.append({
                "name": s["name"],
                "start_sec": s["start_sec"],
                "end_sec": s["end_sec"],
                "rms_dbfs": s_rms,
                "stereo_width_hi": sm_w,
                "layers": s.get("layers", []),
            })
            lname = s["name"].lower()
            if "drop" in lname:
                drop_rms_vals.append(s_rms)
            elif "break" in lname or "void" in lname or "drift" in lname or "gravity" in lname:
                break_rms_vals.append(s_rms)

    drop_vs_break_db = None
    if drop_rms_vals and break_rms_vals:
        drop_vs_break_db = round(float(max(drop_rms_vals) - min(break_rms_vals)), 2)

    qc = run_audio_qc(wav_path, strict=True, target_lufs=target_lufs)
    return {
        "qc_summary": qc,
        "peak_to_rms_db": crest_db,
        "stereo_width_above_300hz": stereo_width_hi,
        "spectral_balance_rel_mid_db": spectral_rel_db,
        "drop_vs_breakdown_contrast_db": drop_vs_break_db,
        "section_energy_curve": sec_stats,
    }


def prepare_jury_packet(render_dir: Path, db_path: Path | None = None, revision_round: int = 1) -> Dict[str, Any]:
    """
    Build a self-contained, bias-free blind evidence packet inside <render_dir>/jury_packet/.
    """
    render_dir = Path(render_dir)
    packet_dir = render_dir / "jury_packet"
    frames_dir = packet_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    long_wav = render_dir / "long_master_48k24b.wav"
    long_44k = render_dir / "long_master_44k16b.wav"
    long_mp3 = render_dir / "long_master_320k.mp3"
    short_wav = render_dir / "short_hook_48k24b.wav"
    long_mp4 = render_dir / "long_16x9_1080p60.mp4"
    short_mp4 = render_dir / "short_9x16_1080p60.mp4"
    code_long_path = render_dir / "code_events_long.json"
    code_short_path = render_dir / "code_events_short.json"
    resolved_yaml = render_dir / "track_resolved.yaml"
    meta_path = render_dir / "publish_meta.json"
    chapters_path = render_dir / "chapters.txt"
    thumb_a = render_dir / "thumb_A.png"
    thumb_b = render_dir / "thumb_B.png"

    target_lufs = None
    if resolved_yaml.exists():
        try:
            target_lufs = float(yaml.safe_load(resolved_yaml.read_text(encoding="utf-8")).get("target_lufs", -9.1))
        except Exception:
            pass

    long_code_meta = json.loads(code_long_path.read_text(encoding="utf-8")) if code_long_path.exists() else {}
    long_sections = long_code_meta.get("sections", [])
    long_events = long_code_meta.get("events", [])
    short_sections = json.loads(code_short_path.read_text(encoding="utf-8")).get("sections", []) if code_short_path.exists() else []

    # 1. Clean stale frames from previous revisions before extracting fresh section keyframes
    for old_fp in frames_dir.glob("*.png"):
        old_fp.unlink(missing_ok=True)
    long_frames: List[str] = []
    if long_mp4.exists() and long_sections:
        for idx, sec in enumerate(long_sections):
            s0 = float(sec["start_sec"])
            s1 = float(sec["end_sec"])
            if sec.get("kick_fakeout_bar") is not None or sec.get("fakeout_bar") is not None:
                mid_t = s0 + (s1 - s0) * 0.65
            elif sec.get("cutout_bar") is not None:
                # Sample full active Drop 1 slam (not dead on the Bar-8 cutout downbeat!)
                mid_t = s0 + (s1 - s0) * 0.36
            else:
                mid_t = (s0 + s1) * 0.5
            fp = frames_dir / f"long_{idx + 1:02d}_{sec['name'].lower()}.png"
            if _extract_frame(long_mp4, mid_t, fp):
                long_frames.append(str(fp))

    # 2. Extract 3 critical frames from Short MP4 synced to REAL sections (Hook, Build, Drop!)
    short_frames: List[str] = []
    if short_mp4.exists():
        s_dur = float(short_sections[-1]["end_sec"]) if short_sections else 20.87
        t_hook = min(0.95, float(short_sections[0]["end_sec"]) * 0.55) if short_sections else 0.90
        t_build = s_dur * 0.25
        for ss in short_sections:
            if "build" in ss["name"].lower() or "surge" in ss["name"].lower():
                t_build = (float(ss["start_sec"]) + float(ss["end_sec"])) * 0.45
                break
        t_drop = s_dur * 0.65
        has_clx = False
        t_clx = s_dur * 0.82
        for ss in short_sections:
            if "drop" in ss["name"].lower() or "peak" in ss["name"].lower():
                if ss.get("kick_switch_after") is not None:
                    has_clx = True
                    t_drop = float(ss["start_sec"]) + (float(ss["end_sec"]) - float(ss["start_sec"])) * 0.28
                    t_clx = float(ss["start_sec"]) + (float(ss["end_sec"]) - float(ss["start_sec"])) * 0.72
                else:
                    t_drop = (float(ss["start_sec"]) + float(ss["end_sec"])) * 0.45
        short_picks = [("01_hook", t_hook), ("02_build", t_build), ("03_drop", t_drop)]
        if has_clx:
            short_picks.append(("04_climax", t_clx))
        for label, ts in short_picks:
            fp = frames_dir / f"short_{label}.png"
            if _extract_frame(short_mp4, ts, fp):
                short_frames.append(str(fp))

    # 3. Deep objective DSP & mix analysis (pass real target_lufs!)
    long_analysis = _analyze_audio_deep(long_wav, long_sections, target_lufs=target_lufs) if long_wav.exists() else {}
    if long_mp3.exists() and long_analysis:
        from ..audio.mastering import measure_true_peak_dbtp
        mp3_data, mp3_sr = sf.read(str(long_mp3), always_2d=True)
        long_analysis["distributed_mp3_true_peak_dbtp"] = round(measure_true_peak_dbtp(mp3_data, mp3_sr), 2)
    short_analysis = _analyze_audio_deep(short_wav, short_sections, target_lufs=target_lufs) if short_wav.exists() else {}

    analysis_path = packet_dir / "audio_analysis.json"
    analysis_path.write_text(
        json.dumps({"long": long_analysis, "short": short_analysis}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # 4. Recent OTHER catalog tracks (exclude current track_id -> ZERO blinding leak!)
    current_tid = None
    if meta_path.exists():
        try:
            current_tid = json.loads(meta_path.read_text(encoding="utf-8")).get("track_id")
        except Exception:
            pass
    recent_tracks: List[Dict[str, Any]] = []
    if db_path and Path(db_path).exists():
        import yaml
        db = CatalogDB(Path(db_path))
        others = [r for r in db.list_tracks() if r["track_id"] != current_tid]
        tracks_cfg_dir = Path(db_path).parent / "configs" / "tracks"
        for r in others[-5:]:
            # Load genuine track YAML/resolved metadata so catalog_history NEVER fabricates cross-track collisions!
            t_accent = None
            t_secondary = None
            t_hook = None
            t_cam = r["shader_biome"]
            t_title_pat = f"{r['subgenre']}_{int(round(float(r['bpm'])))}bpm"
            r_dir_str = r.get("render_dir") or r.get("output_dir") or ""
            t_meta_p = Path(r_dir_str) / "publish_meta.json" if r_dir_str else None
            t_res_p = Path(r_dir_str) / "track_resolved.yaml" if r_dir_str else None
            cand_yamls = ([t_res_p] if t_res_p else []) + (list(tracks_cfg_dir.glob(f"{r['track_id']}*.yaml")) if tracks_cfg_dir.exists() else [])
            for yp in cand_yamls:
                if yp and yp.exists():
                    try:
                        ydata = yaml.safe_load(yp.read_text(encoding="utf-8")) or {}
                        t_accent = ydata.get("accent_hex") or t_accent
                        t_secondary = ydata.get("secondary_hex") or t_secondary
                        t_hook = ydata.get("short_hook_title") or t_hook
                        t_cam = ydata.get("camera_archetype") or t_cam
                        break
                    except Exception:
                        pass
            if t_meta_p and t_meta_p.exists():
                try:
                    mdata = json.loads(t_meta_p.read_text(encoding="utf-8"))
                    t_title_pat = mdata.get("youtube_long", {}).get("title") or t_title_pat
                    t_hook = mdata.get("short_vertical", {}).get("hook_overlay") or t_hook
                    if mdata.get("primary_palette"):
                        t_accent = mdata["primary_palette"]
                    if mdata.get("camera_archetype"):
                        t_cam = mdata["camera_archetype"]
                except Exception:
                    pass
            pal_str = t_accent if (t_accent and "/" in str(t_accent)) else (f"{t_accent} / {t_secondary}" if (t_accent and t_secondary) else (t_accent or "#FF3E20"))
            recent_tracks.append({
                "track_id": r["track_id"],
                "title": r["title"],
                "subgenre": r["subgenre"],
                "bpm": r["bpm"],
                "musical_key": r["musical_key"],
                "scale": r["scale"],
                "shader_biome": r["shader_biome"],
                "lufs": r["lufs"],
                "title_pattern": t_title_pat,
                "short_hook_overlay": t_hook or f"{r['title']} // {r['subgenre']}",
                "primary_palette": pal_str,
                "camera_archetype": t_cam,
            })
    history_path = packet_dir / "catalog_history.json"
    history_path.write_text(json.dumps(recent_tracks, indent=2, ensure_ascii=False), encoding="utf-8")

    snippet_py = render_dir / "synth_snippet.py"

    # 5. Full Cryptographic SHA-256 artifact manifest across ALL deliverables!
    sha256_digests = {
        "long_master_48k24b.wav": _sha256_file(long_wav),
        "long_master_44k16b.wav": _sha256_file(long_44k),
        "long_master_320k.mp3": _sha256_file(long_mp3),
        "short_hook_48k24b.wav": _sha256_file(short_wav),
        "long_16x9_1080p60.mp4": _sha256_file(long_mp4),
        "short_9x16_1080p60.mp4": _sha256_file(short_mp4),
        "synth_snippet.py": _sha256_file(snippet_py),
        "code_events_long.json": _sha256_file(code_long_path),
        "track_resolved.yaml": _sha256_file(resolved_yaml),
        "thumb_A.png": _sha256_file(thumb_a),
        "thumb_B.png": _sha256_file(thumb_b),
        "publish_meta.json": _sha256_file(meta_path),
    }

    manifest = {
        "revision_round": revision_round,
        "render_dir": str(render_dir),
        "sha256_digests": sha256_digests,
        "artifacts": {
            "long_audio_mp3": str(long_mp3) if long_mp3.exists() else str(long_wav),
            "long_audio_wav": str(long_wav) if long_wav.exists() else "",
            "short_audio_wav": str(short_wav) if short_wav.exists() else "",
            "audio_analysis_json": str(analysis_path),
            "code_events_long_json": str(code_long_path) if code_long_path.exists() else "",
            "code_events_short_json": str(code_short_path) if code_short_path.exists() else "",
            "synth_snippet_py": str(snippet_py) if snippet_py.exists() else "",
            "publish_meta_json": str(meta_path) if meta_path.exists() else "",
            "chapters_txt": str(chapters_path) if chapters_path.exists() else "",
            "catalog_history_json": str(history_path),
            "thumb_a_png": str(thumb_a) if thumb_a.exists() else "",
            "thumb_b_png": str(thumb_b) if thumb_b.exists() else "",
            "long_frames": long_frames,
            "short_frames": short_frames,
        },
    }
    manifest_path = packet_dir / "jury_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest
