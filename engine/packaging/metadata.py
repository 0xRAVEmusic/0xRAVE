"""
0xRAVE v5.6 High-Conversion, Anti-Template Multi-Platform Metadata & Verified Code Publisher:
  - YouTube Long title includes BOTH 'Python' search keyword AND unique track identity (`TITLE [0xID]`)
  - YouTube Shorts title includes 'Techno' outside hashtags (<= 55 chars!)
  - GitHub proof URL right on Line 2 of description + runnable WAV-exporting inline excerpt!
  - Mobile-fold-safe TikTok (<= 82 chars pre-hashtags) & Reels line 1 (<= 49 chars) with ZERO phrasing duplication!
  - Exact `01:30 fakeout -> 01:32 climax` timestamp precision + 14 focused high-intent YouTube tags!
"""
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple
from ..audio.code_gen import build_verifiable_snippet, KICK_STYLE_DRIVE
from ..audio.dsp.groove import key_root_hz, diatonic_scale_ratios


SUBGENRE_META = {
    "berlin_dark": {
        "label": "Berlin Techno",
        "full_label": "Berlin Dark Techno",
        "club_vibe": "dark Berlin club",
        "tiktok_vibe": "3AM Berlin warehouse",
        "tags": ["#python", "#techno", "#berlintechno", "#algorave", "#darktechno"],
        "reels_tags": ["#python", "#techno", "#musicproducer", "#berlintechno", "#creativecoding"],
        "extra_yt_tags": ["berlin techno", "dark techno", "industrial techno"],
    },
    "neon_acid_rave": {
        "label": "Acid Rave",
        "full_label": "Neon Acid Rave",
        "club_vibe": "peak-hour acid rave",
        "tiktok_vibe": "3AM rave",
        "tags": ["#python", "#acidtechno", "#rave", "#algorave", "#musicproducer"],
        "reels_tags": ["#creativecoding", "#tb303", "#acidrave", "#pythoncode", "#electronicmusic"],
        "extra_yt_tags": ["acid techno", "tb 303", "acid rave", "303 bassline"],
    },
    "industrial_hard": {
        "label": "Hard Techno",
        "full_label": "Industrial Hard Techno",
        "club_vibe": "heavy-iron gym & industrial warehouse",
        "tiktok_vibe": "PR gym session",
        "tags": ["#python", "#hardtechno", "#creativecoding", "#dsp", "#algorave"],
        "reels_tags": ["#creativecoding", "#hardtechno", "#pythoncode", "#sounddesign", "#algorave"],
        "extra_yt_tags": ["hard techno", "industrial techno", "python synth", "zdf ladder filter", "numpy audio", "procedural glsl"],
    },
    "raw_gym_hardstyle": {
        "label": "Raw Hardstyle",
        "full_label": "Raw Hardstyle / Hard Techno",
        "club_vibe": "warehouse rave & peak-intensity PR training",
        "tiktok_vibe": "3AM warehouse rave",
        "tags": ["#python", "#hardstyle", "#hardtechno", "#creativecoding", "#algorave"],
        "reels_tags": ["#creativecoding", "#hardstyle", "#hardtechno", "#pythoncode", "#algorave"],
        "extra_yt_tags": ["hardstyle", "raw hardstyle", "hard techno", "rawstyle", "reverse bass", "python dsp", "no ai music", "0xRAVE"],
    },
    "schranz": {
        "label": "Schranz Techno",
        "full_label": "Schranz Hard Techno",
        "club_vibe": "relentless 156 BPM underground bunker",
        "tiktok_vibe": "underground bunker rave",
        "tags": ["#python", "#hardtechno", "#schranz", "#creativecoding", "#dsp"],
        "reels_tags": ["#creativecoding", "#hardtechno", "#schranz", "#pythoncode", "#algorave"],
        "extra_yt_tags": ["schranz", "hard techno", "python dsp", "no ai music", "0xRAVE"],
    },
    "neurofunk_dnb": {
        "label": "Neurofunk DnB",
        "full_label": "Neurofunk Drum & Bass",
        "club_vibe": "174 BPM dark bass warehouse",
        "tiktok_vibe": "174 BPM bass arena",
        "tags": ["#python", "#drumandbass", "#neurofunk", "#creativecoding", "#dsp"],
        "reels_tags": ["#creativecoding", "#dnb", "#neurofunk", "#pythoncode", "#sounddesign"],
        "extra_yt_tags": ["neurofunk", "drum and bass", "174 bpm", "reese bass", "python dsp", "0xRAVE"],
    },
    "phonk_techno": {
        "label": "Phonk Techno",
        "full_label": "Drift Phonk Hard Techno",
        "club_vibe": "midnight street tunnel",
        "tiktok_vibe": "midnight tunnel",
        "tags": ["#python", "#phonk", "#hardtechno", "#creativecoding", "#dsp"],
        "reels_tags": ["#creativecoding", "#phonk", "#hardtechno", "#pythoncode", "#sounddesign"],
        "extra_yt_tags": ["drift phonk", "phonk techno", "python dsp", "no ai music", "0xRAVE"],
    },
    "cyberpunk_ebm": {
        "label": "Cyberpunk EBM",
        "full_label": "Cyberpunk EBM",
        "club_vibe": "neon cyberpunk club",
        "tiktok_vibe": "underground club",
        "tags": ["#python", "#cyberpunk", "#ebm", "#algorave", "#darksynth"],
        "reels_tags": ["#creativecoding", "#synthwave", "#ebm", "#pythoncode", "#sounddesign"],
        "extra_yt_tags": ["cyberpunk music", "ebm", "darksynth", "reese bass"],
    },
    "hypnotic_melodic": {
        "label": "Hypnotic Techno",
        "full_label": "Hypnotic Melodic Techno",
        "club_vibe": "sunrise warehouse closing set",
        "tiktok_vibe": "sunrise club",
        "tags": ["#python", "#melodictechno", "#hypnotictechno", "#algorave", "#creativecoding"],
        "reels_tags": ["#creativecoding", "#melodictechno", "#electronicmusic", "#pythoncode", "#sounddesign"],
        "extra_yt_tags": ["melodic techno", "hypnotic techno", "deep techno"],
    },
    "steppe_ethno_rave": {
        "label": "Turkic Steppe Techno",
        "full_label": "Epic Turkic Steppe Tribal Techno",
        "club_vibe": "epic steppe canyon festival & tribal techno club",
        "tiktok_vibe": "midnight steppe canyon rave",
        "tags": ["#python", "#turkicmusic", "#tribaltechno", "#creativecoding", "#dombra"],
        "reels_tags": ["#creativecoding", "#dombra", "#tribaltechno", "#pythoncode", "#sounddesign"],
        "extra_yt_tags": ["dombra", "turkic techno", "ethno techno", "tribal techno", "throat singing", "turan", "python dsp", "no ai music"],
    },
}

BIOME_PROSE = {
    "acid_laser_core": "custom 60 FPS audio-reactive GLSL laser & polar FFT shader",
    "raymarch_warehouse": "custom 60 FPS 3D raymarched brutalist concrete warehouse GLSL shader",
    "cyber_grid_terrain": "custom 60 FPS 3D raymarched steppe canyon & Shanyrak solar totem GLSL shader",
    "turan_steppe_canyon": "custom 60 FPS 3D raymarched steppe canyon, faceted basalt Balbal obelisks & depth-occluded rotating Shanyrak GLSL shader",
    "lissajous_crt": "custom 60 FPS vector phosphor Lissajous CRT GLSL shader",
    "brutalist_matrix": "custom 60 FPS 3D brutalist monolith GLSL shader",
    "voronoi_plasma": "custom 60 FPS volumetric Voronoi plasma GLSL shader",
    "particle_tunnel": "custom 60 FPS 3D volumetric particle warp GLSL shader",
}


def _find_section_timestamps(out_dir: Path, bpm: float = 138.0) -> Tuple[str, str, str, str, str]:
    ev_p = Path(out_dir) / "code_events_long.json"
    bar_dur = (60.0 / max(60.0, bpm)) * 4.0
    d1_ts, br_ts, d2_ts, fk_ts, clx_ts = "00:25", "00:51", "01:28", "01:52", "01:54"
    found_fk = False
    if ev_p.exists():
        try:
            data = json.loads(ev_p.read_text(encoding="utf-8"))
            d2_sec_obj = None
            for s in data.get("sections", []):
                sn = s.get("name", "").lower()
                st = int(round(float(s["start_sec"])))
                ts = f"{st // 60:02d}:{st % 60:02d}"
                if "drop_01" in sn or "drop_1" in sn:
                    d1_ts = ts
                elif "break" in sn:
                    br_ts = ts
                elif "drop_02" in sn or "drop_2" in sn:
                    d2_ts = ts
                    d2_sec_obj = s
            for ev in data.get("events", []):
                sec_l = ev.get("section", "").lower()
                cl = (ev.get("code_line", "") + " " + " ".join(ev.get("code_block") or [])).lower()
                if ("drop_02" in sec_l or "drop_2" in sec_l or "peak" in sec_l or "overload" in sec_l) and (
                    "bar_cut" in cl or "kick[b" in cl or "fakeout" in cl or "silence" in cl or "cutout" in cl
                ):
                    fk_s = int(round(float(ev["time_sec"])))
                    clx_s = int(round(float(ev["time_sec"]) + bar_dur))
                    fk_ts = f"{fk_s // 60:02d}:{fk_s % 60:02d}"
                    clx_ts = f"{clx_s // 60:02d}:{clx_s % 60:02d}"
                    found_fk = True
                    break
            if (not found_fk) and d2_sec_obj is not None:
                fk_bar = d2_sec_obj.get("fakeout_bar") or d2_sec_obj.get("kick_switch_after")
                if fk_bar is not None:
                    fk_s = int(round(float(d2_sec_obj["start_sec"]) + float(fk_bar) * bar_dur))
                    clx_s = int(round(fk_s + bar_dur))
                    fk_ts = f"{fk_s // 60:02d}:{fk_s % 60:02d}"
                    clx_ts = f"{clx_s // 60:02d}:{clx_s % 60:02d}"
        except Exception:
            pass
    # Sanity assertion: Drop 1 < Breakdown < Drop 2 < Fakeout < Climax
    def _ts_to_s(t: str) -> int:
        mm, ss = t.split(":")
        return int(mm) * 60 + int(ss)
    assert _ts_to_s(d1_ts) < _ts_to_s(br_ts) < _ts_to_s(d2_ts) < _ts_to_s(fk_ts) < _ts_to_s(clx_ts), (
        f"Non-monotonic section timestamps detected: d1={d1_ts}, br={br_ts}, d2={d2_ts}, fk={fk_ts}, clx={clx_ts}"
    )
    return d1_ts, br_ts, d2_ts, fk_ts, clx_ts


def _extract_short_drop_snippet(out_dir: Path) -> str:
    ev_p = Path(out_dir) / "code_events_short.json"
    if ev_p.exists():
        try:
            data = json.loads(ev_p.read_text(encoding="utf-8"))
            for ev in data.get("events", []):
                if "layer_04" in ev.get("section", "").lower() or "drop" in ev.get("section", "").lower():
                    blk = ev.get("code_block") or []
                    if blk:
                        return "\n".join(blk)
        except Exception:
            pass
    return "acid = zdf_ladder(saw_b, (1220, 1931), q=7.0)\nmix = drums + iron + duck(sub+acid+lead, kick)"


def generate_metadata_packet(
    cfg: Dict[str, Any],
    qc_report: Dict[str, Any],
    chapters_path: Path,
    out_path: Path,
    project_root: Path | None = None,
) -> Dict[str, Any]:
    out_path = Path(out_path)
    out_dir = out_path.parent
    track_id = cfg.get("track_id", "0x002")
    title = cfg.get("title", "UNTITLED").upper()
    slug = f"{track_id.lower()}_{title.lower().replace(' ', '_')}"
    subgenre = cfg.get("subgenre", "berlin_dark")
    smeta = SUBGENRE_META.get(subgenre, SUBGENRE_META["berlin_dark"])
    sub_short = smeta["label"]
    sub_full = smeta["full_label"]
    tags = smeta["tags"]
    reels_tags = smeta["reels_tags"]

    bpm = int(cfg.get("bpm", 138))
    key = cfg.get("key", "F")
    scale = cfg.get("scale", "phrygian")
    key_str = f"{key} {scale.replace('_', ' ').title()}"
    root_f1 = round(key_root_hz(key, octave=1), 2)
    root_f3 = round(key_root_hz(key, octave=3), 2)
    kick_drive = KICK_STYLE_DRIVE.get(str(cfg.get("kick_style", "berlin")), 2.35)
    ratios = diatonic_scale_ratios(scale, (0, 1, 4, 6))
    biome_prose = BIOME_PROSE.get(cfg.get("shader_biome", "raymarch_warehouse"), "custom 60 FPS audio-reactive GLSL shader")
    chapters_txt = Path(chapters_path).read_text(encoding="utf-8").strip() if Path(chapters_path).exists() else ""

    lufs_meas = qc_report.get("lufs", -9.1)
    tp_meas = qc_report.get("true_peak_dbtp", -1.50)
    raw_swing = float(cfg.get("swing", 0.16))
    swing_ratio = raw_swing if raw_swing >= 0.50 else (0.50 + raw_swing * 0.35)
    swing_pct = int(round(swing_ratio * 100))
    d1_ts, br_ts, d2_ts, fk_ts, clx_ts = _find_section_timestamps(out_dir, bpm=float(bpm))

    drop_s_int = int(round(float(cfg.get("short_drop_sec") or 6.96)))
    short_drop_ts = f"0:0{drop_s_int}" if drop_s_int < 10 else f"0:{drop_s_int:02d}"

    # High-CTR mobile-safe Long title (<= 60 chars) + front-loaded Shorts title (<= 55 chars)
    yt_title = str(cfg.get("yt_title_override") or f"{bpm} BPM {sub_short} Coded in Pure Python | {title}")
    yt_short_title = str(cfg.get("yt_short_title_override") or f"0% AI Audio — {bpm} BPM {sub_short} Coded in Python")
    raw_build_ov = str(cfg.get("short_build_title") or "INJECTING 303 ACID FILTER...")
    build_overlay_synced = re.sub(r"\b0:\d{2}\b", short_drop_ts, raw_build_ov)
    total_bars_long = sum(int(s.get("bars", 0)) for s in cfg.get("sections", []))

    note = cfg.get("technical_note") or (
        "Synthesized 100% in pure Python + Numba using PolyBLEP oscillators, a 4x-oversampled 4-pole TPT "
        "nonlinear ladder (18/24 dB pole-blended 303-style), modal physical-modeling percussion, 8-channel "
        "Hadamard FDN reverb, and pure-Numba 192 kHz true-peak mastering."
    )

    is_rack = bool(cfg.get("rack"))
    rack_cfg = cfg.get("rack") or {}

    if is_rack:
        from ..audio.composer.code_exporter import export_rack_standalone_script
        kick_spec = next((v for v in rack_cfg.values() if isinstance(v, dict) and "kick" in str(v.get("module", ""))), {})
        bass_spec = next((v for v in rack_cfg.values() if isinstance(v, dict) and "bass" in str(v.get("module", ""))), {})
        k_drv_r = round(float(kick_spec.get("drive", 3.1)), 2)
        tok_hz_r = int(round(float(kick_spec.get("tok_hz", 820.0))))
        b_drv_r = round(float(bass_spec.get("drive", 2.4)), 2)
        k_norm_r = round(__import__("math").tanh(max(0.25, k_drv_r)), 3)
        # 100% unified DSP constants (supports track-specific YAML overrides so every genre shows its real DSP code!)
        if cfg.get("inline_code_override"):
            inline_code = str(cfg["inline_code_override"]).strip().replace("{slug}", slug).replace("{bpm}", str(bpm)).replace("{root_f1}", str(root_f1))
        else:
            inline_code = (
                "import numpy as np\n"
                "from scipy.io import wavfile\n"
                "from scipy.signal import butter, sosfilt\n"
                f"SR, BPM = 48000, {bpm}\n"
                "beat_n = int(SR * 60 / BPM)\n"
                "tb = np.arange(beat_n) / SR\n"
                f"f_k = {root_f1} + 145 * np.exp(-tb / 0.016) + 42 * np.exp(-tb / 0.045)\n"
                "ph_k = np.cumsum(2 * np.pi * f_k / SR)\n"
                f"tail = np.tanh((np.sin(ph_k)*0.86 + np.sin(ph_k*2)*0.22) * np.exp(-tb/0.145) * {k_drv_r})\n"
                "tok = np.tanh(np.sin(np.cumsum(2*np.pi*(240+600*np.exp(-tb/0.0075))/SR)) * np.exp(-tb/0.013) * 2.2)\n"
                "tok[int(0.036 * SR):] = 0.0\n"
                "k = (0.85 * tail + 0.55 * tok); k /= (np.max(np.abs(k)) + 1e-9)\n"
                "u = np.linspace(0, 1, beat_n)\n"
                "rev_env = (np.minimum(u / 0.62, 1.0) ** 1.55) * (np.minimum((1.0 - u) / 0.38, 1.0) ** 0.75)\n"
                f"rev = np.roll(np.tanh(np.sin(2*np.pi*{root_f1}*tb) * rev_env * {b_drv_r}) * 0.42, beat_n // 2)\n"
                f"motif = np.repeat([2.0, 2.0, 2.2449, 2.0, 1.5874, 1.4983, 1.3348, 1.4983], beat_n) * {root_f3}\n"
                "ph = np.cumsum(motif / SR)\n"
                "saw = sum(2*((ph * r) % 1) - 1 for r in (0.992, 1.0, 1.008)) / 3\n"
                "sos = butter(4, 2400 / (SR * 0.5), btype='low', output='sos')\n"
                "lead = sosfilt(sos, saw) * np.tile(np.exp(-tb / 0.22), 8) * 0.26\n"
                "mix = np.tile(k * 0.68 + rev, 8) + lead\n"
                "mix /= (np.max(np.abs(mix)) + 1e-9)\n"
                f"wavfile.write('{slug}_2bar.wav', SR, (mix * 30000).astype(np.int16))"
            )
        if cfg.get("short_excerpt_override"):
            short_runnable_excerpt = str(cfg["short_excerpt_override"]).strip().replace("{slug}", slug).replace("{bpm}", str(bpm)).replace("{root_f1}", str(root_f1))
        else:
            short_runnable_excerpt = (
                "import numpy as np; from scipy.io import wavfile\n"
                f"SR, n = 48000, int(48000 * 60 / {bpm}); t = np.arange(n) / SR; u = np.linspace(0, 1, n)\n"
                f"ph = np.cumsum(2*np.pi*({root_f1}+145*np.exp(-t/0.016)+42*np.exp(-t/0.045))/SR)\n"
                f"tail = np.tanh((np.sin(ph)*0.86+np.sin(ph*2)*0.22)*np.exp(-t/0.145)*{k_drv_r})\n"
                "tok = np.tanh(np.sin(np.cumsum(2*np.pi*(240+600*np.exp(-t/0.0075))/SR))*np.exp(-t/0.013)*2.2); tok[int(0.036*SR):]=0\n"
                "k = (0.85*tail+0.55*tok); k /= (np.max(np.abs(k))+1e-9)\n"
                f"re = (np.minimum(u/0.62,1)**1.55)*(np.minimum((1-u)/0.38,1)**0.75); rev = np.roll(np.tanh(np.sin(2*np.pi*{root_f1}*t)*re*{b_drv_r})*0.42, n//2)\n"
                f"wavfile.write('{slug}_4beat.wav', SR, (np.tile(np.clip(k*0.68+rev,-1,1),4)*30000).astype(np.int16))"
            )
        snippet_code = export_rack_standalone_script(cfg)
    else:
        # 2-bar musical loop excerpt synced directly to the track's REAL syncopated acid pattern (with rests = -1!) -> REAL WAV!
        ac_c = cfg.get("acid", {}) or {}
        r_pa = ac_c.get("pattern") or [1,0,0,1, 0,0,1,0, 1,0,0,1, 0,0,1,0] * 2
        r_na = ac_c.get("notes") or [0] * 32
        d_map = {0: 0, 1: 1, 2: 1, 3: 2, 4: 2, 5: 3, 6: 3, 7: 0}
        seq_32 = tuple(d_map.get(int(r_na[i % len(r_na)]) % 8, 0) if r_pa[i % len(r_pa)] else -1 for i in range(32))
        k_norm_val = round(__import__("math").tanh(max(0.25, kick_drive)), 3)
        # Clean <=72-char/line copy-paste Python excerpt (ZERO semicolon-chaining -> copies cleanly on YouTube mobile!)
        inline_code = (
            "import numpy as np\n"
            "from scipy.io import wavfile\n"
            "from scipy.signal import butter, sosfilt\n"
            f"SR, BPM = 48000, {bpm}\n"
            "step_n = int(SR * 60 / BPM / 4)\n"
            "beat_n = step_n * 4\n"
            "n = beat_n * 8\n"
            "mix = np.zeros(n)\n"
            "tb = np.arange(beat_n) / SR\n"
            f"ratios = {ratios}  # {key_str}\n"
            f"f_k = {root_f1} + 160 * np.exp(-tb / 0.015)\n"
            f"k = np.tanh(np.sin(np.cumsum(2*np.pi*f_k/SR)) * np.exp(-tb/0.11) * {kick_drive})\n"
            f"k /= {k_norm_val}\n"
            f"seq = {seq_32[:16]} * 2\n"
            "gate = np.repeat([float(s != -1) for s in seq], step_n)\n"
            f"f = {root_f1} * 2.0 * np.repeat([ratios[max(0, s)] for s in seq], step_n)\n"
            "saw = 2.0 * ((np.cumsum(f / SR)) % 1.0) - 1.0\n"
            "env = np.tile(np.exp(-np.arange(step_n) / (SR * 0.09)), 32) * gate\n"
            "sos = butter(4, 1450 / (SR * 0.5), btype='low', output='sos')\n"
            "acid = sosfilt(sos, np.tanh(saw * 2.4)) * env * 0.34\n"
            f"b = np.sin(2*np.pi*{root_f1}*tb) * (1 - np.exp(-tb/0.04)) * np.exp(-tb/0.22)\n"
            "for i in range(8):\n"
            "    mix[i*beat_n:(i+1)*beat_n] += k * 0.65 + b * 0.32\n"
            "mix = (mix + acid) / (np.max(np.abs(mix + acid)) + 1e-9)\n"
            f"wavfile.write('{slug}_2bar.wav', SR, (mix * 30000).astype(np.int16))"
        )
        short_runnable_excerpt = (
            "import numpy as np; from scipy.io import wavfile\n"
            f"SR, n = 48000, int(48000 * 60 / {bpm}); t = np.arange(n) / SR\n"
            f"k = np.tanh(np.sin(np.cumsum(2*np.pi*({root_f1}+160*np.exp(-t/0.015))/SR))*np.exp(-t/0.11)*{kick_drive})/{k_norm_val}\n"
            f"sub = np.sin(2*np.pi*{root_f1}*t) * (1 - np.exp(-t/0.04)) * np.exp(-t/0.22)\n"
            f"wavfile.write('{slug}_beat.wav', SR, ((k*0.7 + sub*0.35)*30000).astype(np.int16))"
        )
        snippet_code = build_verifiable_snippet(cfg)

    snippet_path = out_dir / "synth_snippet.py"
    snippet_path.write_text(snippet_code, encoding="utf-8")

    proj_root = Path(project_root) if project_root is not None else (out_dir.parent.parent if out_dir.parent.name == "renders" else out_dir)
    tracks_dir = proj_root / "tracks"
    tracks_dir.mkdir(parents=True, exist_ok=True)
    # Valid Python module identifier matching HUD header `from track_{slug} import *`!
    mod_name = f"track_{slug}"
    track_py_path = tracks_dir / f"{mod_name}.py"
    track_py_path.write_text(snippet_code, encoding="utf-8")

    ver = subprocess.run([sys.executable, str(snippet_path), "--verify", "--no-wav"], capture_output=True, text=True, timeout=45)
    snippet_verified = (ver.returncode == 0)
    if not snippet_verified:
        raise RuntimeError(f"Standalone DSP snippet verification FAILED: {ver.stderr or ver.stdout}")

    # Automated CI exec() check on BOTH Long & Short copy-paste description Python snippets (ZERO ValueError/SyntaxError leaks!)
    import tempfile as _tf
    with _tf.TemporaryDirectory() as _td:
        for _lbl, _code in (("long_inline_code", inline_code), ("short_inline_code", short_runnable_excerpt)):
            _r = subprocess.run([sys.executable, "-c", _code], cwd=_td, capture_output=True, text=True, timeout=20)
            if _r.returncode != 0:
                raise RuntimeError(f"Description snippet `{_lbl}` execution FAILED: {_r.stderr or _r.stdout}")

    repo_url = str(cfg.get("github_repo_url") or "https://github.com/0xRAVEmusic/0xRAVE").rstrip("/")
    # Exact 1:1 valid-identifier path parity with `repo_track_file: tracks/track_{slug}.py`!
    public_script_url = f"{repo_url}/blob/main/tracks/{mod_name}.py"

    # Dynamic catalog lineage & next track ID (honors 0x001 debut cleanly!)
    try:
        tid_num = int(str(track_id).lower().replace("0x", ""), 16)
    except Exception:
        tid_num = 1
    next_tid = f"0x{tid_num + 1:03d}"
    if tid_num <= 1:
        series_line = ""
    elif tid_num == 2:
        series_line = "Previous Release [0x001 — NEON PROTOCOL]: https://www.youtube.com/watch?v=exlskznMCQU\n"
    else:
        series_line = "Previous Release [0x002 — BRUTE FORCE]: https://www.youtube.com/watch?v=nK0H6Jxu3Ww\n"

    eng_note_raw = cfg.get("engineering_note")
    if eng_note_raw:
        eng_note_txt = (
            str(eng_note_raw)
            .strip()
            .replace("{d1_ts}", d1_ts)
            .replace("{br_ts}", br_ts)
            .replace("{d2_ts}", d2_ts)
            .replace("{fk_ts}", fk_ts)
            .replace("{clx_ts}", clx_ts)
            .replace("{swing_pct}", str(swing_pct))
            .replace("{root_f1}", str(root_f1))
            .replace("{key_str}", key_str)
            .replace("{bpm}", str(bpm))
        )
    else:
        eng_note_txt = (
            f"Built in {key_str} ({root_f1} Hz fundamental) for {smeta['club_vibe']} energy at {bpm} BPM, "
            f"with {swing_pct}% MPC 16th-note swing and kick-drive={kick_drive}. "
            f"Drop 1 ({d1_ts}) locks the 4x-oversampled ZDF 303 sequence, the atmospheric breakdown ({br_ts}) strips to sparse iron echoes, "
            f"and Drop 2 ({d2_ts}) detonates the wavefolded hoover before the 1-bar fakeout at {fk_ts} launches the final climax at {clx_ts}."
        )

    # Vary technical architecture section format by engine/subgenre so release descriptions never calcify into fixed boilerplate!
    if is_rack:
        if cfg.get("signal_flow_override"):
            sf_body = (
                str(cfg["signal_flow_override"])
                .strip()
                .replace("{key_str}", key_str)
                .replace("{root_f1}", str(root_f1))
                .replace("{total_bars_long}", str(total_bars_long))
                .replace("{lufs_meas}", f"{lufs_meas:.2f}")
                .replace("{tp_meas}", f"{tp_meas:.2f}")
                .replace("{biome_prose}", biome_prose)
            )
            built_block = f"SIGNAL FLOW & SYNTHESIS ({track_id})\n{sf_body}\n\n"
        else:
            built_block = (
                f"SIGNAL FLOW & SYNTHESIS ({track_id})\n"
                f"Every kick transient, offbeat reverse bass, swung hi-hat, felt piano chord, and 9-voice PolyBLEP supersaw is synthesized "
                f"from raw math in {key_str} ({root_f1} Hz fundamental) with 3 ms lookahead sidechain ducking and phase-locked mono sub-bass below 120 Hz. "
                f"The linked GitHub script runs a self-contained pure NumPy/SciPy 4-bar core (while the full {total_bars_long}-bar master uses Numba-accelerated synthesis "
                f"and 4x-oversampled 192 kHz true-peak limiting at {lufs_meas:.2f} LUFS / {tp_meas:.2f} dBTP on 48 kHz / 24-bit WAV) driving a {biome_prose}.\n\n"
            )
    elif subgenre == "industrial_hard":
        built_block = (
            f"DSP SIGNAL CHAIN ({track_id})\n"
            f"1. Low-End Engine: Causal LR4 sub-splitting + 3 ms lookahead sidechain locking kick & mono warehouse sub-rumble.\n"
            f"2. Melodic & Percussion Forge: 4x-oversampled diode_sat → zdf_ladder 303 synthesis + 7-voice hoover_wavefold rave lead + corroded modal iron_bell_theme over {swing_pct}% MPC swing, 5-pulse Euclidean E(5,14) polymetric percussion, and 16-mode forged steel anvils.\n"
            f"3. Render & Visuals: 8-channel modulated Hadamard FDN space, 4x-oversampled (192 kHz) true-peak mastering ({lufs_meas:.2f} LUFS / {tp_meas:.2f} dBTP on 48 kHz / 24-bit WAV), and a {biome_prose}.\n\n"
        )
    else:
        built_block = (
            f"HOW IT WAS BUILT\n"
            f"- Stack: Python (NumPy / SciPy / Numba) audio synthesis + ModernGL 60 FPS GLSL shaders\n"
            f"- Synthesis: PolyBLEP oscillators + asymmetric pre-filter diode saturation (diode_sat) + 4x-oversampled 4-pole TPT ladder + 5-voice wavefolded hoover (hoover_wavefold, {key_str}, {root_f1} Hz)\n"
            f"- Drums & Groove: {swing_pct}% MPC 16th-note swing, 14-step polymetric metal perc, modal iron chords, 24-mode bronze cymbals, 16-mode forged steel anvils\n"
            f"- Space & Mastering: 8-channel LFO-modulated Hadamard FDN reverb + 4x-oversampled (192 kHz) soft-knee true-peak limiting on a 48 kHz / 24-bit master ({lufs_meas:.2f} LUFS)\n"
            f"- Visuals: {biome_prose}, driven directly by stem envelopes & 32-band logarithmic FFT\n\n"
        )

    # Tight <=90-char Line 1 so Line 2 GitHub script URL stays 100% visible above mobile 'Show more' fold!
    # Strictly ZERO ASCII `<` or `>` characters (YouTube Studio & Data API v3 reject `>` in descriptions!)
    chapters_clean = chapters_txt.replace("->", "→")
    # Keep Previous Release link below SIGNAL FLOW & above the 25-line code block (never steals line 3, yet stays easily clickable!)
    yt_description = (
        f'{track_id} — {title} · {bpm} BPM {sub_full} ({key_str}) coded in pure Python.\n'
        f"GitHub Python Script (4-bar DSP core): {public_script_url}\n"
        f"{series_line}"
        f"(Full {total_bars_long}-bar arrangement rendered by the 0xRAVE Python DSP + GLSL engine.)\n\n"
        f"ENGINEERING NOTE ({track_id} — {title})\n"
        f"{eng_note_txt}\n\n"
        f"{built_block}"
        f"COPY-PASTE PYTHON EXCERPT (MINIMAL MONO 2-BAR SKELETON → REAL WAV)\n"
        f"{inline_code}\n\n"
        f"TRACK SPECS\n"
        f"- Catalog: {track_id} · {sub_full}\n"
        f"- Tempo / Key: {bpm} BPM · {key_str}\n"
        f"- Master: 48 kHz / 24-bit · {lufs_meas:.2f} LUFS · {tp_meas:.2f} dBTP\n\n"
        f"CHAPTERS\n"
        f"{chapters_clean}\n\n"
        f"{' '.join(tags[:4])}\n"
    )
    yt_description = yt_description.replace("`", "")
    assert ">" not in yt_description and "<" not in yt_description and "`" not in yt_description, "YouTube description contains forbidden character!"

    n_short_lines = len([ln for ln in short_runnable_excerpt.splitlines() if ln.strip()])
    n_short_stages = 5 if bool(cfg.get("short_climax_title")) else 4
    short_ex_lbl = str(cfg.get("short_excerpt_label") or f"{root_f1} Hz Kick + Reverse Bass → WAV")
    yt_shorts_description = (
        f'"{title}" [{track_id}] — {n_short_stages}-stage {bpm} BPM {sub_full} breakdown coded from scratch in Python.\n'
        f"Full Track (16:9 1080p60) & 4-Bar Python DSP Core on GitHub: Tap the Related Video linked on this Short.\n\n"
        f"RUNNABLE {n_short_lines}-LINE PYTHON EXCERPT ({short_ex_lbl}):\n"
        f"{short_runnable_excerpt}\n\n"
        f"{' '.join(tags[:4])} #shorts\n"
    )
    assert ">" not in yt_shorts_description and "<" not in yt_shorts_description, "Shorts description contains forbidden angle bracket!"

    # 16 focused high-volume YouTube tags including track-specific & subgenre discovery keywords (ZERO stale DAW brand carryover!)
    legacy_daw_tags = [] if is_rack else ["no ableton"]
    raw_yt_tags = [
        "python", sub_short.lower(), *(cfg.get("extra_tags") or []), "no daw", *legacy_daw_tags,
        f"{bpm} bpm techno", "python music", "creative coding", "dsp", "algorithmic music",
        "python audio synthesis", "numpy", "glsl shader", "algorave", "0xRAVE",
        *smeta["extra_yt_tags"],
    ]
    yt_tags = list(dict.fromkeys(raw_yt_tags))[:16]

    pinned_long = str(cfg.get("pinned_comment_long") or (
        f"Be honest: if the screen were black, would you know this was coded in Python? "
        f"Let Drop 1 ({d1_ts}) lock in — wait for the 1-bar fakeout at {fk_ts}, and drop a BPM/subgenre for {next_tid} below."
    )).replace("{d1_ts}", d1_ts).replace("{d2_ts}", d2_ts).replace("{fk_ts}", fk_ts).replace("{clx_ts}", clx_ts).replace("{next_tid}", next_tid)

    pinned_short = str(cfg.get("pinned_comment_short") or (
        f"Floor check: would this {short_drop_ts} Python drop hit at peak energy? Rate 1–10. "
        f"Full track + code linked in the Related Video on this Short."
    )).replace("{short_drop_ts}", short_drop_ts)

    tiktok_cap = str(cfg.get("tiktok_caption_override") or (
        f'Would pure Python survive a {smeta["tiktok_vibe"]}? 0 samples. 0% AI audio. '
        f'Comment "CODE" + grab the GitHub link in bio. {tags[2]} #python #techno #coding #algorave'
    ))

    reels_cap = str(cfg.get("reels_caption_override") or (
        f"Send to a producer who swears you need Ableton.\n"
        f"{bpm} BPM {sub_short} synthesized in pure Python (0 samples, 0% AI audio).\n"
        f'Comment "CODE" and I\'ll DM you the GitHub DSP script.\n'
        f"Track: 0xRAVE — {title} ({track_id}).\n\n"
        f"#ableton #algorave {' '.join(reels_tags[:4])}"
    ))

    packet = {
        "track_id": track_id,
        "title": title,
        "subgenre": subgenre,
        "shader_biome": cfg.get("shader_biome", "raymarch_warehouse"),
        "primary_palette": f"{cfg.get('accent_hex', '#FF3E20')} / {cfg.get('secondary_hex', '#FFB224')}",
        "camera_archetype": str(cfg.get("camera_archetype") or "corridor_and_diamond_cathedral"),
        "hud_layout_variant": str((cfg.get("visual") or {}).get("hud_layout") or ("split_telemetry_v2" if is_rack else "bottom_left_repl_v6")),
        "public_script_url": public_script_url,
        "synth_snippet_file": "synth_snippet.py",
        "repo_track_file": f"tracks/{mod_name}.py",
        "snippet_verified": snippet_verified,
        "youtube_long": {
            "title": yt_title,
            "description": yt_description,
            "tags": yt_tags,
            "pinned_comment": pinned_long,
        },
        "short_vertical": {
            "short_platform_cta_mode": "dual_export (short_9x16_1080p60.mp4 → ↙ FULL TRACK + PYTHON CODE for YT Shorts; short_tiktok_reels_1080p60.mp4 → 4-BAR PYTHON CORE IN BIO for TikTok/Reels)",
            "hook_overlay": cfg.get("short_hook_title") or "NO ABLETON. JUST PYTHON.",
            "build_overlay": build_overlay_synced,
            "drop_overlay": cfg.get("short_drop_title") or f"{title} // {bpm} BPM DROP.",
            "climax_overlay": cfg.get("short_climax_title") or "",
            "youtube_shorts_title": yt_short_title,
            "youtube_shorts_description": yt_shorts_description,
            "pinned_comment": pinned_short,
            "tiktok_caption": tiktok_cap,
            "instagram_reels_caption": reels_cap,
        },
        "streaming_release": {
            "artist": "0xRAVE",
            "track_title": title,
            "catalog_no": track_id,
            "bpm": bpm,
            "key": key_str,
            "recommended_release_mode": "curated_weekly_single_or_ep",
            "sonic_tag_enabled": False,
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(packet, indent=2, ensure_ascii=False), encoding="utf-8")
    return packet
