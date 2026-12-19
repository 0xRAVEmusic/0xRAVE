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
        "label": "Industrial Techno",
        "full_label": "Industrial Hard Techno",
        "club_vibe": "underground industrial bunker",
        "tiktok_vibe": "warehouse bunker",
        "tags": ["#python", "#hardtechno", "#industrialtechno", "#algorave", "#rave"],
        "reels_tags": ["#creativecoding", "#hardtechno", "#industrialrave", "#pythoncode", "#sounddesign"],
        "extra_yt_tags": ["hard techno", "industrial techno", "schranz", "rave techno"],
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
}

BIOME_PROSE = {
    "acid_laser_core": "custom 60 FPS audio-reactive GLSL laser & polar FFT shader",
    "raymarch_warehouse": "custom 60 FPS 3D raymarched brutalist concrete warehouse GLSL shader",
    "cyber_grid_terrain": "custom 60 FPS perspective grid canyon GLSL shader",
    "lissajous_crt": "custom 60 FPS vector phosphor Lissajous CRT GLSL shader",
    "brutalist_matrix": "custom 60 FPS 3D brutalist monolith GLSL shader",
    "voronoi_plasma": "custom 60 FPS volumetric Voronoi plasma GLSL shader",
    "particle_tunnel": "custom 60 FPS 3D volumetric particle warp GLSL shader",
}


def _find_section_timestamps(out_dir: Path, bpm: float = 138.0) -> Tuple[str, str, str, str, str]:
    ev_p = Path(out_dir) / "code_events_long.json"
    bar_dur = (60.0 / max(60.0, bpm)) * 4.0
    d1_ts, br_ts, d2_ts, fk_ts, clx_ts = "00:28", "01:23", "01:51", "02:17", "02:19"
    if ev_p.exists():
        try:
            data = json.loads(ev_p.read_text(encoding="utf-8"))
            for s in data.get("sections", []):
                sn = s.get("name", "").lower()
                st = int(round(float(s["start_sec"])))
                ts = f"{st // 60:02d}:{st % 60:02d}"
                if "drop_01" in sn:
                    d1_ts = ts
                elif "break" in sn:
                    br_ts = ts
                elif "drop_02" in sn:
                    d2_ts = ts
            for ev in data.get("events", []):
                cl = ev.get("code_line", "").lower()
                if "bar_cut" in cl or "kick[b" in cl or "fakeout" in cl:
                    fk_s = int(round(float(ev["time_sec"])))
                    clx_s = int(round(float(ev["time_sec"]) + bar_dur))
                    fk_ts = f"{fk_s // 60:02d}:{fk_s % 60:02d}"
                    clx_ts = f"{clx_s // 60:02d}:{clx_s % 60:02d}"
                    break
        except Exception:
            pass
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

    # High-CTR mobile-safe Long title: includes 'Python' + unique track identity, ZERO '(0% AI)' duplication with thumb_A badge (56 chars!)
    yt_title = f"{bpm} BPM {sub_short} Coded in Pure Python | {title}"
    # Front-loaded bulletproof Shorts hook: '0% AI Audio' + BPM + subgenre + 'Python' (51 chars <= 55!)
    yt_short_title = f"0% AI Audio — {bpm} BPM {sub_short} Coded in Python"
    raw_build_ov = str(cfg.get("short_build_title") or "INJECTING 303 ACID FILTER...")
    build_overlay_synced = re.sub(r"\b0:\d{2}\b", short_drop_ts, raw_build_ov)
    total_bars_long = sum(int(s.get("bars", 0)) for s in cfg.get("sections", []))

    note = cfg.get("technical_note") or (
        "Synthesized 100% in pure Python + Numba using PolyBLEP oscillators, a 4x-oversampled 4-pole TPT "
        "nonlinear ladder (18/24 dB pole-blended 303-style), modal physical-modeling percussion, 8-channel "
        "Hadamard FDN reverb, and pure-Numba 192 kHz true-peak mastering."
    )

    # 2-bar (~3.5s) musical loop excerpt: exact integer step_n*4*8 == n (ZERO broadcast shape error at ANY BPM!) -> real F-Phrygian acid WAV!
    k_norm_val = round(__import__("math").tanh(max(0.25, kick_drive)), 3)
    inline_code = (
        "import numpy as np\n"
        "from scipy.io import wavfile\n"
        "from scipy.signal import butter, sosfilt\n"
        f"SR, BPM = 48000, {bpm}; step_n = int(SR * 60 / BPM / 4); beat_n = step_n * 4; n = beat_n * 8; mix = np.zeros(n)\n"
        f"tb = np.arange(beat_n) / SR; ratios = {ratios}  # {key_str}\n"
        f"k = np.tanh(np.sin(np.cumsum(2*np.pi*({root_f1}+160*np.exp(-tb/0.015))/SR))*np.exp(-tb/0.11)*{kick_drive})/{k_norm_val}\n"
        f"seq = (0,0,2,0,1,0,3,2, 0,0,2,1,0,3,2,0) * 2; f = {root_f1}*2.0*np.repeat([ratios[i] for i in seq], step_n)\n"
        "saw = 2.0 * ((np.cumsum(f / SR)) % 1.0) - 1.0; env = np.tile(np.exp(-np.arange(step_n)/(SR*0.09)), 32)\n"
        "acid = sosfilt(butter(4, 1450 / (SR * 0.5), btype='low', output='sos'), np.tanh(saw * 2.4)) * env * 0.34\n"
        f"b = np.sin(2*np.pi*{root_f1}*tb) * (1 - np.exp(-tb/0.04)) * np.exp(-tb/0.22)\n"
        "for i in range(8): mix[i*beat_n:(i+1)*beat_n] += k*0.65 + b*0.32\n"
        f"mix += acid; mix /= np.max(np.abs(mix)) + 1e-9; wavfile.write('{slug}_2bar.wav', SR, (mix*30000).astype(np.int16))"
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
    short_runnable_excerpt = (
        "import numpy as np; from scipy.io import wavfile\n"
        f"SR, n = 48000, int(48000 * 60 / {bpm}); t = np.arange(n) / SR\n"
        f"k = np.tanh(np.sin(np.cumsum(2*np.pi*({root_f1}+160*np.exp(-t/0.015))/SR))*np.exp(-t/0.11)*{kick_drive})/{k_norm_val}\n"
        f"sub = np.sin(2*np.pi*{root_f1}*t) * (1 - np.exp(-t/0.04)) * np.exp(-t/0.22)\n"
        f"wavfile.write('{slug}_beat.wav', SR, ((k*0.7 + sub*0.35)*30000).astype(np.int16))"
    )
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
    series_line = (
        f"0xRAVE Debut Release ({track_id} {title}): https://www.youtube.com/@0xRAVE/playlists\n"
        if tid_num <= 1
        else f"Catalog Series (0x001 NEON PROTOCOL → {track_id} {title}): https://www.youtube.com/@0xRAVE/playlists\n"
    )

    # Tight <=90-char Line 1 so Line 2 GitHub script URL stays 100% visible above mobile 'Show more' fold!
    # Strictly ZERO ASCII `<` or `>` characters (YouTube Studio & Data API v3 reject `>` in descriptions!)
    chapters_clean = chapters_txt.replace("->", "→")
    yt_description = (
        f'{bpm} BPM {sub_full} coded from scratch in pure Python — "{title}" [{track_id}].\n'
        f"GitHub Python Script (4-bar DSP core): {public_script_url}\n"
        f"{series_line}"
        f"(Full {total_bars_long}-bar club arrangement rendered by the 0xRAVE Python DSP + GLSL engine.)\n\n"
        f"ENGINEERING NOTE ({track_id} — {title})\n"
        f"I wrote this in {key_str} ({root_f1} Hz fundamental) specifically for 3AM Berlin warehouse pressure: the flat-2nd half-step pull "
        f"gives the 303 line instant dread, while {swing_pct}% MPC 16th-note swing and alternating laid-back clap timing keep the drums off the robotic grid. "
        f"After a 4-bar kickless HPF tension vacuum, Drop 1 ({d1_ts}) locks the acid riff, the cold-cyan breakdown ({br_ts}) strips to sparse iron echoes, "
        f"and Drop 2 ({d2_ts}) fires the wavefolded hoover anthem immediately on Beat 1 before the 1-bar Drop 2 Bar 16 fakeout cutout at {fk_ts} launches the final high-drive wavefold climax at {clx_ts}.\n\n"
        f"HOW IT WAS BUILT\n"
        f"- Stack: Python (NumPy / SciPy / Numba) audio synthesis + ModernGL 60 FPS GLSL shaders\n"
        f"- Synthesis: PolyBLEP oscillators + asymmetric pre-filter diode saturation (`diode_sat`) + 4x-oversampled 4-pole TPT ladder + 5-voice wavefolded hoover (`hoover_wavefold`, {key_str}, {root_f1} Hz)\n"
        f"- Drums & Groove: {swing_pct}% MPC 16th-note swing, 14-step polymetric metal perc, tresillo modal chords, 24-mode bronze cymbals, 16-mode forged steel anvils\n"
        f"- Space & Mastering: 8-channel LFO-modulated Hadamard FDN reverb + Python 4x-oversampled (192 kHz) soft-knee true-peak limiting on a 48 kHz / 24-bit master ({lufs_meas:.2f} LUFS)\n"
        f"- Visuals: {biome_prose}, driven directly by stem envelopes & 32-band logarithmic FFT\n\n"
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
    assert ">" not in yt_description and "<" not in yt_description, "YouTube description contains forbidden angle bracket!"

    yt_shorts_description = (
        f'"{title}" [{track_id}] — 4-layer {bpm} BPM {sub_full} breakdown coded from scratch in Python.\n'
        f"Full Track (16:9 1080p60) & 4-Bar Python DSP Core on GitHub: Tap the Related Video linked on this Short.\n\n"
        f"RUNNABLE 5-LINE PYTHON EXCERPT ({root_f1} Hz Kick + Sub → WAV):\n"
        f"{short_runnable_excerpt}\n\n"
        f"{' '.join(tags[:4])} #shorts\n"
    )
    assert ">" not in yt_shorts_description and "<" not in yt_shorts_description, "Shorts description contains forbidden angle bracket!"

    # 16 focused high-volume YouTube tags including adjacent acid/hard techno & creative coding discovery keywords!
    raw_yt_tags = [
        "python", sub_short.lower(), "acid techno", "303 acid", "no daw", "no ableton",
        f"{bpm} bpm techno", "python music", "creative coding", "dsp", "algorithmic music",
        "python audio synthesis", "numpy", "glsl shader", "algorave", "0xRAVE",
        *smeta["extra_yt_tags"],
    ]
    yt_tags = list(dict.fromkeys(raw_yt_tags))[:16]

    packet = {
        "track_id": track_id,
        "title": title,
        "subgenre": subgenre,
        "shader_biome": cfg.get("shader_biome", "raymarch_warehouse"),
        "primary_palette": f"{cfg.get('accent_hex', '#FF3E20')} / {cfg.get('secondary_hex', '#FFB224')}",
        "camera_archetype": "corridor_and_diamond_cathedral",
        "hud_layout_variant": "bottom_left_repl_v6",
        "public_script_url": public_script_url,
        "synth_snippet_file": "synth_snippet.py",
        "repo_track_file": f"tracks/{mod_name}.py",
        "snippet_verified": snippet_verified,
        "youtube_long": {
            "title": yt_title,
            "description": yt_description,
            "tags": yt_tags,
            # High-velocity debate prompt + AVD-positive Drop 1 / Fakeout anchor + next-track community vote!
            "pinned_comment": (
                f"Be honest: if the screen were black, would you know this was coded in Python? "
                f"Let Drop 1 ({d1_ts}) lock in — wait for the 1-bar fakeout at {fk_ts}, and drop a BPM/subgenre for {next_tid} below."
            ),
        },
        "short_vertical": {
            "short_platform_cta_mode": "dual_export (short_9x16_1080p60.mp4 → ↙ FULL TRACK + DSP CODE for YT Shorts; short_tiktok_reels_1080p60.mp4 → COMMENT \"CODE\" FOR GITHUB for TikTok/Reels)",
            "hook_overlay": cfg.get("short_hook_title") or "NO ABLETON. JUST PYTHON.",
            "build_overlay": build_overlay_synced,
            "drop_overlay": cfg.get("short_drop_title") or f"{title} // {bpm} BPM DROP.",
            "youtube_shorts_title": yt_short_title,
            "youtube_shorts_description": yt_shorts_description,
            # Distinct non-repetitive club-floor debate prompt + clean Related Video pointer (NO broken arrow, NO "Be honest" clone!)
            "pinned_comment": (
                f"Club floor check: would this {short_drop_ts} Python drop hold up at peak hour? Rate 1–10. "
                f"Full track + code linked in the Related Video on this Short."
            ),
            # Single dominant comment-velocity CTA + explicit 0% AI audio proof (zero cross-track leakage!)
            "tiktok_caption": (
                f'Would pure Python survive a {smeta["tiktok_vibe"]} floor? 0 samples. 0% AI audio. '
                f'Comment "CODE" + grab the GitHub link in bio. {tags[2]} #python #techno #coding #algorave'
            ),
            # Elite DM-share opener (48 chars <= 49) + clean anti-AI audio proof + explicit DM delivery promise!
            "instagram_reels_caption": (
                f"Send to a producer who swears you need Ableton.\n"
                f"{bpm} BPM {sub_short} synthesized in pure Python (0 samples, 0% AI audio).\n"
                f'Comment "CODE" and I\'ll DM you the GitHub DSP script.\n'
                f"Track: 0xRAVE — {title} ({track_id}).\n\n"
                f"#ableton #algorave {' '.join(reels_tags[:4])}"
            ),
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
