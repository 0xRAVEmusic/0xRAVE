import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
import yaml
import moderngl
from rich.console import Console
from rich.table import Table

from .catalog import CatalogDB
from .audio.synthesizer import synthesize_track, load_track_config
from .audio.qc import run_audio_qc
from .visual.renderer import render_gpu_video, FULLSCREEN_VERT
from .visual.biome_guard import enforce_biome_rotation, validate_shader_contract
from .packaging.thumbnail import generate_ab_thumbnails
from .packaging.metadata import generate_metadata_packet
from .jury import (
    CRITIC_CATEGORIES,
    CRITIC_RESULT_SCHEMA,
    PASS_AVG_THRESHOLD,
    MIN_CATEGORY_FLOOR,
    AUTHENTICITY_VETO_FLOOR,
    prepare_jury_packet,
    build_critic_prompt,
    evaluate_jury_verdict,
)

console = Console()


def get_paths(root: Path) -> dict:
    return {
        "root": root,
        "presets": root / "configs" / "presets",
        "shaders": root / "engine" / "visual" / "shaders",
        "fonts": root / "assets" / "fonts",
        "brand": root / "assets" / "brand",
        "renders": root / "renders",
        "db": root / "catalog.sqlite",
    }


def cmd_doctor(root: Path) -> int:
    paths = get_paths(root)
    table = Table(title="0xRAVE Infrastructure Health Check")
    table.add_column("Subsystem", style="cyan", no_wrap=True)
    table.add_column("Status", style="bold")
    table.add_column("Details")

    ok = True

    # 1. Disk Space
    usage = shutil.disk_usage(str(root))
    free_gb = usage.free / (1024 ** 3)
    table.add_row("Disk Space", "[green]PASS[/green]" if free_gb > 50 else "[red]FAIL[/red]", f"{free_gb:.1f} GB free on {root.drive}")
    if free_gb <= 50:
        ok = False

    # 2. FFmpeg + NVENC (graceful missing-binary guard!)
    try:
        ff = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=5)
        has_nvenc = "h264_nvenc" in ff.stdout
        table.add_row("FFmpeg NVENC", "[green]PASS[/green]" if has_nvenc else "[yellow]WARN[/yellow]", "h264_nvenc ready" if has_nvenc else "CPU libx264 fallback")
    except FileNotFoundError:
        ok = False
        table.add_row("FFmpeg NVENC", "[red]FAIL[/red]", "ffmpeg binary not found in PATH")

    # 3. ModernGL + Compile & Validate Uniform Contract across all 7 GLSL shaders
    try:
        ctx = moderngl.create_standalone_context()
        renderer = ctx.info.get("GL_RENDERER", "Unknown")
        shaders = sorted(paths["shaders"].glob("*.glsl"))
        compiled = 0
        contract_bad = []
        for sf in shaders:
            prog = ctx.program(vertex_shader=FULLSCREEN_VERT, fragment_shader=sf.read_text(encoding="utf-8"))
            prog.release()
            compiled += 1
            miss = validate_shader_contract(sf)
            if miss:
                contract_bad.append(f"{sf.stem}:{miss}")
        ctx.release()
        if contract_bad:
            table.add_row("GPU Shaders", "[yellow]WARN[/yellow]", f"{compiled}/{len(shaders)} compiled; missing uniforms: {contract_bad}")
        else:
            table.add_row("GPU Shaders", "[green]PASS[/green]", f"{compiled}/{len(shaders)} Tier-1 HDR shaders compiled & contract-verified on {renderer}")
    except Exception as exc:
        ok = False
        table.add_row("GPU Shaders", "[red]FAIL[/red]", str(exc))

    # 4. Presets YAML validation via Pydantic v2 TrackConfig schema (ZERO false-green passes!)
    from .config_schema import validate_track_dict
    presets = sorted(paths["presets"].glob("*.yaml"))
    valid_p = 0
    bad_p = []
    for pf in presets:
        data = yaml.safe_load(pf.read_text(encoding="utf-8")) or {}
        try:
            validate_track_dict({**data, "track_id": "0x000", "title": pf.stem.upper(), "subgenre": pf.stem})
            valid_p += 1
        except Exception as exc:
            bad_p.append(f"{pf.stem}: {exc}")
    if bad_p:
        ok = False
        table.add_row("Subgenre Presets", "[red]FAIL[/red]", f"{valid_p}/{len(presets)} valid; errors: {bad_p[:2]}")
    else:
        table.add_row("Subgenre Presets", "[green]PASS[/green]" if valid_p >= 5 else "[yellow]WARN[/yellow]", f"{valid_p}/{len(presets)} Pydantic-validated presets")

    # 5. Fonts & Brand Assets
    fonts = list(paths["fonts"].glob("*.ttf"))
    svgs = list(paths["brand"].glob("*.svg"))
    table.add_row("Brand & Fonts", "[green]PASS[/green]" if fonts and svgs else "[red]FAIL[/red]", f"{len(fonts)} fonts, {len(svgs)} brand SVGs")
    if not (fonts and svgs):
        ok = False

    # 6. Catalog SQLite
    db = CatalogDB(paths["db"])
    table.add_row("Catalog DB", "[green]PASS[/green]", f"{paths['db'].name} ({len(db.list_tracks())} tracks logged)")

    # 7. Blind Jury System (Stage 2 Gate)
    wf_script = root / "engine" / "jury" / "run_blind_jury.py"
    jury_ok = wf_script.exists() and len(CRITIC_CATEGORIES) == 5
    table.add_row(
        "Blind Jury Gate",
        "[green]PASS[/green]" if jury_ok else "[red]FAIL[/red]",
        f"{len(CRITIC_CATEGORIES)} blind critics (model=inherit) | Pass >= {PASS_AVG_THRESHOLD}, Floor >= {MIN_CATEGORY_FLOOR}, Auth >= {AUTHENTICITY_VETO_FLOOR}",
    )
    if not jury_ok:
        ok = False

    console.print(table)
    return 0 if ok else 1


def _get_git_sha(root: Path) -> str:
    try:
        r = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=3)
        return r.stdout.strip() if r.returncode == 0 else "uninitialized"
    except Exception:
        return "uninitialized"


def run_repackage(render_dir: Path, root: Path) -> dict:
    """Instant <1s thumbnail & metadata repackaging using persisted keyframes/ + track_resolved.yaml!"""
    paths = get_paths(root)
    render_dir = Path(render_dir)
    resolved_p = render_dir / "track_resolved.yaml"
    if not resolved_p.exists():
        raise FileNotFoundError(f"Missing {resolved_p} — run full render at least once first.")
    cfg = yaml.safe_load(resolved_p.read_text(encoding="utf-8"))
    qc = json.loads((render_dir / "code_events_long.json").read_text(encoding="utf-8")).get("measured_qc", {})
    kf_a = render_dir / "keyframes" / "drop_a.png"
    thumbs = generate_ab_thumbnails(kf_a, render_dir, cfg, paths["fonts"]) if kf_a.exists() else None
    meta = generate_metadata_packet(cfg, qc, render_dir / "chapters.txt", render_dir / "publish_meta.json", project_root=root)
    console.print(f"[bold green]Repackaged in <1s -> {render_dir}[/bold green] (snippet_verified={meta['snippet_verified']})")
    return {"thumbs": thumbs, "meta": meta}


def run_single_track(
    config_path: Path,
    root: Path,
    audio_only: bool = False,
    preview_bars: int | None = None,
    render_short: bool = True,
    out_override: Path | None = None,
    register_catalog: bool = True,
    from_stage: str = "audio",
) -> dict:
    paths = get_paths(root)
    cfg = load_track_config(config_path, paths["presets"])
    track_id = cfg.get("track_id", config_path.stem)
    sel_biome, rotated = enforce_biome_rotation(
        cfg.get("shader_biome", "raymarch_warehouse"),
        track_id=track_id,
        db_path=paths["db"],
        shaders_dir=paths["shaders"],
        window=3,
    )
    if rotated:
        console.print(f"[yellow]Biome Rotation Guard:[/yellow] switched '{cfg.get('shader_biome')}' -> '[bold]{sel_biome}[/bold]'")
        cfg["shader_biome"] = sel_biome
    slug = cfg.get("title", "track").lower().replace(" ", "_")
    if out_override is not None:
        out_dir = out_override
    elif preview_bars:
        out_dir = paths["renders"] / "_previews" / f"{track_id}_{slug}"
    else:
        out_dir = paths["renders"] / f"{track_id}_{slug}"
    out_dir.mkdir(parents=True, exist_ok=True)

    console.rule(f"[bold cyan]0xRAVE v5.0 Pipeline // {track_id} — {cfg.get('title', 'UNTITLED')}[/bold cyan]")
    t0 = time.time()

    # 1. Audio Synthesis + Mastering + QC (reuses cached audio if --from-stage != audio!)
    if from_stage == "audio" or not (out_dir / "long_master_48k24b.wav").exists():
        console.print("[cyan][1/4][/cyan] Synthesizing 48kHz/24-bit v5.0 Numba ZDF/FDN audio, telemetry & Short hook...")
        audio_res = synthesize_track(
            config_path=config_path,
            presets_dir=paths["presets"],
            out_dir=out_dir,
            render_short=(render_short and not preview_bars),
            preview_bars=preview_bars,
            cfg_override=cfg,
        )
    else:
        console.print(f"[cyan][1/4][/cyan] Reusing cached audio/telemetry from {out_dir} (--from-stage={from_stage})")
        qc_cached = json.loads((out_dir / "code_events_long.json").read_text(encoding="utf-8")).get("measured_qc", {})
        sqc_cached = json.loads((out_dir / "code_events_short.json").read_text(encoding="utf-8")).get("measured_qc", {"passed": True}) if (out_dir / "code_events_short.json").exists() else {"passed": True}
        audio_res = {
            "config": cfg,
            "long_paths": {"wav_48k24b": str(out_dir / "long_master_48k24b.wav")},
            "short_paths": {"wav_48k24b": str(out_dir / "short_hook_48k24b.wav")},
            "telemetry_long": str(out_dir / "telemetry_long.npz"),
            "telemetry_short": str(out_dir / "telemetry_short.npz"),
            "code_events_long": str(out_dir / "code_events_long.json"),
            "code_events_short": str(out_dir / "code_events_short.json"),
            "chapters": str(out_dir / "chapters.txt"),
            "qc": qc_cached,
            "short_qc": sqc_cached,
        }

    qc = audio_res["qc"]
    short_qc = audio_res.get("short_qc", {"passed": True})
    both_qc_passed = bool(qc["passed"]) and bool(short_qc.get("passed", True))
    qc_style = "green" if both_qc_passed else "red"
    console.print(
        f"      Long QC: [{qc_style}]{'PASS' if qc['passed'] else 'FAIL'}[/{qc_style}] | "
        f"LUFS={qc['lufs']} | TruePeak={qc['true_peak_dbtp']} dBTP | SubCorr={qc['sub_corr']} | MonoLoss={qc.get('mono_loss_db', 0)} dB"
    )
    if "short_qc" in audio_res:
        console.print(
            f"      Short QC: [{'green' if short_qc['passed'] else 'red'}]{'PASS' if short_qc['passed'] else 'FAIL'}[/] | "
            f"LUFS={short_qc.get('lufs')} | TruePeak={short_qc.get('true_peak_dbtp')} dBTP | SubCorr={short_qc.get('sub_corr')}"
        )
    if qc.get("failures"):
        for f in qc["failures"]:
            console.print(f"      [red]LONG FAIL:[/red] {f}")
    if short_qc.get("failures"):
        for f in short_qc["failures"]:
            console.print(f"      [red]SHORT FAIL:[/red] {f}")

    long_vid_info = None
    short_vid_info = None
    thumbs = None
    meta_packet = None

    if not audio_only and both_qc_passed:
        drop_frame = out_dir / "_drop_frame.png"
        if from_stage in ("audio", "video"):
            console.print("[cyan][2/4][/cyan] Rendering 16:9 Long video (FP16 HDR Bloom + 60fps HUD)...")
            long_vid_info = render_gpu_video(
                audio_wav=Path(audio_res["long_paths"]["wav_48k24b"]),
                telemetry_npz=Path(audio_res["telemetry_long"]),
                code_events_json=Path(audio_res["code_events_long"]),
                out_mp4=out_dir / "long_16x9_1080p60.mp4",
                cfg=cfg,
                shaders_dir=paths["shaders"],
                fonts_dir=paths["fonts"],
                is_short=False,
                save_drop_frame=drop_frame,
            )
            console.print(
                f"      Long MP4: {long_vid_info['render_sec']}s ({long_vid_info['effective_fps']} fps, {long_vid_info['size_mb']} MB, {long_vid_info['encoder']})"
            )

        if from_stage in ("audio", "video", "short") and render_short and "short_paths" in audio_res:
            console.print("[cyan][3/4][/cyan] Rendering dual-platform 9:16 Short videos (YT Shorts + TikTok/Reels native CTAs)...")
            cfg_yt_short = {**cfg, "short_platform": "yt_shorts"}
            short_vid_info = render_gpu_video(
                audio_wav=Path(audio_res["short_paths"]["wav_48k24b"]),
                telemetry_npz=Path(audio_res["telemetry_short"]),
                code_events_json=Path(audio_res["code_events_short"]),
                out_mp4=out_dir / "short_9x16_1080p60.mp4",
                cfg=cfg_yt_short,
                shaders_dir=paths["shaders"],
                fonts_dir=paths["fonts"],
                is_short=True,
            )
            cfg_tt_short = {**cfg, "short_platform": "tiktok"}
            render_gpu_video(
                audio_wav=Path(audio_res["short_paths"]["wav_48k24b"]),
                telemetry_npz=Path(audio_res["telemetry_short"]),
                code_events_json=Path(audio_res["code_events_short"]),
                out_mp4=out_dir / "short_tiktok_reels_1080p60.mp4",
                cfg=cfg_tt_short,
                shaders_dir=paths["shaders"],
                fonts_dir=paths["fonts"],
                is_short=True,
            )
            console.print(
                f"      Short MP4 (YT + TikTok/Reels): {short_vid_info['render_sec']}s ({short_vid_info['effective_fps']} fps, {short_vid_info['size_mb']} MB, {short_vid_info['encoder']})"
            )

        # 4. Theme-Aware A/B Thumbnails + Verified Metadata Packet (preserves keyframes/ & cleans temp debris!)
        console.print("[cyan][4/4][/cyan] Generating theme-aware A/B thumbnails & verified metadata packet...")
        kf_a = out_dir / "keyframes" / "drop_a.png"
        if kf_a.exists() or drop_frame.exists():
            thumbs = generate_ab_thumbnails(kf_a if kf_a.exists() else drop_frame, out_dir, cfg, paths["fonts"])
            drop_frame.unlink(missing_ok=True)
            drop_frame.with_name("_drop_frame_B.png").unlink(missing_ok=True)
        meta_packet = generate_metadata_packet(
            cfg=cfg,
            qc_report=qc,
            chapters_path=Path(audio_res["chapters"]),
            out_path=out_dir / "publish_meta.json",
            project_root=root,
        )
        from .jury.evidence import _sha256_file
        artifact_hashes = {
            "long_master_48k24b.wav": _sha256_file(out_dir / "long_master_48k24b.wav"),
            "long_master_44k16b.wav": _sha256_file(out_dir / "long_master_44k16b.wav"),
            "short_hook_48k24b.wav": _sha256_file(out_dir / "short_hook_48k24b.wav"),
            "long_16x9_1080p60.mp4": _sha256_file(out_dir / "long_16x9_1080p60.mp4"),
            "short_9x16_1080p60.mp4": _sha256_file(out_dir / "short_9x16_1080p60.mp4"),
            "synth_snippet.py": _sha256_file(out_dir / "synth_snippet.py"),
            "thumb_A.png": _sha256_file(out_dir / "thumb_A.png"),
            "thumb_B.png": _sha256_file(out_dir / "thumb_B.png"),
        }
        git_sha = _get_git_sha(root)
        # Write cryptographic provenance manifest
        (out_dir / "provenance.json").write_text(
            json.dumps({
                "track_id": track_id,
                "seed": cfg.get("seed"),
                "git_commit": git_sha,
                "python_version": sys.version.split()[0],
                "snippet_verified": meta_packet.get("snippet_verified", False),
                "long_qc_passed": qc["passed"],
                "short_qc_passed": short_qc.get("passed", True),
                "sha256_digests": artifact_hashes,
            }, indent=2),
            encoding="utf-8",
        )
    else:
        git_sha = _get_git_sha(root)
        artifact_hashes = {}

    if register_catalog:
        db = CatalogDB(paths["db"])
        db.upsert_track({
            "track_id": track_id,
            "title": cfg.get("title", "UNTITLED"),
            "subgenre": cfg.get("subgenre", "berlin_dark"),
            "bpm": cfg.get("bpm", 138),
            "musical_key": cfg.get("key", "F"),
            "scale": cfg.get("scale", "phrygian"),
            "seed": cfg.get("seed", 42),
            "shader_biome": cfg.get("shader_biome", "raymarch_warehouse"),
            "config_path": str(config_path),
            "render_dir": str(out_dir),
            "status": "awaiting_jury" if both_qc_passed else "qc_failed",
            "qc_passed": both_qc_passed,
            "lufs": qc["lufs"],
            "true_peak_dbtp": qc["true_peak_dbtp"],
            "sub_corr": qc["sub_corr"],
            "duration_sec": qc["duration_sec"],
            "qc_report": qc,
            "short_qc_report": short_qc,
            "git_commit": git_sha,
            "artifact_sha256": artifact_hashes,
        })

    total_sec = round(time.time() - t0, 2)
    console.print(f"[bold green]DONE in {total_sec}s -> {out_dir}[/bold green]")
    return {
        "audio": audio_res,
        "both_qc_passed": both_qc_passed,
        "long_video": long_vid_info,
        "short_video": short_vid_info,
        "thumbs": thumbs,
        "meta": meta_packet,
        "out_dir": str(out_dir),
    }


def cmd_cleanup(root: Path, older_than_days: int) -> None:
    renders_dir = root / "renders"
    cutoff = time.time() - older_than_days * 86400
    removed = 0
    for f in renders_dir.rglob("telemetry_*.npz"):
        if f.stat().st_mtime < cutoff:
            f.unlink(missing_ok=True)
            removed += 1
    console.print(f"Cleanup complete: removed {removed} expired telemetry files (> {older_than_days} days).")


def main(argv=None) -> int:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(prog="0xrave", description="0xRAVE Algorithmic Techno Production CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", help="Verify GPU, NVENC, GLSL shaders, presets, fonts, disk & DB")

    p_render = sub.add_parser("render", help="Render full track (Audio + QC + Long/Short MP4 + A/B Thumbs + Meta)")
    p_render.add_argument("config", type=Path)
    p_render.add_argument("--audio-only", action="store_true")
    p_render.add_argument("--no-short", action="store_true")
    p_render.add_argument("--out-dir", type=Path, default=None)
    p_render.add_argument("--from-stage", choices=("audio", "video", "short", "packaging"), default="audio")

    p_repack = sub.add_parser("repackage", help="Instant <1s thumbnail & metadata refresh from cached keyframes")
    p_repack.add_argument("render_dir", type=Path)

    p_prev = sub.add_parser("preview", help="Fast audio-only preview for curation")
    p_prev.add_argument("config", type=Path)
    p_prev.add_argument("--bars", type=int, default=16)

    p_batch = sub.add_parser("batch", help="Unattended batch render for all YAML configs in a directory")
    p_batch.add_argument("folder", type=Path)
    p_batch.add_argument("--audio-only", action="store_true")

    p_qc = sub.add_parser("qc", help="Run automated Audio QC Gate on a WAV file")
    p_qc.add_argument("wav", type=Path)

    sub.add_parser("catalog", help="List all tracked productions in catalog.sqlite")

    p_clean = sub.add_parser("cleanup", help="Remove expired intermediate telemetry files")
    p_clean.add_argument("--older-than", type=int, default=14)

    p_jprep = sub.add_parser("jury-prep", help="Build bias-free blind evidence packet & critic prompts for a rendered track")
    p_jprep.add_argument("render_dir", type=Path)
    p_jprep.add_argument("--round", dest="rev_round", type=int, default=1)

    p_jrec = sub.add_parser("jury-record", help="Evaluate 5 blind critic JSON reviews, enforce Double Gate, and log verdict")
    p_jrec.add_argument("render_dir", type=Path)
    p_jrec.add_argument("reviews_json", type=Path)
    p_jrec.add_argument("--round", dest="rev_round", type=int, default=1)
    p_jrec.add_argument("--no-db", action="store_true", help="Skip updating catalog.sqlite (for testing)")

    p_yta = sub.add_parser("yt-auth", help="Authorize YouTube Data API v3 OAuth2 & verify 0xRAVE channel lock")
    p_yta.add_argument("--force", action="store_true", help="Force fresh browser OAuth consent")

    p_pub = sub.add_parser("publish", help="Upload Long & Short videos to 0xRAVE via YouTube Data API v3")
    p_pub.add_argument("render_dir", type=Path)
    p_pub.add_argument("--mode", choices=("long", "short", "both"), default="both")
    p_pub.add_argument("--privacy", choices=("unlisted", "private", "public"), default="unlisted")
    p_pub.add_argument("--publish-at", dest="publish_at", type=str, default=None, help="ISO-8601 UTC schedule e.g. 2026-12-20T18:00:00Z")
    p_pub.add_argument("--thumbnail", choices=("A", "B"), default="A")
    p_pub.add_argument("--playlist-id", dest="playlist_id", type=str, default="PLKZmfKX0-Fyw")
    p_pub.add_argument("--post-comment", dest="post_comment", action="store_true")
    p_pub.add_argument("--dry-run", dest="dry_run", action="store_true")

    args = parser.parse_args(argv)

    if args.cmd == "doctor":
        return cmd_doctor(root)
    if args.cmd == "render":
        res = run_single_track(
            args.config, root,
            audio_only=args.audio_only,
            render_short=not args.no_short,
            out_override=args.out_dir,
            from_stage=args.from_stage,
        )
        return 0 if res["both_qc_passed"] else 2
    if args.cmd == "repackage":
        run_repackage(args.render_dir, root)
        return 0
    if args.cmd == "preview":
        run_single_track(args.config, root, audio_only=True, preview_bars=args.bars, render_short=False, register_catalog=False)
        return 0
    if args.cmd == "batch":
        yamls = sorted(args.folder.glob("*.yaml"))
        console.print(f"[bold]Batch queue: {len(yamls)} track configs[/bold]")
        fails = 0
        for y in yamls:
            try:
                res = run_single_track(y, root, audio_only=args.audio_only)
                if not res["both_qc_passed"]:
                    fails += 1
            except Exception as exc:
                fails += 1
                console.print(f"[red]BATCH ERROR on {y.name}:[/red] {exc}")
        console.print(f"[bold]Batch finished: {len(yamls) - fails}/{len(yamls)} PASSED QC[/bold]")
        return 0 if fails == 0 else 2
    if args.cmd == "qc":
        rep = run_audio_qc(args.wav, strict=True)
        console.print_json(data=rep)
        return 0 if rep["passed"] else 2
    if args.cmd == "catalog":
        db = CatalogDB(root / "catalog.sqlite")
        t = Table(title="0xRAVE Production Catalog")
        for col in ("ID", "Title", "Subgenre", "BPM", "LUFS", "QC", "Jury", "Verdict", "Status"):
            t.add_column(col)
        for r in db.list_tracks():
            j_score = f"{r['jury_score']:.2f}" if r.get("jury_score") is not None else "-"
            j_verd = r.get("jury_verdict") or "-"
            v_color = {"PUBLISH": "green", "REVISE": "yellow", "REJECT": "red"}.get(j_verd, "dim")
            t.add_row(
                r["track_id"], r["title"], r["subgenre"], str(int(r["bpm"])),
                str(r["lufs"]),
                "[green]PASS[/green]" if r["qc_passed"] else "[red]FAIL[/red]",
                j_score,
                f"[{v_color}]{j_verd}[/{v_color}]",
                r["status"],
            )
        console.print(t)
        return 0
    if args.cmd == "jury-prep":
        manifest = prepare_jury_packet(args.render_dir, db_path=root / "catalog.sqlite", revision_round=args.rev_round)
        critics_bundle = {
            "revision_round": args.rev_round,
            "schema": CRITIC_RESULT_SCHEMA,
            "critics": [
                {
                    "id": c["id"],
                    "role": c["role"],
                    "weight": c["weight"],
                    "prompt": build_critic_prompt(c, manifest),
                }
                for c in CRITIC_CATEGORIES
            ],
        }
        prompts_out = Path(args.render_dir) / "jury_packet" / "critic_prompts.json"
        prompts_out.write_text(json.dumps(critics_bundle, indent=2, ensure_ascii=False), encoding="utf-8")
        console.print(f"[green]Blind jury packet ready:[/green] {prompts_out}")
        return 0
    if args.cmd == "jury-record":
        reviews = json.loads(Path(args.reviews_json).read_text(encoding="utf-8"))
        report = evaluate_jury_verdict(reviews, revision_round=args.rev_round)
        report_path = Path(args.render_dir) / "critic_report.json"
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

        meta_path = Path(args.render_dir) / "publish_meta.json"
        track_id = None
        if meta_path.exists():
            track_id = json.loads(meta_path.read_text(encoding="utf-8")).get("track_id")
        if track_id and not args.no_db:
            db = CatalogDB(root / "catalog.sqlite")
            if db.get_track(track_id):
                db.record_jury_verdict(track_id, report)

        v = report["verdict"]
        vc = {"PUBLISH": "bold green", "REVISE": "bold yellow", "REJECT": "bold red"}[v]
        console.print(f"[{vc}]JURY VERDICT: {v}[/{vc}] | Weighted: {report['weighted_score']:.2f}/10 | {report['reason']}")
        return 0 if v == "PUBLISH" else (1 if v == "REVISE" else 2)
    if args.cmd == "yt-auth":
        from .packaging.youtube_publisher import get_youtube_service
        _, ch_info = get_youtube_service(root, force_reauth=args.force)
        console.print(f"[bold green]YouTube OAuth Verified & Channel-Locked:[/bold green] {ch_info['title']} ({ch_info['custom_url']}, ID={ch_info['channel_id']})")
        return 0
    if args.cmd == "publish":
        from .packaging.youtube_publisher import publish_render_dir
        res = publish_render_dir(
            root=root,
            render_dir=args.render_dir,
            mode=args.mode,
            privacy=args.privacy,
            publish_at=args.publish_at,
            thumbnail_choice=args.thumbnail,
            playlist_id=args.playlist_id,
            post_comment=args.post_comment,
            dry_run=args.dry_run,
            on_log=lambda m: console.print(f"[cyan][YT-API][/cyan] {m}"),
        )
        if not args.dry_run:
            track_id = res.get("track_id")
            if track_id:
                db = CatalogDB(root / "catalog.sqlite")
                if db.get_track(track_id):
                    pub_status = "scheduled" if args.publish_at else ("published" if args.privacy == "public" else args.privacy)
                    if args.mode in ("long", "both") and "long" in res:
                        db.log_publish(
                            track_id=track_id,
                            platform="youtube",
                            fmt="long_16x9",
                            url=res["long"].get("watch_url", ""),
                            status=pub_status,
                            notes=f"video_id={res['long'].get('video_id', '')}",
                            scheduled_at=args.publish_at,
                        )
                    if args.mode in ("short", "both") and "short" in res:
                        db.log_publish(
                            track_id=track_id,
                            platform="youtube",
                            fmt="short_9x16",
                            url=res["short"].get("shorts_url", ""),
                            status=pub_status,
                            notes=f"video_id={res['short'].get('video_id', '')}",
                            scheduled_at=args.publish_at,
                        )
        console.print_json(data=res)
        return 0
    if args.cmd == "cleanup":
        cmd_cleanup(root, args.older_than)
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
