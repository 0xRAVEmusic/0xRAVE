"""
0xRAVE v6.0 Modular Rack Orchestrator (`render_rack_track`).
Connects central track YAML (`rack`, `patterns`, `sections`, `mastering`, `visual`)
to pluggable DSP rack modules, dynamic mixer, 60 FPS dynamic 4-slot telemetry,
single-source-of-truth HUD events, automated QC, and PEP 562 lazy standalone code export.
"""
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import yaml

from ..dsp.groove import build_scale_hz, key_root_hz
from ..legacy_v5 import SR, TELEMETRY_FPS, _extract_telemetry
from ..mastering import export_masters
from ..qc import run_audio_qc
from .code_exporter import build_rack_hud_events, export_rack_standalone_script
from .mixer import mix_and_master_rack
from .registry import RenderContext, SectionRenderContext, get_module
from .timeline import build_timeline, format_chapters_from_timeline


def _render_rack_sequence(
    cfg: Dict[str, Any],
    sections_cfg: List[Dict[str, Any]],
    is_short: bool = False,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    Dict[str, np.ndarray],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    List[str],
]:
    bpm = float(cfg["bpm"])
    key = str(cfg.get("key", "E"))
    scale = str(cfg.get("scale", "harmonic_minor"))
    root_f1 = key_root_hz(key, octave=1)
    bass_scale = build_scale_hz(key, scale, octave=1, num_octaves=3)
    lead_scale = build_scale_hz(key, scale, octave=3, num_octaves=3)
    beat_dur = 60.0 / bpm
    step_dur = beat_dur / 4.0
    bar_dur = beat_dur * 4.0
    seed = int(cfg.get("seed", 4202)) + (777 if is_short else 0)
    rng = np.random.default_rng(seed)

    ctx = RenderContext(
        sr=SR,
        bpm=bpm,
        key=key,
        scale=scale,
        root_f1=root_f1,
        bass_scale=bass_scale,
        lead_scale=lead_scale,
        step_dur=step_dur,
        beat_dur=beat_dur,
        bar_dur=bar_dur,
        swing=float(cfg.get("swing", 0.16)),
        humanize_ms=float(cfg.get("humanize_ms", 4.5)),
        seed=seed,
        patterns=dict(cfg.get("patterns") or {}),
        rng=rng,
        is_short=is_short,
    )

    sec_ctxs, sections_meta, exact_loop_samples, total_bars = build_timeline(
        sections_cfg, bpm=bpm, sr=SR, is_short=is_short
    )
    has_seamless_loop = is_short and any(bool(s.get("seamless_loop", False)) for s in sections_meta)
    tail_sec = 1.40 if has_seamless_loop else (0.50 if is_short else 1.20)
    total_samples = exact_loop_samples + int(round(tail_sec * SR))

    rack_cfg: Dict[str, Dict[str, Any]] = cfg.get("rack") or {}
    slot_buses: Dict[str, np.ndarray] = {s: np.zeros((total_samples, 2), dtype=np.float64) for s in rack_cfg.keys()}
    slot_roles: Dict[str, str] = {}
    slot_ducks: Dict[str, float] = {}
    reverb_send = np.zeros((total_samples, 2), dtype=np.float64)
    delay_send = np.zeros((total_samples, 2), dtype=np.float64)
    kick_triggers: List[int] = []

    bar_trigger_masks = np.zeros((max(1, total_bars), 16), dtype=np.uint8)
    cutoff_curve = np.full(total_samples, 1000.0, dtype=np.float64)
    q_curve = np.full(total_samples, 3.8, dtype=np.float64)
    fakeout_mask = np.zeros(total_samples, dtype=np.float64)
    drop2_mask = np.zeros(total_samples, dtype=np.float64)

    for sec in sec_ctxs:
        s0, s1 = sec.start_sample, min(total_samples, sec.end_sample)
        n_sec = max(0, s1 - s0)
        if n_sec <= 0:
            continue
        cutoff_curve[s0:s1] = np.geomspace(max(80.0, sec.cutoff_start), max(80.0, sec.cutoff_end), n_sec)
        q_curve[s0:s1] = float(sec.res_q)
        if sec.is_drop2:
            if is_short and sec.kick_switch_after is not None:
                # Fire u_is_drop2 ONLY at the 0:12.63 Zaag-Kick Switch so Stage 4/5 (Hydraulic Pistons) -> Stage 5/5 (Redline Cathedral) explodes visually!
                sw_s = min(s1, s0 + int(round(sec.kick_switch_after * bar_dur * SR)))
                if s1 > sw_s:
                    drop2_mask[sw_s:s1] = 1.0
            else:
                drop2_mask[s0:s1] = 1.0
        if sec.fakeout_bar is not None and 0 <= sec.fakeout_bar < sec.n_bars:
            fk0 = int(round((sec.start_bar + sec.fakeout_bar) * bar_dur * SR))
            fk1 = min(total_samples, int(round((sec.start_bar + sec.fakeout_bar + 1) * bar_dur * SR)))
            if fk1 > fk0:
                fakeout_mask[fk0:fk1] = 1.0
        if sec.is_drop2 and sec.n_bars >= 32 and not is_short:
            # Mark Bar-23 turnaround cutout (02:17.4-02:18.9) in fakeout_mask so HUD & GLSL match master audio 1:1!
            t23_0 = int(round((sec.start_bar + 23) * bar_dur * SR))
            t23_1 = min(total_samples, int(round((sec.start_bar + 24) * bar_dur * SR)))
            if t23_1 > t23_0:
                fakeout_mask[t23_0:t23_1] = 1.0
        if sec.cutout_bar is not None and 0 <= sec.cutout_bar < sec.n_bars:
            ct0 = int(round((sec.start_bar + sec.cutout_bar) * bar_dur * SR))
            ct1 = min(total_samples, int(round((sec.start_bar + sec.cutout_bar + sec.cutout_bars) * bar_dur * SR)))
            if ct1 > ct0:
                fakeout_mask[ct0:ct1] = 1.0

        for slot in sec.active_slots:
            rc = rack_cfg.get(slot)
            if not rc:
                continue
            mod = get_module(str(rc["module"]))
            slot_roles[slot] = mod.role
            slot_ducks[slot] = float(rc.get("sidechain_duck", mod.sidechain_duck))
            out = mod.render(ctx, rc, sec, n_sec)
            gain = float(rc.get("gain", mod.mix_gain)) * sec.energy
            end_w = min(total_samples, s0 + len(out.audio))
            slot_buses[slot][s0:end_w] += out.audio[:end_w - s0] * gain
            if out.reverb_send is not None:
                end_r = min(total_samples, s0 + len(out.reverb_send))
                reverb_send[s0:end_r] += out.reverb_send[:end_r - s0] * gain
            if out.delay_send is not None:
                end_d = min(total_samples, s0 + len(out.delay_send))
                delay_send[s0:end_d] += out.delay_send[:end_d - s0] * gain
            for kt in out.kick_triggers:
                kick_triggers.append(s0 + int(kt))
            if out.step_mask is not None:
                # Never let offbeat bass overwrite syncopated hook/anthem sequencer patterns!
                has_mel_seq = any(x in sec.active_slots for x in ("screech", "anthem", "hook", "dombra", "kobyz"))
                skip_seq = (
                    (slot == "bass" and has_mel_seq)
                    or (slot == "drums" and sec.is_drop)
                    or (slot in ("piano", "kopuz", "break") and sec.is_build)
                )
                if not skip_seq:
                    nb = min(sec.n_bars, out.step_mask.shape[0], total_bars - sec.start_bar)
                    if nb > 0:
                        bar_trigger_masks[sec.start_bar:sec.start_bar + nb] = np.maximum(
                            bar_trigger_masks[sec.start_bar:sec.start_bar + nb],
                            out.step_mask[:nb],
                        )

    # Mix & Master through clean genre mastering profile!
    mastered_yt, mastered_stream, post_slots = mix_and_master_rack(
        ctx=ctx,
        cfg=cfg,
        sec_ctxs=sec_ctxs,
        slot_buses=slot_buses,
        slot_roles=slot_roles,
        slot_ducks=slot_ducks,
        reverb_send=reverb_send,
        delay_send=delay_send,
        kick_triggers=sorted(set(kick_triggers)),
        exact_loop_samples=exact_loop_samples,
        total_samples=total_samples,
        has_seamless_loop=has_seamless_loop,
    )

    # Map dynamic `visual.telemetry_slots` (4 slots) -> standard telemetry dict keys so renderer & HUD stay 100% seamless!
    vis_cfg = cfg.get("visual") or {}
    raw_tslots = vis_cfg.get("telemetry_slots")
    if isinstance(raw_tslots, dict):
        t_slots = [
            str(raw_tslots.get("kick") or "kick"),
            str(raw_tslots.get("bass") or "bass"),
            str(raw_tslots.get("acid") or "screech"),
            str(raw_tslots.get("lead") or "anthem"),
        ]
    elif isinstance(raw_tslots, (list, tuple)) and raw_tslots:
        t_slots = [str(x) for x in raw_tslots[:4]]
    else:
        t_slots = list(rack_cfg.keys())[:4]
    while len(t_slots) < 4:
        t_slots.append("fx")
    z = np.zeros((len(mastered_yt), 2), dtype=np.float64)

    def _get_post(sname: str) -> np.ndarray:
        arr = post_slots.get(sname)
        return arr if arr is not None else z

    # Deterministic 4-slot telemetry routing (ZERO fake-meter bleed!):
    #   - Slot 2 (`bass` / `PIANO` / `KOPUZ`): routes break slot ONLY when active & `bass` is absent (both Breakdown & Build 2!).
    #   - Slot 3 (`screech` / `dombra`): strictly slot 3 ONLY (reads 0.0 during Breakdown — NEVER bleeds break slot!).
    slot3_sig = _get_post(t_slots[2]).copy()
    bass_sig = _get_post(t_slots[1]).copy()
    brk_slot_name = next((s for s, r in slot_roles.items() if r == "break" and s in post_slots), "piano" if "piano" in post_slots else None)
    if brk_slot_name and brk_slot_name in post_slots:
        for sec in sec_ctxs:
            if brk_slot_name in sec.active_slots and t_slots[1] not in sec.active_slots:
                s0_p, s1_p = sec.start_sample, min(len(bass_sig), sec.end_sample)
                if s1_p > s0_p:
                    bass_sig[s0_p:s1_p] += _get_post(brk_slot_name)[s0_p:s1_p]

    stems_for_tel = {
        "kick": _get_post(t_slots[0]),
        "bass": bass_sig,
        "acid": slot3_sig,
        "lead": _get_post(t_slots[3]),
        "drums": _get_post("drums") if "drums" in post_slots else _get_post(t_slots[2]),
    }

    slot_labels = []
    for sname in t_slots[:4]:
        rc = rack_cfg.get(sname) or {}
        if rc.get("label"):
            slot_labels.append(str(rc["label"]).upper())
        elif rc.get("module"):
            slot_labels.append(get_module(str(rc["module"])).default_label)
        else:
            slot_labels.append(sname.upper())

    code_events = build_rack_hud_events(cfg, sec_ctxs, rack_cfg, is_short=is_short)

    return (
        mastered_yt,
        mastered_stream,
        stems_for_tel,
        sections_meta,
        code_events,
        bar_trigger_masks,
        cutoff_curve[:len(mastered_yt)],
        q_curve[:len(mastered_yt)],
        fakeout_mask[:len(mastered_yt)],
        drop2_mask[:len(mastered_yt)],
        slot_labels,
    )


def render_rack_track(
    cfg: Dict[str, Any],
    out_dir: Path,
    render_short: bool = True,
    preview_bars: int | None = None,
) -> Dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "track_resolved.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    sections_cfg = list(cfg["sections"])
    if preview_bars is not None:
        sliced = []
        rem = preview_bars
        for s in sections_cfg:
            if rem <= 0:
                break
            take = min(rem, int(s["bars"]))
            sliced.append({**s, "bars": take})
            rem -= take
        sections_cfg = sliced

    m_cfg = cfg.get("mastering") or {}
    target_lufs = float(m_cfg.get("target_lufs") if m_cfg.get("target_lufs") is not None else cfg.get("target_lufs", -9.0))

    # 1. Render Long Master
    (
        long_yt, long_stream, long_stems, long_secs, long_code,
        long_masks, long_cut, long_q, long_fk, long_d2, slot_labels,
    ) = _render_rack_sequence(cfg, sections_cfg, is_short=False)

    long_paths = export_masters(
        long_yt, out_dir, stem_name="long_master", sr=SR,
        write_streaming_44k=True, write_mp3=True, streaming_stereo_48k=long_stream,
    )
    qc_report = run_audio_qc(long_paths["wav_48k24b"], strict=True, target_lufs=target_lufs)

    long_tel, _ = _extract_telemetry(
        long_stems, long_yt, float(cfg["bpm"]), long_secs, long_masks,
        long_cut, long_q, long_fk, long_d2, len(long_yt),
    )
    tel_path = out_dir / "telemetry_long.npz"
    np.savez_compressed(str(tel_path), **long_tel)

    code_path = out_dir / "code_events_long.json"
    code_path.write_text(
        json.dumps(
            {
                "engine": "v6_modular_rack",
                "slot_labels": slot_labels,
                "measured_qc": qc_report,
                "sections": long_secs,
                "events": long_code,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    chapters_path = out_dir / "chapters.txt"
    sw_m = str(((cfg.get("rack") or {}).get("kick") or {}).get("switch_module") or "").lower()
    sw_chap_lbl = str(cfg.get("climax_chapter_label") or ("Horde Gallop Climax" if "gallop" in sw_m else "Zaag-Kick Climax"))
    chapters_path.write_text(format_chapters_from_timeline(long_secs, float(cfg["bpm"]), kick_switch_label=sw_chap_lbl), encoding="utf-8")

    # Export PEP 562 lazy standalone script immediately
    snippet_src = export_rack_standalone_script(cfg)
    (out_dir / "synth_snippet.py").write_text(snippet_src, encoding="utf-8")

    result: Dict[str, Any] = {
        "config": cfg,
        "long_paths": long_paths,
        "telemetry_long": str(tel_path),
        "code_events_long": str(code_path),
        "chapters": str(chapters_path),
        "qc": qc_report,
    }

    # 2. Render Short Hook
    if render_short:
        short_secs_cfg = cfg.get("short_sections") or sections_cfg[:4]
        (
            short_yt, _, short_stems, short_secs, short_code,
            short_masks, short_cut, short_q, short_fk, short_d2, short_slot_labels,
        ) = _render_rack_sequence(cfg, short_secs_cfg, is_short=True)
        short_paths = export_masters(short_yt, out_dir, stem_name="short_hook", sr=SR, write_streaming_44k=False, write_mp3=False)
        short_qc = run_audio_qc(short_paths["wav_48k24b"], strict=True, target_lufs=target_lufs)
        short_tel, _ = _extract_telemetry(
            short_stems, short_yt, float(cfg["bpm"]), short_secs, short_masks,
            short_cut, short_q, short_fk, short_d2, len(short_yt),
        )
        short_tel_path = out_dir / "telemetry_short.npz"
        np.savez_compressed(str(short_tel_path), **short_tel)
        short_code_path = out_dir / "code_events_short.json"
        short_code_path.write_text(
            json.dumps(
                {
                    "engine": "v6_modular_rack",
                    "slot_labels": short_slot_labels,
                    "measured_qc": short_qc,
                    "sections": short_secs,
                    "events": short_code,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        result["short_paths"] = short_paths
        result["telemetry_short"] = str(short_tel_path)
        result["code_events_short"] = str(short_code_path)
        result["short_qc"] = short_qc

    return result
