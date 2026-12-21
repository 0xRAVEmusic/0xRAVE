"""
0xRAVE v6.0 Freeform Section Timeline & Automatic Chapter/Milestone Truth Generator.
Every chapter timestamp, cutout duration, fakeout bar, and kick-switch bar is derived from
ONE single source of truth (`build_timeline()`), eliminating metadata-vs-audio drift forever!
"""
from typing import Any, Dict, List, Tuple
import numpy as np

from .registry import SectionRenderContext


def build_timeline(
    sections_cfg: List[Dict[str, Any]],
    bpm: float,
    sr: int = 48000,
    is_short: bool = False,
) -> Tuple[List[SectionRenderContext], List[Dict[str, Any]], int, int]:
    """
    Build sample-accurate section contexts + JSON-serializable sections_meta + exact_loop_samples + total_bars.
    """
    beat_dur = 60.0 / float(bpm)
    bar_dur = beat_dur * 4.0
    sec_ctxs: List[SectionRenderContext] = []
    sections_meta: List[Dict[str, Any]] = []

    cur_bar = 0
    drop_seen = 0
    for raw in sections_cfg:
        name = str(raw["name"])
        lname = name.lower()
        n_bars = int(raw["bars"])
        start_sec = cur_bar * bar_dur
        end_sec = (cur_bar + n_bars) * bar_dur
        s0 = int(round(start_sec * sr))
        s1 = int(round(end_sec * sr))

        active_slots = list(raw.get("use") or raw.get("layers") or [])
        energy = float(raw.get("energy", 1.0 if "drop" in lname else 0.85))
        c_pair = raw.get("cutoff")
        if c_pair and len(c_pair) >= 2:
            c0, c1 = float(c_pair[0]), float(c_pair[1])
        else:
            c0 = float(raw.get("cutoff_start", 600.0))
            c1 = float(raw.get("cutoff_end", 1800.0))
        res_q = 0.71  # Exact 4th-order Butterworth Q (1/sqrt(2)) matching standalone sweep_lpf() & events[].q

        is_drop = ("drop" in lname or "layer_04" in lname or energy >= 0.98) and ("build" not in lname and "break" not in lname)
        if is_drop:
            drop_seen += 1
        is_drop2 = is_drop and (drop_seen >= 2 or "drop_2" in lname or "drop_02" in lname or "peak" in lname or "overload" in lname or is_short)
        is_break = "break" in lname or "vault" in lname or "void" in lname
        is_build = ("build" in lname or "surge" in lname or "layer_03" in lname) and not is_drop
        is_outro = "outro" in lname or "shutdown" in lname or "cooldown" in lname

        vac_beats = int(raw.get("vacuum_beats") or raw.get("vacuum_last_beats") or 0)
        cutout_bar = raw.get("cutout_bar")
        cutout_bars = int(raw.get("cutout_bars", 1))
        fakeout_bar = raw.get("fakeout_bar") if raw.get("fakeout_bar") is not None else raw.get("kick_fakeout_bar")
        kick_switch_after = raw.get("kick_switch_after")
        riser_last_bars = int(raw.get("riser_last_bars") or (4 if raw.get("riser") else 0))
        fade_last_bars = int(raw.get("fade_last_bars") or (4 if is_outro else 0))

        ctx = SectionRenderContext(
            name=name,
            start_bar=cur_bar,
            n_bars=n_bars,
            start_sample=s0,
            end_sample=s1,
            energy=energy,
            cutoff_start=c0,
            cutoff_end=c1,
            res_q=res_q,
            active_slots=active_slots,
            vacuum_beats=vac_beats,
            cutout_bar=int(cutout_bar) if cutout_bar is not None else None,
            cutout_bars=cutout_bars,
            fakeout_bar=int(fakeout_bar) if fakeout_bar is not None else None,
            kick_switch_after=int(kick_switch_after) if kick_switch_after is not None else None,
            hpf_sweep=raw.get("hpf_sweep", False),
            riser_last_bars=riser_last_bars,
            fade_last_bars=fade_last_bars,
            is_drop=is_drop,
            is_drop2=is_drop2,
            is_break=is_break,
            is_build=is_build,
            is_outro=is_outro,
            extra=dict(raw),
        )
        sec_ctxs.append(ctx)

        meta_layers = [s for s in active_slots if not (is_drop and s == "fx")]
        is_unfiltered_short_l1 = bool(is_short and "layer_01" in lname)
        sections_meta.append({
            "name": name,
            "chapter_label": raw.get("chapter_label"),
            "start_bar": cur_bar,
            "bars": n_bars,
            "start_sec": round(start_sec, 4),
            "end_sec": round(end_sec, 4),
            "energy": energy,
            "cutoff_start": None if is_unfiltered_short_l1 else c0,
            "cutoff_end": None if is_unfiltered_short_l1 else c1,
            "res_q": round(res_q, 2),
            "layers": meta_layers,
            "cutout_bar": ctx.cutout_bar,
            "cutout_bars": ctx.cutout_bars,
            "kick_fakeout_bar": ctx.fakeout_bar,
            "kick_switch_after": ctx.kick_switch_after,
            "vacuum_beats": vac_beats,
            "seamless_loop": bool(raw.get("seamless_loop", False)),
        })
        cur_bar += n_bars

    exact_loop_samples = int(round(cur_bar * bar_dur * sr))
    return sec_ctxs, sections_meta, exact_loop_samples, cur_bar


def format_chapters_from_timeline(
    sections_meta: List[Dict[str, Any]],
    bpm: float,
    kick_switch_label: str = "Zaag-Kick Climax",
) -> str:
    """Auto-generate 100% timeline-truthful YouTube chapters (ZERO manual timestamp drift!)."""
    bar_dur = (60.0 / float(bpm)) * 4.0
    lines: List[str] = []
    for s in sections_meta:
        raw_lbl = s.get("chapter_label")
        if raw_lbl == "" or raw_lbl is False:
            continue
        t_rnd = int(np.round(float(s["start_sec"])))
        lbl = raw_lbl or s["name"].replace("_", " ").title()
        lines.append(f"{t_rnd // 60:02d}:{t_rnd % 60:02d} {lbl}")
        fk = s.get("kick_fakeout_bar")
        ksw = s.get("kick_switch_after")
        if fk is not None:
            fk_t = int(np.round(float(s["start_sec"]) + int(fk) * bar_dur))
            fk_lbl = f"Fakeout Cut → {kick_switch_label}" if ksw is not None else "Fakeout Cut → Final Drop"
            lines.append(f"{fk_t // 60:02d}:{fk_t % 60:02d} {fk_lbl}")
        elif ksw is not None:
            sw_t = int(np.round(float(s["start_sec"]) + int(ksw) * bar_dur))
            lines.append(f"{sw_t // 60:02d}:{sw_t % 60:02d} {kick_switch_label}")
    return "\n".join(lines) + "\n"
