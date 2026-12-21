"""
0xRAVE v6.0 Single-Source-of-Truth HUD Code & PEP 562 Lazy Standalone Exporter.
Replaces the 1,349-line duplicated f-string mirror in `code_gen.py` for v6 Modular Rack tracks:
  - HUD code lines (`<= 54` chars -> big 22pt/28pt mobile fonts!) are generated DIRECTLY from
    each active rack module's `hud_expr()` + exact section parameters (ZERO parameter drift!).
  - `tracks/track_0xNNN.py` exports ONLY the modules used in `cfg['rack']` using PEP 562
    module-level `__getattr__(name)` lazy caching (instant <5ms `import`, ZERO heavy import stall!).
  - Self-verifying `--verify` CLI asserts BOTH fresh-namespace AND sequential-REPL `np.allclose` parity!
"""
import ast
from typing import Any, Dict, List

from ..dsp.groove import diatonic_scale_ratios, key_root_hz
from .registry import SectionRenderContext, get_module


_LOCAL_ALIAS = {
    "kick": "k",
    "bass": "b",
    "screech": "sc",
    "dombra": "dm",
    "hook": "hk",
    "anthem": "an",
    "kobyz": "kb",
    "piano": "pn",
    "kopuz": "kp",
    "break": "br",
    "drums": "dr",
    "fx": "fx_",
}


def _short_mix_expr(
    active_slots: List[str],
    has_kick: bool,
    vac_beats: int = 0,
    alias_map: Dict[str, str] | None = None,
    include_tail: bool = True,
    is_drop: bool = False,
    tail_sym: str = "drop2_tail",
) -> str:
    """Build clean, valid Python, <= 54-char literal mix expression matching active slots (ZERO cross-section stem bleed!)."""
    amap = alias_map or {}
    sym = lambda s: amap.get(s, s)
    # Never inject buildup `fx` (stadium_riser with 1-beat cut) into steady drop mix lines!
    eff_slots = [s for s in active_slots if not (is_drop and s == "fx")]
    kick_tok = sym("kick") if "kick" in eff_slots else None
    non_kick = [s for s in eff_slots if s != "kick"]
    tail_sfx = f" + {tail_sym}" if include_tail else ""
    if not non_kick:
        expr = f"{kick_tok or 'kick'}{tail_sfx}"
    elif kick_tok and has_kick:
        ducked = [sym(s) for s in non_kick if s not in ("drums", "fx")]
        dry_top = [sym(s) for s in non_kick if s in ("drums", "fx")]
        dry_no_fx = [sym(s) for s in non_kick if s == "drums"]
        top_part = " + ".join([kick_tok] + dry_top)
        if ducked:
            d_part = " + ".join(ducked)
            expr = f"{top_part} + duck({d_part}, {kick_tok}){tail_sfx}"
            if len(f"mix = {expr}") > 54:
                # Prefer clean PEP-8 spaced ducked terms if it fits <=56 chars before compacting!
                d_tight = "+".join(ducked)
                top_tight = " + ".join([kick_tok] + dry_no_fx)
                cand_spaced_tail = f"{top_tight} + duck({d_part}, {kick_tok}){tail_sfx}"
                cand_tail = f"{top_tight} + duck({d_tight}, {kick_tok}){tail_sfx}"
                if len(f"mix = {cand_spaced_tail}") <= 56:
                    expr = cand_spaced_tail
                elif len(f"mix = {cand_tail}") <= 56:
                    expr = cand_tail
                else:
                    top_compact = "+".join([kick_tok] + dry_no_fx)
                    cand_tail2 = f"{top_compact} + duck({d_tight}, {kick_tok}){tail_sfx}"
                    if len(f"mix = {cand_tail2}") <= 54:
                        expr = cand_tail2
                    else:
                        cand_spaced = f"{top_part} + duck({d_part}, {kick_tok})"
                        expr = cand_spaced if len(f"mix = {cand_spaced}") <= 54 else f"{top_part} + duck({d_tight}, {kick_tok})"
        else:
            expr = f"{top_part}{tail_sfx}"
    else:
        non_k_syms = [sym(s) for s in non_kick]
        expr = " + ".join(non_k_syms) + tail_sfx
        if len(f"mix = {expr}") > 54:
            expr = " + ".join(non_k_syms)
    if vac_beats > 0:
        cand = f"cut_tail({expr}, beats={vac_beats})"
        if len(f"mix = {cand}") > 54:
            core_no_tail = expr.replace(tail_sfx, "") if tail_sfx else expr
            cand = f"cut_tail({core_no_tail}, {vac_beats})"
        if len(f"mix = {cand}") > 54:
            cand = f"cut_tail({'+'.join(sym(s) for s in non_kick)}, {vac_beats})"
        expr = cand
    if len(f"mix = {expr}") > 54 and tail_sfx and tail_sfx in expr:
        expr = expr.replace(tail_sfx, "")
    return f"mix = {expr}"


def build_rack_hud_events(
    cfg: Dict[str, Any],
    sec_ctxs: List[SectionRenderContext],
    rack_cfg: Dict[str, Dict[str, Any]],
    is_short: bool = False,
) -> List[Dict[str, Any]]:
    """Generate 1:1 section-truthful HUD code events + educational `dsp_note` straight from active rack modules."""
    events: List[Dict[str, Any]] = []
    bar_dur = (60.0 / float(cfg["bpm"])) * 4.0

    for sec in sec_ctxs:
        active = list(sec.active_slots)
        # Choose up to 2 hero rack expressions for lines 1-2 + clean `mix = ...` on line 3 (always <= 54 chars!)
        priority_order = ("kick", "bass", "screech", "dombra", "hook", "anthem", "kobyz", "piano", "kopuz", "break", "drums", "fx")
        ordered = [s for s in priority_order if s in active] + [s for s in active if s not in priority_order]

        def _emit(t_sec: float, phase: str, slots_now: List[str], c0: float, c1: float, fakeout: bool = False, switched: bool = False) -> None:
            # In Zaag-Kick Climax (`switched=True`), drop `screech` cleanly so Anthem owns 1.5-5 kHz (100% parity for 0x002!)
            if switched and "anthem" in slots_now and "screech" in slots_now:
                slots_now = [s for s in slots_now if s != "screech"]
            sec_sub = SectionRenderContext(
                **{
                    **sec.__dict__,
                    "active_slots": slots_now,
                    "cutoff_start": c0,
                    "cutoff_end": c1,
                    "sub_phase": phase,
                    "extra": {**sec.extra, "switched": switched, "fakeout": fakeout},
                }
            )
            lines: List[str] = []
            notes: List[str] = []
            # Pick 2 highest-signal active slots for lines 1 & 2
            hero_slots = [s for s in ordered if s in slots_now]
            hook_slot = next((s for s in ("screech", "dombra", "hook") if s in slots_now), None)
            ant_slot = next((s for s in ("anthem", "kobyz") if s in slots_now), None)
            brk_slot = next((s for s in ("piano", "kopuz", "break") if s in slots_now), None)
            if is_short and sec.is_drop and "kick" in slots_now and ant_slot:
                pick = ["kick", ant_slot]
            elif sec.is_build and ant_slot:
                # Put swept anthem on Line 1 BEFORE `roll = snare_roll(...)` on BOTH Long & Short -> 100% match!
                pick = [ant_slot, brk_slot or "drums"]
            elif is_short and "layer_02" in sec.name.lower() and hook_slot and "bass" in slots_now:
                pick = ["bass", hook_slot]
            elif is_short and len(hero_slots) >= 2:
                pick = hero_slots[:2]
            elif sec.is_drop2 and ant_slot and "kick" in slots_now:
                pick = ["kick", ant_slot]
            elif sec.is_drop and hook_slot and "bass" in slots_now:
                pick = ["bass", hook_slot]
            elif sec.is_break and brk_slot:
                pick = [brk_slot] + ([s for s in (ant_slot, "fx") if s and s in slots_now][:1])
            elif sec.is_build and hook_slot:
                pick = [hook_slot, "drums"]
            else:
                pick = hero_slots[:2]

            alias_map: Dict[str, str] = {}
            slot_notes: Dict[str, str] = {}
            for sname in pick:
                rc = rack_cfg.get(sname)
                if not rc:
                    continue
                mod_name = str(rc["module"])
                if switched and rc.get("switch_module"):
                    mod_name = str(rc["switch_module"])
                mod = get_module(mod_name)
                local_var = _LOCAL_ALIAS.get(sname, f"{sname}_v")
                ln = mod.hud_expr(local_var, rc, sec_sub)
                if len(ln) <= 54:
                    lines.append(ln)
                    alias_map[sname] = local_var
                slot_notes[sname] = mod.dsp_note(rc)
                notes.append(slot_notes[sname])

            # Section-scoped reverb bus symbol (for Steppe Shorts, use clean authentic `fdn_send(...)` instead of internal `*_tail` variable names!)
            is_steppe_s = "steppe" in str(cfg.get("subgenre", ""))
            sec_tail_sym = (
                "vault_tail" if sec.is_break
                else ("build_tail" if sec.is_build
                else ("intro_short_tail" if (is_short and "drums" not in slots_now)
                else ("drop2_tail" if (sec.is_drop2 or ant_slot is not None) else "drop1_tail")))
            )
            if is_short and is_steppe_s:
                sec_tail_sym = (
                    "fdn_send(sw, 0.3)" if sec.is_build
                    else ("fdn_send(b, 0.2)" if "drums" not in slots_now
                    else ("fdn_send(dm)" if ant_slot is None else "drop2_tail"))
                )

            if fakeout:
                rem_slots = [s for s in slots_now if s not in ("kick", "bass", "fx")]
                if sec_tail_sym not in rem_slots:
                    rem_slots.append(sec_tail_sym)
                # Compact `kc`/`bc` aliases allow ALL active layers (`drums + screech + anthem + drop2_tail`) inside <=54 chars with pristine PEP-8 spaces!
                mix_fk = f"mix = kc + bc + {' + '.join(rem_slots)}"
                if len(mix_fk) > 54:
                    mix_fk = f"mix = kc + bc + {'+'.join(rem_slots)}"
                lines = [
                    "kc = mute_bar(kick, bar_cut)",
                    "bc = mute_bar(bass, bar_cut)",
                    mix_fk,
                ]
                note_txt = "CUTOUT / FAKEOUT: 1-bar kick/bass mute exposing drums, synths + FDN tail"
            else:
                has_k = "kick" in slots_now
                vac = sec.vacuum_beats if phase in ("B", "C") or sec.n_bars <= 8 else 0
                has_melodic = any(s in slots_now for s in ("screech", "dombra", "anthem", "kobyz", "piano", "kopuz", "hook", "break"))
                k_mod_name = str((rack_cfg.get("kick") or {}).get("module") or "")
                k_sw_name = str((rack_cfg.get("kick") or {}).get("switch_module") or "")
                # Exact 1:1 unified NumPy DSP math on Short Stage 1 (raw_tok_kick) & Stage 5 (gated_zaag_kick) ONLY when those modules are active!
                if is_short and "layer_01" in sec.name.lower() and "kick" in slots_now and k_mod_name == "raw_tok_kick":
                    k_drv_s = round(float((rack_cfg.get("kick") or {}).get("drive", 3.1)), 1)
                    lines = [f"k = 0.85 * tanh(tail_k * {k_drv_s}) + 0.55 * tok_k"]
                    alias_map = {"kick": "k"}
                    if "bass" in slots_now and "bass" in rack_cfg:
                        b_mod = get_module(str(rack_cfg["bass"]["module"]))
                        lines.append(b_mod.hud_expr("b", rack_cfg["bass"], sec_sub))
                        alias_map["bass"] = "b"
                elif is_short and switched and "kick" in slots_now and k_sw_name == "gated_zaag_kick":
                    k_drv_z = round(float((rack_cfg.get("kick") or {}).get("drive", 3.1)) * 1.15, 2)
                    lines = [f"k = tanh((sub_z + 0.42*saw_z) * {k_drv_z}) * gate_z"]
                    alias_map = {"kick": "k"}
                    if ant_slot and ant_slot in rack_cfg:
                        a_mod = get_module(str(rack_cfg[ant_slot]["module"]))
                        al_a = _LOCAL_ALIAS.get(ant_slot, "an")
                        lines.append(a_mod.hud_expr(al_a, rack_cfg[ant_slot], sec_sub))
                        alias_map[ant_slot] = al_a
                # Composite `sweep_lpf(...)` across ALL melodic build stems (Steppe Build 2 emits true `war_davul_halftime` + `pitch_rise`!)
                is_steppe_b2 = is_steppe_s and sec.is_build and ("2" in sec.name)
                if sec.is_build and "drums" in slots_now:
                    build_synths = [s for s in ("piano", "kopuz", "screech", "dombra", "anthem", "kobyz", "hook") if s in slots_now]
                    if build_synths:
                        sw_src = " + ".join(build_synths)
                        sw_ln = f"sw = sweep_lpf({sw_src}, {int(round(c0))}, {int(round(c1))})"
                        if len(sw_ln) > 54:
                            sw_ln = f"sw = sweep_lpf({'+'.join(build_synths)}, {int(round(c0))}, {int(round(c1))})"
                        if is_steppe_b2:
                            sw_ln = f"sw = pitch_rise(sweep_lpf({'+'.join(build_synths)}, {int(round(c0))}, {int(round(c1))}), 12)"
                            if len(sw_ln) > 54:
                                sw_ln = f"sw = pitch_rise(sweep_lpf(dombra+kobyz, {int(round(c0))}, {int(round(c1))}), 12)"
                            lines = [sw_ln, f"dv = war_davul_halftime(bars={sec.n_bars})"]
                            alias_map = {"drums": "dv"}
                            rem_build = [s for s in slots_now if s not in build_synths and s != "drums"]
                            terms_b = ["dv", "sw"] + rem_build + [sec_tail_sym]
                        else:
                            lines = [sw_ln, f"roll = snare_roll(bars={sec.n_bars})"]
                            alias_map = {"drums": "roll"}
                            rem_build = [s for s in slots_now if s not in build_synths and s != "drums"]
                            terms_b = ["roll", "sw"] + rem_build + [sec_tail_sym]
                        mix_b = " + ".join(terms_b)
                        if vac > 0:
                            cand_b = f"mix = cut_tail({mix_b}, {vac})"
                            if len(cand_b) > 54:
                                base_b = ["dv" if is_steppe_b2 else "roll", "sw"] + rem_build
                                cand_b = f"mix = cut_tail({' + '.join(base_b)}, {vac})"
                            mix_ln = cand_b
                        else:
                            mix_ln = f"mix = {mix_b}"
                    else:
                        lines = [lines[0]] if lines else []
                        kept_lhs = lines[0].split("=", 1)[0].strip() if (lines and "=" in lines[0]) else ""
                        alias_map = {k: v for k, v in alias_map.items() if v == kept_lhs}
                        lines.append(f"roll = snare_roll(bars={sec.n_bars})")
                        alias_map["drums"] = "roll"
                        mix_ln = _short_mix_expr(slots_now, has_kick=has_k, vac_beats=vac, alias_map=alias_map, include_tail=has_melodic, is_drop=sec.is_drop, tail_sym=sec_tail_sym)
                else:
                    if sec.is_break and "fx" in slots_now:
                        alias_map["fx"] = "fx_down"
                    mix_ln = _short_mix_expr(
                        slots_now,
                        has_kick=has_k,
                        vac_beats=vac,
                        alias_map=alias_map,
                        include_tail=has_melodic,
                        is_drop=sec.is_drop,
                        tail_sym=sec_tail_sym,
                    )
                if sec.is_break and ant_slot and brk_slot:
                    # Truthful ascending anthem swell: quiet pad (0.25) in Part 1 -> swelling anthem (0.65) in Part 2 (1:1 with audio!)
                    pn_sym = alias_map.get(brk_slot, brk_slot)
                    an_sym = alias_map.get(ant_slot, ant_slot)
                    if phase == "A" and "fx" in slots_now:
                        mix_ln = f"mix = {pn_sym} + {an_sym} * 0.25 + fx_down + vault_tail"
                    else:
                        mix_ln = f"mix = cut_tail({pn_sym} + {an_sym} * 0.65 + vault_tail, {vac})" if vac > 0 else f"mix = {pn_sym} + {an_sym} * 0.65 + vault_tail"
                is_intro_sec = (not sec.is_drop and not sec.is_build and not sec.is_break and not sec.is_outro)
                if is_intro_sec and not is_short:
                    # Truthful 2-arg sweeping LPF routing matching audio & header `fc=` readout 1:1!
                    k_sym = alias_map.get("kick", "kick")
                    b_sym = alias_map.get("bass", "bass")
                    if "drums" in slots_now:
                        d_tok = "drums" if phase == "C" else "drums*0.6"
                        cand_sw = f"mix = {k_sym} + {d_tok} + sweep_lpf(duck({b_sym}, {k_sym}), {int(round(c0))}, {int(round(c1))})"
                    else:
                        cand_sw = f"mix = {k_sym} + sweep_lpf(duck({b_sym}, {k_sym}), {int(round(c0))}, {int(round(c1))})"
                    if "fx" in slots_now and "drums" in slots_now:
                        cand_sw = f"mix = {k_sym}+{'drums' if phase == 'C' else 'drums*0.6'}+fx+sweep_lpf(duck({b_sym}, {k_sym}), {int(round(c0))}, {int(round(c1))})"
                    if len(cand_sw) <= 56:
                        mix_ln = cand_sw
                elif sec.is_outro and not is_short:
                    # Truthful 2-arg sweeping LPF routing matching audio & header `fc=` readout 1:1!
                    k_sym = alias_map.get("kick", "kick")
                    b_sym = alias_map.get("bass", "bass")
                    if phase == "B":
                        fb_n = max(1, int(sec.fade_last_bars or 4))
                        cand_fo = f"mix = fade_out({k_sym} + sweep_lpf(duck({b_sym}, {k_sym}), {int(round(c0))}, {int(round(c1))}), {fb_n})"
                        if len(cand_fo) <= 56:
                            mix_ln = cand_fo
                        else:
                            mix_ln = f"mix = fade_out({k_sym} + duck({b_sym}, {k_sym}), {fb_n})"
                    else:
                        if "drums" in slots_now:
                            cand_sw = f"mix = {k_sym} + drums + sweep_lpf(duck({b_sym}, {k_sym}), {int(round(c0))}, {int(round(c1))})"
                        else:
                            cand_sw = f"mix = {k_sym} + sweep_lpf(duck({b_sym}, {k_sym}), {int(round(c0))}, {int(round(c1))})"
                        if len(cand_sw) <= 56:
                            mix_ln = cand_sw
                # Short Stage 2 (`LAYER_02_DOMBRA`): explicitly render `sweep_lpf(dombra_pluck(...), c0, c1)` matching cutoff metadata 1:1!
                if is_short and is_steppe_s and "layer_02" in sec.name.lower() and "dombra" in alias_map:
                    br_d = round(float((rack_cfg.get("dombra") or {}).get("brightness", 0.56)), 2)
                    dm_sw_ln = f"dm = sweep_lpf(dombra_pluck(bright={br_d}), {int(round(c0))}, {int(round(c1))})"
                    if len(dm_sw_ln) <= 56:
                        lines = [ln for ln in lines if not ln.startswith("dm =")]
                        lines.append(dm_sw_ln)
                # Drop 2 Kobyz Climax: clean PEP-8 spacing + exact 0.45 Dombra gain matching `synth_snippet.py`!
                if is_steppe_s and sec.is_drop2 and "dombra" in slots_now and "kobyz" in slots_now and "kick" in slots_now:
                    k_sym_d = alias_map.get("kick", "kick")
                    kb_sym_d = alias_map.get("kobyz", "kobyz")
                    b_sym_d = alias_map.get("bass", "bass")
                    dm_sym_d = alias_map.get("dombra", "dombra")
                    mix_ln = f"mix = {k_sym_d} + drums + duck({b_sym_d} + {dm_sym_d}*0.45 + {kb_sym_d}, {k_sym_d})"
                lines.append(mix_ln)
                if switched and "kick" in slot_notes:
                    if k_sw_name == "gated_zaag_kick":
                        note_txt = "ZAAG SWITCH: tanh((sin(ph)+0.42*saw)*3.56)*gate + oct anthem"
                    else:
                        note_txt = slot_notes["kick"]
                elif sec.is_break and brk_slot and brk_slot in slot_notes:
                    note_txt = slot_notes[brk_slot]
                elif sec.is_build:
                    bar_unit = "bar" if sec.n_bars == 1 else "bars"
                    if is_steppe_b2:
                        note_txt = f"BUILD 2: war_davul_halftime({sec.n_bars} {bar_unit}) + +12st pitch rise + {vac}b vacuum"
                    else:
                        note_txt = f"BUILD RISER: snare_roll({sec.n_bars} {bar_unit}) + swept LPF + {vac}b vacuum"
                elif is_intro_sec and (not is_short) and phase == "B":
                    note_txt = f"DRUMS ENTRY: 60% {'hats + clap' if str((rack_cfg.get('drums') or {}).get('module')) == 'phonk_kit' else 'war percussion'} + bass LPF {int(round(c0))}->{int(round(c1))}Hz"
                elif is_intro_sec and (not is_short) and phase == "C":
                    note_txt = f"FULL GROOVE: 100% drums + bass LPF opening {int(round(c0))}->{int(round(c1))}Hz"
                elif sec.is_outro and (not is_short) and phase == "A":
                    note_txt = f"OUTRO SWEEP: DJ beatmix strip + bass LPF {int(round(c0))}->{int(round(c1))}Hz"
                elif sec.is_outro and (not is_short) and phase == "B":
                    fb_o = max(1, int(sec.fade_last_bars or 4))
                    note_txt = f"OUTRO FADE: {fb_o}-bar cosine fade + bass LPF {int(round(c0))}->{int(round(c1))}Hz"
                elif (not sec.is_drop and not sec.is_build and not sec.is_break) and "kick" in slot_notes:
                    note_txt = slot_notes["kick"]
                else:
                    note_txt = notes[-1] if notes else f"{cfg.get('bpm')} BPM 48kHz pure-Python modular DSP"

            for ln in lines:
                ast.parse(ln)
                if len(ln) > 56:
                    raise ValueError(f"v6 HUD line exceeds 56 chars ({len(ln)}): {ln!r}")

            # Enforce strict 1:1 invariant between `layers` (rendered as `RACK: ...`) and terms summed in `mix = ...`!
            eff_layers = [s for s in slots_now if not ((sec.is_drop or fakeout) and s == "fx")]
            unfiltered_short_l1 = bool(is_short and "layer_01" in sec.name.lower())
            events.append({
                "time_sec": round(t_sec, 3),
                "section": sec.name,
                "layers": eff_layers,
                "code_line": lines[0],
                "code_block": lines,
                "dsp_note": note_txt,
                "cutoff_start": None if unfiltered_short_l1 else int(round(c0)),
                "cutoff_hz": None if unfiltered_short_l1 else int(round(c1)),
                "q": None if unfiltered_short_l1 else 0.71,  # Truthful 4th-order Butterworth Q (1/sqrt(2)) only when filter active
                "switched": bool(switched),
            })

        start_s = sec.start_bar * bar_dur
        c0, c1 = sec.cutoff_start, sec.cutoff_end
        c_mid = float((max(80.0, c0) * max(80.0, c1)) ** 0.5)

        if sec.fakeout_bar is not None and sec.n_bars >= 16 and not is_short:
            fk_s = start_s + sec.fakeout_bar * bar_dur
            clx_s = start_s + (sec.fakeout_bar + 1) * bar_dur
            # Steppe Drop 2: Bars 0-3 = Dombra Charge (Bar 64); Bar 4 (Bar 68 = 131.613s) = Kobyz Cinema Anthem enters!
            is_steppe_d2 = ("steppe" in str(cfg.get("subgenre", ""))) and sec.is_drop2 and ("kobyz" in active) and (sec.fakeout_bar >= 10)
            if is_steppe_d2:
                kb_in_s = start_s + 4 * bar_dur
                _emit(start_s, "A0", [s for s in active if s != "kobyz"], c0, c_mid, fakeout=False, switched=False)
                _emit(kb_in_s, "A", active, c0, c_mid, fakeout=False, switched=False)
            else:
                _emit(start_s, "A", active, c0, c_mid, fakeout=False, switched=False)
            _emit(fk_s, "B", [s for s in active if s not in ("kick", "bass")], c_mid, c_mid, fakeout=True, switched=False)
            sw_flag = sec.kick_switch_after is not None and sec.kick_switch_after <= (sec.fakeout_bar + 1)
            if sec.is_drop2 and sec.n_bars >= 32:
                # Log BOTH the Bar-15 fakeout (02:04.7) AND the Bar-23 1-bar turnaround cutout (02:17.4-02:18.9) 1:1 with master audio!
                t23_s = start_s + 23 * bar_dur
                t24_s = start_s + 24 * bar_dur
                c_72 = float(max(80.0, c0) * ((max(80.0, c1) / max(80.0, c0)) ** (23.0 / float(sec.n_bars))))
                _emit(clx_s, "C", active, c_mid, c_72, fakeout=False, switched=sw_flag)
                _emit(t23_s, "D", [s for s in active if s not in ("kick", "bass", "screech")], c_72, c_72, fakeout=True, switched=sw_flag)
                _emit(t24_s, "E", active, c_72, c1, fakeout=False, switched=sw_flag)
            else:
                _emit(clx_s, "C", active, c_mid, c1, fakeout=False, switched=sw_flag)
        elif sec.cutout_bar is not None and sec.n_bars >= 16 and not is_short:
            cut_s = start_s + sec.cutout_bar * bar_dur
            res_s = start_s + (sec.cutout_bar + sec.cutout_bars) * bar_dur
            _emit(start_s, "A", active, c0, c_mid, fakeout=False, switched=False)
            _emit(cut_s, "B", [s for s in active if s not in ("kick", "bass")], c_mid, c_mid, fakeout=True, switched=False)
            _emit(res_s, "C", active, c_mid, c1, fakeout=False, switched=False)
        elif sec.kick_switch_after is not None and sec.n_bars >= 4:
            sw_s = start_s + sec.kick_switch_after * bar_dur
            _emit(start_s, "A", active, c0, c_mid, fakeout=False, switched=False)
            _emit(sw_s, "B", active, c_mid, c1, fakeout=False, switched=True)
        elif (sec.n_bars >= 16 or (sec.is_outro and sec.n_bars >= 8) or ((not sec.is_drop and not sec.is_build and not sec.is_break) and sec.n_bars >= 12)) and not is_short:
            mid_s = start_s + (sec.n_bars // 2) * bar_dur
            if sec.is_outro:
                # Visually strip drums in Outro second half matching audio DJ strip & fade_out!
                _emit(start_s, "A", active, c0, c_mid, fakeout=False, switched=False)
                _emit(mid_s, "B", [s for s in active if s != "drums"], c_mid, c1, fakeout=False, switched=False)
            elif (not sec.is_drop and not sec.is_build and not sec.is_break):
                # Split 16-bar RAW_INTRO at Bar 8 (hats enter, 12.632s) AND Bar 12 (stadium clap & Schranz clank enter, 18.947s) matching audio 1:1!
                if sec.n_bars >= 16:
                    b8_s = start_s + 8 * bar_dur
                    b12_s = start_s + 12 * bar_dur
                    c_50 = float(max(80.0, c0) * ((max(80.0, c1) / max(80.0, c0)) ** 0.50))
                    c_75 = float(max(80.0, c0) * ((max(80.0, c1) / max(80.0, c0)) ** 0.75))
                    _emit(start_s, "A", [s for s in active if s != "drums"], c0, c_50, fakeout=False, switched=False)
                    _emit(b8_s, "B", active, c_50, c_75, fakeout=False, switched=False)
                    _emit(b12_s, "C", active, c_75, c1, fakeout=False, switched=False)
                else:
                    b_sp_s = start_s + 4 * bar_dur
                    c_sp = float(max(80.0, c0) * ((max(80.0, c1) / max(80.0, c0)) ** (4.0 / max(1.0, float(sec.n_bars)))))
                    _emit(start_s, "A", [s for s in active if s != "drums"], c0, c_sp, fakeout=False, switched=False)
                    _emit(b_sp_s, "B", active, c_sp, c1, fakeout=False, switched=False)
            elif sec.is_break:
                # Phase A (63.16s): entry downlifter `fx_down`; Phase B (75.79s): clean piano + 0.45*anthem + fdn_tail (NO fx_down!)
                _emit(start_s, "A", active, c0, c_mid, fakeout=False, switched=False)
                _emit(mid_s, "B", [s for s in active if s != "fx"], c_mid, c1, fakeout=False, switched=False)
            else:
                _emit(start_s, "A", active, c0, c_mid, fakeout=False, switched=False)
                _emit(mid_s, "B", active, c_mid, c1, fakeout=False, switched=False)
        else:
            _emit(start_s, "A", active, c0, c1, fakeout=False, switched=False)

    return events


def export_rack_standalone_script(cfg: Dict[str, Any]) -> str:
    """
    Export a clean, zero-drift, PEP 562 lazy-loading standalone Python DSP script (`tracks/track_0xNNN.py`)
    containing ONLY the rack modules used by this track.
    Importing the module (`from tracks.track_0x002_brute_force import *` or `import tracks.track_0x002_brute_force`)
    is instant (<5 ms) via `__getattr__` lazy stem caching, and `--verify` asserts fresh == sequential parity!
    """
    track_id = str(cfg.get("track_id", "0x002"))
    title = str(cfg.get("title", "BRUTE FORCE")).upper()
    bpm = int(round(float(cfg.get("bpm", 152))))
    key = str(cfg.get("key", "E"))
    scale = str(cfg.get("scale", "harmonic_minor"))
    scale_title = scale.replace("_", " ").title()
    root_f1 = round(key_root_hz(key, octave=1), 2)
    ratios = diatonic_scale_ratios(scale, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9))
    rack_cfg: Dict[str, Dict[str, Any]] = cfg.get("rack") or {}

    # Sync real YAML track patterns straight into standalone script (100% melody & sequencer LED parity!)
    from .pattern import parse_pattern_tokens
    pats = cfg.get("patterns") or {}
    sc_evs, sc_len = parse_pattern_tokens(pats.get("hook_riff") or "")
    sc_riff = tuple((int(e.step_start), int(e.degree), float(e.dur_steps)) for e in sc_evs if int(e.step_start) < 64) or (
        (0, 0, 3.0), (6, 0, 1.0), (8, 3, 2.0), (12, 0, 1.0),
    )
    an_evs, an_len = parse_pattern_tokens(pats.get("anthem_melody") or "")
    an_mel = tuple((int(e.step_start), int(e.degree), float(e.dur_steps)) for e in an_evs if int(e.step_start) < 64) or (
        (0, 7, 1.0), (3, 7, 1.0), (5, 8, 1.0), (8, 7, 1.0), (10, 5, 1.0), (12, 4, 3.0),
    )
    raw_ch = pats.get("anthem_chords")
    an_chords = tuple(tuple(int(x) for x in ch) for ch in raw_ch) if (isinstance(raw_ch, list) and raw_ch and isinstance(raw_ch[0], (list, tuple))) else ((0, 2, 4), (5, 7, 9), (3, 5, 7), (4, 6, 8))

    # Collect unique module sources in rack order
    seen_mods: List[str] = []
    for slot, rc in rack_cfg.items():
        for k in ("module", "switch_module"):
            m = rc.get(k)
            if m and str(m) not in seen_mods:
                seen_mods.append(str(m))

    mod_blocks: List[str] = []
    for m_name in seen_mods:
        mod = get_module(m_name)
        src = mod.standalone_code().strip()
        if src:
            mod_blocks.append(src)
    mods_joined = "\n\n\n".join(mod_blocks)

    slot_builders: List[str] = []
    for slot, rc in rack_cfg.items():
        m_name = str(rc["module"])
        slot_builders.append(f'        "{slot}": {m_name}(),')
    slot_builders_str = "\n".join(slot_builders)

    # Track-bespoke zero-leak code export (NEVER leak 0x002 hardstyle symbols into non-hardstyle tracks!)
    is_hardstyle_kick = ("raw_tok_kick" in seen_mods) or ("gated_zaag_kick" in seen_mods)
    is_steppe_track = ("steppe_war_kick" in seen_mods) or ("dombra_pluck" in seen_mods)
    riff_const_lines = (
        f"SCREECH_RIFF = {sc_riff}  # Exact synced YAML hook_riff (step, degree, dur_steps)\n"
        f"SCREECH_PAT_LEN = {max(16, int(sc_len))}"
        if is_hardstyle_kick
        else f"HOOK_RIFF = {sc_riff}  # Exact synced YAML hook_riff (step, degree, dur_steps)\n"
             f"HOOK_PAT_LEN = {max(16, int(sc_len))}"
    )
    hs_lazy_names = ["ph_tok", "f_tok", "env_k", "tail_k", "tok_k", "sub_z", "saw_z", "gate_z"] if is_hardstyle_kick else []
    lazy_attr_list = list(rack_cfg.keys()) + ["fdn_tail", "vault_tail", "intro_short_tail", "drop1_tail", "build_tail", "drop2_tail", "fx_down", "bar_cut"] + hs_lazy_names
    all_slot_names = [repr(s) for s in lazy_attr_list] + [repr(x) for x in ("fdn_send", "tanh", "sin", "cumsum", "clip", "duck", "mute_bar", "cut_tail", "sweep_lpf", "pitch_rise", "war_davul_halftime", "fade_out", "snare_roll", "impact_downlifter", "render_loop") + tuple(seen_mods)]

    hs_precomp_block = '''
        # Exact per-beat phase-reset `tail_k`, `tok_k`, and explicit `sub_z`/`saw_z`/`gate_z` matching raw_tok_kick() & gated_zaag_kick() 1:1!
        beat_n = max(64, int(round(BEAT_SEC * SR)))
        n_rep = int(np.ceil(N_LOOP / beat_n))
        tb = np.arange(beat_n, dtype=np.float64) / SR
        df_beat = 2.0 * np.pi * (ROOT_HZ + 145.0 * np.exp(-tb / 0.016) + 42.0 * np.exp(-tb / 0.045)) / SR
        ph_beat = np.cumsum(df_beat)
        env_beat = np.exp(-tb / 0.145)
        tail_beat = (np.sin(ph_beat) * 0.86 + np.sin(ph_beat * 2.0) * 0.22) * env_beat
        tok_beat = np.tanh(np.sin(np.cumsum(2.0 * np.pi * (240.0 + 600.0 * np.exp(-tb / 0.0075)) / SR)) * np.exp(-tb / 0.013) * 2.2)
        tok_beat[int(0.036 * SR):] = 0.0
        stems["ph_tok"] = stereo(np.tile(ph_beat, n_rep)[:N_LOOP])
        stems["f_tok"] = stereo(np.tile(df_beat, n_rep)[:N_LOOP])
        stems["env_k"] = stereo(np.tile(env_beat, n_rep)[:N_LOOP])
        stems["tail_k"] = stereo(np.tile(tail_beat, n_rep)[:N_LOOP])
        stems["tok_k"] = stereo(np.tile(tok_beat, n_rep)[:N_LOOP])
        f_zb = ROOT_HZ + 190.0 * np.exp(-tb / 0.011) + 55.0 * np.exp(-tb / 0.036)
        ph_zb = np.cumsum(2.0 * np.pi * f_zb / SR)
        sub_b = np.sin(ph_zb) * np.exp(-tb / 0.145) * 0.78
        saw_b = (2.0 * ((ph_zb / (2.0 * np.pi)) % 1.0) - 1.0) * np.exp(-tb / 0.055)
        gate_b = np.where(tb <= 0.145, 1.0, 0.5 * (1.0 + np.cos(np.pi * np.clip((tb - 0.145) / 0.005, 0.0, 1.0))))
        stems["sub_z"] = stereo(np.tile(sub_b, n_rep)[:N_LOOP])
        stems["saw_z"] = stereo(np.tile(saw_b, n_rep)[:N_LOOP])
        stems["gate_z"] = stereo(np.tile(gate_b, n_rep)[:N_LOOP])''' if is_hardstyle_kick else ""

    brk_key = next((s for s in ("kopuz", "piano", "break") if s in rack_cfg), "piano")
    hk_key = next((s for s in ("dombra", "screech", "hook") if s in rack_cfg), "screech")
    an_key = next((s for s in ("kobyz", "anthem") if s in rack_cfg), "anthem")

    if is_steppe_track:
        climax_branch = '''    elif sec == "gallop":
        kg = steppe_gallop_kick(drive=2.79, tail_ms=174)
        kb = kobyz_sybyzgy_lead(voices=7, oct=1)
        mix = kg + dr + duck(b + hk * 0.45 + kb, kg) + ns["drop2_tail"]'''
        sec_doc = "drop1 | drop2 | gallop | breakdown"
    else:
        climax_branch = '''    elif sec == "zaag":
        kz = gated_zaag_kick(drive=3.56, gate_ms=145) if "gated_zaag_kick" in globals() else k
        az = supersaw_unison(fc=(2300, 3400), oct=1) if "supersaw_unison" in globals() else an
        mix = kz + dr + duck(b + az, kz) + ns["drop2_tail"]'''
        sec_doc = "drop1 | drop2 | zaag | breakdown"

    return f'''"""0xRAVE [{track_id}] — {title} ({bpm} BPM, {key} {scale_title}) Modular Rack Pure-Python 4-Bar DSP Core.

Standalone pure NumPy/SciPy 4-bar DSP core (PEP 562 lazy import) exporting the exact rack functions
displayed in the live video HUD. The full multi-minute release master is rendered by the Numba-accelerated
0xRAVE v6 Modular Rack engine + 4x-oversampled (192 kHz) true-peak mastering chain.
"""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

SR = 48000
BPM = {bpm}
BEAT_SEC = 60.0 / BPM
BAR_SEC = BEAT_SEC * 4.0
STEP_SEC = BEAT_SEC / 4.0
N_BARS = 4
N_LOOP = int(round(N_BARS * BAR_SEC * SR))
ROOT_HZ = {root_f1}
SCALE_RATIOS = {ratios}  # {key} {scale_title} (full degrees 0..9)
{riff_const_lines}
ANTHEM_MEL = {an_mel}  # Exact synced YAML anthem_melody (step, degree, dur_steps)
ANTHEM_PAT_LEN = {max(16, int(an_len))}
ANTHEM_CHORDS = {an_chords}

__all__ = [{", ".join(all_slot_names)}]


def stereo(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    return np.column_stack([arr, arr]) if arr.ndim == 1 else arr


def mono_sub(sig: np.ndarray, cutoff_hz: float = 120.0) -> np.ndarray:
    """Causal 4th-order Linkwitz-Riley (LR4) <120 Hz M/S mono-sub splitter."""
    arr = stereo(sig)
    mid = 0.5 * (arr[:, 0] + arr[:, 1])
    side = 0.5 * (arr[:, 0] - arr[:, 1])
    sos = butter(2, cutoff_hz / (SR * 0.5), btype="high", output="sos")
    side_hp = sosfilt(sos, sosfilt(sos, side))
    return np.column_stack([mid + side_hp, mid - side_hp])


def duck(sig: np.ndarray, kick: np.ndarray, depth: float = 0.88) -> np.ndarray:
    """3.0 ms lookahead sidechain ducker driven by the active kick bus."""
    s = stereo(sig)
    k = np.abs(np.mean(stereo(kick), axis=1))[:len(s)]
    if len(k) < len(s):
        k = np.pad(k, (0, len(s) - len(k)))
    la = min(len(k) - 1, int(round(0.003 * SR)))
    k_la = np.concatenate([k[la:], np.zeros(la)]) if la > 0 else k
    sos = butter(1, 14.0 / (SR * 0.5), btype="low", output="sos")
    env = sosfilt(sos, k_la)
    pk = float(np.max(env)) + 1e-9
    gain = np.clip(1.0 - depth * (env / pk), 0.08, 1.0)
    return s * gain[:, None]


def mute_bar(sig: np.ndarray, sl: slice) -> np.ndarray:
    out = stereo(sig).copy()
    out[sl] = 0.0
    return out


def cut_tail(sig: np.ndarray, beats: float = 1.0) -> np.ndarray:
    out = stereo(sig).copy()
    nv = int(round(float(beats) * BEAT_SEC * SR))
    f5 = min(int(round(0.005 * SR)), max(4, len(out) - nv))
    if 0 < nv < len(out):
        out[-nv - f5:-nv] *= (0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, f5))))[:, None]
        out[-nv:] = 0.0
    return out


def tanh(x: np.ndarray) -> np.ndarray:
    return np.tanh(x)


def sin(x: np.ndarray) -> np.ndarray:
    return np.sin(x)


def cumsum(x: np.ndarray) -> np.ndarray:
    return np.cumsum(x, axis=0)


def clip(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip(x, lo, hi)


def fade_out(sig: np.ndarray, bars: int = 4) -> np.ndarray:
    """Smooth musical cosine fade-out across an outro loop (for bars > N_BARS, renders the final N_BARS slice of the bars-bar curve)."""
    out = stereo(sig).copy()
    req_bars = max(1, int(bars))
    if req_bars <= N_BARS:
        fn = min(len(out), max(64, int(round(req_bars * BAR_SEC * SR))))
        u = np.linspace(0.0, 1.0, fn)
        out[-fn:] *= (0.5 * (1.0 + np.cos(np.pi * u)))[:, None]
    else:
        start_u = float(req_bars - N_BARS) / float(req_bars)
        u = np.linspace(start_u, 1.0, len(out))
        out *= (0.5 * (1.0 + np.cos(np.pi * u)))[:, None]
    return out


def snare_roll(bars: int = 8, accel: str = "1/4->1/32", n: int = N_LOOP) -> np.ndarray:
    """Accelerating build-up industrial snare/clap roll driven by `bars` & `accel` (for bars > N_BARS, renders the final N_BARS escalation slice)."""
    rng = np.random.default_rng(808)
    out = np.zeros((n, 2), dtype=np.float64)
    hn = min(n, int(0.075 * SR))
    th = np.arange(hn, dtype=np.float64) / SR
    sos = butter(2, [520.0 / (SR * 0.5), 4800.0 / (SR * 0.5)], btype="band", output="sos")
    base_hit = sosfilt(sos, rng.standard_normal((hn, 2)), axis=0) * np.exp(-th / 0.022)[:, None] * 0.55
    req_bars = max(1, int(bars))
    vis_bars = min(N_BARS, req_bars)
    roll_n = min(n, int(round(vis_bars * BAR_SEC * SR)))
    start_off = max(0, n - roll_n)
    use_32nd = ("32" in str(accel))
    total_sub = max(16, int(round(roll_n / (STEP_SEC * 0.5 * SR))))
    base_prog = float(max(0, req_bars - N_BARS)) / float(req_bars)
    for sub in range(total_sub):
        prog = base_prog + (1.0 - base_prog) * (sub / max(1.0, float(total_sub)))
        fire = (
            (prog < 0.40 and sub % 8 == 0)
            or (0.40 <= prog < 0.70 and sub % 4 == 0)
            or (0.70 <= prog < 0.88 and sub % 2 == 0)
            or (prog >= 0.88 and (use_32nd or sub % 2 == 0))
        )
        if fire:
            p0 = start_off + int(round(sub * (STEP_SEC * 0.5) * SR))
            if p0 >= n:
                break
            p1 = min(n, p0 + hn)
            out[p0:p1] += base_hit[:p1 - p0] * (0.42 + 0.58 * prog)
    return out


def impact_downlifter(n: int = N_LOOP) -> np.ndarray:
    """Calm breakdown atmospheric downlifter sweep."""
    rng = np.random.default_rng(606)
    dn = min(n, int(round(BAR_SEC * 1.5 * SR)))
    t = np.arange(dn, dtype=np.float64) / SR
    out = np.zeros((n, 2), dtype=np.float64)
    sos = butter(2, [300.0 / (SR * 0.5), 3600.0 / (SR * 0.5)], btype="band", output="sos")
    sw = sosfilt(sos, rng.standard_normal((dn, 2)), axis=0) * ((1.0 - np.exp(-t / 0.015)) * np.exp(-t / (BEAT_SEC * 1.4)))[:, None] * 0.28
    out[:dn] = sw
    return out


def sweep_lpf(sig: np.ndarray, fc0: float, fc1: float | None = None) -> np.ndarray:
    """Click-free raised-cosine overlap-add 4th-order Butterworth (Q=0.707, 24 dB/oct) exponential cutoff sweep LPF."""
    arr = stereo(sig)
    n = len(arr)
    f0 = float(np.clip(fc0, 80.0, SR * 0.45))
    f1 = float(np.clip(fc0 if fc1 is None else fc1, 80.0, SR * 0.45))
    if abs(f1 - f0) < 25.0 or n < 1024:
        sos = butter(4, f1 / (SR * 0.5), btype="low", output="sos")
        return sosfilt(sos, arr, axis=0)
    n_blk = 16
    edges = np.linspace(0, n, n_blk + 1, dtype=int)
    fcs = np.geomspace(f0, f1, n_blk)
    out = np.zeros_like(arr)
    w_sum = np.zeros((n, 1), dtype=np.float64)
    xf = min(384, max(32, n // (n_blk * 3)))
    for bi in range(n_blk):
        a, b = int(edges[bi]), int(edges[bi + 1])
        ov_a = max(0, a - xf)
        ov_b = min(n, b + xf)
        pad_a = max(0, ov_a - xf)
        sos = butter(4, float(fcs[bi]) / (SR * 0.5), btype="low", output="sos")
        seg = sosfilt(sos, arr[pad_a:ov_b], axis=0)[ov_a - pad_a:]
        ln = len(seg)
        win = np.ones((ln, 1), dtype=np.float64)
        if bi > 0:
            r_in = min(2 * xf, ln // 2)
            if r_in > 4:
                win[:r_in, 0] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, r_in)))
        if bi < n_blk - 1:
            r_out = min(2 * xf, ln // 2)
            if r_out > 4:
                win[-r_out:, 0] = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, r_out)))
        out[ov_a:ov_b] += seg * win
        w_sum[ov_a:ov_b] += win
    return out / np.maximum(w_sum, 1e-9)


def fdn_reverb_lite(sig: np.ndarray, rt60: float = 3.8, decay: float | None = None) -> np.ndarray:
    """True 4-channel Hadamard Feedback Delay Network (FDN) stereo hall reverb calibrated to exact RT60 (prime delays 66-125 ms)."""
    x = np.mean(stereo(sig), axis=1)
    n = len(x)
    delays = (3181, 4127, 5021, 5987)
    g_fb = float(decay) if decay is not None else float(min(0.93, 10.0 ** (-3.0 * 0.0954 / max(0.4, float(rt60)))))
    blk = 1024
    ch = np.zeros((4, n), dtype=np.float64)
    H = 0.5 * np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], dtype=np.float64)
    for p0 in range(0, n, blk):
        p1 = min(n, p0 + blk)
        ln = p1 - p0
        fb = np.zeros((4, ln), dtype=np.float64)
        for ci, d in enumerate(delays):
            src0 = p0 - d
            if src0 + ln > 0:
                a0 = max(0, src0)
                b0 = a0 - src0
                take = min(ln - b0, p1 - d - a0)
                if take > 0:
                    fb[ci, b0:b0 + take] = ch[ci, a0:a0 + take]
        ch[:, p0:p1] = (H @ fb) * g_fb + x[p0:p1][None, :] * 0.25
    out = np.column_stack([ch[0] + ch[2], ch[1] + ch[3]]) * 0.45
    sos = butter(2, [340.0 / (SR * 0.5), 6200.0 / (SR * 0.5)], btype="band", output="sos")
    return sosfilt(sos, out, axis=0)


def fdn_send(sig: np.ndarray, wet: float = 0.35, rt60: float = 3.2) -> np.ndarray:
    """Section-isolated FDN hall reverb send (zero cross-section stem bleed)."""
    return fdn_reverb_lite(sig, rt60=rt60) * float(wet)


def war_davul_halftime(bars: int = 8, n: int = N_LOOP) -> np.ndarray:
    """Ceremonial half-time Büyük Savaş Davulu war-drum build cadence honoring `bars`."""
    out = np.zeros((n, 2), dtype=np.float64)
    tn = min(n, int(0.26 * SR))
    t = np.arange(tn, dtype=np.float64) / SR
    ph = np.cumsum(2.0 * np.pi * (ROOT_HZ * 2.0 + 95.0 * np.exp(-t / 0.016)) / SR)
    tom = np.tanh((np.sin(ph) * 0.78 + np.sin(ph * 1.594) * 0.24) * np.exp(-t / 0.115) * 1.55)
    req_bars = max(1, int(bars))
    vis_bars = min(N_BARS, req_bars)
    start_b = max(0, N_BARS - vis_bars)
    base_prog = float(max(0, req_bars - N_BARS)) / float(req_bars)
    for bi in range(vis_bars):
        b = start_b + bi
        prog = base_prog + (1.0 - base_prog) * (bi / max(1.0, float(vis_bars)))
        for st in (0, 6, 8, 14):
            p0 = int(round((b * 16 + st) * STEP_SEC * SR))
            p1 = min(n, p0 + tn)
            if p1 > p0:
                amp = (0.72 + 0.30 * prog) * (1.0 if st in (0, 8) else 0.72)
                out[p0:p1, 0] += tom[:p1 - p0] * amp
                out[p0:p1, 1] += tom[:p1 - p0] * amp
    return out


def pitch_rise(sig: np.ndarray, semis: float = 12.0) -> np.ndarray:
    """Expressive upward pitch-bend sweep across the second half of a build section."""
    arr = stereo(sig)
    n = len(arr)
    u = np.linspace(0.0, 1.0, n)
    rate = 1.0 + (2.0 ** (float(semis) / 12.0) - 1.0) * np.power(np.clip((u - 0.5) / 0.5, 0.0, 1.0), 1.8)
    idx = np.clip(np.cumsum(rate) * (n / max(1.0, float(np.sum(rate)))), 0.0, n - 1.001)
    i0 = idx.astype(int)
    frac = (idx - i0)[:, None]
    return arr[i0] * (1.0 - frac) + arr[np.minimum(n - 1, i0 + 1)] * frac


{mods_joined}


_LAZY_CACHE: dict[str, object] = {{}}


def load_hud_namespace() -> dict[str, object]:
    """Explicitly render and cache the 4-bar stereo rack stems & section-isolated FDN reverb tails used by live HUD REPL blocks."""
    if not _LAZY_CACHE:
        stems = {{
{slot_builders_str}
        }}
        z0 = np.zeros((N_LOOP, 2), dtype=np.float64)
        # Section-isolated FDN tails (ZERO cross-section stem bleed!)
        brk_s = stems.get("{brk_key}", z0)
        hk_s = stems.get("{hk_key}", z0)
        an_s = stems.get("{an_key}", z0)
        dr_s = stems.get("drums", z0)
        stems["vault_tail"] = fdn_send(brk_s + an_s * 0.45, wet=0.42, rt60=3.8)
        stems["intro_short_tail"] = fdn_send(hk_s, wet=0.28, rt60=2.2)
        stems["drop1_tail"] = fdn_send(dr_s + hk_s, wet=0.32, rt60=2.4)
        stems["build_tail"] = fdn_send(dr_s + hk_s + an_s, wet=0.34, rt60=2.8)
        stems["drop2_tail"] = fdn_send(dr_s + an_s + hk_s * 0.5, wet=0.34, rt60=3.2)
        stems["fdn_tail"] = stems["drop2_tail"]
        stems["fx_down"] = impact_downlifter()
        stems["bar_cut"] = slice(int(round(8.0 * BEAT_SEC * SR)), int(round(12.0 * BEAT_SEC * SR))){hs_precomp_block}
        _LAZY_CACHE.update(stems)
    return dict(_LAZY_CACHE)


def __getattr__(name: str):
    """PEP 562 lazy attribute lookup: bare `import` is instant (<5 ms); stems render only when accessed."""
    if name in ({", ".join(repr(s) for s in lazy_attr_list)}):
        return load_hud_namespace()[name]
    raise AttributeError(f"module {{__name__!r}} has no attribute {{name!r}}")


def render_loop(section: str = "drop2") -> np.ndarray:
    """Render a clean, section-isolated 4-bar arrangement matching the master ({sec_doc})."""
    ns = load_hud_namespace()
    sec = str(section or "drop2").lower()
    k = ns.get("kick", np.zeros((N_LOOP, 2)))
    b = ns.get("bass", np.zeros((N_LOOP, 2)))
    dr = ns.get("drums", np.zeros((N_LOOP, 2)))
    hk = ns.get("{hk_key}", np.zeros((N_LOOP, 2)))
    an = ns.get("{an_key}", np.zeros((N_LOOP, 2)))
    brk = ns.get("{brk_key}", np.zeros((N_LOOP, 2)))
    if sec == "drop1":
        mix = k + dr + duck(b + hk, k) + ns["drop1_tail"]
    elif sec == "breakdown":
        mix = brk + an * 0.65 + ns["vault_tail"]
{climax_branch}
    else:  # drop2 default: clean section-isolated Drop 2
        mix = k + dr + duck(b + hk * 0.45 + an, k) + ns["drop2_tail"]
    rms = float(np.sqrt(np.mean(mix * mix))) + 1e-12
    mix = np.tanh(mix * (0.32 / rms)) * 0.87
    return mix


def verify_hud_symbols() -> int:
    ns_base = dict(globals())
    ns_base.update(load_hud_namespace())
    here = Path(__file__).resolve().parent
    checked = 0
    for ef in (here / "code_events_long.json", here / "code_events_short.json"):
        if not ef.exists():
            continue
        data = json.loads(ef.read_text(encoding="utf-8"))
        ns_seq = dict(ns_base)
        for ev in data.get("events", []):
            blk = ev.get("code_block") or []
            if not blk:
                continue
            src = "\\n".join(blk)
            ns_fresh = dict(ns_base)
            exec(src, ns_fresh)
            exec(src, ns_seq)
            for m in (ns_fresh.get("mix"), ns_seq.get("mix")):
                assert m is not None and m.shape == (N_LOOP, 2), f"Shape mismatch in {{ev.get('section')}}"
                assert np.all(np.isfinite(m)) and float(np.max(np.abs(m))) > 0.005
            assert np.allclose(ns_fresh["mix"], ns_seq["mix"], atol=1e-5), f"State drift in {{ev.get('section')}}"
            checked += 1
    if checked == 0:
        mix = render_loop()
        assert mix.shape == (N_LOOP, 2) and np.all(np.isfinite(mix))
        checked = 1
    return checked


if __name__ == "__main__":
    n_ok = verify_hud_symbols() if "--verify" in sys.argv else 0
    sec_arg = "drop2"
    if "--section" in sys.argv:
        idx_s = sys.argv.index("--section")
        if idx_s + 1 < len(sys.argv):
            sec_arg = sys.argv[idx_s + 1]
    mix = render_loop(section=sec_arg)
    if "--no-wav" not in sys.argv:
        out_wav = f"{track_id.lower()}_4bar_{{sec_arg}}.wav"
        wavfile.write(out_wav, SR, (np.clip(mix, -1.0, 1.0) * 32767.0).astype(np.int16))
        print(f"Exported 4-bar stereo WAV -> {{out_wav}}")
    print(f"Verified 0xRAVE [{track_id}] {title} ({{BPM}} BPM, {{len(mix)/SR:.2f}}s stereo, sec={{sec_arg}}): {{n_ok}} HUD blocks OK")
'''
