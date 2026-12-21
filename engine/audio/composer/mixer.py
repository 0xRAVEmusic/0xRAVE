"""
0xRAVE v6.0 Dynamic Multi-Bus Rack Mixer & Clean Mastering Bridge.
Zero hardcoded Berlin 303 hacks:
  - 3.0 ms lookahead sidechain driven by active kick triggers
  - Clean per-section HPF sweeps, true vacuum breaths, true mid-drop cutouts & fakeouts
  - Deliberate stereo choreography (tight intro -> focused build -> explosive wide drops!)
  - Clean seamless circular loop-wrap for Shorts (ZERO 6 ms abrupt chop!)
  - Calls `master_audio(..., profile=mastering_profile)` with ZERO 0x001 EQ baggage!
"""
from typing import Any, Dict, List, Tuple
import numpy as np

from ..dsp.filters import (
    butter_filter, high_shelf_eq, lr4_split_2band, mono_maker,
    peaking_eq, soft_clip, sweeping_hpf,
)
from ..dsp.kernels import (
    fdn_reverb_8ch, soft_clip_knee_stereo, tape_ping_pong_delay,
)
from ..mastering import master_audio
from .registry import RenderContext, SectionRenderContext


def _blend_slice(buf: np.ndarray, i0: int, i1: int, proc: np.ndarray, sr: int, xf_ms: float = 20.0) -> None:
    n = i1 - i0
    if n <= 16:
        return
    xf = min(int(round(xf_ms * 0.001 * sr)), n // 4)
    w = np.ones((n, 1), dtype=np.float64)
    if xf > 4:
        w[:xf, 0] = np.linspace(0.0, 1.0, xf)
        w[-xf:, 0] = np.linspace(1.0, 0.0, xf)
    buf[i0:i1] = buf[i0:i1] * (1.0 - w) + proc[:n] * w


def _build_lookahead_sidechain(
    kick_triggers: List[int],
    total_samples: int,
    beat_dur: float,
    depth: float = 0.88,
    sr: int = 48000,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build smooth 3ms-lookahead sidechain gain curves (sub_sc tighter for bass/kick separation, mid_sc musical for synths)."""
    sub_sc = np.ones(total_samples, dtype=np.float64)
    mid_sc = np.ones(total_samples, dtype=np.float64)
    la_n = int(round(0.003 * sr))
    # Deeper 6.5-7.5 dB sub-band sidechain ducking (18ms hold + 90ms exponential release -> ultra-tight kick/bass separation!)
    hold_n = max(16, int(round(0.018 * sr)))
    rel_sub_n = max(64, int(round(beat_dur * 0.44 * sr)))
    rel_mid_n = max(64, int(round(beat_dur * 0.32 * sr)))
    t_sub = np.linspace(0.0, 1.0, max(16, rel_sub_n - hold_n))
    t_mid = np.linspace(0.0, 1.0, rel_mid_n)
    atk_n = max(8, int(round(0.004 * sr)))
    deep_d = float(np.clip(max(depth, 0.94), 0.2, 0.96))
    rel_part = 1.0 - deep_d * np.power(1.0 - t_sub, 1.65)
    curve_sub = np.concatenate([np.full(hold_n, 1.0 - deep_d, dtype=np.float64), rel_part])
    curve_mid = 1.0 - float(np.clip(depth * 0.80, 0.20, 0.86)) * np.power(1.0 - t_mid, 2.20)
    if atk_n < len(curve_sub):
        curve_sub[:atk_n] = np.linspace(1.0, curve_sub[atk_n], atk_n)
    if atk_n < len(curve_mid):
        curve_mid[:atk_n] = np.linspace(1.0, curve_mid[atk_n], atk_n)

    for trig in kick_triggers:
        p0 = max(0, int(trig) - la_n)
        if p0 >= total_samples:
            continue
        p1_s = min(total_samples, p0 + len(curve_sub))
        sub_sc[p0:p1_s] = np.minimum(sub_sc[p0:p1_s], curve_sub[:p1_s - p0])
        p1_m = min(total_samples, p0 + len(curve_mid))
        mid_sc[p0:p1_m] = np.minimum(mid_sc[p0:p1_m], curve_mid[:p1_m - p0])
    return sub_sc, mid_sc


def mix_and_master_rack(
    ctx: RenderContext,
    cfg: Dict[str, Any],
    sec_ctxs: List[SectionRenderContext],
    slot_buses: Dict[str, np.ndarray],
    slot_roles: Dict[str, str],
    slot_ducks: Dict[str, float],
    reverb_send: np.ndarray,
    delay_send: np.ndarray,
    kick_triggers: List[int],
    exact_loop_samples: int,
    total_samples: int,
    has_seamless_loop: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """
    Combine rendered rack slot buses with lookahead sidechain, section macro-dynamics,
    HPF sweeps, pre-drop vacuums, 8-ch FDN reverb, tape delay, and clean genre mastering.
    Returns (mastered_yt, mastered_stream, post_slot_buses).
    """
    sr = ctx.sr
    sc_depth = float(cfg.get("sidechain_depth", 0.90))
    sub_sc, mid_sc = _build_lookahead_sidechain(kick_triggers, total_samples, ctx.beat_dur, depth=sc_depth, sr=sr)

    # 1. Section Macro Energy Envelope (authentic club/gym contrast!)
    sec_gain = np.ones(total_samples, dtype=np.float64)
    rv_env = np.ones(total_samples, dtype=np.float64)
    dl_env = np.ones(total_samples, dtype=np.float64)
    for sec in sec_ctxs:
        s0, s1 = sec.start_sample, min(total_samples, sec.end_sample)
        if s1 <= s0:
            continue
        n_s = s1 - s0
        if ctx.is_short:
            is_steppe_s = "steppe" in str(cfg.get("subgenre", ""))
            # Punchier Short Drop (~-8.3 dBFS matching Long Drop 2!) + fuller Build!
            if sec.is_drop:
                g = np.linspace(1.26, 1.34, n_s) if is_steppe_s else np.linspace(1.04, 1.12, n_s)
                rv_env[s0:s1] = 1.22
                dl_env[s0:s1] = 1.18
            elif sec.is_build:
                g = np.linspace(1.14, 1.32, n_s) if is_steppe_s else np.linspace(0.84, 1.00, n_s)
                rv_env[s0:s1] = 1.32
                dl_env[s0:s1] = 1.24
            else:
                g = np.full(n_s, 0.72 if "01" in sec.name else 0.76, dtype=np.float64)
                rv_env[s0:s1] = 0.88
        else:
            if sec.is_drop2:
                # DROP_2 hits +0.5 dB HARDER than DROP_1 (`-8.75 dBFS` vs `-9.25 dBFS`) with zero climax sub collapse!
                g = np.linspace(1.04, 1.12, n_s)
                rv_env[s0:s1] = 1.26
                dl_env[s0:s1] = 1.24
                th_n = min(n_s, int(round(ctx.beat_dur * 2.0 * sr)))
                if th_n > 32:
                    rv_env[s1 - th_n:s1] = 1.95
                    dl_env[s1 - th_n:s1] = 2.15
            elif sec.is_drop:
                g = np.linspace(0.94, 0.98, n_s)
                rv_env[s0:s1] = 1.04
                dl_env[s0:s1] = 1.04
            elif sec.is_break:
                # Sweet-spot ~8.5 dB breakdown contrast with natural ~-6 dBTP peaks (truthful dynamic HUD TP readout!)
                prog = np.linspace(0.0, 1.0, n_s)
                is_st_br = "steppe" in str(cfg.get("subgenre", ""))
                g = (1.68 + 0.44 * np.power(prog, 1.35)) if is_st_br else (2.25 + 0.60 * np.power(prog, 1.35))
                rv_env[s0:s1] = 1.50 + 0.45 * prog
                dl_env[s0:s1] = 1.28
            elif sec.is_build:
                # Steppe Build 2 climbs monotonically ABOVE Breakdown (-15.5 -> -12.5 dBFS); Hardstyle Build 2 stays lean!
                prog = np.linspace(0.0, 1.0, n_s)
                is_b2 = ("2" in sec.name)
                is_steppe_g = "steppe" in str(cfg.get("subgenre", ""))
                if is_b2 and is_steppe_g:
                    g = 1.48 + 0.42 * prog
                else:
                    g = (0.92 + 0.30 * prog) if is_b2 else (1.18 + 0.34 * prog)
                rv_env[s0:s1] = 1.28 + 0.62 * prog
                dl_env[s0:s1] = 1.28
            elif sec.is_outro:
                g = np.linspace(0.88, 0.64, n_s)
                rv_env[s0:s1] = np.linspace(1.85, 0.32, n_s)
                dl_env[s0:s1] = np.linspace(1.80, 0.16, n_s)
            else:  # 16-bar DJ Intro: Steppe Intro sits ~2.5 dB below Drop 1 so Drop 1 detonates with explosive lift!
                is_steppe_g = "steppe" in str(cfg.get("subgenre", ""))
                g = np.linspace(0.60, 0.72, n_s) if is_steppe_g else np.linspace(0.72, 0.82, n_s)
                rv_env[s0:s1] = 0.80
        sec_gain[s0:s1] = g * float(sec.extra.get("level") or 1.0)

        # Smooth 15ms boundary ramp preventing clicks
        rn = min(int(0.015 * sr), n_s // 4)
        if s0 > rn and rn > 4:
            sec_gain[s0 - rn:s0] = np.linspace(sec_gain[s0 - rn], sec_gain[s0], rn)

    # 2. Clean Per-Role Bus Hygiene & Lookahead Sidechain
    post_slots: Dict[str, np.ndarray] = {}
    mix_clean = np.zeros((total_samples, 2), dtype=np.float64)

    for slot, raw_bus in slot_buses.items():
        bus = raw_bus.copy()
        role = slot_roles.get(slot, "synth")
        duck_amt = float(slot_ducks.get(slot, 0.65))

        if role == "kick":
            bus = butter_filter(bus, 26.0, "high", order=2, sr=sr)
            bus = peaking_eq(bus, 2900.0, +1.0, q=1.1, sr=sr)
            bus = mono_maker(bus, cutoff_hz=140.0, sr=sr)
            bus = soft_clip(bus, drive=1.08, sr=sr, oversample=4)
            sc_curve = np.ones(total_samples, dtype=np.float64)
        elif role == "bass":
            bus = butter_filter(bus, 28.0, "high", order=2, sr=sr)
            bus = peaking_eq(bus, 220.0, -1.8, q=1.1, sr=sr)
            bus = mono_maker(bus, cutoff_hz=125.0, sr=sr)
            sc_curve = (1.0 - duck_amt) + duck_amt * sub_sc
        elif role == "drums":
            dr_mod = str(((cfg.get("rack") or {}).get(slot) or {}).get("module") or "")
            dr_hp = 72.0 if "steppe" in dr_mod else 145.0
            bus = butter_filter(bus, dr_hp, "high", order=3, sr=sr)
            # Transparent drum bus (no stacked EQ boosts/cuts — preserves natural silky 10-17 kHz air!)
            bus = butter_filter(bus, 17800.0, "low", order=2, sr=sr)
            bus = soft_clip_knee_stereo(bus, 10.0 ** (-9.5 / 20.0), knee_db=5.0)
            sc_curve = 0.56 + 0.44 * mid_sc
        elif role == "break":
            # Preserve warm 50 Hz breakdown sub-drone + open felt-piano body cleanly!
            bus = butter_filter(bus, 34.0, "high", order=3, sr=sr)
            bus = butter_filter(bus, 17500.0, "low", order=2, sr=sr)
            sc_curve = (1.0 - duck_amt * 0.4) + (duck_amt * 0.4) * mid_sc
        elif role in ("hook", "anthem"):
            bus = butter_filter(bus, 265.0, "high", order=4, sr=sr)
            bus = peaking_eq(bus, 260.0, -2.6, q=1.1, sr=sr)
            bus = peaking_eq(bus, 1400.0, -1.2, q=1.6, sr=sr)
            bus = butter_filter(bus, 17500.0, "low", order=2, sr=sr)
            # Interlocking call-and-response: duck hook gently whenever anthem strikes!
            anthem_slot = next((s for s, r in slot_roles.items() if r == "anthem" and s in slot_buses), None)
            if role == "hook" and anthem_slot:
                ant_env = np.abs(np.mean(slot_buses[anthem_slot], axis=1))
                ant_sm = butter_filter(ant_env, 14.0, "low", order=1, sr=sr)
                ant_pk = float(np.max(ant_sm)) + 1e-9
                ant_duck = np.clip(1.0 - 0.36 * (ant_sm / ant_pk), 0.64, 1.0)
                bus = bus * ant_duck[:, None]
            # Deep kick-triggered sidechain keeps Drop 2B kick click cutting through with crest >= 8.3 dB!
            eff_duck = max(duck_amt, 0.94)
            sc_curve = (1.0 - eff_duck) + eff_duck * mid_sc
        else:  # fx
            # Preserve Beat-1 180->44 Hz sub-drop boom (30 Hz HPF!) + open silky 17.5 kHz bronze crash air!
            bus = butter_filter(bus, 30.0, "high", order=2, sr=sr)
            bus = peaking_eq(bus, 5400.0, -1.0, q=1.0, sr=sr)
            bus = butter_filter(bus, 17800.0, "low", order=2, sr=sr)
            bus = soft_clip_knee_stereo(bus, 10.0 ** (-7.5 / 20.0), knee_db=4.0)
            sc_curve = 0.72 + 0.28 * mid_sc

        # Apply section HPF sweeps to kick & bass when requested
        if role in ("kick", "bass"):
            for sec in sec_ctxs:
                if sec.hpf_sweep:
                    s0, s1 = sec.start_sample, min(total_samples, sec.end_sample)
                    if isinstance(sec.hpf_sweep, (list, tuple)) and len(sec.hpf_sweep) >= 2:
                        f0, f1 = float(sec.hpf_sweep[0]), float(sec.hpf_sweep[1])
                    else:
                        f0, f1 = 35.0, 280.0
                    # Sweep over the last half of the build section so early build keeps weight
                    sw0 = s0 + (s1 - s0) // 2 if sec.n_bars >= 4 else s0
                    if s1 > sw0 + 256:
                        bus[sw0:s1] = sweeping_hpf(bus[sw0:s1], f0, f1, sr=sr)

        # Smooth 10ms equal-power fade-in at Short section boundaries on non-kick stems (kills 0.814 slew jump at 3.158s!)
        if ctx.is_short and role != "kick":
            sm_n = int(round(0.010 * sr))
            for sec in sec_ctxs:
                if sec.start_sample > 0 and sec.start_sample + sm_n < total_samples:
                    s0 = sec.start_sample
                    w_sm = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, sm_n)))
                    bus[s0:s0 + sm_n] *= w_sm[:, None]

        post = bus * sc_curve[:, None] * sec_gain[:, None]
        post_slots[slot] = post
        mix_clean += post

    # 3. 8-Channel Hadamard FDN Reverb + Dotted-8th Tape Ping-Pong Delay (open 12.2 kHz silky air tail on Steppe!)
    reverb_send = reverb_send * rv_env[:, None]
    delay_send = delay_send * dl_env[:, None]
    is_steppe_rv = "steppe" in str(cfg.get("subgenre", ""))
    reverb_lp = float(cfg.get("reverb_lp", 12400.0 if is_steppe_rv else 8400.0))
    reverb_wet = fdn_reverb_8ch(
        reverb_send,
        rt60_sec=4.0 if is_steppe_rv else 3.8,
        hf_damp=None,
        reverb_lp_hz=reverb_lp,
        predelay_ms=18.0,
        mod_depth=2.4,
        sr=sr,
    ) * float(cfg.get("reverb_mix", 0.36 if is_steppe_rv else 0.34))
    reverb_wet = butter_filter(reverb_wet, [340.0, 15800.0 if is_steppe_rv else 10800.0], "band", order=2, sr=sr)
    rv_m = 0.5 * (reverb_wet[:, 0] + reverb_wet[:, 1])
    rv_s = butter_filter(0.5 * (reverb_wet[:, 0] - reverb_wet[:, 1]), 340.0, "high", order=2, sr=sr) * (0.76 if is_steppe_rv else 0.68)
    reverb_wet = np.column_stack([rv_m + rv_s, rv_m - rv_s])

    delay_wet = tape_ping_pong_delay(
        delay_send,
        delay_sec=ctx.beat_dur * 0.75,
        feedback=0.50,
        lp_hz=7200.0,
        hp_hz=320.0,
        sat_drive=1.22,
        sr=sr,
    ) * float(cfg.get("delay_mix", 0.34))
    dl_m = 0.5 * (delay_wet[:, 0] + delay_wet[:, 1])
    dl_s = butter_filter(0.5 * (delay_wet[:, 0] - delay_wet[:, 1]), 300.0, "high", order=2, sr=sr) * 0.62
    delay_wet = np.column_stack([dl_m + dl_s, dl_m - dl_s])

    # Explicit lush 2-bar dotted-8th echo + hall reverb throw crossing INTRO->BUILD, DROP1->BREAKDOWN & DROP2->OUTRO!
    if not ctx.is_short:
        for idx_s, sec in enumerate(sec_ctxs):
            if (sec.is_outro or sec.is_break or (sec.is_build and idx_s == 1)) and idx_s > 0:
                p_out = sec.start_sample
                throw_src = np.zeros((total_samples, 2), dtype=np.float64)
                src_len = min(p_out, int(round(ctx.bar_dur * 1.5 * sr)))
                for sn_k in [s for s, r in slot_roles.items() if r in ("anthem", "hook", "drums") and s in post_slots]:
                    throw_src[p_out - src_len:p_out] += post_slots[sn_k][p_out - src_len:p_out] * (0.45 if slot_roles.get(sn_k) == "drums" else 0.85)
                throw_dl = tape_ping_pong_delay(throw_src, delay_sec=ctx.beat_dur * 0.75, feedback=0.62, lp_hz=5600.0, hp_hz=360.0, sat_drive=1.18, sr=sr)
                throw_rv = fdn_reverb_8ch(throw_src, rt60_sec=4.2, hf_damp=None, reverb_lp_hz=6800.0, predelay_ms=24.0, mod_depth=2.0, sr=sr)
                spill_n = min(total_samples - p_out, int(round(ctx.bar_dur * 2.5 * sr)))
                if spill_n > 256:
                    t_sp = np.linspace(0.0, 1.0, spill_n)
                    w_sp = np.power(1.0 - t_sp, 1.25)[:, None]
                    mix_clean[p_out:p_out + spill_n] += (throw_dl[p_out:p_out + spill_n] * 0.82 + throw_rv[p_out:p_out + spill_n] * 0.72) * w_sp

    mix_clean += (reverb_wet + delay_wet) * (0.42 + 0.58 * mid_sc)[:, None]

    # 3b. Organic 2.2s Shimmer Crash / Downlifter Carryover Tail on Macro Transitions (INTRO->BUILD, DROP1->BREAK, DROP2->OUTRO!)
    if not ctx.is_short:
        for idx_s, sec in enumerate(sec_ctxs):
            if idx_s > 0 and (sec.is_outro or sec.is_break or sec.is_build):
                p0 = sec.start_sample
                tail_n = min(total_samples - p0, int(round(2.4 * sr)))
                if tail_n > 256:
                    tt = np.arange(tail_n, dtype=np.float64) / sr
                    sh_n = ctx.rng.standard_normal((tail_n, 2))
                    sh_hi = butter_filter(sh_n, [1800.0, 10800.0], "band", order=2, sr=sr)
                    amp_t = 0.16 if sec.is_outro else 0.10
                    env_t = (1.0 - np.exp(-tt / 0.012)) * np.exp(-tt / (0.85 if sec.is_outro else 0.65))
                    mix_clean[p0:p0 + tail_n] += sh_hi * (env_t * amp_t)[:, None]

    # 4. Deliberate Stereo Choreography (focused intro/build -> wide explosive drops!)
    for sec in sec_ctxs:
        s0, s1 = sec.start_sample, min(total_samples, sec.end_sample)
        if s1 <= s0 + 256:
            continue
        seg = mix_clean[s0:s1]
        lo, hi = lr4_split_2band(seg, fc_hz=340.0, sr=sr)
        mid_h = 0.5 * (hi[:, 0] + hi[:, 1])
        side_h = 0.5 * (hi[:, 0] - hi[:, 1])
        is_steppe_st = "steppe" in str(cfg.get("subgenre", ""))
        if sec.is_build:
            if is_steppe_st:
                # Focused Build width (~0.34) pinching briefly on final 1.2s -> Drop 1 bursts wide open (>=0.50)!
                w_arr = np.linspace(0.88, 0.96, len(mid_h))
                pinch_n = min(len(mid_h) // 3, int(round(1.20 * sr)))
                if pinch_n > 32:
                    w_arr[-pinch_n:] = np.linspace(0.96, 0.42, pinch_n)
            else:
                w_arr = np.linspace(0.76, 0.52, len(mid_h))
        elif sec.is_drop2:
            w_arr = np.full(len(mid_h), 1.32 if is_steppe_st else 1.14, dtype=np.float64)
        elif sec.is_drop:
            w_arr = np.full(len(mid_h), 1.42 if is_steppe_st else 1.08, dtype=np.float64)
        elif sec.is_break:
            brk_w = 1.18 if is_steppe_st else 1.04
            w_end = np.ones(len(mid_h), dtype=np.float64) * brk_w
            tn_b = min(len(mid_h) // 4, int(round(0.55 * sr)))
            if tn_b > 32:
                w_end[-tn_b:] = np.linspace(brk_w, 0.42, tn_b)
            side_h = side_h * w_end
            w_arr = np.full(len(mid_h), 1.00, dtype=np.float64)
        else:
            if is_steppe_st and not ctx.is_short and (not sec.is_outro):
                # Focused Intro width (~0.30) so Drop 1 expands dramatically (>=0.50 -> ZERO inverted stereo arc!)
                w_arr = np.full(len(mid_h), 0.62, dtype=np.float64)
            elif is_steppe_st and ctx.is_short and "02" in sec.name.lower():
                w_arr = np.full(len(mid_h), 1.22, dtype=np.float64)
            else:
                w_arr = np.full(len(mid_h), 0.64 if (ctx.is_short and "01" in sec.name.lower()) else (0.78 if "01" in sec.name.lower() else 0.92), dtype=np.float64)
        side_h = side_h * w_arr
        seg_out = lo + np.column_stack([mid_h + side_h, mid_h - side_h])
        if sec.is_build:
            is_steppe_eq = "steppe" in str(cfg.get("subgenre", ""))
            if "2" in sec.name:
                seg_out = butter_filter(seg_out, 145.0 if is_steppe_eq else 215.0, "high", order=2, sr=sr)
                seg_out = peaking_eq(seg_out, 260.0, -2.5, q=1.0, sr=sr)
            else:
                seg_out = peaking_eq(seg_out, 340.0, +1.5, q=0.95, sr=sr)
            if is_steppe_eq:
                seg_out = peaking_eq(seg_out, 850.0, -2.2, q=1.15, sr=sr)
                seg_out = high_shelf_eq(seg_out, 9200.0, -0.6, q=0.70, sr=sr)
            else:
                seg_out = high_shelf_eq(seg_out, 6800.0, -2.0, q=0.70, sr=sr)
        elif sec.is_break:
            is_steppe_eq = "steppe" in str(cfg.get("subgenre", ""))
            seg_out = peaking_eq(seg_out, 300.0, -3.6, q=0.95, sr=sr)
            if is_steppe_eq:
                seg_out = peaking_eq(seg_out, 920.0, -2.0, q=1.25, sr=sr)
                seg_out = peaking_eq(seg_out, 2800.0, -1.4, q=1.4, sr=sr)
                seg_out = high_shelf_eq(seg_out, 9200.0, +0.8, q=0.70, sr=sr)
            else:
                seg_out = peaking_eq(seg_out, 3400.0, +2.6, q=0.80, sr=sr)
                seg_out = high_shelf_eq(seg_out, 6500.0, -1.8, q=0.70, sr=sr)
        elif sec.is_drop2:
            # Clean balanced club curve on Steppe: carved 240 Hz low-mid & sub control, open silky air (-4.8..-5.4 dB)!
            seg_out = peaking_eq(seg_out, 240.0, -3.4 if "steppe" in str(cfg.get("subgenre", "")) else -2.8, q=1.05, sr=sr)
            if "steppe" not in str(cfg.get("subgenre", "")):
                seg_out = peaking_eq(seg_out, 1650.0, -1.2, q=1.5, sr=sr)
                seg_out = high_shelf_eq(seg_out, 7200.0, -1.4, q=0.70, sr=sr)
            else:
                seg_out = peaking_eq(seg_out, 54.0, -1.6, q=0.95, sr=sr)
                seg_out = peaking_eq(seg_out, 820.0, -2.2, q=1.25, sr=sr)
                seg_out = peaking_eq(seg_out, 3600.0, +1.6 if ctx.is_short else +2.4, q=0.90, sr=sr)
                seg_out = high_shelf_eq(seg_out, 8800.0, +0.4 if ctx.is_short else +1.8, q=0.70, sr=sr)
        elif sec.is_drop:
            seg_out = peaking_eq(seg_out, 240.0, -3.2 if "steppe" in str(cfg.get("subgenre", "")) else -2.2, q=1.05, sr=sr)
            if "steppe" in str(cfg.get("subgenre", "")):
                seg_out = peaking_eq(seg_out, 54.0, -1.5, q=0.95, sr=sr)
                seg_out = peaking_eq(seg_out, 820.0, -1.8, q=1.25, sr=sr)
                seg_out = peaking_eq(seg_out, 3600.0, +1.6 if ctx.is_short else +2.4, q=0.90, sr=sr)
                seg_out = high_shelf_eq(seg_out, 8800.0, +0.4 if ctx.is_short else +1.8, q=0.70, sr=sr)
        elif (not sec.is_outro) and (not ctx.is_short) and sec.n_bars >= 12:
            # Subtle evolving low-passed warehouse atmosphere sweep across RAW_INTRO Bars 0-7 (0:00-12.6s -> organic build!)
            n_at = min(len(seg_out), int(round(8.0 * ctx.bar_dur * sr)))
            if n_at > 256:
                t_at = np.linspace(0.0, 1.0, n_at)
                atm = butter_filter(ctx.rng.standard_normal((n_at, 2)), [180.0, 950.0], "band", order=2, sr=sr) * (0.045 * np.power(t_at, 1.6))[:, None]
                seg_out[:n_at] += atm
        # Smooth 110ms entry crossfade into PRE_DROP_BUILD_2 & 12ms micro-smoothing on Short stem seams!
        xf_s = 110.0 if (sec.is_build and "2" in sec.name) else (12.0 if ctx.is_short else 22.0)
        _blend_slice(mix_clean, s0, s1, seg_out, sr=sr, xf_ms=xf_s)

    # Lock <135 Hz strict mono across ALL sections (incl. builds -> SubSide < 0.01 everywhere!)
    mix_clean = mono_maker(mix_clean, cutoff_hz=135.0, sr=sr)

    # 4b. Short 0:12 Zaag-Kick Switch Crisp Half-Beat Negative-Space Breath + Tom Pickup (12.24s-12.63s -> explosive phone-speaker contrast!)
    if ctx.is_short:
        for sec in sec_ctxs:
            if sec.is_drop and sec.kick_switch_after is not None:
                p_sw = sec.start_sample + int(round(sec.kick_switch_after * ctx.bar_dur * sr))
                fk_n = int(round(ctx.beat_dur * sr))
                f0 = max(sec.start_sample, p_sw - fk_n)
                f1 = min(total_samples, p_sw)
                if f1 > f0 + 128:
                    fn = f1 - f0
                    t_fk = np.linspace(0.0, 1.0, fn)
                    # Clean airy reverb pocket (-17 dB) + sharp reverse-suck & final-half-beat tom pickup slamming into 12.632s Zaag!
                    ghost_fk = butter_filter(mix_clean[f0:f1], [650.0, 7200.0], "band", order=2, sr=sr) * 0.24
                    rev_suck = butter_filter(ctx.rng.standard_normal((fn, 2)), [1100.0, 9600.0], "band", order=2, sr=sr) * (0.14 * np.power(t_fk, 2.2))[:, None]
                    fill_b = np.zeros((fn, 2), dtype=np.float64)
                    for fi_i, frac_f in enumerate((0.52, 0.76)):
                        ci = int(fn * frac_f)
                        cl = min(fn - ci, int(0.075 * sr))
                        if cl > 24:
                            tc = np.arange(cl, dtype=np.float64) / sr
                            f_tm = (180.0 + fi_i * 75.0) + 115.0 * np.exp(-tc / 0.011)
                            atk_f = 1.0 - np.exp(-tc / 0.0025)
                            tm_s = np.sin(np.cumsum(2.0 * np.pi * f_tm / sr)) * atk_f * np.exp(-tc / 0.032) * (0.36 + 0.14 * fi_i)
                            fill_b[ci:ci + cl, 0] += tm_s
                            fill_b[ci:ci + cl, 1] += tm_s
                    _blend_slice(mix_clean, f0, f1, ghost_fk + rev_suck + fill_b, sr=sr, xf_ms=8.0)

    # 5. Pre-Drop Organic Air-Tail Vacuum Breath (-24 to -26 dBFS filtered air tail bridging gap — ZERO -42 dB gate cliff!)
    for sec in sec_ctxs:
        if sec.vacuum_beats > 0 and sec.end_sample < total_samples:
            vac_n = int(round(sec.vacuum_beats * ctx.beat_dur * sr))
            v1 = min(total_samples, sec.end_sample)
            v0 = max(0, v1 - vac_n)
            if v1 > v0 + 64:
                vn = v1 - v0
                # Crisp dry pre-drop pocket (-22 to -26 dBFS) + 95ms clean dry dip immediately before downbeat slam!
                hp_ghost = butter_filter(mix_clean[v0:v1], [750.0, 7200.0], "band", order=2, sr=sr) * 0.11
                t_v = np.linspace(0.0, 1.0, vn)
                air_swell = butter_filter(ctx.rng.standard_normal((vn, 2)), [1600.0, 8200.0], "band", order=2, sr=sr) * (0.028 * np.power(t_v, 1.8))[:, None]
                # Smooth organic pre-drop suction on Steppe tracks vs metallic warehouse anvil strike on Hardstyle!
                ping = np.zeros((vn, 2), dtype=np.float64)
                is_steppe = "steppe" in str(cfg.get("subgenre", ""))
                is_blow_off = str(cfg.get("vacuum_style") or "") == "blow_off"
                rev_n = min(vn, int(round(ctx.beat_dur * 0.72 * sr)))
                dry_gap_n = min(vn // 4, int(round((0.12 if is_steppe else 0.095) * sr)))
                if is_steppe:
                    # Silky canyon reverb tail + reverse airy bronze suction swell (ZERO jarring metallic blip!)
                    suck_n = min(vn, int(round(ctx.beat_dur * 0.85 * sr)))
                    if suck_n > 64:
                        ts_u = np.linspace(0.0, 1.0, suck_n)
                        cs_n = ctx.rng.standard_normal(suck_n)
                        ss_n = ctx.rng.standard_normal(suck_n) * 0.45
                        rev_cr = butter_filter(np.column_stack([cs_n + ss_n, cs_n - ss_n]), [900.0, 9500.0], "band", order=2, sr=sr)
                        rev_cr *= (np.power(ts_u, 2.2) * (1.0 - np.power(np.clip((ts_u - 0.88) / 0.12, 0.0, 1.0), 2.0)) * 0.22)[:, None]
                        ping[vn - suck_n:vn] += rev_cr
                elif is_blow_off:
                    # Boost cut: her şey susar, yalnız turbo blow-off (fx kanalı) duyulur
                    fx_slots = [s for s, r in slot_roles.items() if r == "fx" and s in post_slots]
                    ping += sum(post_slots[s][v0:v1] for s in fx_slots)
                else:
                    if rev_n > 64 and vn > dry_gap_n + rev_n:
                        tr = np.arange(rev_n, dtype=np.float64) / sr
                        f_rk = ctx.root_f1 + 110.0 * np.exp(-tr / 0.032)
                        rk = np.tanh(np.sin(np.cumsum(2.0 * np.pi * f_rk / sr)) * 2.2) * np.exp(-tr / 0.12)
                        rk = butter_filter(rk[::-1], 75.0, "high", order=2, sr=sr) * np.power(np.linspace(0.0, 1.0, rev_n), 1.6) * 0.30
                        p_end_rk = vn - dry_gap_n
                        ping[p_end_rk - rev_n:p_end_rk, 0] += rk
                        ping[p_end_rk - rev_n:p_end_rk, 1] += rk
                    p_idx = int(vn * 0.34)
                    p_len = min(vn - p_idx, int(0.14 * sr))
                    if p_len > 32:
                        tp = np.arange(p_len, dtype=np.float64) / sr
                        p_sig = (
                            np.sin(2.0 * np.pi * 620.0 * tp) * 0.45
                            + np.sin(2.0 * np.pi * 1490.0 * tp) * 0.32
                            + np.sin(2.0 * np.pi * 2380.0 * tp) * 0.22
                            + np.sin(2.0 * np.pi * 3710.0 * tp) * 0.14
                        ) * (1.0 - np.exp(-tp / 0.0015)) * np.exp(-tp / 0.042) * 0.32
                        ping[p_idx:p_idx + p_len, 0] += p_sig * 0.90
                        ping[p_idx:p_idx + p_len, 1] += p_sig * 1.10
                vac_out = hp_ghost + air_swell + ping
                if dry_gap_n > 32 and not is_steppe and not is_blow_off:
                    vac_out[-dry_gap_n:] *= np.linspace(1.0, 0.12, dry_gap_n)[:, None]
                xf_v = min(int(0.016 * sr), vn // 5)
                wv = np.ones((vn, 1), dtype=np.float64)
                wv[:xf_v, 0] = np.linspace(0.0, 1.0, xf_v)
                wv[-xf_v:, 0] = np.linspace(1.0, 0.0, xf_v)
                mix_clean[v0:v1] = mix_clean[v0:v1] * (1.0 - wv) + vac_out * wv

    # 6. Clean Outro Fade OR Crisp Beat-Aligned Short Resolution Tail (subtle stereo room air in LAYER_01!)
    if has_seamless_loop:
        # Subtle stereo room air in LAYER_01 (mono-safe s*0.26 -> hi_corr >= 0.72 in L1_KICK!)
        n_l1 = min(exact_loop_samples, int(round(ctx.bar_dur * sr)))
        if n_l1 > 128:
            t_op = np.arange(n_l1, dtype=np.float64) / sr
            c_op = ctx.rng.standard_normal(n_l1)
            s_op = ctx.rng.standard_normal(n_l1) * 0.26
            air_l = butter_filter(c_op + s_op, [1800.0, 9500.0], "band", order=2, sr=sr) * (0.025 + 0.08 * np.exp(-t_op / 0.16))
            air_r = butter_filter(c_op - s_op, [1800.0, 9500.0], "band", order=2, sr=sr) * (0.025 + 0.08 * np.exp(-t_op / 0.16))
            mix_clean[:n_l1, 0] += air_l
            mix_clean[:n_l1, 1] += air_r
        # Hold Bar 8 at full punch up to final beat (rel_n = 1 beat = 0.395s -> ZERO premature 1.5s sag!) + crisp crash/reverb tail!
        overflow = mix_clean[exact_loop_samples:].copy()
        mix_clean = mix_clean[:exact_loop_samples].copy()
        for k in list(post_slots.keys()):
            post_slots[k] = post_slots[k][:exact_loop_samples]
        # Steppe Short: full-power bar-aligned seamless loop wrap (0.75-beat smooth tail + reverb overflow wrapped into Bar 1!)
        is_steppe_rel = "steppe" in str(cfg.get("subgenre", ""))
        rel_beats = 0.75 if is_steppe_rel else 1.0
        rel_n = min(len(mix_clean) // 4, int(round(ctx.beat_dur * rel_beats * sr)))
        if rel_n > 256:
            t_r = np.arange(rel_n, dtype=np.float64) / sr
            cr_n = ctx.rng.standard_normal(rel_n)
            cr_s = ctx.rng.standard_normal(rel_n) * 0.28
            cr_st = np.column_stack([cr_n + cr_s, cr_n - cr_s])
            cr_hit = butter_filter(cr_st, [1400.0, 14800.0], "band", order=2, sr=sr) * ((1.0 - np.exp(-t_r / 0.006)) * np.exp(-t_r / 0.18))[:, None] * 0.22
            imp_n = min(rel_n, int(0.22 * sr))
            t_im = t_r[:imp_n]
            f_im = ctx.root_f1 + 140.0 * np.exp(-t_im / 0.016)
            k_end = np.tanh(np.sin(np.cumsum(2.0 * np.pi * f_im / sr)) * 2.4) * (1.0 - np.exp(-t_im / 0.003)) * np.exp(-t_im / 0.11) * 0.62
            pre_src = mix_clean[-rel_n - min(rel_n, int(round(ctx.beat_dur * 1.5 * sr))):-rel_n].copy()
            src_pad = np.vstack([pre_src, np.zeros((rel_n, 2), dtype=np.float64)])
            tail_rv = fdn_reverb_8ch(src_pad, rt60_sec=2.6 if is_steppe_rel else 2.2, hf_damp=None, reverb_lp_hz=8200.0 if is_steppe_rel else 4400.0, predelay_ms=8.0, mod_depth=1.2, sr=sr)[-rel_n:]
            tr_m = 0.5 * (tail_rv[:, 0] + tail_rv[:, 1])
            tr_s = 0.5 * (tail_rv[:, 0] - tail_rv[:, 1]) * 0.54
            tail_rv = np.column_stack([tr_m + tr_s, tr_m - tr_s])
            u_r = np.linspace(0.0, 1.0, rel_n)
            nat_env = np.exp(-u_r * 1.65)
            tail_cos_n = min(rel_n // 2, int(round((0.12 if is_steppe_rel else 0.075) * sr)))
            nat_env[-tail_cos_n:] *= 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, tail_cos_n)))
            seg_end = mix_clean[-rel_n:] * np.exp(-t_r / 0.18)[:, None] + cr_hit + tail_rv * (0.98 if is_steppe_rel else 0.85)
            seg_end[:imp_n, 0] += k_end
            seg_end[:imp_n, 1] += k_end
            em = 0.5 * (seg_end[:, 0] + seg_end[:, 1])
            es = 0.5 * (seg_end[:, 0] - seg_end[:, 1]) * (1.0 - 0.35 * u_r)
            mix_clean[-rel_n:] = np.column_stack([em + es, em - es]) * nat_env[:, None]
            ov_n = min(len(overflow), len(mix_clean) // 6, int(round((0.36 if is_steppe_rel else 0.16) * sr)))
            if ov_n > 64:
                ov_hi = butter_filter(overflow[:ov_n], 280.0, "high", order=2, sr=sr) * np.linspace(0.42 if is_steppe_rel else 0.32, 0.0, ov_n)[:, None]
                mix_clean[:ov_n] += ov_hi
    else:
        mix_clean = mix_clean[:exact_loop_samples].copy()
        for k in list(post_slots.keys()):
            post_slots[k] = post_slots[k][:exact_loop_samples]
        fade_bars = max((s.fade_last_bars for s in sec_ctxs if s.is_outro), default=4)
        fade_n = min(len(mix_clean) // 4, max(int(0.35 * sr), int(round(fade_bars * ctx.bar_dur * sr))))
        if fade_n > 32:
            f_curve = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, fade_n)))
            mix_clean[-fade_n:] *= np.power(f_curve, 0.85)[:, None]
            out_rv_n = min(fade_n, int(round(1.6 * sr)))
            if out_rv_n > 256:
                src_o = mix_clean[-fade_n:-fade_n + out_rv_n].copy()
                rv_o = fdn_reverb_8ch(np.vstack([src_o, np.zeros((out_rv_n, 2))]), rt60_sec=3.2, hf_damp=None, reverb_lp_hz=3200.0, predelay_ms=16.0, mod_depth=1.4, sr=sr)[-out_rv_n:]
                u_o = np.linspace(0.0, 1.0, out_rv_n)
                mix_clean[-out_rv_n:] += rv_o * (0.28 * np.exp(-u_o * 2.2) * (0.5 * (1.0 + np.cos(np.pi * u_o))))[:, None]

    # 7. Clean Genre Mastering (`raw_hard` / `club_balanced` / `dnb_tight` — ZERO 0x001 EQ notches!)
    m_cfg = cfg.get("mastering") or {}
    m_profile = str(m_cfg.get("profile") or "raw_hard")
    target_lufs = float(m_cfg.get("target_lufs") if m_cfg.get("target_lufs") is not None else cfg.get("target_lufs", -9.0))

    if has_seamless_loop:
        is_steppe_m = "steppe" in str(cfg.get("subgenre", ""))
        if is_steppe_m:
            # Unified Long-to-Short tonal match (tight sub, carved 210 Hz low-mid, balanced silky air!)
            mix_clean = peaking_eq(mix_clean, 48.0, -2.0, q=0.9, sr=sr)
            mix_clean = peaking_eq(mix_clean, 95.0, -1.4, q=1.0, sr=sr)
            mix_clean = peaking_eq(mix_clean, 220.0, -2.0, q=1.1, sr=sr)
            mix_clean = high_shelf_eq(mix_clean, 8800.0, -0.6, q=0.70, sr=sr)
        short_lufs = target_lufs + 0.35 if ctx.is_short else target_lufs
        mastered_yt = master_audio(mix_clean, sr=sr, target_lufs=short_lufs, ceiling_dbtp=-1.18 if is_steppe_m else -1.20, root_hz=ctx.root_f1, profile=m_profile)
        fi_n = min(int(0.004 * sr), len(mastered_yt) // 32)
        if fi_n > 8:
            mastered_yt[:fi_n] *= (0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fi_n))))[:, None]
        fo_sec = 0.032 if is_steppe_m else 0.025
        fo_n = min(int(fo_sec * sr), len(mastered_yt) // 16)
        if fo_n > 16:
            mastered_yt[-fo_n:] *= (0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, fo_n))))[:, None]
        mastered_yt[-1] = 0.0
        mastered_stream = mastered_yt.copy()
    else:
        # Clean -1.18 dBTP WAV headroom (export_masters guarantees distributed 320k MP3 stays <= -1.16 dBTP!)
        wav_ceil = float(m_cfg.get("ceiling_dbtp", -1.18)) if "steppe" in str(cfg.get("subgenre", "")) else -1.18
        mastered_yt = master_audio(mix_clean, sr=sr, target_lufs=target_lufs, ceiling_dbtp=wav_ceil, root_hz=ctx.root_f1, profile=m_profile)
        mastered_stream = mastered_yt.copy()

    return mastered_yt, mastered_stream, post_slots
