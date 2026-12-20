"""
0xRAVE v6.0 Melodic & Industrial Synth Rack Modules (`screech_lead`, `supersaw_unison`, `dark_pluck_piano`).
100% distinct from 0x001's TB-303 acid + narrow FM war-horn:
  - `screech_lead`: Rawstyle / Raw Hard Techno pitch-bent aggressive screech riff with dramatic rests!
  - `supersaw_unison`: 9-voice detuned wide gym anthem supersaw (warm chord bed + soaring 8-bar melody)!
  - `dark_pluck_piano`: Haunting warm felt-piano/pluck breakdown arpeggio + deep 50 Hz sub-drone swells!
"""
from typing import Any, Dict, List
import numpy as np

from ..composer.pattern import generate_seeded_motif, groove_step_sec, parse_pattern_tokens, phrase_velocity_contour
from ..composer.registry import ModuleOutput, RackModule, RenderContext, SectionRenderContext, register_module
from ..dsp.filters import butter_filter, high_shelf_eq, peaking_eq, resonant_lpf_curve, resonant_lpf_env, soft_clip
from ..dsp.kernels import allpass_decorrelate_stereo
from ..dsp.oscillators import polyblep_morph, polyblep_saw


def _degree_to_hz(scale_hz: List[float], deg: int) -> float:
    n = len(scale_hz)
    if n == 0:
        return 220.0
    if deg < 0:
        return scale_hz[deg % n] * 0.5
    if deg >= n:
        octs, rem = divmod(deg, n)
        return scale_hz[rem] * (2.0 ** octs)
    return scale_hz[deg]


class ScreechLeadModule(RackModule):
    name = "screech_lead"
    role = "hook"
    default_label = "SCREECH"
    sidechain_duck = 0.72
    mix_gain = 0.74

    def render(self, ctx: RenderContext, params: Dict[str, Any], sec: SectionRenderContext, n_samples: int) -> ModuleOutput:
        out = np.zeros((n_samples, 2), dtype=np.float64)
        rv = np.zeros((n_samples, 2), dtype=np.float64)
        dl = np.zeros((n_samples, 2), dtype=np.float64)
        mask = np.zeros((sec.n_bars, 16), dtype=np.uint8)

        pat_raw = ctx.patterns.get("hook_riff") or generate_seeded_motif("hook", ctx.seed)
        notes, pat_len = parse_pattern_tokens(pat_raw)
        if not notes:
            return ModuleOutput(audio=out)

        bend_st = float(params.get("pitch_bend_st", 5.5))
        grit = float(params.get("grit", 2.8))
        detunes = (-22.0, -11.0, 0.0, 11.0, 22.0)
        pans = ((0.90, 0.42), (0.80, 0.58), (0.71, 0.71), (0.58, 0.80), (0.42, 0.90))

        total_steps = sec.n_bars * 16
        n_cycles = (total_steps + pat_len - 1) // pat_len
        has_anthem = "anthem" in sec.active_slots

        for cyc in range(n_cycles):
            for ev in notes:
                st_abs = cyc * pat_len + ev.step_start
                if st_abs >= total_steps:
                    break
                b = st_abs // 16
                st_in_b = st_abs % 16
                if sec.vacuum_beats > 0 and b == sec.n_bars - 1 and st_in_b >= (16 - sec.vacuum_beats * 4):
                    continue
                if sec.fakeout_bar is not None and b == sec.fakeout_bar:
                    continue
                # Drop 2A: screech punctuates ONLY on bars 4-5 & 12-13 (immediate Anthem at 1:41.05 bars 0-3, 6-11, 14 -> ZERO 16-bar drag & ZERO clash!)
                in_climax = (sec.kick_switch_after is not None and b >= sec.kick_switch_after)
                if has_anthem and sec.is_drop:
                    if in_climax:
                        continue
                    if (not ctx.is_short and b not in (4, 5, 12, 13)) or (ctx.is_short and b != 1):
                        continue

                p0 = int(round(groove_step_sec(st_abs, ctx.step_dur, "hook", "raw_offbeat_push", max(ctx.swing, 0.21), ctx.humanize_ms + 3.5, ctx.rng) * ctx.sr))
                if p0 >= n_samples:
                    break
                dur_s = max(0.09, ev.dur_steps * ctx.step_dur * (1.42 if ev.accent else 1.08) * float(ctx.rng.uniform(0.92, 1.08)))
                hn = min(n_samples - p0, int(round(dur_s * ctx.sr)))
                if hn < 32:
                    continue

                t = np.arange(hn, dtype=np.float64) / ctx.sr
                # Bar 9-16 Drop 1 distinct rhythmic & octave variation + menacing 4-bar call-and-response!
                phrase_idx = (b // 4) % 4
                bar_in_4 = b % 4
                is_d1_half2 = (sec.is_drop and not sec.is_drop2 and b >= max(8, sec.n_bars // 2))
                turn_shift = (
                    3 if (is_d1_half2 and bar_in_4 in (1, 3) and st_in_b >= 6)
                    else (2 if (bar_in_4 == 2 and st_in_b >= 8)
                    else (5 if (bar_in_4 == 3 and st_in_b >= 10) else (1 if (is_d1_half2 and ev.accent) else 0)))
                )
                # Heavy menacing raw-iron register (165-390 Hz) with ferocious +7st/+12st pitch-swoop!
                f_base = _degree_to_hz(ctx.lead_scale, ev.degree + turn_shift) * (0.667 if (is_d1_half2 and ev.accent) else 0.5)
                while f_base < 145.0:
                    f_base *= 2.0
                while f_base > 410.0:
                    f_base *= 0.5
                is_fill_stab = (bar_in_4 == 3 and st_in_b >= 8) or (b % 8 == 7 and st_in_b >= 6)
                cur_bend = bend_st * (1.65 if is_fill_stab else (1.30 if ev.accent else 0.72)) * (0.90 + 0.14 * phrase_idx)
                if ev.slide_to_deg is not None:
                    f_end = _degree_to_hz(ctx.lead_scale, ev.slide_to_deg + turn_shift) * 0.5
                    while f_end < 145.0:
                        f_end *= 2.0
                    while f_end > 360.0:
                        f_end *= 0.5
                    f_curve = np.geomspace(max(60.0, f_base), max(60.0, f_end), hn)
                else:
                    bend_mult = 2.0 ** (cur_bend / 12.0)
                    tau_b = 0.068 if is_fill_stab else 0.052
                    f_curve = f_base * (1.0 + (bend_mult - 1.0) * np.exp(-t / tau_b))

                l_ch = np.zeros(hn, dtype=np.float64)
                r_ch = np.zeros(hn, dtype=np.float64)
                # Thick sub-octave growl + feral octave overtone on Drop 1 bars 8-15 & turnaround fills!
                sub_oct = polyblep_morph(f_curve * 0.5, hn, sr=ctx.sr, square_mix=0.52, pw=0.42, phase0=0.07) * 0.68
                d1_esc = (sec.is_drop and not sec.is_drop2 and b >= max(8, sec.n_bars // 2)) or is_fill_stab
                oct_hi = polyblep_saw(f_curve * 2.0, hn, sr=ctx.sr, phase0=0.31) * (0.34 if d1_esc else 0.08)
                for vi, cents in enumerate(detunes):
                    m = 2.0 ** (cents / 1200.0)
                    saw = polyblep_morph(f_curve * m, hn, sr=ctx.sr, square_mix=0.34, pw=0.38, phase0=vi * 0.19)
                    # Asymmetric Chebyshev wavefold + saw harmonic menace (feral warehouse texture, zero flat preset buzz!)
                    v = np.sin(saw * 2.15) * 0.55 + saw * 0.58 + sub_oct * (0.42 if vi in (1, 2, 3) else 0.0) + oct_hi * (0.45 if vi in (1, 3) else 0.0)
                    pl, pr = pans[vi]
                    l_ch += v * pl
                    r_ch += v * pr

                st_sig = np.column_stack([l_ch, r_ch]) / 2.50
                # Evolving 8-bar macro drive arc (progressively opens aggressively toward bars 7-8 and 15-16!)
                bar_prog8 = (b % 8) / 7.0
                drive_arc = (0.86 + 0.34 * bar_prog8) if (sec.is_drop and not sec.is_drop2) else (0.94 + 0.08 * phrase_idx)
                st_sig = np.tanh(st_sig * 1.55 + 0.34 * (st_sig ** 2) - 0.10) + 0.14 * np.sin(st_sig * 3.1)
                st_sig = soft_clip(st_sig, drive=grit * drive_arc, sr=ctx.sr, oversample=4)

                frac = st_abs / max(1.0, float(total_steps))
                cur_cut = sec.cutoff_start * ((sec.cutoff_end / max(80.0, sec.cutoff_start)) ** frac)
                # Sweeping 8-bar resonant filter cutoff & Q macro automation across Drop 1!
                bar_sweep = (0.48 + 1.08 * (bar_prog8 ** 1.15)) if (sec.is_drop and not sec.is_drop2) else (0.78 + 0.44 * bar_prog8)
                lfo_form = 0.84 + 0.32 * np.sin(b * 0.85 + st_in_b * 0.35)
                hi_c = float(np.clip(cur_cut * (2.05 if ev.accent else 1.45) * bar_sweep * lfo_form, 620.0, 3650.0))
                q_arc = 2.15 + 1.55 * bar_prog8
                st_sig[:, 0] = resonant_lpf_env(st_sig[:, 0], 420.0, hi_c, 620.0, 0.075, q=q_arc, sr=ctx.sr)
                st_sig[:, 1] = resonant_lpf_env(st_sig[:, 1], 450.0, hi_c * 1.05, 650.0, 0.075, q=q_arc, sr=ctx.sr)
                hp_cut = 285.0 if (sec.is_build or has_anthem) else 255.0
                st_sig = butter_filter(st_sig, hp_cut, "high", order=4, sr=ctx.sr)
                # Clean spectral lane carving: keep 200-315 Hz hollow, tame 5.2 kHz harshness, ZERO brickwall <15 kHz roll-off!
                st_sig = peaking_eq(st_sig, 265.0, -4.5 if (sec.is_build or has_anthem) else -3.5, q=1.2, sr=ctx.sr)
                st_sig = peaking_eq(st_sig, 665.0, -2.2, q=1.8, sr=ctx.sr)
                st_sig = peaking_eq(st_sig, 1550.0, -2.8 if has_anthem else -1.6, q=1.5, sr=ctx.sr)
                st_sig = peaking_eq(st_sig, 5200.0, -2.2, q=1.2, sr=ctx.sr)
                st_sig = butter_filter(st_sig, 15800.0, "low", order=2, sr=ctx.sr)
                env = (1.0 - np.exp(-t / 0.004)) * np.exp(-t / max(0.088, dur_s * 0.80))
                climax_duck = 0.72 if has_anthem else 1.0
                vel = ev.velocity * phrase_velocity_contour(b, st_in_b, ctx.rng) * float(ctx.rng.uniform(0.86, 1.14)) * climax_duck * (1.18 if (sec.cutout_bar is not None and b == sec.cutout_bar) else 1.0)
                hit = st_sig * (env * vel)[:, None] * 0.64

                out[p0:p0 + hn] += hit
                rv[p0:p0 + hn] += hit * 0.90
                dl[p0:p0 + hn] += hit * 0.98
                if b < sec.n_bars:
                    mask[b, st_in_b] = 1

        # Drop 1 Evolving Counter-Motif: every 4th bar syncopated industrial call-and-response metallic stab on offbeats!
        if sec.is_drop and (not sec.is_drop2) and (not ctx.is_short):
            for b in range(sec.n_bars):
                if sec.cutout_bar is not None and sec.cutout_bar <= b < (sec.cutout_bar + sec.cutout_bars):
                    continue
                if b % 4 == 3:
                    for st_c, deg_c in ((2, 7), (6, 8), (10, 7), (14, 10)):
                        pc = int(round((b * 16 + st_c) * ctx.step_dur * ctx.sr))
                        if pc >= n_samples:
                            break
                        cn = min(n_samples - pc, int(round(0.14 * ctx.sr)))
                        if cn < 32:
                            continue
                        tc = np.arange(cn, dtype=np.float64) / ctx.sr
                        fc = _degree_to_hz(ctx.lead_scale, deg_c)
                        while fc > 880.0:
                            fc *= 0.5
                        c_raw = (
                            np.sin(2.0 * np.pi * fc * tc) * 0.55
                            + np.sin(2.0 * np.pi * fc * 1.498 * tc) * 0.38
                            + np.sin(2.0 * np.pi * fc * 2.756 * tc) * 0.24
                        ) * (1.0 - np.exp(-tc / 0.0025)) * np.exp(-tc / 0.042)
                        c_raw = butter_filter(soft_clip(c_raw, drive=2.2, sr=ctx.sr, oversample=2), [520.0, 4800.0], "band", order=2, sr=ctx.sr)
                        pan_c = -0.58 if st_c in (2, 10) else 0.58
                        c_st = np.column_stack([c_raw * (1.0 - pan_c * 0.45), c_raw * (1.0 + pan_c * 0.45)]) * 0.34
                        out[pc:pc + cn] += c_st
                        rv[pc:pc + cn] += c_st * 1.35
                        dl[pc:pc + cn] += c_st * 1.25
                        mask[b, st_c] = 1

        if ctx.is_short and "02" in sec.name:
            # Smooth 1-beat entrance ramp on Short LAYER_02_SCREECH (eliminates abrupt +14.6 dB jump at 1.58s!)
            r_in = min(n_samples, int(round(ctx.beat_dur * ctx.sr)))
            if r_in > 32:
                ramp_l2 = (0.28 + 0.72 * np.linspace(0.0, 1.0, r_in) ** 1.3)[:, None]
                out[:r_in] *= ramp_l2
                rv[:r_in] *= ramp_l2
                dl[:r_in] *= ramp_l2
        if sec.is_drop:
            # Goldilocks widescreen Drop stereo (preserves HiCorr >= 0.50 & mono_loss < 0.30 dB!)
            out = allpass_decorrelate_stereo(out, width=0.28, sr=ctx.sr)
        return ModuleOutput(audio=out, reverb_send=rv, delay_send=dl, step_mask=mask)

    def hud_expr(self, slot_name: str, params: Dict[str, Any], sec: SectionRenderContext) -> str:
        bd = round(float(params.get("pitch_bend_st", 5.0)), 1)
        gr = round(float(params.get("grit", 2.8)), 2)
        c0, c1 = int(round(sec.cutoff_start)), int(round(sec.cutoff_end))
        fc_s = f"({c0}, {c1})" if abs(c1 - c0) >= 80 else f"{c1}"
        return f"{slot_name} = screech_lead(bend={bd}, grit={gr}, fc={fc_s})"

    def dsp_note(self, params: Dict[str, Any]) -> str:
        bd = round(float(params.get("pitch_bend_st", 5.0)), 1)
        return f"RAW SCREECH: 5-voice detuned saw + {bd}st pitch swoop + swept LPF"

    def standalone_code(self) -> str:
        return '''def screech_lead(bend: float = 5.5, grit: float = 2.8, fc: float | tuple = 2200.0, n: int = N_LOOP) -> np.ndarray:
    """Raw Hard Techno / Rawstyle pitch-bent 5-voice detuned screech synced 1:1 to YAML `SCREECH_RIFF`."""
    out = np.zeros((n, 2), dtype=np.float64)
    sos_hp = butter(2, 220.0 / (SR * 0.5), btype="high", output="sos")
    total_st = N_BARS * 16
    for cyc in range((total_st + SCREECH_PAT_LEN - 1) // SCREECH_PAT_LEN):
        for st, deg, dst in SCREECH_RIFF:
            st_abs = cyc * SCREECH_PAT_LEN + st
            if st_abs >= total_st:
                break
            p0 = int(round(st_abs * STEP_SEC * SR))
            if p0 >= n:
                break
            hn = min(n - p0, int(round(max(1.0, dst) * STEP_SEC * SR)))
            t = np.arange(hn, dtype=np.float64) / SR
            f0 = ROOT_HZ * 4.0 * SCALE_RATIOS[deg % len(SCALE_RATIOS)]
            fc_t = f0 * (1.0 + ((2.0 ** (bend / 12.0)) - 1.0) * np.exp(-t / 0.052))
            acc_l = np.zeros(hn)
            acc_r = np.zeros(hn)
            for vi, c in enumerate((-22.0, -11.0, 0.0, 11.0, 22.0)):
                ph = np.cumsum(2.0 * np.pi * fc_t * (2.0 ** (c / 1200.0)) / SR)
                v = (2.0 * ((ph / (2.0 * np.pi)) % 1.0) - 1.0) * (1.0 + 0.28 * np.sin(ph * 1.498))
                acc_l += v * (0.82 if vi % 2 == 0 else 0.58)
                acc_r += v * (0.58 if vi % 2 == 0 else 0.82)
            sig = np.tanh(np.column_stack([acc_l, acc_r]) / 2.6 * grit)
            sig = sosfilt(sos_hp, sig, axis=0)
            env = (1.0 - np.exp(-t / 0.004)) * np.exp(-t / max(0.08, (hn / SR) * 0.76))
            out[p0:p0 + hn] += sig * env[:, None] * 0.48
    fc0, fc1 = (float(fc[0]), float(fc[1])) if isinstance(fc, (tuple, list)) else (float(fc), float(fc))
    return sweep_lpf(out, min(3200.0, fc0), min(3200.0, fc1))'''


class SupersawUnisonModule(RackModule):
    name = "supersaw_unison"
    role = "anthem"
    default_label = "ANTHEM"
    sidechain_duck = 0.68
    mix_gain = 0.82

    def render(self, ctx: RenderContext, params: Dict[str, Any], sec: SectionRenderContext, n_samples: int) -> ModuleOutput:
        out = np.zeros((n_samples, 2), dtype=np.float64)
        rv = np.zeros((n_samples, 2), dtype=np.float64)
        dl = np.zeros((n_samples, 2), dtype=np.float64)
        mask = np.zeros((sec.n_bars, 16), dtype=np.uint8)

        voices = int(np.clip(int(params.get("voices", 9)), 5, 11))
        detune_max = float(params.get("detune_cents", 28.0))
        detunes = np.linspace(-detune_max, detune_max, voices)
        # Goldilocks widescreen stadium unison spread on Drops (-0.76..+0.76) vs focused Breakdown (-0.60..+0.60)!
        pan_pos = np.linspace(-0.76 if sec.is_drop else -0.60, 0.76 if sec.is_drop else 0.60, voices)

        # 1. Lush Wide Supersaw Chord Stack following `anthem_chords` (fills gym arena warmly!)
        raw_ch = ctx.patterns.get("anthem_chords")
        if isinstance(raw_ch, list) and raw_ch and isinstance(raw_ch[0], (list, tuple)):
            chords = raw_ch
        elif isinstance(raw_ch, str) and raw_ch.strip():
            evs_c, _ = parse_pattern_tokens(raw_ch)
            chords = [[e.degree, e.degree + 2, e.degree + 4] for e in evs_c] or [[0, 2, 4], [5, 7, 9], [3, 5, 7], [4, 6, 8]]
        else:
            chords = [[0, 2, 4], [5, 7, 9], [3, 5, 7], [4, 6, 8]]
        bars_per_ch = 2 if sec.n_bars >= 8 else 1
        n_ch_segs = max(1, (sec.n_bars + bars_per_ch - 1) // bars_per_ch)
        ch_buf = np.zeros((n_samples, 2), dtype=np.float64)
        for ci in range(n_ch_segs):
            b0 = ci * bars_per_ch
            p0 = int(round(b0 * ctx.bar_dur * ctx.sr))
            p1 = min(n_samples, int(round((b0 + bars_per_ch) * ctx.bar_dur * ctx.sr)))
            if p1 <= p0 + 32:
                continue
            ln = p1 - p0
            ch_degs = chords[ci % len(chords)]
            l_ch = np.zeros(ln, dtype=np.float64)
            r_ch = np.zeros(ln, dtype=np.float64)
            for deg in ch_degs:
                f_n = _degree_to_hz(ctx.lead_scale, int(deg)) * 0.5  # warm mid-register chord foundation (E3-E4)
                for vi, (cents, pn) in enumerate(zip(detunes[::2], pan_pos[::2])):
                    s = polyblep_saw(f_n * (2.0 ** (cents / 1200.0)), ln, sr=ctx.sr, phase0=(vi * 0.23 + deg * 0.11) % 1.0)
                    l_ch += s * np.cos((pn + 1.0) * np.pi * 0.25)
                    r_ch += s * np.sin((pn + 1.0) * np.pi * 0.25)
            seg_c = np.column_stack([l_ch, r_ch]) / (len(ch_degs) * 2.8)
            xf = min(int(0.035 * ctx.sr), ln // 4)
            if xf > 8:
                seg_c[:xf] *= np.linspace(0.0, 1.0, xf)[:, None]
                seg_c[-xf:] *= np.linspace(1.0, 0.0, xf)[:, None]
            ch_buf[p0:p1] += seg_c

        fc_pad = np.geomspace(max(280.0, sec.cutoff_start * (1.45 if sec.is_break else 0.85)), max(620.0, sec.cutoff_end * (2.8 if sec.is_break else 1.55)), n_samples)
        fc_pad = np.clip(fc_pad, 280.0, 5200.0)
        ch_buf[:, 0] = resonant_lpf_curve(ch_buf[:, 0], fc_pad, q_curve=1.30, sr=ctx.sr)
        ch_buf[:, 1] = resonant_lpf_curve(ch_buf[:, 1], fc_pad * 1.03, q_curve=1.30, sr=ctx.sr)
        ch_buf = butter_filter(ch_buf, 220.0, "high", order=3, sr=ctx.sr)
        if sec.is_break:
            # Clear 120-260 Hz fog cleanly (eliminates +7.2 dB 160 Hz buildup in BREAKDOWN_VAULT!)
            ch_buf = butter_filter(ch_buf, 185.0, "high", order=3, sr=ctx.sr)
            ch_buf = peaking_eq(ch_buf, 185.0, -4.5, q=1.2, sr=ctx.sr)
            ch_buf = peaking_eq(ch_buf, 280.0, -3.5, q=1.0, sr=ctx.sr)
            ch_buf = peaking_eq(ch_buf, 3400.0, +1.5, q=0.90, sr=ctx.sr)
            # Smooth 55ms exponential/cosine release at end of BREAKDOWN_VAULT (kills abrupt 87.6s gate cutoff!)
            fe_n = min(n_samples // 4, int(0.055 * ctx.sr))
            if fe_n > 16:
                ch_buf[-fe_n:] *= (0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, fe_n))))[:, None]
        elif sec.is_build:
            # Eliminate PRE_DROP_BUILD_2 boxy 200-530 Hz surge cleanly!
            ch_buf = butter_filter(ch_buf, 270.0, "high", order=4, sr=ctx.sr)
            ch_buf = peaking_eq(ch_buf, 270.0, -5.2, q=1.0, sr=ctx.sr)
            ch_buf = peaking_eq(ch_buf, 515.0, -4.5, q=2.2, sr=ctx.sr)
        else:
            ch_buf = butter_filter(ch_buf, 260.0, "high", order=4, sr=ctx.sr)
            ch_buf = peaking_eq(ch_buf, 250.0, -4.0, q=1.2, sr=ctx.sr)
            ch_buf = peaking_eq(ch_buf, 505.0, -3.8, q=2.2, sr=ctx.sr)
        ch_gain = 0.40 if sec.is_break else (0.22 if sec.is_build else 0.16)
        out += ch_buf * ch_gain
        rv += ch_buf * (ch_gain * 1.15)

        # 2. Soaring 9-Voice Unison Gym Anthem Melody (with legato pitch glide, analog drift, & Drop 2 turnaround!)
        if not sec.is_break:
            mel_raw = ctx.patterns.get("anthem_melody") or generate_seeded_motif("anthem", ctx.seed)
            notes, pat_len = parse_pattern_tokens(mel_raw)
            total_steps = sec.n_bars * 16
            n_cycles = (total_steps + pat_len - 1) // max(16, pat_len)
            mel_buf = np.zeros((n_samples, 2), dtype=np.float64)
            prev_f_note = None

            for cyc in range(n_cycles):
                for ev in notes:
                    st_abs = cyc * pat_len + ev.step_start
                    if st_abs >= total_steps:
                        break
                    b = st_abs // 16
                    st_in_b = st_abs % 16
                    if sec.vacuum_beats > 0 and b == sec.n_bars - 1 and st_in_b >= (16 - sec.vacuum_beats * 4):
                        continue
                    if sec.fakeout_bar is not None and b == sec.fakeout_bar:
                        continue
                    if sec.is_drop2 and sec.n_bars >= 32 and b == 23:
                        # Clean 1-bar mid-climax breath turnaround!
                        continue
                    p0 = int(round(st_abs * ctx.step_dur * ctx.sr))
                    if p0 >= n_samples:
                        break
                    # Drop 2A: Immediate Anthem detonation at Bar 0 (1:41.05!) resting ONLY on screech answer bars (4-5, 12-13) -> ZERO clash!
                    in_sw_climax = (sec.kick_switch_after is not None and b >= sec.kick_switch_after)
                    if sec.is_drop and (not in_sw_climax) and "screech" in sec.active_slots:
                        if (not ctx.is_short and b in (4, 5, 12, 13)) or (ctx.is_short and b == 1):
                            continue
                    climax_oct = 2.0 if (in_sw_climax or (ctx.is_short and sec.is_drop)) else 1.0
                    dur_s = max(0.08, ev.dur_steps * ctx.step_dur * (1.20 if climax_oct > 1.5 else 1.06))
                    hn = min(n_samples - p0, int(round(dur_s * ctx.sr)))
                    if hn < 32:
                        continue
                    # 2-bar harmonic turnaround variation on Bars 14-15 & 30-31 preventing 50s melodic stasis!
                    in_b_lift = (sec.is_drop2 and sec.n_bars >= 32 and b >= 24) or (ctx.is_short and sec.is_drop and in_sw_climax)
                    is_turn_bar = sec.is_drop2 and (b in (13, 14, 30, 31))
                    deg_var = ev.degree + (3 if (is_turn_bar and st_in_b >= 6) else (2 if (in_b_lift and st_in_b >= 8 and b % 2 == 1) else 0))
                    f_note = _degree_to_hz(ctx.lead_scale, deg_var) * (1.0 if in_sw_climax else 0.5)
                    # Dark stadium hoover/supersaw register (220-480 Hz Drop 2A, 320-660 Hz Zaag Climax — NEVER reedy 988 Hz nasal horn!)
                    hi_ceil = 660.0 if in_sw_climax else 480.0
                    lo_floor = 260.0 if in_sw_climax else 210.0
                    while f_note > hi_ceil:
                        f_note *= 0.5
                    while f_note < lo_floor:
                        f_note *= 2.0

                    t = np.arange(hn, dtype=np.float64) / ctx.sr
                    # Expressive 32 ms dark portamento pitch glide + ±5 cent analog drift!
                    drift = 2.0 ** (float(ctx.rng.uniform(-5.0, 5.0)) / 1200.0)
                    f_target = f_note * drift
                    if prev_f_note is not None and abs(f_target - prev_f_note) > 2.0:
                        glide = prev_f_note + (f_target - prev_f_note) * (1.0 - np.exp(-t / 0.032))
                    else:
                        glide = np.full(hn, f_target, dtype=np.float64)
                    prev_f_note = f_target
                    vib = 1.0 + 0.0032 * np.sin(2.0 * np.pi * 5.0 * t) * (1.0 - np.exp(-t / 0.11))
                    f_arr = glide * vib

                    l_ch = np.zeros(hn, dtype=np.float64)
                    r_ch = np.zeros(hn, dtype=np.float64)
                    for vi, (cents, pn) in enumerate(zip(detunes, pan_pos)):
                        m = 2.0 ** (cents / 1200.0)
                        ph_r = float(ctx.rng.uniform(0.0, 1.0))
                        # Lush dark warehouse supersaw/hoover (18% PWM + rich sub-octave body — zero reedy mid honk!)
                        s = polyblep_morph(f_arr * m, hn, sr=ctx.sr, square_mix=0.18, pw=0.44, phase0=ph_r)
                        # Skip extra 0.5x sub-octave during Drop 2B climax (`in_sw_climax`) to eliminate +6.6 dB 200-315 Hz low-mid congestion!
                        if (not in_sw_climax) and abs(vi - voices // 2) <= 1:
                            s = s * 0.72 + polyblep_saw(f_arr * m * 0.5, hn, sr=ctx.sr, phase0=float(ctx.rng.uniform(0.0, 1.0))) * 0.30
                        l_ch += s * np.cos((pn + 1.0) * np.pi * 0.25)
                        r_ch += s * np.sin((pn + 1.0) * np.pi * 0.25)

                    st_m = np.column_stack([l_ch, r_ch]) / (voices * 0.60)
                    st_m = soft_clip(st_m, drive=1.38, sr=ctx.sr, oversample=2)
                    note_fc_hi = 4600.0 if in_sw_climax else 3600.0
                    st_m[:, 0] = resonant_lpf_env(st_m[:, 0], 1100.0, note_fc_hi, 1500.0, 0.095, q=1.35, sr=ctx.sr)
                    st_m[:, 1] = resonant_lpf_env(st_m[:, 1], 1150.0, note_fc_hi * 1.04, 1550.0, 0.095, q=1.35, sr=ctx.sr)
                    # Spacious sustained rave-anthem release envelope (breathing warehouse phrasing!)
                    env = (1.0 - np.exp(-t / 0.014)) * np.exp(-t / max(0.45, dur_s * 1.75))
                    rel_n = min(hn // 4, int(0.032 * ctx.sr))
                    if rel_n > 4:
                        env[-rel_n:] *= np.linspace(1.0, 0.0, rel_n)
                    # Disciplined climax trim (0.64 in Drop 2B so upper-mid NEVER triggers master-limiter bass ducking!)
                    vel = ev.velocity * float(ctx.rng.uniform(0.88, 1.08)) * (0.64 if in_sw_climax else 0.84)
                    mel_buf[p0:p0 + hn] += st_m * (env * vel)[:, None]
                    if b < sec.n_bars:
                        mask[b, st_in_b] = 1

            fc_m = np.geomspace(max(480.0, sec.cutoff_start * (1.0 if sec.is_build else 1.80)), max(1100.0, sec.cutoff_end * (1.40 if sec.is_build else 2.15)), n_samples)
            fc_m = np.clip(fc_m, 420.0, 6200.0)
            mel_buf[:, 0] = resonant_lpf_curve(mel_buf[:, 0], fc_m, q_curve=1.18, sr=ctx.sr)
            mel_buf[:, 1] = resonant_lpf_curve(mel_buf[:, 1], fc_m * 1.02, q_curve=1.18, sr=ctx.sr)
            mel_buf = soft_clip(mel_buf, drive=1.18, sr=ctx.sr, oversample=2)
            # Clean 285 Hz 24dB/oct HPF + crisp 3.4 kHz presence (+1.2 dB) so 2-6 kHz sits cleanly above 6-16 kHz air!
            mel_buf = butter_filter(mel_buf, 285.0, "high", order=4, sr=ctx.sr)
            mel_buf = peaking_eq(mel_buf, 260.0, -4.5 if sec.is_build else -3.8, q=1.1, sr=ctx.sr)
            mel_buf = peaking_eq(mel_buf, 665.0, -2.0, q=1.8, sr=ctx.sr)
            mel_buf = peaking_eq(mel_buf, 1450.0, -2.0, q=1.6, sr=ctx.sr)
            mel_buf = peaking_eq(mel_buf, 3400.0, +1.2, q=0.95, sr=ctx.sr)
            mel_buf = high_shelf_eq(mel_buf, 7000.0, -1.6, q=0.70, sr=ctx.sr)
            if sec.is_drop2 and sec.kick_switch_after is not None:
                sw_idx = min(n_samples, int(round(sec.kick_switch_after * ctx.bar_dur * ctx.sr)))
                if sw_idx > 256:
                    mel_buf[:sw_idx] = peaking_eq(mel_buf[:sw_idx], 3300.0, +1.4, q=0.95, sr=ctx.sr)
                if n_samples - sw_idx > 256:
                    mel_buf[sw_idx:] = peaking_eq(mel_buf[sw_idx:], 1600.0, -1.8, q=1.4, sr=ctx.sr) * 0.94
            # Goldilocks widescreen Drop stadium stereo (`m_side = 1.06` on Drops vs `0.80` on Builds -> HiCorr >= 0.50!)
            m_mid = 0.5 * (mel_buf[:, 0] + mel_buf[:, 1])
            m_side = 0.5 * (mel_buf[:, 0] - mel_buf[:, 1]) * (1.06 if sec.is_drop else 0.80)
            mel_buf = np.column_stack([m_mid + m_side, m_mid - m_side])
            m_gain = 0.48 if sec.is_build else 0.58
            out += mel_buf * m_gain
            rv += mel_buf * (m_gain * 1.38)
            dl += mel_buf * (m_gain * 1.22)

        return ModuleOutput(audio=out, reverb_send=rv, delay_send=dl, step_mask=mask)

    def hud_expr(self, slot_name: str, params: Dict[str, Any], sec: SectionRenderContext) -> str:
        v = int(params.get("voices", 9))
        dt = int(round(float(params.get("detune_cents", 28))))
        c0, c1 = int(round(sec.cutoff_start)), int(round(sec.cutoff_end))
        fc_s = f"({c0}, {c1})" if abs(c1 - c0) >= 80 else f"{c1}"
        if sec.extra.get("switched"):
            # Clean PEP-8 spacing (drops default v=9, det=28 so spaces stay pristine inside <= 48 chars!)
            return f"{slot_name} = supersaw_unison(fc={fc_s}, oct=1)"
        return f"{slot_name} = supersaw_unison(v={v}, det={dt}, fc={fc_s})"

    def dsp_note(self, params: Dict[str, Any]) -> str:
        v = int(params.get("voices", 9))
        dt = int(round(float(params.get("detune_cents", 28))))
        return f"SUPERSAW ANTHEM: {v}-voice PolyBLEP unison (+-{dt}c) + swept 24dB LPF"

    def standalone_code(self) -> str:
        return '''def _polyblep_saw(ph: np.ndarray, dt: float) -> np.ndarray:
    """True polynomial band-limited step (PolyBLEP) antialiased sawtooth."""
    y = 2.0 * ph - 1.0
    m1 = ph < dt
    if np.any(m1):
        u = ph[m1] / dt
        y[m1] -= (u + u - u * u - 1.0)
    m2 = ph > (1.0 - dt)
    if np.any(m2):
        u = (ph[m2] - 1.0) / dt
        y[m2] -= (u * u + u + u + 1.0)
    return y


def supersaw_unison(v: int = 9, det: int = 28, fc: float | tuple = 2800.0, oct: int = 0, n: int = N_LOOP) -> np.ndarray:
    """9-voice PolyBLEP detuned unison gym anthem supersaw synced 1:1 to YAML `ANTHEM_MEL` + swept 24dB LPF."""
    out = np.zeros((n, 2), dtype=np.float64)
    detunes = np.linspace(-float(det), float(det), max(3, int(v)))
    sos_hp = butter(4, 240.0 / (SR * 0.5), btype="high", output="sos")
    oct_mult = 2.0 ** int(oct)
    total_st = N_BARS * 16
    for cyc in range((total_st + ANTHEM_PAT_LEN - 1) // ANTHEM_PAT_LEN):
        for st_base, deg, dur_st in ANTHEM_MEL:
            st = cyc * ANTHEM_PAT_LEN + st_base
            if st >= total_st:
                break
            p0 = int(round(st * STEP_SEC * SR))
            if p0 >= n:
                break
            hn = min(n - p0, int(round(max(1.0, dur_st) * STEP_SEC * SR)))
            t = np.arange(hn, dtype=np.float64) / SR
            f0 = ROOT_HZ * 4.0 * SCALE_RATIOS[deg % len(SCALE_RATIOS)] * oct_mult
            while f0 > 680.0 * oct_mult:
                f0 *= 0.5
            acc_l = np.zeros(hn)
            acc_r = np.zeros(hn)
            for vi, c in enumerate(detunes):
                fi = f0 * (2.0 ** (c / 1200.0))
                ph = (t * fi) % 1.0
                s = _polyblep_saw(ph, fi / SR)
                acc_l += s * (0.82 if vi % 2 == 0 else 0.58)
                acc_r += s * (0.58 if vi % 2 == 0 else 0.82)
            env = (1.0 - np.exp(-t / 0.010)) * np.exp(-t / max(0.24, (hn / SR) * 1.25))
            out[p0:p0 + hn] += np.column_stack([acc_l, acc_r]) / (len(detunes) * 0.65) * env[:, None] * 0.55
    fc0, fc1 = (float(fc[0]), float(fc[1])) if isinstance(fc, (tuple, list)) else (float(fc), float(fc))
    return sweep_lpf(sosfilt(sos_hp, out, axis=0), min(5200.0, fc0), min(5200.0, fc1))'''


class DarkPluckPianoModule(RackModule):
    name = "dark_pluck_piano"
    role = "break"
    default_label = "PIANO"
    sidechain_duck = 0.25
    mix_gain = 0.96

    def render(self, ctx: RenderContext, params: Dict[str, Any], sec: SectionRenderContext, n_samples: int) -> ModuleOutput:
        """Warm cinematic felt-piano arpeggio with rubato phrasing + lush pad + clean bridge into Build 2!"""
        out = np.zeros((n_samples, 2), dtype=np.float64)
        rv = np.zeros((n_samples, 2), dtype=np.float64)
        dl = np.zeros((n_samples, 2), dtype=np.float64)
        mask = np.zeros((sec.n_bars, 16), dtype=np.uint8)

        raw_ch = ctx.patterns.get("anthem_chords")
        chords = raw_ch if (isinstance(raw_ch, list) and raw_ch and isinstance(raw_ch[0], (list, tuple))) else [[0, 2, 4], [5, 7, 9], [3, 5, 7], [4, 6, 8]]
        arp_order = (0, 1, 2, 1, 0, 2, 1, 2)
        for b in range(sec.n_bars):
            ch = chords[(b // 2) % len(chords)]
            # Lush micro-strummed 3-note rave piano chord on beat 1 of every 2-bar chord change (10-15ms human roll + expressive voicing!)
            if b % 2 == 0 and sec.is_break:
                for ci_n, deg_c in enumerate(ch[:3]):
                    strum_s = ci_n * float(ctx.rng.uniform(0.010, 0.015))
                    pc0 = max(0, int(round((b * 16 * ctx.step_dur + strum_s) * ctx.sr)))
                    if pc0 < n_samples:
                        fc0 = _degree_to_hz(ctx.lead_scale, int(deg_c)) * 0.5
                        hnc = min(n_samples - pc0, int(1.35 * ctx.sr))
                        tc = np.arange(hnc, dtype=np.float64) / ctx.sr
                        det_p = 2.0 ** (5.0 / 1200.0)
                        ph_c = float(ctx.rng.uniform(0.0, 2.0 * np.pi))
                        s_ch = (
                            (np.sin(2.0 * np.pi * fc0 * tc + ph_c) + np.sin(2.0 * np.pi * fc0 * det_p * tc + ph_c * 1.7)) * 0.34 * np.exp(-tc / 0.65)
                            + np.sin(2.0 * np.pi * fc0 * 2.0 * tc + ph_c * 0.7) * 0.24 * np.exp(-tc / 0.32)
                            + np.sin(2.0 * np.pi * fc0 * 3.0 * tc + ph_c * 1.3) * 0.14 * np.exp(-tc / 0.18)
                        ) * (1.0 - np.exp(-tc / 0.009))
                        # Soft felt-hammer transient thump (1.4-4.2 kHz)
                        hn_len = min(hnc, int(0.014 * ctx.sr))
                        if hn_len > 12:
                            ham = butter_filter(ctx.rng.standard_normal(hn_len), [1400.0, 4200.0], "band", order=2, sr=ctx.sr) * np.exp(-tc[:hn_len] / 0.004) * 0.16
                            s_ch[:hn_len] += ham
                        s_ch = butter_filter(soft_clip(s_ch, drive=1.15, sr=ctx.sr, oversample=2), 7800.0, "low", order=2, sr=ctx.sr)
                        # Softer left-hand root (0.76) -> swelling expressive top voice (1.16)
                        voice_w = (0.76, 0.96, 1.16)[min(ci_n, 2)]
                        vc = float(ctx.rng.uniform(0.58, 0.92)) * voice_w * 0.36
                        out[pc0:pc0 + hnc, 0] += s_ch * vc * (1.04 - 0.06 * ci_n)
                        out[pc0:pc0 + hnc, 1] += s_ch * vc * (0.94 + 0.06 * ci_n)
                        rv[pc0:pc0 + hnc, 0] += s_ch * vc * 1.45
                        rv[pc0:pc0 + hnc, 1] += s_ch * vc * 1.45
            for idx_8 in range(8):
                st = idx_8 * 2
                if sec.vacuum_beats > 0 and b == sec.n_bars - 1 and st >= (16 - sec.vacuum_beats * 4):
                    continue
                # Expressive ±17 ms human rubato phrasing + dynamic contour in breakdown!
                rubato_s = float(ctx.rng.uniform(-0.017, 0.017)) if sec.is_break else 0.0
                p0 = max(0, int(round(((b * 16 + st) * ctx.step_dur + rubato_s) * ctx.sr)))
                if p0 >= n_samples:
                    break
                # Evolving 2nd-half chord inversion lift (bars 8-15 blossom upward smoothly into Build 2!)
                inv_lift = 7 if (sec.is_break and b >= max(8, sec.n_bars // 2) and idx_8 in (2, 5, 7)) else (7 if (b % 4 == 3 and idx_8 >= 4) else 0)
                deg = int(ch[arp_order[idx_8] % len(ch)]) + inv_lift
                f0 = _degree_to_hz(ctx.lead_scale, deg) * (1.0 if sec.is_build else 0.5)
                hn = min(n_samples - p0, int(0.95 * ctx.sr))
                t = np.arange(hn, dtype=np.float64) / ctx.sr
                # Light tape-chorus detuned felt piano voice + randomized start phase (ZERO resonant spike or plastic MIDI ping!)
                det_c = 2.0 ** (4.5 / 1200.0)
                ph_a = float(ctx.rng.uniform(0.0, 2.0 * np.pi))
                sig = (
                    (np.sin(2.0 * np.pi * f0 * t + ph_a) + 0.55 * np.sin(2.0 * np.pi * f0 * det_c * t + ph_a * 1.5)) * 0.40 * np.exp(-t / 0.48)
                    + np.sin(2.0 * np.pi * f0 * 2.0 * t + ph_a * 0.8) * 0.28 * np.exp(-t / 0.26)
                    + np.sin(2.0 * np.pi * f0 * 3.0 * t + ph_a * 1.9) * 0.14 * np.exp(-t / 0.14)
                    + np.sin(2.0 * np.pi * f0 * 4.0 * t + ph_a * 0.4) * 0.07 * np.exp(-t / 0.08)
                ) * (1.0 - np.exp(-t / 0.008))
                # Soft organic felt-hammer impulse + velocity-to-LPF cutoff + subtle tape wow warmth (ZERO plastic digital MIDI ping!)
                hm_n = min(hn, int(0.012 * ctx.sr))
                if hm_n > 12:
                    sig[:hm_n] += butter_filter(ctx.rng.standard_normal(hm_n), [900.0, 2800.0], "band", order=2, sr=ctx.sr) * np.exp(-t[:hm_n] / 0.0045) * 0.09
                sig = soft_clip(sig, drive=1.18, sr=ctx.sr, oversample=2)
                # Expressive wide human velocity phrasing (0.52 -> 0.96 dynamic swells!)
                vel = (0.52 + 0.44 * (b / max(1.0, float(sec.n_bars)))) * (1.18 if idx_8 % 4 == 0 else (0.86 if idx_8 % 2 == 0 else 0.64)) * float(ctx.rng.uniform(0.76, 1.18))
                # Progressive breakdown filter ramp (2.2 kHz -> 7.8 kHz, surging smoothly over bars 12-15 into Build 2!)
                b_prog = b / max(1.0, float(sec.n_bars - 1))
                late_ramp = max(0.0, (b_prog - 0.65) / 0.35) ** 1.4
                felt_lp = float(np.clip(2200.0 + 2600.0 * vel + 1600.0 * b_prog + 2200.0 * late_ramp, 2200.0, 8200.0))
                sig = butter_filter(sig, felt_lp, "low", order=2, sr=ctx.sr)
                pan = -0.26 + 0.52 * ((idx_8 % 4) / 3.0)
                arp_scale = 0.34 if sec.is_break else 0.64
                st_p = np.column_stack([sig * np.cos((pan + 1.0) * np.pi * 0.25), sig * np.sin((pan + 1.0) * np.pi * 0.25)]) * vel * arp_scale
                out[p0:p0 + hn] += st_p
                rv[p0:p0 + hn] += st_p * 1.55
                dl[p0:p0 + hn] += st_p * 0.92
                mask[b, st] = 1

        # UNIFIED MOTIF PAYOFF: Breakdown felt-piano plays the EXACT 4-bar `anthem_melody` hook over lush strummed chords!
        # When Drop 2 hits at 01:41, the exact same melancholic minor melody returns as the soaring 9-voice supersaw anthem!
        mel_raw = ctx.patterns.get("anthem_melody")
        if mel_raw and sec.is_break:
            mel_evs, mel_len = parse_pattern_tokens(mel_raw)
            total_st_b = sec.n_bars * 16
            for cyc_m in range((total_st_b + max(16, mel_len) - 1) // max(16, mel_len)):
                for mev in mel_evs:
                    st_m = cyc_m * mel_len + mev.step_start
                    if st_m >= total_st_b:
                        break
                    bm = st_m // 16
                    if sec.vacuum_beats > 0 and bm == sec.n_bars - 1 and (st_m % 16) >= (16 - sec.vacuum_beats * 4):
                        continue
                    rub_m = float(ctx.rng.uniform(-0.020, 0.020))
                    pm0 = max(0, int(round((st_m * ctx.step_dur + rub_m) * ctx.sr)))
                    if pm0 >= n_samples:
                        break
                    # Bar 8+ emotional harmonic octave-up blossom in Breakdown Vault!
                    is_late_brk = (bm >= max(8, sec.n_bars // 2))
                    fm0 = _degree_to_hz(ctx.lead_scale, mev.degree + (2 if (is_late_brk and (bm % 4 == 3)) else 0)) * (1.0 if is_late_brk else 0.5)
                    while fm0 < (320.0 if is_late_brk else 220.0):
                        fm0 *= 2.0
                    while fm0 > (780.0 if is_late_brk else 560.0):
                        fm0 *= 0.5
                    hnm = min(n_samples - pm0, int(round(max(0.45, mev.dur_steps * ctx.step_dur * 1.4) * ctx.sr)))
                    tm = np.arange(hnm, dtype=np.float64) / ctx.sr
                    det_m = 2.0 ** (float(ctx.rng.uniform(-3.5, 3.5)) / 1200.0)
                    ph_m = float(ctx.rng.uniform(0.0, 2.0 * np.pi))
                    sm = (
                        (np.sin(2.0 * np.pi * fm0 * tm + ph_m) + 0.5 * np.sin(2.0 * np.pi * fm0 * det_m * tm + ph_m * 1.4)) * 0.44 * np.exp(-tm / 0.58)
                        + np.sin(2.0 * np.pi * fm0 * 2.0 * tm + ph_m * 0.7) * 0.24 * np.exp(-tm / 0.28)
                        + np.sin(2.0 * np.pi * fm0 * 3.0 * tm + ph_m * 1.9) * 0.11 * np.exp(-tm / 0.14)
                    ) * (1.0 - np.exp(-tm / 0.010))
                    sm = soft_clip(sm, drive=1.15, sr=ctx.sr, oversample=2)
                    # Expressive 4-bar phrase velocity arc + velocity-mapped felt-hammer LPF cutoff (1600-3800 Hz -> warm haunting felt piano!)
                    ph_arc = 0.48 + 0.48 * (0.5 - 0.5 * np.cos(2.0 * np.pi * (bm % 4) / 4.0))
                    vm = ph_arc * float(ctx.rng.uniform(0.82, 1.16)) * 0.54
                    sm = butter_filter(sm, float(np.clip(2600.0 + 3400.0 * ph_arc + 1600.0 * (bm / max(1.0, float(sec.n_bars))), 2600.0, 7600.0)), "low", order=2, sr=ctx.sr)
                    pan_m = -0.36 + 0.72 * (((bm + (st_m // 4)) % 4) / 3.0)
                    st_m_sig = np.column_stack([
                        sm * np.cos((pan_m + 1.0) * np.pi * 0.25),
                        sm * np.sin((pan_m + 1.0) * np.pi * 0.25),
                    ]) * vm
                    out[pm0:pm0 + hnm] += st_m_sig
                    rv[pm0:pm0 + hnm] += st_m_sig * 1.95
                    dl[pm0:pm0 + hnm] += st_m_sig * 1.15

        if sec.is_build:
            # In Pre-Drop Build 2, cleanly high-pass & carve 260 Hz so piano+anthem+screech NEVER pile +8 dB boxy mud!
            out = butter_filter(out, 380.0, "high", order=4, sr=ctx.sr)
            out = peaking_eq(out, 280.0, -4.5, q=1.1, sr=ctx.sr)
        else:
            # Subtle clean sub-drone tapering smoothly across 2nd half (eliminates muddy 120-350 Hz pooling!)
            t_all = np.arange(n_samples, dtype=np.float64) / ctx.sr
            prog_b = t_all / max(1.0, t_all[-1])
            sw = (0.65 + 0.35 * np.sin(2.0 * np.pi * 0.18 * t_all)) * np.clip(1.35 - 1.15 * prog_b, 0.0, 1.0)
            drone = (np.sin(2.0 * np.pi * ctx.root_f1 * t_all) * 0.55) * sw * 0.11
            fade_st = min(int(0.35 * ctx.sr), n_samples // 4)
            drone[:fade_st] *= np.linspace(0.0, 1.0, fade_st)
            fade_end = max(1, int(n_samples * 0.22))
            drone[-fade_end:] *= np.linspace(1.0, 0.0, fade_end)
            # Subtle distant low-passed warehouse heartbeat pulse in 2nd half of BREAKDOWN_VAULT (bars 8-15 -> keeps dancefloor locked in!)
            if sec.is_break and sec.n_bars >= 12:
                hb_start = int(round((sec.n_bars // 2) * ctx.bar_dur * ctx.sr))
                beat_n_b = int(round(ctx.beat_dur * ctx.sr))
                for hb_i in range(0, (sec.n_bars - sec.n_bars // 2) * 4 - 2):
                    p_hb = hb_start + hb_i * beat_n_b
                    if p_hb >= n_samples:
                        break
                    hn_hb = min(n_samples - p_hb, int(0.16 * ctx.sr))
                    thb = np.arange(hn_hb, dtype=np.float64) / ctx.sr
                    f_hb = ctx.root_f1 * (1.0 + 1.8 * np.exp(-thb / 0.022))
                    hb_sig = np.sin(np.cumsum(2.0 * np.pi * f_hb / ctx.sr)) * np.exp(-thb / 0.065) * (1.0 - np.exp(-thb / 0.008))
                    hb_prog = hb_i / max(1.0, float((sec.n_bars // 2) * 4))
                    hb_amp = (0.08 + 0.14 * hb_prog)
                    out[p_hb:p_hb + hn_hb, 0] += hb_sig * hb_amp
                    out[p_hb:p_hb + hn_hb, 1] += hb_sig * hb_amp
            # Clean subtle cathedral shimmer (-3 dB hiss above 5 kHz so felt-piano attack stays crystal clear!)
            air_amt = float(params.get("air", 0.08))
            air_c = ctx.rng.standard_normal(n_samples)
            air_s = ctx.rng.standard_normal(n_samples) * 0.44
            air_st = np.column_stack([air_c + air_s, air_c - air_s])
            air_pad = butter_filter(air_st, [3600.0, 9200.0], "band", order=2, sr=ctx.sr) * ((0.0038 + 0.0068 * np.power(prog_b, 1.3)) * (air_amt / 0.08))[:, None]
            air_pad[:fade_st] *= np.linspace(0.0, 1.0, fade_st)[:, None]
            # Reversed piano swell across final 1.2s eliminates any dead pocket before Build 2!
            sw_n = min(n_samples, int(round(1.25 * ctx.sr)))
            if sw_n > 128:
                rev_chord = out[:sw_n].copy()[::-1] * np.power(np.linspace(0.0, 1.0, sw_n), 1.8)[:, None] * 1.05
                out[-sw_n:] += rev_chord
                rv[-sw_n:] += rev_chord * 1.30
            # De-mud & brighten BREAKDOWN_VAULT: dampen modal piano peaks (527/785/984/1570 Hz) + warm open presence!
            out = butter_filter(out, 245.0, "high", order=3, sr=ctx.sr)
            out = peaking_eq(out, 360.0, -4.6, q=0.95, sr=ctx.sr)
            out = peaking_eq(out, 527.0, -4.0, q=3.8, sr=ctx.sr)
            out = peaking_eq(out, 785.0, -4.2, q=3.8, sr=ctx.sr)
            out = peaking_eq(out, 984.0, -4.0, q=3.8, sr=ctx.sr)
            out = peaking_eq(out, 1570.0, -3.2, q=3.5, sr=ctx.sr)
            out = peaking_eq(out, 3600.0, +3.2, q=0.80, sr=ctx.sr)
            out = butter_filter(out, 14200.0, "low", order=2, sr=ctx.sr)
            out[:, 0] += drone
            out[:, 1] += drone
            out += air_pad
            # Smooth 55ms cosine release at end of BREAKDOWN_VAULT (zero abrupt pad cutoff at 87.6s!)
            fe_p = min(n_samples // 4, int(0.055 * ctx.sr))
            if fe_p > 16:
                out[-fe_p:] *= (0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, fe_p))))[:, None]
        return ModuleOutput(audio=out, reverb_send=rv, delay_send=dl, step_mask=mask)

    def hud_expr(self, slot_name: str, params: Dict[str, Any], sec: SectionRenderContext) -> str:
        rev = round(float(params.get("reverb_sec", 3.8)), 1)
        air = round(float(params.get("air", 0.08)), 2)
        return f"{slot_name} = dark_pluck_piano(reverb={rev}, air={air})"

    def dsp_note(self, params: Dict[str, Any]) -> str:
        rev = round(float(params.get("reverb_sec", 3.8)), 1)
        return f"FELT PIANO ARP: rubato + sub-drone + stereo air + {rev}s FDN hall"

    def standalone_code(self) -> str:
        return '''def dark_pluck_piano(reverb: float = 3.8, air: float = 0.08, n: int = N_LOOP) -> np.ndarray:
    """Warm cinematic felt-piano arpeggio synced 1:1 to YAML `ANTHEM_CHORDS` with rubato, stereo air & 3.8s FDN hall."""
    rng = np.random.default_rng(404)
    out = np.zeros((n, 2), dtype=np.float64)
    arp_ord = (0, 1, 2, 1, 0, 2, 1, 2)
    for st_8 in range(int(np.ceil(n / (STEP_SEC * 2.0 * SR)))):
        rub = float(rng.uniform(-0.010, 0.010))
        p0 = max(0, int(round((st_8 * 2 * STEP_SEC + rub) * SR)))
        if p0 >= n:
            break
        bar_i = st_8 // 8
        ch = ANTHEM_CHORDS[(bar_i // 2) % len(ANTHEM_CHORDS)]
        deg = int(ch[arp_ord[st_8 % 8] % len(ch)])
        hn = min(n - p0, int(0.65 * SR))
        t = np.arange(hn, dtype=np.float64) / SR
        f0 = ROOT_HZ * 4.0 * SCALE_RATIOS[deg % len(SCALE_RATIOS)]
        vel = float(rng.uniform(0.76, 1.08))
        s = (np.sin(2*np.pi*f0*t)*0.65*np.exp(-t/0.40) + np.sin(2*np.pi*f0*2*t)*0.25*np.exp(-t/0.20)) * (1 - np.exp(-t/0.008)) * vel
        out[p0:p0 + hn, 0] += s * 0.44
        out[p0:p0 + hn, 1] += s * 0.40
    t_all = np.arange(n, dtype=np.float64) / SR
    drone = np.sin(2.0 * np.pi * ROOT_HZ * t_all) * (0.10 + 0.05 * np.sin(2.0 * np.pi * 0.2 * t_all))
    out[:, 0] += drone
    out[:, 1] += drone
    if float(air) > 0.0:
        sos_a = butter(2, [4800.0 / (SR * 0.5), 14500.0 / (SR * 0.5)], btype="band", output="sos")
        out += sosfilt(sos_a, rng.standard_normal((n, 2)), axis=0) * (float(air) * 0.08)
    return out + fdn_reverb_lite(out, rt60=float(reverb)) * 0.45'''


register_module(ScreechLeadModule())
register_module(SupersawUnisonModule())
register_module(DarkPluckPianoModule())
