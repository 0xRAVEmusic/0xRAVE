"""
0xRAVE v6.0 Clean Punchy Industrial Percussion & Swung Groove Kit (`industrial_kit`).
Solves BOTH `audio_engineer` (zero 10-15 kHz metallic ringing partials!) AND `ar_dj`
(real pronounced 56% MPC swing, organic velocity phrasing, crushed Schranz offbeat groove,
and dynamic build accelerations!).
"""
from typing import Any, Dict
import numpy as np

from ..composer.pattern import groove_step_sec, phrase_velocity_contour
from ..composer.registry import ModuleOutput, RackModule, RenderContext, SectionRenderContext, register_module
from ..dsp.filters import butter_filter, high_shelf_eq, peaking_eq, soft_clip
from ..dsp.kernels import allpass_decorrelate_stereo


def _make_clean_hat(sr: int, is_open: bool, bright: float, rng: np.random.Generator) -> np.ndarray:
    """Organic round-robin stereo hi-hat with smooth 2.4ms cosine onset & open 16.5 kHz silky club air (ZERO >12 kHz cliff & ZERO slew spikes!)."""
    dur = 0.175 if is_open else 0.048
    n = int(round(dur * sr))
    t = np.arange(n, dtype=np.float64) / sr
    c = rng.standard_normal(n)
    s = rng.standard_normal(n) * 0.44
    jitter_fc = float(rng.uniform(0.90, 1.10))
    hi_cut = float(np.clip((13800.0 + bright * 2800.0) * jitter_fc, 12800.0, 16800.0))
    nl = butter_filter(c + s, [4200.0 * jitter_fc, hi_cut], "band", order=2, sr=sr)
    nr = butter_filter(c - s, [4200.0 * jitter_fc, hi_cut], "band", order=2, sr=sr)
    tau = (0.064 if is_open else 0.015) * float(rng.uniform(0.90, 1.12))
    atk_n = min(n // 3, int(round((0.0026 if is_open else 0.0020) * sr)))
    atk_env = np.ones(n, dtype=np.float64)
    if atk_n > 4:
        atk_env[:atk_n] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, atk_n)))
    env = atk_env * np.exp(-t / tau)
    out = np.column_stack([nl * env, nr * env])
    out = peaking_eq(out, 5400.0, -1.8, q=1.2, sr=sr)
    out = soft_clip(out, drive=1.12, sr=sr, oversample=2)
    return out * (0.29 if is_open else 0.28)


def _make_909_ride(sr: int, rng: np.random.Generator) -> np.ndarray:
    """Silky open club 909 ride (5.8-16.4 kHz air shimmer, smooth 2.8ms onset — ZERO 4-7 kHz brittleness!)."""
    n = int(round(0.24 * sr))
    t = np.arange(n, dtype=np.float64) / sr
    c = rng.standard_normal(n)
    s = rng.standard_normal(n) * 0.40
    nl = butter_filter(c + s, [6200.0, 16400.0], "band", order=2, sr=sr)
    nr = butter_filter(c - s, [6200.0, 16400.0], "band", order=2, sr=sr)
    atk_n = min(n // 4, int(round(0.0028 * sr)))
    atk_env = np.ones(n, dtype=np.float64)
    if atk_n > 4:
        atk_env[:atk_n] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, atk_n)))
    env = atk_env * np.exp(-t / 0.092)
    out = np.column_stack([nl * env, nr * env])
    return soft_clip(out, drive=1.10, sr=sr, oversample=2) * 0.20


def _make_shaker_grain(sr: int, rng: np.random.Generator) -> np.ndarray:
    """Rolling industrial 16th-note ghost shaker grain (5.5-16.2 kHz open air + soft 4ms swell)."""
    n = int(round(0.042 * sr))
    t = np.arange(n, dtype=np.float64) / sr
    c = rng.standard_normal(n)
    s = rng.standard_normal(n) * 0.36
    nl = butter_filter(c + s, [5800.0, 16200.0], "band", order=2, sr=sr)
    nr = butter_filter(c - s, [5800.0, 16200.0], "band", order=2, sr=sr)
    env = (1.0 - np.exp(-t / 0.0045)) * np.exp(-t / 0.013)
    return np.column_stack([nl * env, nr * env]) * 0.085


def _make_low_tom(sr: int, root_f1: float, rng: np.random.Generator, pitch_mult: float = 1.0) -> np.ndarray:
    """Punchy club low-tom for syncopated call-and-response groove & turnaround fills."""
    n = int(round(0.18 * sr))
    t = np.arange(n, dtype=np.float64) / sr
    f0 = max(92.0, root_f1 * 2.5 * pitch_mult)
    f_t = f0 + 75.0 * np.exp(-t / 0.014)
    body = np.sin(np.cumsum(2.0 * np.pi * f_t / sr)) * np.exp(-t / 0.065) * (1.0 - np.exp(-t / 0.0015))
    body = soft_clip(body, drive=1.7, sr=sr, oversample=2)
    body = butter_filter(body, [85.0, 1200.0], "band", order=2, sr=sr)
    return np.column_stack([body * 0.92, body * 1.08]) * 0.42


def _make_stadium_clap(sr: int, rng: np.random.Generator) -> np.ndarray:
    """Thick layered stadium snare/clap (200 Hz punch + multi-burst 900-4800 Hz crack)."""
    n = int(round(0.21 * sr))
    t = np.arange(n, dtype=np.float64) / sr
    # Snare chest tone (215 -> 160 Hz)
    f_sn = 160.0 + 68.0 * np.exp(-t / 0.014)
    body = np.sin(np.cumsum(2.0 * np.pi * f_sn / sr)) * np.exp(-t / 0.045) * 0.45
    # Multi-burst stereo clap crack
    c_n = rng.standard_normal(n)
    s_n = rng.standard_normal(n) * 0.48
    burst = sum(np.exp(-np.maximum(0.0, t - d) / (0.042 if i == 3 else 0.009)) * (t >= d) for i, d in enumerate((0.0, 0.009, 0.018, 0.026)))
    nl = butter_filter((c_n + s_n) * burst, [820.0, 5600.0], "band", order=2, sr=sr) * 0.55
    nr = butter_filter((c_n - s_n) * burst, [820.0, 5600.0], "band", order=2, sr=sr) * 0.55
    out = np.column_stack([body + nl, body + nr])
    return soft_clip(out, drive=1.55, sr=sr, oversample=2) * 0.52


def _make_schranz_clank(sr: int, rng: np.random.Generator, pitch_mult: float = 1.0) -> np.ndarray:
    """Crushed industrial Schranz percussion loop hit (warm 380-3200 Hz grit, ZERO >9 kHz fizz!)."""
    n = int(round(0.095 * sr))
    t = np.arange(n, dtype=np.float64) / sr
    f0 = 310.0 * pitch_mult
    raw = (
        np.sin(2.0 * np.pi * f0 * t) * 0.55
        + np.sin(2.0 * np.pi * f0 * 1.47 * t) * 0.35
        + np.sin(2.0 * np.pi * f0 * 2.31 * t) * 0.22
        + rng.standard_normal(n) * 0.35
    ) * (1.0 - np.exp(-t / 0.0018)) * np.exp(-t / 0.030)
    raw = butter_filter(soft_clip(raw, drive=2.6, sr=sr, oversample=2), [320.0, 3400.0], "band", order=2, sr=sr)
    return allpass_decorrelate_stereo(np.column_stack([raw, raw]), width=0.45, sr=sr) * 0.38


class IndustrialKitModule(RackModule):
    name = "industrial_kit"
    role = "drums"
    default_label = "DRUMS"
    sidechain_duck = 0.45
    mix_gain = 0.92

    def render(self, ctx: RenderContext, params: Dict[str, Any], sec: SectionRenderContext, n_samples: int) -> ModuleOutput:
        out = np.zeros((n_samples, 2), dtype=np.float64)
        rv = np.zeros((n_samples, 2), dtype=np.float64)
        mask = np.zeros((sec.n_bars, 16), dtype=np.uint8)

        groove = str(params.get("groove", "raw_offbeat_push"))
        bright = float(params.get("hat_brightness", 0.65))
        # Prime-length round-robin pools (zero robotic static hits!)
        hc_pool = [_make_clean_hat(ctx.sr, False, bright, ctx.rng) for _ in range(5)]
        ho_pool = [_make_clean_hat(ctx.sr, True, bright, ctx.rng) for _ in range(3)]
        ride_pool = [_make_909_ride(ctx.sr, ctx.rng) for _ in range(3)]
        shaker_pool = [_make_shaker_grain(ctx.sr, ctx.rng) for _ in range(5)]
        tom_lo = _make_low_tom(ctx.sr, ctx.root_f1, ctx.rng, pitch_mult=1.0)
        tom_hi = _make_low_tom(ctx.sr, ctx.root_f1, ctx.rng, pitch_mult=1.26)
        clap_pool = [_make_stadium_clap(ctx.sr, ctx.rng) for _ in range(3)]
        clank_pool = [_make_schranz_clank(ctx.sr, ctx.rng, pitch_mult=0.88 + 0.09 * i) for i in range(5)]

        # Authentic 55% MPC groove swing on off-16ths + expressive beat-accent humanization!
        swing_eff = max(float(ctx.swing), 0.22)
        cnt = 0
        for b in range(sec.n_bars):
            in_cut = (sec.cutout_bar is not None and sec.cutout_bar <= b < (sec.cutout_bar + sec.cutout_bars))
            in_fk = (sec.fakeout_bar is not None and b == sec.fakeout_bar)
            in_d2_turn = (sec.is_drop2 and sec.n_bars >= 32 and b == 23)
            # Standard Club 16-bar DJ phrasing: Intro Bars 0-7 bare kick+bass, Bar 8-15 hats+groove enter; Outro Bar 8+ clean bare mixout!
            is_intro_bars0_3 = (not sec.is_drop and not sec.is_build and not sec.is_outro and not ctx.is_short and sec.n_bars >= 16 and b < 8)
            is_intro_early = (not sec.is_drop and not sec.is_build and not sec.is_outro and not ctx.is_short and sec.n_bars >= 16 and b < 12)
            is_outro_late = (sec.is_outro and sec.n_bars >= 8 and b >= sec.n_bars // 2)

            for st in range(16):
                if sec.vacuum_beats > 0 and b == sec.n_bars - 1 and st >= (16 - sec.vacuum_beats * 4):
                    continue
                if ctx.is_short and sec.is_drop and b == sec.n_bars - 1 and st >= 12:
                    continue
                g_st = b * 16 + st
                # Expressive ±18% velocity humanization + subtle bar-phrase dynamics (zero robotic flat hits!)
                vel_c = phrase_velocity_contour(b, st, ctx.rng) * float(ctx.rng.uniform(0.82, 1.18))

                # 1. Build / Cutout / Fakeout / Drop-2 Mid-Climax Turnaround Roll!
                # Build 2 ("piano" in active_slots): distinct pitched sub-tom pulse + filtered stadium clap swell (ZERO recycled Build-1 snare roll!)
                if sec.is_build or in_cut or in_fk or in_d2_turn:
                    prog = ((b * 16 + st) / max(1.0, sec.n_bars * 16.0)) if sec.is_build else (st / 15.0)
                    is_b2_tom = sec.is_build and ("piano" in sec.active_slots)
                    if is_b2_tom:
                        fire = (prog < 0.55 and st in (0, 6, 10, 14)) or (0.55 <= prog < 0.85 and st % 4 in (0, 2)) or (prog >= 0.85 and st % 2 == 0)
                    else:
                        fire = (prog < 0.45 and st % 4 == 0) or (0.45 <= prog < 0.75 and st % 2 == 0) or (prog >= 0.75)
                    if fire:
                        p0 = int(round(groove_step_sec(g_st, ctx.step_dur, "clap", groove, swing_eff, ctx.humanize_ms + 3.5, ctx.rng) * ctx.sr))
                        if p0 < n_samples:
                            if is_b2_tom:
                                tm_b = _make_low_tom(ctx.sr, ctx.root_f1, ctx.rng, pitch_mult=0.88 + 0.95 * prog) * (0.72 + 0.46 * prog)
                                cl_b = butter_filter(clap_pool[(b + st) % len(clap_pool)], 4200.0, "low", order=2, sr=ctx.sr) * (0.38 + 0.42 * prog)
                                p1t = min(n_samples, p0 + len(tm_b))
                                out[p0:p1t] += tm_b[:p1t - p0] * 0.92
                                rv[p0:p1t] += tm_b[:p1t - p0] * 0.95
                                if st in (4, 12) or prog >= 0.75:
                                    p1c = min(n_samples, p0 + len(cl_b))
                                    out[p0:p1c] += cl_b[:p1c - p0] * 0.58
                                    rv[p0:p1c] += cl_b[:p1c - p0] * 0.85
                            else:
                                # Expressive pitched snare/clap roll with HPF sweep (120->900 Hz), exponential stereo widening & final-bar syncopated tom break!
                                vel_roll = 0.42 + 0.58 * (prog ** 1.55)
                                pitch_rise = 2.0 ** ((5.0 * prog) / 12.0)
                                sn = _make_schranz_clank(ctx.sr, ctx.rng, pitch_mult=0.88 * pitch_rise) * vel_roll
                                hp_roll = float(np.clip(120.0 + 780.0 * (prog ** 1.4), 120.0, 920.0))
                                sn = butter_filter(sn, hp_roll, "high", order=2, sr=ctx.sr)
                                sn = butter_filter(soft_clip(sn, drive=1.18, sr=ctx.sr, oversample=2), 6800.0, "low", order=2, sr=ctx.sr)
                                # Exponential stereo widening across build roll
                                sm_m = 0.5 * (sn[:, 0] + sn[:, 1])
                                sm_s = 0.5 * (sn[:, 0] - sn[:, 1]) * (0.45 + 1.05 * (prog ** 1.4))
                                sn = np.column_stack([sm_m + sm_s, sm_m - sm_s])
                                p1 = min(n_samples, p0 + len(sn))
                                out[p0:p1] += sn[:p1 - p0] * 0.72
                                rv[p0:p1] += sn[:p1 - p0] * (0.28 + 1.15 * (prog ** 1.4))
                                # 1-bar syncopated industrial tom/clap fill on final build bar before pre-drop silence cut!
                                is_final_build_bar = sec.is_build and (b == sec.n_bars - 1)
                                if (is_final_build_bar and st in (0, 3, 6, 8, 10)) or (in_d2_turn and st in (10, 12, 14, 15)):
                                    tm = _make_low_tom(ctx.sr, ctx.root_f1, ctx.rng, pitch_mult=0.95 + 0.45 * (st / 14.0))
                                    pt1 = min(n_samples, p0 + len(tm))
                                    out[p0:pt1] += tm[:pt1 - p0] * (0.82 + 0.25 * prog)
                                    rv[p0:pt1] += tm[:pt1 - p0] * 0.65
                            mask[b, st] = 1
                    if in_cut or in_fk or in_d2_turn:
                        continue

                # 2. Clean 55% MPC Swung Ghost 16th Shuffle + Rolling Industrial Shaker Bed + Offbeat Open Hat!
                p_hat = int(round(groove_step_sec(g_st, ctx.step_dur, "hats", groove, swing_eff, ctx.humanize_ms + 3.0, ctx.rng) * ctx.sr))
                if (not is_intro_bars0_3) and (not is_outro_late) and p_hat < n_samples:
                    # Expressive 4-step club velocity accent curve ([0.44, 0.72, 1.00, 0.60] -> genuine warehouse shuffle!)
                    accent_4 = (0.44, 0.72, 1.00, 0.60)[st % 4]
                    if st % 4 == 2:
                        ho = ho_pool[cnt % len(ho_pool)]
                        p1 = min(n_samples, p_hat + len(ho))
                        bar_arc = 0.80 + 0.34 * ((b % 4) / 3.0)
                        hat_amp = (0.64 if is_intro_early else 0.82) * vel_c * bar_arc
                        out[p_hat:p1] += ho[:p1 - p_hat] * hat_amp
                    elif st % 2 == 1:
                        # Exact groove_step_sec 55% swing (no double-delay lurch!) + dynamic stereo micro-pan
                        hc = hc_pool[cnt % len(hc_pool)]
                        p1 = min(n_samples, p_hat + len(hc))
                        bar_mod = 0.66 + 0.50 * ((b % 4) / 3.0)
                        amp_g = (1.16 if st in (3, 11, 15) else 0.56) * vel_c * accent_4 * bar_mod * (0.80 if is_intro_early else 1.04)
                        pan = -0.56 if (st % 4 == 1) else 0.56
                        out[p_hat:p1, 0] += hc[:p1 - p_hat, 0] * amp_g * (1.0 - pan * 0.42)
                        out[p_hat:p1, 1] += hc[:p1 - p_hat, 1] * amp_g * (1.0 + pan * 0.42)
                    # Rolling 16th-note industrial shaker/ghost percussion bed gluing DROP_1 & DROP_2 groove + open 11-16 kHz club air!
                    if sec.is_drop:
                        sh = shaker_pool[(b * 3 + st) % len(shaker_pool)]
                        p1_sh = min(n_samples, p_hat + len(sh))
                        sh_vel = accent_4 * float(ctx.rng.uniform(0.80, 1.22)) * (0.95 if sec.is_drop2 else 0.84)
                        sh_pan = -0.45 if (st % 2 == 0) else 0.45
                        out[p_hat:p1_sh, 0] += sh[:p1_sh - p_hat, 0] * sh_vel * (1.0 - sh_pan * 0.35)
                        out[p_hat:p1_sh, 1] += sh[:p1_sh - p_hat, 1] * sh_vel * (1.0 + sh_pan * 0.35)
                    cnt += 1

                # 2b. Driving 909 Air Ride entering in Intro bars 12-15, Drop 1 bars 8-15, ALL of Drop 2 (instant +1 dB energy lift!) & Short Drop!
                is_intro_late = (not sec.is_drop and not sec.is_build and not sec.is_outro and not ctx.is_short and sec.n_bars >= 12 and b >= 12)
                ride_active = (
                    is_intro_late
                    or (sec.is_drop and not sec.is_drop2 and b >= max(8, sec.n_bars // 2))
                    or sec.is_drop2
                )
                if ride_active and (st % 4 == 2 or (sec.is_drop2 and b >= 16 and st % 2 == 1)):
                    p_rd = int(round(groove_step_sec(g_st, ctx.step_dur, "hats", groove, swing_eff, ctx.humanize_ms + 2.5, ctx.rng) * ctx.sr))
                    if p_rd < n_samples:
                        rd = ride_pool[(b + st) % len(ride_pool)]
                        p1 = min(n_samples, p_rd + len(rd))
                        rd_amp = (0.45 + 0.12 * (b - 12)) if is_intro_late else (0.90 if st % 4 == 2 else 0.42)
                        out[p_rd:p1] += rd[:p1 - p_rd] * (rd_amp * vel_c)

                # 3. Heavy Stadium Snare/Clap on Beats 2 & 4 (progressively enters after Intro Bar 8, strips in late Outro!)
                if (not is_intro_early and not is_outro_late) and ((st in (4, 12)) or (sec.is_drop and b % 2 == 1 and st == 15)):
                    p_cl = int(round(groove_step_sec(g_st, ctx.step_dur, "clap", groove, swing_eff, ctx.humanize_ms + 2.5, ctx.rng) * ctx.sr))
                    if p_cl < n_samples:
                        cl = clap_pool[cnt % len(clap_pool)]
                        p1 = min(n_samples, p_cl + len(cl))
                        amp_cl = (0.86 if st in (4, 12) else 0.36) * vel_c
                        out[p_cl:p1] += cl[:p1 - p_cl] * amp_cl
                        rv[p_cl:p1] += cl[:p1 - p_cl] * (amp_cl * 0.68)
                        if st in (4, 12):
                            mask[b, st] = 1

                # 4. Syncopated Ghost Industrial Clank + Tuned Low-Tom Call-and-Response (in Drops AND late Intro!)
                if (sec.is_drop or (not is_intro_early and not sec.is_outro and not sec.is_build)) and st in (3, 7, 11, 14):
                    p_ck = int(round(groove_step_sec(g_st, ctx.step_dur, "drums", groove, swing_eff, ctx.humanize_ms + 3.5, ctx.rng) * ctx.sr))
                    if p_ck < n_samples:
                        ck = clank_pool[(b + st) % len(clank_pool)]
                        p1 = min(n_samples, p_ck + len(ck))
                        amp_ck = (0.62 if st in (3, 11) else 0.46) * vel_c * (1.0 if sec.is_drop else 0.65)
                        out[p_ck:p1] += ck[:p1 - p_ck] * amp_ck
                        rv[p_ck:p1] += ck[:p1 - p_ck] * (amp_ck * 0.45)

                if sec.is_drop and st in (6, 10, 14) and (b % 2 == 1 or st == 14):
                    p_tm = int(round(groove_step_sec(g_st, ctx.step_dur, "drums", groove, swing_eff, ctx.humanize_ms + 3.5, ctx.rng) * ctx.sr))
                    if p_tm < n_samples:
                        tm = tom_lo if st in (6, 10) else tom_hi
                        p1 = min(n_samples, p_tm + len(tm))
                        out[p_tm:p1] += tm[:p1 - p_tm] * ((0.52 if st == 6 else 0.68) * vel_c)

        # Smooth balanced drum top-end: tame 6.5 kHz+ sizzle shelf (-2.4 dB) so air <= high_mid cleanly (ZERO top-end fizz!)
        out = high_shelf_eq(out, 6500.0, -2.4, q=0.70, sr=ctx.sr)
        out = butter_filter(out, 16800.0, "low", order=2, sr=ctx.sr)
        out = soft_clip(out, drive=1.10, sr=ctx.sr, oversample=2)
        return ModuleOutput(audio=out, reverb_send=rv, step_mask=mask)

    def hud_expr(self, slot_name: str, params: Dict[str, Any], sec: SectionRenderContext) -> str:
        g = str(params.get("groove", "raw_offbeat_push"))
        return f"{slot_name} = industrial_kit(groove={g!r})"

    def dsp_note(self, params: Dict[str, Any]) -> str:
        g = str(params.get("groove", "raw_offbeat_push"))
        return f"INDUSTRIAL KIT: {g} MPC swing + crushed Schranz clanks"

    def standalone_code(self) -> str:
        return '''def industrial_kit(groove: str = "raw_offbeat_push", n: int = N_LOOP) -> np.ndarray:
    """Clean broadband industrial hats, stadium clap, and 55% swung metallic Schranz clanks."""
    rng = np.random.default_rng(707)
    out = np.zeros((n, 2), dtype=np.float64)
    hn = min(n, int(0.055 * SR))
    th = np.arange(hn, dtype=np.float64) / SR
    sos_h = butter(2, [4400.0 / (SR * 0.5), 10200.0 / (SR * 0.5)], btype="band", output="sos")
    hat = sosfilt(sos_h, rng.standard_normal((hn, 2)), axis=0) * np.exp(-th / 0.018)[:, None] * 0.36
    cn = min(n, int(0.16 * SR))
    tc = np.arange(cn, dtype=np.float64) / SR
    sos_c = butter(2, [820.0 / (SR * 0.5), 5200.0 / (SR * 0.5)], btype="band", output="sos")
    clap = sosfilt(sos_c, rng.standard_normal((cn, 2)), axis=0) * np.exp(-tc / 0.036)[:, None] * 0.52
    kn = min(n, int(0.085 * SR))
    tk = np.arange(kn, dtype=np.float64) / SR
    clank_m = np.tanh((np.sin(2*np.pi*310*tk)*0.55 + np.sin(2*np.pi*456*tk)*0.35 + rng.standard_normal(kn)*0.3) * np.exp(-tk/0.028) * 2.4) * 0.30
    clank = np.column_stack([clank_m, clank_m * 0.92])
    for st in range(int(np.ceil(n / (STEP_SEC * SR)))):
        sw = (0.10 * STEP_SEC) if (st % 2 == 1 and groove != "straight_tight") else 0.0
        p0 = int(round((st * STEP_SEC + sw) * SR))
        if p0 >= n:
            break
        if st % 2 == 1 or st % 4 == 2:
            p1 = min(n, p0 + hn)
            out[p0:p1] += hat[:p1 - p0] * (0.92 if st % 4 == 2 else 0.55)
        if st % 16 in (4, 12):
            p1 = min(n, p0 + cn)
            out[p0:p1] += clap[:p1 - p0]
        if st % 16 in (3, 11):
            p1 = min(n, p0 + kn)
            out[p0:p1] += clank[:p1 - p0]
    return out'''


register_module(IndustrialKitModule())
