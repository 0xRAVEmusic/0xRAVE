"""
0xRAVE v6.0 Stadium Tension Riser, Sub-Drop Boom & Crash Impact Module (`stadium_riser`).
Provides explosive drop transitions, clean downlifters into breakdowns, and kick-switch punctuation!
"""
from typing import Any, Dict
import numpy as np

from ..composer.registry import ModuleOutput, RackModule, RenderContext, SectionRenderContext, register_module
from ..dsp.filters import butter_filter, resonant_lpf_env, soft_clip


def _synth_clean_crash(sr: int, rng: np.random.Generator) -> np.ndarray:
    n = int(1.45 * sr)
    t = np.arange(n, dtype=np.float64) / sr
    c = rng.standard_normal(n)
    s = rng.standard_normal(n) * 0.36
    nl = butter_filter(c + s, [1400.0, 15200.0], "band", order=2, sr=sr)
    nr = butter_filter(c - s, [1400.0, 15200.0], "band", order=2, sr=sr)
    # Coherent metallic shimmer (ZERO phase-inverted L/R ring!) + smooth 6ms onset (ZERO slew spikes & ZERO >12 kHz cliff!)
    ring = (np.sin(2.0 * np.pi * 2680.0 * t) * 0.14 + np.sin(2.0 * np.pi * 4120.0 * t) * 0.09) * np.exp(-t / 0.055)
    atk_n = min(n // 4, int(0.006 * sr))
    atk = np.ones(n, dtype=np.float64)
    atk[:atk_n] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, atk_n)))
    env = atk * np.exp(-t / 0.44)
    out = np.column_stack([(nl + ring) * env, (nr + ring * 0.88) * env])
    out = butter_filter(soft_clip(out, drive=1.18, sr=sr, oversample=2), 16400.0, "low", order=2, sr=sr)
    return out * 0.34


def _synth_sub_boom(sr: int, root_f1: float) -> np.ndarray:
    n = int(0.62 * sr)
    t = np.arange(n, dtype=np.float64) / sr
    f = 120.0 * np.exp(-t / 0.065) + max(36.0, root_f1 * 0.94)
    sig = np.tanh(np.sin(np.cumsum(2.0 * np.pi * f / sr)) * 1.65) * (1.0 - np.exp(-t / 0.003)) * np.exp(-t / 0.24)
    return np.column_stack([sig, sig]) * 0.78


class StadiumRiserModule(RackModule):
    name = "stadium_riser"
    role = "fx"
    default_label = "FX"
    sidechain_duck = 0.45
    mix_gain = 0.85

    def render(self, ctx: RenderContext, params: Dict[str, Any], sec: SectionRenderContext, n_samples: int) -> ModuleOutput:
        out = np.zeros((n_samples, 2), dtype=np.float64)
        rv = np.zeros((n_samples, 2), dtype=np.float64)

        # 1. Explosive Drop Downbeat Crash + 120->40 Hz Sub-Drop Boom (and Kick-Switch Climax Crash + Short Finale Ring-Out!)
        if sec.is_drop:
            cr = _synth_clean_crash(ctx.sr, ctx.rng)
            bm = _synth_sub_boom(ctx.sr, ctx.root_f1)
            n_cr = min(n_samples, len(cr))
            n_bm = min(n_samples, len(bm))
            out[:n_cr] += cr[:n_cr] * 0.84
            rv[:n_cr] += cr[:n_cr] * 1.15
            out[:n_bm] += bm[:n_bm] * 0.88
            if sec.kick_switch_after is not None:
                sw_p = int(round(sec.kick_switch_after * ctx.bar_dur * ctx.sr))
                if sw_p < n_samples:
                    nc2 = min(n_samples - sw_p, len(cr))
                    nb2 = min(n_samples - sw_p, len(bm))
                    out[sw_p:sw_p + nc2] += cr[:nc2] * 0.92
                    rv[sw_p:sw_p + nc2] += cr[:nc2] * 1.25
                    out[sw_p:sw_p + nb2] += bm[:nb2] * 0.94
            if ctx.is_short and sec.n_bars >= 4:
                # Deliberate Short finale downbeat crash ring-out on final bar beat 3 (18.16s -> 18.95s smooth decay!)
                end_p = max(0, int(round((sec.n_bars - 1) * ctx.bar_dur * ctx.sr + 2.0 * ctx.beat_dur * ctx.sr)))
                if end_p < n_samples:
                    nc_e = min(n_samples - end_p, len(cr))
                    out[end_p:end_p + nc_e] += cr[:nc_e] * 0.62
                    rv[end_p:end_p + nc_e] += cr[:nc_e] * 1.25

        # 2. Smooth 2.2s High-Passed Crash + Downlifter Bridge into Breakdown (masks Drop 1 -> Breakdown seam cleanly!)
        if sec.is_break:
            dl_n = min(n_samples, int(round(ctx.bar_dur * 1.8 * ctx.sr)))
            t_d = np.arange(dl_n, dtype=np.float64) / ctx.sr
            c_n = ctx.rng.standard_normal(dl_n)
            s_n = ctx.rng.standard_normal(dl_n) * 0.28
            dl_l = resonant_lpf_env(c_n + s_n, 6400.0, 6400.0, 320.0, dl_n / ctx.sr, q=1.6, sr=ctx.sr)
            dl_r = resonant_lpf_env(c_n - s_n, 6200.0, 6200.0, 340.0, dl_n / ctx.sr, q=1.6, sr=ctx.sr)
            env = (1.0 - np.exp(-t_d / 0.008)) * np.exp(-t_d / (ctx.beat_dur * 2.0))
            dl_st = butter_filter(np.column_stack([dl_l, dl_r]), [340.0, 9200.0], "band", order=2, sr=ctx.sr) * (env * 0.46)[:, None]
            out[:dl_n] += dl_st
            rv[:dl_n] += dl_st * 1.35

        # 2a. Long Build Entry Sub-Glue Impact (smooths RAW_INTRO -> PRE_DROP_BUILD kick dropout at 25.26s!)
        if (not ctx.is_short) and sec.is_build:
            bm_b = _synth_sub_boom(ctx.sr, ctx.root_f1)
            nb_b = min(n_samples, len(bm_b))
            out[:nb_b] += bm_b[:nb_b] * 0.48
            rv[:nb_b] += bm_b[:nb_b] * 0.65

        # 2b. Short Build Bridging Sub-Drop Impact (at t=0 of LAYER_03_BUILD -> eliminates abrupt -5.5 dB step at 3.16s!)
        if ctx.is_short and sec.is_build:
            bm_s = _synth_sub_boom(ctx.sr, ctx.root_f1)
            cr_s = _synth_clean_crash(ctx.sr, ctx.rng)
            nb = min(n_samples, len(bm_s))
            nc = min(n_samples, len(cr_s))
            out[:nb] += bm_s[:nb] * 0.72
            out[:nc] += cr_s[:nc] * 0.42
            rv[:nc] += cr_s[:nc] * 0.85

        # 2c. Long Pre-Drop Build Signature Tension Hook: Bar-7 Pitch-Dropped Industrial Horn/Formant Chop!
        if (not ctx.is_short) and sec.is_build and sec.n_bars >= 8:
            h_start = int(round((sec.n_bars - 2) * ctx.bar_dur * ctx.sr))
            h_len = min(n_samples - h_start, int(round(ctx.beat_dur * 2.5 * ctx.sr)))
            if h_start >= 0 and h_len > 256:
                th = np.arange(h_len, dtype=np.float64) / ctx.sr
                f_h = (ctx.root_f1 * 4.0) * (1.25 - 0.55 * np.power(np.linspace(0.0, 1.0, h_len), 0.75))
                ph_h = np.cumsum(2.0 * np.pi * f_h / ctx.sr)
                horn = np.tanh((np.sin(ph_h) * 0.65 + np.sin(ph_h * 2.0) * 0.45 + np.sin(ph_h * 3.0) * 0.30) * 2.8)
                horn = butter_filter(horn, [280.0, 2400.0], "band", order=2, sr=ctx.sr)
                h_env = (1.0 - np.exp(-th / 0.015)) * np.exp(-th / (ctx.beat_dur * 1.1))
                h_st = np.column_stack([horn * 0.96, horn * 1.04]) * (h_env * 0.34)[:, None]
                out[h_start:h_start + h_len] += h_st
                rv[h_start:h_start + h_len] += h_st * 1.25

        # 3. Tempo-Gated Filtered White-Noise Tension Riser (finishes cleanly before pre-drop vacuum!)
        r_bars = sec.riser_last_bars if sec.riser_last_bars > 0 else (sec.n_bars if sec.is_build else 0)
        if r_bars > 0:
            vac_s = sec.vacuum_beats * ctx.beat_dur
            r_start = max(0, int(round((sec.n_bars - r_bars) * ctx.bar_dur * ctx.sr)))
            r_end = max(r_start + 256, n_samples - int(round(vac_s * ctx.sr)))
            r_len = min(n_samples - r_start, r_end - r_start)
            if r_len > 256:
                t_r = np.arange(r_len, dtype=np.float64) / ctx.sr
                prog = np.linspace(0.0, 1.0, r_len)
                c_r = ctx.rng.standard_normal(r_len)
                s_r = ctx.rng.standard_normal(r_len) * 0.50
                nl = resonant_lpf_env(c_r + s_r, 320.0, 5400.0, 5400.0, r_len / ctx.sr, q=2.6, sr=ctx.sr)
                nr = resonant_lpf_env(c_r - s_r, 340.0, 5600.0, 5600.0, r_len / ctx.sr, q=2.6, sr=ctx.sr)
                gate = 0.48 + 0.52 * (0.5 + 0.5 * np.sin(2.0 * np.pi * (1.0 / (ctx.step_dur * 2.0)) * t_r))
                ramp = np.power(prog, 1.75) * 0.24 * gate
                rs = butter_filter(np.column_stack([nl, nr]), [300.0, 6800.0], "band", order=2, sr=ctx.sr) * ramp[:, None]
                out[r_start:r_start + r_len] += rs
                rv[r_start:r_start + r_len] += rs * 0.72

        return ModuleOutput(audio=out, reverb_send=rv)

    def hud_expr(self, slot_name: str, params: Dict[str, Any], sec: SectionRenderContext) -> str:
        vb = max(1, sec.vacuum_beats) if sec.vacuum_beats else 1
        return f"{slot_name} = stadium_riser(vacuum_beats={vb})"

    def dsp_note(self, params: Dict[str, Any]) -> str:
        return "STADIUM FX: tempo-gated noise riser + 55Hz sub-drop impact"

    def standalone_code(self) -> str:
        return '''def stadium_riser(vacuum_beats: int = 1, n: int = N_LOOP) -> np.ndarray:
    """Tempo-gated stereo noise tension riser finishing cleanly before pre-drop vacuum."""
    rng = np.random.default_rng(505)
    t = np.arange(n, dtype=np.float64) / SR
    prog = np.linspace(0.0, 1.0, n)
    gate = 0.50 + 0.50 * np.sin(2.0 * np.pi * (1.0 / (STEP_SEC * 2.0)) * t)
    sos = butter(2, [340.0 / (SR * 0.5), 5200.0 / (SR * 0.5)], btype="band", output="sos")
    sig = sosfilt(sos, rng.standard_normal((n, 2)), axis=0) * (prog ** 1.8 * gate * 0.22)[:, None]
    return cut_tail(sig, beats=vacuum_beats)'''


register_module(StadiumRiserModule())
