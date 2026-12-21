"""
0xRAVE v6.0 Pure-Python Physical-Modeling Turkic / Steppe Ethno-Rave Rack Modules (Flagship v2):
  - `steppe_war_kick`: Stretched-hide tribal war-drum + 49 Hz mono club sub kick
  - `steppe_gallop_kick`: Drop 2 Climax cavalry gallop kick-switch with syncopated Bessel war-tom pickups
  - `khoomei_throat_bass`: Khöömei / Kargyraa throat-singing 3-band F1/F2/F3 vocal-tract formant sub-bass
  - `steppe_war_drums`: Bessel-modeled Büyük Savaş Davulu (war toms), swung daf/frame-drum groove & airy bronze ride/shakers
  - `dombra_pluck`: Warm woody Numba Karplus-Strong Kazakh Dombra + open D3 drone + Drop 2 call-and-response dynamics
  - `kobyz_sybyzgy_lead`: Organic bowed horsehair Kobyz + breathy Sybyzgy steppe flute over 5-voice fifth-drone strings
  - `steppe_break_kopuz`: Meditative Karplus-Strong Kopuz arpeggio + solemn 49/73.4 Hz steppe fifth drone & canyon breeze
  - `steppe_horn_riser`: Epic Surnay / Steppe brass war-horn swell, canyon wind riser & wide Beat-1 sub-boom + bronze crash

100% deterministic Python/NumPy/SciPy/Numba math — ZERO samples, ZERO DAW, 0% AI Audio.
"""
from typing import Any, Dict, List
import numpy as np
from numba import njit

from ..composer.pattern import parse_pattern_tokens
from ..composer.registry import (
    ModuleOutput,
    RackModule,
    RenderContext,
    SectionRenderContext,
    register_module,
)
from ..dsp.filters import butter_filter, high_shelf_eq, mono_maker, peaking_eq, soft_clip
from ..dsp.groove import instrument_step_time_sec


# ─────────────────────────────────────────────────────────────────────────────
# Numba Physical-Modeling Waveguide Kernels
# ─────────────────────────────────────────────────────────────────────────────
@njit(cache=True)
def _ks_pluck_kernel(
    exc: np.ndarray,
    n_out: int,
    delay_f: float,
    decay: float,
    brightness: float,
) -> np.ndarray:
    """Fractional-delay Karplus-Strong plucked string waveguide (concert-tuned Kazakh Dombra / Kopuz)."""
    out = np.zeros(n_out, dtype=np.float64)
    d_int = int(delay_f)
    if d_int < 2:
        d_int = 2
    frac = delay_f - d_int
    buf_len = d_int + 4
    buf = np.zeros(buf_len, dtype=np.float64)
    n_exc = len(exc)
    for i in range(min(d_int, n_exc)):
        buf[i] = exc[i]

    b0 = 0.48 + 0.36 * brightness
    b1 = 1.0 - b0
    wp = 0
    prev_lp = 0.0
    for i in range(n_out):
        r0 = wp - d_int
        if r0 < 0:
            r0 += buf_len
        r1 = r0 - 1
        if r1 < 0:
            r1 += buf_len
        samp = buf[r0] * (1.0 - frac) + buf[r1] * frac
        lp = b0 * samp + b1 * prev_lp
        prev_lp = lp
        fb = lp * decay
        if i < n_exc:
            fb += exc[i] * 0.25
        buf[wp] = fb
        out[i] = samp
        wp += 1
        if wp >= buf_len:
            wp = 0
    return out


@njit(cache=True)
def _svf_bandpass_sweep(x: np.ndarray, fc_arr: np.ndarray, q: float, sr: float) -> np.ndarray:
    """Time-varying zero-delay TPT State-Variable Bandpass filter for living Khöömei throat formants."""
    n = len(x)
    out = np.zeros(n, dtype=np.float64)
    ic1 = 0.0
    ic2 = 0.0
    k = 1.0 / max(0.7, q)
    inv_sr = 1.0 / sr
    for i in range(n):
        fc = fc_arr[i]
        if fc < 60.0:
            fc = 60.0
        elif fc > sr * 0.42:
            fc = sr * 0.42
        g = np.tan(np.pi * fc * inv_sr)
        a1 = 1.0 / (1.0 + g * (g + k))
        a2 = g * a1
        a3 = g * a2
        v3 = x[i] - ic2
        v1 = a1 * ic1 + a2 * v3
        v2 = ic2 + a2 * ic1 + a3 * v3
        ic1 = 2.0 * v1 - ic1
        ic2 = 2.0 * v2 - ic2
        out[i] = v1
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 1. STEPPE WAR KICK & HORDE GALLOP KICK
# ─────────────────────────────────────────────────────────────────────────────
def _synth_steppe_war_kick_hit(
    sr: int,
    root_f1: float,
    drive: float,
    tail_ms: float,
    rng: np.random.Generator,
    is_gallop: bool = False,
) -> np.ndarray:
    dur = max(0.28, min(0.46, (tail_ms + 130.0) * 0.001))
    n = int(round(dur * sr))
    t = np.arange(n, dtype=np.float64) / sr

    tau_sub = max(0.095, tail_ms * 0.00095)
    sweep_hi = 155.0 if is_gallop else 132.0
    f_k = root_f1 + sweep_hi * np.exp(-t / 0.019) + 38.0 * np.exp(-t / 0.056)
    ph = np.cumsum(2.0 * np.pi * f_k / sr)
    body = (np.sin(ph) * 0.90 + np.sin(ph * 2.0) * 0.20 + np.sin(ph * 3.0) * 0.06) * np.exp(-t / tau_sub)
    body *= (1.0 - np.exp(-t / 0.0014))
    body = soft_clip(body, drive=float(np.clip(drive, 1.4, 3.6)), sr=sr, oversample=4)

    mal_n = min(n, int(0.046 * sr))
    tm = t[:mal_n]
    f_mal = 155.0 + 350.0 * np.exp(-tm / 0.0085)
    mallet = np.sin(np.cumsum(2.0 * np.pi * f_mal / sr)) * np.exp(-tm / 0.016) * (1.0 - np.exp(-tm / 0.0008))
    skin_n = min(n, int(0.016 * sr))
    skin = butter_filter(rng.standard_normal(skin_n), [1600.0, 5200.0], "band", order=2, sr=sr)
    skin *= np.exp(-np.arange(skin_n) / (0.0038 * sr)) * (1.0 - np.exp(-np.arange(skin_n) / (0.0005 * sr)))

    sig = body * 0.92
    sig[:mal_n] += mallet * (0.54 if is_gallop else 0.46)
    sig[:skin_n] += skin * (0.48 if is_gallop else 0.38)
    sig = peaking_eq(sig, 96.0, +2.0, q=1.1, sr=sr)
    sig = peaking_eq(sig, 235.0, -3.4, q=1.15, sr=sr)
    # Crisp +3.2 dB wooden beater attack @ 3.2 kHz so kick cuts cleanly through dense Drop 1 & Drop 2!
    sig = peaking_eq(sig, 3200.0, +3.4, q=1.3, sr=sr)
    sig = butter_filter(sig, 8200.0, "low", order=2, sr=sr)
    sig = butter_filter(sig, 26.0, "high", order=2, sr=sr)
    fade_n = min(n // 5, int(0.022 * sr))
    sig[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)
    return sig


def _synth_cavalry_sub_tom(sr: int, root_f1: float, rng: np.random.Generator) -> np.ndarray:
    """Deep cavalry double-gallop war tom (Bessel circular membrane modes)."""
    n = int(0.24 * sr)
    t = np.arange(n, dtype=np.float64) / sr
    f0 = root_f1 * 2.0
    f_t = f0 + 95.0 * np.exp(-t / 0.018)
    ph = np.cumsum(2.0 * np.pi * f_t / sr)
    mem = (
        np.sin(ph) * 0.78
        + np.sin(ph * 1.59) * 0.24 * np.exp(-t / 0.045)
        + np.sin(ph * 2.14) * 0.12 * np.exp(-t / 0.028)
    ) * np.exp(-t / 0.092) * (1.0 - np.exp(-t / 0.0012))
    atk = butter_filter(rng.standard_normal(n), [950.0, 3400.0], "band", order=2, sr=sr) * np.exp(-t / 0.006) * 0.22
    sig = soft_clip(mem + atk, drive=1.55, sr=sr, oversample=2)
    return butter_filter(sig, 68.0, "high", order=2, sr=sr)


def _render_steppe_kick(
    ctx: RenderContext,
    params: Dict[str, Any],
    sec: SectionRenderContext,
    n_samples: int,
    is_gallop_default: bool = False,
) -> ModuleOutput:
    out = np.zeros((n_samples, 2), dtype=np.float64)
    rv = np.zeros((n_samples, 2), dtype=np.float64)
    triggers: List[int] = []
    mask = np.zeros((sec.n_bars, 16), dtype=np.uint8)

    drive = float(params.get("drive", 2.25))
    tail_ms = float(params.get("tail_ms", 185.0))
    sw_mod = str(params.get("switch_module") or "")

    eff_drive = drive * (1.14 if sec.is_drop else 0.88)
    hit_a = _synth_steppe_war_kick_hit(ctx.sr, ctx.root_f1, eff_drive, tail_ms, ctx.rng, is_gallop=is_gallop_default)
    hit_sw = _synth_steppe_war_kick_hit(ctx.sr, ctx.root_f1, drive * 1.24, tail_ms * 0.94, ctx.rng, is_gallop=True)
    hit_ghost = butter_filter(hit_a, 78.0, "high", order=3, sr=ctx.sr) * 0.56
    gal_tom = _synth_cavalry_sub_tom(ctx.sr, ctx.root_f1, ctx.rng)

    for b in range(sec.n_bars):
        if sec.fakeout_bar is not None and b == sec.fakeout_bar:
            continue
        if sec.cutout_bar is not None and sec.cutout_bar <= b < (sec.cutout_bar + sec.cutout_bars):
            continue
        if sec.is_build and sec.n_bars >= 8 and b >= sec.n_bars - 1:
            continue

        use_sw = is_gallop_default or (sec.kick_switch_after is not None and b >= sec.kick_switch_after and bool(sw_mod))
        cur_hit = hit_sw if use_sw else hit_a

        for st in range(16):
            if sec.vacuum_beats > 0 and b == sec.n_bars - 1 and st >= (16 - sec.vacuum_beats * 4):
                continue
            if ctx.is_short and sec.is_drop and b == sec.n_bars - 1 and st >= 12:
                continue
            # 1-beat breathing turnaround pocket on Bar 7 & Bar 15 of Drops (lets groove & canyon reverb breathe!)
            if (not ctx.is_short) and sec.is_drop and (b in (7, 15, 19)) and st >= 12:
                continue

            is_down = (st % 4 == 0)
            is_gal_ghost = sec.is_drop and (
                (use_sw and st in (3, 14) and (b % 2 == 1))
                or ((not use_sw) and (b % 4 == 3) and st == 14)
            )
            if not (is_down or is_gal_ghost):
                continue

            p0 = int(round((b * 16 + st) * ctx.step_dur * ctx.sr))
            if p0 >= n_samples:
                break
            if is_down:
                sig = cur_hit
                amp = 1.07 if use_sw else 1.0
                triggers.append(p0)
                mask[b, st] = 1
            else:
                sig = gal_tom if use_sw else hit_ghost
                amp = 0.62 if use_sw else 0.64
                mask[b, st] = 1

            p1 = min(n_samples, p0 + len(sig))
            out[p0:p1, 0] += sig[:p1 - p0] * amp
            out[p0:p1, 1] += sig[:p1 - p0] * amp

            # Scroll-stopping resonant Beat-1 Steppe War-Tom + Sub-Impact Slam on Short Layer 1 (t=0.0s)!
            if ctx.is_short and b == 0 and st == 0 and "layer_01" in sec.name.lower():
                pt1 = min(n_samples, p0 + len(gal_tom))
                out[p0:pt1, 0] += gal_tom[:pt1 - p0] * 0.88
                out[p0:pt1, 1] += gal_tom[:pt1 - p0] * 0.88
                rv[p0:pt1, 0] += gal_tom[:pt1 - p0] * 0.35
                rv[p0:pt1, 1] += gal_tom[:pt1 - p0] * 0.38

            if is_down and (sec.is_drop or use_sw):
                rv_k = butter_filter(sig[:p1 - p0], [280.0, 1750.0], "band", order=2, sr=ctx.sr) * (0.24 if use_sw else 0.16)
                rv[p0:p1, 0] += rv_k * 0.96
                rv[p0:p1, 1] += rv_k * 1.04

    return ModuleOutput(audio=out, reverb_send=rv, kick_triggers=triggers, step_mask=mask)


class SteppeWarKickModule(RackModule):
    name = "steppe_war_kick"
    role = "kick"
    default_label = "WAR KICK"
    sidechain_duck = 0.0
    mix_gain = 1.0

    def render(self, ctx: RenderContext, params: Dict[str, Any], sec: SectionRenderContext, n_samples: int) -> ModuleOutput:
        return _render_steppe_kick(ctx, params, sec, n_samples, is_gallop_default=False)

    def hud_expr(self, slot_name: str, params: Dict[str, Any], sec: SectionRenderContext) -> str:
        drv = round(float(params.get("drive", 2.25)), 2)
        tms = int(round(float(params.get("tail_ms", 185.0))))
        return f"{slot_name} = steppe_war_kick(drive={drv}, tail_ms={tms})"

    def dsp_note(self, params: Dict[str, Any]) -> str:
        drv = round(float(params.get("drive", 2.25)), 2)
        return f"WAR KICK: 49Hz hide sub + mallet knock ({drv}x sat)"

    def standalone_code(self) -> str:
        return '''
def steppe_war_kick(drive: float = 2.25, tail_ms: float = 185.0, n: int = N_LOOP) -> np.ndarray:
    """Stretched-hide tribal war-drum kick locked to ROOT_HZ (49.0 Hz G1)."""
    out = np.zeros(n, dtype=np.float64)
    hn = min(n, int(0.32 * SR))
    t = np.arange(hn, dtype=np.float64) / SR
    f_k = ROOT_HZ + 132.0 * np.exp(-t / 0.019) + 38.0 * np.exp(-t / 0.056)
    ph = np.cumsum(2.0 * np.pi * f_k / SR)
    body = np.tanh((np.sin(ph) * 0.90 + np.sin(ph * 2.0) * 0.20) * np.exp(-t / (tail_ms * 0.00095)) * drive)
    mal = np.sin(np.cumsum(2.0 * np.pi * (155.0 + 350.0 * np.exp(-t / 0.0085)) / SR)) * np.exp(-t / 0.016) * 0.46
    hit = body * 0.90 + mal
    for b in range(int(round(n / (BEAT_SEC * SR)))):
        p0 = int(round(b * BEAT_SEC * SR))
        p1 = min(n, p0 + hn)
        out[p0:p1] += hit[:p1 - p0]
    return stereo(out * 0.82)
'''


class SteppeGallopKickModule(RackModule):
    name = "steppe_gallop_kick"
    role = "kick"
    default_label = "HORDE KICK"
    sidechain_duck = 0.0
    mix_gain = 1.0

    def render(self, ctx: RenderContext, params: Dict[str, Any], sec: SectionRenderContext, n_samples: int) -> ModuleOutput:
        return _render_steppe_kick(ctx, params, sec, n_samples, is_gallop_default=True)

    def hud_expr(self, slot_name: str, params: Dict[str, Any], sec: SectionRenderContext) -> str:
        drv = round(float(params.get("drive", 2.25)) * 1.24, 2)
        tms = int(round(float(params.get("tail_ms", 185.0)) * 0.94))
        return f"{slot_name} = steppe_gallop_kick(drive={drv}, tail_ms={tms})"

    def dsp_note(self, params: Dict[str, Any]) -> str:
        drv = round(float(params.get("drive", 2.25)) * 1.24, 2)
        return f"HORDE GALLOP: {drv}x war-kick + cavalry membrane toms"

    def standalone_code(self) -> str:
        return '''
def steppe_gallop_kick(drive: float = 2.79, tail_ms: float = 174.0, n: int = N_LOOP) -> np.ndarray:
    """Climax cavalry gallop war-kick with syncopated Bessel-modeled sub-tom pickups."""
    out = steppe_war_kick(drive=drive, tail_ms=tail_ms, n=n)[:, 0].copy()
    tn = min(n, int(0.18 * SR))
    t = np.arange(tn, dtype=np.float64) / SR
    ph = np.cumsum(2.0 * np.pi * (ROOT_HZ * 2.0 + 95.0 * np.exp(-t / 0.018)) / SR)
    tom = np.tanh((np.sin(ph) * 0.78 + np.sin(ph * 1.59) * 0.24) * np.exp(-t / 0.085) * 1.5) * 0.52
    for b in range(N_BARS):
        if b % 2 == 1:
            for st in (3, 14):
                p0 = int(round((b * 16 + st) * STEP_SEC * SR))
                p1 = min(n, p0 + tn)
                if p1 > p0:
                    out[p0:p1] += tom[:p1 - p0]
    return stereo(out)
'''


# ─────────────────────────────────────────────────────────────────────────────
# 2. KHÖÖMEI / KARGYRAA THROAT-SINGING FORMANT SUB-BASS
# ─────────────────────────────────────────────────────────────────────────────
class KhoomeiThroatBassModule(RackModule):
    name = "khoomei_throat_bass"
    role = "bass"
    default_label = "THROAT BASS"
    sidechain_duck = 0.92
    mix_gain = 1.0

    def render(self, ctx: RenderContext, params: Dict[str, Any], sec: SectionRenderContext, n_samples: int) -> ModuleOutput:
        out = np.zeros((n_samples, 2), dtype=np.float64)
        rv = np.zeros((n_samples, 2), dtype=np.float64)
        mask = np.zeros((sec.n_bars, 16), dtype=np.uint8)

        drive = float(params.get("drive", 2.3))
        formant_mix = float(params.get("formant_mix", 0.58))
        prog_degrees = params.get("root_degrees") or [0, 5, 6, 4]

        f_sub_arr = np.full(n_samples, ctx.root_f1, dtype=np.float64)
        f_glottal_arr = np.full(n_samples, ctx.root_f1 * 2.0, dtype=np.float64)
        gate_arr = np.zeros(n_samples, dtype=np.float64)

        # Syncopated rolling steppe gallop bassline (varies across 4-bar phrase + bar-8/16 pocket drops -> ZERO robotic loop!)
        for b in range(sec.n_bars):
            if sec.fakeout_bar is not None and b == sec.fakeout_bar:
                continue
            if sec.cutout_bar is not None and sec.cutout_bar <= b < (sec.cutout_bar + sec.cutout_bars):
                continue

            deg = int(prog_degrees[b % len(prog_degrees)])
            f_note = ctx.bass_scale[deg % len(ctx.bass_scale)]
            while f_note < 41.0:
                f_note *= 2.0
            while f_note > 66.0:
                f_note *= 0.5

            if sec.is_drop:
                # Alternate driving 16th-gallop push (bars 0,2) with syncopated dotted-8th steppe bounce (bars 1,3)
                active_steps = (1, 2, 3, 6, 7, 10, 11, 14, 15) if (b % 2 == 0) else (2, 3, 6, 9, 10, 14, 15)
            elif sec.is_build:
                # Pulsing low-passed sub bed under Build (prevents hollow -16.5 dBFS Short build dip!)
                active_steps = (0, 2, 4, 6, 8, 10, 12, 14)
            else:
                active_steps = (2, 3, 6, 10, 11, 14) if (b >= 4) else (2, 6, 10, 14)

            is_pocket_turn = (not ctx.is_short) and sec.is_drop and (b in (7, 15, 19))

            for st in active_steps:
                if sec.vacuum_beats > 0 and b == sec.n_bars - 1 and st >= (16 - sec.vacuum_beats * 4):
                    continue
                if ctx.is_short and sec.is_drop and b == sec.n_bars - 1 and st >= 12:
                    continue
                if is_pocket_turn and st >= 12:
                    continue
                # Swung offbeat bass timing with organic micro-velocity for non-robotic club pocket!
                t_st = b * ctx.bar_dur + instrument_step_time_sec(st, ctx.step_dur, "bass", ctx.swing, ctx.humanize_ms, ctx.rng)
                p0 = int(round(t_st * ctx.sr))
                dur_s = ctx.step_dur * (1.22 if (st % 4 == 2) else (0.72 if st in (1, 9) else 0.92))
                p1 = min(n_samples, p0 + int(round(dur_s * ctx.sr)))
                if p1 <= p0 + 16:
                    continue
                # Occasional fifth/octave throat-bass accent on step 11 / 14 for melodic motion!
                use_fifth = sec.is_drop and (b % 4 in (1, 3)) and (st == 14)
                f_step = f_note * (1.4983 if use_fifth else 1.0)
                f_sub_arr[p0:p1] = f_note
                f_glottal_arr[p0:p1] = f_step * 2.0
                ln = p1 - p0
                u = np.linspace(0.0, 1.0, ln)
                env = np.power(np.minimum(u / 0.14, 1.0), 0.7) * np.power(np.maximum(1.0 - u, 0.0), 0.35)
                vel_b = float(ctx.rng.uniform(0.91, 1.09))
                base_amp = 1.0 if (st % 4 == 2) else (0.58 if st in (1, 9) else 0.76)
                if sec.is_build:
                    base_amp *= 0.66
                gate_arr[p0:p1] = np.maximum(gate_arr[p0:p1], env * base_amp * vel_b)
                if st % 4 == 2:
                    mask[b, st] = 1

        f_sub_sm = butter_filter(f_sub_arr, 28.0, "low", order=1, sr=ctx.sr)
        f_glo_sm = butter_filter(f_glottal_arr, 28.0, "low", order=1, sr=ctx.sr)
        ph_sub = np.cumsum(2.0 * np.pi * f_sub_sm / ctx.sr)
        ph_glo = np.cumsum(2.0 * np.pi * f_glo_sm / ctx.sr)

        sub_core = (np.sin(ph_sub) * 0.86 + np.sin(ph_sub * 2.0) * 0.14) * gate_arr
        sub_core = butter_filter(sub_core, 122.0, "low", order=3, sr=ctx.sr)

        saw_g = 2.0 * ((ph_glo / (2.0 * np.pi)) % 1.0) - 1.0
        pulse_g = np.tanh((saw_g * 0.64 + np.sin(ph_sub) * 0.52 + np.sin(ph_glo * 1.5) * 0.24) * drive) * gate_arr

        # Authentic Khöömei / Sygyt vocal-tract formants (sharper high-Q F2/F3 whistling overtone sweep!)
        # In Short Layer 1 (0:00-1.94s), spotlight unmistakable throat-singing overtones immediately for 0-2s scroll-stop!
        is_short_l1_b = ctx.is_short and ("layer_01" in sec.name.lower())
        eff_fmt_mix = formant_mix * (1.42 if is_short_l1_b else 1.0)
        t_all = np.arange(n_samples, dtype=np.float64) / ctx.sr
        lfo = 0.5 - 0.5 * np.cos(2.0 * np.pi * t_all / max(1.0, ctx.bar_dur * (1.0 if is_short_l1_b else 2.0)))
        lfo_slow = 0.5 - 0.5 * np.cos(2.0 * np.pi * t_all / max(1.0, ctx.bar_dur * 4.0))
        c_curve = np.geomspace(max(240.0, sec.cutoff_start), max(240.0, sec.cutoff_end), n_samples)
        c_norm = np.clip((np.log2(c_curve) - np.log2(280.0)) / (np.log2(3400.0) - np.log2(280.0)), 0.0, 1.0)

        f1_hz = 270.0 + 95.0 * lfo_slow
        f2_hz = 740.0 + (680.0 + 260.0 * c_norm) * lfo
        f3_hz = 1720.0 + 540.0 * np.sin(2.0 * np.pi * t_all / max(1.0, ctx.bar_dur * 1.5) + 0.6)

        fmt1 = _svf_bandpass_sweep(pulse_g, f1_hz, 4.2, float(ctx.sr)) * 0.78
        fmt2 = _svf_bandpass_sweep(pulse_g, f2_hz, 7.2 if is_short_l1_b else 6.8, float(ctx.sr)) * (0.96 + 0.36 * c_norm)
        fmt3 = _svf_bandpass_sweep(pulse_g, f3_hz, 8.6 if is_short_l1_b else 8.2, float(ctx.sr)) * (0.48 + 0.24 * c_norm)

        throat_mid = fmt1 + fmt2 * 0.94 + fmt3 * 0.68
        # Symmetric M/S stereo formant breadth above 360 Hz (widens midrange naturally, 0.0 dB L/R skew!)
        throat_side = butter_filter(fmt2 * 0.48 - fmt3 * 0.32, 360.0, "high", order=2, sr=ctx.sr)
        if not sec.is_drop and not is_short_l1_b:
            lp_fc = 920.0 if sec.is_build else float(np.clip(np.sqrt(sec.cutoff_start * sec.cutoff_end), 540.0, 2400.0))
            throat_mid = butter_filter(throat_mid, lp_fc, "low", order=2, sr=ctx.sr)

        # Slightly trimmed sub_core (0.82) + carved 220 Hz low-mid + bright vocal formant presence!
        left = sub_core * 0.82 + (throat_mid + throat_side) * eff_fmt_mix
        right = sub_core * 0.82 + (throat_mid - throat_side) * eff_fmt_mix
        sig = np.column_stack([left, right])
        sig = peaking_eq(sig, 225.0, -3.2, q=1.15, sr=ctx.sr)
        sig = peaking_eq(sig, 3100.0, -1.6, q=1.5, sr=ctx.sr)
        sig = butter_filter(sig, 4400.0, "low", order=2, sr=ctx.sr)
        sig = mono_maker(sig, cutoff_hz=125.0, sr=ctx.sr)

        out[:] = sig
        rv[:] = butter_filter(np.column_stack([throat_mid + throat_side, throat_mid - throat_side]), [420.0, 3600.0], "band", order=2, sr=ctx.sr) * (0.28 * eff_fmt_mix)
        return ModuleOutput(audio=out, reverb_send=rv, step_mask=mask)

    def hud_expr(self, slot_name: str, params: Dict[str, Any], sec: SectionRenderContext) -> str:
        drv = round(float(params.get("drive", 2.3)), 2)
        fm = round(float(params.get("formant_mix", 0.56)), 2)
        return f"{slot_name} = khoomei_throat_bass(drive={drv}, fmt={fm})"

    def dsp_note(self, params: Dict[str, Any]) -> str:
        return "KHÖÖMEI BASS: 49Hz mono sub + F1/F2/F3 vocal formants"

    def standalone_code(self) -> str:
        return '''
def khoomei_throat_bass(drive: float = 2.3, fmt: float = 0.62, n: int = N_LOOP) -> np.ndarray:
    """Khöömei / Kargyraa throat-singing 3-band F1/F2/F3 vocal-tract formant sub-bass with 4-bar chord-root movement."""
    t = np.arange(n, dtype=np.float64) / SR
    bar_i = (t / BAR_SEC).astype(int) % 4
    root_degs = (0, 5, 6, 4)
    f_arr = np.array([ROOT_HZ * SCALE_RATIOS[root_degs[bi] % len(SCALE_RATIOS)] for bi in bar_i], dtype=np.float64)
    f_arr = np.where(f_arr > 66.0, f_arr * 0.5, f_arr)
    ph = np.cumsum(2.0 * np.pi * f_arr / SR)
    step_i = (t / STEP_SEC).astype(int) % 16
    u = (t % STEP_SEC) / STEP_SEC
    gate = np.where((step_i % 4) >= 2, np.sin(np.pi * np.clip(u, 0.0, 1.0)) ** 0.6, 0.0)
    sub = np.sin(ph) * gate * 0.84
    glo = np.tanh((2.0 * ((ph * 2.0 / (2.0 * np.pi)) % 1.0) - 1.0 + 0.5 * np.sin(ph)) * drive) * gate
    lfo = 0.5 - 0.5 * np.cos(2.0 * np.pi * t / (BAR_SEC * 2.0))
    sos1 = butter(2, [240.0 / (SR * 0.5), 420.0 / (SR * 0.5)], btype="band", output="sos")
    sos2 = butter(2, [640.0 / (SR * 0.5), 1340.0 / (SR * 0.5)], btype="band", output="sos")
    sos3 = butter(2, [1900.0 / (SR * 0.5), 2750.0 / (SR * 0.5)], btype="band", output="sos")
    f1 = sosfilt(sos1, glo) * 0.80
    f2 = sosfilt(sos2, glo) * (0.72 + 0.35 * lfo)
    f3 = sosfilt(sos3, glo) * (0.28 + 0.18 * (1.0 - lfo))
    mid_t = f1 + f2 * 0.86 + f3 * 0.58
    side_t = f2 * 0.32 - f3 * 0.20
    return mono_sub(np.column_stack([sub + (mid_t + side_t) * fmt, sub + (mid_t - side_t) * fmt]), 120.0)
'''


# ─────────────────────────────────────────────────────────────────────────────
# 3. STEPPE WAR DRUMS (BÜYÜK SAVAŞ DAVULU + SWUNG DAF GROOVE + AIRY BRONZE RIDE)
# ─────────────────────────────────────────────────────────────────────────────
class SteppeWarDrumsModule(RackModule):
    name = "steppe_war_drums"
    role = "drums"
    default_label = "WAR DRUMS"
    sidechain_duck = 0.48
    mix_gain = 1.0

    def render(self, ctx: RenderContext, params: Dict[str, Any], sec: SectionRenderContext, n_samples: int) -> ModuleOutput:
        out = np.zeros((n_samples, 2), dtype=np.float64)
        rv = np.zeros((n_samples, 2), dtype=np.float64)
        dl = np.zeros((n_samples, 2), dtype=np.float64)
        mask = np.zeros((sec.n_bars, 16), dtype=np.uint8)
        sr = ctx.sr

        war_amt = float(params.get("war_tom_amount", 0.96))
        shaker_bright = float(params.get("shaker_brightness", 0.96))

        def _make_war_tom(f0: float, dec: float, pan: float) -> np.ndarray:
            ln = int(0.30 * sr)
            t = np.arange(ln, dtype=np.float64) / sr
            f = f0 + f0 * 0.75 * np.exp(-t / 0.015)
            ph = np.cumsum(2.0 * np.pi * f / sr)
            mem = (
                np.sin(ph) * 0.76
                + np.sin(ph * 1.594) * 0.24 * np.exp(-t / (dec * 0.45))
                + np.sin(ph * 2.136) * 0.14 * np.exp(-t / (dec * 0.28))
            ) * np.exp(-t / dec) * (1.0 - np.exp(-t / 0.0012))
            slap = butter_filter(ctx.rng.standard_normal(ln), [800.0, 3400.0], "band", order=2, sr=sr) * np.exp(-t / 0.007) * 0.26
            s = soft_clip(mem + slap, drive=1.45, sr=sr, oversample=2)
            s = butter_filter(s, 72.0, "high", order=2, sr=sr)
            l_g = np.cos((pan + 1.0) * 0.25 * np.pi)
            r_g = np.sin((pan + 1.0) * 0.25 * np.pi)
            return np.column_stack([s * l_g, s * r_g])

        f_g2 = ctx.root_f1 * 2.0
        tom_lo = _make_war_tom(f_g2, 0.125, -0.18)
        tom_mid = _make_war_tom(f_g2 * 1.498, 0.095, +0.20)
        tom_hi_l = _make_war_tom(f_g2 * 2.0, 0.072, -0.26)
        tom_hi_r = _make_war_tom(f_g2 * 2.0, 0.072, +0.26)

        # Wide stereo frame-drum wooden rim-slap (Beats 2 & 4 — crisp transient snap up to 15.2 kHz, ZERO harshness!)
        rn = int(0.15 * sr)
        tr = np.arange(rn, dtype=np.float64) / sr
        rim_c = ctx.rng.standard_normal(rn)
        rim_s = ctx.rng.standard_normal(rn) * 0.72
        rim_n = butter_filter(np.column_stack([rim_c + rim_s, rim_c - rim_s]), [900.0, 14800.0], "band", order=2, sr=sr)
        rim_body = np.sin(2.0 * np.pi * 620.0 * tr) * 0.34 + np.sin(2.0 * np.pi * 1340.0 * tr) * 0.22
        rim_hit = (rim_n * 0.84 + rim_body[:, None] * 0.36) * np.exp(-tr / 0.028)[:, None] * (1.0 - np.exp(-tr / 0.001))[:, None]
        rim_hit = peaking_eq(rim_hit, 3200.0, +2.0, q=1.1, sr=sr)
        rim_hit = butter_filter(rim_hit, 15800.0, "low", order=2, sr=sr)
        rim_hit = soft_clip(rim_hit, drive=1.35, sr=sr, oversample=2)

        # Organic syncopated Steppe Frame-Drum / Daire Rim Ghost Percussion (adds human hypnotic swing pocket!)
        dn_g = int(0.065 * sr)
        td_g = np.arange(dn_g, dtype=np.float64) / sr
        dg_body = (np.sin(2.0 * np.pi * 410.0 * td_g) * 0.45 + np.sin(2.0 * np.pi * 1120.0 * td_g) * 0.32) * np.exp(-td_g / 0.015)
        dg_skin = butter_filter(ctx.rng.standard_normal(dn_g), [1200.0, 5800.0], "band", order=2, sr=sr) * np.exp(-td_g / 0.009) * 0.38
        dg_mono = soft_clip((dg_body + dg_skin) * (1.0 - np.exp(-td_g / 0.0008)), drive=1.25, sr=sr, oversample=2)
        daire_l = np.column_stack([dg_mono * 0.94, dg_mono * 0.52])
        daire_r = np.column_stack([dg_mono * 0.52, dg_mono * 0.94])

        def _balance_lr(sig_st: np.ndarray) -> np.ndarray:
            rl = float(np.sqrt(np.mean(sig_st[:, 0] ** 2))) + 1e-12
            rr = float(np.sqrt(np.mean(sig_st[:, 1] ** 2))) + 1e-12
            rm = 0.5 * (rl + rr)
            sig_st[:, 0] *= (rm / rl)
            sig_st[:, 1] *= (rm / rr)
            return sig_st

        # Silky airy bronze shakers & ride extending cleanly to 16.5 kHz (smooth downward spectral slope, ZERO harsh air spike!)
        def _make_shaker(dur_s: float, vel: float, side_w: float = 0.28) -> np.ndarray:
            sn = max(64, int(dur_s * sr))
            ts = np.arange(sn, dtype=np.float64) / sr
            c_n = ctx.rng.standard_normal(sn)
            s_n = ctx.rng.standard_normal(sn) * side_w
            st_n = np.column_stack([c_n + s_n, c_n - s_n])
            hi = butter_filter(st_n, [5400.0, 16200.0], "band", order=2, sr=sr)
            bell = (
                np.sin(2.0 * np.pi * 5840.0 * ts) * 0.11
                + np.sin(2.0 * np.pi * 9420.0 * ts) * 0.08
                + np.sin(2.0 * np.pi * 13640.0 * ts) * 0.05
            ) * np.exp(-ts / (dur_s * 0.45))
            env = (1.0 - np.exp(-ts / 0.0028)) * np.exp(-ts / (dur_s * 0.42))
            return _balance_lr((hi * 0.72 + bell[:, None]) * env[:, None] * vel * shaker_bright)

        sh_closed = _make_shaker(0.058, 0.28, side_w=0.26)
        sh_open = _make_shaker(0.175, 0.36, side_w=0.28)
        sh_ride = _make_shaker(0.22, 0.30, side_w=0.30)

        is_intro = (not sec.is_drop and not sec.is_build and not sec.is_break and not sec.is_outro)
        is_build2 = sec.is_build and ("2" in sec.name)

        for b in range(sec.n_bars):
            if is_intro and not ctx.is_short and sec.n_bars >= 16 and b < 8:
                # Atmospheric shamanic steppe wind + war-drum call from Bar 0 (establishes steppe identity IMMEDIATELY on Bar 1!)
                if b == 0:
                    w_n = min(n_samples, int(round(12.0 * ctx.bar_dur * sr)))
                    tw_i = np.arange(w_n, dtype=np.float64) / sr
                    w_lfo_i = 0.45 + 0.55 * np.sin(2.0 * np.pi * tw_i / (ctx.bar_dur * 4.0))
                    w_sig = butter_filter(ctx.rng.standard_normal((w_n, 2)), [380.0, 2200.0], "band", order=2, sr=sr) * (w_lfo_i * 0.048)[:, None]
                    out[:w_n] += w_sig
                    rv[:w_n] += w_sig * 0.65
                if b >= 4:
                    for st_i, (th_i, ga_i) in ((6, (tom_lo, 0.50)), (11, (tom_mid, 0.44)), (14, (tom_lo, 0.56))):
                        p0 = int(round((b * 16 + st_i) * ctx.step_dur * sr))
                        p1 = min(n_samples, p0 + len(th_i))
                        if p1 > p0:
                            out[p0:p1] += th_i[:p1 - p0] * ga_i
                            rv[p0:p1] += th_i[:p1 - p0] * (ga_i * 0.58)
                elif b % 2 == 0:
                    p0 = int(round((b * 16 + 14) * ctx.step_dur * sr))
                    p1 = min(n_samples, p0 + len(tom_lo))
                    if p1 > p0:
                        out[p0:p1] += tom_lo[:p1 - p0] * 0.48
                        rv[p0:p1] += tom_lo[:p1 - p0] * 0.45
                continue
            if sec.is_outro and not ctx.is_short and b >= (sec.n_bars * 3) // 4:
                continue

            if sec.is_build:
                # Underground Tribal War-Davul Tension Builds (ZERO cliché EDM 32nd-note snare-roll!)
                #   - Build 1: Tribal war-tom gallop crescendo + syncopated daire rim echo -> 2-beat dark vacuum!
                #   - Build 2: Heavy ceremonial half-time Büyük Savaş Davulu stomp -> 2-beat solo Kobyz gasp + vacuum!
                prog_b = b / max(1.0, float(sec.n_bars))
                if is_build2:
                    if prog_b < 0.62:
                        roll_steps = [0, 6, 8, 14]
                    elif prog_b < 0.87:
                        roll_steps = [0, 3, 6, 8, 11, 14]
                    else:
                        roll_steps = [0, 4, 6]
                else:
                    if prog_b < 0.50:
                        roll_steps = [0, 3, 6, 8, 11, 14]  # Syncopated dörtnala cavalry tom cadence!
                    elif prog_b < 0.85:
                        roll_steps = [0, 2, 3, 6, 8, 10, 11, 14]  # Accelerating tribal gallop (NO stock 32nd EDM snare!)
                    else:
                        roll_steps = [0, 2, 4, 6, 8]  # Clean drop-out into 2-beat dark canyon vacuum!
                for st in roll_steps:
                    if sec.vacuum_beats > 0 and b == sec.n_bars - 1 and st >= (16 - sec.vacuum_beats * 4):
                        continue
                    t_s = b * ctx.bar_dur + instrument_step_time_sec(st, ctx.step_dur, "tom", ctx.swing, ctx.humanize_ms, ctx.rng)
                    p0 = int(round(t_s * sr))
                    if p0 >= n_samples:
                        continue
                    prog = (b * 16 + st) / max(1.0, float(sec.n_bars * 16))
                    if is_build2:
                        hit = tom_lo if (st in (0, 8)) else (tom_mid if st in (6, 14) else (daire_l if st == 3 else daire_r))
                        amp = (0.78 + 0.34 * prog) * war_amt
                    else:
                        hit = tom_lo if (st in (0, 8)) else (tom_mid if st in (6, 14) else (daire_l if st % 2 == 0 else daire_r))
                        amp = (0.56 + 0.50 * prog) * war_amt
                    p1 = min(n_samples, p0 + len(hit))
                    out[p0:p1] += hit[:p1 - p0] * amp
                    rv[p0:p1] += hit[:p1 - p0] * (amp * 0.72)
                    dl[p0:p1] += hit[:p1 - p0] * (amp * 0.42)
                    # Add crisp airy offbeat bronze shaker pulse during Build bars 0..N-2 so Builds stay wide & shimmering (ZERO mono dark tunnel!)
                    if st in (2, 6, 10, 14) and b < max(1, sec.n_bars - 1):
                        p1sh = min(n_samples, p0 + len(sh_open))
                        out[p0:p1sh] += sh_open[:p1sh - p0] * (0.48 + 0.36 * prog)
                        rv[p0:p1sh] += sh_open[:p1sh - p0] * (0.30 + 0.25 * prog)
                    mask[b, st] = 1
                continue

            # Regular Intro / Drop / Outro Swung Tribal Groove
            for st in range(16):
                if sec.vacuum_beats > 0 and b == sec.n_bars - 1 and st >= (16 - sec.vacuum_beats * 4):
                    continue
                if ctx.is_short and sec.is_drop and b == sec.n_bars - 1 and st >= 12:
                    continue

                # 1. Humanized, velocity-varied wide bronze shakers (55% swing + ±15% velocity life!)
                t_sh = b * ctx.bar_dur + instrument_step_time_sec(st, ctx.step_dur, "hats", ctx.swing, ctx.humanize_ms, ctx.rng)
                p_sh = int(round(t_sh * sr))
                if p_sh < n_samples:
                    is_off8 = (st % 4 == 2)
                    sh = sh_open if is_off8 else sh_closed
                    vel_h = float(ctx.rng.uniform(0.86, 1.14))
                    sh_amp = (0.58 if is_intro else (1.12 if sec.is_drop else 0.72)) * (1.0 if is_off8 else (0.52 if st % 2 == 1 else 0.28)) * vel_h
                    p1 = min(n_samples, p_sh + len(sh))
                    out[p_sh:p1] += sh[:p1 - p_sh] * sh_amp

                # 1b. Airy wide bronze ride shimmer on offbeats in Drops (opens top-end air cleanly to -7 dB & widens Drop 1!)
                if sec.is_drop and (st % 4 == 2):
                    t_rd = b * ctx.bar_dur + instrument_step_time_sec(st, ctx.step_dur, "ride", ctx.swing, ctx.humanize_ms, ctx.rng)
                    p_rd = int(round(t_rd * sr))
                    if p_rd < n_samples:
                        p1r = min(n_samples, p_rd + len(sh_ride))
                        rd_amp = 0.78 if sec.is_drop2 else 0.68
                        out[p_rd:p1r] += sh_ride[:p1r - p_rd] * rd_amp
                        rv[p_rd:p1r] += sh_ride[:p1r - p_rd] * (rd_amp * 0.28)

                # 2. Frame-drum wooden rim-slap on Beats 2 & 4 (with subtle swung ghost on step 15 every 2nd bar!)
                if (st in (4, 12) or (sec.is_drop and b % 2 == 1 and st == 15)) and (sec.is_drop or (is_intro and b >= 12) or sec.is_outro):
                    t_rm = b * ctx.bar_dur + instrument_step_time_sec(st, ctx.step_dur, "clap", ctx.swing, ctx.humanize_ms, ctx.rng)
                    p_rm = int(round(t_rm * sr))
                    if p_rm < n_samples:
                        p1 = min(n_samples, p_rm + len(rim_hit))
                        r_amp = (0.42 if st == 15 else (0.90 if sec.is_drop else 0.58)) * float(ctx.rng.uniform(0.92, 1.08))
                        out[p_rm:p1] += rim_hit[:p1 - p_rm] * r_amp
                        rv[p_rm:p1] += rim_hit[:p1 - p_rm] * (r_amp * 0.48)
                        mask[b, st] = 1

                # 2b. Syncopated Steppe Frame-Drum / Daire Ghost Percussion (human 16th-note swing groove entering Bar 8 of Intro & across Drops!)
                if (st in (1, 5, 7, 9, 13, 15)) and (sec.is_drop or (is_intro and b >= 8) or (sec.is_outro and b < sec.n_bars // 2)):
                    t_dg = b * ctx.bar_dur + instrument_step_time_sec(st, ctx.step_dur, "perc", ctx.swing, ctx.humanize_ms, ctx.rng)
                    p_dg = int(round(t_dg * sr))
                    if p_dg < n_samples:
                        dh = daire_l if ((b + st) % 2 == 0) else daire_r
                        p1d = min(n_samples, p_dg + len(dh))
                        dg_vel = (0.44 if st in (7, 15) else 0.28) * float(ctx.rng.uniform(0.84, 1.16)) * (1.05 if sec.is_drop else 0.72)
                        out[p_dg:p1d] += dh[:p1d - p_dg] * dg_vel
                        rv[p_dg:p1d] += dh[:p1d - p_dg] * (dg_vel * 0.30)

                # 3. Syncopated Dörtnala Horse-Gallop War Toms + Daf Ghost Groove!
                if sec.is_drop or (is_intro and b >= 10) or (sec.is_outro and b < sec.n_bars // 2):
                    tom_map = {
                        3: (tom_mid, 0.56),
                        6: (tom_lo, 0.66),
                        11: (tom_hi_l if (b % 2 == 0) else tom_hi_r, 0.52),
                        14: (tom_mid, 0.72 if (b % 2 == 1) else 0.54),
                    }
                    if sec.is_drop and (b in (7, 15, 19)) and st in (12, 13, 14, 15):
                        # Expressive Bar-8 / Bar-16 tribal war-tom turnaround fill over 1-beat kick mute!
                        tom_map[12] = (tom_hi_l, 0.68)
                        tom_map[13] = (tom_mid, 0.72)
                        tom_map[14] = (tom_hi_r, 0.78)
                        tom_map[15] = (tom_lo, 0.86)
                    elif sec.is_drop and (b % 4 == 3) and st in (13, 15):
                        tom_map[13] = (tom_hi_r, 0.58)
                        tom_map[15] = (tom_lo, 0.68)
                    if st in tom_map:
                        thit, tamp = tom_map[st]
                        t_tm = b * ctx.bar_dur + instrument_step_time_sec(st, ctx.step_dur, "tom", ctx.swing, ctx.humanize_ms, ctx.rng)
                        p_tm = int(round(t_tm * sr))
                        if p_tm < n_samples:
                            p1 = min(n_samples, p_tm + len(thit))
                            g_t = tamp * war_amt * (1.06 if sec.is_drop2 else 0.92) * float(ctx.rng.uniform(0.90, 1.10))
                            out[p_tm:p1] += thit[:p1 - p_tm] * g_t
                            rv[p_tm:p1] += thit[:p1 - p_tm] * (g_t * 0.36)
                            dl[p_tm:p1] += thit[:p1 - p_tm] * (g_t * 0.18)
                            mask[b, st] = 1

        return ModuleOutput(audio=out, reverb_send=rv, delay_send=dl, step_mask=mask)

    def hud_expr(self, slot_name: str, params: Dict[str, Any], sec: SectionRenderContext) -> str:
        wa = round(float(params.get("war_tom_amount", 0.96)), 2)
        return f"{slot_name} = steppe_war_drums(toms={wa})"

    def dsp_note(self, params: Dict[str, Any]) -> str:
        return "WAR DRUMS: Swung savaş davulu gallop + airy bronze ride"

    def standalone_code(self) -> str:
        return '''
def steppe_war_drums(toms: float = 0.96, n: int = N_LOOP) -> np.ndarray:
    """Bessel-modeled Büyük Savaş Davulu gallop toms, rim-slaps & wide bronze shakers."""
    rng = np.random.default_rng(707)
    out = np.zeros((n, 2), dtype=np.float64)
    tn = int(0.18 * SR)
    t = np.arange(tn, dtype=np.float64) / SR
    def _tom(f0: float) -> np.ndarray:
        ph = np.cumsum(2.0 * np.pi * (f0 + f0 * 0.7 * np.exp(-t / 0.015)) / SR)
        return np.tanh((np.sin(ph) * 0.76 + np.sin(ph * 1.594) * 0.24) * np.exp(-t / 0.095) * 1.4)
    t_lo, t_mid = _tom(ROOT_HZ * 2.0), _tom(ROOT_HZ * 3.0)
    hn = int(0.085 * SR)
    th = np.arange(hn, dtype=np.float64) / SR
    sos_h = butter(2, [6200.0 / (SR * 0.5), 14800.0 / (SR * 0.5)], btype="band", output="sos")
    sh = sosfilt(sos_h, rng.standard_normal((hn, 2)), axis=0) * np.exp(-th / 0.028)[:, None] * 0.48
    for b in range(N_BARS):
        for st in range(16):
            p0 = int(round((b * 16 + st) * STEP_SEC * SR))
            if p0 >= n:
                break
            p1h = min(n, p0 + hn)
            out[p0:p1h] += sh[:p1h - p0] * (1.0 if st % 4 == 2 else 0.45)
            if st in (3, 6, 11, 14):
                tm = t_lo if st in (6, 14) else t_mid
                p1t = min(n, p0 + tn)
                out[p0:p1t, 0] += tm[:p1t - p0] * (0.44 * toms)
                out[p0:p1t, 1] += tm[:p1t - p0] * (0.40 * toms)
    return out
'''


# ─────────────────────────────────────────────────────────────────────────────
# 4. WARM WOODY KAZAKH DOMBRA (KARPLUS-STRONG WAVEGUIDE + SYMPATHETIC DRONE!)
# ─────────────────────────────────────────────────────────────────────────────
class DombraPluckModule(RackModule):
    name = "dombra_pluck"
    role = "hook"
    default_label = "DOMBRA"
    sidechain_duck = 0.80
    mix_gain = 1.0

    def render(self, ctx: RenderContext, params: Dict[str, Any], sec: SectionRenderContext, n_samples: int) -> ModuleOutput:
        out = np.zeros((n_samples, 2), dtype=np.float64)
        rv = np.zeros((n_samples, 2), dtype=np.float64)
        dl = np.zeros((n_samples, 2), dtype=np.float64)
        mask = np.zeros((sec.n_bars, 16), dtype=np.uint8)
        sr = ctx.sr

        brightness = float(params.get("brightness", 0.58))
        decay = float(params.get("decay", 0.9918))
        drone_mix = float(params.get("drone_mix", 0.42))
        pat_name = str(params.get("pattern") or "hook_riff")
        events, pat_len = parse_pattern_tokens(ctx.patterns.get(pat_name) or "0! . 0 4 3 . 2 0 4! . 3 2 0 . . .")
        pat_bars = max(1, pat_len // 16)

        # Open lower Kazakh Dombra drone string = D3 (147 Hz = root_f1 * 3.0)
        f_drone = ctx.root_f1 * 3.0
        # 16th-note dynamic accent groove (1.0 / 0.52 / 0.78 / 0.46 -> organic strumming, ZERO flat buzz!)
        step_vel_groove = (1.00, 0.50, 0.78, 0.48, 0.92, 0.46, 0.74, 0.52, 0.98, 0.48, 0.76, 0.46, 0.88, 0.48, 0.72, 0.44)

        def _pluck(freq_hz: float, dur_s: float, bright: float, vel: float) -> np.ndarray:
            ln = max(256, int(round(dur_s * sr)))
            delay_f = sr / max(55.0, float(freq_hz))
            exc_n = max(16, int(round(delay_f * 1.25)))
            # Warm resonant gut-string wooden Kazakh Dombra excitation (soft rounded finger pluck -> ZERO toy chiptune ping!)
            raw_e = ctx.rng.standard_normal(exc_n)
            fc_e = float(np.clip(1100.0 + bright * 1650.0, 900.0, 2900.0))
            sos_e = butter_filter(raw_e, fc_e, "low", order=2, sr=sr)
            u_e = np.linspace(0.0, 1.0, exc_n)
            exc = sos_e * (np.sin(np.pi * u_e) ** 1.25) * (0.90 * vel)
            sig = _ks_pluck_kernel(exc, ln, delay_f, float(np.clip(decay, 0.990, 0.9965)), float(np.clip(bright * 0.82, 0.15, 0.72)))
            # Rich natural wooden string sustain (220-380 ms -> singing resonant Dombra, NOT dry 95ms xylophone!)
            t_p = np.arange(ln, dtype=np.float64) / sr
            plk_env = np.exp(-t_p / max(0.22, min(0.42, dur_s * 0.85)))
            sig *= plk_env
            fade_n = min(ln // 5, int(0.024 * sr))
            sig[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)
            return sig

        is_short_l1 = ctx.is_short and ("layer_01" in sec.name.lower())

        for b in range(sec.n_bars):
            bar_in_pat = b % pat_bars
            # NON-OVERLAPPING DROP 2 ARCHITECTURE (4-bar Dombra charge -> Bar 4 Kobyz Cinema Anthem -> Bar 12 Horde Gallop Climax!):
            #   - Long Drop 2: Bars 0-3 = explosive Dombra charge -> Bars 4-23 = Kobyz soars while Dombra answers on steps (4, 12) @ 0.45!
            #   - Short Drop: Kobyz enters IMMEDIATELY on Beat 1 (0:05.81) while Dombra drives syncopated steps (0, 6, 12) @ 0.48!
            in_kobyz_lead_zone = sec.is_drop2 and ((b >= 4) if not ctx.is_short else True)
            is_drop1_bsec = sec.is_drop and (not sec.is_drop2) and ((b % 8) >= 4)
            is_turnaround_bar = sec.is_drop and (b in (3, 7, 11, 15, 19))
            for ev in events:
                if (ev.step_start // 16) != bar_in_pat:
                    continue
                st = ev.step_start % 16
                if sec.vacuum_beats > 0 and b == sec.n_bars - 1 and st >= (16 - sec.vacuum_beats * 4):
                    continue
                if ctx.is_short and sec.is_drop and b == sec.n_bars - 1 and st >= 12:
                    continue
                if is_short_l1 and st not in (0, 3, 12):
                    continue
                if in_kobyz_lead_zone and st not in ((0, 6, 12) if ctx.is_short else (4, 12)):
                    continue

                deg = max(0, int(ev.degree))
                # B-phrase melodic turnaround variation on Bars 4-7 & 12-15 (breaks loop fatigue with heroic ascending Turanic cadence!)
                if is_drop1_bsec and (not ctx.is_short):
                    if is_turnaround_bar and st >= 8:
                        deg = (deg + 2) % len(ctx.lead_scale)
                    elif st in (6, 12):
                        deg = (deg + 1) % len(ctx.lead_scale)
                oct_lift = 1.0 if (is_drop1_bsec and (ev.accent or (is_turnaround_bar and st >= 8))) else 0.5
                f_note = ctx.lead_scale[deg % len(ctx.lead_scale)] * oct_lift
                dur_s = max(0.32, min(0.68, ev.dur_steps * ctx.step_dur * 1.45))
                g_vel = step_vel_groove[st] * float(ctx.rng.uniform(0.80, 1.20))
                vel = (1.16 if ev.accent else g_vel) * ((0.48 if ctx.is_short else 0.45) if in_kobyz_lead_zone else 1.0) * (0.95 if is_short_l1 else 1.0)
                t_s = b * ctx.bar_dur + instrument_step_time_sec(st, ctx.step_dur, "lead", ctx.swing, ctx.humanize_ms, ctx.rng)
                p0 = int(round(t_s * sr))
                if p0 >= n_samples:
                    continue

                phrase_br = brightness * (1.0 + 0.18 * ((b % 8) / 7.0)) if sec.is_drop else brightness
                s_mel = _pluck(f_note, dur_s, min(0.86, phrase_br), vel)
                s_drn = _pluck(f_drone, dur_s * 1.15, brightness * 0.60, vel * drone_mix)
                strum_off = int(0.007 * sr)

                # Strictly symmetric L/R acoustic room spread (0.00 dB band-specific L/R skew across all drops!)
                flip = 1 if ((b + st) % 2 == 0) else -1
                ml_l = 0.94 if flip > 0 else 0.88
                ml_r = 0.88 if flip > 0 else 0.94
                haas_off = int(0.013 * sr)

                p1 = min(n_samples, p0 + len(s_mel))
                out[p0:p1, 0] += s_mel[:p1 - p0] * ml_l
                out[p0:p1, 1] += s_mel[:p1 - p0] * ml_r
                ph0 = min(n_samples, p0 + haas_off)
                ph1 = min(n_samples, ph0 + len(s_mel))
                if ph1 > ph0:
                    out[ph0:ph1, 0] += s_mel[:ph1 - ph0] * (0.26 * ml_r)
                    out[ph0:ph1, 1] += s_mel[:ph1 - ph0] * (0.26 * ml_l)

                pd0 = min(n_samples, p0 + strum_off)
                pd1 = min(n_samples, pd0 + len(s_drn))
                if pd1 > pd0:
                    out[pd0:pd1, 0] += s_drn[:pd1 - pd0] * ml_r
                    out[pd0:pd1, 1] += s_drn[:pd1 - pd0] * ml_l
                mask[b, st] = 1

        # Warm pear-wood Kazakh Dombra chamber resonance + crisp transient pick sparkle & carved 820 Hz pocket!
        body_res = butter_filter(out, [240.0, 680.0], "band", order=2, sr=sr) * 0.34
        out = soft_clip(out + body_res, drive=1.18, sr=sr, oversample=2)
        out = peaking_eq(out, 250.0, -1.8, q=1.2, sr=sr)
        out = peaking_eq(out, 820.0, -2.4 if (sec.is_drop2 or sec.is_build) else -1.2, q=1.3, sr=sr)
        out = peaking_eq(out, 1570.0, -1.6, q=2.0, sr=sr)
        out = peaking_eq(out, 4400.0, +2.0, q=1.2, sr=sr)
        out = butter_filter(out, 210.0, "high", order=3, sr=sr)

        # Sweeping LPF during builds + organic 8-bar cyclical Drop 1 filter evolution (2200 -> 7800 Hz -> alive & non-repetitive!)
        if sec.is_build or (ctx.is_short and "layer_02" in sec.name.lower()):
            n_blk = 16
            edges = np.linspace(0, n_samples, n_blk + 1, dtype=int)
            f0_sw = max(320.0, sec.cutoff_start)
            f1_sw = max(420.0, sec.cutoff_end)
            fcs = np.geomspace(f0_sw, f1_sw, n_blk)
            sw = np.zeros_like(out)
            for bi in range(n_blk):
                a, b_i = int(edges[bi]), int(edges[bi + 1])
                if b_i > a + 16:
                    sw[a:b_i] = butter_filter(out[a:b_i], float(fcs[bi]), "low", order=3, sr=sr)
            out = sw
        elif sec.is_drop and (not sec.is_drop2) and (not ctx.is_short):
            n_blk = 16
            edges = np.linspace(0, n_samples, n_blk + 1, dtype=int)
            fcs = np.geomspace(2400.0, 8200.0, n_blk)
            sw = np.zeros_like(out)
            for bi in range(n_blk):
                a, b_i = int(edges[bi]), int(edges[bi + 1])
                if b_i > a + 16:
                    sw[a:b_i] = butter_filter(out[a:b_i], float(fcs[bi]), "low", order=2, sr=sr)
            out = sw
        else:
            out = butter_filter(out, 9200.0, "low", order=2, sr=sr)

        # Open symmetric M/S midrange stereo breadth above 320 Hz (drops mid_corr cleanly to ~0.80!)
        mid_d = 0.5 * (out[:, 0] + out[:, 1])
        side_d = butter_filter(0.5 * (out[:, 0] - out[:, 1]), 320.0, "high", order=2, sr=sr) * 1.48
        out = np.column_stack([mid_d + side_d, mid_d - side_d])

        rv[:] = butter_filter(out, 7800.0, "low", order=2, sr=sr) * 0.48
        dl[:] = butter_filter(out, 6400.0, "low", order=2, sr=sr) * 0.46
        return ModuleOutput(audio=out, reverb_send=rv, delay_send=dl, step_mask=mask)

    def hud_expr(self, slot_name: str, params: Dict[str, Any], sec: SectionRenderContext) -> str:
        br = round(float(params.get("brightness", 0.56)), 2)
        dr = round(float(params.get("drone_mix", 0.46)), 2)
        return f"{slot_name} = dombra_pluck(bright={br}, drone={dr})"

    def dsp_note(self, params: Dict[str, Any]) -> str:
        return "DOMBRA: Fractional Karplus-Strong + D3 open-string drone"

    def standalone_code(self) -> str:
        return '''
def dombra_pluck(bright: float = 0.56, drone: float = 0.46, n: int = N_LOOP) -> np.ndarray:
    """Fractional-delay Karplus-Strong Kazakh Dombra + open D3 drone string."""
    rng = np.random.default_rng(303)
    out = np.zeros((n, 2), dtype=np.float64)
    f_drn = ROOT_HZ * 3.0
    def _ks(freq: float, dur_s: float, vel: float) -> np.ndarray:
        ln = max(128, int(round(dur_s * SR)))
        df = SR / max(60.0, freq)
        d = max(4, int(df))
        frac = df - d
        buf = rng.standard_normal(d + 2) * 0.8 * vel
        y = np.zeros(ln, dtype=np.float64)
        b0 = 0.48 + 0.36 * bright
        prev = 0.0
        for i in range(ln):
            s = buf[i % d] * (1.0 - frac) + buf[(i - 1) % d] * frac
            lp = b0 * s + (1.0 - b0) * prev
            prev = lp
            y[i] = s
            buf[i % d] = 0.9918 * lp
        t_p = np.arange(ln, dtype=np.float64) / SR
        return y * np.exp(-t_p / max(0.095, dur_s * 0.55))
    for st, deg, dsteps in HOOK_RIFF:
        if st >= N_BARS * 16:
            continue
        p0 = int(round(st * STEP_SEC * SR))
        freq = ROOT_HZ * 4.0 * SCALE_RATIOS[deg % len(SCALE_RATIOS)]
        pl = _ks(freq, max(0.28, dsteps * STEP_SEC * 1.4), 0.92)
        dr = _ks(f_drn, 0.32, 0.92 * drone)
        # Symmetric acoustic Dombra stage (balanced L/R stereo width!)
        flip = 1 if (st % 2 == 0) else -1
        gl, gr = (0.94, 0.88) if flip > 0 else (0.88, 0.94)
        p1 = min(n, p0 + len(pl))
        out[p0:p1, 0] += pl[:p1 - p0] * gl
        out[p0:p1, 1] += pl[:p1 - p0] * gr
        p1d = min(n, p0 + len(dr))
        out[p0:p1d, 0] += dr[:p1d - p0] * gr
        out[p0:p1d, 1] += dr[:p1d - p0] * gl
    sos = butter(3, [220.0 / (SR * 0.5), 6800.0 / (SR * 0.5)], btype="band", output="sos")
    return sosfilt(sos, out, axis=0) * 1.15
'''


# ─────────────────────────────────────────────────────────────────────────────
# 5. ORGANIC BOWED KOBYZ + BREATHY SYBYZGY STEPPE ANTHEM LEAD
# ─────────────────────────────────────────────────────────────────────────────
class KobyzSybyzgyLeadModule(RackModule):
    name = "kobyz_sybyzgy_lead"
    role = "anthem"
    default_label = "KOBYZ LEAD"
    sidechain_duck = 0.86
    mix_gain = 1.0

    def render(self, ctx: RenderContext, params: Dict[str, Any], sec: SectionRenderContext, n_samples: int) -> ModuleOutput:
        out = np.zeros((n_samples, 2), dtype=np.float64)
        rv = np.zeros((n_samples, 2), dtype=np.float64)
        dl = np.zeros((n_samples, 2), dtype=np.float64)
        mask = np.zeros((sec.n_bars, 16), dtype=np.uint8)
        sr = ctx.sr

        voices = int(params.get("voices", 5))
        breath_amt = float(params.get("breath", 0.26))
        vib_hz = float(params.get("vibrato_hz", 5.2))
        mel_name = str(params.get("melody_pattern") or "anthem_melody")
        ch_name = str(params.get("chords_pattern") or "anthem_chords")

        events, pat_len = parse_pattern_tokens(ctx.patterns.get(mel_name) or "7 - - - . . 6 - 4 - - - . . 3 4")
        pat_bars = max(1, pat_len // 16)
        chords = ctx.patterns.get(ch_name) or [[0, 2, 4], [5, 7, 9], [6, 8, 10], [4, 6, 8]]

        f_mel = np.full(n_samples, ctx.lead_scale[0], dtype=np.float64)
        env_mel = np.zeros(n_samples, dtype=np.float64)
        vib_env = np.zeros(n_samples, dtype=np.float64)

        is_build2_k = sec.is_build and ("2" in sec.name)
        for b in range(sec.n_bars):
            use_oct = bool(sec.kick_switch_after is not None and b >= sec.kick_switch_after)
            oct_mul = 2.0 if use_oct else 1.0
            # EXPLOSIVE DROP 2 ARCHITECTURE:
            #   - Long Drop 2: Bars 0-3 = punchy Dombra charge -> Bars 4-23 = Kobyz Cinema Anthem soars (only 4-bar ramp, ZERO 15s stall!)
            #   - Short Drop: Kobyz Cinema Anthem detonates IMMEDIATELY on Bar 0 Beat 1 (0:05.81) -> Octave-Up Climax at Bar 3 (0:11.61)!
            if sec.is_drop2 and (not use_oct):
                if (not ctx.is_short) and b < 4:
                    continue
            bar_in_pat = b % pat_bars
            for ev in events:
                if (ev.step_start // 16) != bar_in_pat:
                    continue
                st = ev.step_start % 16
                if sec.vacuum_beats > 0 and b == sec.n_bars - 1 and st >= (16 - sec.vacuum_beats * 4):
                    continue
                if ctx.is_short and sec.is_drop and b == sec.n_bars - 1 and st >= 12:
                    continue
                p0 = int(round((b * 16 + st) * ctx.step_dur * sr))
                dur_s = max(ctx.step_dur * 1.8, ev.dur_steps * ctx.step_dur * 0.96)
                p1 = min(n_samples, p0 + int(round(dur_s * sr)))
                if p1 <= p0 + 32:
                    continue
                deg = max(0, int(ev.degree))
                freq = ctx.lead_scale[deg % len(ctx.lead_scale)] * oct_mul * 0.5
                while freq < 185.0:
                    freq *= 2.0
                while freq > 880.0:
                    freq *= 0.5
                ln = p1 - p0
                u = np.linspace(0.0, 1.0, ln)
                # Expressive bowed horsehair scoop slide-in (-35 cents settling over 65ms -> living human bow articulation!)
                scoop_t = np.arange(ln, dtype=np.float64) / sr
                f_mel[p0:p1] = freq * (1.0 - 0.020 * np.exp(-scoop_t / 0.045))
                atk_frac = min(0.30, max(0.12, 0.11 / max(0.35, dur_s)))
                vib_start = min(0.50, max(0.24, 0.24 / max(0.45, dur_s)))
                atk = np.minimum(u / atk_frac, 1.0)
                rel = np.minimum((1.0 - u) / 0.22, 1.0)
                env_mel[p0:p1] = np.maximum(env_mel[p0:p1], (atk ** 0.85) * (rel ** 0.90))
                vib_env[p0:p1] = np.maximum(vib_env[p0:p1], np.clip((u - vib_start) / 0.35, 0.0, 1.0))
                mask[b, st] = 1

        # Expressive horsehair pitch portamento (15 Hz LPF -> ~55ms legato bow glide!)
        f_glide = butter_filter(f_mel, 15.0, "low", order=1, sr=sr)
        if is_build2_k:
            prog_r = np.linspace(0.0, 1.0, n_samples)
            bend_r = 1.0 + 0.50 * np.power(np.clip((prog_r - 0.52) / 0.48, 0.0, 1.0), 1.8)
            f_glide = f_glide * bend_r
        t_all = np.arange(n_samples, dtype=np.float64) / sr
        # Organic delayed orchestral vibrato (+-18 cents at 5.4 Hz ramping in -> expressive bowed Kobyz!)
        vib = 1.0 + 0.0102 * vib_env * np.sin(2.0 * np.pi * 5.4 * t_all)

        # 7-Voice Lush Dark Cinematic Bowed Steppe Cello/String Ensemble (Afterlife / Hans Zimmer / Er Turan grade!)
        lead_st = np.zeros((n_samples, 2), dtype=np.float64)
        n_v_ens = max(7, voices)
        det_cents = np.linspace(-18.0, 18.0, n_v_ens)
        for vi, dc in enumerate(det_cents):
            ratio_v = 2.0 ** (dc / 1200.0)
            ph_v = np.cumsum(2.0 * np.pi * (f_glide * vib * ratio_v) / sr) + ctx.rng.uniform(0.0, 2.0 * np.pi)
            saw_v = 2.0 * ((ph_v / (2.0 * np.pi)) % 1.0) - 1.0
            tri_v = 2.0 * np.abs(saw_v) - 1.0
            # Rich dark cello-string ensemble waveform (NO narrow kazoo bandpass!)
            raw_v = (saw_v * 0.44 + tri_v * 0.38 + np.sin(ph_v) * 0.24) * env_mel
            # Strictly symmetric stereo panorama across the 7 voices (0.00 dB L/R skew!)
            pan = (vi / max(1, n_v_ens - 1)) * 2.0 - 1.0
            p_eff = float(np.clip(pan * 0.72, -0.82, 0.82))
            lg = np.cos((p_eff + 1.0) * 0.25 * np.pi)
            rg = np.sin((p_eff + 1.0) * 0.25 * np.pi)
            lead_st[:, 0] += raw_v * lg
            lead_st[:, 1] += raw_v * rg
        lead_st /= max(1.0, n_v_ens * 0.52)

        # Warm analog 24 dB/oct cinema low-pass filter + velvety airy bow-rosin shimmer (non-nasal Breakdown!)
        lp_bow = 2400.0 if sec.is_break else 3400.0
        lead_st = butter_filter(lead_st, lp_bow, "low", order=4, sr=sr)
        br_c = ctx.rng.standard_normal(n_samples)
        br_s = ctx.rng.standard_normal(n_samples) * 0.72
        rosin_shimmer = butter_filter(np.column_stack([br_c + br_s, br_c - br_s]), [2800.0, 14200.0], "band", order=2, sr=sr) * (env_mel * breath_amt * 0.28)[:, None]
        lead_st = (lead_st * 0.94 + rosin_shimmer) * 0.94
        # Lush symmetric stereo depth (>380 Hz)
        h_d = int(0.015 * sr)
        if n_samples > h_d * 2:
            hi_l = butter_filter(lead_st[:, 0], 380.0, "high", order=2, sr=sr)
            hi_r = butter_filter(lead_st[:, 1], 380.0, "high", order=2, sr=sr)
            lead_st[h_d:, 0] += hi_r[:-h_d] * 0.28
            lead_st[h_d:, 1] -= hi_l[:-h_d] * 0.28

        # 2. Warm Fifth-Drone Steppe Orchestral String Pad
        pad = np.zeros((n_samples, 2), dtype=np.float64)
        detunes = np.linspace(-13.0, 13.0, max(3, voices))
        for b in range(sec.n_bars):
            p0 = int(round(b * ctx.bar_dur * sr))
            p1 = min(n_samples, int(round((b + 1) * ctx.bar_dur * sr)))
            if p1 <= p0 + 32:
                continue
            ch = chords[b % len(chords)]
            ln = p1 - p0
            tb = np.arange(ln, dtype=np.float64) / sr
            u = np.linspace(0.0, 1.0, ln)
            c_env = np.minimum(u / 0.10, 1.0) * np.minimum((1.0 - u) / 0.08, 1.0)
            bar_pad = np.zeros((ln, 2), dtype=np.float64)
            for deg in ch[:3]:
                fc = ctx.lead_scale[int(deg) % len(ctx.lead_scale)] * 0.5
                for vi, dc in enumerate(detunes):
                    fv = fc * (2.0 ** (dc / 1200.0))
                    ph_v = 2.0 * np.pi * fv * tb + ctx.rng.uniform(0.0, 2.0 * np.pi)
                    sv = (2.0 * ((ph_v / (2.0 * np.pi)) % 1.0) - 1.0) * 0.34 + np.sin(ph_v) * 0.66
                    pan = (vi / max(1, len(detunes) - 1)) * 2.0 - 1.0
                    lg = np.cos((pan * 0.78 + 1.0) * 0.25 * np.pi)
                    rg = np.sin((pan * 0.78 + 1.0) * 0.25 * np.pi)
                    bar_pad[:, 0] += sv * lg
                    bar_pad[:, 1] += sv * rg
            pad[p0:p1] += (bar_pad / max(1.0, len(detunes) * 2.6)) * c_env[:, None]

        pad = butter_filter(pad, [240.0, 2800.0], "band", order=2, sr=sr)

        if sec.is_break:
            prog = np.linspace(0.0, 1.0, n_samples)
            sw_env = (0.28 + 0.68 * np.power(prog, 1.35))[:, None]
            out = (lead_st * 0.76 + pad * 0.50) * sw_env
        elif sec.is_build:
            prog = np.linspace(0.0, 1.0, n_samples)
            out = (lead_st * 0.60 + pad * 0.52) * (0.45 + 0.55 * prog)[:, None]
            n_blk = 16
            edges = np.linspace(0, n_samples, n_blk + 1, dtype=int)
            fcs = np.geomspace(max(360.0, sec.cutoff_start), max(360.0, sec.cutoff_end), n_blk)
            sw = np.zeros_like(out)
            for bi in range(n_blk):
                a, b_i = int(edges[bi]), int(edges[bi + 1])
                if b_i > a + 16:
                    sw[a:b_i] = butter_filter(out[a:b_i], float(fcs[bi]), "low", order=3, sr=sr)
            out = sw
        else:
            out = lead_st * 0.84 + pad * 0.52

        # Deep dark cinema string EQ: carve 390 Hz & 880 Hz boxiness, subtle 3.2 kHz bow sheen, lush wide reverb!
        out = peaking_eq(out, 390.0, -3.2, q=1.4, sr=sr)
        out = peaking_eq(out, 880.0, -2.8, q=1.35, sr=sr)
        out = peaking_eq(out, 3200.0, +1.4, q=1.1, sr=sr)
        out = butter_filter(out, 13200.0, "low", order=2, sr=sr)
        out = butter_filter(out, 210.0, "high", order=3, sr=sr)

        rv[:] = butter_filter(out, [350.0, 12800.0], "band", order=2, sr=sr) * (1.08 if sec.is_break else 0.76)
        dl[:] = butter_filter(lead_st, [350.0, 7600.0], "band", order=2, sr=sr) * (0.48 if sec.is_drop else 0.38)
        return ModuleOutput(audio=out, reverb_send=rv, delay_send=dl, step_mask=mask)

    def hud_expr(self, slot_name: str, params: Dict[str, Any], sec: SectionRenderContext) -> str:
        sw = bool(sec.extra.get("switched"))
        v = int(params.get("voices", 7))
        if sw:
            return f"{slot_name} = kobyz_sybyzgy_lead(voices={v}, oct=1)"
        return f"{slot_name} = kobyz_sybyzgy_lead(voices={v})"

    def dsp_note(self, params: Dict[str, Any]) -> str:
        v = int(params.get("voices", 7))
        return f"KOBYZ + SYBYZGY: {v}-voice bowed strings + flute breath"

    def standalone_code(self) -> str:
        return '''
def kobyz_sybyzgy_lead(voices: int = 7, oct: int = 0, n: int = N_LOOP) -> np.ndarray:
    """7-voice bowed horsehair Kobyz string ensemble + breathy Sybyzgy steppe flute."""
    rng = np.random.default_rng(404)
    f_arr = np.full(n, ROOT_HZ * 4.0 * (2.0 ** oct), dtype=np.float64)
    env = np.zeros(n, dtype=np.float64)
    for st, deg, dsteps in ANTHEM_MEL:
        if st >= N_BARS * 16:
            continue
        p0 = int(round(st * STEP_SEC * SR))
        p1 = min(n, p0 + int(round(max(1.0, dsteps) * STEP_SEC * SR)))
        if p1 <= p0 + 16:
            continue
        fq = ROOT_HZ * 4.0 * SCALE_RATIOS[deg % len(SCALE_RATIOS)] * (2.0 ** oct)
        while fq > 1180.0:
            fq *= 0.5
        f_arr[p0:p1] = fq
        u = np.linspace(0.0, 1.0, p1 - p0)
        env[p0:p1] = np.minimum(u / 0.22, 1.0) * np.minimum((1.0 - u) / 0.22, 1.0)
    t = np.arange(n, dtype=np.float64) / SR
    vib = 1.0 + 0.0095 * np.sin(2.0 * np.pi * 5.2 * t)
    n_v = max(1, int(voices))
    detunes = np.linspace(-11.0, 11.0, n_v) if n_v > 1 else np.array([0.0])
    out = np.zeros((n, 2), dtype=np.float64)
    for vi, dc in enumerate(detunes):
        ph = np.cumsum(2.0 * np.pi * (f_arr * vib * (2.0 ** (dc / 1200.0))) / SR)
        saw = 2.0 * ((ph / (2.0 * np.pi)) % 1.0) - 1.0
        tri = 2.0 * np.abs(saw) - 1.0
        v_sig = (tri * 0.56 + np.sin(ph) * 0.36 + saw * 0.24) * env
        pan = (vi / max(1, n_v - 1)) * 2.0 - 1.0 if n_v > 1 else 0.0
        # Symmetric orchestral stereo spread (0.0 dB L/R balance!)
        p_eff = float(np.clip(pan * 0.68, -0.82, 0.82))
        out[:, 0] += v_sig * np.cos((p_eff + 1.0) * 0.25 * np.pi)
        out[:, 1] += v_sig * np.sin((p_eff + 1.0) * 0.25 * np.pi)
    out /= max(1.0, n_v * 0.55)
    sos_b = butter(2, [310.0 / (SR * 0.5), 620.0 / (SR * 0.5)], btype="band", output="sos")
    sos_r = butter(2, [860.0 / (SR * 0.5), 1480.0 / (SR * 0.5)], btype="band", output="sos")
    sos_air = butter(2, [1500.0 / (SR * 0.5), 4800.0 / (SR * 0.5)], btype="band", output="sos")
    breath = sosfilt(sos_air, rng.standard_normal((n, 2)), axis=0) * (env * 0.10)[:, None]
    return sosfilt(sos_b, out, axis=0) * 0.72 + sosfilt(sos_r, out, axis=0) * 0.56 + breath
'''


# ─────────────────────────────────────────────────────────────────────────────
# 6. BREAKDOWN KOPUZ + SOLEMN STEPPE FIFTH DRONE & CANYON WIND
# ─────────────────────────────────────────────────────────────────────────────
class SteppeBreakKopuzModule(RackModule):
    name = "steppe_break_kopuz"
    role = "break"
    default_label = "KOPUZ VAULT"
    sidechain_duck = 0.25
    mix_gain = 1.0

    def render(self, ctx: RenderContext, params: Dict[str, Any], sec: SectionRenderContext, n_samples: int) -> ModuleOutput:
        out = np.zeros((n_samples, 2), dtype=np.float64)
        rv = np.zeros((n_samples, 2), dtype=np.float64)
        mask = np.zeros((sec.n_bars, 16), dtype=np.uint8)
        sr = ctx.sr

        ch_name = str(params.get("pattern") or "anthem_chords")
        chords = ctx.patterns.get(ch_name) or [[0, 2, 4], [5, 7, 9], [6, 8, 10], [4, 6, 8]]

        t_all = np.arange(n_samples, dtype=np.float64) / sr
        prog = np.linspace(0.0, 1.0, n_samples)
        dr_env = np.minimum(prog / 0.08, 1.0) * (0.72 + 0.28 * np.sin(np.pi * prog))
        f_g1 = ctx.root_f1
        f_d2 = f_g1 * 1.4983
        drone = (
            np.sin(2.0 * np.pi * f_g1 * t_all) * 0.42
            + np.sin(2.0 * np.pi * f_d2 * t_all) * 0.26
            + np.sin(2.0 * np.pi * f_g1 * 2.0 * t_all) * 0.14
        ) * dr_env * 0.34
        out[:, 0] += drone
        out[:, 1] += drone

        w_lfo = 0.55 + 0.45 * np.sin(2.0 * np.pi * t_all / max(2.0, ctx.bar_dur * 4.0))
        # Wide airy steppe canyon wind & starry harmonics (100% authentic DRUMLESS breakdown vault!)
        w_c = ctx.rng.standard_normal(n_samples)
        w_s = ctx.rng.standard_normal(n_samples) * 0.78
        wind = butter_filter(np.column_stack([w_c + w_s, w_c - w_s]), [420.0, 12800.0], "band", order=2, sr=sr) * (w_lfo * (0.042 + 0.045 * prog))[:, None]
        out += wind
        rv += wind * 0.65

        arp_steps = (0, 3, 6, 8, 11, 14)
        for b in range(sec.n_bars):
            ch = chords[b % len(chords)]
            for idx_a, st in enumerate(arp_steps):
                if sec.vacuum_beats > 0 and b == sec.n_bars - 1 and st >= (16 - sec.vacuum_beats * 4):
                    continue
                deg = int(ch[idx_a % len(ch)])
                freq = ctx.lead_scale[deg % len(ctx.lead_scale)] * 0.5
                p0 = int(round((b * 16 + st) * ctx.step_dur * sr))
                if p0 >= n_samples:
                    continue
                ln = min(n_samples - p0, int(round(1.15 * sr)))
                if ln < 128:
                    continue
                delay_f = sr / max(60.0, freq)
                exc_n = max(12, int(round(delay_f)))
                exc = butter_filter(ctx.rng.standard_normal(exc_n), 4200.0, "low", order=2, sr=sr) * np.sin(np.pi * np.linspace(0.0, 1.0, exc_n)) * 0.74
                plk = _ks_pluck_kernel(exc, ln, delay_f, 0.9956, 0.54)
                pan = -0.44 if (idx_a % 2 == 0) else +0.44
                lg = np.cos((pan + 1.0) * 0.25 * np.pi)
                rg = np.sin((pan + 1.0) * 0.25 * np.pi)
                out[p0:p0 + ln, 0] += plk * lg * 0.64
                out[p0:p0 + ln, 1] += plk * rg * 0.64
                rv[p0:p0 + ln, 0] += plk * lg * 0.54
                rv[p0:p0 + ln, 1] += plk * rg * 0.54
                mask[b, st] = 1

        out = butter_filter(out, 14200.0, "low", order=2, sr=sr)
        return ModuleOutput(audio=out, reverb_send=rv, step_mask=mask)

    def hud_expr(self, slot_name: str, params: Dict[str, Any], sec: SectionRenderContext) -> str:
        return f"{slot_name} = steppe_break_kopuz(drone_fifth=True)"

    def dsp_note(self, params: Dict[str, Any]) -> str:
        return "KOPUZ VAULT: Karplus-Strong Kopuz + 49/73Hz drone"

    def standalone_code(self) -> str:
        return '''
def steppe_break_kopuz(drone_fifth: bool = True, n: int = N_LOOP) -> np.ndarray:
    """Meditative Karplus-Strong Kopuz arpeggio over solemn G1+D2 steppe fifth drone."""
    rng = np.random.default_rng(607)
    t = np.arange(n, dtype=np.float64) / SR
    out = np.zeros((n, 2), dtype=np.float64)
    if drone_fifth:
        dr = (np.sin(2.0 * np.pi * ROOT_HZ * t) * 0.34 + np.sin(2.0 * np.pi * ROOT_HZ * 1.4983 * t) * 0.22) * 0.44
        out[:, 0] += dr
        out[:, 1] += dr
    for b in range(N_BARS):
        ch = ANTHEM_CHORDS[b % len(ANTHEM_CHORDS)]
        for i, st in enumerate((0, 3, 6, 8, 11, 14)):
            p0 = int(round((b * 16 + st) * STEP_SEC * SR))
            ln = min(n - p0, int(0.70 * SR))
            if ln <= 64:
                continue
            deg_k = int(ch[i % len(ch)])
            f = ROOT_HZ * 4.0 * SCALE_RATIOS[deg_k % 7] * (2.0 ** (deg_k // 7))
            d = max(4, int(round(SR / max(60.0, f))))
            buf = rng.standard_normal(d) * 0.55
            pl = np.zeros(ln, dtype=np.float64)
            prev = 0.0
            for j in range(ln):
                s = buf[j % d]
                lp = 0.62 * s + 0.38 * prev
                prev = lp
                pl[j] = s
                buf[j % d] = 0.9952 * lp
            out[p0:p0 + ln, 0] += pl * (0.58 if i % 2 == 0 else 0.42)
            out[p0:p0 + ln, 1] += pl * (0.42 if i % 2 == 0 else 0.58)
    return out
'''


# ─────────────────────────────────────────────────────────────────────────────
# 7. EPIC STEPPE WAR-HORN RISER & WIDE CANYON IMPACT FX
# ─────────────────────────────────────────────────────────────────────────────
class SteppeHornRiserModule(RackModule):
    name = "steppe_horn_riser"
    role = "fx"
    default_label = "WAR HORN"
    sidechain_duck = 0.35
    mix_gain = 1.0

    def render(self, ctx: RenderContext, params: Dict[str, Any], sec: SectionRenderContext, n_samples: int) -> ModuleOutput:
        out = np.zeros((n_samples, 2), dtype=np.float64)
        rv = np.zeros((n_samples, 2), dtype=np.float64)
        sr = ctx.sr

        if sec.is_build:
            r_bars = max(1, int(sec.riser_last_bars or min(4, sec.n_bars)))
            r_n = min(n_samples, int(round(r_bars * ctx.bar_dur * sr)))
            p0 = max(0, n_samples - r_n)
            t = np.arange(r_n, dtype=np.float64) / sr
            u = np.linspace(0.0, 1.0, r_n)
            c_n = ctx.rng.standard_normal(r_n)
            s_n = ctx.rng.standard_normal(r_n) * 0.84
            wind_n = np.column_stack([c_n + s_n, c_n - s_n])
            # Smooth de-hissed resonant canyon riser (LPF capped 9.6 kHz, -2.5 dB @ 6.2 kHz -> ZERO brittle white-noise hiss!)
            wind_sw = butter_filter(wind_n, [680.0, 9600.0], "band", order=2, sr=sr)
            wind_sw = peaking_eq(wind_sw, 6200.0, -2.6, q=1.1, sr=sr) * (np.power(u, 1.9) * 0.22)[:, None]
            f_horn = ctx.root_f1 * 2.0 * (1.0 + 0.025 * np.sin(2.0 * np.pi * 0.35 * t))
            ph_h = np.cumsum(2.0 * np.pi * f_horn / sr)
            horn = np.tanh((np.sin(ph_h) * 0.65 + np.sin(ph_h * 2.0) * 0.42 + np.sin(ph_h * 3.0) * 0.30 + np.sin(ph_h * 5.0) * 0.14) * 1.85)
            horn = butter_filter(horn, [160.0, 3200.0], "band", order=2, sr=sr) * (np.power(u, 1.5) * (1.0 - np.power(np.clip((u - 0.90) / 0.10, 0.0, 1.0), 2.0)) * 0.44)
            # Stereo Haas spread on war horn above 300 Hz so Build stereo width stays lush & expansive!
            hd_h = int(0.017 * sr)
            horn_st = np.column_stack([horn, horn])
            if r_n > hd_h * 2:
                h_hi = butter_filter(horn, 300.0, "high", order=2, sr=sr)
                horn_st[hd_h:, 0] += h_hi[:-hd_h] * 0.34
                horn_st[hd_h:, 1] -= h_hi[:-hd_h] * 0.34
            out[p0:p0 + r_n] += wind_sw + horn_st
            rv[p0:p0 + r_n] += (horn_st * 0.62 + wind_sw * 0.55)

        if sec.is_drop:
            # Controlled Beat-1 Drop Detonation (HPF 55 Hz boom so it NEVER phase-stacks with 49 Hz kick -> ZERO -3.99 LUFS spike!)
            imp_n = min(n_samples, int(3.0 * sr))
            t = np.arange(imp_n, dtype=np.float64) / sr
            f_bm = ctx.root_f1 * 1.15 + 115.0 * np.exp(-t / 0.068)
            boom = np.tanh(np.sin(np.cumsum(2.0 * np.pi * f_bm / sr)) * 1.7) * (1.0 - np.exp(-t / 0.003)) * np.exp(-t / 0.48) * 0.28
            boom = butter_filter(boom, 58.0, "high", order=2, sr=sr)
            cn = ctx.rng.standard_normal(imp_n)
            sn = ctx.rng.standard_normal(imp_n) * 0.46
            cr = butter_filter(np.column_stack([cn + sn, cn - sn]), [1800.0, 15400.0], "band", order=2, sr=sr)
            cr *= ((1.0 - np.exp(-t / 0.004)) * np.exp(-t / 0.85))[:, None] * 0.26
            out[:imp_n, 0] += boom + cr[:, 0]
            out[:imp_n, 1] += boom + cr[:, 1]
            rv[:imp_n] += cr * 0.62

        if sec.is_break:
            dn = min(n_samples, int(3.2 * sr))
            t = np.arange(dn, dtype=np.float64) / sr
            cn = ctx.rng.standard_normal(dn)
            sn = ctx.rng.standard_normal(dn) * 0.62
            dl_s = butter_filter(np.column_stack([cn + sn, cn - sn]), [480.0, 14800.0], "band", order=2, sr=sr)
            dl_s *= ((1.0 - np.exp(-t / 0.015)) * np.exp(-t / 1.05))[:, None] * 0.28
            out[:dn] += dl_s
            rv[:dn] += dl_s * 0.55

        return ModuleOutput(audio=out, reverb_send=rv)

    def hud_expr(self, slot_name: str, params: Dict[str, Any], sec: SectionRenderContext) -> str:
        rb = int(sec.riser_last_bars or params.get("riser_bars", 4))
        return f"{slot_name} = steppe_horn_riser(bars={rb})"

    def dsp_note(self, params: Dict[str, Any]) -> str:
        return "WAR HORN FX: G2 battle horn swell + canyon bronze impact"

    def standalone_code(self) -> str:
        return '''
def steppe_horn_riser(bars: int = 4, n: int = N_LOOP) -> np.ndarray:
    """Epic G2 brass battle-horn swell + steppe canyon wind riser honoring `bars`."""
    rng = np.random.default_rng(505)
    out = np.zeros((n, 2), dtype=np.float64)
    vis_bars = max(1, min(N_BARS, int(bars)))
    rn = min(n, int(round(vis_bars * BAR_SEC * SR)))
    p0 = max(0, n - rn)
    t = np.arange(rn, dtype=np.float64) / SR
    u = np.linspace(0.0, 1.0, rn)
    ph = 2.0 * np.pi * (ROOT_HZ * 2.0) * t
    horn = np.tanh((np.sin(ph) * 0.65 + np.sin(ph * 2.0) * 0.42 + np.sin(ph * 3.0) * 0.30) * 1.8) * (u ** 1.6) * 0.34
    sos = butter(2, [480.0 / (SR * 0.5), 6800.0 / (SR * 0.5)], btype="band", output="sos")
    wind = sosfilt(sos, rng.standard_normal((rn, 2)), axis=0) * (u ** 2.1)[:, None] * 0.20
    out[p0:p0 + rn] = wind + stereo(horn)
    return out
'''


# Auto-register all 7 Turkic / Steppe Ethno-Rave modules
register_module(SteppeWarKickModule())
register_module(SteppeGallopKickModule())
register_module(KhoomeiThroatBassModule())
register_module(SteppeWarDrumsModule())
register_module(DombraPluckModule())
register_module(KobyzSybyzgyLeadModule())
register_module(SteppeBreakKopuzModule())
register_module(SteppeHornRiserModule())
