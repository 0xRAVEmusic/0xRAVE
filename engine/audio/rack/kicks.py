"""
0xRAVE v6.0 Raw Hard Techno / Rawstyle Kick Modules (`raw_tok_kick`, `gated_zaag_kick`).
Completely distinct from 0x001's rounded Berlin sine kick:
  - `raw_tok_kick`: Hollow resonant metallic TOK punch (680->240 Hz) + saturated mono sub-tail + Bar-4 ghost pickup!
  - `gated_zaag_kick`: Heavy industrial mid-crunch + gated cavernous metallic snap + tight sub punch for Drop 2 switches!
"""
from typing import Any, Dict, List
import numpy as np

from ..composer.registry import ModuleOutput, RackModule, RenderContext, SectionRenderContext, get_module, register_module
from ..dsp.filters import butter_filter, peaking_eq, soft_clip


def _synth_raw_tok_hit(sr: int, root_f1: float, drive: float, tail_ms: float, rng: np.random.Generator, vel: float = 1.0) -> np.ndarray:
    dur = max(0.22, min(0.38, (tail_ms + 95.0) * 0.001))
    n = int(round(dur * sr))
    t = np.arange(n, dtype=np.float64) / sr

    # 1. Signature Rawstyle / Raw Hard Techno "TOK" Punch (first 36 ms: 840->240 Hz resonant hollow knock!)
    tok_n = min(n, int(0.036 * sr))
    tt = t[:tok_n]
    f_tok = 240.0 + 600.0 * np.exp(-tt / 0.0075)
    tok = np.sin(np.cumsum(2.0 * np.pi * f_tok / sr)) * np.exp(-tt / 0.013) * (1.0 - np.exp(-tt / 0.0007))
    tok = peaking_eq(tok, 420.0, +4.2, q=2.2, sr=sr)
    tok = soft_clip(tok, drive=2.2, sr=sr, oversample=2)

    # Crisp midrange transient click (1.8-4.8 kHz -> translates cleanly on mobile speakers in Short Layer 1!)
    clk_n = min(n, int(0.012 * sr))
    clk = butter_filter(rng.standard_normal(clk_n), [2000.0, 5200.0], "band", order=2, sr=sr)
    clk *= np.exp(-np.arange(clk_n) / (0.0028 * sr)) * (1.0 - np.exp(-np.arange(clk_n) / (0.0005 * sr)))

    # 2. Distorted Pitch-Tail + Authoritative Mono Fundamental Sub (tighter decay -> crisp kick-to-offbeat-bass pocket!)
    tau_tail = max(0.070, tail_ms * 0.00084)
    f_tail = root_f1 + 145.0 * np.exp(-t / 0.016) + 42.0 * np.exp(-t / 0.045)
    ph = np.cumsum(2.0 * np.pi * f_tail / sr)
    raw_tail = (np.sin(ph) * 0.86 + np.sin(ph * 2.0) * 0.26 + np.sin(ph * 3.0) * 0.12) * np.exp(-t / tau_tail) * (1.0 - np.exp(-t / 0.0012))
    tail_env = np.clip((t - 0.008) / 0.014, 0.25, 1.0)
    tail_dist = soft_clip(raw_tail * tail_env, drive=float(np.clip(drive, 1.6, 4.5)), sr=sr, oversample=4)
    tail_dist = peaking_eq(tail_dist, 98.0, +2.4, q=1.15, sr=sr)
    tail_dist = peaking_eq(tail_dist, 240.0, -3.4, q=1.25, sr=sr)

    sig = tail_dist * 0.88
    sig[:tok_n] += tok * (0.68 * vel)
    sig[:clk_n] += clk * (0.46 * vel)
    sig = soft_clip(sig, drive=1.25, sr=sr, oversample=4)
    sig = peaking_eq(sig, 1650.0, +1.6, q=1.0, sr=sr)
    sig = peaking_eq(sig, 3000.0, +1.2, q=1.1, sr=sr)
    sig = butter_filter(sig, 9600.0, "low", order=2, sr=sr)
    sig = butter_filter(sig, 28.0, "high", order=2, sr=sr)
    fade_n = min(n // 5, int(0.018 * sr))
    sig[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)
    return sig


def _synth_gated_zaag_hit(sr: int, root_f1: float, drive: float, tail_ms: float, rng: np.random.Generator, vel: float = 1.0) -> np.ndarray:
    """Heavy Industrial Gated Crunch Kick (Drop 2 Climax Kick-Switch): aggressive buzz-crunch punch + gated industrial snap!"""
    dur = max(0.24, min(0.38, (tail_ms + 110.0) * 0.001))
    n = int(round(dur * sr))
    t = np.arange(n, dtype=np.float64) / sr

    # 1. Aggressive Saw-Modulated Raw Crunch Attack (first 55 ms)
    f_body = root_f1 + 190.0 * np.exp(-t / 0.011) + 55.0 * np.exp(-t / 0.036)
    ph = np.cumsum(2.0 * np.pi * f_body / sr)
    saw_mod = (2.0 * ((ph / (2.0 * np.pi)) % 1.0) - 1.0) * np.exp(-t / 0.055)
    sub_core = np.sin(ph) * np.exp(-t / max(0.088, tail_ms * 0.00095))
    crunch = soft_clip(sub_core * 0.86 + saw_mod * 0.42, drive=float(np.clip(drive * 1.22, 2.4, 4.9)), sr=sr, oversample=4)
    crunch = peaking_eq(crunch, 44.0, +0.6, q=1.10, sr=sr)
    crunch = peaking_eq(crunch, 95.0, +3.0, q=1.05, sr=sr)
    crunch = peaking_eq(crunch, 240.0, -4.2, q=1.10, sr=sr)
    crunch = peaking_eq(crunch, 4800.0, -2.2, q=1.2, sr=sr)

    # 2. Gated Warehouse Metallic Snap Tail (HPF >= 380 Hz so 200-315 Hz stays razor-clean in DROP_2B!)
    gn = min(n, int(round((tail_ms + 30.0) * 0.001 * sr)))
    g_noise = butter_filter(rng.standard_normal(gn), [380.0, 1650.0], "band", order=2, sr=sr)
    gt = t[:gn]
    g_gate = tail_ms * 0.001
    g_env = np.where(gt < g_gate, np.clip(gt / 0.018, 0.0, 1.0) * 0.30, 0.30 * np.exp(-(gt - g_gate) / 0.008))
    crunch[:gn] += np.tanh(g_noise * 2.0) * g_env * vel

    sig = butter_filter(crunch, 5200.0, "low", order=2, sr=sr)
    sig = butter_filter(sig, 28.0, "high", order=2, sr=sr)
    fade_n = min(n // 5, int(0.016 * sr))
    sig[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)
    return sig


def _render_kick_pattern(
    ctx: RenderContext,
    params: Dict[str, Any],
    sec: SectionRenderContext,
    n_samples: int,
    is_zaag: bool = False,
) -> ModuleOutput:
    out = np.zeros((n_samples, 2), dtype=np.float64)
    rv = np.zeros((n_samples, 2), dtype=np.float64)
    triggers: List[int] = []
    mask = np.zeros((sec.n_bars, 16), dtype=np.uint8)

    drive = float(params.get("drive", 3.1))
    tail_ms = float(params.get("tail_ms", 145.0))
    sw_mod_name = params.get("switch_module")

    # Distinct timbral escalation: cleaner punch in RAW_INTRO/OUTRO vs harder saturated +2.5 dB attack detonation on DROPS!
    eff_drive = drive * (1.16 if sec.is_drop else 0.84)
    hit_a = _synth_raw_tok_hit(ctx.sr, ctx.root_f1, eff_drive, tail_ms, ctx.rng) if not is_zaag else _synth_gated_zaag_hit(ctx.sr, ctx.root_f1, eff_drive, tail_ms, ctx.rng)
    if sec.is_drop and not is_zaag:
        hit_a = peaking_eq(hit_a, 3000.0, +2.4, q=1.1, sr=ctx.sr)
    hit_sw = _synth_gated_zaag_hit(ctx.sr, ctx.root_f1, drive * 1.12, tail_ms * 0.95, ctx.rng) if (sw_mod_name == "gated_zaag_kick") else hit_a
    hit_ghost = butter_filter(hit_a, 75.0, "high", order=3, sr=ctx.sr) * 0.56

    for b in range(sec.n_bars):
        # True clean mid-drop cutout & fakeout silence (zero kick bleed!)
        if sec.fakeout_bar is not None and b == sec.fakeout_bar:
            continue
        if sec.is_drop2 and sec.n_bars >= 32 and b == 23:
            # 1-bar mid-climax turnaround dropout to break up 16-bar plateau!
            continue
        if sec.cutout_bar is not None and sec.cutout_bar <= b < (sec.cutout_bar + sec.cutout_bars):
            continue
        # Mute kick on final build bar if hpf_sweep + vacuum is active on a long build
        if sec.is_build and sec.n_bars >= 8 and b >= sec.n_bars - 1:
            continue

        use_sw = (sec.kick_switch_after is not None and b >= sec.kick_switch_after)
        cur_hit = hit_sw if use_sw else hit_a

        for st in range(16):
            if sec.vacuum_beats > 0 and b == sec.n_bars - 1 and st >= (16 - sec.vacuum_beats * 4):
                continue
            # Hold Short Drop Bar 8 at full punch through beat 3 (mute ONLY final beat st >= 12 -> ZERO premature 1.5s sag!)
            if ctx.is_short and sec.is_drop and b == sec.n_bars - 1 and st >= 12:
                continue
            # Brief 1-beat breathing pockets at Drop 2B bars 19 & 27 (st >= 12) preventing 25s climax fatigue!
            if sec.is_drop2 and sec.n_bars >= 32 and b in (19, 27) and st >= 12:
                continue
            is_down = (st % 4 == 0)
            # Punchy Rawstyle double-kick pickup on Bar 4/8/12 step 14 (breaks 4/4 monotony!)
            is_ghost = (sec.is_drop and (b % 4 == 3) and st == 14)
            if not (is_down or is_ghost):
                continue
            p0 = int(round((b * 16 + st) * ctx.step_dur * ctx.sr))
            if p0 >= n_samples:
                break
            sig = hit_ghost if is_ghost else cur_hit
            p1 = min(n_samples, p0 + len(sig))
            amp = (0.72 if is_ghost else 1.0) * (1.08 if use_sw else 1.0)
            out[p0:p1, 0] += sig[:p1 - p0] * amp
            out[p0:p1, 1] += sig[:p1 - p0] * amp
            if is_down:
                triggers.append(p0)
                mask[b, st] = 1
                if sec.is_drop and not use_sw and not ctx.is_short:
                    # Raw industrial sidechained 120-210 Hz warehouse rumble tail under Drop 1 & Drop 2A kick!
                    rn_len = min(n_samples - p0, int(round(ctx.beat_dur * 0.92 * ctx.sr)))
                    if rn_len > 64:
                        tr_r = np.arange(rn_len, dtype=np.float64) / ctx.sr
                        rum_n = ctx.rng.standard_normal(rn_len)
                        rum = butter_filter(soft_clip(rum_n, drive=2.4, sr=ctx.sr, oversample=2), [55.0, 195.0], "band", order=3, sr=ctx.sr)
                        rum_env = np.clip((tr_r - 0.065) / 0.055, 0.0, 1.0) * np.exp(-np.maximum(0.0, tr_r - 0.065) / 0.14)
                        rum *= rum_env * 0.24
                        out[p0:p0 + rn_len, 0] += rum
                        out[p0:p0 + rn_len, 1] += rum
                if use_sw:
                    # Subtle industrial room tail on switched gated-zaag kick
                    rv_k = butter_filter(sig[:p1 - p0], [320.0, 2600.0], "band", order=2, sr=ctx.sr) * 0.16
                    rv[p0:p1, 0] += rv_k
                    rv[p0:p1, 1] += rv_k

    return ModuleOutput(audio=out, reverb_send=rv, kick_triggers=triggers, step_mask=mask)


class RawTokKickModule(RackModule):
    name = "raw_tok_kick"
    role = "kick"
    default_label = "RAW KICK"
    sidechain_duck = 0.0
    mix_gain = 1.0

    def render(self, ctx: RenderContext, params: Dict[str, Any], sec: SectionRenderContext, n_samples: int) -> ModuleOutput:
        return _render_kick_pattern(ctx, params, sec, n_samples, is_zaag=False)

    def hud_expr(self, slot_name: str, params: Dict[str, Any], sec: SectionRenderContext) -> str:
        drv = round(float(params.get("drive", 3.1)), 2)
        tms = int(round(float(params.get("tail_ms", 145))))
        return f"{slot_name} = raw_tok_kick(drive={drv}, tail_ms={tms})"

    def dsp_note(self, params: Dict[str, Any]) -> str:
        drv = round(float(params.get("drive", 3.1)), 2)
        return f"RAW TOK KICK: 840->240Hz hollow knock + {drv}x saturated sub-tail"

    def standalone_code(self) -> str:
        return '''def raw_tok_kick(drive: float = 3.1, tail_ms: int = 145, n: int = N_LOOP) -> np.ndarray:
    """Raw Hard Techno / Rawstyle 840->240Hz TOK punch + saturated mono sub-tail."""
    beat_n = max(64, int(round(BEAT_SEC * SR)))
    hit_n = min(n, int(round((tail_ms + 95) * 0.001 * SR)))
    t = np.arange(hit_n, dtype=np.float64) / SR
    tok_n = min(hit_n, int(0.036 * SR))
    tt = t[:tok_n]
    tok = np.tanh(np.sin(np.cumsum(2*np.pi*(240 + 600*np.exp(-tt/0.0075))/SR)) * np.exp(-tt/0.013) * 2.2)
    f_tail = ROOT_HZ + 145.0 * np.exp(-t / 0.016) + 42.0 * np.exp(-t / 0.045)
    ph = np.cumsum(2.0 * np.pi * f_tail / SR)
    tail = np.tanh((np.sin(ph)*0.86 + np.sin(ph*2)*0.22) * np.exp(-t/(tail_ms*0.001)) * drive)
    hit = tail * 0.85
    hit[:tok_n] += tok * 0.55
    hit = hit / (np.max(np.abs(hit)) + 1e-9)
    out = np.zeros(n, dtype=np.float64)
    for b in range(int(np.ceil(n / beat_n))):
        p0 = int(round(b * BEAT_SEC * SR))
        if p0 >= n:
            break
        p1 = min(n, p0 + hit_n)
        out[p0:p1] += hit[:p1 - p0]
    return stereo(out)'''


class GatedZaagKickModule(RackModule):
    name = "gated_zaag_kick"
    role = "kick"
    default_label = "ZAAG KICK"
    sidechain_duck = 0.0
    mix_gain = 1.02

    def render(self, ctx: RenderContext, params: Dict[str, Any], sec: SectionRenderContext, n_samples: int) -> ModuleOutput:
        return _render_kick_pattern(ctx, params, sec, n_samples, is_zaag=True)

    def hud_expr(self, slot_name: str, params: Dict[str, Any], sec: SectionRenderContext) -> str:
        drv = round(float(params.get("drive", 3.1)) * 1.15, 2)
        return f"{slot_name} = gated_zaag_kick(drive={drv}, gate_ms=145)"

    def dsp_note(self, params: Dict[str, Any]) -> str:
        return "ZAAG KICK SWITCH: saw-crunch + 145ms hard gate + octave anthem"

    def standalone_code(self) -> str:
        return '''def gated_zaag_kick(drive: float = 3.56, gate_ms: int = 145, n: int = N_LOOP) -> np.ndarray:
    """Climax kick-switch: saw-modulated mid-crunch + explicit 5ms cosine gate-off at gate_ms."""
    beat_n = max(64, int(round(BEAT_SEC * SR)))
    gate_s = max(0.05, float(gate_ms) * 0.001)
    hit_n = min(n, int(round((gate_s + 0.04) * SR)))
    t = np.arange(hit_n, dtype=np.float64) / SR
    f_b = ROOT_HZ + 190.0 * np.exp(-t / 0.011) + 55.0 * np.exp(-t / 0.036)
    ph = np.cumsum(2.0 * np.pi * f_b / SR)
    saw = (2.0 * ((ph / (2.0 * np.pi)) % 1.0) - 1.0) * np.exp(-t / 0.055)
    gate_env = np.where(t <= gate_s, 1.0, 0.5 * (1.0 + np.cos(np.pi * np.clip((t - gate_s) / 0.005, 0.0, 1.0))))
    hit = np.tanh((np.sin(ph) * np.exp(-t / gate_s) * 0.78 + saw * 0.42) * drive) * gate_env
    hit = hit / (np.max(np.abs(hit)) + 1e-9)
    out = np.zeros(n, dtype=np.float64)
    for b in range(int(np.ceil(n / beat_n))):
        p0 = int(round(b * BEAT_SEC * SR))
        if p0 >= n:
            break
        p1 = min(n, p0 + hit_n)
        out[p0:p1] += hit[:p1 - p0]
    return stereo(out)'''


register_module(RawTokKickModule())
register_module(GatedZaagKickModule())
