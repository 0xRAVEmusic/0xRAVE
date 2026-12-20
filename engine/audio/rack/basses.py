"""
0xRAVE v6.0 Hardstyle / Raw Hard Techno Offbeat Pumping Reverse-Bass (`reverse_bass`).
Completely distinct from 0x001's 16th-note Berlin gallop bass & warehouse mono rumble:
  - Reverse-swell envelope rising steeply into the offbeat '&' of every beat!
  - Follows the track's multi-bar chord root progression (E1 -> C2 -> A1 -> B1) in Drop 2!
  - Dual-band design: phase-locked mono sub fundamental (<125 Hz) + saturated mid-bass crunch (140-720 Hz)!
"""
from typing import Any, Dict, List
import numpy as np

from ..composer.registry import ModuleOutput, RackModule, RenderContext, SectionRenderContext, register_module
from ..dsp.filters import butter_filter, peaking_eq, resonant_lpf_env, soft_clip
from ..dsp.oscillators import polyblep_morph


class ReverseBassModule(RackModule):
    name = "reverse_bass"
    role = "bass"
    default_label = "REV-BASS"
    sidechain_duck = 0.88
    mix_gain = 0.88

    def render(self, ctx: RenderContext, params: Dict[str, Any], sec: SectionRenderContext, n_samples: int) -> ModuleOutput:
        out = np.zeros((n_samples, 2), dtype=np.float64)
        mask = np.zeros((sec.n_bars, 16), dtype=np.uint8)
        sub_weight = float(params.get("sub_weight", 0.85))
        crunch = float(params.get("crunch", 2.4))
        chords = ctx.patterns.get("anthem_chords") or [[0, 2, 4], [5, 7, 9], [3, 5, 7], [4, 6, 8]]

        beat_n = max(64, int(round(ctx.beat_dur * ctx.sr)))
        # Reverse-bass wave starts at 30% of beat (~118ms clear kick-attack pocket!) with 16th-note amp/filter gallop!
        rb_n = max(64, int(round(ctx.beat_dur * 0.70 * ctx.sr)))
        t = np.arange(rb_n, dtype=np.float64) / ctx.sr
        u = np.linspace(0.0, 1.0, rb_n)
        gallop = 0.88 + 0.12 * np.sin(2.0 * np.pi * (2.0 * u - 0.15))
        rev_env = np.where(u < 0.62, np.power(u / 0.62, 1.85), np.power(np.maximum(0.0, (1.0 - u) / 0.38), 0.80)) * gallop
        rev_env *= (1.0 - np.exp(-t / 0.009))

        for b in range(sec.n_bars):
            if sec.fakeout_bar is not None and b == sec.fakeout_bar:
                continue
            if sec.is_drop2 and sec.n_bars >= 32 and b == 23:
                # True 1-bar mid-climax breath turnaround at Bar 24 (~2:19)!
                continue
            if sec.cutout_bar is not None and sec.cutout_bar <= b < (sec.cutout_bar + sec.cutout_bars):
                continue
            if sec.is_build and sec.n_bars >= 8 and b >= sec.n_bars - 1:
                continue

            # Harmonic bassline motion in Drop 2 (follows chord roots every bar!), rooted in Drop 1/Intro for chest stomp!
            if sec.is_drop2:
                ch = chords[(b // 2) % len(chords)]
                root_deg = int(ch[0]) if isinstance(ch, (list, tuple)) and ch else 0
                f0 = ctx.bass_scale[root_deg % len(ctx.bass_scale)]
                if f0 > 78.0:
                    f0 *= 0.5
            else:
                # Subtle bar-4 harmonic turnaround pull (root -> b6/5th) even in Drop 1!
                root_deg = 5 if (sec.is_drop and b % 4 == 3) else 0
                f0 = ctx.bass_scale[root_deg % len(ctx.bass_scale)]
                if f0 > 72.0:
                    f0 *= 0.5

            for beat_in_bar in range(4):
                if sec.vacuum_beats > 0 and b == sec.n_bars - 1 and beat_in_bar >= (4 - sec.vacuum_beats):
                    continue
                if ctx.is_short and sec.is_drop and b == sec.n_bars - 1 and beat_in_bar >= 2:
                    continue
                p0 = int(round((b * 4 + beat_in_bar + 0.30) * ctx.beat_dur * ctx.sr))
                if p0 >= n_samples:
                    break
                p1 = min(n_samples, p0 + rb_n)
                ln = p1 - p0
                tl = t[:ln]
                el = rev_env[:ln]

                # Sub layer (phase-locked mono sub + punchy 90-150 Hz 2nd/3rd harmonic translation on small speakers!)
                sub = (np.sin(2.0 * np.pi * f0 * tl) * 0.80 + np.sin(2.0 * np.pi * f0 * 2.0 * tl) * 0.36 + np.sin(2.0 * np.pi * f0 * 3.0 * tl) * 0.14) * el * sub_weight

                # Mid-bass reverse-crunch layer (PolyBLEP saw/square -> asymmetric overdrive -> resonant sweep!)
                f_arr = np.full(ln, f0 * 2.0, dtype=np.float64)
                saw_l = polyblep_morph(f_arr * 0.997, ln, sr=ctx.sr, square_mix=0.26, pw=0.45, phase0=0.1)
                saw_r = polyblep_morph(f_arr * 1.003, ln, sr=ctx.sr, square_mix=0.26, pw=0.45, phase0=0.4)
                fc_hi = float(np.clip(sec.cutoff_end * 0.78, 460.0, 1450.0))
                cr_l = resonant_lpf_env(soft_clip(saw_l, drive=crunch, sr=ctx.sr, oversample=2), 180.0, fc_hi, 240.0, 0.045, q=2.1, sr=ctx.sr)
                cr_r = resonant_lpf_env(soft_clip(saw_r, drive=crunch, sr=ctx.sr, oversample=2), 190.0, fc_hi * 1.04, 250.0, 0.045, q=2.1, sr=ctx.sr)
                cr_l = butter_filter(cr_l, 120.0, "high", order=3, sr=ctx.sr) * el * 0.50
                cr_r = butter_filter(cr_r, 120.0, "high", order=3, sr=ctx.sr) * el * 0.50

                out[p0:p1, 0] += sub + cr_l
                out[p0:p1, 1] += sub + cr_r
                # Illuminate offbeat reverse-bass steps (2, 6, 10, 14 -> LEDs 3, 7, 11, 15) in `RAW KICK / REV-BASS SEQ`!
                off_st = beat_in_bar * 4 + 2
                if b < sec.n_bars and off_st < 16:
                    mask[b, off_st] = 1

        out = peaking_eq(out, 115.0, +2.0, q=1.1, sr=ctx.sr)
        out = peaking_eq(out, 225.0, -2.6, q=1.2, sr=ctx.sr)
        return ModuleOutput(audio=out, step_mask=mask)

    def hud_expr(self, slot_name: str, params: Dict[str, Any], sec: SectionRenderContext) -> str:
        sw = round(float(params.get("sub_weight", 0.85)), 2)
        cr = round(float(params.get("crunch", 2.4)), 2)
        return f"{slot_name} = reverse_bass(sub={sw}, crunch={cr})"

    def dsp_note(self, params: Dict[str, Any]) -> str:
        cr = round(float(params.get("crunch", 2.4)), 2)
        return f"REVERSE BASS: offbeat swell sub + {cr}x distorted mid-crunch"

    def standalone_code(self) -> str:
        return '''def reverse_bass(sub: float = 0.85, crunch: float = 2.4, n: int = N_LOOP) -> np.ndarray:
    """Offbeat pumping Hardstyle/Hard Techno reverse-bass following scale progression."""
    rb_n = max(64, int(round(BEAT_SEC * 0.78 * SR)))
    t = np.arange(rb_n, dtype=np.float64) / SR
    u = np.linspace(0.0, 1.0, rb_n)
    env = np.where(u < 0.62, (u / 0.62) ** 1.55, np.maximum(0.0, (1.0 - u) / 0.38) ** 0.75)
    out = np.zeros((n, 2), dtype=np.float64)
    sos_lp = butter(2, 920.0 / (SR * 0.5), btype="low", output="sos")
    sos_hp = butter(2, 145.0 / (SR * 0.5), btype="high", output="sos")
    bass_roots = (0, 5, 3, 4)  # Exact ANTHEM_CHORDS roots (E / C / A / B — ZERO out-of-key F#!)
    for b in range(int(np.ceil(n / (BEAT_SEC * SR)))):
        p0 = int(round((b + 0.20) * BEAT_SEC * SR))
        if p0 >= n:
            break
        p1 = min(n, p0 + rb_n)
        ln = p1 - p0
        deg = bass_roots[(b // 4) % len(bass_roots)]
        f0 = ROOT_HZ * SCALE_RATIOS[deg % len(SCALE_RATIOS)]
        if f0 > 72.0:
            f0 *= 0.5
        s_mono = np.sin(2.0 * np.pi * f0 * t[:ln]) * env[:ln] * sub
        saw = 2.0 * ((t[:ln] * f0 * 2.0) % 1.0) - 1.0
        mid_c = sosfilt(sos_lp, sosfilt(sos_hp, np.tanh(saw * crunch))) * env[:ln] * 0.38
        out[p0:p1, 0] += s_mono + mid_c
        out[p0:p1, 1] += s_mono + mid_c * 0.94
    return mono_sub(out, 120.0)'''


register_module(ReverseBassModule())
