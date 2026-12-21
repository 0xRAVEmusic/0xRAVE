"""
0xRAVE Araba / Drift Phonk modülleri (0 sample, 100% Python DSP):
  - `phonk_kick`: kısa gövdeli, doygun kick; 808'e yer bırakmak için kuyruğu kısa.
  - `slide_808`: nota nota kayan (portamento), harmonikleri küçük hoparlörde de duyulan mono 808 bas.
  - `phonk_kit`: clap/snare, 16'lık hat, triole hat roll ve açık hat.
  - `cowbell_lead`: iki kare osilatörlü 808 cowbell melodisi (oran 1.504), bant geçiren + tanh sürüş.
  - `night_choir`: formant filtreli karanlık koro (breakdown pad'i ve drop 2 kontrası).
  - `turbo_rev`: ateşleme frekansından üretilen motor devri, vites geçişi, turbo ıslığı ve blow-off.
"""
from typing import Any, Dict, List
import numpy as np
from scipy.signal import iirpeak, lfilter

from ..composer.pattern import groove_step_sec, parse_pattern_tokens, phrase_velocity_contour
from ..composer.registry import ModuleOutput, RackModule, RenderContext, SectionRenderContext, register_module
from ..dsp.filters import butter_filter, peaking_eq, resonant_lpf_curve, soft_clip
from ..dsp.oscillators import polyblep_saw, polyblep_square

COWBELL_RATIO = 1.504


def _is_muted(ctx: RenderContext, sec: SectionRenderContext, bar: int, step: int, low_end: bool) -> bool:
    """Bölümün sessizlik kuralları: fakeout/cutout yalnız kick ve bası, vacuum herkesi susturur."""
    if sec.vacuum_beats > 0 and bar == sec.n_bars - 1 and step >= 16 - sec.vacuum_beats * 4:
        return True
    if ctx.is_short and sec.is_drop and bar == sec.n_bars - 1 and step >= 12:
        return True
    if not low_end:
        return False
    if sec.fakeout_bar is not None and bar == sec.fakeout_bar:
        return True
    if sec.is_drop2 and sec.n_bars >= 32 and bar == 23:
        return True
    return sec.cutout_bar is not None and sec.cutout_bar <= bar < sec.cutout_bar + sec.cutout_bars


def _steps(ctx: RenderContext, name: str, default: str) -> List[List[int]]:
    """`x`/`.` adımlarını bar bar döndürür."""
    toks = str(ctx.patterns.get(name) or default).replace("|", " ").split()
    grid = [1 if tok.lower().startswith("x") else 0 for tok in toks]
    grid += [0] * (-len(grid) % 16)
    return [grid[i:i + 16] for i in range(0, len(grid), 16)]


def _is_half(sec: SectionRenderContext, bar: int) -> bool:
    """Yarım tempo bölümü: `halftime: true` olan bölümde zirveye (kick_switch_after) kadar sürer."""
    return bool(sec.extra.get("halftime")) and (sec.kick_switch_after is None or bar < sec.kick_switch_after)


def _pan(mono: np.ndarray, pos: float) -> np.ndarray:
    a = (pos + 1.0) * np.pi * 0.25
    return np.column_stack([mono * np.cos(a), mono * np.sin(a)]) * np.sqrt(2.0)


def _add(buf: np.ndarray, p0: int, sig: np.ndarray, gain: float = 1.0) -> None:
    if p0 < 0 or p0 >= len(buf):
        return
    p1 = min(len(buf), p0 + len(sig))
    buf[p0:p1] += sig[:p1 - p0] * gain


# ---------------------------------------------------------------- kick

def _synth_phonk_kick(sr: int, drive: float, body_hz: float, decay_ms: float, rng: np.random.Generator) -> np.ndarray:
    n = int(0.24 * sr)
    t = np.arange(n) / sr
    f = body_hz + 120.0 * np.exp(-t / 0.012) + 260.0 * np.exp(-t / 0.0028)
    body = np.sin(2.0 * np.pi * np.cumsum(f) / sr) * np.exp(-t / (decay_ms * 0.001))
    click = butter_filter(rng.standard_normal(n), [1800.0, 6500.0], "band", order=2, sr=sr) * np.exp(-t / 0.0032)
    sig = soft_clip(body + click * 0.22, drive=drive, sr=sr, oversample=4)
    sig = peaking_eq(sig, 105.0, +2.0, q=1.0, sr=sr)
    sig = peaking_eq(sig, 330.0, -3.0, q=1.1, sr=sr)
    sig *= 1.0 - np.exp(-t / 0.0004)
    fade = int(0.03 * sr)
    sig[-fade:] *= np.linspace(1.0, 0.0, fade)
    return sig


class PhonkKickModule(RackModule):
    name = "phonk_kick"
    role = "kick"
    default_label = "KICK"
    sidechain_duck = 0.0
    mix_gain = 0.8

    def render(self, ctx: RenderContext, params: Dict[str, Any], sec: SectionRenderContext, n_samples: int) -> ModuleOutput:
        out = np.zeros((n_samples, 2))
        mask = np.zeros((sec.n_bars, 16), dtype=np.uint8)
        triggers: List[int] = []
        drive = float(params.get("drive", 2.4)) * (1.0 if sec.is_drop else 0.8)
        hit = _synth_phonk_kick(ctx.sr, drive, float(params.get("body_hz", 58.0)), float(params.get("decay_ms", 62.0)), ctx.rng)
        bars = _steps(ctx, "kick_pattern", "x . . . x . . . x . . . x . . .")
        half = _steps(ctx, "kick_half", "x . . . . . . . . . x . . . . . x . . . . . x . . . x . . . . .")
        for b in range(sec.n_bars):
            if sec.is_build and b >= sec.n_bars // 2:
                continue
            grid = half if _is_half(sec, b) else bars
            for st, on in enumerate(grid[b % len(grid)]):
                if not on or _is_muted(ctx, sec, b, st, True):
                    continue
                p0 = int(round((b * 16 + st) * ctx.step_dur * ctx.sr))
                _add(out, p0, np.column_stack([hit, hit]), 1.0 if st % 4 == 0 else 0.86)
                triggers.append(p0)
                mask[b, st] = 1
        return ModuleOutput(audio=out, kick_triggers=triggers, step_mask=mask)

    def hud_expr(self, slot_name: str, params: Dict[str, Any], sec: SectionRenderContext) -> str:
        half = ", half=True" if sec.extra.get("halftime") and not sec.extra.get("switched") else ""
        return f"{slot_name} = phonk_kick(drive={float(params.get('drive', 2.4)):.1f}{half})"

    def dsp_note(self, params: Dict[str, Any]) -> str:
        return f"KICK: 440->{float(params.get('body_hz', 58.0)):.0f} Hz sine drop into tanh, short tail for the 808"

    def standalone_code(self) -> str:
        return '''def phonk_kick(drive: float = 2.4, half: bool = False, n: int = N_LOOP) -> np.ndarray:
    """Pitch-dropped sine through tanh with a short tail that leaves room for the 808."""
    hn = int(0.24 * SR)
    t = np.arange(hn) / SR
    f = 58.0 + 120.0 * np.exp(-t / 0.012) + 260.0 * np.exp(-t / 0.0028)
    hit = np.tanh(np.sin(2.0 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.062) * drive) / np.tanh(drive)
    out = np.zeros(n)
    steps = [b * 16 + s for b in range(N_BARS) for s in ((0, 10) if half else (0, 4, 8, 12))]
    for st in steps:
        p0 = int(round(st * STEP_SEC * SR))
        p1 = min(n, p0 + hn)
        out[p0:p1] += hit[:p1 - p0] * 0.85
    return stereo(out)'''


# ---------------------------------------------------------------- 808 bas

class Slide808Module(RackModule):
    name = "slide_808"
    role = "bass"
    default_label = "808 SLIDE"
    sidechain_duck = 0.9
    mix_gain = 0.7

    def render(self, ctx: RenderContext, params: Dict[str, Any], sec: SectionRenderContext, n_samples: int) -> ModuleOutput:
        sr = ctx.sr
        mask = np.zeros((sec.n_bars, 16), dtype=np.uint8)
        events, pat_len = parse_pattern_tokens(str(ctx.patterns.get("bass_riff") or "0 - - - - - 0 - - - 0 - - - 0~3 -"))
        pat_bars = max(1, pat_len // 16)
        half_ev, half_len = parse_pattern_tokens(str(ctx.patterns.get("bass_half") or ctx.patterns.get("bass_riff") or "0 - - - - - - - - - 0 - - - - -"))
        half_bars = max(1, half_len // 16)
        tail_s = float(params.get("tail_s", 1.1))
        glide_n = max(16, int(float(params.get("glide_ms", 70.0)) * 0.001 * sr))
        drive = float(params.get("drive", 2.6)) * (1.12 if sec.is_drop2 else 1.0)
        freq = np.full(n_samples, ctx.root_f1)
        env = np.zeros(n_samples)
        click = np.zeros(n_samples)
        lo_hz = float(params.get("min_hz", 36.0))

        def hz(deg: int) -> float:
            f = ctx.bass_scale[max(0, deg) % len(ctx.bass_scale)]
            while f > lo_hz * 2.0:
                f *= 0.5
            while f < lo_hz:
                f *= 2.0
            return f

        for b in range(sec.n_bars):
            is_half = _is_half(sec, b)
            for ev in (half_ev if is_half else events):
                if ev.step_start // 16 != b % (half_bars if is_half else pat_bars):
                    continue
                st = ev.step_start % 16
                if _is_muted(ctx, sec, b, st, True):
                    continue
                p0 = int(round((b * 16 + st) * ctx.step_dur * sr))
                ln = min(n_samples - p0, int(round(ev.dur_steps * ctx.step_dur * sr)))
                if ln < 64:
                    continue
                f0 = hz(ev.degree)
                f1 = hz(ev.slide_to_deg) if ev.slide_to_deg is not None else f0
                seg = np.full(ln, f0)
                if f1 != f0:
                    s0 = ln // 3
                    g = min(ln - s0, glide_n * 2)
                    seg[s0:s0 + g] = np.geomspace(f0, f1, g)
                    seg[s0 + g:] = f1
                freq[p0:p0 + ln] = seg
                t = np.arange(ln) / sr
                e = (1.0 - np.exp(-t / 0.0025)) * np.exp(-t / tail_s)
                rel = min(ln // 3, int(0.012 * sr))
                e[-rel:] *= 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, rel)))
                env[p0:p0 + ln] = e * (1.08 if ev.accent else 1.0)
                click[p0:p0 + ln] = 34.0 * np.exp(-t / 0.018)
                mask[b, st] = 1

        phase = 2.0 * np.pi * np.cumsum(freq + click) / sr
        core = np.sin(phase)
        sub = core * env
        # Doygunluk harmonik üretir: küçük hoparlör ve telefonda bas böyle duyulur.
        grit = soft_clip(core * env * 1.1 + 0.18 * np.sin(2.0 * phase) * env, drive=drive, sr=sr, oversample=4)
        grit = butter_filter(grit, 90.0, "high", order=2, sr=sr)
        grit = resonant_lpf_curve(grit, np.geomspace(max(300.0, sec.cutoff_start), max(300.0, sec.cutoff_end), n_samples), q_curve=0.71, sr=sr)
        # Kapı hoparlörü bandı: subwoofer'sız arabada bas notasını 120-250 Hz taşır
        grit = peaking_eq(grit, 170.0, float(params.get("door_db", 4.0)), q=0.8, sr=sr)
        if sec.extra.get("halftime") and sec.kick_switch_after is not None:
            grit[:int(round(sec.kick_switch_after * ctx.bar_dur * sr))] *= 1.25
        sig = sub * float(params.get("sub", 0.9)) + grit * float(params.get("grit", 0.55))
        return ModuleOutput(audio=np.column_stack([sig, sig]), step_mask=mask)

    def hud_expr(self, slot_name: str, params: Dict[str, Any], sec: SectionRenderContext) -> str:
        return f"{slot_name} = slide_808(drive={float(params.get('drive', 2.6)):.1f}, glide={int(params.get('glide_ms', 70))})"

    def dsp_note(self, params: Dict[str, Any]) -> str:
        return f"808: phase-continuous sine + {int(params.get('glide_ms', 70))} ms glide, tanh adds small-speaker harmonics"

    def standalone_code(self) -> str:
        return '''def slide_808(drive: float = 2.6, glide: int = 70, n: int = N_LOOP) -> np.ndarray:
    """Phase-continuous gliding 808 sine with tanh harmonics."""
    freq = np.full(n, ROOT_HZ)
    env = np.zeros(n)
    roots = (0, 0, 5, 4)
    gl = int(glide * 0.001 * SR)
    for b in range(N_BARS):
        f_bar = ROOT_HZ * SCALE_RATIOS[roots[b % 4]]
        while f_bar > 72.0:
            f_bar *= 0.5
        for st, dur in ((0, 6), (6, 4), (10, 4), (14, 2)):
            p0 = int(round((b * 16 + st) * STEP_SEC * SR))
            ln = min(n - p0, int(round(dur * STEP_SEC * SR)))
            t = np.arange(ln) / SR
            freq[p0:p0 + ln] = f_bar
            if st == 14 and gl < ln:
                freq[p0:p0 + gl] = np.geomspace(f_bar, f_bar * 1.5, gl)
                freq[p0 + gl:p0 + ln] = f_bar * 1.5
            env[p0:p0 + ln] = (1.0 - np.exp(-t / 0.0025)) * np.exp(-t / 0.55)
    core = np.sin(2.0 * np.pi * np.cumsum(freq) / SR) * env
    grit = np.tanh(core * drive) / np.tanh(drive)
    sos = butter(2, [90.0 / (SR * 0.5), 1400.0 / (SR * 0.5)], btype="band", output="sos")
    return stereo(core * 0.62 + sosfilt(sos, grit) * 0.35)'''


# ---------------------------------------------------------------- davullar

def _noise_hit(sr: int, dur: float, lo: float, hi: float, tau: float, rng: np.random.Generator, side: float = 0.4) -> np.ndarray:
    n = int(dur * sr)
    t = np.arange(n) / sr
    c, s = rng.standard_normal(n), rng.standard_normal(n) * side
    st = butter_filter(np.column_stack([c + s, c - s]), [lo, hi], "band", order=2, sr=sr)
    env = (1.0 - np.exp(-t / 0.0008)) * np.exp(-t / tau)
    env[-n // 6:] *= np.linspace(1.0, 0.0, len(env[-n // 6:]))
    return st * env[:, None]


def _phonk_clap(sr: int, rng: np.random.Generator) -> np.ndarray:
    n = int(0.26 * sr)
    t = np.arange(n) / sr
    burst = sum(np.exp(-np.maximum(0.0, t - d) / tau) * (t >= d) for d, tau in ((0.0, 0.006), (0.011, 0.006), (0.022, 0.075)))
    c, s = rng.standard_normal(n), rng.standard_normal(n) * 0.45
    crack = butter_filter(np.column_stack([c + s, c - s]), [900.0, 7800.0], "band", order=2, sr=sr) * burst[:, None]
    snap = np.sin(2.0 * np.pi * np.cumsum(185.0 + 110.0 * np.exp(-t / 0.01)) / sr) * np.exp(-t / 0.05)
    hit = soft_clip(crack * 0.75 + (snap * 0.55)[:, None], drive=1.9, sr=sr, oversample=2)
    hit[-n // 6:] *= np.linspace(1.0, 0.0, len(hit[-n // 6:]))[:, None]
    return hit * 0.62


class PhonkKitModule(RackModule):
    name = "phonk_kit"
    role = "drums"
    default_label = "DRUMS"
    sidechain_duck = 0.4
    mix_gain = 1.2

    def render(self, ctx: RenderContext, params: Dict[str, Any], sec: SectionRenderContext, n_samples: int) -> ModuleOutput:
        sr, rng = ctx.sr, ctx.rng
        out, rv = np.zeros((n_samples, 2)), np.zeros((n_samples, 2))
        mask = np.zeros((sec.n_bars, 16), dtype=np.uint8)
        hats = [_noise_hit(sr, 0.06, 6200.0, 15500.0, 0.016, rng) for _ in range(5)]
        opens = [_noise_hit(sr, 0.22, 5600.0, 15000.0, 0.075, rng, 0.55) for _ in range(3)]
        rims = [_noise_hit(sr, 0.05, 1500.0, 4200.0, 0.009, rng, 0.25) for _ in range(3)]
        clap = _phonk_clap(sr, rng)
        clap_bars = _steps(ctx, "clap_pattern", ". . . . x . . . . . . . x . . .")
        clap_half = _steps(ctx, "clap_half", ". . . . . . . . x . . . . . . .")
        intro = not (sec.is_drop or sec.is_build or sec.is_break or sec.is_outro)

        def at(b: int, st: float, role: str = "drums") -> int:
            base = groove_step_sec(int(st), ctx.step_dur, role=role, groove="straight_tight", swing=ctx.swing, humanize_ms=ctx.humanize_ms, rng=rng)
            return int(round((b * ctx.bar_dur + base + (st - int(st)) * ctx.step_dur) * sr))

        if sec.is_build:
            self._render_roll(ctx, sec, out, rv, clap)
        for b in range(sec.n_bars):
            if intro and not ctx.is_short and sec.n_bars >= 12 and b < sec.n_bars // 2:
                continue
            if sec.is_outro and b >= sec.n_bars // 2:
                break
            lvl = 0.6 if intro and not ctx.is_short and (sec.n_bars < 12 or b < sec.n_bars * 3 // 4) else 1.0
            is_half = _is_half(sec, b)
            claps = clap_half if is_half else clap_bars
            climax = sec.is_drop and sec.kick_switch_after is not None and b >= sec.kick_switch_after
            for st in range(16):
                if _is_muted(ctx, sec, b, st, False):
                    continue
                vel = phrase_velocity_contour(b, st, rng)
                if not (sec.is_build and b >= sec.n_bars // 2):
                    accent = 1.0 if st % 4 == 0 else (0.72 if st % 2 == 0 else 0.46)
                    _add(out, at(b, st), hats[(b * 16 + st) % 5], 0.42 * vel * accent * lvl)
                if st % 4 == 2 and (sec.is_drop or sec.is_outro) and not is_half:
                    _add(out, at(b, st), opens[(b + st) % 3], (0.46 if climax or b % 16 >= 8 else 0.28) * vel)
                if not sec.is_build and claps[b % len(claps)][st]:
                    p = at(b, st, "clap")
                    _add(out, p, clap, 0.95 * lvl)
                    _add(rv, p, clap, 0.32 * lvl)
                    mask[b, st] = 1
                if sec.is_drop and st in (3, 11) and b % 2 == 1:
                    _add(out, at(b, st), rims[(b + st) % 3], 0.55 * vel)
            # Triole hat roll: her 4 barda bir, son vuruşta
            if sec.is_drop and (b % 4 == 3 or (is_half and b % 2 == 1)) and not _is_muted(ctx, sec, b, 12, False):
                for k in range(6):
                    _add(out, at(b, 12 + k * 4.0 / 6.0), hats[k % 5], 0.30 + 0.07 * k)
        return ModuleOutput(audio=out, reverb_send=rv, step_mask=mask)

    @staticmethod
    def _render_roll(ctx: RenderContext, sec: SectionRenderContext, out: np.ndarray, rv: np.ndarray, clap: np.ndarray) -> None:
        total = sec.n_bars * 32
        for sub in range(total):
            b, st = sub // 32, (sub % 32) / 2.0
            if _is_muted(ctx, sec, b, int(st), False):
                break
            prog = sub / total
            every = 8 if prog < 0.5 else (4 if prog < 0.75 else (2 if prog < 0.875 else 1))
            if sub % every == 0:
                p = int(round(sub * ctx.step_dur * 0.5 * ctx.sr))
                _add(out, p, clap, 0.22 + 0.55 * prog)
                _add(rv, p, clap, 0.10 + 0.20 * prog)

    def hud_expr(self, slot_name: str, params: Dict[str, Any], sec: SectionRenderContext) -> str:
        return f"{slot_name} = phonk_kit(rolls=6)"

    def dsp_note(self, params: Dict[str, Any]) -> str:
        return "DRUMS: triple-burst clap + 16th noise hats + 6-hit triplet rolls every 4 bars"

    def standalone_code(self) -> str:
        return '''def phonk_kit(rolls: int = 6, n: int = N_LOOP) -> np.ndarray:
    """Triple-burst clap, 16th-note noise hats and a triplet hat roll on bar 4."""
    rng = np.random.default_rng(404)
    out = np.zeros((n, 2))
    hn = int(0.05 * SR)
    th = np.arange(hn) / SR
    hp = butter(2, [6200.0 / (SR * 0.5), 15500.0 / (SR * 0.5)], btype="band", output="sos")
    hat = sosfilt(hp, rng.standard_normal((hn, 2)), axis=0) * np.exp(-th / 0.014)[:, None] * 0.30
    cn = int(0.24 * SR)
    tc = np.arange(cn) / SR
    burst = sum(np.exp(-np.maximum(0.0, tc - d) / tau) * (tc >= d) for d, tau in ((0.0, 0.006), (0.011, 0.006), (0.022, 0.07)))
    bp = butter(2, [900.0 / (SR * 0.5), 7800.0 / (SR * 0.5)], btype="band", output="sos")
    clap = np.tanh(sosfilt(bp, rng.standard_normal((cn, 2)), axis=0) * burst[:, None] * 1.5) * 0.42

    def put(step: float, sig: np.ndarray, gain: float) -> None:
        p0 = int(round(step * STEP_SEC * SR))
        p1 = min(n, p0 + len(sig))
        if p1 > p0:
            out[p0:p1] += sig[:p1 - p0] * gain

    for st in range(N_BARS * 16):
        put(st, hat, 1.0 if st % 4 == 0 else (0.7 if st % 2 == 0 else 0.45))
        if st % 8 == 4:
            put(st, clap, 1.0)
    for k in range(rolls):
        put(N_BARS * 16 - 4 + k * 4.0 / rolls, hat, 0.6 + 0.08 * k)
    return out'''


# ---------------------------------------------------------------- cowbell

def _cowbell_note(sr: int, freq: float, dur: float, drive: float, vel: float, slide_to: float | None = None, body: float = 0.0) -> np.ndarray:
    n = max(64, int(dur * sr))
    t = np.arange(n) / sr
    f = np.full(n, freq)
    if slide_to is not None:
        s0 = n // 3
        f[s0:] = np.geomspace(freq, slide_to, n - s0)
    raw = polyblep_square(f, n, sr=sr, phase0=0.0) * 0.55 + polyblep_square(f * COWBELL_RATIO, n, sr=sr, phase0=0.27) * 0.45
    env = (1.0 - np.exp(-t / 0.0007)) * (0.62 * np.exp(-t / 0.028) + 0.38 * np.exp(-t / 0.26))
    # 808 cowbell'in karakteri: melodi notasıyla birlikte kayan bant geçiren filtre
    raw = butter_filter(raw, [max(240.0, freq * 0.80), min(4300.0, freq * 4.2)], "band", order=2, sr=sr)
    b, a = iirpeak(min(0.9, freq * COWBELL_RATIO / (sr * 0.5)), 2.0)
    raw = raw + 0.45 * lfilter(b, a, raw)
    sig = soft_clip(raw * env, drive=drive, sr=sr, oversample=4)
    if body > 0.0:
        # Kalın alt katman: bir oktav aşağıda üç detune testere, tanh ile kirletilmiş
        low = sum(polyblep_saw(f * 0.5 * 2.0 ** (c / 1200.0), n, sr=sr, phase0=ph) for c, ph in ((-14.0, 0.1), (0.0, 0.45), (14.0, 0.8))) / 3.0
        low = soft_clip(low * np.exp(-t / 0.30) * (1.0 - np.exp(-t / 0.002)), drive=drive * 1.25, sr=sr, oversample=4)
        # Hafif kirli "brass" tınısı: gövdenin 700 Hz bölgesi öne çıkar, çan arkaya geçer
        low = peaking_eq(butter_filter(low, 2600.0, "low", order=2, sr=sr), 700.0, 3.0, q=0.9, sr=sr)
        sig = sig * 0.50 + low * body
    sig = peaking_eq(sig, 2800.0, -3.0, q=0.9, sr=sr) * vel
    rel = min(n // 3, int(0.010 * sr))
    sig[-rel:] *= np.linspace(1.0, 0.0, rel)
    return sig


class CowbellLeadModule(RackModule):
    name = "cowbell_lead"
    role = "hook"
    default_label = "COWBELL"
    sidechain_duck = 0.6
    mix_gain = 1.0

    def render(self, ctx: RenderContext, params: Dict[str, Any], sec: SectionRenderContext, n_samples: int) -> ModuleOutput:
        sr = ctx.sr
        out, rv, dl = (np.zeros((n_samples, 2)) for _ in range(3))
        mask = np.zeros((sec.n_bars, 16), dtype=np.uint8)
        pat = str(params.get("pattern", "hook_riff"))
        events, pat_len = parse_pattern_tokens(str(ctx.patterns.get(pat) or "0 . 0 . 3 . 0 . 5 . 0 . 4 . 3 ."))
        pat_bars = max(1, pat_len // 16)
        drive = float(params.get("drive", 3.2)) * (1.0 if sec.is_drop else 0.7)
        body = float(params.get("body", 0.8))
        half_ev, half_len = parse_pattern_tokens(str(ctx.patterns.get("hook_half") or ctx.patterns.get(pat) or "0 . . . . . . ."))
        half_bars = max(1, half_len // 16)
        alt_ev, alt_len = parse_pattern_tokens(str(ctx.patterns.get(pat + "_b") or ctx.patterns.get(pat) or "0 . . . . . . ."))
        alt_bars = max(1, alt_len // 16)
        for b in range(sec.n_bars):
            octave_up = sec.kick_switch_after is not None and b >= sec.kick_switch_after
            is_half = _is_half(sec, b)
            # Drop'ların ikinci 8 barında melodi cevap verir (birebir tekrar olmasın)
            is_alt = sec.is_drop and not is_half and b % 16 >= 8
            cur, cur_bars = (half_ev, half_bars) if is_half else ((alt_ev, alt_bars) if is_alt else (events, pat_bars))
            for ev in cur:
                if ev.step_start // 16 != b % cur_bars:
                    continue
                st = ev.step_start % 16
                if _is_muted(ctx, sec, b, st, False):
                    continue
                f0 = ctx.lead_scale[max(0, ev.degree) % len(ctx.lead_scale)] * float(params.get("octave_mul", 2.0))
                f1 = None
                if ev.slide_to_deg is not None:
                    f1 = ctx.lead_scale[max(0, ev.slide_to_deg) % len(ctx.lead_scale)] * float(params.get("octave_mul", 2.0))
                dur = max(0.16, ev.dur_steps * ctx.step_dur * 1.15)
                p0 = int(round((b * 16 + st) * ctx.step_dur * sr))
                note = _cowbell_note(sr, f0, dur, drive, ev.velocity, f1, body)
                st_note = _pan(note, 0.12 if st % 4 < 2 else -0.12)
                # 11 ms Haas kopyası yalnız >450 Hz: genişlik verir, mono bası bozmaz
                hd = int(0.011 * sr)
                side = butter_filter(note, 450.0, "high", order=2, sr=sr) * 0.30
                st_note = np.vstack([st_note, np.zeros((hd, 2))])
                st_note[hd:, 0] += side
                st_note[hd:, 1] -= side
                if octave_up:
                    hi = _cowbell_note(sr, f0 * 2.0, dur * 0.8, drive, ev.velocity * 0.26, None if f1 is None else f1 * 2.0)
                    wide = np.zeros((max(len(hi) + int(0.009 * sr), len(st_note)), 2))
                    wide[:len(st_note)] += st_note
                    wide[:len(hi), 0] += hi * 0.9
                    wide[int(0.009 * sr):int(0.009 * sr) + len(hi), 1] += hi * 0.9
                    st_note = wide
                _add(out, p0, st_note)
                _add(rv, p0, st_note, 0.34 if sec.is_drop else 0.46)
                if ev.accent or b % 4 == 3:
                    _add(dl, p0, st_note, 0.22)
                mask[b, st] = 1
        if not sec.is_drop:
            # Intro/breakdown/build: melodi filtre arkasından yaklaşır, drop'ta tam açılır.
            blocks = np.linspace(0, n_samples, 17, dtype=int)
            fcs = np.geomspace(max(400.0, sec.cutoff_start), max(500.0, sec.cutoff_end), 16)
            src, out = out, np.zeros_like(out)
            xf = int(0.02 * sr)
            for i in range(16):
                a, z = blocks[i], blocks[i + 1]
                lo, hi = max(0, a - xf), min(n_samples, z + xf)
                seg = butter_filter(src[max(0, lo - 4096):hi], float(fcs[i]), "low", order=2, sr=sr)[lo - max(0, lo - 4096):]
                w = np.ones(hi - lo)
                if i > 0:
                    w[:a + xf - lo] = np.linspace(0.0, 1.0, a + xf - lo)
                if i < 15:
                    w[z - xf - lo:] = np.linspace(1.0, 0.0, hi - (z - xf))
                out[lo:hi] += seg * w[:, None]
        return ModuleOutput(audio=out, reverb_send=rv, delay_send=dl, step_mask=mask)

    def hud_expr(self, slot_name: str, params: Dict[str, Any], sec: SectionRenderContext) -> str:
        return f"{slot_name} = cowbell_lead(ratio={COWBELL_RATIO}, drive={float(params.get('drive', 3.2)):.1f}, body={float(params.get('body', 0.8)):.1f})"

    def dsp_note(self, params: Dict[str, Any]) -> str:
        return "COWBELL: squares at 1:1.504 -> band-pass -> tanh + detuned saw body"

    def standalone_code(self) -> str:
        return '''def cowbell_lead(ratio: float = 1.504, drive: float = 3.2, body: float = 0.8, n: int = N_LOOP) -> np.ndarray:
    """808-style cowbell melody: squares at 1:ratio, band-passed and driven, over a detuned saw body."""
    out = np.zeros(n)
    for bar in range(0, N_BARS * 16, HOOK_PAT_LEN):
        for st, deg, dur in HOOK_RIFF:
            p0 = int(round((bar + st) * STEP_SEC * SR))
            ln = min(n - p0, int(max(0.16, dur * STEP_SEC * 1.15) * SR))
            if ln < 64:
                continue
            t = np.arange(ln) / SR
            f = ROOT_HZ * 8.0 * (SCALE_RATIOS[deg % 7] * 2.0 ** (deg // 7))
            sq = np.sign(np.sin(2.0 * np.pi * f * t)) * 0.55 + np.sign(np.sin(2.0 * np.pi * f * ratio * t)) * 0.45
            sos = butter(2, [max(260.0, f * 0.85) / (SR * 0.5), min(5200.0, f * 5.0) / (SR * 0.5)], btype="band", output="sos")
            env = (1.0 - np.exp(-t / 0.0007)) * (0.62 * np.exp(-t / 0.028) + 0.38 * np.exp(-t / 0.26))
            low = sum(2.0 * ((f * 0.5 * d * t + p) % 1.0) - 1.0 for d, p in ((0.992, 0.1), (1.0, 0.45), (1.008, 0.8))) / 3.0
            lp = butter(2, 2100.0 / (SR * 0.5), btype="low", output="sos")
            low = sosfilt(lp, np.tanh(low * np.exp(-t / 0.30) * drive))
            out[p0:p0 + ln] += np.tanh(sosfilt(sos, sq) * env * drive) * 0.25 + low * body * 0.30
    return stereo(out)'''


# ---------------------------------------------------------------- koro

_VOWELS = {"oo": (320.0, 800.0, 2250.0), "ah": (650.0, 1080.0, 2650.0)}


class NightChoirModule(RackModule):
    name = "night_choir"
    role = "anthem"
    default_label = "CHOIR"
    sidechain_duck = 0.86
    mix_gain = 1.0

    def _pad(self, ctx: RenderContext, params: Dict[str, Any], sec: SectionRenderContext, n_samples: int) -> np.ndarray:
        sr = ctx.sr
        chords = ctx.patterns.get("anthem_chords") or [[0, 2, 4], [5, 7, 9], [3, 5, 7], [4, 6, 8]]
        out = np.zeros((n_samples, 2))
        voices = int(params.get("voices", 5))
        cents = np.linspace(-13.0, 13.0, voices)
        for b in range(sec.n_bars):
            p0 = int(round(b * ctx.bar_dur * sr))
            n = min(n_samples - p0, int(round(ctx.bar_dur * 1.08 * sr)))
            if n < 256:
                continue
            t = np.arange(n) / sr
            env = np.minimum(1.0, t / 0.09) * np.minimum(1.0, (n / sr - t) / (ctx.bar_dur * 0.08))
            for deg in chords[b % len(chords)]:
                f = ctx.lead_scale[int(deg) % len(ctx.lead_scale)]
                for vi, c in enumerate(cents):
                    vib = 1.0 + 0.0035 * np.sin(2.0 * np.pi * (4.7 + 0.17 * vi) * t + vi) * np.minimum(1.0, t / 0.5)
                    v = polyblep_saw(f * 2.0 ** (c / 1200.0) * vib, n, sr=sr, phase0=float(ctx.rng.uniform()))
                    _add(out, p0, _pan(v * env, 0.85 * (2.0 * vi / max(1, voices - 1) - 1.0) * (1 if int(deg) % 2 else -1)))
        return out / (voices * 1.6)

    def render(self, ctx: RenderContext, params: Dict[str, Any], sec: SectionRenderContext, n_samples: int) -> ModuleOutput:
        sr = ctx.sr
        raw = self._pad(ctx, params, sec, n_samples)
        morph = np.linspace(0.0, 1.0, n_samples)[:, None] if sec.is_break or sec.is_build else np.full((n_samples, 1), 0.7)
        out = raw * 0.05
        for vowel, w in (("oo", 1.0 - morph), ("ah", morph)):
            for fc, g in zip(_VOWELS[vowel], (1.0, 0.62, 0.30)):
                b, a = iirpeak(fc / (sr * 0.5), 6.5)
                out += lfilter(b, a, raw, axis=0) * g * w
        out = butter_filter(out, 170.0, "high", order=2, sr=sr)
        mask = np.zeros((sec.n_bars, 16), dtype=np.uint8)
        mask[:, 0] = 1
        for bar in range(sec.n_bars):
            for st in range(16):
                if _is_muted(ctx, sec, bar, st, False):
                    p0 = int(round((bar * 16 + st) * ctx.step_dur * sr))
                    out[p0:p0 + int(round(ctx.step_dur * sr)) + 1] = 0.0
        return ModuleOutput(audio=out, reverb_send=out * 0.5, step_mask=mask)

    def hud_expr(self, slot_name: str, params: Dict[str, Any], sec: SectionRenderContext) -> str:
        return f"{slot_name} = night_choir(voices={int(params.get('voices', 5))}, vowel='ah')"

    def dsp_note(self, params: Dict[str, Any]) -> str:
        return "CHOIR: detuned saws through 3 vocal-tract formants (oo -> ah), no recorded voice"

    def standalone_code(self) -> str:
        return '''def night_choir(voices: int = 5, vowel: str = "ah", n: int = N_LOOP) -> np.ndarray:
    """Detuned saw chords through three vocal-tract formant bands (no recorded voice)."""
    formants = (650.0, 1080.0, 2650.0) if vowel == "ah" else (320.0, 800.0, 2250.0)
    raw = np.zeros((n, 2))
    bn = int(round(BAR_SEC * SR))
    for b in range(N_BARS):
        p0 = b * bn
        ln = min(n - p0, bn)
        t = np.arange(ln) / SR
        env = np.minimum(1.0, t / 0.09) * np.minimum(1.0, (ln / SR - t) / 0.12)
        for deg in ANTHEM_CHORDS[b % len(ANTHEM_CHORDS)]:
            f = ROOT_HZ * 4.0 * SCALE_RATIOS[deg % 7] * 2.0 ** (deg // 7)
            for vi in range(voices):
                fv = f * 2.0 ** (((vi / max(1, voices - 1)) * 26.0 - 13.0) / 1200.0)
                raw[p0:p0 + ln, vi % 2] += (2.0 * ((fv * t + vi * 0.37) % 1.0) - 1.0) * env / voices
    out = np.zeros_like(raw)
    for fc, g in zip(formants, (1.0, 0.62, 0.30)):
        sos = butter(1, [fc * 0.92 / (SR * 0.5), fc * 1.08 / (SR * 0.5)], btype="band", output="sos")
        out += sosfilt(sos, raw, axis=0) * g
    return out * 0.55'''


class NightChoirBreakModule(NightChoirModule):
    """Aynı koronun breakdown rolü: mikserde bas bölgesi korunur, altına yumuşak sub pedal eklenir."""
    name = "choir_break"
    role = "break"
    default_label = "CHOIR PAD"

    def render(self, ctx: RenderContext, params: Dict[str, Any], sec: SectionRenderContext, n_samples: int) -> ModuleOutput:
        res = super().render(ctx, params, sec, n_samples)
        t = np.arange(n_samples) / ctx.sr
        f = ctx.root_f1 if ctx.root_f1 >= 38.0 else ctx.root_f1 * 2.0
        drone = (np.sin(2.0 * np.pi * f * t) * 0.7 + np.sin(4.0 * np.pi * f * t) * 0.25) * np.minimum(1.0, t / 1.5)
        drone *= np.minimum(1.0, np.maximum(0.0, n_samples / ctx.sr - t) / 0.4) * float(params.get("drone", 0.16))
        res.audio = res.audio + np.column_stack([drone, drone])
        return res

    def hud_expr(self, slot_name: str, params: Dict[str, Any], sec: SectionRenderContext) -> str:
        return f"{slot_name} = choir_break(voices={int(params.get('voices', 5))})"

    def standalone_code(self) -> str:
        return super().standalone_code() + '''


def choir_break(voices: int = 5, n: int = N_LOOP) -> np.ndarray:
    """Breakdown choir on 'oo' over a soft root drone."""
    t = np.arange(n) / SR
    return night_choir(voices=voices, vowel="oo", n=n) + stereo(np.sin(2.0 * np.pi * ROOT_HZ * t) * 0.16)'''


# ---------------------------------------------------------------- motor + turbo

def _engine_rev(sr: int, rpm: np.ndarray, throttle: np.ndarray, rng: np.random.Generator, cylinders: int = 6) -> np.ndarray:
    """4 zamanlı motor: ateşleme frekansı = rpm/60 * silindir/2; silindirler arası küçük farklar kabalık verir."""
    n = len(rpm)
    fire = rpm / 60.0 * cylinders / 2.0
    cyc = np.cumsum(fire) / sr
    cyl = (np.floor(cyc).astype(int)) % cylinders
    amp = 1.0 + rng.uniform(-0.22, 0.22, cylinders)[cyl]
    ph = cyc % 1.0
    pulse = np.exp(-ph * 5.5) * amp - 0.18
    half = np.sin(np.pi * cyc) * 0.35
    noise = butter_filter(rng.standard_normal(n), [300.0, 3800.0], "band", order=2, sr=sr) * np.exp(-ph * 7.0) * 0.5
    sig = pulse + half + noise
    # Egzoz borusu rezonansları
    body = sum(peaking_eq(butter_filter(sig, [f * 0.7, f * 1.4], "band", order=1, sr=sr), f, 5.0, q=2.0, sr=sr) * g
               for f, g in ((130.0, 0.8), (290.0, 0.7), (720.0, 0.55), (1650.0, 0.35)))
    return soft_clip(body * throttle, drive=2.4, sr=sr, oversample=2)


def _turbo(sr: int, boost: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = len(boost)
    f = 1800.0 + 5200.0 * boost
    whistle = np.sin(2.0 * np.pi * np.cumsum(f * (1.0 + 0.004 * np.sin(np.arange(n) / sr * 2.0 * np.pi * 23.0))) / sr)
    air = butter_filter(rng.standard_normal(n), [2500.0, 9000.0], "band", order=2, sr=sr) * 0.7
    return (whistle * 0.35 + air) * boost ** 1.8


def _blow_off(sr: int, rng: np.random.Generator) -> np.ndarray:
    n = int(0.55 * sr)
    t = np.arange(n) / sr
    flutter = 0.55 + 0.45 * np.sign(np.sin(2.0 * np.pi * np.cumsum(34.0 - 22.0 * t / t[-1]) / sr))
    flutter = butter_filter(flutter, 220.0, "low", order=1, sr=sr)
    c, s = rng.standard_normal(n), rng.standard_normal(n) * 0.5
    air = butter_filter(np.column_stack([c + s, c - s]), [1400.0, 8800.0], "band", order=2, sr=sr)
    return air * ((1.0 - np.exp(-t / 0.002)) * np.exp(-t / 0.16) * flutter)[:, None]


class TurboRevModule(RackModule):
    name = "turbo_rev"
    role = "fx"
    default_label = "ENGINE"
    sidechain_duck = 0.4
    mix_gain = 1.0

    def render(self, ctx: RenderContext, params: Dict[str, Any], sec: SectionRenderContext, n_samples: int) -> ModuleOutput:
        sr, rng = ctx.sr, ctx.rng
        out, rv = np.zeros((n_samples, 2)), np.zeros((n_samples, 2))
        if sec.is_build:
            gears = int(params.get("gears", 3))
            r_bars = min(sec.n_bars, sec.riser_last_bars or sec.n_bars)
            p0 = int(round((sec.n_bars - r_bars) * ctx.bar_dur * sr))
            p1 = n_samples - int(round(sec.vacuum_beats * ctx.beat_dur * sr))
            n = p1 - p0
            u = np.linspace(0.0, 1.0, n, endpoint=False)
            g = np.minimum(gears - 1, np.floor(u * gears).astype(int))
            x = u * gears - g
            rpm = (2600.0 + 500.0 * g) + (7400.0 - 2600.0 - 250.0 * g) * x ** 0.8
            shift = np.clip(x / 0.05, 0.0, 1.0) * np.clip((1.0 - x) / 0.035, 0.0, 1.0)
            swell = 0.30 + 0.70 * u
            eng = _engine_rev(sr, rpm, 0.35 + 0.65 * shift, rng) * swell * float(params.get("engine", 0.5))
            tur = _turbo(sr, np.clip(x * 0.55 + 0.45 * u, 0.0, 1.0) * shift, rng) * swell * float(params.get("turbo", 0.16))
            st = _pan(eng, 0.0) + np.column_stack([tur, np.roll(tur, int(0.007 * sr))])
            st[-int(0.01 * sr):] *= np.linspace(1.0, 0.0, int(0.01 * sr))[:, None]
            _add(out, p0, st)
            _add(rv, p0, st, 0.25)
            bov = _blow_off(sr, rng) * float(params.get("blow_off", 0.55))
            for gi in range(1, gears):
                _add(out, p0 + int(n * gi / gears), bov, 0.45)
            if sec.vacuum_beats > 0:
                _add(out, p1 + int(0.012 * sr), bov, 1.0)
        opening = ctx.is_short and sec.start_bar == 0
        if sec.is_drop or opening:
            t = np.arange(int(1.6 * sr)) / sr
            crash = _noise_hit(sr, 1.6, 1500.0, 14500.0, 0.42, rng, 0.5) * 0.34
            boom = np.tanh(np.sin(2.0 * np.pi * np.cumsum(ctx.root_f1 + 85.0 * np.exp(-t / 0.06)) / sr) * 1.6) * np.exp(-t / 0.26) * (1.0 - np.exp(-t / 0.003))
            hits = [0] + ([sec.kick_switch_after] if sec.kick_switch_after is not None else [])
            for bar in hits:
                p = int(round(bar * ctx.bar_dur * sr))
                _add(out, p, crash)
                _add(rv, p, crash, 0.8)
                _add(out, p, np.column_stack([boom, boom]), 0.8 if opening else 0.5)
        if opening:
            # Kısa videonun ilk karesi: darbeyle birlikte üç vuruşluk gaz
            n = int(3.0 * ctx.beat_dur * sr)
            x = np.linspace(0.0, 1.0, n)
            _add(out, 0, _pan(_engine_rev(sr, 3000.0 + 4600.0 * x ** 0.6, np.minimum(1.0, (1.0 - x) / 0.15), rng), 0.0), float(params.get("engine", 0.5)) * 0.8)
        if sec.is_drop:
            # Boost cut anları: kick ve bas sustuğunda iki kısa gaz + blow-off
            cuts = [b for b in (sec.fakeout_bar, sec.cutout_bar) if b is not None]
            cuts += [23] if sec.is_drop2 and sec.n_bars >= 32 else []
            for ci, bar in enumerate(cuts):
                self._boost_cut(ctx, params, out, bar, (ci + 1) if sec.is_drop2 else 0)
        intro = not (sec.is_drop or sec.is_build or sec.is_break or sec.is_outro)
        if intro and not ctx.is_short:
            st = self._ignition(ctx, n_samples) * float(params.get("engine", 0.5)) * 0.8
            _add(out, 0, st)
            _add(rv, 0, st, 0.35)
        if sec.is_break:
            pass_n = min(n_samples, int(3.2 * sr))
            t = np.arange(pass_n) / sr - 0.9
            # Yanından geçen araba: Doppler kayması + soldan sağa geçiş
            dopp = 1.0 - 0.16 * np.tanh(t * 2.4)
            car = _engine_rev(sr, 5200.0 * dopp, np.full(pass_n, 0.9), rng) * np.exp(-(t / 0.85) ** 2) * float(params.get("pass_by", 0.5))
            pos = np.tanh(t * 1.8)
            st = np.column_stack([car * np.sqrt(0.5 * (1.0 - 0.9 * pos)), car * np.sqrt(0.5 * (1.0 + 0.9 * pos))])
            _add(out, 0, st)
            _add(rv, 0, st, 0.6)
        return ModuleOutput(audio=out, reverb_send=rv)

    @staticmethod
    def _boost_cut(ctx: RenderContext, params: Dict[str, Any], out: np.ndarray, bar: int, kind: int) -> None:
        """Kick ve basın sustuğu bar: 0 = iki gaz, 1 = devir kesici, 2 = vites küçültme; hepsi blow-off ile biter."""
        sr, rng, beat = ctx.sr, ctx.rng, ctx.beat_dur
        gain = float(params.get("engine", 0.5)) * 0.9
        p0 = int(round(bar * ctx.bar_dur * sr))
        if kind == 1:
            n = int(2.0 * beat * sr)
            u = np.linspace(0.0, 1.0, n)
            gate = (np.sin(2.0 * np.pi * u * 8.0) > -0.2).astype(float)
            gate = butter_filter(gate, 180.0, "low", order=1, sr=sr) * np.minimum(1.0, (1.0 - u) / 0.02)
            _add(out, p0, _pan(_engine_rev(sr, 7000.0 + 350.0 * gate, gate, rng), 0.0), gain)
        else:
            for k in range(2 if kind == 0 else 3):
                n = int((0.75 if kind == 0 else 0.62) * beat * sr)
                x = np.linspace(0.0, 1.0, n)
                if kind == 0:
                    rpm = 2800.0 + (3600.0 + 900.0 * k) * np.sin(np.pi * x ** 0.7)
                else:
                    rpm = (6800.0 - 1300.0 * k) * (1.0 - 0.35 * x)
                blip = _engine_rev(sr, rpm, np.sin(np.pi * x) ** 0.5, rng)
                step = 1.0 if kind == 0 else 2.0 / 3.0
                _add(out, p0 + int(k * step * beat * sr), _pan(blip, -0.25 + 0.25 * k), gain)
        _add(out, p0 + int(2.0 * beat * sr), _blow_off(sr, rng), float(params.get("blow_off", 0.55)))

    @staticmethod
    def _ignition(ctx: RenderContext, n: int) -> np.ndarray:
        """Giriş: marş, rölanti ve sonlara doğru iki gaz."""
        sr, rng = ctx.sr, ctx.rng
        t = np.arange(n) / sr
        end = n / sr
        rpm = 950.0 + 40.0 * np.sin(2.0 * np.pi * 0.7 * t)
        for at, peak, w in ((0.75, 2600.0, 0.35), (end * 0.55, 3400.0, 0.45), (end * 0.80, 5200.0, 0.60)):
            rpm = rpm + peak * np.exp(-((t - at) / w) ** 2)
        thr = 0.30 + 0.70 * np.clip((rpm - 950.0) / 4000.0, 0.0, 1.0)
        thr *= np.clip((t - 0.55) / 0.12, 0.0, 1.0) * np.clip((end - t) / 0.25, 0.0, 1.0)
        eng = _engine_rev(sr, rpm, thr, rng)
        crank = _engine_rev(sr, np.full(n, 330.0), np.clip(t / 0.03, 0.0, 1.0) * np.clip((0.62 - t) / 0.05, 0.0, 1.0), rng, cylinders=4)
        return _pan(eng + crank * 0.8, 0.0)

    def hud_expr(self, slot_name: str, params: Dict[str, Any], sec: SectionRenderContext) -> str:
        return f"{slot_name} = turbo_rev(gears={int(params.get('gears', 3))}, cylinders=6)"

    def dsp_note(self, params: Dict[str, Any]) -> str:
        return "ENGINE: firing pulses at rpm/60*cyl/2 through exhaust resonances + turbo whistle"

    def standalone_code(self) -> str:
        return '''def turbo_rev(gears: int = 3, cylinders: int = 6, n: int = N_LOOP) -> np.ndarray:
    """Four-stroke engine sweep: firing rate = rpm / 60 * cylinders / 2, with gear shifts."""
    u = np.linspace(0.0, 1.0, n, endpoint=False)
    g = np.minimum(gears - 1, np.floor(u * gears))
    x = u * gears - g
    rpm = (2600.0 + 500.0 * g) + (4800.0 - 250.0 * g) * x ** 0.8
    cyc = np.cumsum(rpm / 60.0 * cylinders / 2.0) / SR
    pulse = np.exp(-(cyc % 1.0) * 5.5) - 0.18 + 0.35 * np.sin(np.pi * cyc)
    shift = np.clip(x / 0.05, 0.0, 1.0) * np.clip((1.0 - x) / 0.035, 0.0, 1.0)
    sos = butter(2, [110.0 / (SR * 0.5), 2400.0 / (SR * 0.5)], btype="band", output="sos")
    return stereo(np.tanh(sosfilt(sos, pulse) * 2.4) * (0.35 + 0.65 * shift) * (0.3 + 0.7 * u) * 0.22)'''


for _mod in (PhonkKickModule(), Slide808Module(), PhonkKitModule(), CowbellLeadModule(), NightChoirModule(), NightChoirBreakModule(), TurboRevModule()):
    register_module(_mod)
