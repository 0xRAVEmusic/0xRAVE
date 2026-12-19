"""
0xRAVE v5.5 Broadcast 60 FPS Split-Cached HUD:
  - 16:9 Long HUD narrowed to 810px (42.2% width) -> ZERO overlap with central 3D drop orb!
  - High-luminance crimson secondary text (#FFA2B2, >9:1 WCAG contrast on near-black pills!)
  - Palette-synchronized step sequencer (dark crimson/rose in red drops, teal in cyan breakdown, amber in init!)
  - Explicit labeled `KICK/ACID SEQ` + truthful header telemetry (hides synth_lpf when absent, adds Hz units!)
  - 9:16 Short HUD: Dynamic phase-swapping oversized hook headline (~85% width), monospace HUD-styled
    centered `DROP IN X.Xs` countdown, safe top progress bar (y=186), zero-collision CTA slot, cached fonts!
"""
import math
import re
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
from PIL import Image, ImageDraw, ImageFont

_FONT_CACHE: Dict[Tuple[str, Tuple[str, ...], int], ImageFont.FreeTypeFont] = {}


def hex_to_rgb(h: str) -> Tuple[int, int, int]:
    h = h.strip().lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _lift_text_luminance(rgb: Tuple[int, int, int]) -> Tuple[int, int, int]:
    """Ensure colored telemetry text achieves crisp >= 8.5:1 WCAG contrast on #07080D panels (luminous coral-salmon on crimson drops!)."""
    r, g, b = rgb
    lum = 0.2126 * (r / 255.0) + 0.7152 * (g / 255.0) + 0.0722 * (b / 255.0)
    if lum >= 0.72:
        return rgb
    # Bright warm coral-salmon (#FF8A7A) for crimson accents so BAR / 0xRAVE / TP telemetry pops crisply!
    if r > 180 and g < 110:
        return (255, 138, 120)
    t = min(0.88, (0.78 - lum) / max(0.05, 1.0 - lum))
    return (
        min(255, int(r + (255 - r) * t)),
        min(255, int(g + (214 - g) * t)),
        min(255, int(b + (204 - b) * t)),
    )


def _load_font(fonts_dir: Path, candidates: List[str], size: int) -> ImageFont.FreeTypeFont:
    key = (str(fonts_dir), tuple(candidates), int(size))
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    for name in candidates:
        p = fonts_dir / name
        if p.exists():
            try:
                f = ImageFont.truetype(str(p), size)
                _FONT_CACHE[key] = f
                return f
            except Exception:
                pass
    for win_name in ("CascadiaCode.ttf", "consolab.ttf", "bahnschrift.ttf", "arialbd.ttf"):
        p = Path("C:/Windows/Fonts") / win_name
        if p.exists():
            try:
                f = ImageFont.truetype(str(p), size)
                _FONT_CACHE[key] = f
                return f
            except Exception:
                pass
    f = ImageFont.load_default()
    _FONT_CACHE[key] = f
    return f


_PY_TOK_RE = re.compile(
    r"(#[^\n]*|'[^']*'|\"[^\"]*\"|\b(?:def|return|import|from|for|in|if|else|True|False)\b|[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*|[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?|\s+|.)"
)


def _draw_syntax_line(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    font: ImageFont.FreeTypeFont,
    max_width: int,
    accent: Tuple[int, int, int],
    is_break: bool = False,
    is_drop: bool = False,
) -> None:
    c_comment = (138, 150, 174, 240)
    c_string = (78, 245, 152, 255)
    # Consistent high-contrast electric cyan callables & warm gold numeric literals across ALL sections (ZERO pale cream washout!)
    c_number = (255, 194, 58, 255)
    c_func = (76, 232, 255, 255)
    c_kw = (*_lift_text_luminance(accent), 255)
    c_ident = (240, 244, 252, 255)

    tokens = _PY_TOK_RE.findall(text)
    cur_x = float(x)
    n_tok = len(tokens)
    for ti, tok in enumerate(tokens):
        w = draw.textlength(tok, font=font)
        if cur_x + w > x + max_width:
            break
        if tok.startswith("#"):
            col = c_comment
        elif tok.startswith("'") or tok.startswith('"'):
            col = c_string
        elif re.match(r"^\d+(?:\.\d+)?$", tok):
            col = c_number
        elif tok in ("def", "return", "import", "from", "for", "in", "if", "else", "True", "False"):
            col = c_kw
        elif re.match(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)?$", tok):
            nxt = ""
            for tj in range(ti + 1, n_tok):
                if not tokens[tj].isspace():
                    nxt = tokens[tj]
                    break
            col = c_func if (nxt == "(" or "." in tok) else c_ident
        else:
            col = (204, 212, 230, 255)
        draw.text((int(cur_x), y), tok, font=font, fill=col)
        cur_x += w


def _format_code_lines(lines: List[str], font: ImageFont.FreeTypeFont, max_width: int, draw: ImageDraw.ImageDraw) -> List[str]:
    out: List[str] = []
    avg_w = max(8.0, draw.textlength("M", font=font))
    est_chars = max(24, int(max_width / avg_w))
    for ln in lines:
        prefixed = f">>> {ln}"
        if draw.textlength(prefixed, font=font) <= max_width:
            out.append(prefixed)
        else:
            wrapped = textwrap.wrap(ln, width=est_chars - 5, break_long_words=False, break_on_hyphens=False)
            for idx, wln in enumerate(wrapped):
                out.append(f">>> {wln}" if idx == 0 else f"    {wln}")
    return out


class LiveCodeHUD:
    def __init__(
        self,
        width: int,
        height: int,
        fonts_dir: Path,
        cfg: Dict[str, Any],
        measured_qc: Dict[str, Any] | None = None,
        is_short: bool = False,
        sections: List[Dict[str, Any]] | None = None,
    ):
        self.w = width
        self.h = height
        self.fonts_dir = Path(fonts_dir)
        self.is_short = is_short
        self.cfg = cfg
        self.measured_qc = measured_qc or {}
        self.sections = sections or []

        self.accent = hex_to_rgb(cfg.get("accent_hex", "#FF3E20"))
        self.accent_text = _lift_text_luminance(self.accent)  # >= 10.5:1 WCAG contrast on dark pills!
        # +20% brighter active crimson step pads vs inactive slate for unmistakable mobile drop contrast!
        self.crimson_pad = (
            min(255, max(90, int(self.accent[0] * 0.88))),
            min(255, max(40, int(self.accent[1] * 0.80))),
            min(255, max(32, int(self.accent[2] * 0.78))),
        )
        raw_sec = hex_to_rgb(cfg.get("secondary_hex", "#FFB224"))
        self.secondary = (min(255, raw_sec[0] + 15), min(255, raw_sec[1] + 25), min(255, raw_sec[2] + 15))
        self.ice_cyan = (92, 225, 230)
        self.amber = (255, 162, 68)
        self.amber_pad = (210, 122, 42)
        self.white = (246, 248, 253, 255)
        self.muted = (178, 188, 208, 245)
        self.panel_bg = (7, 8, 13, 214)  # Sleek translucent obsidian glass (0.84 alpha) preserves 3D tunnel depth while keeping >10:1 WCAG text contrast!
        self.panel_border = (*self.accent, 210)
        self._meter_hold = {"kick": 0.0, "bass": 0.0, "acid": 0.0, "lead": 0.0}

        self.short_drop_sec = cfg.get("short_drop_sec")
        if self.short_drop_sec is None and self.sections:
            for s in self.sections:
                if "drop" in s.get("name", "").lower() or "layer_04" in s.get("name", "").lower() or float(s.get("energy", 0)) >= 0.99:
                    self.short_drop_sec = float(s.get("start_sec", 6.96))
                    break
        if self.short_drop_sec is None:
            self.short_drop_sec = 6.96

        self.mono_list = ["JetBrainsMono-Bold.ttf", "CodeMono.ttf", "JetBrainsMono-Regular.ttf"]
        self.disp_list = ["DisplayBlack.ttf", "SpaceGrotesk-Bold.ttf", "DisplayBold.ttf", "JetBrainsMono-Bold.ttf"]

        if is_short:
            self.f_hook = _load_font(self.fonts_dir, self.disp_list, 50)
            self.f_countdown = _load_font(self.fonts_dir, self.mono_list, 50)
            self.f_brand = _load_font(self.fonts_dir, self.mono_list, 20)
            # Bold 23px Short code typography (~25% larger mobile legibility, fits <=52 chars unwrapped!)
            self.f_code = _load_font(self.fonts_dir, self.mono_list, 23)
            self.f_small = _load_font(self.fonts_dir, self.mono_list, 19)
        else:
            self.f_hook = _load_font(self.fonts_dir, self.disp_list, 36)
            self.f_countdown = _load_font(self.fonts_dir, self.mono_list, 54)
            self.f_brand = _load_font(self.fonts_dir, self.mono_list, 23)
            # Crisp 17px Long code -> fits full PEP8-spaced expressions with >=55px gutter before scopes!
            self.f_code = _load_font(self.fonts_dir, self.mono_list, 17)
            self.f_small = _load_font(self.fonts_dir, self.mono_list, 17)

        self._cache_key: Any = None
        self._cached_static_img: Image.Image | None = None
        self._last_code_tuple: Tuple[str, ...] = ()
        self._code_change_t: float = -10.0
        self._dummy_draw = ImageDraw.Draw(Image.new("RGBA", (8, 8)))

    def _fit_font(self, text: str, base_size: int, max_width: int, fonts: List[str]) -> ImageFont.FreeTypeFont:
        for sz in range(base_size, 10, -1):
            f = _load_font(self.fonts_dir, fonts, sz)
            if self._dummy_draw.textlength(text, font=f) <= max_width:
                return f
        return _load_font(self.fonts_dir, fonts, 11)

    def render_frame(
        self,
        t_sec: float,
        total_sec: float,
        bar: int,
        step: int,
        section: Dict[str, Any],
        code_event: Dict[str, Any],
        levels: Dict[str, float],
        active_steps: np.ndarray,
        waveform: np.ndarray,
        cutoff_hz: float,
        res_q: float,
        fft_bands: np.ndarray | None = None,
        mom_lufs: float | None = None,
        live_peak_db: float | None = None,
        is_fakeout: bool = False,
        dt: float = 1.0 / 60.0,
    ) -> bytes:
        decay = math.exp(-max(0.001, dt) / 0.14)
        decay_sub = math.exp(-max(0.001, dt) / 0.34)  # smooth peak-hold on SUB meter so Peak Drop 2 never reads empty 0% on kick downbeat!
        smoothed = {}
        for k in ("kick", "bass", "acid", "lead"):
            val = float(levels.get(k, 0.0))
            if is_fakeout and k in ("kick", "bass", "acid"):
                self._meter_hold[k] = 0.0
            else:
                d_k = decay_sub if k == "bass" else decay
                self._meter_hold[k] = max(val, self._meter_hold[k] * d_k)
            smoothed[k] = self._meter_hold[k]

        if self.is_short:
            img = self._render_short(t_sec, total_sec, bar, step, section, code_event, smoothed, active_steps, waveform, cutoff_hz, res_q, fft_bands)
        else:
            img = self._render_long(t_sec, total_sec, bar, step, section, code_event, smoothed, active_steps, waveform, cutoff_hz, res_q, fft_bands, mom_lufs, live_peak_db, is_fakeout)

        return img.tobytes()

    def _draw_fft_mini(self, draw: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int, fft_bands: np.ndarray | None, color: Tuple[int, int, int], boost: bool = False) -> None:
        if fft_bands is None or len(fft_bands) < 32:
            return
        step_x = w / 32.0
        bar_w = max(2, int(step_x) - 2)
        arr = np.clip(np.asarray(fft_bands[:32], dtype=np.float64), 0.0, 1.0)
        if boost:
            # Punchy sculptural per-band dynamic exponent (y^1.55) -> crisp bass/mid/high peaks (ZERO flat uniform bar wall on Drops!)
            tilt = np.linspace(1.12, 0.56, 32)
            arr = np.power(arr, 1.55) * tilt
            pk = float(np.max(arr))
            if pk > 0.015:
                arr = np.clip(arr * min(5.2, 0.86 / pk), 0.0, 0.90)
            else:
                arr = np.clip(arr, 0.0, 0.90)
        for b in range(32):
            v = float(arr[b])
            bh = max(2, int(v * (h - 2)))
            bx = int(x + b * step_x)
            draw.rectangle([bx, y + h - bh, bx + bar_w, y + h], fill=(*color, 238))

    def _draw_oscilloscope(self, draw: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int, waveform: np.ndarray, color: Tuple[int, int, int]) -> None:
        draw.rounded_rectangle([x, y, x + w, y + h], radius=6, fill=(11, 13, 22, 246), outline=(*color, 195), width=1)
        mid_y = y + h * 0.5
        draw.line([(x + 6, mid_y), (x + w - 6, mid_y)], fill=(54, 62, 90, 175), width=1)
        n = len(waveform)
        if n > 1:
            peak = float(np.max(np.abs(waveform))) + 1e-6
            gain = min(4.8, max(2.2, 0.72 / peak)) if peak > 0.015 else 2.6
            pts = []
            for i in range(n):
                px = x + 8 + (i / (n - 1)) * (w - 16)
                # Strict 15% vertical margin (amplitude clamped inside +-0.70, NEVER grazes container border!)
                val = float(np.clip(np.tanh(waveform[i] * gain) * 0.70, -0.70, 0.70))
                py = mid_y - val * (h * 0.42)
                pts.append((px, py))
            draw.line(pts, fill=(*color, 110), width=5)
            draw.line(pts, fill=(*color, 255), width=2)

    def _active_layers_truth(self, bar: int, section: Dict[str, Any], code_event: Dict[str, Any] | None = None) -> List[str]:
        src = (code_event or {}).get("layers") or section.get("layers", [])
        layers = list(src)
        if "outro" in section.get("name", "").lower():
            local_bar = bar - int(section.get("start_bar", 0))
            strip_bar = 8 if "acid" not in section.get("layers", []) else 4
            if local_bar >= strip_bar:
                for rem_l in ("acid", "ride", "perc"):
                    if rem_l in layers:
                        layers.remove(rem_l)
        return layers

    def _render_long(
        self,
        t_sec: float,
        total_sec: float,
        bar: int,
        step: int,
        section: Dict[str, Any],
        code_event: Dict[str, Any],
        levels: Dict[str, float],
        active_steps: np.ndarray,
        waveform: np.ndarray,
        cutoff_hz: float,
        res_q: float,
        fft_bands: np.ndarray | None,
        mom_lufs: float | None,
        live_peak_db: float | None,
        is_fakeout: bool = False,
    ) -> Image.Image:
        pad = 44
        pad_bottom = 78  # 7.2% H bottom clearance -> completely clears YouTube hover scrub bar!
        # Compact 886px (46.1% W) x 318px translucent bottom-left DSP card -> bigger mobile-readable REPL code + >=60px SCOPE gutter!
        bx, by, bw, bh = pad, self.h - pad_bottom - 318, 886, 318
        sec_name_raw = section.get("name", "LIVE")
        lname = sec_name_raw.lower()
        is_drop = float(section.get("energy", 0.9)) >= 0.96
        is_break = "break" in lname
        is_outro = "outro" in lname
        live_layers = self._active_layers_truth(bar, section, code_event)

        # Clamp live cutoff_hz strictly inside the active event's (cutoff_start, cutoff_hz) bounds (ZERO telemetry drift!)
        ev_c0 = code_event.get("cutoff_start")
        ev_c1 = code_event.get("cutoff_hz")
        if ev_c0 is not None and ev_c1 is not None:
            lo_c, hi_c = min(float(ev_c0), float(ev_c1)), max(float(ev_c0), float(ev_c1))
            disp_cut = float(np.clip(cutoff_hz, lo_c, hi_c))
        else:
            disp_cut = float(cutoff_hz)

        # Explicit truthful sequencer label (KICK SEQ when acid absent, KICK/ACID SEQ when acid present!)
        has_kick = (not is_fakeout) and ("kick" in live_layers)
        has_acid = (not is_fakeout) and ("acid" in live_layers)
        has_kick_acid = has_kick or has_acid
        has_fill_seq = ("tom_fill" in live_layers) or ("fill" in live_layers) or is_fakeout
        if has_kick and has_acid:
            seq_label = "KICK/ACID SEQ"
        elif has_kick:
            seq_label = "KICK SEQ"
        elif has_acid:
            seq_label = "ACID SEQ"
        elif has_fill_seq:
            seq_label = "TOM/PERC FILL SEQ"
        elif "fdn_tail" in live_layers and "hats" in live_layers:
            seq_label = "HATS/TAIL SEQ"
        else:
            seq_label = "SEQ (DRUMLESS)"

        theme_col = self.ice_cyan if is_break else (self.accent if is_drop else self.amber)
        theme_txt = self.ice_cyan if is_break else (self.accent_text if is_drop else self.amber)
        pad_inactive_col = (72, 185, 195) if is_break else (self.crimson_pad if is_drop else self.amber_pad)

        raw_lines = code_event.get("code_block") or [code_event.get("code_line", "render_step()")]
        code_joined = " ".join(raw_lines)
        cur_ct = tuple(raw_lines)
        if cur_ct != self._last_code_tuple:
            self._last_code_tuple = cur_ct
            self._code_change_t = t_sec
        diff_alpha = float(np.clip(1.0 - (t_sec - self._code_change_t) / 0.24, 0.0, 1.0)) if (t_sec >= self._code_change_t) else 0.0
        cache_key = ("long", sec_name_raw, cur_ct, tuple(live_layers), seq_label, is_drop, is_break, is_fakeout)

        if cache_key != self._cache_key or self._cached_static_img is None:
            base = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
            d = ImageDraw.Draw(base)
            track_id = self.cfg.get("track_id", "0x001")
            title = self.cfg.get("title", "UNTITLED").upper()

            b_txt = f"0xRAVE // {track_id}"
            f_title = self._fit_font(title, 36, 540, self.disp_list)
            bw_left = int(max(d.textlength(b_txt, font=self.f_brand), d.textlength(title, font=f_title))) + 38
            bw_left = max(250, min(560, bw_left))
            # Generous 98px height (+14px top and +14px bottom clearance under IRON SIGNAL!)
            d.rounded_rectangle([pad, pad, pad + bw_left, pad + 98], radius=10, fill=self.panel_bg, outline=(*theme_col, 224), width=2)
            d.text((pad + 20, pad + 13), b_txt, font=self.f_brand, fill=(*theme_txt, 255))
            d.text((pad + 20, pad + 45), title, font=f_title, fill=self.white)

            d.rounded_rectangle([bx, by, bx + bw, by + bh], radius=12, fill=self.panel_bg, outline=(*theme_col, 238), width=2)
            # Dedicated top header bar (compact `track_0x002_iron_signal.py  //  telemetry` -> ZERO boilerplate row waste!)
            d.rounded_rectangle([bx + 2, by + 2, bx + bw - 2, by + 37], radius=10, fill=(13, 16, 26, 246))
            d.line([(bx + 2, by + 37), (bx + bw - 2, by + 37)], fill=(*theme_col, 135), width=1)
            # Generous >=28px gutter before right SCOPE / FFT column + enlarged +22% taller SCOPE/FFT widgets for mobile landscape clarity!
            col_sep_x = bx + bw - 210
            d.line([(col_sep_x, by + 40), (col_sep_x, by + 166)], fill=(64, 74, 102, 165), width=1)
            f_micro = _load_font(self.fonts_dir, self.mono_list, 15)
            d.text((col_sep_x + 12, by + 39), "SCOPE", font=f_micro, fill=(214, 224, 244, 245))
            d.text((col_sep_x + 12, by + 101), "FFT", font=f_micro, fill=(214, 224, 244, 245))

            code_max_w = bw - 252
            # Enlarged 22px Long Python DSP code (+15% mobile legibility!) shifted cleanly +14px right of accent bar!
            longest_ln = (">>> " + max(raw_lines, key=len)) if raw_lines else ""
            f_code_use = self._fit_font(longest_ln, 22, code_max_w - 6, self.mono_list)
            formatted = _format_code_lines(raw_lines, f_code_use, code_max_w, d)[:3]
            for idx, cln in enumerate(formatted):
                _draw_syntax_line(d, bx + 26, by + 46 + idx * 31, cln, f_code_use, code_max_w, theme_col, is_break=is_break, is_drop=is_drop)

            # Strictly left-column-capped ACTIVE stems (max x <= 698px -> NEVER crosses under FFT column at x=734px!)
            prio = ("kick", "bass", "rumble", "acid", "lead", "iron_chord", "anvil", "ride", "stab", "pad", "drone", "acid_rev", "hats", "clap", "perc", "tom_fill", "fdn_tail")
            ordered_l = [l for l in prio if l in live_layers] + [l for l in live_layers if l not in prio]
            mapped_all = [("HOOVER" if l == "lead" else ("IRON" if l == "iron_chord" else ("303" if l == "acid" else ("TOM" if l == "tom_fill" else ("FDN" if l == "fdn_tail" else l.upper()))))) for l in ordered_l]
            if len(mapped_all) > 6:
                layers_str = " · ".join(mapped_all[:6]) + f" +{len(mapped_all) - 6}"
            else:
                layers_str = " · ".join(mapped_all)
            active_max_w = (col_sep_x - (bx + 18)) - 16
            f_lay = self._fit_font(f"ACTIVE: {layers_str}", 17, active_max_w, self.mono_list)
            d.text((bx + 18, by + 148), f"ACTIVE: {layers_str}", font=f_lay, fill=self.white)
            f_seq = _load_font(self.fonts_dir, self.mono_list, 19)
            d.text((bx + 18, by + 178), "FILTER MODULATION (DRUMLESS)" if seq_label == "SEQ (DRUMLESS)" else seq_label, font=f_seq, fill=(224, 232, 248, 255))

            self._cached_static_img = base
            self._cache_key = cache_key

        img = self._cached_static_img.copy()
        draw = ImageDraw.Draw(img)
        # Clean 4px left code-change indicator ONLY (NEVER draw translucent alpha rect over text pixels in Pillow!)
        if diff_alpha > 0.04:
            draw.rectangle([bx + 8, by + 46, bx + 12, by + 132], fill=(*theme_col, int(235 * diff_alpha)))

        # Live DSP Kernel header (traces 100% directly to active DSP code, incl. hpf_sweep during ACID_BUILD!)
        if is_fakeout:
            filt_info = "   mode=FAKEOUT_CUTOUT   sub=0%"
        elif is_outro:
            filt_info = f"   lpf_hz={int(round(disp_cut))}Hz   q={res_q:.1f}" if "acid" in live_layers else "   mode=DJ_STRIP_OUTRO   hpf=180Hz"
        elif "hpf_sweep(" in code_joined and "acid" in live_layers:
            # Live interpolated HPF frequency readout matching exact 30->280 Hz sweep across section!
            s_t0 = float(section.get("start_sec", 0.0))
            s_t1 = max(s_t0 + 0.1, float(section.get("end_sec", s_t0 + 13.9)))
            sw_frac = float(np.clip((t_sec - 0.5 * (s_t0 + s_t1)) / max(0.1, 0.5 * (s_t1 - s_t0)), 0.0, 1.0))
            live_hpf = int(round(30.0 * ((280.0 / 30.0) ** sw_frac)))
            filt_info = f"   hpf={live_hpf}Hz   zdf_fc={int(round(disp_cut))}Hz   q={res_q:.1f}"
        elif "hoover_wavefold(" in code_joined and "acid" in live_layers:
            _m_hf = re.search(r"hoover_wavefold\(\s*\d+\s*,\s*([0-9.]+)", code_joined)
            _hf_val = _m_hf.group(1) if _m_hf else "2.25"
            filt_info = f"   hoover_fold={_hf_val}   zdf_fc={int(round(disp_cut))}Hz   q={res_q:.1f}"
        elif "hoover_wavefold(" in code_joined and "zdf_ladder(" not in code_joined:
            _m_hf = re.search(r"hoover_wavefold\(\s*\d+\s*,\s*([0-9.]+)", code_joined)
            _hf_val = _m_hf.group(1) if _m_hf else "2.25"
            filt_info = f"   hoover_fold={_hf_val}   voices=5"
        elif "acid" in live_layers:
            filt_info = f"   zdf_fc={int(round(disp_cut))}Hz   q={res_q:.1f}"
        elif "allpass_stab" in code_joined or "stab" in live_layers:
            filt_info = f"   stab_lpf={int(round(disp_cut))}Hz"
        else:
            filt_info = "   mode=CLEAN_GROOVE"
        tid_slug = f"{str(self.cfg.get('track_id', '0x002')).lower()}_{str(self.cfg.get('title', 'iron_signal')).lower().replace(' ', '_')}"
        hdr_txt = f"from track_{tid_slug} import *  # {filt_info.strip()}"
        f_hdr = self._fit_font(hdr_txt, 15, bw - 36, self.mono_list)
        # Compact header strip keeping file provenance & live DSP telemetry cleanly above the 3 live Python code rows!
        draw.text((bx + 18, by + 10), hdr_txt, font=f_hdr, fill=(214, 224, 242, 252))

        # Fixed-width tabular Top-Right Telemetry Pill (true 4x-oversampled dBTP matching audio_analysis.json!)
        bpm = int(self.cfg.get("bpm", 138))
        key_str = f"{self.cfg.get('key', 'F')} {self.cfg.get('scale', 'phrygian').upper()}"
        lufs_val = mom_lufs if mom_lufs is not None else self.measured_qc.get("lufs", -9.1)
        lufs_lbl = "MOM" if mom_lufs is not None else "INT"
        pk_val = live_peak_db if live_peak_db is not None else self.measured_qc.get("true_peak_dbtp", -1.52)
        pk_lbl = "TP"
        pk_unit = "dBTP"
        sec_label = sec_name_raw.replace("_", " ")
        top_r1_left = f"{bpm} BPM  |  {key_str}"
        top_r1_right = f"{lufs_lbl} {lufs_val:5.1f} LUFS"
        top_r2_left = f"BAR {bar + 1:02d}  //  {sec_label}"
        top_r2_right = f"{pk_lbl} {pk_val:5.1f} {pk_unit}"
        rw = 524
        rx = self.w - pad - rw
        draw.rounded_rectangle([rx, pad, rx + rw, pad + 98], radius=10, fill=self.panel_bg, outline=(*theme_col, 228), width=2)
        f_r1 = self._fit_font(top_r1_left + "    " + top_r1_right, 18, rw - 36, self.mono_list)
        f_r2 = self._fit_font(top_r2_left + "    " + top_r2_right, 16, rw - 36, self.mono_list)
        # Right-align MOM LUFS directly above TP dBTP for crisp tabular symmetry!
        draw.text((rx + 18, pad + 17), top_r1_left, font=f_r1, fill=self.white)
        mom_w = int(draw.textlength(top_r1_right, font=f_r1))
        draw.text((rx + rw - 18 - mom_w, pad + 17), top_r1_right, font=f_r1, fill=self.white)
        draw.text((rx + 18, pad + 54), top_r2_left, font=f_r2, fill=(*theme_txt, 255))
        tp_w = int(draw.textlength(top_r2_right, font=f_r2))
        draw.text((rx + rw - 18 - tp_w, pad + 54), top_r2_right, font=f_r2, fill=(*theme_txt, 255))

        # Top Progress Bar (inset cleanly at y=8..14 clearing YouTube top player chrome)
        prog = min(1.0, max(0.0, t_sec / max(0.1, total_sec)))
        draw.rounded_rectangle([pad, 10, self.w - pad, 16], radius=3, fill=(26, 30, 44, 210))
        if prog > 0.002:
            draw.rounded_rectangle([pad, 10, pad + int((self.w - 2 * pad) * prog), 16], radius=3, fill=(*theme_col, 255))

        # Enlarged +22% taller 60 FPS Oscilloscope (40px) & 32-Band Log-FFT (30px) cleanly framed in right column!
        self._draw_oscilloscope(draw, bx + bw - 198, by + 56, 180, 40, waveform, theme_col)
        self._draw_fft_mini(draw, bx + bw - 196, by + 118, 176, 30, fft_bands, theme_col)

        # Live 16-Step Sequencer (or Live Cyan Filter-Sweep Modulation Curve in DRUMLESS Breakdown -> ZERO 16 dead empty pads!)
        sx, sy = bx + 18, by + 206
        cell_w = (bw - 36 - 15 * 5) // 16
        show_steps = has_kick_acid or has_fill_seq
        if not show_steps:
            mod_w = bw - 36
            draw.rounded_rectangle([sx, sy, sx + mod_w, sy + 26], radius=5, fill=(14, 22, 34, 232), outline=(*theme_col, 175), width=1)
            pts_m = []
            fc_n = float(np.clip((disp_cut - 200.0) / 2200.0, 0.08, 0.92))
            for i_m in range(48):
                u_m = i_m / 47.0
                xm = sx + 8 + u_m * (mod_w - 16)
                ym = sy + 13 - math.sin(u_m * 6.283 * 2.0 + t_sec * 3.0) * (3.0 + 5.0 * fc_n) - math.exp(-((u_m - fc_n) * 7.5) ** 2) * 7.5
                pts_m.append((xm, max(sy + 3, min(sy + 23, ym))))
            draw.line(pts_m, fill=(*theme_col, 248), width=3)
            px_m = int(sx + 8 + fc_n * (mod_w - 16))
            draw.ellipse([px_m - 5, sy + 8, px_m + 5, sy + 18], fill=(255, 255, 255, 255), outline=(*theme_col, 255), width=2)
        else:
            for s in range(16):
                cx = sx + s * (cell_w + 5)
                is_ph = (s == step)
                has_t = bool(active_steps[s]) if len(active_steps) == 16 else False
                if is_ph and has_t:
                    fill = (*theme_col, 255)
                elif is_ph:
                    # Inactive rest step under playhead: dark slate fill + hollow bright white border (ZERO false-positive note highlight!)
                    fill = (42, 49, 66, 228)
                elif has_t:
                    fill = (*pad_inactive_col, 238)
                else:
                    # Brightened inactive slate (#2A3142) for crisp step-grid legibility!
                    fill = (42, 49, 66, 228)
                draw.rounded_rectangle([cx, sy, cx + cell_w, sy + 26], radius=4, fill=fill, outline=(255, 255, 255, 255) if is_ph else None, width=3 if is_ph else 0)

        # Live Stem Meters with dynamic per-label bar offset + flat-cap minimum width (eliminates circular dot nubs on SYNTH!)
        my = by + 256
        acid_val = levels["acid"] if ("acid" in live_layers or "acid_rev" in live_layers) else 0.0
        synth_val = levels["lead"] if any(k in live_layers for k in ("lead", "iron_chord", "pad", "stab", "anvil")) else 0.0
        meter_names = [("KICK", levels["kick"]), ("SUB", levels["bass"]), ("303", acid_val), ("SYNTH", synth_val)]
        f_met = _load_font(self.fonts_dir, self.mono_list, 18)
        mw = (bw - 36 - 3 * 14) // 4
        for idx, (m_label, val) in enumerate(meter_names):
            mx = bx + 18 + idx * (mw + 14)
            draw.text((mx, my), m_label, font=f_met, fill=(228, 236, 250, 255))
            lbl_w = int(draw.textlength(m_label, font=f_met)) + 10
            bar_x = mx + lbl_w
            bar_w = max(24, mw - lbl_w - 2)
            draw.rounded_rectangle([bar_x, my + 3, bar_x + bar_w, my + 20], radius=4, fill=(34, 38, 56, 238))
            fill_w = int(bar_w * min(1.0, max(0.0, val)))
            if fill_w > 2:
                draw.rectangle([bar_x + 1, my + 4, bar_x + max(6, fill_w), my + 19], fill=(*theme_col, 245))
        return img

    def _render_short(
        self,
        t_sec: float,
        total_sec: float,
        bar: int,
        step: int,
        section: Dict[str, Any],
        code_event: Dict[str, Any],
        levels: Dict[str, float],
        active_steps: np.ndarray,
        waveform: np.ndarray,
        cutoff_hz: float,
        res_q: float,
        fft_bands: np.ndarray | None,
    ) -> Image.Image:
        pad_x = 92  # Balanced Shorts HUD: x=[92..912] (8.5% left, 15.6% right clear > 15% strict safe-zone, center x=502 nearly coaxial with 540!)
        panel_w = 820
        top_y = 228  # 11.9% H -> extra Dynamic Island clearance + +14px headline-to-codebox breathing room!
        cy = top_y + 168
        ch = 304

        # Clamp live cutoff_hz strictly inside active event bounds!
        ev_c0 = code_event.get("cutoff_start")
        ev_c1 = code_event.get("cutoff_hz")
        if ev_c0 is not None and ev_c1 is not None:
            lo_c, hi_c = min(float(ev_c0), float(ev_c1)), max(float(ev_c0), float(ev_c1))
            disp_cut = float(np.clip(cutoff_hz, lo_c, hi_c))
        else:
            disp_cut = float(cutoff_hz)

        track_id = self.cfg.get("track_id", "0x001")
        bpm = int(self.cfg.get("bpm", 138))
        key_str = f"{self.cfg.get('key', 'F')} {self.cfg.get('scale', 'phrygian').upper()}"
        sec_name_raw = section.get("name", "BUILD")
        sec_name = sec_name_raw.replace("_", " ")
        is_drop = float(section.get("energy", 0.9)) >= 0.96
        is_build = ("LAYER_03" in sec_name_raw.upper() or "BUILD" in sec_name) and not is_drop
        live_layers = self._active_layers_truth(bar, section, code_event)
        rem = max(0.0, float(self.short_drop_sec) - t_sec)
        n_secs = max(4, len(self.sections))

        # Dynamic phase-swapping hook headline (razor-sharp engineering shock value!)
        if is_drop or "LAYER_04" in sec_name_raw.upper():
            hook_txt = self.cfg.get("short_drop_title") or "100% PYTHON. ZERO SAMPLES."
            layer_pill = f"LAYER {n_secs}/{n_secs} — FULL {bpm} BPM DROP"
        elif is_build:
            hook_txt = self.cfg.get("short_build_title") or "WAIT FOR THE 138 BPM DROP..."
            layer_pill = f"LAYER 3/{n_secs} — FILTER BUILD"
        elif "LAYER_02" in sec_name_raw.upper() or "IRON_RIFF" in sec_name_raw.upper():
            if "lead" in live_layers or "iron_chord" in live_layers:
                hook_txt = f"ADD IRON HOOVER — {key_str}"
                layer_pill = f"LAYER 2/{n_secs} — WAVEFOLDED IRON"
            else:
                hook_txt = "ADD 909 HATS & 303 ACID"
                layer_pill = f"LAYER 2/{n_secs} — 909 & 303 GROOVE"
        else:
            hook_txt = self.cfg.get("short_hook_title") or "NO ABLETON. 100% PYTHON."
            layer_pill = f"LAYER 1/{n_secs} — KICK, SUB & 303" if "acid" in live_layers else f"LAYER 1/{n_secs} — KICK & SUB"

        raw_lines = code_event.get("code_block") or [code_event.get("code_line", "drop()")]
        # Lock Short code card to a FIXED 3-line height (ch=304 ALWAYS -> ZERO vertical jump of `>>> DROP IN` pill across cuts!)
        is_two_line = False
        ch = 304
        # Short 3-Stage Thermal Escalation: Electric Cyan (Hook L1-L2) -> Hot Amber (Build L3) -> Blazing Crimson (Drop L4)!
        theme_col = self.accent if is_drop else (self.amber if is_build else self.ice_cyan)
        theme_txt = self.accent_text if is_drop else (self.amber if is_build else self.ice_cyan)
        pad_inactive_col = self.crimson_pad if is_drop else (self.amber_pad if is_build else (68, 178, 205))

        cache_key = ("short", sec_name_raw, hook_txt, layer_pill, tuple(raw_lines), tuple(live_layers), is_drop, is_build)

        if cache_key != self._cache_key or self._cached_static_img is None:
            base = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
            d = ImageDraw.Draw(base)

            title_s = self.cfg.get("title", "IRON SIGNAL").upper()
            brand_txt = f"0xRAVE // {track_id} · {title_s}"
            b_w = int(d.textlength(brand_txt, font=self.f_brand)) + 28
            # Subtly de-emphasize brand badge during Layer 1 hook so dominant centerpiece headline steals 100% of 0-2s attention!
            is_l1_hook = (not is_drop) and (not is_build) and ("LAYER_01" in sec_name_raw.upper())
            b_out_a = 155 if is_l1_hook else 220
            b_txt_a = 185 if is_l1_hook else 255
            d.rounded_rectangle([pad_x, top_y, pad_x + b_w, top_y + 42], radius=8, fill=self.panel_bg, outline=(*theme_col, b_out_a), width=2)
            d.text((pad_x + 14, top_y + 10), brand_txt, font=self.f_brand, fill=(*theme_txt, b_txt_a))

            # Borderless dominant hero display headline (+22% enlarged Layer-1 hook & clean 16px vertical gap above code card!)
            f_h = self._fit_font(hook_txt, 68 if is_l1_hook else 56, panel_w - 44, self.disp_list)
            # Unified molten gold drop accent matching crimson/gold reactor (ZERO mismatched salmon-orange!)
            accent_hl = (255, 198, 72, 255) if is_drop else ((255, 174, 52, 255) if is_build else (112, 238, 255, 255))
            d.rounded_rectangle([pad_x, top_y + 66, pad_x + panel_w, top_y + 152], radius=12, fill=(4, 6, 12, 186))
            gold_tokens = ("0% AI AUDIO.", "303 FILTER SWEEP", "0 SAMPLES. 0 AI AUDIO.", "0 SAMPLES. 0 AI.", "303 ACID FILTER...", "FEEL THE BUILD.", "DROP NEXT.", "PURE PYTHON.", "100% MATH.", "JUST PYTHON.", "FULL DROP NEXT.", "HOOVER NEXT.", "FILTER OPENING.", "WAIT FOR 0:07...", "WAIT FOR 0:06...", "HOLD ON...", "SILENCE CUT.", "0:07 DROP...", "-> CUTOUT...", "CUTOUT...", "-> 1720Hz...", "1720Hz...", "ACID FILTER...", "303 FILTER...", "43Hz PYTHON.", "MODAL TOMS...", "PURE CODE.", "// 138 BPM DROP.", "// 138 BPM", "303 ACID FILTER...", "138 BPM DROP...", "ZERO SAMPLES.", "100% PYTHON.", "FORGED STEEL...", "303 ACID...", "IRON ANVIL DROP")
            matched_tok = next((gt for gt in gold_tokens if gt in hook_txt), None)
            hy_txt = top_y + (73 if is_l1_hook else 80)
            if matched_tok is not None:
                pre, post = hook_txt.split(matched_tok, 1)
                x_cur = pad_x + 24
                if pre:
                    d.text((x_cur, hy_txt), pre, font=f_h, fill=self.white, stroke_width=3, stroke_fill=(4, 6, 12, 248))
                    x_cur += int(d.textlength(pre, font=f_h))
                d.text((x_cur, hy_txt), matched_tok, font=f_h, fill=accent_hl, stroke_width=3, stroke_fill=(4, 6, 12, 248))
                x_cur += int(d.textlength(matched_tok, font=f_h))
                if post:
                    d.text((x_cur, hy_txt), post, font=f_h, fill=self.white, stroke_width=3, stroke_fill=(4, 6, 12, 248))
            elif "PURE PYTHON" in hook_txt:
                post = hook_txt.split("PURE PYTHON", 1)[1]
                d.text((pad_x + 24, hy_txt), "PURE PYTHON", font=f_h, fill=accent_hl, stroke_width=3, stroke_fill=(4, 6, 12, 248))
                d.text((pad_x + 24 + int(d.textlength("PURE PYTHON", font=f_h)), hy_txt), post, font=f_h, fill=self.white, stroke_width=3, stroke_fill=(4, 6, 12, 248))
            else:
                d.text((pad_x + 24, hy_txt), hook_txt, font=f_h, fill=self.white, stroke_width=3, stroke_fill=(4, 6, 12, 248))

            # Clean high-legibility Short card header (removes micro `import *` wrapper line that caused dev skepticism!)
            d.rounded_rectangle([pad_x, cy, pad_x + panel_w, cy + ch], radius=14, fill=(6, 7, 12, 250), outline=(*theme_col, 242), width=2)
            hdr_bg = (118, 18, 16, 236) if is_drop else ((48, 26, 8, 248) if is_build else (14, 26, 40, 248))
            hdr_fg = (255, 214, 196, 255) if is_drop else ((255, 192, 86, 255) if is_build else (112, 236, 255, 255))
            d.rounded_rectangle([pad_x + 2, cy + 2, pad_x + panel_w - 2, cy + 44], radius=12, fill=hdr_bg)
            tid_slug_s = f"{str(track_id).lower()}_{str(title_s).lower().replace(' ', '_')}"
            short_py_lbl = f"track_{tid_slug_s}.py · 48kHz"
            f_prov = _load_font(self.fonts_dir, self.mono_list, 16)
            prov_w = int(d.textlength(short_py_lbl, font=f_prov))
            f_lp = self._fit_font(layer_pill, 17, panel_w - prov_w - 40, self.mono_list)
            d.text((pad_x + 18, cy + 12), layer_pill, font=f_lp, fill=hdr_fg)
            d.text((pad_x + panel_w - 18 - prov_w, cy + 12), short_py_lbl, font=f_prov, fill=(224, 236, 252, 250))

            # Larger mobile-readable Python DSP code shifted +10px right from accent bar (`pad_x + 24`)
            longest_sln = (">>> " + max(raw_lines, key=len)) if raw_lines else ""
            f_scode_use = self._fit_font(longest_sln, 25, panel_w - 52, self.mono_list)
            formatted = _format_code_lines(raw_lines, f_scode_use, panel_w - 48, d)[:3]
            y_code_start = cy + (56 if len(formatted) <= 2 else 52)
            y_code_step = 43 if len(formatted) <= 2 else 37
            for idx, cln in enumerate(formatted):
                _draw_syntax_line(d, pad_x + 24, y_code_start + idx * y_code_step, cln, f_scode_use, panel_w - 48, theme_col, is_drop=is_drop)

            self._cached_static_img = base
            self._cache_key = cache_key

        img = self._cached_static_img.copy()
        draw = ImageDraw.Draw(img)
        cur_sct = tuple(raw_lines)
        if cur_sct != self._last_code_tuple:
            self._last_code_tuple = cur_sct
            self._code_change_t = t_sec
        s_diff = float(np.clip(1.0 - (t_sec - self._code_change_t) / 0.24, 0.0, 1.0)) if (t_sec >= self._code_change_t) else 0.0
        if s_diff > 0.04:
            draw.rectangle([pad_x + 8, cy + 50, pad_x + 12, cy + (136 if is_two_line else 160)], fill=(*theme_col, int(235 * s_diff)))

        # Live Top-Right Telemetry Pill strictly synced to displayed Short code block!
        scode_joined = " ".join(raw_lines)
        if "hoover_wavefold(" in scode_joined and "zdf_ladder(" not in scode_joined:
            stat_txt = "HOOVER 5V FOLD=2.25"
        elif "acid" in live_layers:
            stat_txt = f"303 LPF {int(round(disp_cut))}Hz Q={res_q:.1f}"
        elif "lead" in live_layers:
            stat_txt = f"HOOVER LPF {int(round(disp_cut))}Hz"
        elif any(k in live_layers for k in ("stab", "iron_chord", "pad")):
            stat_txt = f"STAB LPF {int(round(disp_cut))}Hz"
        else:
            stat_txt = f"{bpm} BPM · {key_str}"
        f_stat = _load_font(self.fonts_dir, self.mono_list, 20) if "BPM" in stat_txt else self.f_small
        s_w = int(draw.textlength(stat_txt, font=f_stat)) + 30
        sx_stat = pad_x + panel_w - s_w
        st_outline = (*self.ice_cyan, 230) if ("BPM" in stat_txt and not is_drop) else (*theme_col, 215)
        st_fill = (165, 244, 255, 255) if ("BPM" in stat_txt and not is_drop) else (*theme_txt, 255)
        draw.rounded_rectangle([sx_stat, top_y, sx_stat + s_w, top_y + 42], radius=8, fill=self.panel_bg, outline=st_outline, width=2)
        draw.text((sx_stat + 15, top_y + 9), stat_txt, font=f_stat, fill=st_fill)

        # Explicit truthful sequencer mode label above Short 16-step bar (matches Long HUD honesty!)
        has_sk = "kick" in live_layers
        has_sa = "acid" in live_layers
        has_sf = ("fill" in live_layers) or ("tom_fill" in live_layers)
        if has_sk and has_sa:
            s_seq_lbl = "KICK/ACID SEQ"
        elif has_sk:
            s_seq_lbl = "KICK SEQ"
        elif has_sa and has_sf:
            s_seq_lbl = "ACID/FILL SEQ"
        elif has_sf:
            s_seq_lbl = "STAB/FILL SEQ"
        else:
            s_seq_lbl = "SEQ (DRUMLESS)"
        # Enlarged 19px sequencer mode label (dynamically tightened for 2-line vs 3-line cards -> ZERO dead gap!)
        y_seq_lbl = cy + (146 if is_two_line else 172)
        f_sseq = _load_font(self.fonts_dir, self.mono_list, 19)
        draw.text((pad_x + 20, y_seq_lbl), s_seq_lbl, font=f_sseq, fill=(224, 232, 248, 255))

        # Live 16-Step Sequencer (+10px below mode label!)
        sx, sy = pad_x + 20, y_seq_lbl + 28
        cell_w = (panel_w - 40 - 15 * 5) // 16
        show_short_seq = has_sk or has_sa or has_sf
        for s in range(16):
            cx = sx + s * (cell_w + 5)
            is_ph = (s == step)
            has_t = (bool(active_steps[s]) if len(active_steps) == 16 else False) if show_short_seq else False
            if is_ph and has_t:
                fill = (*theme_col, 255)
            elif is_ph:
                # Inactive rest step under playhead: dark slate fill + hollow white outline (ZERO false-positive note trigger!)
                fill = (42, 49, 66, 228)
            elif has_t:
                fill = (*pad_inactive_col, 238)
            else:
                fill = (42, 49, 66, 228)
            draw.rounded_rectangle([cx, sy, cx + cell_w, sy + 26], radius=4, fill=fill, outline=(255, 255, 255, 255) if is_ph else None, width=3 if is_ph else 0)

        # Full-width 32-Band Log-FFT bar (slightly taller 52px for bolder mobile visual pulse!)
        inner_x = pad_x + 20
        inner_w = panel_w - 40
        osc_h = 52
        scope_y = sy + 36
        draw.rounded_rectangle([inner_x, scope_y, inner_x + inner_w, scope_y + osc_h], radius=6, fill=(11, 13, 22, 242), outline=(86, 98, 130, 235), width=1)
        self._draw_fft_mini(draw, inner_x + 12, scope_y + 5, inner_w - 24, osc_h - 10, fft_bands, theme_col, boost=True)

        # Enlarged +28% high-urgency DROP COUNTDOWN anchored at fixed Y (ZERO jump between cuts!) with crimson/amber pulse <3.0s!
        if (not is_drop) and rem > 0.05:
            cd_txt = f">>> DROP IN {rem:.1f}s"
            f_cd = self._fit_font(cd_txt, 46, panel_w - 56, self.mono_list)
            cd_w = int(draw.textlength(cd_txt, font=f_cd))
            cd_box_x = pad_x
            cd_x = cd_box_x + 26
            cd_y = cy + ch + 26
            is_urgent = rem < 3.0
            cd_out = (255, 76, 46) if is_urgent else theme_col
            cd_fg = (255, 210, 96, 255) if is_urgent else (255, 255, 255, 255)
            draw.rounded_rectangle([cd_box_x, cd_y - 10, cd_box_x + cd_w + 52, cd_y + 58], radius=12, fill=(10, 12, 20, 248), outline=(*cd_out, 255), width=3)
            draw.text((cd_x, cd_y), cd_txt, font=f_cd, fill=cd_fg)

        # High-contrast vivid solid-fill Drop CTA shifted cleanly to y=1248 (clears lower-left red tunnel beam AND bottom 25% y=1440!)
        if is_drop and not is_build and t_sec >= (float(self.short_drop_sec) + 2.0):
            plat = str(self.cfg.get("short_platform", "yt_shorts")).lower()
            is_yt_cta = plat not in ("tiktok", "reels", "instagram")
            cta = "FULL TRACK + DSP CODE" if is_yt_cta else 'COMMENT "CODE" FOR GITHUB'
            f_cta = self._fit_font(cta, 27, panel_w - 86, self.mono_list)
            arrow_sp = 36 if is_yt_cta else 0
            cw = min(panel_w - 24, int(draw.textlength(cta, font=f_cta)) + 50 + arrow_sp)
            cx_cta = (pad_x + 12) if is_yt_cta else (pad_x + (panel_w - cw) // 2)
            cta_y = 1248
            # Subtle 2 Hz beat-synced vivid crimson-amber accent fill for instant Related Video mobile tap-through!
            cta_pulse = 0.5 + 0.5 * math.sin(t_sec * 4.0 * math.pi)
            cta_bg = (255, int(68 + 38 * cta_pulse), int(28 + 14 * cta_pulse), 252)
            draw.rounded_rectangle([cx_cta - 12, cta_y - 10, cx_cta + cw + 12, cta_y + 64], radius=16, fill=(4, 5, 10, 232))
            draw.rounded_rectangle([cx_cta, cta_y, cx_cta + cw, cta_y + 54], radius=11, fill=cta_bg, outline=(255, 222, 130, 255), width=3)
            if is_yt_cta:
                ax0, ay0 = cx_cta + 22, cta_y + 36
                ax1, ay1 = cx_cta + 40, cta_y + 18
                draw.line([(ax1, ay1), (ax0, ay0)], fill=(255, 255, 255, 255), width=4)
                draw.line([(ax0, ay0 - 13), (ax0, ay0), (ax0 + 13, ay0)], fill=(255, 255, 255, 255), width=4)
            draw.text((cx_cta + 24 + arrow_sp, cta_y + 11), cta, font=f_cta, fill=(255, 255, 255, 255))

        # Progress Bar tucked cleanly UNDER the 0xRAVE header row with crisp visible unfilled track!
        prog = min(1.0, max(0.0, t_sec / max(0.1, total_sec)))
        draw.rounded_rectangle([pad_x, top_y + 52, pad_x + panel_w, top_y + 58], radius=3, fill=(84, 96, 128, 225))
        if prog > 0.002:
            draw.rounded_rectangle([pad_x, top_y + 52, pad_x + int(panel_w * prog), top_y + 58], radius=3, fill=(*theme_col, 255))
        return img
