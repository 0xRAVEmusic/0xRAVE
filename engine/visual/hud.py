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
    # Harmonized numeric token color: Acid-Yellow on Magenta Overdrive, crisp Warm Amber-Orange on Lime Drop 1 (clear contrast vs lime border!), Gold elsewhere!
    is_volt_drop = is_drop and (accent[1] > 170 and accent[0] < 230)
    is_magenta_overdrive = is_drop and (accent[0] > 230 and accent[2] > 90)
    c_number = (242, 255, 68, 255) if is_magenta_overdrive else ((255, 168, 52, 255) if is_volt_drop else (255, 194, 58, 255))
    # Strict palette harmony: Rose-White on Magenta Overdrive, Lime-White on Acid-Volt Drop 1, Electric Cyan elsewhere!
    c_func = (255, 196, 220, 255) if is_magenta_overdrive else ((204, 255, 176, 255) if is_volt_drop else (76, 232, 255, 255))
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
        slot_labels: Dict[str, str] | None = None,
    ):
        self.w = width
        self.h = height
        self.fonts_dir = Path(fonts_dir)
        self.is_short = is_short
        self.cfg = cfg
        self.measured_qc = measured_qc or {}
        self.sections = sections or []
        vis_cfg = cfg.get("visual") or {}
        self.hud_layout = str(vis_cfg.get("hud_layout") or ("split_telemetry_v2" if cfg.get("rack") else "bottom_left_repl_v6"))
        self.is_rack = bool(cfg.get("rack"))
        self.slot_labels: Dict[str, str] = {
            "kick": "KICK",
            "bass": "SUB",
            "acid": "303",
            "lead": "SYNTH",
        }
        if isinstance(slot_labels, dict):
            for k in ("kick", "bass", "acid", "lead"):
                if slot_labels.get(k):
                    self.slot_labels[k] = str(slot_labels[k]).upper()[:12]
        elif isinstance(slot_labels, (list, tuple)):
            for k, lbl in zip(("kick", "bass", "acid", "lead"), slot_labels):
                if lbl:
                    self.slot_labels[k] = str(lbl).upper()[:12]
        elif self.is_rack:
            tslots = vis_cfg.get("telemetry_slots") or {}
            rack_cfg = cfg.get("rack") or {}
            for k in ("kick", "bass", "acid", "lead"):
                m_slot = tslots.get(k)
                if m_slot and m_slot in rack_cfg:
                    m_type = str((rack_cfg[m_slot] or {}).get("module", m_slot))
                    self.slot_labels[k] = m_type.replace("_", " ").upper()[:9]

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

        bpm_init = float(cfg.get("bpm", 138.0))
        bar_dur_init = (60.0 / max(60.0, bpm_init)) * 4.0
        self.short_climax_sec = float(self.short_drop_sec) + 6.35
        if self.sections:
            for s in self.sections:
                ks_after = s.get("kick_switch_after")
                if ks_after is not None and ("drop" in str(s.get("name", "")).lower() or "layer_04" in str(s.get("name", "")).lower()):
                    self.short_climax_sec = float(s.get("start_sec", self.short_drop_sec)) + float(ks_after) * bar_dur_init
                    break

        self.mono_list = ["JetBrainsMono-Bold.ttf", "CodeMono.ttf", "JetBrainsMono-Regular.ttf"]
        self.disp_list = ["DisplayBlack.ttf", "SpaceGrotesk-Bold.ttf", "DisplayBold.ttf", "JetBrainsMono-Bold.ttf"]

        if is_short:
            self.f_hook = _load_font(self.fonts_dir, self.disp_list, 50)
            self.f_countdown = _load_font(self.fonts_dir, self.mono_list, 50)
            self.f_brand = _load_font(self.fonts_dir, self.mono_list, 22)
            # Bold 23px Short code typography (~25% larger mobile legibility, fits <=52 chars unwrapped!)
            self.f_code = _load_font(self.fonts_dir, self.mono_list, 23)
            self.f_small = _load_font(self.fonts_dir, self.mono_list, 21)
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
            if is_fakeout and k in ("kick", "bass"):
                self._meter_hold[k] = 0.0
            else:
                d_k = decay_sub if k == "bass" else decay
                self._meter_hold[k] = max(val, self._meter_hold[k] * d_k)
            smoothed[k] = self._meter_hold[k]

        if self.is_short:
            if self.hud_layout == "split_telemetry_v2":
                img = self._render_short_v2(t_sec, total_sec, bar, step, section, code_event, smoothed, active_steps, waveform, cutoff_hz, res_q, fft_bands)
            else:
                img = self._render_short(t_sec, total_sec, bar, step, section, code_event, smoothed, active_steps, waveform, cutoff_hz, res_q, fft_bands)
        else:
            if self.hud_layout == "split_telemetry_v2":
                img = self._render_long_v2(t_sec, total_sec, bar, step, section, code_event, smoothed, active_steps, waveform, cutoff_hz, res_q, fft_bands, mom_lufs, live_peak_db, is_fakeout)
            else:
                img = self._render_long(t_sec, total_sec, bar, step, section, code_event, smoothed, active_steps, waveform, cutoff_hz, res_q, fft_bands, mom_lufs, live_peak_db, is_fakeout)

        return img.tobytes()

    def _draw_fft_mini(self, draw: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int, fft_bands: np.ndarray | None, color: Tuple[int, int, int], boost: bool = False, n_bars: int = 32) -> None:
        if fft_bands is None or len(fft_bands) < 32:
            return
        raw = np.clip(np.asarray(fft_bands[:32], dtype=np.float64), 0.0, 1.0)
        if n_bars == 16:
            arr = 0.5 * (raw[0::2] + raw[1::2])
        else:
            n_bars = 32
            arr = raw
        step_x = w / float(n_bars)
        bar_w = max(2, int(step_x) - (4 if n_bars == 16 else 2))
        if boost:
            tilt = np.linspace(1.12, 0.68, n_bars)
            arr = np.power(arr, 1.32) * tilt
            pk = float(np.max(arr))
            if pk > 0.012:
                arr = np.clip(arr * min(6.8, 0.94 / pk), 0.0, 0.96)
            else:
                arr = np.clip(arr, 0.0, 0.96)
        for b in range(n_bars):
            v = float(arr[b])
            bh = max(3, int(v * (h - 2)))
            bx = int(x + b * step_x)
            draw.rounded_rectangle([bx, y + h - bh, bx + bar_w, y + h], radius=2, fill=(*color, 240))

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
        if code_event and code_event.get("layers"):
            return list(code_event["layers"])
        layers = list(section.get("layers", []))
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
        # Wide-gutter 944px translucent bottom-left DSP card -> >=36px clearance before SCOPE divider + larger secondary labels!
        bx, by, bw, bh = pad, self.h - pad_bottom - 322, 944, 322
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

        is_volt_theme = (self.accent[1] > 170 and self.accent[0] < 230)
        is_build_l = ("build" in lname or "surge" in lname) and (not is_drop)
        # Strict 0x002 Palette Discipline: Electric Ice-Silver/Cyan Build for volt-theme tracks (ZERO amber bleed into 0x001!)
        volt_build_col = (148, 244, 255)
        volt_build_pad = (76, 196, 218)
        non_drop_col = (volt_build_col if is_build_l else self.secondary) if is_volt_theme else self.amber
        non_drop_pad = (volt_build_pad if is_build_l else (58, 178, 212)) if is_volt_theme else self.amber_pad
        theme_col = self.ice_cyan if is_break else (self.accent if is_drop else non_drop_col)
        theme_txt = self.ice_cyan if is_break else (self.accent_text if is_drop else non_drop_col)
        pad_inactive_col = (72, 185, 195) if is_break else (self.crimson_pad if is_drop else non_drop_pad)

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
            # Generous >=38px gutter + crisp translucent divider before right SCOPE / FFT column!
            col_sep_x = bx + bw - 180
            d.line([(col_sep_x, by + 40), (col_sep_x, by + 174)], fill=(*theme_col, 145), width=1)
            f_micro = _load_font(self.fonts_dir, self.mono_list, 19)
            d.text((col_sep_x + 12, by + 39), "SCOPE", font=f_micro, fill=(224, 234, 250, 250))
            d.text((col_sep_x + 12, by + 102), "FFT", font=f_micro, fill=(224, 234, 250, 250))

            code_max_w = bw - 238
            # Enlarged 22px Long Python DSP code with guaranteed >=36px clearance before SCOPE divider!
            longest_ln = (">>> " + max(raw_lines, key=len)) if raw_lines else ""
            f_code_use = self._fit_font(longest_ln, 22, code_max_w - 6, self.mono_list)
            formatted = _format_code_lines(raw_lines, f_code_use, code_max_w, d)[:3]
            for idx, cln in enumerate(formatted):
                _draw_syntax_line(d, bx + 26, by + 48 + idx * 32, cln, f_code_use, code_max_w, theme_col, is_break=is_break, is_drop=is_drop)

            # Strictly left-column-capped ACTIVE stems (enlarged 19px mobile-landscape readability!)
            prio = ("kick", "bass", "rumble", "acid", "lead", "iron_chord", "iron_bell", "anvil", "ride", "stab", "pad", "drone", "acid_rev", "hats", "clap", "perc", "tom_fill", "fdn_tail")
            ordered_l = [l for l in prio if l in live_layers] + [l for l in live_layers if l not in prio]
            mapped_all = [("HOOVER" if l == "lead" else ("IRON" if l == "iron_chord" else ("BELL" if l == "iron_bell" else ("303" if l == "acid" else ("TOM" if l == "tom_fill" else ("FDN" if l == "fdn_tail" else l.upper())))))) for l in ordered_l]
            if len(mapped_all) > 6:
                layers_main = "ACTIVE: " + " · ".join(mapped_all[:6])
                layers_more = f" · +{len(mapped_all) - 6} MORE"
            else:
                layers_main = "ACTIVE: " + " · ".join(mapped_all)
                layers_more = ""
            active_max_w = (col_sep_x - (bx + 18)) - 16
            f_lay = self._fit_font(layers_main + layers_more, 19, active_max_w, self.mono_list)
            d.text((bx + 18, by + 148), layers_main, font=f_lay, fill=self.white)
            if layers_more:
                d.text((bx + 18 + int(d.textlength(layers_main, font=f_lay)), by + 148), layers_more, font=f_lay, fill=self.muted)
            f_seq = _load_font(self.fonts_dir, self.mono_list, 20)
            d.text((bx + 18, by + 178), "FILTER MODULATION (DRUMLESS)" if seq_label == "SEQ (DRUMLESS)" else seq_label, font=f_seq, fill=(224, 232, 248, 255))

            self._cached_static_img = base
            self._cache_key = cache_key

        img = self._cached_static_img.copy()
        draw = ImageDraw.Draw(img)
        # Clean 4px left code-change indicator dynamically sized to active line count (ZERO empty 3rd-line void in 2-line Outro!)
        if diff_alpha > 0.04:
            n_vis_lines = max(1, min(3, len(raw_lines)))
            bar_h_dyn = n_vis_lines * 31 - 5
            draw.rectangle([bx + 8, by + 46, bx + 12, by + 46 + bar_h_dyn], fill=(*theme_col, int(235 * diff_alpha)))

        # Live DSP Kernel header (traces 100% directly to active DSP code, incl. exact monotonic hpf_sweep(h0, h1)!)
        if is_fakeout:
            filt_info = "   mode=FAKEOUT_CUTOUT   sub=0%"
        elif is_outro:
            if "acid" in live_layers:
                filt_info = f"   lpf_hz={int(round(disp_cut))}Hz   q={res_q:.1f}"
            else:
                _m_ohp = re.search(r"fc_hz\s*=\s*(\d+)", code_joined)
                _ohp_v = _m_ohp.group(1) if _m_ohp else "95"
                filt_info = f"   mode=DJ_STRIP_OUTRO   hpf={_ohp_v}Hz"
        elif "hpf_sweep(" in code_joined and "acid" in live_layers:
            _m_hp = re.search(r"hpf_sweep\(.*?,\s*(\d+)\s*,\s*(\d+)\)", code_joined)
            hp0 = float(_m_hp.group(1)) if _m_hp else 35.0
            hp1 = float(_m_hp.group(2)) if _m_hp else 280.0
            ev_t0 = float(code_event.get("time_sec", section.get("start_sec", 0.0)))
            s_t1 = max(ev_t0 + 0.5, float(section.get("end_sec", ev_t0 + 6.4)))
            sw_frac = float(np.clip((t_sec - ev_t0) / max(0.25, min(6.4, s_t1 - ev_t0)), 0.0, 1.0))
            live_hpf = int(round(hp0 * ((max(hp0 + 1.0, hp1) / max(1.0, hp0)) ** sw_frac)))
            filt_info = f"   hpf={live_hpf}Hz   zdf_fc={int(round(disp_cut))}Hz   q={res_q:.1f}"
        elif "hoover_wavefold(" in code_joined and "acid" in live_layers:
            _m_hf = re.search(r"fold\s*=\s*([0-9.]+)", code_joined) or re.search(r"hoover_wavefold\(\s*\d+\s*,\s*([0-9.]+)", code_joined)
            _hf_val = _m_hf.group(1) if _m_hf else "2.25"
            filt_info = f"   hoover_fold={_hf_val}   zdf_fc={int(round(disp_cut))}Hz   q={res_q:.1f}"
        elif "hoover_wavefold(" in code_joined and "zdf_ladder(" not in code_joined:
            _m_hf = re.search(r"fold\s*=\s*([0-9.]+)", code_joined) or re.search(r"hoover_wavefold\(\s*\d+\s*,\s*([0-9.]+)", code_joined)
            _hf_val = _m_hf.group(1) if _m_hf else "2.25"
            filt_info = f"   hoover_fold={_hf_val}   voices=7"
        elif "acid" in live_layers:
            filt_info = f"   zdf_fc={int(round(disp_cut))}Hz   q={res_q:.1f}"
        elif "allpass_stab" in code_joined or "stab" in live_layers:
            filt_info = f"   stab_lpf={int(round(disp_cut))}Hz"
        else:
            filt_info = "   mode=CLEAN_GROOVE"
        tid_slug = f"{str(self.cfg.get('track_id', '0x002')).lower()}_{str(self.cfg.get('title', 'iron_signal')).lower().replace(' ', '_')}"
        hdr_txt = f"from track_{tid_slug} import *  # {filt_info.strip()}  -> lim(-1.2dBTP)"
        f_hdr = self._fit_font(hdr_txt, 17, bw - 36, self.mono_list)
        # Compact header strip keeping file provenance & live DSP telemetry cleanly above the 3 live Python code rows!
        draw.text((bx + 18, by + 9), hdr_txt, font=f_hdr, fill=(214, 224, 242, 252))

        # Fixed-width tabular Top-Right Telemetry Pill (true 4x-oversampled dBTP matching audio_analysis.json!)
        bpm = int(self.cfg.get("bpm", 138))
        raw_scale_clean = str(self.cfg.get('scale', 'phrygian')).replace('_', ' ').upper()
        key_str = f"{self.cfg.get('key', 'F')} {raw_scale_clean}"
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

        # Top Progress Bar (inset cleanly at y=16..22 clearing top safe title margin!)
        prog = min(1.0, max(0.0, t_sec / max(0.1, total_sec)))
        draw.rounded_rectangle([pad, 16, self.w - pad, 22], radius=3, fill=(26, 30, 44, 210))
        if prog > 0.002:
            draw.rounded_rectangle([pad, 16, pad + int((self.w - 2 * pad) * prog), 22], radius=3, fill=(*theme_col, 255))

        # Enlarged 32-Band Log-FFT + crisp 36px Oscilloscope with +8px breathing clearance below SCOPE/FFT labels!
        self._draw_oscilloscope(draw, bx + bw - 170, by + 62, 154, 36, waveform, theme_col)
        self._draw_fft_mini(draw, bx + bw - 168, by + 123, 150, 45, fft_bands, theme_col, boost=True)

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

        # Live Stem Meters strictly masked by active event layers (ZERO false SUB/KICK leak in kickless builds!)
        my = by + 256
        kick_val = levels["kick"] if ("kick" in live_layers and not is_fakeout) else 0.0
        sub_val = levels["bass"] if (("bass" in live_layers or "rumble" in live_layers) and not is_fakeout) else 0.0
        acid_val = levels["acid"] if (("acid" in live_layers or "acid_rev" in live_layers) and not is_fakeout) else 0.0
        synth_val = levels["lead"] if any(k in live_layers for k in ("lead", "iron_chord", "pad", "stab", "anvil")) else 0.0
        meter_names = [("KICK", kick_val), ("SUB", sub_val), ("303", acid_val), ("SYNTH", synth_val)]
        f_met = _load_font(self.fonts_dir, self.mono_list, 20)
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
        pad_x = 96  # Extra-safe Shorts HUD: x=[96..896] (8.9% left, 17.0% right clear > 15% safe-zone, center x=496!)
        panel_w = 800
        top_y = 216  # 11.2% H -> extra Dynamic Island clearance + generous room for oversized scroll-stop hook!
        ch = 296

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
        raw_scale_s = str(self.cfg.get("scale", "phrygian")).replace("_", " ").upper()
        if raw_scale_s == "HARMONIC MINOR":
            raw_scale_s = "HARM. MINOR"
        key_str = f"{self.cfg.get('key', 'F')} {raw_scale_s}"
        sec_name_raw = section.get("name", "BUILD")
        sec_name = sec_name_raw.replace("_", " ")
        is_drop = float(section.get("energy", 0.9)) >= 0.96
        is_build = ("LAYER_03" in sec_name_raw.upper() or "BUILD" in sec_name) and not is_drop
        live_layers = self._active_layers_truth(bar, section, code_event)
        rem = max(0.0, float(self.short_drop_sec) - t_sec)
        n_secs = max(4, len(self.sections))

        # Dynamic phase-swapping hook headline (razor-sharp engineering shock value + bar-4 mid-drop climax escalation!)
        is_short_climax = (is_drop or "LAYER_04" in sec_name_raw.upper()) and (t_sec >= float(self.short_drop_sec) + 6.35) and bool(self.cfg.get("short_climax_title"))
        if is_short_climax:
            hook_txt = self.cfg.get("short_climax_title")
            layer_pill = f"LAYER {n_secs}/{n_secs} — OCTAVE CLIMAX"
        elif is_drop or "LAYER_04" in sec_name_raw.upper():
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
        is_two_line = False
        hook_lines = [hl.strip() for hl in str(hook_txt).split("\n") if hl.strip()]
        # LOCK fixed 2-line headline height across ALL Short layers (ZERO vertical layout snap between short_01 -> short_02 -> short_03!)
        # + clean 12px gap below the top progress bar (y=top_y+46..52 -> headline box at top_y+64)!
        hl_box_top = top_y + 64
        hl_box_h = 128
        cy = hl_box_top + hl_box_h + 12
        ch = 300
        # Short 3-Stage Thermal Escalation: Electric Cyan (Hook L1-L2) -> Ice-Silver/Cyan (volt) or Amber (crimson) Build L3 -> Drop L4!
        is_volt_accent = (self.accent[1] > 170 and self.accent[0] < 230)
        s_build_col = (132, 248, 228) if is_volt_accent else self.amber
        s_build_pad = (64, 206, 192) if is_volt_accent else self.amber_pad
        theme_col = self.accent if is_drop else (s_build_col if is_build else self.ice_cyan)
        theme_txt = self.accent_text if is_drop else (s_build_col if is_build else self.ice_cyan)
        pad_inactive_col = self.crimson_pad if is_drop else (s_build_pad if is_build else (68, 178, 205))

        cache_key = ("short", sec_name_raw, hook_txt, layer_pill, tuple(raw_lines), tuple(live_layers), is_drop, is_build)

        if cache_key != self._cache_key or self._cached_static_img is None:
            base = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
            d = ImageDraw.Draw(base)

            title_s = self.cfg.get("title", "IRON SIGNAL").upper()
            brand_txt = f"0xRAVE // {track_id} · {title_s}"
            f_brand_s = _load_font(self.fonts_dir, self.mono_list, 21)
            b_w = int(d.textlength(brand_txt, font=f_brand_s)) + 24
            is_l1_hook = (not is_drop) and (not is_build) and ("LAYER_01" in sec_name_raw.upper())
            b_out_a = 155 if is_l1_hook else 210
            b_txt_a = 190 if is_l1_hook else 255
            d.rounded_rectangle([pad_x, top_y, pad_x + b_w, top_y + 38], radius=8, fill=self.panel_bg, outline=(*theme_col, b_out_a), width=2)
            d.text((pad_x + 12, top_y + 7), brand_txt, font=f_brand_s, fill=(*theme_txt, b_txt_a))

            # Dominant oversized scroll-stop hero display headline (dynamically sized box + exact bbox vertical centering!)
            drop_hl_col = (242, 255, 68, 255) if (is_short_climax and is_volt_accent) else ((*self.accent_text, 255) if is_volt_accent else (255, 198, 72, 255))
            build_hl_col = (132, 248, 228, 255) if is_volt_accent else (255, 174, 52, 255)
            accent_hl = drop_hl_col if is_drop else (build_hl_col if is_build else (112, 238, 255, 255))
            d.rounded_rectangle([pad_x, hl_box_top, pad_x + panel_w, hl_box_top + hl_box_h], radius=12, fill=(4, 6, 12, 198), outline=(*theme_col, 115), width=1)
            if len(hook_lines) >= 2:
                longest_hl = max(hook_lines[:2], key=len)
                f_h2 = self._fit_font(longest_hl, 58, panel_w - 48, self.disp_list)
                bb0 = d.textbbox((0, 0), hook_lines[0], font=f_h2)
                bb1 = d.textbbox((0, 0), hook_lines[1], font=f_h2)
                h0 = bb0[3] - bb0[1]
                h1 = bb1[3] - bb1[1]
                gap_h = 14
                y0_t = hl_box_top + (hl_box_h - (h0 + gap_h + h1)) // 2
                d.text((pad_x + 24, y0_t - bb0[1]), hook_lines[0], font=f_h2, fill=self.white, stroke_width=3, stroke_fill=(4, 6, 12, 248))
                d.text((pad_x + 24, y0_t + h0 + gap_h - bb1[1]), hook_lines[1], font=f_h2, fill=accent_hl, stroke_width=3, stroke_fill=(4, 6, 12, 248))
            else:
                f_h = self._fit_font(hook_txt, 64, panel_w - 44, self.disp_list)
                gold_tokens = ("// 150 BPM DROP", "· NO KICK", "· WAIT FOR IT", "// DROP", "150 BPM PYTHON DROP.", "150 BPM PYTHON RAVE.", "303 SWEEP", "0% AI AUDIO.", "303 FILTER SWEEP", "150 BPM GYM.", "BRUTE FORCE.", "PR MODE.", "HEAVY IRON.", "INDUSTRIAL 303 SWEEP", "0 SAMPLES. 0 AI AUDIO.", "0 SAMPLES. 0 AI.", "303 ACID FILTER...", "FEEL THE BUILD.", "DROP NEXT.", "PURE PYTHON.", "100% MATH.", "JUST PYTHON.", "FULL DROP NEXT.", "HOOVER NEXT.", "FILTER OPENING.", "WAIT FOR 0:07...", "WAIT FOR 0:06...", "HOLD ON...", "SILENCE CUT.", "0:07 DROP...", "-> CUTOUT...", "CUTOUT...", "-> 1720Hz...", "1720Hz...", "ACID FILTER...", "303 FILTER...", "43Hz PYTHON.", "MODAL TOMS...", "PURE CODE.", "// 138 BPM DROP.", "// 138 BPM", "// 150 BPM DROP.", "// 150 BPM", "303 ACID FILTER...", "138 BPM DROP...", "150 BPM DROP...", "ZERO SAMPLES.", "100% PYTHON.", "FORGED STEEL...", "303 ACID...", "IRON ANVIL DROP")
                matched_tok = next((gt for gt in gold_tokens if gt in hook_txt), None)
                bb_1 = d.textbbox((0, 0), hook_txt, font=f_h)
                hy_txt = hl_box_top + (hl_box_h - (bb_1[3] - bb_1[1])) // 2 - bb_1[1]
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

            # Clean high-legibility Short card header with explicit Python module import provenance (`from track_... import *`)!
            d.rounded_rectangle([pad_x, cy, pad_x + panel_w, cy + ch], radius=14, fill=(6, 7, 12, 250), outline=(*theme_col, 242), width=2)
            drop_hdr_bg = (max(14, int(self.accent[0] * 0.24)), max(16, int(self.accent[1] * 0.24)), max(14, int(self.accent[2] * 0.24)), 244)
            drop_hdr_fg = (*self.accent_text, 255) if is_volt_accent else (255, 214, 196, 255)
            build_hdr_bg = (14, 34, 44, 248) if is_volt_accent else (48, 26, 8, 248)
            build_hdr_fg = (168, 248, 255, 255) if is_volt_accent else (255, 192, 86, 255)
            hdr_bg = drop_hdr_bg if is_drop else (build_hdr_bg if is_build else (14, 26, 40, 248))
            hdr_fg = drop_hdr_fg if is_drop else (build_hdr_fg if is_build else (112, 236, 255, 255))
            d.rounded_rectangle([pad_x + 2, cy + 2, pad_x + panel_w - 2, cy + 44], radius=12, fill=hdr_bg)
            tid_slug_s = f"{str(track_id).lower()}_{title_s.lower().replace(' ', '_')}"
            short_py_lbl = f"{title_s.lower().replace(' ', '_')}.py"
            f_prov = _load_font(self.fonts_dir, self.mono_list, 19)
            prov_w = int(d.textlength(short_py_lbl, font=f_prov))
            f_lp = self._fit_font(layer_pill, 21, panel_w - prov_w - 48, self.mono_list)
            d.text((pad_x + 18, cy + 9), layer_pill, font=f_lp, fill=hdr_fg)
            d.text((pad_x + panel_w - 18 - prov_w, cy + 10), short_py_lbl, font=f_prov, fill=(224, 236, 252, 248))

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
            stat_txt = f"{key_str} · 48kHz"
        f_stat = _load_font(self.fonts_dir, self.mono_list, 21)
        s_w = int(draw.textlength(stat_txt, font=f_stat)) + 26
        sx_stat = pad_x + panel_w - s_w
        st_outline = (*self.ice_cyan, 230) if ("48kHz" in stat_txt and not is_drop) else (*theme_col, 215)
        st_fill = (165, 244, 255, 255) if ("48kHz" in stat_txt and not is_drop) else (*theme_txt, 255)
        draw.rounded_rectangle([sx_stat, top_y, sx_stat + s_w, top_y + 38], radius=8, fill=self.panel_bg, outline=st_outline, width=2)
        draw.text((sx_stat + 13, top_y + 7), stat_txt, font=f_stat, fill=st_fill)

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
        # Enlarged 21px sequencer mode label (+11% mobile legibility!)
        y_seq_lbl = cy + (146 if is_two_line else 170)
        f_sseq = _load_font(self.fonts_dir, self.mono_list, 21)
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
            elif has_t:
                fill = (*pad_inactive_col, 238)
            else:
                fill = (42, 49, 66, 228)
            draw.rounded_rectangle([cx, sy, cx + cell_w, sy + 26], radius=4, fill=fill, outline=(255, 255, 255, 255) if (is_ph and has_t) else None, width=3 if (is_ph and has_t) else 0)
            if is_ph and not has_t:
                # Sleek glowing top & bottom playhead notch on rest steps (NO stark hollow white rectangle!)
                draw.rectangle([cx + 4, sy - 3, cx + cell_w - 4, sy + 2], fill=(*theme_col, 255))
                draw.rectangle([cx + 4, sy + 24, cx + cell_w - 4, sy + 29], fill=(*theme_col, 255))

        # Full-width 32-Band Log-FFT bar (+13px clean clearance below playhead notch -> ZERO border cramping!)
        inner_x = pad_x + 20
        inner_w = panel_w - 40
        osc_h = 48
        scope_y = sy + 42
        draw.rounded_rectangle([inner_x, scope_y, inner_x + inner_w, scope_y + osc_h], radius=6, fill=(11, 13, 22, 242), outline=(86, 98, 130, 235), width=1)
        self._draw_fft_mini(draw, inner_x + 12, scope_y + 5, inner_w - 24, osc_h - 10, fft_bands, theme_col, boost=True)

        # Enlarged centered high-urgency DROP COUNTDOWN with progressive tension color ramp (Cyan >4s -> Amber 2-4s -> Acid-Volt <2s!)
        if (not is_drop) and rem > 0.05:
            cd_txt = f">>> DROP IN {rem:.1f}s"
            f_cd = self._fit_font(cd_txt, 46, panel_w - 60, self.mono_list)
            cd_w = int(draw.textlength(cd_txt, font=f_cd))
            cd_box_w = cd_w + 52
            cd_box_x = pad_x + (panel_w - cd_box_w) // 2
            cd_x = cd_box_x + 26
            cd_y = cy + ch + 22
            if rem <= 2.2:
                cd_out = self.accent if is_volt_accent else (255, 72, 42)
                cd_fg = (210, 255, 130, 255) if is_volt_accent else (255, 220, 120, 255)
            elif rem <= 4.2:
                cd_out = (255, 178, 42)
                cd_fg = (255, 214, 112, 255)
            else:
                cd_out = self.accent if is_volt_accent else self.amber
                cd_fg = (210, 255, 130, 255) if is_volt_accent else (255, 224, 140, 255)
            draw.rounded_rectangle([cd_box_x, cd_y - 10, cd_box_x + cd_box_w, cd_y + 58], radius=12, fill=(10, 12, 20, 248), outline=(*cd_out, 255), width=3)
            draw.text((cd_x, cd_y), cd_txt, font=f_cd, fill=cd_fg)

        # High-contrast vivid solid-fill Drop CTA moved UP to y=1248 (y=65.0%..67.8% H -> huge 32% bottom cushion above YouTube Shorts Related Video chip!)
        if is_drop and not is_build and t_sec >= (float(self.short_drop_sec) + 2.0):
            plat = str(self.cfg.get("short_platform", "yt_shorts")).lower()
            is_yt_cta = plat not in ("tiktok", "reels", "instagram")
            cta = "FULL TRACK + PYTHON CODE" if is_yt_cta else 'COMMENT "CODE" FOR GITHUB'
            f_cta = self._fit_font(cta, 27, panel_w - 86, self.mono_list)
            arrow_sp = 36 if is_yt_cta else 0
            cw = min(panel_w - 24, int(draw.textlength(cta, font=f_cta)) + 50 + arrow_sp)
            cx_cta = (pad_x + 12) if is_yt_cta else (pad_x + (panel_w - cw) // 2)
            cta_y = 1248
            cta_pulse = 0.5 + 0.5 * math.sin(t_sec * 4.0 * math.pi)
            is_volt_cta = (self.accent[1] > 170 and self.accent[0] < 230)
            if is_volt_cta:
                cta_bg = (int(164 + 34 * cta_pulse), int(238 + 17 * cta_pulse), int(12 + 20 * cta_pulse), 252)
                cta_outline = (240, 255, 210, 255)
                cta_fg = (8, 12, 16, 255)
            else:
                cta_bg = (255, int(68 + 38 * cta_pulse), int(28 + 14 * cta_pulse), 252)
                cta_outline = (255, 222, 130, 255)
                cta_fg = (255, 255, 255, 255)
            # Soft dark framing pill + outer vignette halo so CTA anchors cleanly over bright floor reflections!
            draw.rounded_rectangle([cx_cta - 22, cta_y - 16, cx_cta + cw + 22, cta_y + 70], radius=22, fill=(3, 5, 10, 170))
            draw.rounded_rectangle([cx_cta - 12, cta_y - 10, cx_cta + cw + 12, cta_y + 64], radius=16, fill=(4, 5, 10, 238))
            draw.rounded_rectangle([cx_cta, cta_y, cx_cta + cw, cta_y + 54], radius=11, fill=cta_bg, outline=cta_outline, width=3)
            if is_yt_cta:
                # Crisp straight-down `↓` arrow aligned cleanly with left margin pointing directly at YouTube Related Video chip!
                ax = cx_cta + 28
                draw.line([(ax, cta_y + 13), (ax, cta_y + 40)], fill=cta_fg, width=5)
                draw.line([(ax - 10, cta_y + 30), (ax, cta_y + 41), (ax + 10, cta_y + 30)], fill=cta_fg, width=5)
            draw.text((cx_cta + 24 + arrow_sp, cta_y + 11), cta, font=f_cta, fill=cta_fg)

        # Progress Bar cleanly separated 12px ABOVE the headline box (distinct dark track, NEVER flush on headline border!)
        prog = min(1.0, max(0.0, t_sec / max(0.1, total_sec)))
        draw.rounded_rectangle([pad_x, top_y + 46, pad_x + panel_w, top_y + 52], radius=3, fill=(52, 62, 86, 232))
        if prog > 0.002:
            draw.rounded_rectangle([pad_x, top_y + 46, pad_x + int(panel_w * prog), top_y + 52], radius=3, fill=(*theme_col, 255))
        return img

    def _rack_seq_label(self, live_layers: List[str], is_fakeout: bool, is_break: bool = False, kick_label: str | None = None) -> str:
        if is_fakeout:
            return "CUTOUT / FAKEOUT"
        if is_break:
            return "FILTER MODULATION (DRUMLESS)"
        k_lbl = kick_label or self.slot_labels["kick"]
        has_k = any(x in live_layers for x in ("kick", "raw_kick", "zaag_kick", "gated_zaag_kick", "steppe_war_kick", "steppe_gallop_kick"))
        has_s = any(x in live_layers for x in ("screech", "dombra", "acid", "hook", "lead"))
        has_a = any(x in live_layers for x in ("anthem", "kobyz", "supersaw", "chords"))
        has_d = any(x in live_layers for x in ("drums", "hats", "perc", "industrial_kit", "steppe_war_drums"))
        if has_k and has_a:
            return f"{k_lbl} / {self.slot_labels['lead']} SEQ"
        if has_k and has_s:
            return f"{k_lbl} / {self.slot_labels['acid']} SEQ"
        if has_k:
            return f"{k_lbl} / {self.slot_labels['bass']} SEQ"
        if has_s or has_a or has_d:
            return "BUILD / RIFF SEQ"
        return "FILTER MODULATION (DRUMLESS)"

    def _render_long_v2(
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
        """
        0xRAVE v6.0 Split-Telemetry HUD (16:9 Long):
          - Bottom-Left Code Console (x=44..1124, 1080x326): Enlarged 24px live Python DSP code,
            1-line educational dsp_note, ACTIVE rack modules, and 16-step sequencer.
          - Dedicated Bottom-Right Telemetry Card (x=1476..1876, 400x326): Enlarged Oscilloscope,
            32-band Log-FFT, and 4 dynamic rack meters (ZERO overlap with center 3D architecture!).
        """
        pad = 44
        pad_bottom = 78  # Clears YouTube hover scrub bar completely!
        # Trimmed 924px Code Console (48.1% W -> eliminates 35% right empty black void while keeping 23-24px code crisp!)
        bx, by, bw, bh = pad, self.h - pad_bottom - 326, 924, 326
        tx, ty, tw, th = self.w - pad - 408, by, 408, 326

        sec_name_raw = section.get("name", "LIVE")
        lname = sec_name_raw.lower()
        is_drop = float(section.get("energy", 0.9)) >= 0.96
        is_break = "break" in lname
        is_outro = "outro" in lname
        live_layers = self._active_layers_truth(bar, section, code_event)

        ev_c0 = code_event.get("cutoff_start")
        ev_c1 = code_event.get("cutoff_hz")
        if ev_c0 is not None and ev_c1 is not None:
            lo_c, hi_c = min(float(ev_c0), float(ev_c1)), max(float(ev_c0), float(ev_c1))
            disp_cut = float(np.clip(cutoff_hz, lo_c, hi_c))
        else:
            disp_cut = float(cutoff_hz)

        raw_lines = code_event.get("code_block") or [code_event.get("code_line", "render_step()")]
        dsp_note = str(code_event.get("dsp_note") or "").strip()
        code_joined = " ".join(raw_lines)
        is_switched = bool(code_event.get("switched")) or ("zaag" in code_joined.lower()) or ("gallop" in code_joined.lower())
        sw_mod = str(((self.cfg.get("rack") or {}).get("kick") or {}).get("switch_module") or "").lower()
        sw_kick_lbl = "HORDE KICK" if "gallop" in sw_mod else ("ZAAG KICK" if ("zaag" in sw_mod or not sw_mod) else sw_mod.replace("_", " ").upper()[:12])
        dyn_kick_lbl = sw_kick_lbl if (is_switched and not self.cfg.get("climax_badge")) else self.slot_labels["kick"]
        # Deterministic Slot 2 breakdown substitution (PIANO / KOPUZ) across Breakdown & Build 2 (ZERO slot jumping!)
        if "piano" in live_layers and "bass" not in live_layers:
            dyn_bass_lbl = "PIANO"
        elif "kopuz" in live_layers and "bass" not in live_layers:
            dyn_bass_lbl = "KOPUZ"
        else:
            dyn_bass_lbl = self.slot_labels["bass"]
        dyn_slot3_lbl = self.slot_labels["acid"]

        if is_break and ("sweep_lpf" not in code_joined):
            seq_label = "KOPUZ DRONE ENVELOPE (DRUMLESS)" if "kopuz" in code_joined else "AMBIENT PAD ENVELOPE (DRUMLESS)"
        else:
            seq_label = self._rack_seq_label(live_layers, is_fakeout, is_break=is_break, kick_label=dyn_kick_lbl)
        is_volt_theme = (self.accent[1] > 170 and self.accent[0] < 230)
        is_build_l = ("build" in lname or "surge" in lname) and (not is_drop)
        is_build2_l = is_build_l and ("2" in lname)
        is_long_overdrive = is_drop and is_switched and is_volt_theme
        is_steppe_overdrive = is_drop and is_switched and (not is_volt_theme)
        volt_build_col = (255, 206, 56)
        volt_build_pad = (212, 162, 36)
        # Thermal Palette Storytelling matching GLSL shader 1:1:
        #   - 0x002 Acid-Volt: Build 1 Amber -> Build 2 Violet -> Drop 1 Acid-Volt -> Drop 2 Plasma-Crimson!
        #   - 0x003 Steppe Gold: Intro/Build/Drop 1 Molten Gold -> Breakdown & Drop 2 Climax Electric Turkic Turquoise (#00E5D4)!
        if is_build2_l and is_volt_theme:
            non_drop_col = (214, 118, 255)
            non_drop_pad = (158, 72, 212)
        elif is_build2_l:
            non_drop_col = (255, 168, 48)
            non_drop_pad = (204, 122, 28)
        else:
            non_drop_col = (volt_build_col if is_build_l else self.secondary) if is_volt_theme else self.amber
            non_drop_pad = (volt_build_pad if is_build_l else (58, 178, 212)) if is_volt_theme else self.amber_pad
        if is_long_overdrive:
            theme_col = (255, 42, 118)
            theme_txt = (242, 255, 68)
            pad_inactive_col = (214, 48, 108)
        elif is_steppe_overdrive:
            # Sync Long Drop 2 Climax HUD directly to Electric Turkic Turquoise (#00E5D4) matching short_04_climax & 3D scene!
            theme_col = self.secondary
            theme_txt = self.secondary
            pad_inactive_col = (18, 168, 158)
        else:
            theme_col = self.ice_cyan if is_break else (self.accent if is_drop else non_drop_col)
            theme_txt = self.ice_cyan if is_break else (self.accent_text if is_drop else non_drop_col)
            pad_inactive_col = (72, 185, 195) if is_break else (self.crimson_pad if is_drop else non_drop_pad)

        cur_ct = tuple(raw_lines)
        if cur_ct != self._last_code_tuple:
            self._last_code_tuple = cur_ct
            self._code_change_t = t_sec
        cache_key = ("long_v2", sec_name_raw, cur_ct, dsp_note, tuple(live_layers), seq_label, is_drop, is_break, is_fakeout, dyn_kick_lbl, dyn_bass_lbl, dyn_slot3_lbl)

        if cache_key != self._cache_key or self._cached_static_img is None:
            base = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
            d = ImageDraw.Draw(base)
            track_id = self.cfg.get("track_id", "0x002")
            title = self.cfg.get("title", "UNTITLED").upper()

            # Top-Left Brand Card (matched 102px height to Top-Right Telemetry Card!)
            b_txt = f"0xRAVE // {track_id}"
            f_title = self._fit_font(title, 36, 540, self.disp_list)
            bw_left = int(max(d.textlength(b_txt, font=self.f_brand), d.textlength(title, font=f_title))) + 40
            bw_left = max(260, min(560, bw_left))
            d.rounded_rectangle([pad, pad, pad + bw_left, pad + 102], radius=10, fill=self.panel_bg, outline=(*theme_col, 224), width=2)
            d.text((pad + 20, pad + 15), b_txt, font=self.f_brand, fill=(*theme_txt, 255))
            d.text((pad + 20, pad + 48), title, font=f_title, fill=self.white)

            # Bottom-Left Code Console Card (enlarged 42px top header bar for crisp mobile-landscape readability!)
            d.rounded_rectangle([bx, by, bx + bw, by + bh], radius=12, fill=self.panel_bg, outline=(*theme_col, 238), width=2)
            d.rounded_rectangle([bx + 2, by + 2, bx + bw - 2, by + 42], radius=10, fill=(13, 16, 26, 248))
            d.line([(bx + 2, by + 42), (bx + bw - 2, by + 42)], fill=(*theme_col, 145), width=1)

            # Enlarged 24px live Python code spanning full console width (1030px -> >= 18px cap-height!)
            code_max_w = bw - 48
            longest_ln = (">>> " + max(raw_lines, key=len)) if raw_lines else ""
            f_code_use = self._fit_font(longest_ln, 24, code_max_w - 6, self.mono_list)
            formatted = _format_code_lines(raw_lines, f_code_use, code_max_w, d)[:3]
            for idx, cln in enumerate(formatted):
                _draw_syntax_line(d, bx + 26, by + 48 + idx * 34, cln, f_code_use, code_max_w, theme_col, is_break=is_break, is_drop=is_drop)

            # Consistent 4px vertical accent bar beside active `>>>` code lines across ALL sections!
            n_vis_lines = max(1, min(3, len(formatted)))
            d.rectangle([bx + 10, by + 48, bx + 15, by + 48 + n_vis_lines * 34 - 6], fill=(*theme_col, 235))

            # 1-Line Educational Python `#` DSP Note strip (clean borderless tinted strip + 3px left accent tick -> zero nested-box clutter!)
            if dsp_note:
                note_txt = f"# {dsp_note}"
                f_note = self._fit_font(note_txt, 22, bw - 44, self.mono_list)
                d.rounded_rectangle([bx + 18, by + 155, bx + bw - 18, by + 190], radius=5, fill=(14, 22, 36, 205))
                d.rectangle([bx + 18, by + 158, bx + 22, by + 187], fill=(*theme_col, 240))
                d.text((bx + 30, by + 159), note_txt, font=f_note, fill=(198, 244, 255, 255))

            # Active Rack Modules + Generous Breathing Space above SEQ (enlarged 20px!)
            mapped_all = [str(l).replace("_", " ").upper() for l in live_layers]
            if len(mapped_all) > 6:
                layers_main = "RACK: " + " · ".join(mapped_all[:6])
                layers_more = f" · +{len(mapped_all) - 6}"
            else:
                layers_main = "RACK: " + (" · ".join(mapped_all) if mapped_all else "SILENCE / TAIL")
                layers_more = ""
            f_lay = self._fit_font(layers_main + layers_more, 21, bw - 44, self.mono_list)
            d.text((bx + 20, by + 201), layers_main, font=f_lay, fill=self.white)
            if layers_more:
                d.text((bx + 20 + int(d.textlength(layers_main, font=f_lay)), by + 201), layers_more, font=f_lay, fill=self.muted)

            f_seq = _load_font(self.fonts_dir, self.mono_list, 21)
            d.text((bx + 20, by + 235), seq_label, font=f_seq, fill=(224, 232, 248, 255))

            # Dedicated Bottom-Right Telemetry Card (enlarged 20px headers for mobile-landscape legibility!)
            d.rounded_rectangle([tx, ty, tx + tw, ty + th], radius=12, fill=self.panel_bg, outline=(*theme_col, 238), width=2)
            d.rounded_rectangle([tx + 2, ty + 2, tx + tw - 2, ty + 36], radius=10, fill=(13, 16, 26, 248))
            d.line([(tx + 2, ty + 36), (tx + tw - 2, ty + 36)], fill=(*theme_col, 145), width=1)
            f_thdr = _load_font(self.fonts_dir, self.mono_list, 19)
            d.text((tx + 16, ty + 7), "LIVE TELEMETRY // RACK BUSES", font=f_thdr, fill=(*theme_txt, 255))
            f_tlbl = _load_font(self.fonts_dir, self.mono_list, 20)
            d.text((tx + 16, ty + 40), "OSCILLOSCOPE", font=f_tlbl, fill=(224, 234, 252, 252))
            d.text((tx + 16, ty + 129), "32-BAND LOG FFT", font=f_tlbl, fill=(224, 234, 252, 252))
            d.line([(tx + 16, ty + 224), (tx + tw - 16, ty + 224)], fill=(*theme_col, 105), width=1)

            # Bespoke Broadcast L-Corner Ticks on Top-Left, Bottom-Left & Bottom-Right panels
            for (px0, py0, px1, py1) in ((pad, pad, pad + bw_left, pad + 102), (bx, by, bx + bw, by + bh), (tx, ty, tx + tw, ty + th)):
                tk = 14
                d.line([(px0, py0 + tk), (px0, py0), (px0 + tk, py0)], fill=(255, 255, 255, 210), width=2)
                d.line([(px1 - tk, py0), (px1, py0), (px1, py0 + tk)], fill=(255, 255, 255, 210), width=2)
                d.line([(px0, py1 - tk), (px0, py1), (px0 + tk, py1)], fill=(255, 255, 255, 210), width=2)
                d.line([(px1 - tk, py1), (px1, py1), (px1, py1 - tk)], fill=(255, 255, 255, 210), width=2)

            self._cached_static_img = base
            self._cache_key = cache_key

        img = self._cached_static_img.copy()
        draw = ImageDraw.Draw(img)

        # Permanently visible LIVE EXEC badge inside the top header bar (ZERO line-1 REPL collision on any section!) + bright flash on code switches!
        eval_age = t_sec - self._code_change_t
        if 0.0 <= eval_age <= 1.80:
            eval_a = float(np.clip(1.0 - eval_age / 1.80, 0.0, 1.0))
            draw.rectangle([bx + 8, by + 46, bx + 16, by + 48 + max(1, min(3, len(raw_lines))) * 34 - 6], fill=(255, 255, 255, int(235 * eval_a)))
        f_ev = _load_font(self.fonts_dir, self.mono_list, 15)
        dot_on = (int(t_sec * 3.0) % 2 == 0)
        ev_pill = "LIVE EXEC ●" if dot_on else "LIVE EXEC ○"
        ev_w = int(draw.textlength("LIVE EXEC ●", font=f_ev)) + 16
        ev_bg = (*theme_col, 238) if (0.0 <= eval_age <= 1.2) else (18, 24, 38, 238)
        ev_fg = (8, 10, 14, 255) if (0.0 <= eval_age <= 1.2) else (*theme_txt, 255)
        draw.rounded_rectangle([bx + bw - ev_w - 14, by + 7, bx + bw - 14, by + 31], radius=5, fill=ev_bg, outline=(*theme_col, 210), width=1)
        draw.text((bx + bw - ev_w - 6, by + 10), ev_pill, font=f_ev, fill=ev_fg)

        # Truthful v6 Rack Kernel Header cleanly bounded left of LIVE EXEC badge (1:1 parity with executed REPL lines!)
        is_intro = (not is_drop) and (not is_break) and (not is_build_l) and (not is_outro)
        has_sweep_call = ("sweep_lpf" in code_joined)
        if is_fakeout:
            filt_info = "mode=CUTOUT_MUTE  kick=0  bass=0"
        elif is_outro and has_sweep_call:
            filt_info = f"mode=DJ_OUTRO_SWEEP  fc={int(round(disp_cut))}Hz"
        elif is_outro:
            filt_info = "mode=DJ_OUTRO_FADE  48kHz"
        elif is_intro and has_sweep_call:
            filt_info = f"mode=INTRO_SWEEP  fc={int(round(disp_cut))}Hz"
        elif "gated_zaag" in code_joined or "zaag" in code_joined:
            filt_info = "kick=GATED_ZAAG  anthem_oct=+1"
        elif "steppe_gallop" in code_joined:
            filt_info = "kick=HORDE_GALLOP  kobyz_oct=+1"
        elif has_sweep_call:
            filt_info = f"mode=SWEEP_LPF  fc={int(round(disp_cut))}Hz"
        elif is_break and "kopuz" in code_joined:
            filt_info = "mode=KOPUZ_VAULT  drone=49Hz"
        elif is_break:
            filt_info = "mode=BREAKDOWN_VAULT  48kHz"
        elif "dombra_pluck" in code_joined:
            filt_info = "mode=KARPLUS_DOMBRA  drone=D3"
        elif "kobyz_sybyzgy" in code_joined:
            kv = int(((self.cfg.get("rack") or {}).get("kobyz") or {}).get("voices", 7))
            filt_info = f"mode=KOBYZ_ANTHEM  voices={kv}"
        else:
            filt_info = "mode=RACK_MIX  48kHz"
        tid_slug = f"{str(self.cfg.get('track_id', '0x002')).lower()}_{str(self.cfg.get('title', 'brute_force')).lower().replace(' ', '_')}"
        ceil_db = float((self.cfg.get("mastering") or {}).get("ceiling_dbtp", -1.2))
        hdr_txt = f"tracks/track_{tid_slug}.py  # {filt_info}  ceil={ceil_db:.1f}dBTP"
        f_hdr = self._fit_font(hdr_txt, 21, bw - ev_w - 50, self.mono_list)
        draw.text((bx + 18, by + 9), hdr_txt, font=f_hdr, fill=(230, 240, 255, 255))

        # Top-Right Tabular Telemetry Pill (tight 508px width kills empty middle gap while preserving crisp tabular padding!)
        bpm = int(self.cfg.get("bpm", 152))
        raw_scale_clean = str(self.cfg.get("scale", "harmonic_minor")).replace("_", " ").upper()
        key_str = f"{self.cfg.get('key', 'E')} {raw_scale_clean}"
        lufs_val = mom_lufs if mom_lufs is not None else self.measured_qc.get("lufs", -8.8)
        lufs_lbl = "MOM" if mom_lufs is not None else "INT"
        pk_val = live_peak_db if live_peak_db is not None else self.measured_qc.get("true_peak_dbtp", -1.40)
        sec_label = sec_name_raw.replace("_", " ")
        top_r1_left = f"{bpm} BPM  |  {key_str}"
        top_r1_right = f"{lufs_lbl} {lufs_val:5.1f} LUFS"
        top_r2_left = f"BAR {bar + 1:02d}  //  {sec_label}"
        top_r2_right = f"TP {pk_val:5.1f} dBTP"
        rw = 508
        rx = self.w - pad - rw
        # High-opacity 93% obsidian telemetry scrim so bright 3D blocks in Drop 1/2 NEVER muddy text!
        draw.rounded_rectangle([rx, pad, rx + rw, pad + 102], radius=10, fill=(6, 7, 12, 238), outline=(*theme_col, 228), width=2)
        tk_r = 14
        draw.line([(rx, pad + tk_r), (rx, pad), (rx + tk_r, pad)], fill=(255, 255, 255, 210), width=2)
        draw.line([(rx + rw - tk_r, pad), (rx + rw, pad), (rx + rw, pad + tk_r)], fill=(255, 255, 255, 210), width=2)
        f_r1 = self._fit_font(top_r1_left + "    " + top_r1_right, 21, rw - 36, self.mono_list)
        f_r2 = self._fit_font(top_r2_left + "    " + top_r2_right, 19, rw - 36, self.mono_list)
        draw.text((rx + 18, pad + 15), top_r1_left, font=f_r1, fill=self.white)
        mom_w = int(draw.textlength(top_r1_right, font=f_r1))
        draw.text((rx + rw - 18 - mom_w, pad + 15), top_r1_right, font=f_r1, fill=self.white)
        draw.text((rx + 18, pad + 56), top_r2_left, font=f_r2, fill=(*theme_txt, 255))
        tp_w = int(draw.textlength(top_r2_right, font=f_r2))
        draw.text((rx + rw - 18 - tp_w, pad + 56), top_r2_right, font=f_r2, fill=(*theme_txt, 255))

        # Top Progress Bar
        prog = min(1.0, max(0.0, t_sec / max(0.1, total_sec)))
        draw.rounded_rectangle([pad, 16, self.w - pad, 22], radius=3, fill=(26, 30, 44, 210))
        if prog > 0.002:
            draw.rounded_rectangle([pad, 16, pad + int((self.w - 2 * pad) * prog), 22], radius=3, fill=(*theme_col, 255))

        # 16-Step Sequencer inside Bottom-Left Code Console (generous bottom cushion!)
        sx, sy = bx + 20, by + 268
        cell_w = (bw - 40 - 15 * 6) // 16
        show_steps = (seq_label != "FILTER MODULATION (DRUMLESS)")
        if not show_steps:
            mod_w = bw - 40
            draw.rounded_rectangle([sx, sy, sx + mod_w, sy + 32], radius=5, fill=(14, 22, 34, 232), outline=(*theme_col, 175), width=1)
            pts_m = []
            fc_n = float(np.clip((disp_cut - 200.0) / 2600.0, 0.08, 0.92))
            for i_m in range(48):
                u_m = i_m / 47.0
                xm = sx + 8 + u_m * (mod_w - 16)
                ym = sy + 16 - math.sin(u_m * 6.283 * 2.0 + t_sec * 3.0) * (7.2 + 4.8 * fc_n) - math.exp(-((u_m - fc_n) * 6.8) ** 2) * 12.5
                pts_m.append((xm, max(sy + 3, min(sy + 29, ym))))
            draw.line(pts_m, fill=(*theme_col, 248), width=3)
            px_m = int(sx + 8 + fc_n * (mod_w - 16))
            draw.ellipse([px_m - 5, sy + 11, px_m + 5, sy + 21], fill=(255, 255, 255, 255), outline=(*theme_col, 255), width=2)
        else:
            for s in range(16):
                cx = sx + s * (cell_w + 6)
                is_ph = (s == step)
                has_t = bool(active_steps[s]) if len(active_steps) == 16 else False
                if is_ph and has_t:
                    fill = (*theme_col, 255)
                elif has_t:
                    fill = (*pad_inactive_col, 238)
                else:
                    fill = (42, 49, 66, 228)
                draw.rounded_rectangle([cx, sy, cx + cell_w, sy + 32], radius=4, fill=fill, outline=(255, 255, 255, 255) if (is_ph and has_t) else None, width=3 if (is_ph and has_t) else 0)
                if is_ph and not has_t:
                    draw.rounded_rectangle([cx + 2, sy + 2, cx + cell_w - 2, sy + 30], radius=3, outline=(*theme_col, 255), width=2)

        # Bottom-Right Telemetry Card Dynamic Content: Enlarged Scope + 32-Band FFT + 4 Dynamic Rack Meters
        # On cutout/fakeout bars (`kick=0 bass=0`), suppress trailing 400ms sub-FFT bins (0..5) so FFT matches meters 100%!
        fft_disp = fft_bands
        if is_fakeout and fft_bands is not None and len(fft_bands) >= 6:
            fft_disp = np.asarray(fft_bands, dtype=np.float64).copy()
            fft_disp[:6] *= 0.04
        self._draw_oscilloscope(draw, tx + 16, ty + 64, tw - 32, 60, waveform, theme_col)
        draw.rounded_rectangle([tx + 16, ty + 153, tx + tw - 16, ty + 214], radius=6, fill=(11, 13, 22, 244), outline=(*theme_col, 155), width=1)
        self._draw_fft_mini(draw, tx + 24, ty + 158, tw - 48, 51, fft_disp, theme_col, boost=True)

        # 2x2 Strictly Layer-Gated Dynamic Rack Meters (100% ZERO fake-meter leakage when any rack module is absent!)
        layers_set = {str(x).lower() for x in live_layers}
        k_act = (not is_fakeout) and any(x in layers_set for x in ("kick", "raw_kick", "zaag_kick", "gated_zaag_kick", "steppe_war_kick", "steppe_gallop_kick"))
        b_act = (not is_fakeout) and any(x in layers_set for x in ("bass", "piano", "kopuz", "break"))
        a_act = any(x in layers_set for x in ("screech", "dombra", "acid", "hook"))
        l_act = any(x in layers_set for x in ("anthem", "kobyz", "lead", "supersaw"))
        meter_specs = [
            (dyn_kick_lbl, levels["kick"] if k_act else 0.0),
            (dyn_bass_lbl, levels["bass"] if b_act else 0.0),
            (dyn_slot3_lbl, levels["acid"] if a_act else 0.0),
            (self.slot_labels["lead"], levels["lead"] if l_act else 0.0),
        ]
        f_met = _load_font(self.fonts_dir, self.mono_list, 20)
        col_w = (tw - 44) // 2
        for idx, (m_label, val) in enumerate(meter_specs):
            row = idx // 2
            col = idx % 2
            mx = tx + 16 + col * (col_w + 12)
            my = ty + 229 + row * 45
            draw.text((mx, my), m_label, font=f_met, fill=(236, 244, 255, 255))
            bar_y = my + 26
            draw.rounded_rectangle([mx, bar_y, mx + col_w, bar_y + 13], radius=4, fill=(48, 56, 78, 240))
            fill_w = int(col_w * min(1.0, max(0.0, val)))
            if fill_w > 2:
                draw.rounded_rectangle([mx + 1, bar_y + 1, mx + max(6, fill_w), bar_y + 12], radius=3, fill=(*theme_col, 248))

        return img

    def _render_short_v2(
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
        """
        0xRAVE v6.0 Mobile-First 9:16 Short HUD (split_telemetry_v2):
          - Strict safe zone x=[96..896] (17.0% right clear, 32%+ bottom clear).
          - Enlarged 27-28px live Python code (>= 20px cap-height on mobile!).
          - Zero duplicate banner/header text, zero "0% AI AUDIO" repetition.
          - Closed 2px rounded-rectangle outline on inactive playhead steps (ZERO broken '=' glitch!).
          - Horizontally centered CTA pill inside x=[96..896].
        """
        pad_x = 76  # x=[76..900] (824px): 16.7% right clear (>15% safe-zone + phone crop buffer!)
        panel_w = 824
        top_y = 192  # Compact 10.0% H top -> generous breathing room above progress bar & hook!

        ev_c0 = code_event.get("cutoff_start")
        ev_c1 = code_event.get("cutoff_hz")
        if ev_c0 is not None and ev_c1 is not None:
            lo_c, hi_c = min(float(ev_c0), float(ev_c1)), max(float(ev_c0), float(ev_c1))
            disp_cut = float(np.clip(cutoff_hz, lo_c, hi_c))
        else:
            disp_cut = float(cutoff_hz)

        track_id = self.cfg.get("track_id", "0x002")
        bpm = int(self.cfg.get("bpm", 152))
        raw_scale_s = str(self.cfg.get("scale", "harmonic_minor")).replace("_", " ").upper()
        if raw_scale_s == "HARMONIC MINOR":
            raw_scale_s = "HARM. MINOR"
        key_str = f"{self.cfg.get('key', 'E')} {raw_scale_s}"
        sec_name_raw = section.get("name", "BUILD")
        sec_up = sec_name_raw.upper()
        is_drop = float(section.get("energy", 0.9)) >= 0.96
        is_build = ("LAYER_03" in sec_up or "BUILD" in sec_up) and not is_drop
        live_layers = self._active_layers_truth(bar, section, code_event)
        rem = max(0.0, float(self.short_drop_sec) - t_sec)
        n_secs = max(4, len(self.sections))

        # Dynamic non-redundant headlines + compact stage badges (ZERO duplicate phrases!)
        is_short_climax = (is_drop or "LAYER_04" in sec_up) and (t_sec >= float(self.short_climax_sec)) and bool(self.cfg.get("short_climax_title"))
        is_layer1 = (not is_drop) and (not is_build) and ("LAYER_01" in sec_up)
        sw_mod_s = str(((self.cfg.get("rack") or {}).get("kick") or {}).get("switch_module") or "").lower()
        sw_skick_lbl = "HORDE KICK" if "gallop" in sw_mod_s else ("ZAAG KICK" if ("zaag" in sw_mod_s or not sw_mod_s) else sw_mod_s.replace("_", " ").upper()[:12])
        dyn_skick = sw_skick_lbl if (is_short_climax and not self.cfg.get("climax_badge")) else self.slot_labels["kick"]
        n_stages = 5 if bool(self.cfg.get("short_climax_title")) else max(4, len(self.sections))
        if is_short_climax:
            hook_txt = str(self.cfg.get("short_climax_title"))
            layer_pill = f"STAGE {n_stages}/{n_stages} · OVERDRIVE"
        elif is_drop or "LAYER_04" in sec_up:
            hook_txt = str(self.cfg.get("short_drop_title") or "THE DROP HITS.\nZERO SAMPLES USED.")
            layer_pill = f"STAGE 4/{n_stages} · DROP"
        elif is_build:
            hook_txt = str(self.cfg.get("short_build_title") or "LAYER 3: SCREECH + RISER\n9-VOICE ANTHEM LOADING...")
            layer_pill = f"STAGE 3/{n_stages} · BUILDUP"
        elif "LAYER_02" in sec_up:
            hook_txt = str(self.cfg.get("short_layer2_title") or f"ADD {self.slot_labels['acid']} RIFF\n{key_str}")
            layer_pill = f"STAGE 2/{n_stages} · {self.slot_labels['acid']}"
        else:
            hook_txt = str(self.cfg.get("short_hook_title") or "NO ABLETON. NO SAMPLES.\nPURE PYTHON @ 152 BPM")
            layer_pill = f"STAGE 1/{n_stages} · {self.slot_labels['kick']}"

        raw_lines = code_event.get("code_block") or [code_event.get("code_line", "drop()")]
        dsp_note = str(code_event.get("dsp_note") or "").strip()
        hook_lines = [hl.strip() for hl in str(hook_txt).split("\n") if hl.strip()]
        # Generous breathing room below top progress bar + +10px bottom headline padding inside dark card!
        hl_box_top = top_y + 62
        hl_box_h = 114
        cy = hl_box_top + hl_box_h + 12
        ch = 342

        is_volt_accent = (self.accent[1] > 170 and self.accent[0] < 230)
        s_build_col = (255, 206, 56) if is_volt_accent else (255, 178, 42)
        s_build_pad = (212, 162, 36) if is_volt_accent else (206, 134, 26)
        s_l1_col = self.ice_cyan if is_volt_accent else (255, 196, 66)
        s_l1_pad = (68, 178, 205) if is_volt_accent else (210, 148, 34)
        # Cohesive Climax palette: Plasma-Crimson on Acid-Volt (`0x002`), Electric Turquoise on Golden Steppe (`0x003`)!
        climax_col = (255, 42, 118) if is_volt_accent else self.secondary
        theme_col = climax_col if is_short_climax else (self.accent if is_drop else (s_build_col if is_build else s_l1_col))
        theme_txt = (242, 255, 68) if (is_short_climax and is_volt_accent) else (self.secondary if is_short_climax else (self.accent_text if is_drop else (s_build_col if is_build else s_l1_col)))
        pad_inactive_col = (214, 48, 108) if (is_short_climax and is_volt_accent) else (self.secondary if is_short_climax else (self.crimson_pad if is_drop else (s_build_pad if is_build else s_l1_pad)))

        cache_key = ("short_v2", sec_name_raw, hook_txt, layer_pill, tuple(raw_lines), tuple(live_layers), is_drop, is_build, is_short_climax, is_layer1)

        if cache_key != self._cache_key or self._cached_static_img is None:
            base = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
            d = ImageDraw.Draw(base)

            title_s = self.cfg.get("title", "BRUTE FORCE").upper()
            brand_txt = f"0xRAVE // {track_id} · {title_s}"
            f_brand_s = _load_font(self.fonts_dir, self.mono_list, 19 if is_layer1 else 21)
            b_w = int(d.textlength(brand_txt, font=f_brand_s)) + 22
            pill_h = 34 if is_layer1 else 38
            d.rounded_rectangle([pad_x, top_y, pad_x + b_w, top_y + pill_h], radius=8, fill=(7, 8, 13, 185 if is_layer1 else 214), outline=(*theme_col, 155 if is_layer1 else 210), width=2)
            d.text((pad_x + 11, top_y + (6 if is_layer1 else 7)), brand_txt, font=f_brand_s, fill=(*theme_txt, 215 if is_layer1 else 255))

            drop_hl_col = (242, 255, 68, 255) if (is_short_climax and is_volt_accent) else ((*self.secondary, 255) if is_short_climax else ((*self.accent_text, 255) if is_volt_accent else (255, 198, 72, 255)))
            build_hl_col = (255, 206, 56, 255) if is_volt_accent else (255, 178, 48, 255)
            l1_hl_col = (112, 238, 255, 255) if is_volt_accent else (255, 202, 78, 255)
            accent_hl = drop_hl_col if is_drop else (build_hl_col if is_build else l1_hl_col)
            # Borderless obsidian gradient scrim behind hook headline (eliminates 4-box neon wireframe clutter & empty right voids!)
            d.rounded_rectangle([pad_x, hl_box_top, pad_x + panel_w, hl_box_top + hl_box_h], radius=12, fill=(4, 6, 12, 168))
            if len(hook_lines) >= 2:
                longest_hl = max(hook_lines[:2], key=len)
                f_h2 = self._fit_font(longest_hl, 50, panel_w - 56, self.disp_list)
                bb0 = d.textbbox((0, 0), hook_lines[0], font=f_h2)
                bb1 = d.textbbox((0, 0), hook_lines[1], font=f_h2)
                w0 = bb0[2] - bb0[0]
                w1 = bb1[2] - bb1[0]
                h0 = bb0[3] - bb0[1]
                h1 = bb1[3] - bb1[1]
                gap_h = 14
                y0_t = hl_box_top + (hl_box_h - (h0 + gap_h + h1)) // 2
                # Center both headline lines cleanly on HUD centerline x=488px (ZERO 30-40% empty right void!)
                x0_c = pad_x + (panel_w - w0) // 2
                x1_c = pad_x + (panel_w - w1) // 2
                d.text((x0_c, y0_t - bb0[1]), hook_lines[0], font=f_h2, fill=self.white, stroke_width=4, stroke_fill=(4, 6, 12, 252))
                d.text((x1_c, y0_t + h0 + gap_h - bb1[1]), hook_lines[1], font=f_h2, fill=accent_hl, stroke_width=4, stroke_fill=(4, 6, 12, 252))
            else:
                f_h = self._fit_font(hook_txt, 62, panel_w - 32, self.disp_list)
                bb_1 = d.textbbox((0, 0), hook_txt, font=f_h)
                hy_txt = hl_box_top + (hl_box_h - (bb_1[3] - bb_1[1])) // 2 - bb_1[1]
                hx_c = pad_x + (panel_w - (bb_1[2] - bb_1[0])) // 2
                d.text((hx_c, hy_txt), hook_txt, font=f_h, fill=self.white, stroke_width=4, stroke_fill=(4, 6, 12, 252))

            # Short Code Console Card (unified Electric Acid-Volt climax tint matching GLSL pillars!)
            d.rounded_rectangle([pad_x, cy, pad_x + panel_w, cy + ch], radius=14, fill=(6, 7, 12, 250), outline=(*theme_col, 242), width=2)
            if is_short_climax and is_volt_accent:
                hdr_bg = (52, 10, 30, 250)
                hdr_fg = (242, 255, 68, 255)
            elif is_short_climax and (not is_volt_accent):
                # Unified Electric Turquoise header matching STAGE 5/5 cyan climax theme!
                hdr_bg = (8, 30, 38, 250)
                hdr_fg = (128, 252, 246, 255)
            else:
                drop_hdr_bg = (max(14, int(self.accent[0] * 0.24)), max(16, int(self.accent[1] * 0.24)), max(14, int(self.accent[2] * 0.24)), 244)
                drop_hdr_fg = (*self.accent_text, 255) if is_volt_accent else (255, 214, 196, 255)
                build_hdr_bg = (14, 34, 44, 248) if is_volt_accent else (48, 26, 8, 248)
                build_hdr_fg = (168, 248, 255, 255) if is_volt_accent else (255, 192, 86, 255)
                hdr_bg = drop_hdr_bg if is_drop else (build_hdr_bg if is_build else (14, 26, 40, 248))
                hdr_fg = drop_hdr_fg if is_drop else (build_hdr_fg if is_build else (112, 236, 255, 255))
            d.rounded_rectangle([pad_x + 2, cy + 2, pad_x + panel_w - 2, cy + 46], radius=12, fill=hdr_bg)
            tid_slug_s = f"{str(track_id).lower()}_{title_s.lower().replace(' ', '_')}"
            # Exact real GitHub repo path enlarged for crisp mobile legibility!
            short_py_lbl = f"tracks/track_{tid_slug_s}.py"
            f_prov = self._fit_font(short_py_lbl, 20, 410, self.mono_list)
            prov_w = int(d.textlength(short_py_lbl, font=f_prov))
            f_lp = self._fit_font(layer_pill, 23, panel_w - prov_w - 44, self.mono_list)
            d.text((pad_x + 18, cy + 9), layer_pill, font=f_lp, fill=hdr_fg)
            d.text((pad_x + panel_w - 18 - prov_w, cy + 11), short_py_lbl, font=f_prov, fill=(224, 236, 252, 248))

            # Clean Mobile-Readable Python DSP Code with >=28px right inner margin & clean vertical separation above SEQ!
            longest_sln = (">>> " + max(raw_lines, key=len)) if raw_lines else ""
            code_inner_w = panel_w - 58
            f_scode_use = self._fit_font(longest_sln, 24, code_inner_w, self.mono_list)
            formatted = _format_code_lines(raw_lines, f_scode_use, code_inner_w, d)[:3]
            y_code_start = cy + (56 if len(formatted) <= 2 else 52)
            y_code_step = 42 if len(formatted) <= 2 else 36
            for idx, cln in enumerate(formatted):
                _draw_syntax_line(d, pad_x + 24, y_code_start + idx * y_code_step, cln, f_scode_use, code_inner_w, theme_col, is_drop=is_drop)

            # Left vertical accent bar terminated cleanly at line 3 baseline (ZERO collision with # DSP strip or SEQ!)
            n_f_s = max(1, min(3, len(formatted)))
            bar_bot_y = y_code_start + (n_f_s - 1) * y_code_step + 24
            d.rectangle([pad_x + 10, y_code_start, pad_x + 14, bar_bot_y], fill=(*theme_col, 235))

            # Crisp mobile-readable `# DSP` comment strip under Short REPL (enlarged 20px, bright #E2E8F0 contrast!)
            if dsp_note:
                snote_txt = f"# {dsp_note}"
                f_snote = self._fit_font(snote_txt, 20, panel_w - 44, self.mono_list)
                d.rounded_rectangle([pad_x + 16, cy + 160, pad_x + panel_w - 16, cy + 190], radius=5, fill=(14, 22, 36, 222))
                d.rectangle([pad_x + 16, cy + 162, pad_x + 20, cy + 188], fill=(*theme_col, 245))
                d.text((pad_x + 28, cy + 164), snote_txt, font=f_snote, fill=(226, 232, 240, 255))

            self._cached_static_img = base
            self._cache_key = cache_key

        img = self._cached_static_img.copy()
        draw = ImageDraw.Draw(img)
        cur_sct = tuple(raw_lines)
        if cur_sct != self._last_code_tuple:
            self._last_code_tuple = cur_sct
            self._code_change_t = t_sec
        s_eval_age = t_sec - self._code_change_t
        if 0.0 <= s_eval_age <= 1.25:
            s_a = float(np.clip(1.0 - s_eval_age / 1.25, 0.0, 1.0))
            draw.rectangle([pad_x + 9, cy + 52, pad_x + 15, cy + 148], fill=(255, 255, 255, int(230 * s_a)))

        # Balanced Top-Right DSP Pill across ALL 5 Short Stages (100% dynamic key/scale & genre module labels!)
        scode_joined = " ".join(raw_lines)
        scale_disp = str(self.cfg.get("scale", "harmonic_minor")).replace("harmonic_minor", "HARM MINOR").replace("_", " ").upper()
        key_short = f"{str(self.cfg.get('key', 'E')).upper()} {scale_disp}"
        sw_badge = str(self.cfg.get("climax_badge") or ("HORDE SWITCH" if "gallop" in sw_mod_s else "ZAAG SWITCH"))
        if is_layer1:
            stat_txt = f"{bpm} BPM · {key_short}"
        elif is_short_climax or "zaag" in scode_joined or "gallop" in scode_joined:
            stat_txt = f"{sw_badge} · {bpm} BPM"
        elif is_build:
            stat_txt = f"LPF {int(round(disp_cut))}Hz · {bpm} BPM"
        elif "supersaw" in scode_joined:
            stat_txt = f"9x SUPERSAW · {bpm} BPM"
        elif "kobyz" in scode_joined:
            stat_txt = f"KOBYZ + DOMBRA · {bpm} BPM"
        elif "dombra" in scode_joined:
            stat_txt = f"DOMBRA {int(round(disp_cut))}Hz"
        elif "screech" in scode_joined:
            stat_txt = f"SCREECH {int(round(disp_cut))}Hz"
        else:
            stat_txt = f"{key_short} · 48kHz"
        f_stat = _load_font(self.fonts_dir, self.mono_list, 18 if is_layer1 else 20)
        s_w = int(draw.textlength(stat_txt, font=f_stat)) + 22
        sx_stat = pad_x + panel_w - s_w
        st_outline = (*theme_col, 155 if is_layer1 else 225)
        st_fill = (*theme_txt, 215 if is_layer1 else 255)
        s_pill_h = 34 if is_layer1 else 38
        draw.rounded_rectangle([sx_stat, top_y, sx_stat + s_w, top_y + s_pill_h], radius=8, fill=(7, 8, 13, 185 if is_layer1 else 214), outline=st_outline, width=2)
        draw.text((sx_stat + 11, top_y + (6 if is_layer1 else 8)), stat_txt, font=f_stat, fill=st_fill)

        # Sequencer Label & 16-Step Bar (compact vertical fit inside ch=354)
        s_seq_lbl = self._rack_seq_label(live_layers, is_fakeout=False, kick_label=dyn_skick)
        y_seq_lbl = cy + 196
        f_sseq = _load_font(self.fonts_dir, self.mono_list, 22)
        draw.text((pad_x + 20, y_seq_lbl), s_seq_lbl, font=f_sseq, fill=(224, 232, 248, 255))

        sx, sy = pad_x + 20, y_seq_lbl + 32
        cell_w = (panel_w - 40 - 15 * 5) // 16
        show_short_seq = (s_seq_lbl != "FILTER MODULATION (DRUMLESS)")
        for s in range(16):
            cx = sx + s * (cell_w + 5)
            is_ph = (s == step)
            has_t = (bool(active_steps[s]) if len(active_steps) == 16 else False) if show_short_seq else False
            if is_ph and has_t:
                fill = (*theme_col, 255)
            elif has_t:
                fill = (*pad_inactive_col, 238)
            else:
                fill = (42, 49, 66, 228)
            draw.rounded_rectangle([cx, sy, cx + cell_w, sy + 22], radius=4, fill=fill, outline=(255, 255, 255, 255) if (is_ph and has_t) else None, width=3 if (is_ph and has_t) else 0)
            if is_ph and not has_t:
                draw.rounded_rectangle([cx + 1, sy + 1, cx + cell_w - 1, sy + 21], radius=3, outline=(246, 250, 255, 255), width=3)

        # Punchy 56px 16-Bar Log-FFT Strip (+3 dB/oct visual tilt so high-frequency bands stay energetic in Overdrive Climax!)
        inner_x = pad_x + 20
        inner_w = panel_w - 40
        osc_h = 56
        scope_y = sy + 30
        draw.rounded_rectangle([inner_x, scope_y, inner_x + inner_w, scope_y + osc_h], radius=6, fill=(11, 13, 22, 242), outline=(86, 98, 130, 235), width=1)
        fft_short = fft_bands
        if fft_bands is not None and len(fft_bands) >= 16:
            tilt_w = np.linspace(0.76, 1.85, len(fft_bands), dtype=np.float32)
            fft_short = np.clip(np.asarray(fft_bands, dtype=np.float32) * tilt_w, 0.0, 1.0)
        self._draw_fft_mini(draw, inner_x + 12, scope_y + 6, inner_w - 24, osc_h - 12, fft_short, theme_col, boost=True, n_bars=16)

        # Align bottom countdown/CTA pill cleanly with the upper HUD safe-zone centerline!
        axis_cx = (self.w // 2) if is_volt_accent else (pad_x + panel_w // 2)
        safe_right_x = pad_x + panel_w
        cd_y_slot = 1292 if not is_volt_accent else 1248
        if (not is_drop) and rem > 0.05:
            cd_txt = f">>> DROP IN {rem:.1f}s"
            f_cd = self._fit_font(cd_txt, 44, panel_w - 60, self.mono_list)
            cd_w = int(draw.textlength(cd_txt, font=f_cd))
            cd_box_w = cd_w + 52
            cd_box_x = min(safe_right_x - cd_box_w, max(pad_x, axis_cx - cd_box_w // 2))
            cd_x = cd_box_x + 26
            cd_y = cd_y_slot
            if is_build and is_volt_accent:
                cd_out = s_build_col
                cd_fg = (190, 255, 236, 255)
            elif rem <= 2.2 or not is_volt_accent:
                cd_out = theme_col
                cd_fg = (210, 255, 130, 255) if is_volt_accent else (255, 224, 128, 255)
            else:
                cd_out = (112, 238, 255)
                cd_fg = (186, 246, 255, 255)
            draw.rounded_rectangle([cd_box_x - 16, cd_y - 16, cd_box_x + cd_box_w + 16, cd_y + 68], radius=20, fill=(3, 5, 10, 196))
            draw.rounded_rectangle([cd_box_x, cd_y - 8, cd_box_x + cd_box_w, cd_y + 56], radius=12, fill=(8, 12, 20, 250), outline=(*cd_out, 255), width=3)
            draw.text((cd_x, cd_y + 2), cd_txt, font=f_cd, fill=cd_fg)

        rem_sw = max(0.0, float(self.short_climax_sec) - t_sec)
        if is_drop and (not is_short_climax) and rem_sw > 0.10 and bool(self.cfg.get("short_climax_title")):
            sw_txt = f">>> {self.cfg.get('climax_badge') or 'KICK SWITCH'} IN {rem_sw:.1f}s"
            f_sw = self._fit_font(sw_txt, 36, panel_w - 48, self.mono_list)
            sw_w = int(draw.textlength(sw_txt, font=f_sw))
            sw_box_w = sw_w + 48
            sw_box_x = min(safe_right_x - sw_box_w, max(pad_x, axis_cx - sw_box_w // 2))
            sw_y = cd_y_slot
            draw.rounded_rectangle([sw_box_x - 22, sw_y - 16, sw_box_x + sw_box_w + 22, sw_y + 68], radius=22, fill=(3, 5, 10, 205))
            draw.rounded_rectangle([sw_box_x - 12, sw_y - 10, sw_box_x + sw_box_w + 12, sw_y + 62], radius=16, fill=(4, 5, 10, 242))
            draw.rounded_rectangle([sw_box_x, sw_y, sw_box_x + sw_box_w, sw_y + 52], radius=11, fill=(10, 14, 22, 252), outline=(*self.accent, 255), width=3)
            sw_fg_col = (216, 255, 124, 255) if is_volt_accent else (255, 224, 128, 255)
            draw.text((sw_box_x + 24, sw_y + 8), sw_txt, font=f_sw, fill=sw_fg_col)

        # Post-Climax Exit CTA Pill (left-aligned for YT Shorts pointing directly at bottom-left Related Video tap zone, safely <75% H!)
        cta_ready_t = (float(self.short_climax_sec) + 1.0) if bool(self.cfg.get("short_climax_title")) else (float(self.short_drop_sec) + 2.0)
        if is_drop and not is_build and t_sec >= cta_ready_t:
            plat = str(self.cfg.get("short_platform", "yt_shorts")).lower()
            is_yt_cta = plat not in ("tiktok", "reels", "instagram")
            cta = "FULL TRACK + PYTHON CODE" if is_yt_cta else "4-BAR PYTHON CORE IN BIO"
            f_cta = self._fit_font(cta, 26, panel_w - 86, self.mono_list)
            arrow_sp = 36 if is_yt_cta else 0
            cw = min(panel_w - 24, int(draw.textlength(cta, font=f_cta)) + 54 + arrow_sp)
            cx_cta = pad_x if (is_yt_cta and not is_volt_accent) else min(safe_right_x - cw, max(pad_x, axis_cx - cw // 2))
            cta_y = 1332 if (is_yt_cta and not is_volt_accent) else cd_y_slot
            cta_pulse = 0.5 + 0.5 * math.sin(t_sec * 4.0 * math.pi)
            if is_short_climax and is_volt_accent:
                cta_bg = (255, int(224 + 16 * cta_pulse), int(12 + 24 * cta_pulse), 252)
                cta_outline = (255, 248, 200, 255)
                cta_fg = (8, 10, 14, 255)
            elif is_volt_accent:
                cta_bg = (int(172 + 34 * cta_pulse), int(242 + 13 * cta_pulse), int(14 + 22 * cta_pulse), 252)
                cta_outline = (244, 255, 218, 255)
                cta_fg = (8, 10, 14, 255)
            else:
                cta_bg = (255, int(68 + 38 * cta_pulse), int(28 + 14 * cta_pulse), 252)
                cta_outline = (255, 222, 130, 255)
                cta_fg = (10, 10, 13, 255)
            draw.rounded_rectangle([cx_cta - 22, cta_y - 16, cx_cta + cw + 22, cta_y + 70], radius=22, fill=(3, 5, 10, 170))
            draw.rounded_rectangle([cx_cta - 12, cta_y - 10, cx_cta + cw + 12, cta_y + 64], radius=16, fill=(4, 5, 10, 238))
            draw.rounded_rectangle([cx_cta, cta_y, cx_cta + cw, cta_y + 54], radius=11, fill=cta_bg, outline=cta_outline, width=3)
            if is_yt_cta:
                ax1, ay1 = cx_cta + 38, cta_y + 15
                ax0, ay0 = cx_cta + 19, cta_y + 37
                draw.line([(ax1, ay1), (ax0, ay0)], fill=cta_fg, width=5)
                draw.line([(ax0, ay0 - 13), (ax0, ay0), (ax0 + 13, ay0)], fill=cta_fg, width=5)
            draw.text((cx_cta + 24 + arrow_sp, cta_y + 11), cta, font=f_cta, fill=cta_fg)

        # Top Progress Bar with +10px breathing room above and +14px below before Hook Banner!
        prog = min(1.0, max(0.0, t_sec / max(0.1, total_sec)))
        draw.rounded_rectangle([pad_x, top_y + 48, pad_x + panel_w, top_y + 54], radius=3, fill=(52, 62, 86, 232))
        if prog > 0.002:
            draw.rounded_rectangle([pad_x, top_y + 48, pad_x + int(panel_w * prog), top_y + 54], radius=3, fill=(*theme_col, 255))
        return img
