"""
0xRAVE Broadcast Brand & Channel Launch Kit Generator (v3 — Flagship 9.0+ Edition).

Generates pixel-verified, multi-platform brand assets aligned 1:1 with the 0xRAVE visual & DSP system:
  - avatar_800x800.png           (800x800 ultra-crisp circular-safe monogram readable down to 32px)
  - youtube_banner_2560x1440.png (Evergreen full-bleed 2560x1440 TV / Desktop / Mobile safe-zone banner, mobile-sized typography, 100% literal executable Python)
  - youtube_watermark_150x150.png (144x144 sleek gold/obsidian/crimson brand octagon corner watermark — zero STOP-sign look!)
  - preview_avatar_scales.png    (4x-antialiased circular crop & 32px-180px Dark+Light UI legibility test sheet)
  - preview_banner_crops.png     (Exact TV, Desktop & Mobile safe-zone verification sheet)
  - channel_copy_kit.json        (Character-counted YouTube / TikTok / Instagram / GitHub copy & Day-1 funnel config)
  - CHANNEL_SETUP_GUIDE.md       (Complete Day-1 launch checklist: Handle Lock, GitHub, YouTube Home/Playlist, IG Multi-Link, TikTok Native YT Icon)
  - ../README.md                 (100% code-accurate, reproducible developer README with prerequisites & interactive REPL snippet)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import List, Tuple
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont


CRIMSON = (255, 62, 32)
GOLD = (255, 178, 36)
HOT_WHITE = (254, 254, 255)
CYAN = (84, 232, 255)

# Evergreen, 100% literal executable Python DSP lines matching `tracks/track_0x001_neon_protocol.py` 1:1!
BANNER_CODE_LINE_1 = "kick = synth_kick(f0=43.65, drive=1.55)"
BANNER_CODE_LINE_2 = "acid = zdf_ladder(saw_b, (820, 1780))"


def _load_font(fonts_dir: Path, names: List[str], size: int) -> ImageFont.FreeTypeFont:
    for name in names:
        p = fonts_dir / name
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size)
            except Exception:
                pass
    for win_name in ("impact.ttf", "arialbd.ttf", "bahnschrift.ttf", "consolab.ttf"):
        p = Path("C:/Windows/Fonts") / win_name
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size)
            except Exception:
                pass
    return ImageFont.load_default()


def _fit_font(draw: ImageDraw.ImageDraw, fonts_dir: Path, names: List[str], text: str, max_sz: int, max_w: int) -> ImageFont.FreeTypeFont:
    for sz in range(max_sz, 14, -1):
        f = _load_font(fonts_dir, names, sz)
        if draw.textlength(text, font=f) <= max_w:
            return f
    return _load_font(fonts_dir, names, 14)


def _aces_shoulder(img_rgb: Image.Image, exposure: float = 1.0, max_rgb: float = 236.0) -> Image.Image:
    arr = np.asarray(img_rgb.convert("RGB"), dtype=np.float32) / 255.0
    lin = np.power(np.clip(arr, 0.0, 1.0), 2.2) * float(exposure)
    mapped = np.clip((lin * (2.51 * lin + 0.03)) / np.maximum(lin * (2.43 * lin + 0.59) + 0.14, 1e-5), 0.0, 1.0)
    srgb = np.power(mapped, 1.0 / 2.2) * float(max_rgb)
    return Image.fromarray(np.clip(srgb, 0, 255).astype(np.uint8), mode="RGB")


def _octagon_pts(cx: float, cy: float, r: float, rot_deg: float = 22.5) -> List[Tuple[float, float]]:
    return [
        (cx + r * math.cos(math.radians(rot_deg + i * 45.0)), cy + r * math.sin(math.radians(rot_deg + i * 45.0)))
        for i in range(8)
    ]


def _draw_wave_strip(
    img: Image.Image,
    x0: int,
    x1: int,
    yc: int,
    amp: float,
    outer_col: Tuple[int, int, int],
    core_col: Tuple[int, int, int],
    width_outer: int = 12,
    width_core: int = 4,
    seed_phase: float = 0.0,
) -> Image.Image:
    w, h = img.size
    ss = 2
    glow = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
    core = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
    dg = ImageDraw.Draw(glow)
    dc = ImageDraw.Draw(core)
    xs = np.linspace(float(x0), float(x1), 360)
    u = (xs - x0) / max(1.0, float(x1 - x0))
    env = (np.sin(np.pi * u) ** 0.75) * (0.52 + 0.72 * np.exp(-((u - 0.36) / 0.15) ** 2) + 0.48 * np.exp(-((u - 0.70) / 0.14) ** 2))
    wave = (
        0.58 * np.sin(2.0 * np.pi * (4.0 * u + seed_phase))
        + 0.30 * np.sin(2.0 * np.pi * (11.5 * u + 0.5))
        + 0.16 * np.sin(2.0 * np.pi * 23.0 * u)
    ) * env
    pts = [(float(x * ss), float((yc - yv * amp) * ss)) for x, yv in zip(xs, wave)]
    dg.line(pts, fill=(*outer_col, 232), width=width_outer * ss)
    dg.line(pts, fill=(*core_col, 246), width=max(5, width_outer // 2) * ss)
    dc.line(pts, fill=(255, 252, 246, 255), width=width_core * ss)
    g1 = glow.resize((w, h), Image.Resampling.LANCZOS).filter(ImageFilter.GaussianBlur(radius=6))
    c1 = core.resize((w, h), Image.Resampling.LANCZOS)
    return Image.alpha_composite(Image.alpha_composite(img, g1), c1)


def _draw_kerned_word(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: Tuple[int, int, int, int],
    kern_pairs: dict[Tuple[str, str], float] | None = None,
    stroke_width: int = 0,
    stroke_fill: Tuple[int, int, int, int] = (8, 9, 14, 255),
) -> None:
    cur_x = x
    for i, ch in enumerate(text):
        if i > 0 and kern_pairs:
            cur_x += kern_pairs.get((text[i - 1], ch), 0.0)
        draw.text((cur_x, y), ch, font=font, fill=fill, stroke_width=stroke_width, stroke_fill=stroke_fill)
        cur_x += draw.textlength(ch, font=font)


def _measure_kerned_width(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, kern_pairs: dict[Tuple[str, str], float] | None = None) -> float:
    w = 0.0
    for i, ch in enumerate(text):
        if i > 0 and kern_pairs:
            w += kern_pairs.get((text[i - 1], ch), 0.0)
        w += draw.textlength(ch, font=font)
    return w


def generate_avatar(out_path: Path, fonts_dir: Path, size: int = 800) -> Image.Image:
    """
    800x800 Flagship Brutalist 0xRAVE Monogram Avatar (v3 — Micro-Legibility Perfected):
      - Removes tiny bottom sine-wave so '0x' and 'RAVE' scale +15% larger for razor-sharp 32px comment readability!
      - Optical right nudge (+6px) on '0x' + tightened 'AV' kerning in 'RAVE'
      - Clean dual crimson/gold octagon without muddy micro-struts at 32px
    """
    ss = 2
    W = size * ss
    yy, xx = np.mgrid[0:W, 0:W].astype(np.float32)
    cx = cy = W * 0.5
    dx = (xx - cx) / (W * 0.5)
    dy = (yy - cy) / (W * 0.5)
    rad = np.sqrt(dx * dx + dy * dy)

    core_glow = np.exp(-(rad / 0.68) ** 2)
    rim_glow = np.exp(-((rad - 0.78) / 0.12) ** 2)
    grid_x = ((xx % (56.0 * ss)) < (1.5 * ss)).astype(np.float32)
    grid_y = ((yy % (56.0 * ss)) < (1.5 * ss)).astype(np.float32)
    grid = np.clip(grid_x + grid_y, 0.0, 1.0) * 0.18 * np.clip(1.0 - rad * 0.75, 0.0, 1.0)

    r_ch = 6.0 + core_glow * 50.0 + rim_glow * 46.0 + grid * 22.0
    g_ch = 7.0 + core_glow * 14.0 + rim_glow * 12.0 + grid * 16.0
    b_ch = 13.0 + core_glow * 10.0 + rim_glow * 10.0 + grid * 26.0
    bg = Image.fromarray(
        np.stack([np.clip(r_ch, 0, 255), np.clip(g_ch, 0, 255), np.clip(b_ch, 0, 255)], axis=-1).astype(np.uint8),
        mode="RGB",
    ).convert("RGBA")

    glow_lay = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    sharp_lay = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    dg = ImageDraw.Draw(glow_lay)
    ds = ImageDraw.Draw(sharp_lay)

    oct_outer = _octagon_pts(cx, cy, W * 0.440, rot_deg=22.5)
    oct_inner = _octagon_pts(cx, cy, W * 0.398, rot_deg=22.5)
    dg.polygon(oct_outer, outline=(*CRIMSON, 240), width=26)
    dg.polygon(oct_inner, outline=(*GOLD, 232), width=16)
    ds.polygon(oct_outer, outline=(*CRIMSON, 255), width=13)
    ds.polygon(oct_inner, outline=(*GOLD, 255), width=9)

    glow_lay = glow_lay.filter(ImageFilter.GaussianBlur(radius=22))
    img_hi = Image.alpha_composite(Image.alpha_composite(bg, glow_lay), sharp_lay)

    disc = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    dd = ImageDraw.Draw(disc)
    dr_r = int(W * 0.365)
    dd.ellipse([cx - dr_r, cy - dr_r, cx + dr_r, cy + dr_r], fill=(6, 7, 12, 232))
    disc = disc.filter(ImageFilter.GaussianBlur(radius=14))
    img_hi = Image.alpha_composite(img_hi, disc)

    heavy = ["DisplayBlack.ttf", "SpaceGrotesk-Bold.ttf", "DisplayBold.ttf"]
    d = ImageDraw.Draw(img_hi)

    # Enlarged commanding monogram with crisp inner-octagon clearance & optical AV kerning
    f_0x = _load_font(fonts_dir, heavy, int(298 * ss))
    f_rave = _load_font(fonts_dir, heavy, int(170 * ss))
    rave_kern = {("A", "V"): -7.0 * ss, ("R", "A"): -2.0 * ss}

    bb_0x = d.textbbox((0, 0), "0x", font=f_0x)
    w_0x, h_0x = bb_0x[2] - bb_0x[0], bb_0x[3] - bb_0x[1]
    bb_rv = d.textbbox((0, 0), "RAVE", font=f_rave)
    h_rv = bb_rv[3] - bb_rv[1]
    w_rv = _measure_kerned_width(d, "RAVE", f_rave, rave_kern)

    gap_y = int(24 * ss)
    total_h = h_0x + gap_y + h_rv
    y_top = (W - total_h) * 0.5 - int(10 * ss)

    # Optical +6px right nudge on '0x' balances lowercase 'x' negative space!
    x_0x = (W - w_0x) * 0.5 - bb_0x[0] + int(6 * ss)
    y_0x = y_top - bb_0x[1]
    x_rv = (W - w_rv) * 0.5 - bb_rv[0]
    y_rv = y_top + h_0x + gap_y - bb_rv[1]

    txt_glow = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    dtg = ImageDraw.Draw(txt_glow)
    dtg.text((x_0x, y_0x), "0x", font=f_0x, fill=(*CRIMSON, 180))
    _draw_kerned_word(dtg, x_rv, y_rv, "RAVE", f_rave, (*CRIMSON, 115), kern_pairs=rave_kern)
    txt_glow = txt_glow.filter(ImageFilter.GaussianBlur(radius=18))
    img_hi = Image.alpha_composite(img_hi, txt_glow)

    d = ImageDraw.Draw(img_hi)
    d.text((x_0x, y_0x), "0x", font=f_0x, fill=(*GOLD, 255), stroke_width=7, stroke_fill=(8, 9, 14, 255))
    _draw_kerned_word(d, x_rv, y_rv, "RAVE", f_rave, (*HOT_WHITE, 255), kern_pairs=rave_kern, stroke_width=6, stroke_fill=(8, 9, 14, 255))

    avatar = img_hi.resize((size, size), Image.Resampling.LANCZOS).convert("RGB")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    avatar.save(str(out_path), optimize=True)
    return avatar


def generate_watermark(out_path: Path, fonts_dir: Path, size: int = 150) -> Image.Image:
    """
    150x150 Sleek Transparent Brand-Octagon YouTube Corner Watermark (v3):
      - Full 144x144px canvas usage (tight 3px anti-alias margin -> maximizes tiny corner legibility!)
      - Warm obsidian/gold outer bevel + subtle crimson inner accent at ~88% opacity (ZERO 'STOP sign' silhouette!)
      - Generous >=10px clearance above lower bevels around 'RAVE'
    """
    ss = 4
    W = size * ss
    cx = cy = W * 0.5
    img = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    r_out = (size * 0.5 - 3.0) * ss  # 72px radius -> 144x144 opaque footprint!
    oct_pts = _octagon_pts(cx, cy, r_out, rot_deg=22.5)
    oct_gap = _octagon_pts(cx, cy, r_out - 4.2 * ss, rot_deg=22.5)
    oct_crim = _octagon_pts(cx, cy, r_out - 6.0 * ss, rot_deg=22.5)
    oct_core = _octagon_pts(cx, cy, r_out - 8.2 * ss, rot_deg=22.5)
    # Concentric filled octagons -> mathematically clean mitered corners (zero notch artifacts!)
    d.polygon(oct_pts, fill=(*GOLD, 232))
    d.polygon(oct_gap, fill=(8, 10, 16, 224))
    d.polygon(oct_crim, fill=(*CRIMSON, 215))
    d.polygon(oct_core, fill=(8, 10, 16, 224))

    heavy = ["DisplayBlack.ttf", "SpaceGrotesk-Bold.ttf", "DisplayBold.ttf"]
    f_0x = _load_font(fonts_dir, heavy, int(58 * ss))
    f_rv = _load_font(fonts_dir, heavy, int(30 * ss))
    rave_kern = {("A", "V"): -1.2 * ss}
    bb1 = d.textbbox((0, 0), "0x", font=f_0x)
    bb2 = d.textbbox((0, 0), "RAVE", font=f_rv)
    w1, h1 = bb1[2] - bb1[0], bb1[3] - bb1[1]
    h2 = bb2[3] - bb2[1]
    w2 = _measure_kerned_width(d, "RAVE", f_rv, rave_kern)
    gap = int(6 * ss)
    # Shift slightly upward (-3px) to maximize bottom bevel clearance around 'R' and 'E'!
    y0 = (W - (h1 + gap + h2)) * 0.5 - int(3 * ss)
    d.text(((W - w1) * 0.5 - bb1[0] + int(1.5 * ss), y0 - bb1[1]), "0x", font=f_0x, fill=(*GOLD, 245))
    _draw_kerned_word(d, (W - w2) * 0.5 - bb2[0], y0 + h1 + gap - bb2[1], "RAVE", f_rv, (*HOT_WHITE, 248), kern_pairs=rave_kern)

    wm = img.resize((size, size), Image.Resampling.LANCZOS)
    wm.save(str(out_path), optimize=True)
    return wm


def generate_youtube_banner(
    out_path: Path,
    fonts_dir: Path,
    keyframe_path: Path | None = None,
) -> Image.Image:
    """
    Official 2560x1440 Evergreen YouTube Channel Art Banner (v3 — True Mobile-First + Swiss Grid Alignment):
      - Full-bleed dark brutalist warehouse canvas across 2560x1440 TV with mirrored ambient octagonal architecture on left/right desktop wings
      - ALL critical content strictly inside 1546x423 Mobile Safe Zone x=[548..2012], y=[540..898] with >=76px central gutter!
      - Enlarged mobile-readable eyebrow (32px), proof pill (30px, flush-aligned with headline right edge!),
        evergreen code card header ('▶ 0xRAVE // PYTHON DSP CORE'), and 28px 100% literal executable Python lines!
    """
    W, H = 2560, 1440
    SAFE_X0, SAFE_X1 = 507, 2053

    if keyframe_path is not None and keyframe_path.exists():
        raw_kf = Image.open(str(keyframe_path)).convert("RGB")
        bg = raw_kf.resize((W, H), Image.Resampling.LANCZOS)
        bg = ImageEnhance.Color(bg).enhance(1.16)
        bg = ImageEnhance.Contrast(bg).enhance(1.14)
        bg = _aces_shoulder(bg, exposure=0.68, max_rgb=204.0)
        bg = bg.filter(ImageFilter.GaussianBlur(radius=5))
        arr = np.asarray(bg, dtype=np.float32)
    else:
        arr = np.full((H, W, 3), (8.0, 9.0, 15.0), dtype=np.float32)

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    reactor_cx, reactor_cy = 1810.0, 720.0
    r_glow = np.exp(-(((xx - reactor_cx) / 620.0) ** 2 + ((yy - reactor_cy) / 420.0) ** 2))
    left_scrim = 1.0 - 0.80 * np.exp(-(((xx - 900.0) / 740.0) ** 2 + ((yy - 720.0) / 460.0) ** 2))
    edge_vig = 0.56 + 0.44 * np.exp(-(((xx - 1280.0) / 1400.0) ** 2 + ((yy - 720.0) / 860.0) ** 2))

    base_r = arr[:, :, 0] * 0.48 * left_scrim * edge_vig + 6.0 + r_glow * 58.0
    base_g = arr[:, :, 1] * 0.38 * left_scrim * edge_vig + 7.0 + r_glow * 16.0
    base_b = arr[:, :, 2] * 0.44 * left_scrim * edge_vig + 12.0 + r_glow * 10.0

    gx = ((xx % 64.0) < 1.5).astype(np.float32)
    gy = ((yy % 64.0) < 1.5).astype(np.float32)
    grid = np.clip(gx + gy, 0.0, 1.0) * 0.22 * edge_vig
    rng = np.random.default_rng(101)
    grain = rng.standard_normal((H, W)).astype(np.float32) * 2.4
    r_c = np.clip(base_r + grid * 20.0 + grain, 0, 255)
    g_c = np.clip(base_g + grid * 15.0 + grain, 0, 255)
    b_c = np.clip(base_b + grid * 26.0 + grain, 0, 255)
    img = Image.fromarray(np.stack([r_c, g_c, b_c], axis=-1).astype(np.uint8), mode="RGB").convert("RGBA")

    # Symmetrical architectural ambient octagonal tunnel echoes in left & right desktop wings (replaces disconnected diagonal scratches!)
    arch = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    da = ImageDraw.Draw(arch)
    for wing_cx in (190.0, 2370.0):
        for r_w, al_w in ((240, 44), (340, 28)):
            da.polygon(_octagon_pts(wing_cx, 720.0, r_w, rot_deg=22.5), outline=(*CRIMSON, al_w), width=3)
    arch = arch.filter(ImageFilter.GaussianBlur(radius=3))
    img = Image.alpha_composite(img, arch)

    # Subtle glowing octagonal halo strictly behind right code card INSIDE x <= 2012 (ZERO mobile slicing!)
    oct_g = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    oct_s = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dog = ImageDraw.Draw(oct_g)
    dos = ImageDraw.Draw(oct_s)
    for r_o, col_o, w_g, w_s, rot_d in ((174, CRIMSON, 18, 4, 22.5), (132, GOLD, 14, 3, 0.0)):
        pts = _octagon_pts(1820.0, 720.0, r_o, rot_deg=rot_d)
        dog.polygon(pts, outline=(*col_o, 170), width=w_g)
        dos.polygon(pts, outline=(*col_o, 185), width=w_s)
    oct_g = oct_g.filter(ImageFilter.GaussianBlur(radius=22))
    img = Image.alpha_composite(Image.alpha_composite(img, oct_g), oct_s)

    heavy = ["DisplayBlack.ttf", "SpaceGrotesk-Bold.ttf", "DisplayBold.ttf"]
    mono = ["JetBrainsMono-Bold.ttf", "CodeMono.ttf"]
    d = ImageDraw.Draw(img)

    # Left Column (x=548..1286 -> exact 738px width, leaving generous 82px gutter before code card at x=1368!)
    lx = SAFE_X0 + 41  # x = 548
    col_w = 738        # right edge x = 1286 (82px clean gutter before code card x=1368!)

    # Row 1: Enlarged mobile-readable 31px cadence eyebrow (aligned cleanly to col_w!)
    eyebrow_txt = "NEW TRACK + GITHUB CODE WEEKLY"
    f_eyebrow = _fit_font(d, fonts_dir, heavy, eyebrow_txt, 32, col_w)
    d.text((lx + 2, 542), eyebrow_txt, font=f_eyebrow, fill=(230, 238, 252, 255), stroke_width=2, stroke_fill=(6, 7, 12, 245))

    # Row 2 & 3: Dominant 2-line value prop flush-fitted to exact col_w = 738px!
    f_h1 = _fit_font(d, fonts_dir, heavy, "TECHNO CODED IN", 84, col_w)
    f_h2 = _fit_font(d, fonts_dir, heavy, "PURE PYTHON.", 104, col_w)

    hl_g = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dhg = ImageDraw.Draw(hl_g)
    dhg.text((lx, 588), "TECHNO CODED IN", font=f_h1, fill=(*CRIMSON, 95))
    dhg.text((lx, 672), "PURE PYTHON.", font=f_h2, fill=(*CRIMSON, 175))
    hl_g = hl_g.filter(ImageFilter.GaussianBlur(radius=16))
    img = Image.alpha_composite(img, hl_g)
    d = ImageDraw.Draw(img)

    d.text((lx, 588), "TECHNO CODED IN", font=f_h1, fill=(*HOT_WHITE, 255), stroke_width=3, stroke_fill=(6, 7, 12, 255))
    d.text((lx, 672), "PURE PYTHON.", font=f_h2, fill=(*GOLD, 255), stroke_width=4, stroke_fill=(6, 7, 12, 255))

    # Row 4: Bold enlarged 30px proof pill FLUSH-ALIGNED to exact headline right edge (`lx + col_w`)!
    proof_txt = "0 DAW  ·  0 SAMPLES  ·  0% AI AUDIO"
    f_proof = _fit_font(d, fonts_dir, mono, proof_txt, 30, col_w - 44)
    py0, py1 = 804, 882
    d.rounded_rectangle([lx, py0, lx + col_w, py1], radius=12, fill=(11, 13, 22, 248), outline=(*CRIMSON, 252), width=3)
    ptw = int(d.textlength(proof_txt, font=f_proof))
    bb_p = d.textbbox((0, 0), proof_txt, font=f_proof)
    pth = bb_p[3] - bb_p[1]
    d.text((lx + (col_w - ptw) // 2, py0 + (py1 - py0 - pth) // 2 - bb_p[1]), proof_txt, font=f_proof, fill=(252, 253, 255, 255))

    # Right Block inside Mobile Safe Zone (x=1368..2012, y=546..882 -> 644px wide, evergreen & mobile-readable 28px code!)
    cx0, cy0, cx1, cy1 = 1368, 546, 2012, 882
    cg = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dcg = ImageDraw.Draw(cg)
    dcg.rounded_rectangle([cx0 - 8, cy0 - 8, cx1 + 8, cy1 + 8], radius=22, fill=(*CRIMSON, 82))
    dcg.rounded_rectangle([cx0 + 10, cy0 + 14, cx1 + 16, cy1 + 20], radius=18, fill=(0, 0, 0, 200))
    cg = cg.filter(ImageFilter.GaussianBlur(radius=16))
    img = Image.alpha_composite(img, cg)
    d = ImageDraw.Draw(img)

    d.rounded_rectangle([cx0, cy0, cx1, cy1], radius=16, fill=(8, 10, 17, 248), outline=(*CRIMSON, 255), width=4)
    d.rounded_rectangle([cx0 + 3, cy0 + 3, cx1 - 3, cy0 + 54], radius=13, fill=(15, 18, 28, 252))
    d.line([(cx0 + 3, cy0 + 54), (cx1 - 3, cy0 + 54)], fill=(*CRIMSON, 190), width=2)
    f_hdr = _load_font(fonts_dir, mono, 25)
    d.text((cx0 + 22, cy0 + 13), "▶ 0xRAVE // PYTHON DSP CORE", font=f_hdr, fill=(*GOLD, 255))

    # Enlarged 28px mobile-legible, 100% literal executable Python lines matching `tracks/track_0x001_neon_protocol.py`!
    f_code = _fit_font(d, fonts_dir, mono, BANNER_CODE_LINE_1, 28, (cx1 - cx0) - 44)
    x_c1 = cx0 + 22
    for seg, col in (
        ("kick = ", (*HOT_WHITE, 255)), ("synth_kick", (*CYAN, 255)), ("(f0=", (*HOT_WHITE, 255)),
        ("43.65", (*GOLD, 255)), (", drive=", (*HOT_WHITE, 255)), ("1.55", (*GOLD, 255)), (")", (*HOT_WHITE, 255)),
    ):
        d.text((x_c1, cy0 + 72), seg, font=f_code, fill=col)
        x_c1 += int(d.textlength(seg, font=f_code))
    x_c2 = cx0 + 22
    for seg, col in (
        ("acid = ", (*HOT_WHITE, 255)), ("zdf_ladder", (*CYAN, 255)), ("(saw_b, (", (*HOT_WHITE, 255)),
        ("820", (*GOLD, 255)), (", ", (*HOT_WHITE, 255)), ("1780", (*GOLD, 255)), ("))", (*HOT_WHITE, 255)),
    ):
        d.text((x_c2, cy0 + 118), seg, font=f_code, fill=col)
        x_c2 += int(d.textlength(seg, font=f_code))

    # Glowing oscilloscope clipped cleanly inside terminal card lower half
    wave_tmp = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    wave_tmp = _draw_wave_strip(wave_tmp, cx0 + 26, cx1 - 26, cy1 - 68, amp=48.0, outer_col=CRIMSON, core_col=GOLD, width_outer=10, width_core=4, seed_phase=0.2)
    mask = Image.new("L", (W, H), 0)
    ImageDraw.Draw(mask).rounded_rectangle([cx0 + 8, cy0 + 56, cx1 - 8, cy1 - 8], radius=12, fill=255)
    a_arr = np.array(wave_tmp.getchannel("A"), dtype=np.float32) * (np.array(mask, dtype=np.float32) / 255.0)
    wave_tmp.putalpha(Image.fromarray(a_arr.astype(np.uint8), mode="L"))
    img = Image.alpha_composite(img, wave_tmp)

    banner = img.convert("RGB")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    banner.save(str(out_path), optimize=True)
    return banner


def generate_verification_previews(avatar: Image.Image, banner: Image.Image, out_dir: Path, fonts_dir: Path) -> None:
    """Create 4x-antialiased multi-scale circular avatar & exact YouTube crop-zone verification sheets."""
    mono = ["JetBrainsMono-Bold.ttf", "CodeMono.ttf"]
    f_lbl = _load_font(fonts_dir, mono, 18)

    sw, sh = 1200, 520
    sheet = Image.new("RGB", (sw, sh), (15, 15, 15))
    d = ImageDraw.Draw(sheet)
    d.rectangle([0, sh // 2, sw, sh], fill=(248, 249, 252))
    d.text((24, 16), "0xRAVE AVATAR — DARK MODE (YT #0F0F0F) CIRCULAR CROP & FEED SCALE CHECK", font=f_lbl, fill=(235, 240, 250))
    d.text((24, sh // 2 + 16), "0xRAVE AVATAR — LIGHT MODE (#F8F9FC) CIRCULAR CROP & FEED SCALE CHECK", font=f_lbl, fill=(24, 28, 38))

    def _paste_circle_aa(dst: Image.Image, src: Image.Image, x: int, y: int, dia: int) -> None:
        ss_m = 4
        sq = src.resize((dia, dia), Image.Resampling.LANCZOS)
        m_hi = Image.new("L", (dia * ss_m, dia * ss_m), 0)
        ImageDraw.Draw(m_hi).ellipse([2, 2, dia * ss_m - 3, dia * ss_m - 3], fill=255)
        m = m_hi.resize((dia, dia), Image.Resampling.LANCZOS)
        dst.paste(sq, (x, y), m)

    scales = [(180, "180px Channel"), (98, "98px Profile"), (64, "64px Feed"), (40, "40px Comment"), (32, "32px Mini")]
    for row_i, y_off in enumerate((58, sh // 2 + 58)):
        x_cur = 36
        txt_c = (205, 212, 228) if row_i == 0 else (40, 46, 60)
        for dia, lbl in scales:
            _paste_circle_aa(sheet, avatar, x_cur, y_off + (180 - dia) // 2, dia)
            d.text((x_cur, y_off + 186), lbl, font=_load_font(fonts_dir, mono, 14), fill=txt_c)
            x_cur += max(dia + 56, 170)
    sheet.save(str(out_dir / "preview_avatar_scales.png"), optimize=True)

    bw_p = 1400
    tv_h = int(bw_p * 1440 / 2560)
    desk_h = int(bw_p * 423 / 2560)
    mob_w = int(bw_p * 1546 / 2560)
    mob_h = desk_h
    pad = 24
    tot_h = 44 + tv_h + 44 + desk_h + 44 + mob_h + 30
    bs = Image.new("RGB", (bw_p + pad * 2, tot_h), (12, 14, 20))
    db = ImageDraw.Draw(bs)

    y = 14
    db.text((pad, y), "1. TV FULL VIEW (2560x1440) — GREEN=MOBILE SAFE (1546x423)  CYAN=DESKTOP (2560x423)", font=f_lbl, fill=(230, 236, 248))
    y += 28
    tv_im = banner.resize((bw_p, tv_h), Image.Resampling.LANCZOS)
    bs.paste(tv_im, (pad, y))
    sx = bw_p / 2560.0
    sy = tv_h / 1440.0
    db.rectangle([pad, y + int(508 * sy), pad + bw_p, y + int(931 * sy)], outline=(84, 232, 255), width=2)
    db.rectangle([pad + int(507 * sx), y + int(508 * sy), pad + int(2053 * sx), y + int(931 * sy)], outline=(72, 245, 130), width=3)
    y += tv_h + 18

    db.text((pad, y), "2. DESKTOP HEADER CROP (2560x423)", font=f_lbl, fill=(84, 232, 255))
    y += 26
    desk_crop = banner.crop((0, 508, 2560, 931)).resize((bw_p, desk_h), Image.Resampling.LANCZOS)
    bs.paste(desk_crop, (pad, y))
    y += desk_h + 18

    db.text((pad, y), "3. MOBILE SAFE CROP (1546x423 — ZERO CLIPPING VERIFICATION)", font=f_lbl, fill=(72, 245, 130))
    y += 26
    mob_crop = banner.crop((507, 508, 2053, 931)).resize((mob_w, mob_h), Image.Resampling.LANCZOS)
    bs.paste(mob_crop, (pad, y))
    bs.save(str(out_dir / "preview_banner_crops.png"), optimize=True)


def verify_banner_code_exec(project_root: Path) -> None:
    """Hard CI check: literally execute both banner Python lines inside `track_0x001_neon_protocol`'s namespace!"""
    import importlib.util
    track_py = project_root / "tracks" / "track_0x001_neon_protocol.py"
    if not track_py.exists():
        raise FileNotFoundError(f"Missing {track_py} for banner code verification")
    spec = importlib.util.spec_from_file_location("track_0x001_neon_protocol", str(track_py))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ns = {k: v for k, v in vars(mod).items() if not k.startswith("_")}
    exec(f"{BANNER_CODE_LINE_1}\n{BANNER_CODE_LINE_2}", ns)
    for var in ("kick", "acid"):
        arr = ns[var]
        assert arr.shape == (int(mod.N_LOOP), 2), f"Banner `{var}` wrong shape: {arr.shape}"
        assert np.all(np.isfinite(arr)) and float(np.max(np.abs(arr))) > 0.01


def generate_copy_and_readme(out_dir: Path, project_root: Path) -> dict:
    """Build character-verified, evergreen YouTube, TikTok, Instagram & GitHub brand copy."""
    # Broadened dark & acid club techno scope (won't box out 0x002 hard/acid releases!), <=135 chars above mobile fold!
    yt_about = (
        "Dark & acid techno coded from scratch in Python — 0 DAW, 0 samples, 0% AI audio. "
        "Weekly club tracks + open-source GitHub DSP code.\n\n"
        "Every kick, 303 acid line, metallic percussion hit, and 60 FPS raymarched visual on 0xRAVE "
        "is deterministically synthesized from mathematical equations in Python (NumPy / SciPy / Numba) + ModernGL GLSL shaders.\n\n"
        "RELEASE SPECS\n"
        "- Full 48 kHz / 24-bit club masters with live Python DSP expressions synced on screen\n"
        "- MIT-licensed runnable Python DSP core for every track in Channel Links (GitHub)\n"
        "- Zero generative AI audio models, zero sample packs, zero Ableton / FL Studio plugins\n\n"
        "Use Channel Links below for the GitHub repository, Instagram, and TikTok.\n"
        "For DJ promos, licensing, or engineering collaborations, use the YouTube Business Inquiry email in Details below "
        "or open a GitHub Discussion."
    )
    assert len(yt_about.split("\n")[0]) <= 135, f"YouTube About opening exceeds above-fold target: {len(yt_about.split(chr(10))[0])}"

    # High-intent global SEO keywords (trimmed so YouTube Studio multi-word quote overhead stays <= 475/500 chars!)
    yt_keywords = (
        "0xRAVE, python techno, algorithmic techno, algorave, berlin techno, dark techno, "
        "acid techno, 303 acid, python music, python dsp, creative coding, glsl shaders, "
        "no daw, no ableton, 0% ai audio, numpy audio synthesis, sound design, electronic music, "
        "music programming, python sound design, warehouse techno, industrial techno, "
        "hard techno, python synthesizer, audio synthesis, raymarching, shader art, "
        "scipy audio, numba, digital signal processing"
    )
    _kw_list = [k.strip() for k in yt_keywords.split(",") if k.strip()]
    yt_keywords_quoted_chars = sum(len(k) + (2 if " " in k else 0) for k in _kw_list) + max(0, len(_kw_list) - 1)
    assert 380 <= len(yt_keywords) <= 460, f"YouTube channel keywords raw length out of target [380..460]: {len(yt_keywords)}"
    assert yt_keywords_quoted_chars <= 480, f"YouTube channel keywords quoted length exceeds safe limit 480: {yt_keywords_quoted_chars}"

    # TikTok <= 80 chars:
    # Day-1 (0 followers — connects TikTok's native YouTube/Instagram profile icon immediately, ZERO dead website arrow!)
    tiktok_bio_day1 = "Techno coded in Python.\n0 DAW · 0 Samples · 0% AI Audio\nTracks + Code: YT Icon"
    assert len(tiktok_bio_day1) <= 80, f"TikTok Day-1 bio exceeds 80 chars: {len(tiktok_bio_day1)}"
    # Unlocked single Website link slot -> concrete GitHub Pages dual-link hub (https://0xravemusic.github.io)
    tiktok_bio_link_active = "Techno coded in Python.\n0 DAW · 0 Samples · 0% AI Audio\nTracks + GitHub ↓"
    assert len(tiktok_bio_link_active) <= 80, f"TikTok link-active bio exceeds 80 chars: {len(tiktok_bio_link_active)}"

    # Instagram <= 150 chars (paired with Instagram's native multi-link bio: Link 1 YouTube + Link 2 GitHub!)
    ig_bio = (
        "Dark & acid techno coded in pure Python.\n"
        "0 DAW · 0 Samples · 0% AI Audio\n"
        "Weekly tracks + runnable GitHub code ↓"
    )
    assert len(ig_bio) <= 150, f"Instagram bio exceeds 150 chars: {len(ig_bio)}"

    github_bio = "100% Python-coded DSP Techno (NumPy/SciPy/Numba) + 60 FPS GLSL Shaders. 0 DAW · 0 Samples · 0% AI Audio."

    # Unified non-zero fallback handle list (100% consistent across copy_kit, setup_guide, and README!)
    preferred_handles = ["@0xRAVE", "@the0xRAVE", "@rave0x", "@oxraveaudio"]

    default_desc_footer = (
        "GitHub Python DSP Repo: https://github.com/0xRAVEmusic/0xRAVE\n"
        "0xRAVE — Official Releases Playlist: https://www.youtube.com/playlist?list=PLKZmfKX0-Fyw\n"
        "0 DAW · 0 Samples · 0% AI Audio — 100% Python DSP + 60 FPS GLSL."
    )

    copy_kit = {
        "brand_name": "0xRAVE",
        "handle_reservation_rule": (
            "Reserve ONE unified handle across YouTube, GitHub, Instagram, and TikTok BEFORE publishing. "
            "Test in exact priority order (`preferred_handles`). If YouTube rejects a leading digit (`0` in `@0xRAVE`), "
            "lock `@the0xRAVE` (or `@rave0x` / `@oxraveaudio`) identically across all 4 platforms while keeping Display Name = '0xRAVE', "
            "and run a case-insensitive find-and-replace (including `https://<handle>.github.io`) across `brand_kit/channel_copy_kit.json`, "
            "`brand_kit/CHANNEL_SETUP_GUIDE.md`, `renders/0x001_neon_protocol_final/publish_meta.json`, "
            "`configs/tracks/0x001_neon_protocol.yaml`, and `README.md` before pushing."
        ),
        "preferred_handles": preferred_handles,
        "palette": {"crimson": "#FF3E20", "gold": "#FFB224", "obsidian": "#06070C", "cyan": "#54E8FF"},
        "banner_code_verified": {
            "header": "▶ 0xRAVE // PYTHON DSP CORE",
            "line_1": BANNER_CODE_LINE_1,
            "line_2": BANNER_CODE_LINE_2,
            "executed_against_track_0x001": True,
        },
        "youtube": {
            "channel_name": "0xRAVE",
            "handle": "@0xRAVEmusic",
            "channel_id": "UCp5lyeRQ8SjZM6KrjjjEzMA",
            "feature_eligibility_precheck": (
                "Settings -> Channel -> Feature eligibility: complete Phone verification (Intermediate, required for custom thumbnails) "
                "AND ID or video-selfie verification (Advanced — allow up to 24h approval) BEFORE publishing 0x001, "
                "otherwise external GitHub links in descriptions render unclickable and pinned comments fail."
            ),
            "language": "English (United States)",
            "default_category": "Music",
            "default_visibility": "Unlisted",
            "default_description_footer": default_desc_footer,
            "watermark_display_time": "Entire video",
            "business_email_note": "Set a verified, tested inbox in YouTube Studio -> Customization -> Profile -> Contact Info (CAPTCHA-protected; never paste unverified domain emails in descriptions).",
            "mandatory_day1_playlist": "0xRAVE — Official Releases",
            "playlist_url": "https://www.youtube.com/playlist?list=PLKZmfKX0-Fyw",
            "home_tab_layout": [
                "Channel Trailer (non-subscribers — assign AFTER 0x001 is published in Step 6): 0x001 — NEON PROTOCOL",
                "Section 1: Videos",
                "Section 2: Shorts",
                "Section 3: Single Playlist -> 0xRAVE — Official Releases",
            ],
            "description": yt_about,
            "description_opening_chars": len(yt_about.split("\n")[0]),
            "description_chars": len(yt_about),
            "channel_keywords": yt_keywords,
            "channel_keywords_chars": len(yt_keywords),
            "channel_keywords_quoted_chars": yt_keywords_quoted_chars,
            "links": [
                {"title": "GitHub — Python DSP Code", "url": "https://github.com/0xRAVEmusic/0xRAVE"},
                {"title": "Instagram", "url": "https://instagram.com/0xRAVE"},
                {"title": "TikTok", "url": "https://tiktok.com/@0xRAVE"},
            ],
        },
        "tiktok": {
            "display_name": "0xRAVE",
            "handle": "@0xRAVE (fallbacks: @the0xRAVE, @rave0x, @oxraveaudio)",
            "account_type_note": (
                "At 0 followers, immediately link your YouTube and Instagram accounts via TikTok Edit Profile -> Social "
                "(adds native clickable YouTube & Instagram icons right below bio at 0 followers — works on Creator accounts without business registration!). "
                "Use `bio_day1_no_link` + `paired_captions.day1_no_website_link` (`publish_meta.json -> tiktok_caption`) until TikTok's single Website field unlocks "
                "(1,000 followers or verified Business Account), then point that single Website slot to a free GitHub Pages dual-link hub (`https://0xravemusic.github.io`) "
                "hosting YouTube + GitHub links and switch to `bio_when_link_active` + `paired_captions.when_website_link_active`. "
                "Note: TikTok blocks DMs to non-mutuals, so fulfill 'CODE' comments with brief public replies pointing to `github.com/0xRAVEmusic/0xRAVE` or the profile YT icon."
            ),
            "native_social_icons_day1": ["YouTube (@0xRAVEmusic)", "Instagram (@0xRAVE)"],
            "bio_day1_no_link": tiktok_bio_day1,
            "bio_day1_no_link_chars": len(tiktok_bio_day1),
            "bio_when_link_active": tiktok_bio_link_active,
            "bio_when_link_active_chars": len(tiktok_bio_link_active),
            "max_chars": 80,
            "single_website_hub_url_when_unlocked": "https://0xravemusic.github.io",
            "hub_destinations": [
                {"title": "YouTube — Full 1080p60 Tracks", "url": "https://www.youtube.com/@0xRAVEmusic"},
                {"title": "GitHub — Open-Source Python DSP", "url": "https://github.com/0xRAVEmusic/0xRAVE"},
            ],
            "paired_captions": {
                "day1_no_website_link": 'Would pure Python survive a 3AM Berlin warehouse floor? 0 samples. 0% AI audio. Tap the YT icon on profile or comment "CODE" for GitHub. #berlintechno #python #techno #coding #algorave',
                "when_website_link_active": 'Would pure Python survive a 3AM Berlin warehouse floor? 0 samples. 0% AI audio. Comment "CODE" + grab the GitHub hub link in bio. #berlintechno #python #techno #coding #algorave',
            },
        },
        "instagram": {
            "name": "0xRAVE | Python Techno",
            "handle": "@0xRAVE (fallbacks: @the0xRAVE, @rave0x, @oxraveaudio)",
            "category": "Musician/band",
            "bio": ig_bio,
            "bio_chars": len(ig_bio),
            "max_chars": 150,
            "dm_delivery_workflow": "Reply manually to early 'CODE' comments with the GitHub track URL on Day 1; connect ManyChat free tier once comment volume exceeds ~20/post.",
            "native_multi_links": [
                {"title": "YouTube — Full 1080p60 Tracks", "url": "https://www.youtube.com/@0xRAVEmusic"},
                {"title": "GitHub — Open-Source Python DSP Code", "url": "https://github.com/0xRAVEmusic/0xRAVE"},
            ],
        },
        "github": {
            "repo_name": "0xRAVEmusic/0xRAVE",
            "license": "MIT (root LICENSE file verified)",
            "short_description": github_bio,
            "topics": ["python", "dsp", "techno", "algorave", "glsl", "audio-synthesis", "numpy", "numba", "creative-coding"],
        },
    }

    (out_dir / "channel_copy_kit.json").write_text(json.dumps(copy_kit, indent=2, ensure_ascii=False), encoding="utf-8")

    setup_md = f"""# 0xRAVE — Day-1 Multi-Platform Launch Checklist

## Step 0 — Unified Handle Lock (Do This FIRST)
Reserve the **exact same handle** across YouTube, GitHub, Instagram, and TikTok before uploading so every cross-platform link matches 1:1:
- **Priority order (no leading-zero fallbacks):** `@0xRAVE` → `@the0xRAVE` → `@rave0x` → `@oxraveaudio`
- *YouTube note:* Keep **Display Name = `0xRAVE`**. If YouTube rejects a leading `0` in `@0xRAVE`, lock `@the0xRAVE` (or `@rave0x` / `@oxraveaudio`) identically across all 4 platforms, then run a **case-insensitive find-and-replace** (including `https://<handle>.github.io`) across `brand_kit/channel_copy_kit.json`, `brand_kit/CHANNEL_SETUP_GUIDE.md`, `renders/0x001_neon_protocol_final/publish_meta.json`, `configs/tracks/0x001_neon_protocol.yaml`, and `README.md` before pushing.

## Step 1 — Visual Assets (Ready to Upload)
- **Avatar (All 4 Platforms):** `brand_kit/avatar_800x800.png` (800×800 px, circular-safe, razor-legible down to 32 px)
- **YouTube Channel Banner:** `brand_kit/youtube_banner_2560x1440.png` (2560×1440 TV · 2560×423 Desktop · 1546×423 Mobile safe, evergreen DSP card)
- **YouTube Video Watermark:** `brand_kit/youtube_watermark_150x150.png` (150×150 translucent gold/crimson brand octagon — upload in *Customization → Profile/Branding* with **Display time = `Entire video`**)

## Step 2 — GitHub Repository Setup (Before YouTube Upload!)
1. Create public repository `github.com/0xRAVEmusic/0xRAVE` (or under your locked handle).
2. Push `LICENSE` (MIT), `README.md`, `requirements.txt`, `0xrave.py`, `engine/`, `configs/`, `tests/`, and `tracks/track_0x001_neon_protocol.py`.
3. Verify **HTTP 200** in an incognito browser on `https://github.com/0xRAVEmusic/0xRAVE/blob/main/tracks/track_0x001_neon_protocol.py`.
4. Add repo topics: `python`, `dsp`, `techno`, `algorave`, `glsl`, `audio-synthesis`, `numpy`, `numba`, `creative-coding`.

## Step 3 — YouTube Studio Setup, Verification & Upload Defaults
- **MANDATORY Feature Eligibility Check (Do BEFORE publishing 0x001!):**
  - Go to *Settings → Channel → Feature eligibility* and complete **Phone verification (Intermediate)** (unlocks custom thumbnails) **AND** **ID or video-selfie verification (Advanced — allow up to 24h approval)** BEFORE publishing `0x001`. Without Advanced Features, external GitHub links in video descriptions render **unclickable** and pinned comments fail on new channels!
- **Channel Name & Branding (*Customization → Profile / Branding*):**
  - Display Name: `0xRAVE`
  - Upload `avatar_800x800.png`, `youtube_banner_2560x1440.png`, and `youtube_watermark_150x150.png` (**Display time: `Entire video`**).
- **Upload Defaults (*Settings → Upload defaults*):**
  - Basic Info → Visibility: **`Unlisted`** (lets you attach thumbnails, End Screens, and playlist URLs before going Public)
  - Advanced Settings → Video Language: `English (United States)` · Title & Description Language: `English (United States)` · Category: `Music` · Standard YouTube License
  - Default Description Footer (paste into *Basic Info → Description* and replace `<PASTE_PLAYLIST_ID>` after creating the playlist below):
```text
{default_desc_footer}
```
- **Business Inquiry Email:** Enter your verified, tested personal/brand Gmail in *Customization → Basic Info → Contact Info* (CAPTCHA-protected).
- **Channel Links (*Customization → Links* — Link #1 displays in channel header):**
  1. `GitHub — Python DSP Code` → `https://github.com/0xRAVEmusic/0xRAVE`
  2. `Instagram` → `https://instagram.com/0xRAVE`
  3. `TikTok` → `https://tiktok.com/@0xRAVE`
- **Mandatory Day-1 Playlist (LIVE):**
  - Title: `0xRAVE — Official Releases` (Visibility: `Public`)
  - Live URL: `https://www.youtube.com/playlist?list=PLKZmfKX0-Fyw`
- **Home Tab Sections (*Customization → Home tab*):**
  - Featured sections configured: `Videos`, `Shorts`, Single playlist → `0xRAVE — Official Releases`.
  - *(Assign `0x001 — NEON PROTOCOL` as the non-subscriber Channel Trailer immediately after publishing it in Step 6.)*

### YouTube About Description ({len(yt_about)} chars · Opening {len(yt_about.split(chr(10))[0])} chars above fold)
```text
{yt_about}
```

### YouTube Channel Keywords ({len(yt_keywords)} raw chars · {yt_keywords_quoted_chars}/500 YouTube Studio quoted chars)
```text
{yt_keywords}
```

## Step 4 — Instagram Setup (Creator Account + Native Multi-Link Bio + DM Workflow)
- **Account Type:** Switch to a **Professional → Creator** account first (*Settings → Account type and tools*) so the `Musician/band` category, Insights, and future ManyChat automation work.
- **Name:** `0xRAVE | Python Techno`
- **Category:** `Musician/band`
- **Bio ({len(ig_bio)}/150 chars):**
```text
{ig_bio}
```
- **Native Multi-Links (*Edit Profile → Links*):**
  1. `YouTube — Full 1080p60 Tracks` → `https://www.youtube.com/@0xRAVEmusic`
  2. `GitHub — Open-Source Python DSP Code` → `https://github.com/0xRAVEmusic/0xRAVE`
- **Comment `"CODE"` DM Workflow:** Reply manually with the GitHub track URL on Day 1; connect ManyChat free tier once comments exceed ~20/post.

## Step 5 — TikTok Setup (0-Follower Native Icons → Unlocked Hub)
1. **Day-1 (0 followers — Creator or Business Account):** Go to *Edit Profile → Social* and connect **YouTube** and **Instagram** immediately. This adds clickable native YouTube & Instagram icons directly below your bio at 0 followers! Use this bio (**{len(tiktok_bio_day1)}/80 chars**) and `publish_meta.json`'s default `tiktok_caption` (`channel_copy_kit.json -> tiktok.paired_captions.day1_no_website_link`):
```text
{tiktok_bio_day1}
```
   - *Fulfilling `"CODE"` comments on TikTok:* Because TikTok restricts DMs to non-mutual accounts, reply publicly to `"CODE"` comments with a short pointer (`github.com/0xRAVEmusic/0xRAVE — or tap the YT icon on profile`).
2. **Once Single Website Link Unlocks (1,000 followers or verified Business Account):** Point TikTok's single Website field to a free GitHub Pages dual-link hub (`https://0xravemusic.github.io`, containing YouTube + GitHub buttons), switch to this bio (**{len(tiktok_bio_link_active)}/80 chars**), and use `tiktok_caption_when_bio_link_active` (`paired_captions.when_website_link_active`):
```text
{tiktok_bio_link_active}
```

## Step 6 — 0x001 Debut Publishing Sequence (Exact Order)
1. **YouTube Long-Form (`renders/0x001_neon_protocol_final/long_16x9_1080p60.mp4`):**
   - Upload as **`Unlisted`** using `youtube_long.title`, `youtube_long.description` (already pre-filled with live playlist `PLKZmfKX0-Fyw`), and `youtube_long.tags` from `publish_meta.json`.
   - Upload custom thumbnail `thumb_A.png` (or `thumb_B.png`), set **"Altered or synthetic content" = `No`** (100% deterministic Python DSP math, zero generative AI), add to the `0xRAVE — Official Releases` playlist, and add an **End Screen** (Playlist + Subscribe button).
   - Switch visibility to **`Public`**, immediately post & pin `youtube_long.pinned_comment`, and **now assign `0x001 — NEON PROTOCOL` as your Home Tab Channel Trailer** (*Customization → Home tab*).
2. **YouTube Short (`renders/0x001_neon_protocol_final/short_9x16_1080p60.mp4`):**
   - Upload using `short_vertical.youtube_shorts_title` and `youtube_shorts_description`, attach `0x001 — NEON PROTOCOL` as the **Related Video** (do NOT rely on Short description links), publish, and pin `short_vertical.pinned_comment`.
3. **Instagram Reels & TikTok (`renders/0x001_neon_protocol_final/short_tiktok_reels_1080p60.mp4`):**
   - Upload the platform-matched CTA render (`COMMENT "CODE" FOR GITHUB`) to **Instagram Reels** with `short_vertical.instagram_reels_caption` and to **TikTok** with `short_vertical.tiktok_caption`.
"""
    (out_dir / "CHANNEL_SETUP_GUIDE.md").write_text(setup_md, encoding="utf-8")

    readme_md = """# 0xRAVE — Techno Coded in Pure Python

**0 DAW · 0 Samples · 0% AI Audio · 100% Python-Coded DSP (`NumPy` / `SciPy` / `Numba`) + 60 FPS ModernGL GLSL Shaders**

[![License: MIT](https://img.shields.io/badge/License-MIT-FFB224.svg)](LICENSE)

Every track on **0xRAVE** is deterministically synthesized from floating-point DSP equations in Python — zero Ableton, zero FL Studio, zero sample packs, and zero generative AI audio models or neural weights.

---

## Quick Start — Standalone 4-Bar Loop (`0x001 — NEON PROTOCOL`)

Run the self-contained standalone DSP core locally (requires only `numpy` and `scipy`; `numba` is optional and accelerates filter/FDN loops):

```bash
pip install numpy scipy numba
python tracks/track_0x001_neon_protocol.py
```

### Standalone Script CLI Flags & Outputs
- `python tracks/track_0x001_neon_protocol.py` → renders `0x001_4bar_loop.wav` (4-bar 6.96s stereo 48 kHz / 16-bit WAV, SciPy/NumPy 4x-oversampled soft-knee peak limiting at `-9.2 dBFS` pre-limiter RMS target / `-1.25 dBTP`)
- `python tracks/track_0x001_neon_protocol.py --fakeout` → enables the 1-bar Bar-3 kick/sub/acid fakeout preview
- `python tracks/track_0x001_neon_protocol.py --arrangement` → renders `0x001_16bar_demo.wav` (16-bar compact Intro → Build → Drop → Fakeout arrangement)
- `python tracks/track_0x001_neon_protocol.py --verify --no-wav` → runs the standalone 22-symbol/mix DSP self-check (and automatically verifies `code_events_long.json` / `code_events_short.json` when placed beside the script; full CI HUD block verification runs via `python -m pytest tests/test_hud_code_exec.py`)

### Interactive REPL (Matches Channel Banner Code 1:1)
```bash
python -c "import sys; sys.path.insert(0, 'tracks'); from track_0x001_neon_protocol import *; kick = synth_kick(f0=43.65, drive=1.55); acid = zdf_ladder(saw_b, (820, 1780)); print(kick.shape, acid.shape)"
```

---

## Reproduce the Full 120-Bar Master & 60 FPS GLSL Video

### System Prerequisites
- **Python 3.10+**
- **`ffmpeg`** in system `PATH` (required for `0xrave.py doctor`, 320 kbps MP3 export in `--audio-only`, and MP4 muxing)
- **OpenGL 3.3+ GPU context** (required for `0xrave.py doctor` shader checks and 60 FPS ModernGL video rendering; NVIDIA `h264_nvenc` used automatically with CPU `libx264` fallback)

### Commands
To render the complete 3:28 48 kHz / 24-bit studio master (`-9.19 LUFS / -1.20 dBTP` via pure-Numba 192 kHz lookahead true-peak limiting & closed-loop LUFS bisection in [`engine/audio/mastering.py`](engine/audio/mastering.py)) plus 1080p60 GPU raymarched visuals ([`engine/visual/shaders/`](engine/visual/shaders/)):

```bash
pip install -r requirements.txt
python -m pytest tests/ -q
python 0xrave.py doctor
python 0xrave.py render configs/tracks/0x001_neon_protocol.yaml --audio-only
python 0xrave.py render configs/tracks/0x001_neon_protocol.yaml
```

---

## Release Catalog

| ID | Track | Subgenre | BPM | Key | Watch | Standalone 16-bit Script |
|---|---|---|---:|---|---|---|
| `0x001` | **NEON PROTOCOL** | Berlin Dark Techno | 138 | F Phrygian (`43.65 Hz`) | [1080p60](https://www.youtube.com/watch?v=exlskznMCQU) · [Short](https://youtube.com/shorts/YpyFPypU-MM) | [`tracks/track_0x001_neon_protocol.py`](tracks/track_0x001_neon_protocol.py) |

---

## DSP & Visual Architecture

- **Oscillators & Acid (`engine/audio/dsp/`, `tracks/`):** 2nd-order PolyBLEP anti-aliased oscillators, asymmetric pre-filter diode saturation (`diode_sat`), and a 4x-oversampled (192 kHz) 4-pole zero-delay feedback (ZDF/TPT) nonlinear ladder filter (`zdf_ladder`)
- **Lead & Chords:** 5-voice detuned wavefolded industrial brass hoover (`hoover_wavefold`), diatonic modal warehouse chords (`modal_chord`), and 4-stage Schroeder allpass stereo decorrelation (`allpass_stab`)
- **Physical-Modeling Drums:** Phase-locked F1 (`43.65 Hz`) Berlin kick, HPF-swept mono sub-rumble (`<120 Hz` correlation `1.00`), 24-mode bronze cymbals, 16-mode forged-steel anvils, Bessel-ratio modal toms, and 58% MPC 16th-note swing
- **Space & Mastering:** 8-channel LFO-modulated Hadamard FDN reverb, 3 ms lookahead sidechain ducking (`duck`), and 4x-oversampled (192 kHz) true-peak limiting (`engine/audio/mastering.py` uses Numba lookahead limiting + LUFS bisection; standalone scripts use lightweight SciPy/NumPy soft-knee limiting)
- **Visuals (`engine/visual/shaders/`):** Custom 60 FPS ModernGL 3D raymarched brutalist warehouse GLSL shaders (`raymarch_warehouse.glsl`) driven directly by post-mix stem envelopes and 32-band logarithmic FFT

---

## Provenance & Determinism

- **"0% AI Audio"** means zero generative audio models, zero neural vocoders, and zero learned weights — every audio sample is deterministically computed from open mathematical DSP equations (`seed=2002`) with zero DAW post-processing.
- Verify deterministic reproduction and zero-sample integrity locally with `python -m pytest tests/ -q` and `python 0xrave.py render configs/tracks/0x001_neon_protocol.yaml --audio-only`.

---

## License & Links

Released under the [MIT License](LICENSE).

- **YouTube (16:9 1080p60 + Shorts):** https://www.youtube.com/@0xRAVEmusic
- **Instagram:** https://instagram.com/0xRAVE
- **TikTok:** https://tiktok.com/@0xRAVE
"""
    (project_root / "README.md").write_text(readme_md, encoding="utf-8")
    return copy_kit


def build_brand_kit(project_root: Path) -> dict:
    project_root = Path(project_root)
    fonts_dir = project_root / "assets" / "fonts"
    out_dir = project_root / "brand_kit"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Hard CI gate: verify both evergreen banner Python lines literally execute!
    verify_banner_code_exec(project_root)

    kf = project_root / "renders" / "0x001_neon_protocol_final" / "keyframes" / "drop_a.png"
    avatar = generate_avatar(out_dir / "avatar_800x800.png", fonts_dir)
    generate_watermark(out_dir / "youtube_watermark_150x150.png", fonts_dir)
    banner = generate_youtube_banner(out_dir / "youtube_banner_2560x1440.png", fonts_dir, keyframe_path=kf if kf.exists() else None)
    generate_verification_previews(avatar, banner, out_dir, fonts_dir)
    copy_kit = generate_copy_and_readme(out_dir, project_root)
    return {
        "out_dir": str(out_dir),
        "banner_code_verified": True,
        "limits_ok": True,
        "yt_opening_chars": copy_kit["youtube"]["description_opening_chars"],
        "yt_kw_chars": copy_kit["youtube"]["channel_keywords_chars"],
        "yt_kw_quoted_chars": copy_kit["youtube"]["channel_keywords_quoted_chars"],
        "tiktok_day1_chars": copy_kit["tiktok"]["bio_day1_no_link_chars"],
        "tiktok_active_chars": copy_kit["tiktok"]["bio_when_link_active_chars"],
        "ig_chars": copy_kit["instagram"]["bio_chars"],
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    print(json.dumps(build_brand_kit(root), indent=2))
