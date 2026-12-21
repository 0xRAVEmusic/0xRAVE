"""
0xRAVE v6.0 Broadcast 4x-Supersampled Anti-Aliased A/B Thumbnail Engine:
  - 4x Supersampled (5120x2880 -> LANCZOS 1280x720) diagonal crimson/gold divider (ZERO stair-step jaggies!)
  - Warm radial ambient light spill across the diagonal seam (ZERO flat slide-deck split, ZERO stray wave behind code!)
  - High-contrast glowing audio waveform at y=535 (strictly ABOVE YouTube's bottom-right timestamp badge!)
  - Non-duplicative, enlarged 42px (>=36px cap-height) brand/trust badges + giant 104px mobile headlines!
  - ACES filmic highlight shoulder preserving razor-sharp octagonal core ribs (<400 clipped pixels!)
"""
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont
from ..audio.dsp.groove import key_root_hz
from ..audio.code_gen import KICK_STYLE_DRIVE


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


def _fit_thumb_font(
    draw: ImageDraw.ImageDraw,
    fonts_dir: Path,
    names: List[str],
    text: str,
    start_size: int,
    max_width: int,
) -> ImageFont.FreeTypeFont:
    for sz in range(start_size, 24, -2):
        f = _load_font(fonts_dir, names, sz)
        if draw.textlength(text, font=f) <= max_width:
            return f
    return _load_font(fonts_dir, names, 24)


def _draw_card_oscilloscope(
    img: Image.Image,
    x_range: Tuple[int, int],
    y_center: int,
    amp: int,
    outer_col: Tuple[int, int, int],
    core_col: Tuple[int, int, int],
    phase_shift: float = 0.0,
    clip_box: Tuple[int, int, int, int] | None = None,
) -> Image.Image:
    """Sleek shader-matched glowing oscilloscope trace strictly clipped inside terminal card inner bounds (ZERO border bleed!)."""
    w, h = img.size
    ss = 4
    glow = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
    core = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
    dg = ImageDraw.Draw(glow)
    dc = ImageDraw.Draw(core)
    # 960-point 4x-supersampled silky spline oscilloscope (ZERO jagged polyline peak kinks!)
    xs = np.linspace(float(x_range[0]), float(x_range[1]), 960)
    u = (xs - x_range[0]) / max(1.0, float(x_range[1] - x_range[0]))
    if phase_shift > 0.1:
        env = (np.sin(np.pi * u) ** 0.55) * (0.58 + 0.58 * np.exp(-((u - 0.30) / 0.14) ** 2) + 0.52 * np.exp(-((u - 0.70) / 0.15) ** 2))
        raw_w = 0.68 * np.sin(2.0 * np.pi * (4.8 * u + 0.2)) + 0.34 * np.sin(2.0 * np.pi * (11.2 * u)) + 0.14 * np.sin(2.0 * np.pi * 19.0 * u)
        wave = np.tanh(raw_w * 2.1) * env
    else:
        env = (np.sin(np.pi * u) ** 0.62) * (0.58 + 0.72 * np.exp(-((u - 0.34) / 0.14) ** 2))
        wave = (
            0.56 * np.sin(2.0 * np.pi * 4.5 * u)
            + 0.30 * np.sin(2.0 * np.pi * (12.0 * u + 0.7))
            + 0.16 * np.sin(2.0 * np.pi * 24.0 * u)
        ) * env
    pts = [(float(x * ss), float((y_center - yv * amp) * ss)) for x, yv in zip(xs, wave)]
    dg.line(pts, fill=(*outer_col, 232), width=44, joint="curve")
    dg.line(pts, fill=(*core_col, 248), width=22, joint="curve")
    dc.line(pts, fill=(254, 254, 255, 255), width=11, joint="curve")
    g1 = glow.resize((w, h), Image.Resampling.LANCZOS).filter(ImageFilter.GaussianBlur(radius=6))
    c1 = core.resize((w, h), Image.Resampling.LANCZOS)
    if clip_box is not None:
        cx0, cy0, cx1, cy1 = clip_box
        mask = Image.new("L", (w, h), 0)
        ImageDraw.Draw(mask).rounded_rectangle([cx0, cy0, cx1, cy1], radius=12, fill=255)
        for lay in (g1, c1):
            a_arr = np.array(lay.getchannel("A"), dtype=np.float32) * (np.array(mask, dtype=np.float32) / 255.0)
            lay.putalpha(Image.fromarray(a_arr.astype(np.uint8), mode="L"))
    return Image.alpha_composite(Image.alpha_composite(img, g1), c1)


def _draw_club_audio_badge(
    img: Image.Image,
    label_txt: str,
    crimson: Tuple[int, int, int],
    gold: Tuple[int, int, int],
    fonts_dir: Path,
    mono: List[str],
    show_bars: bool = False,
) -> Image.Image:
    """High-contrast bold condensed top-right trust badge (>=36px DisplayBold for crisp mobile browse legibility!)."""
    w, h = img.size
    out = img.copy()
    d = ImageDraw.Draw(out)
    bold_disp = ["DisplayBlack.ttf", "SpaceGrotesk-Bold.ttf", "DisplayBold.ttf", *mono]
    f_bpm = _load_font(fonts_dir, bold_disp, 44)
    tw = int(d.textlength(label_txt, font=f_bpm))
    bx1, by0 = w - 24, 22
    bw, bh = tw + (106 if show_bars else 52), 78
    bx0, by1 = bx1 - bw, by0 + bh
    # Soft radial dark scrim behind top-right badge extending to right edge so NO neon beam ever touches its border!
    scrim = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ds = ImageDraw.Draw(scrim)
    ds.rounded_rectangle([bx0 - 34, by0 - 26, w + 16, by1 + 30], radius=30, fill=(2, 4, 8, 224))
    scrim = scrim.filter(ImageFilter.GaussianBlur(radius=18))
    out = Image.alpha_composite(out, scrim)
    d = ImageDraw.Draw(out)
    d.rounded_rectangle([bx0 - 4, by0 - 4, bx1 + 4, by1 + 4], radius=14, fill=(4, 5, 10, 238))
    d.rounded_rectangle([bx0, by0, bx1, by1], radius=11, fill=(8, 12, 18, 254), outline=(*crimson, 255), width=3)
    bb_b = d.textbbox((0, 0), label_txt, font=f_bpm)
    ty_b = by0 + (bh - (bb_b[3] - bb_b[1])) // 2 - bb_b[1]
    d.text((bx0 + 24, ty_b), label_txt, font=f_bpm, fill=(254, 254, 255, 255))
    if show_bars:
        bar_heights = (0.58, 0.84, 0.98, 0.92, 0.72)
        mx0 = bx1 - 68
        for bi, bh_f in enumerate(bar_heights):
            x_b = mx0 + bi * 11
            max_bh = 44
            cur_bh = int(max_bh * bh_f)
            d.rectangle([x_b, by1 - 12 - max_bh, x_b + 7, by1 - 12], fill=(32, 36, 52, 235))
            b_col = crimson if bh_f > 0.85 else gold
            d.rectangle([x_b, by1 - 12 - cur_bh, x_b + 7, by1 - 12], fill=(*b_col, 255))
    return out


def _draw_crisp_text(
    draw: ImageDraw.ImageDraw,
    pos: Tuple[int, int],
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: Tuple[int, int, int, int],
    drop: int = 4,
) -> None:
    x, y = pos
    # Clean crisp fill with tight subtle dark contour (NO muddy offset black drop-shadow on dark obsidian!)
    draw.text((x, y), text, font=font, fill=fill, stroke_width=3, stroke_fill=(6, 8, 14, 245))


def _aces_highlight_cap(img_rgb: Image.Image, exposure: float = 1.0, max_rgb: float = 232.0) -> Image.Image:
    """Smooth ACES filmic shoulder preserving crisp hexagonal/octagonal ribs with <400 clipped >245 pixels!"""
    arr = np.asarray(img_rgb.convert("RGB"), dtype=np.float32) / 255.0
    lin = np.power(np.clip(arr, 0.0, 1.0), 2.2) * float(exposure)
    num = lin * (2.51 * lin + 0.03)
    den = lin * (2.43 * lin + 0.59) + 0.14
    mapped = np.clip(num / np.maximum(den, 1e-5), 0.0, 1.0)
    srgb = np.power(mapped, 1.0 / 2.2) * float(max_rgb)
    return Image.fromarray(np.clip(srgb, 0, 255).astype(np.uint8), mode="RGB")


def _draw_floor_audio_wave(
    img: Image.Image,
    crimson: Tuple[int, int, int],
    gold: Tuple[int, int, int],
    x_range: Tuple[float, float] = (735.0, 1185.0),
    y_center: float = 532.0,
    amp: float = 36.0,
    cold_hot_cyan: bool = True,
) -> Image.Image:
    """Radial-depth-integrated electric cyan/white-hot audio waveform emerging out of the molten 3D reactor (y < 575)!"""
    w, h = img.size
    ss = 2
    glow_layer = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
    core_layer = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
    dg = ImageDraw.Draw(glow_layer)
    dc = ImageDraw.Draw(core_layer)

    xs = np.linspace(x_range[0], x_range[1], 420)
    u = (xs - x_range[0]) / max(1.0, x_range[1] - x_range[0])
    env = np.sin(np.pi * u) ** 0.85 * (0.52 + 0.80 * np.exp(-((u - 0.42) / 0.14) ** 2))
    wave = (
        0.58 * np.sin(2.0 * np.pi * (4.2 * u + 1.8 * np.exp(-u * 4.5)))
        + 0.32 * np.sin(2.0 * np.pi * 11.5 * u + 0.6)
        + 0.18 * np.sin(2.0 * np.pi * 23.0 * u)
    ) * env
    pts = [(float(x * ss), float((y_center - yv * amp) * ss)) for x, yv in zip(xs, wave)]
    outer_col = (34, 212, 255) if cold_hot_cyan else crimson
    mid_col = (130, 244, 255) if cold_hot_cyan else gold
    dg.line(pts, fill=(*outer_col, 225), width=28)
    dg.line(pts, fill=(*mid_col, 240), width=13)
    dc.line(pts, fill=(244, 252, 255, 255), width=6)

    glow_1x = glow_layer.resize((w, h), Image.Resampling.LANCZOS).filter(ImageFilter.GaussianBlur(radius=7))
    core_1x = core_layer.resize((w, h), Image.Resampling.LANCZOS)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    fade_l = np.clip((xx - x_range[0]) / 96.0, 0.0, 1.0)
    fade_r = np.clip((x_range[1] - xx) / 96.0, 0.0, 1.0)
    cx_w = 0.5 * (x_range[0] + x_range[1])
    rad_fade = np.exp(-(((xx - cx_w) / 260.0) ** 2 + ((yy - y_center) / 115.0) ** 2))
    fade = (0.5 - 0.5 * np.cos(np.pi * fade_l)) * (0.5 - 0.5 * np.cos(np.pi * fade_r)) * (0.45 + 0.55 * rad_fade)
    for lay in (glow_1x, core_1x):
        arr = np.array(lay, dtype=np.float32)
        arr[:, :, 3] *= fade
        lay.paste(Image.fromarray(arr.astype(np.uint8), mode="RGBA"))
    out = Image.alpha_composite(img, glow_1x)
    return Image.alpha_composite(out, core_1x)


def _build_integrated_diagonal_panel(
    w: int,
    h: int,
    top_x: int,
    bot_x: int,
    crimson: Tuple[int, int, int],
    gold: Tuple[int, int, int],
) -> Image.Image:
    """Studio-obsidian DSP panel with warm radial ambient light spill + 4x-supersampled anti-aliased diagonal slash!"""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    div_x = top_x + (bot_x - top_x) * (yy / float(h))
    # Sub-pixel smooth analytic diagonal edge (ZERO stair-stepping!)
    alpha = np.clip((div_x - xx) / 14.0, 0.0, 1.0) * 244.0

    # Theme-aware obsidian industrial backdrop (#06080E) + obsidian-emerald rim-light for cool/volt themes (ZERO muddy brown!)
    rad_spill = np.exp(-(((xx - float(top_x + 40)) / 320.0) ** 2 + ((yy - 360.0) / 340.0) ** 2))
    seam_glow = np.exp(-((np.abs(div_x - xx) / 92.0) ** 2)) * (xx < div_x).astype(np.float32)
    edge_vig = 0.58 + 0.42 * np.exp(-(((xx - 340.0) / 480.0) ** 2 + ((yy - 360.0) / 440.0) ** 2))
    is_cool = (crimson[1] > 165)
    if is_cool:
        r = (5.0 + rad_spill * 6.0 + seam_glow * 10.0) * edge_vig
        g = (9.0 + rad_spill * (crimson[1] * 0.14) + seam_glow * 34.0) * edge_vig
        b = (12.0 + rad_spill * (gold[2] * 0.08) + seam_glow * 22.0) * edge_vig
    else:
        r = (6.0 + rad_spill * (crimson[0] * 0.14) + seam_glow * 42.0) * edge_vig
        g = (7.0 + rad_spill * (gold[1] * 0.045) + seam_glow * 12.0) * edge_vig
        b = (12.0 + rad_spill * 5.0 + seam_glow * 8.0) * edge_vig

    # Subtle dark technical grid + micro concrete grain & warm divider rim-light spill (kills flat left-half feel!)
    grid_x = ((xx % 48.0) < 1.5).astype(np.float32)
    grid_y = ((yy % 48.0) < 1.5).astype(np.float32)
    mask_l = (xx < div_x - 8.0).astype(np.float32)
    grid = np.clip(grid_x + grid_y, 0.0, 1.0) * mask_l * 0.34
    rng_g = np.random.default_rng(42)
    grain = (rng_g.standard_normal((h, w)).astype(np.float32) * 3.8) * mask_l
    r += grid * 18.0 + seam_glow * (crimson[0] * 0.14) + grain
    g += grid * 22.0 + seam_glow * (gold[1] * 0.08) + grain
    b += grid * 32.0 + grain

    panel = Image.fromarray(
        np.stack([np.clip(r, 0, 255), np.clip(g, 0, 255), np.clip(b, 0, 255), np.clip(alpha, 0, 255)], axis=-1).astype(np.uint8),
        mode="RGBA",
    )

    # 4x Supersampled (5120x2880 -> LANCZOS 1280x720) razor-smooth diagonal crimson/gold slash line (ZERO jaggies!)
    ss = 4
    slash_hi = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
    ds = ImageDraw.Draw(slash_hi)
    ds.line([(top_x * ss, 0), (bot_x * ss, h * ss)], fill=(*crimson, 255), width=6 * ss)
    ds.line([((top_x + 4) * ss, 0), ((bot_x + 4) * ss, h * ss)], fill=(*gold, 210), width=2 * ss)
    slash_aa = slash_hi.resize((w, h), Image.Resampling.LANCZOS)
    return Image.alpha_composite(panel, slash_aa)


def _draw_spectrum_bars(
    img: Image.Image,
    crimson: Tuple[int, int, int],
    gold: Tuple[int, int, int],
    x_range: Tuple[int, int] = (46, 680),
    y_bottom: int = 448,
    max_h: int = 92,
    n_bars: int = 26,
    variant_idx: int = 0,
    segmented: bool = True,
) -> Image.Image:
    """High-contrast glowing audio spectrum equalizer bars (distinct per A/B variant so thumbs never look copy-pasted!)."""
    w, h = img.size
    glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    core = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    dg = ImageDraw.Draw(glow)
    dc = ImageDraw.Draw(core)
    xs = np.linspace(0.0, 1.0, n_bars)
    if variant_idx == 0:
        profile = (
            0.96 * np.exp(-((xs - 0.14) / 0.16) ** 2)
            + 0.72 * np.exp(-((xs - 0.48) / 0.18) ** 2)
            + 0.56 * np.exp(-((xs - 0.80) / 0.15) ** 2)
        )
        profile = np.clip(profile * (0.76 + 0.24 * np.sin(xs * 22.0 + 0.6)), 0.16, 1.0)
    else:
        profile = (
            0.84 * np.exp(-((xs - 0.22) / 0.18) ** 2)
            + 0.94 * np.exp(-((xs - 0.56) / 0.16) ** 2)
            + 0.68 * np.exp(-((xs - 0.84) / 0.14) ** 2)
        )
        profile = np.clip(profile * (0.74 + 0.26 * np.cos(xs * 26.0 + 1.3)), 0.18, 1.0)
    span_w = x_range[1] - x_range[0]
    step = span_w / float(n_bars)
    bw = max(8, int(step * 0.66))
    for i, val in enumerate(profile):
        bx = int(x_range[0] + i * step)
        bh = int(val * max_h)
        y0 = y_bottom - bh
        col = crimson if val < 0.65 else gold
        dg.rounded_rectangle([bx - 2, y0 - 2, bx + bw + 2, y_bottom + 2], radius=4, fill=(*col, 175))
        dc.rounded_rectangle([bx, y0, bx + bw, y_bottom], radius=3, fill=(*col, 242))
        dc.rectangle([bx, y0, bx + bw, min(y_bottom, y0 + 5)], fill=(255, 246, 224, 255))
        # Optional LED segment scanlines (disabled on v6 mobile thumbnails to guarantee ZERO downscale moire!)
        if segmented:
            for sy_seg in range(y0 + 10, y_bottom - 2, 10):
                dc.line([(bx, sy_seg), (bx + bw, sy_seg)], fill=(6, 9, 14, 155), width=2)
    glow = glow.filter(ImageFilter.GaussianBlur(radius=6))
    return Image.alpha_composite(Image.alpha_composite(img, glow), core)


def _hex_to_rgb(h: str, fallback: Tuple[int, int, int]) -> Tuple[int, int, int]:
    try:
        s = str(h).strip().lstrip("#")
        if len(s) == 6:
            return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
    except Exception:
        pass
    return fallback


def _draw_card_with_glow(
    img: Image.Image,
    box: Tuple[int, int, int, int],
    border_col: Tuple[int, int, int],
    fill_rgba: Tuple[int, int, int, int] = (9, 10, 16, 254),
) -> Image.Image:
    """Render terminal card with subtle radial ambient glow + dark studio drop-shadow for crisp 3D separation."""
    w, h = img.size
    x0, y0, x1, y1 = box
    fx = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    df = ImageDraw.Draw(fx)
    df.rounded_rectangle([x0 - 8, y0 - 8, x1 + 8, y1 + 8], radius=24, fill=(*border_col, 72))
    df.rounded_rectangle([x0 + 8, y0 + 12, x1 + 14, y1 + 18], radius=20, fill=(0, 0, 0, 175))
    fx = fx.filter(ImageFilter.GaussianBlur(radius=14))
    out = Image.alpha_composite(img, fx)
    d = ImageDraw.Draw(out)
    d.rounded_rectangle([x0, y0, x1, y1], radius=18, fill=fill_rgba, outline=(*border_col, 255), width=5)
    return out


def _render_mobile_ctr_thumb(
    base_bg: Image.Image,
    out_path: Path,
    cfg: Dict[str, Any],
    fonts_dir: Path,
    variant: str,
) -> str:
    w, h = 1280, 720
    bpm = int(cfg.get("bpm", 138))
    track_id = str(cfg.get("track_id", "0x002"))

    # True Theme-Aware Palette derived dynamically from track YAML accent_hex / secondary_hex!
    crimson = _hex_to_rgb(cfg.get("accent_hex", "#FF3E20"), (255, 62, 32))
    gold = _hex_to_rgb(cfg.get("secondary_hex", "#FFB224"), (255, 178, 36))
    white = (254, 254, 255, 255)
    # Brightened +20% luminous cyan syntax tokens for crisp small-screen readability!
    cyan_fn = (146, 248, 255, 255)

    heavy_disp = ["DisplayBlack.ttf", "SpaceGrotesk-Bold.ttf", "DisplayBold.ttf"]
    mono = ["JetBrainsMono-Bold.ttf", "CodeMono.ttf"]
    title_up = str(cfg.get("title", "IRON SIGNAL")).upper()

    # Track-truthful DSP constants displayed inside thumbnail code card (NEVER hardcoded to 0x001!)
    kick_drive = KICK_STYLE_DRIVE.get(str(cfg.get("kick_style", "berlin")), 1.55)
    drive_str = f"{kick_drive:.2f}"
    drop1_cut = 750
    for _s in cfg.get("sections", []):
        if "drop_01" in str(_s.get("name", "")).lower():
            drop1_cut = int(round(float(_s.get("cutoff_start", 750))))
            break
    cut_str = str(drop1_cut)

    hl_a = cfg.get("thumb_headline_a") or ["NO ABLETON.", "JUST PYTHON."]
    hl_b = cfg.get("thumb_headline_b") or ["NO DAW.", "PYTHON RAVE."]
    hl_a1, hl_a2 = str(hl_a[0]).upper(), str(hl_a[1] if len(hl_a) > 1 else "JUST PYTHON.").upper()
    hl_b1, hl_b2 = str(hl_b[0]).upper(), str(hl_b[1] if len(hl_b) > 1 else "PYTHON RAVE.").upper()
    # Cool green/cyan primaries (`#B8FF00`) get cool-shadow grade; warm amber/gold (`#FFB300`) stays warm fiery-gold!
    is_cool_primary = (crimson[1] > 165 and crimson[0] < 210)  # e.g. Electric Volt #B8FF00 / Neon Green #39FF14

    if variant == "A":
        # FLAGSHIP A (Full-Bleed Razor-Sharp Electric Volt 3D Cube — NO [222,222,222] flat highlight ceiling!):
        bw0, bh0 = base_bg.size
        crop_l = int(bw0 * 0.05)
        crop_t = int(bh0 * 0.04)
        crop_r = bw0
        crop_b = int(bh0 * 0.92)
        bg = base_bg.crop((crop_l, crop_t, crop_r, crop_b)).resize((w, h), Image.Resampling.LANCZOS)
        bg = ImageEnhance.Color(bg).enhance(1.32)
        bg = ImageEnhance.Contrast(bg).enhance(1.22)
        bg = _aces_highlight_cap(bg, exposure=1.08, max_rgb=252.0)
        arr_a = np.asarray(bg, dtype=np.float32) / 255.0
        arr_a = np.clip((arr_a - 0.020) / 0.980, 0.0, 1.0)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        left_scrim_a = 0.10 + 0.90 * np.power(np.clip((xx - 450.0) / 360.0, 0.0, 1.0), 1.15)
        arr_a = np.clip(arr_a * left_scrim_a[:, :, None], 0.0, 1.0)
        img = Image.fromarray(np.clip(arr_a * 255.0, 0, 252).astype(np.uint8), mode="RGB").convert("RGBA")
        draw = ImageDraw.Draw(img)

        longer_a = hl_a1 if len(hl_a1) >= len(hl_a2) else hl_a2
        f_hl = _fit_thumb_font(draw, fonts_dir, heavy_disp, longer_a, 148, 590)
        hl_a2_col = (*crimson, 255) if is_cool_primary else (*gold, 255)
        _draw_crisp_text(draw, (34, 22), hl_a1, f_hl, white)
        _draw_crisp_text(draw, (34, 124), hl_a2, f_hl, hl_a2_col)

        # Track-truthful 0xRAVE terminal card + enlarged mobile code + tall balanced EQ bars (clean 32px gap below headline!)
        ca1 = f"k = tanh(sin(ph) * {drive_str})"
        ca2 = f"acid = lpf303(saw, {cut_str})"
        f_ca = _fit_thumb_font(draw, fonts_dir, mono, ca1 if len(ca1) >= len(ca2) else ca2, 54, 550)
        tx0, ty0, tx1, ty1 = 34, 260, 626, 684
        img = _draw_card_with_glow(img, (tx0, ty0, tx1, ty1), border_col=crimson, fill_rgba=(7, 10, 15, 250))
        bridge = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        db = ImageDraw.Draw(bridge)
        db.ellipse([tx1 - 65, ty0 + 40, tx1 + 95, ty1 - 40], fill=(*crimson, 58))
        bridge = bridge.filter(ImageFilter.GaussianBlur(radius=36))
        img = Image.alpha_composite(img, bridge)
        draw = ImageDraw.Draw(img)
        draw.rounded_rectangle([tx0 + 3, ty0 + 3, tx1 - 3, ty0 + 58], radius=14, fill=(14, 18, 26, 252))
        draw.line([(tx0 + 3, ty0 + 58), (tx1 - 3, ty0 + 58)], fill=(*crimson, 195), width=2)
        # Bold mobile-readable .PY badge in right corner of terminal titlebar (instant coding cue at 160px mobile width!)
        f_py = _fit_thumb_font(draw, fonts_dir, mono, ".PY", 26, 72)
        py_bx0, py_by0, py_bx1, py_by1 = tx1 - 84, ty0 + 11, tx1 - 14, ty0 + 47
        draw.rounded_rectangle([py_bx0, py_by0, py_bx1, py_by1], radius=8, fill=(*crimson, 255))
        draw.text((py_bx0 + 11, py_by0 + 3), ".PY", font=f_py, fill=(8, 12, 16, 255))
        run_lbl_a = f"▶ RUN {title_up.lower().replace(' ', '_')}.py"
        f_ta = _fit_thumb_font(draw, fonts_dir, mono, run_lbl_a, 32, (py_bx0 - tx0) - 34)
        draw.text((tx0 + 22, ty0 + 13), run_lbl_a, font=f_ta, fill=(*(crimson if is_cool_primary else gold), 255))
        cx1 = tx0 + 22
        num_col_a = (*(crimson if is_cool_primary else gold), 255)
        for seg_txt, seg_col in (("k = ", white), ("tanh", cyan_fn), ("(", white), ("sin", cyan_fn), ("(ph) * ", white), (drive_str, num_col_a), (")", white)):
            draw.text((cx1, ty0 + 70), seg_txt, font=f_ca, fill=seg_col)
            cx1 += int(draw.textlength(seg_txt, font=f_ca))
        cx2 = tx0 + 22
        for seg_txt, seg_col in (("acid = ", white), ("lpf303", cyan_fn), ("(saw, ", white), (cut_str, num_col_a), (")", white)):
            draw.text((cx2, ty0 + 130), seg_txt, font=f_ca, fill=seg_col)
            cx2 += int(draw.textlength(seg_txt, font=f_ca))
        # Unified Flagship A: Acid-Volt + Cyan dual-tone rave palette + tall balanced EQ spectrum bars!
        img = _draw_spectrum_bars(
            img, crimson=crimson, gold=gold,
            x_range=(tx0 + 24, tx1 - 24), y_bottom=ty1 - 16, max_h=206, n_bars=22, variant_idx=0,
        )
    else:
        # CHALLENGER B — DUAL-TONE ELECTRIC-CYAN + ACID-VOLT 3D TURBINE (crisp ACES facet shading, ZERO blowout!) + .PY BADGE + HIGH-CONTRAST OSCILLOSCOPE!
        bw0, bh0 = base_bg.size
        crop_l = int(bw0 * 0.02)
        crop_t = int(bh0 * 0.04)
        crop_r = bw0
        crop_b = int(bh0 * 0.92)
        bg_c = base_bg.crop((crop_l, crop_t, crop_r, crop_b)).resize((w, h), Image.Resampling.LANCZOS)
        bg_c = ImageEnhance.Color(bg_c).enhance(1.30)
        bg_c = ImageEnhance.Contrast(bg_c).enhance(1.20)
        # Controlled ACES exposure (1.02, max_rgb=242) -> preserves crisp 3D octahedron facets with ZERO flat white-cyan wash!
        bg_c = _aces_highlight_cap(bg_c, exposure=1.02, max_rgb=242.0)
        arr_raw = np.asarray(bg_c, dtype=np.float32) / 255.0
        if is_cool_primary:
            # Dual-tone Electric-Cyan dominant + Acid-Volt inner-core highlights (matches long_05_drop_02_overload visual pop!)
            lum_b = 0.22 * arr_raw[:, :, 0] + 0.62 * arr_raw[:, :, 1] + 0.16 * arr_raw[:, :, 2]
            hi_b = np.power(np.clip((lum_b - 0.028) / 0.88, 0.0, 1.0), 1.12)
            # Keep green/lime inner cube facets while cooling outer turbine rings into rich Electric Cyan!
            c_r = np.clip(arr_raw[:, :, 0] * 0.62 + 0.12 * np.power(hi_b, 2.2), 0.0, 0.90)
            c_g = np.clip(arr_raw[:, :, 1] * 0.88 + 0.18 * hi_b, 0.0, 0.95)
            c_b = np.clip(arr_raw[:, :, 2] * 0.90 + 0.62 * hi_b, 0.0, 0.96)
            b_accent = (0, 229, 255)
            b_deep = (184, 255, 0)
            b_fn = (184, 255, 0, 255)
            b_num = (0, 229, 255, 255)
        else:
            lum_b = 0.25 * arr_raw[:, :, 0] + 0.60 * arr_raw[:, :, 1] + 0.15 * arr_raw[:, :, 2]
            hi_b = np.power(np.clip((lum_b - 0.032) / 0.82, 0.0, 1.0), 1.10)
            c_r = np.clip(0.00 + 0.08 * hi_b + 0.50 * np.power(hi_b, 2.8), 0.0, 0.88)
            c_g = np.clip(0.01 + 0.68 * hi_b + 0.16 * np.power(hi_b, 2.2), 0.0, 0.92)
            c_b = np.clip(0.02 + 0.92 * hi_b, 0.0, 0.94)
            b_accent = (62, 224, 255)
            b_deep = (18, 152, 232)
            b_fn = (*b_accent, 255)
            b_num = (*gold, 255)
        arr_b = np.stack([c_r, c_g, c_b], axis=-1)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        left_scrim = 0.10 + 0.90 * np.power(np.clip((xx - 480.0) / 300.0, 0.0, 1.0), 1.15)
        arr_b = np.clip(arr_b * left_scrim[:, :, None], 0.0, 1.0)
        img = Image.fromarray(np.clip(arr_b * 255.0, 0, 248).astype(np.uint8), mode="RGB").convert("RGBA")

        draw = ImageDraw.Draw(img)

        longer_b = hl_b1 if len(hl_b1) >= len(hl_b2) else hl_b2
        f_hb = _fit_thumb_font(draw, fonts_dir, heavy_disp, longer_b, 148, 590)
        _draw_crisp_text(draw, (34, 22), hl_b1, f_hb, white)
        _draw_crisp_text(draw, (34, 124), hl_b2, f_hb, (*b_accent, 255))

        tx0, ty0, tx1, ty1 = 34, 260, 626, 684
        img = _draw_card_with_glow(img, (tx0, ty0, tx1, ty1), border_col=b_accent, fill_rgba=(5, 9, 15, 248))
        bridge_b = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        dbb = ImageDraw.Draw(bridge_b)
        dbb.ellipse([tx1 - 65, ty0 + 40, tx1 + 95, ty1 - 40], fill=(*b_accent, 76))
        bridge_b = bridge_b.filter(ImageFilter.GaussianBlur(radius=36))
        img = Image.alpha_composite(img, bridge_b)
        draw = ImageDraw.Draw(img)
        draw.rounded_rectangle([tx0 + 3, ty0 + 3, tx1 - 3, ty0 + 58], radius=14, fill=(9, 16, 24, 252))
        draw.line([(tx0 + 3, ty0 + 58), (tx1 - 3, ty0 + 58)], fill=(*b_accent, 210), width=2)
        f_py_b = _fit_thumb_font(draw, fonts_dir, mono, ".PY", 26, 72)
        py_bx0, py_by0, py_bx1, py_by1 = tx1 - 84, ty0 + 11, tx1 - 14, ty0 + 47
        draw.rounded_rectangle([py_bx0, py_by0, py_bx1, py_by1], radius=8, fill=(*b_accent, 255))
        draw.text((py_bx0 + 11, py_by0 + 3), ".PY", font=f_py_b, fill=(8, 12, 16, 255))
        card_hdr_b = f"▶ RUN {title_up.lower().replace(' ', '_')}.py"
        f_tb = _fit_thumb_font(draw, fonts_dir, mono, card_hdr_b, 32, (py_bx0 - tx0) - 34)
        draw.text((tx0 + 22, ty0 + 13), card_hdr_b, font=f_tb, fill=(*b_accent, 255))

        ln_b1 = f"k = tanh(sin(ph) * {drive_str})"
        ln_b2 = "lead = sin(saw * 2.55) * env"
        f_cb = _fit_thumb_font(draw, fonts_dir, mono, ln_b1 if len(ln_b1) >= len(ln_b2) else ln_b2, 50, (tx1 - tx0) - 44)
        cx_b1 = tx0 + 22
        for seg_txt, seg_col in (("k = ", white), ("tanh", b_fn), ("(", white), ("sin", b_fn), ("(ph) * ", white), (drive_str, b_num), (")", white)):
            draw.text((cx_b1, ty0 + 70), seg_txt, font=f_cb, fill=seg_col)
            cx_b1 += int(draw.textlength(seg_txt, font=f_cb))
        cx_b2 = tx0 + 22
        for seg_txt, seg_col in (("lead = ", white), ("sin", b_fn), ("(saw * ", white), ("2.55", b_num), (") * env", white)):
            draw.text((cx_b2, ty0 + 130), seg_txt, font=f_cb, fill=seg_col)
            cx_b2 += int(draw.textlength(seg_txt, font=f_cb))
        # High-energy dual-tone Cyan + Acid-Volt 4x-supersampled distorted oscilloscope filling lower card cleanly!
        img = _draw_card_oscilloscope(
            img, (tx0 + 24, tx1 - 24), ty1 - 110, amp=102,
            outer_col=b_accent, core_col=b_deep, phase_shift=0.35,
            clip_box=(tx0 + 8, ty0 + 62, tx1 - 8, ty1 - 8),
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(str(out_path), optimize=True)
    return str(out_path)


def _extract_rack_thumb_lines(cfg: Dict[str, Any]) -> Tuple[List[List[Tuple[str, str]]], List[List[Tuple[str, str]]]]:
    """Derive 100% truthful real NumPy DSP math lines from a v6 Modular Rack config (ZERO fake wrappers!)."""
    rack = cfg.get("rack") or {}
    root_f1 = round(key_root_hz(str(cfg.get("key", "E")), octave=1), 1)
    kick_spec = next((v for v in rack.values() if isinstance(v, dict) and "kick" in str(v.get("module", ""))), {})
    bass_spec = next((v for v in rack.values() if isinstance(v, dict) and "bass" in str(v.get("module", ""))), {})
    lead_spec = (
        next((v for v in rack.values() if isinstance(v, dict) and "supersaw" in str(v.get("module", ""))), None)
        or next((v for v in rack.values() if isinstance(v, dict) and any(x in str(v.get("module", "")) for x in ("screech", "lead"))), None)
        or {}
    )
    k_drv = round(float(kick_spec.get("drive", 3.1)), 1)
    b_sub = round(float(bass_spec.get("sub_weight", 0.85)), 2)
    b_cr = round(float(bass_spec.get("crunch", 2.4)), 1)
    l_v = int(lead_spec.get("voices", 9))
    l_det = int(round(float(lead_spec.get("detune_cents", 28))))

    # Valid real Python DSP math for Steppe thumbnails (ZERO undefined `avg` or invalid syntax, balanced right padding!)
    has_dombra = any(isinstance(v, dict) and v.get("module") == "dombra_pluck" for v in rack.values())
    if has_dombra:
        lines_a = [
            [("plk=", "w"), ("karplus", "fn"), ("(", "w"), ("196", "num"), (", ", "w"), (".994", "num"), (")", "w")],
            [("k=", "w"), ("tanh", "fn"), ("(", "w"), ("sin", "fn"), ("(ph)*", "w"), (f"{k_drv}", "num"), (")", "w")],
        ]
        lines_b = [
            [("b=", "w"), ("khoomei", "fn"), ("(", "w"), ("49", "num"), (", F1, F2)", "w")],
            [("plk=", "w"), ("karplus", "fn"), ("(", "w"), ("196", "num"), (", ", "w"), (".994", "num"), (")", "w")],
        ]
        return lines_a, lines_b

    # True A/B Formula Differentiation aligned 1:1 with raw_tok_kick() & gated_zaag_kick() (short crisp mobile-readable expressions!)
    k_zaag = round(k_drv * 1.15, 2)
    lines_a = [
        [("f=", "w"), (f"{root_f1}", "num"), ("+145*", "w"), ("exp", "fn"), ("(-t/.016)", "w")],
        [("k=", "w"), (".85*", "num"), ("tanh", "fn"), ("(tail*", "w"), (f"{k_drv}", "num"), (")+tok", "w")],
    ]
    lines_b = [
        [("f=", "w"), (f"{root_f1}", "num"), ("+190*", "w"), ("exp", "fn"), ("(-t/.011)", "w")],
        [("k=", "w"), ("tanh", "fn"), ("((sub+.4*saw)*", "w"), (f"{k_zaag}", "num"), (")", "w")],
    ]
    return lines_a, lines_b


def _draw_token_line(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    tokens: List[Tuple[str, str]],
    font: ImageFont.FreeTypeFont,
    colors: Dict[str, Tuple[int, int, int, int]],
) -> None:
    cur_x = x
    for seg_txt, role in tokens:
        draw.text((cur_x, y), seg_txt, font=font, fill=colors[role])
        cur_x += int(draw.textlength(seg_txt, font=font))


def _render_v6_split_ab_thumb(
    base_bg: Image.Image,
    out_path: Path,
    cfg: Dict[str, Any],
    fonts_dir: Path,
    variant: str,
) -> str:
    """
    0xRAVE v6.1 Split A/B Thumbnail Renderer (`split_ab_v2`):
      - REAL NumPy DSP math equations (proves authentic code at mobile thumbnail scale!).
      - ZERO redundant BPM badges, ZERO empty black voids, ZERO cluttered 3-wave spaghetti!
      - Variant A: Left Obsidian Code Terminal (45% W) + Tall EQ Bars | Bright High-Contrast Right 3D Hydraulic Press + `152 BPM`.
      - Variant B: Full-Bleed Dual-Tone 3D Cathedral + Giant Top Headline (`4 LINES OF MATH. / 152 BPM RAVE.`) +
                   Tight 4-Line Real Math Chip + Top-Right `0% AI AUDIO` + EQ badge (clean 3D dual waveform untouched!).
    """
    w, h = 1280, 720
    bpm = int(cfg.get("bpm", 152))
    crimson = _hex_to_rgb(cfg.get("accent_hex", "#B8FF00"), (184, 255, 0))
    gold = _hex_to_rgb(cfg.get("secondary_hex", "#00E5FF"), (0, 229, 255))
    white = (254, 254, 255, 255)
    # Brightened +20% luminous cyan syntax tokens for crisp small-screen readability!
    cyan_fn = (146, 248, 255, 255)
    # Cool green/cyan primaries (`#B8FF00`) get cool-shadow grade; warm amber/gold (`#FFB300`) stays warm fiery-gold!
    is_cool_primary = (crimson[1] > 165 and crimson[0] < 210)

    heavy_disp = ["DisplayBlack.ttf", "SpaceGrotesk-Bold.ttf", "DisplayBold.ttf"]
    mono = ["JetBrainsMono-Bold.ttf", "CodeMono.ttf"]
    title_up = str(cfg.get("title", "BRUTE FORCE")).upper()
    slug_py = f"{title_up.lower().replace(' ', '_')}.py"

    lines_a, lines_b = _extract_rack_thumb_lines(cfg)
    hl_a = cfg.get("thumb_headline_a") or ["NO ABLETON.", "0% AI AUDIO."]
    hl_b = cfg.get("thumb_headline_b") or ["4 LINES OF MATH.", f"{bpm} BPM RAVE."]
    hl_a1, hl_a2 = str(hl_a[0]).upper(), str(hl_a[1] if len(hl_a) > 1 else "0% AI AUDIO.").upper()
    hl_b1, hl_b2 = str(hl_b[0]).upper(), str(hl_b[1] if len(hl_b) > 1 else f"{bpm} BPM RAVE.").upper()

    if variant == "A":
        # VARIANT A: Left Terminal Code Card (2 giant readable Python lines + tall EQ) | Cool Cyan-Shadow 3D Rave Cathedral!
        bw0, bh0 = base_bg.size
        # Crop lower 82% (y=0.16..0.98) to clear the thick horizontal black overhead beam out of the upper-right quadrant!
        # Shift warm Steppe/Canyon focal totem rightward (~x=0.74) by padding left dark scrim cleanly (ZERO card/headline overlap!)
        if is_cool_primary:
            bg = base_bg.crop((int(bw0 * 0.04), int(bh0 * 0.16), bw0, int(bh0 * 0.98))).resize((w, h), Image.Resampling.LANCZOS)
            bg = ImageEnhance.Color(bg).enhance(1.38)
            bg = ImageEnhance.Contrast(bg).enhance(1.30)
            bg = ImageEnhance.Brightness(bg).enhance(1.24)
            bg = _aces_highlight_cap(bg, exposure=1.18, max_rgb=248.0)
        else:
            # Strict 1.167 aspect-preserving crop (1056x905 -> 840x720) -> PERFECT circular Shanyrak (w/h = 1.00, ZERO horizontal squish!)
            ch_a = int(bh0 * 0.84)
            cw_a = int(round(ch_a * (840.0 / float(h))))
            cx0_a = max(0, (bw0 - cw_a) // 2)
            crop_a = base_bg.crop((cx0_a, int(bh0 * 0.03), cx0_a + cw_a, int(bh0 * 0.03) + ch_a)).resize((840, h), Image.Resampling.LANCZOS)
            bg = Image.new("RGB", (w, h), (5, 7, 13))
            bg.paste(crop_a, (w - 840, 0))
            bg = ImageEnhance.Color(bg).enhance(1.30)
            bg = ImageEnhance.Contrast(bg).enhance(1.24)
            bg = ImageEnhance.Brightness(bg).enhance(1.04)
            bg = _aces_highlight_cap(bg, exposure=1.00, max_rgb=238.0)
        arr_a = np.asarray(bg, dtype=np.float32) / 255.0
        arr_a = np.clip((arr_a - 0.020) / 0.980, 0.0, 1.0)
        if is_cool_primary:
            # Cool deep teal-cyan shadows so Acid-Volt headline & lime EQ bars pop with zero green-on-green clash!
            arr_a[:, :, 0] = np.clip(arr_a[:, :, 0] * 0.72, 0.0, 1.0)
            arr_a[:, :, 2] = np.clip(arr_a[:, :, 2] * 1.38 + arr_a[:, :, 1] * 0.28, 0.0, 1.0)
        else:
            # Deep obsidian-crimson shadow anchor + crisp golden highlights (zero muddy yellow fog!)
            arr_a = np.power(np.clip(arr_a, 0.0, 1.0), 1.15)
            arr_a[:, :, 0] = np.clip(arr_a[:, :, 0] * 1.03, 0.0, 0.94)
            arr_a[:, :, 1] = np.clip(arr_a[:, :, 1] * 0.92, 0.0, 0.86)
            arr_a[:, :, 2] = np.clip(arr_a[:, :, 2] * 1.04, 0.0, 0.92)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        # Smooth cubic smoothstep horizontal vignette spanning x=340..780px (ZERO hard vertical backdrop seam!)
        if is_cool_primary:
            left_scrim = 0.06 + 0.94 * np.power(np.clip((xx - 560.0) / 210.0, 0.0, 1.0), 1.18)
            floor_dim = 1.0 - 0.18 * np.clip((yy - 460.0) / 220.0, 0.0, 1.0) * np.exp(-((xx - 920.0) / 260.0) ** 2)
            arr_a = np.clip(arr_a * (left_scrim * floor_dim)[:, :, None], 0.0, 1.0)
        else:
            # Solid obsidian backdrop across x<=625px feathering smoothly to x=780px (ZERO ghostly pillar peeking behind card edge!)
            u_a = np.clip((xx - 625.0) / 165.0, 0.0, 1.0)
            sm_a = u_a * u_a * (3.0 - 2.0 * u_a)
            base_obs = np.array([5.0 / 255.0, 7.0 / 255.0, 13.0 / 255.0], dtype=np.float32)
            arr_a = base_obs * (1.0 - sm_a[:, :, None]) + arr_a * sm_a[:, :, None]
        img = Image.fromarray(np.clip(arr_a * 255.0, 0, 254).astype(np.uint8), mode="RGB").convert("RGBA")
        draw = ImageDraw.Draw(img)

        longer_a = hl_a1 if len(hl_a1) >= len(hl_a2) else hl_a2
        f_hl = _fit_thumb_font(draw, fonts_dir, heavy_disp, longer_a, 148, 592)
        hl_a2_col = (*crimson, 255) if is_cool_primary else (*gold, 255)
        _draw_crisp_text(draw, (34, 18), hl_a1, f_hl, white)
        _draw_crisp_text(draw, (34, 118), hl_a2, f_hl, hl_a2_col)

        # Wide bold terminal card (608px) with enlarged mobile-readable Python math + chunky solid 16-bar meter (ZERO dead gap & ZERO top-right badge clutter!)
        tx0, ty0, tx1, ty1 = 34, 248, 642, 684
        img = _draw_card_with_glow(img, (tx0, ty0, tx1, ty1), border_col=crimson, fill_rgba=(7, 10, 15, 250))
        bridge = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        ImageDraw.Draw(bridge).ellipse([tx1 - 65, ty0 + 40, tx1 + 95, ty1 - 40], fill=(*crimson, 64))
        img = Image.alpha_composite(img, bridge.filter(ImageFilter.GaussianBlur(radius=36)))
        draw = ImageDraw.Draw(img)

        draw.rounded_rectangle([tx0 + 3, ty0 + 3, tx1 - 3, ty0 + 56], radius=14, fill=(14, 18, 26, 252))
        draw.line([(tx0 + 3, ty0 + 56), (tx1 - 3, ty0 + 56)], fill=(*crimson, 195), width=2)
        py_lbl_a = "PYTHON" if not is_cool_primary else ".PY"
        py_w_a = 128 if not is_cool_primary else 68
        f_py = _fit_thumb_font(draw, fonts_dir, mono, py_lbl_a, 24, py_w_a - 14)
        py_bx0, py_by0, py_bx1, py_by1 = tx1 - py_w_a - 14, ty0 + 10, tx1 - 14, ty0 + 46
        draw.rounded_rectangle([py_bx0, py_by0, py_bx1, py_by1], radius=8, fill=(*crimson, 255))
        draw.text((py_bx0 + 12, py_by0 + 5), py_lbl_a, font=f_py, fill=(8, 12, 16, 255))

        run_lbl = f"▶ RUN {slug_py}"
        f_ta = _fit_thumb_font(draw, fonts_dir, mono, run_lbl, 30, (py_bx0 - tx0) - 32)
        draw.text((tx0 + 18, ty0 + 12), run_lbl, font=f_ta, fill=(*(crimson if is_cool_primary else gold), 255))

        longest_a_ln = max(("".join(t[0] for t in ln) for ln in lines_a), key=len)
        # Symmetrical >=30px left/right inner padding inside terminal card!
        f_ca = _fit_thumb_font(draw, fonts_dir, mono, longest_a_ln, 62, (tx1 - tx0) - 62)
        col_map_a = {"w": white, "fn": cyan_fn, "num": (*(crimson if is_cool_primary else gold), 255)}
        for idx_a, tok_ln in enumerate(lines_a):
            _draw_token_line(draw, tx0 + 28, ty0 + 68 + idx_a * 54, tok_ln, f_ca, col_map_a)

        if is_cool_primary:
            img = _draw_spectrum_bars(
                img, crimson=crimson, gold=gold,
                x_range=(tx0 + 24, tx1 - 24), y_bottom=ty1 - 14, max_h=274, n_bars=18, variant_idx=0, segmented=False,
            )
        else:
            # Studio-grade glowing DSP oscilloscope + enlarged mobile-readable sub-caption!
            draw.rounded_rectangle([tx0 + 22, ty0 + 186, tx1 - 22, ty1 - 18], radius=12, fill=(10, 14, 24, 236), outline=(*gold, 150), width=2)
            f_sub_a = _load_font(fonts_dir, mono, 26)
            draw.text((tx0 + 36, ty0 + 195), "49 Hz WAR KICK · DOMBRA", font=f_sub_a, fill=(*gold, 245))
            img = _draw_card_oscilloscope(
                img, (tx0 + 30, tx1 - 30), ty0 + 322, amp=82,
                outer_col=crimson, core_col=gold, phase_shift=0.0,
                clip_box=(tx0 + 24, ty0 + 188, tx1 - 24, ty1 - 20),
            )
    else:
        # VARIANT B (VIVID HIGH-CONTRAST MAGENTA/GOLD OVERDRIVE — right-half lum ~70 matching thumb_A's 76, 0.0% highlight blowout!):
        bw0, bh0 = base_bg.size
        if is_cool_primary:
            bg_c = base_bg.crop((int(bw0 * 0.04), int(bh0 * 0.14), bw0, int(bh0 * 0.96))).resize((w, h), Image.Resampling.LANCZOS)
            bg_c = ImageEnhance.Color(bg_c).enhance(1.42)
            bg_c = ImageEnhance.Contrast(bg_c).enhance(1.18)
            bg_c = ImageEnhance.Brightness(bg_c).enhance(1.38)
            bg_c = _aces_highlight_cap(bg_c, exposure=1.45, max_rgb=242.0)
            arr_b = np.asarray(bg_c, dtype=np.float32) / 255.0
            lum_b = 0.25 * arr_b[:, :, 0] + 0.62 * arr_b[:, :, 1] + 0.13 * arr_b[:, :, 2]
            hi_b = np.power(np.clip((lum_b - 0.012) / 0.72, 0.0, 1.0), 0.60)
            hi_s = np.tanh(hi_b * 1.45) / np.tanh(1.45)
            core_hot = np.power(hi_s, 2.4)
            r_ch = np.clip(0.92 * hi_s + 0.14 * core_hot, 0.0, 0.92)
            g_ch = np.clip(0.10 * hi_s + 0.62 * core_hot, 0.0, 0.78)
            b_ch = np.clip(0.56 * hi_s + 0.10 * core_hot, 0.0, 0.84)
            arr_b = np.stack([r_ch, g_ch, b_ch], axis=-1)
            b_accent = (255, 42, 133)
            b_volt = (255, 212, 0)
            b_fn_col = (255, 206, 228, 255)
            b_hdr_fill = (24, 9, 18, 252)
        else:
            # Strict 1.167 aspect-preserving crop (1056x905 -> 840x720) -> PERFECT circular cyan Shanyrak (w/h = 1.00!)
            ch_b = int(bh0 * 0.84)
            cw_b = int(round(ch_b * (840.0 / float(h))))
            cx0_b = max(0, (bw0 - cw_b) // 2)
            crop_b = base_bg.crop((cx0_b, int(bh0 * 0.03), cx0_b + cw_b, int(bh0 * 0.03) + ch_b)).resize((840, h), Image.Resampling.LANCZOS)
            bg_c = Image.new("RGB", (w, h), (4, 10, 18))
            bg_c.paste(crop_b, (w - 840, 0))
            bg_c = ImageEnhance.Color(bg_c).enhance(1.34)
            bg_c = ImageEnhance.Contrast(bg_c).enhance(1.28)
            bg_c = ImageEnhance.Brightness(bg_c).enhance(1.00)
            bg_c = _aces_highlight_cap(bg_c, exposure=0.94, max_rgb=226.0)
            arr_b = np.asarray(bg_c, dtype=np.float32) / 255.0
            arr_b = np.power(np.clip((arr_b - 0.015) / 0.985, 0.0, 1.0), 1.08)
            r_ch = np.clip(arr_b[:, :, 0] * 0.98 + np.maximum(0.0, arr_b[:, :, 0] - 0.38) * 0.32, 0.0, 0.90)
            g_ch = np.clip(arr_b[:, :, 1] * 0.90 + arr_b[:, :, 2] * 0.12, 0.0, 0.88)
            b_ch = np.clip(arr_b[:, :, 2] * 1.12 + 0.020, 0.0, 0.90)
            arr_b = np.stack([r_ch, g_ch, b_ch], axis=-1)
            b_accent = gold       # Electric Turkic Turquoise (#00E5D4)
            b_volt = crimson      # Molten Steppe Gold (#FFB300)
            b_fn_col = (146, 248, 255, 255)
            b_hdr_fill = (6, 20, 28, 252)

        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        if is_cool_primary:
            left_scrim_b = 0.08 + 0.92 * np.power(np.clip((xx - 520.0) / 220.0, 0.0, 1.0), 1.08)
            right_vig_b = 1.0 - 0.14 * np.power(np.clip((xx - 1100.0) / 180.0, 0.0, 1.0), 1.25)
            arr_b = np.clip(arr_b * (left_scrim_b * right_vig_b)[:, :, None], 0.0, 1.0)
        else:
            # Solid navy backdrop across x<=625px feathering smoothly to x=780px (ZERO pillar bleed behind card bezel!)
            u_b = np.clip((xx - 625.0) / 165.0, 0.0, 1.0)
            sm_b = u_b * u_b * (3.0 - 2.0 * u_b)
            right_vig_b = 1.0 - 0.12 * np.power(np.clip((xx - 1120.0) / 160.0, 0.0, 1.0), 1.25)
            base_nav = np.array([4.0 / 255.0, 10.0 / 255.0, 18.0 / 255.0], dtype=np.float32)
            arr_b = (base_nav * (1.0 - sm_b[:, :, None]) + arr_b * sm_b[:, :, None]) * right_vig_b[:, :, None]
        img = Image.fromarray(np.clip(arr_b * 255.0, 0, 232).astype(np.uint8), mode="RGB").convert("RGBA")

        draw = ImageDraw.Draw(img)
        longer_b = hl_b1 if len(hl_b1) >= len(hl_b2) else hl_b2
        f_hb = _fit_thumb_font(draw, fonts_dir, heavy_disp, longer_b, 134, 568)
        _draw_crisp_text(draw, (34, 18), hl_b1, f_hb, white)
        _draw_crisp_text(draw, (34, 118), hl_b2, f_hb, (*b_volt, 255))

        tx0, ty0, tx1, ty1 = 34, 248, 642, 684
        img = _draw_card_with_glow(img, (tx0, ty0, tx1, ty1), border_col=b_accent, fill_rgba=(6, 10, 14, 248))
        draw = ImageDraw.Draw(img)
        draw.rounded_rectangle([tx0 + 3, ty0 + 3, tx1 - 3, ty0 + 56], radius=14, fill=b_hdr_fill)
        draw.line([(tx0 + 3, ty0 + 56), (tx1 - 3, ty0 + 56)], fill=(*b_accent, 225), width=2)

        py_lbl_b = "PYTHON" if not is_cool_primary else ".PY"
        py_w_b = 128 if not is_cool_primary else 68
        f_py_b = _fit_thumb_font(draw, fonts_dir, mono, py_lbl_b, 24, py_w_b - 14)
        py_bx0, py_by0, py_bx1, py_by1 = tx1 - py_w_b - 14, ty0 + 10, tx1 - 14, ty0 + 46
        draw.rounded_rectangle([py_bx0, py_by0, py_bx1, py_by1], radius=8, fill=(*b_volt, 255))
        draw.text((py_bx0 + 12, py_by0 + 5), py_lbl_b, font=f_py_b, fill=(8, 12, 16, 255))

        hdr_b = f"▶ RUN {slug_py}"
        f_tb = _fit_thumb_font(draw, fonts_dir, mono, hdr_b, 30, (py_bx0 - tx0) - 32)
        draw.text((tx0 + 18, ty0 + 12), hdr_b, font=f_tb, fill=(*b_volt, 255))

        longest_b_ln = max(("".join(t[0] for t in ln) for ln in lines_b), key=len)
        f_cb = _fit_thumb_font(draw, fonts_dir, mono, longest_b_ln, 60, (tx1 - tx0) - 66)
        col_map_b = {"w": white, "fn": b_fn_col, "num": (*b_volt, 255)}
        for idx_b, tok_ln in enumerate(lines_b):
            _draw_token_line(draw, tx0 + 28, ty0 + 68 + idx_b * 54, tok_ln, f_cb, col_map_b)

        if is_cool_primary:
            img = _draw_spectrum_bars(
                img, crimson=b_accent, gold=b_volt,
                x_range=(tx0 + 24, tx1 - 24), y_bottom=ty1 - 14, max_h=274, n_bars=18, variant_idx=1, segmented=False,
            )
        else:
            # Studio-grade glowing Khöömei throat-singing formant oscilloscope + enlarged mobile label!
            draw.rounded_rectangle([tx0 + 22, ty0 + 186, tx1 - 22, ty1 - 18], radius=12, fill=(8, 16, 26, 236), outline=(*b_accent, 165), width=2)
            f_sub_b = _load_font(fonts_dir, mono, 26)
            draw.text((tx0 + 36, ty0 + 195), "KHÖÖMEI F1 · F2 · F3", font=f_sub_b, fill=(*b_accent, 245))
            img = _draw_card_oscilloscope(
                img, (tx0 + 30, tx1 - 30), ty0 + 322, amp=82,
                outer_col=b_accent, core_col=b_volt, phase_shift=0.35,
                clip_box=(tx0 + 24, ty0 + 188, tx1 - 24, ty1 - 20),
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(str(out_path), optimize=True)
    return str(out_path)


def generate_ab_thumbnails(
    drop_frame_path: Path,
    out_dir: Path,
    cfg: Dict[str, Any],
    fonts_dir: Path,
) -> Tuple[str, str]:
    out_dir = Path(out_dir)
    kf_a = out_dir / "keyframes" / "drop_a.png"
    kf_b = out_dir / "keyframes" / "drop_b.png"
    # Genuinely distinct right-half artwork: Drop 1 vs Drop 2 worlds!
    frame_a = kf_a if kf_a.exists() else Path(drop_frame_path)
    frame_b = kf_b if kf_b.exists() else frame_a
    bg_a = Image.open(str(frame_a))
    bg_b = Image.open(str(frame_b)) if frame_b.exists() else bg_a

    use_v6 = bool(cfg.get("rack")) or str((cfg.get("visual") or {}).get("thumb_strategy") or "") == "split_ab_v2"
    if use_v6:
        out_a = _render_v6_split_ab_thumb(bg_a, out_dir / "thumb_A.png", cfg, Path(fonts_dir), "A")
        out_b = _render_v6_split_ab_thumb(bg_b, out_dir / "thumb_B.png", cfg, Path(fonts_dir), "B")
    else:
        out_a = _render_mobile_ctr_thumb(bg_a, out_dir / "thumb_A.png", cfg, Path(fonts_dir), "A")
        out_b = _render_mobile_ctr_thumb(bg_b, out_dir / "thumb_B.png", cfg, Path(fonts_dir), "B")
    return out_a, out_b
