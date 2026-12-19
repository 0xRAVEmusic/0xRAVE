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
    ss = 2
    glow = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
    core = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
    dg = ImageDraw.Draw(glow)
    dc = ImageDraw.Draw(core)
    xs = np.linspace(float(x_range[0]), float(x_range[1]), 340)
    u = (xs - x_range[0]) / max(1.0, float(x_range[1] - x_range[0]))
    if phase_shift > 0.1:
        # Distinct wavefold acid/hoover waveform silhouette for Variant B (never recycles Variant A's curve!)
        env = (np.sin(np.pi * u) ** 0.55) * (0.48 + 0.62 * np.exp(-((u - 0.62) / 0.16) ** 2) + 0.44 * np.exp(-((u - 0.24) / 0.12) ** 2))
        wave = np.sin(2.1 * (0.62 * np.sin(2.0 * np.pi * (3.2 * u + 0.35)) + 0.38 * np.sin(2.0 * np.pi * (9.5 * u)))) * env
    else:
        env = (np.sin(np.pi * u) ** 0.62) * (0.58 + 0.72 * np.exp(-((u - 0.34) / 0.14) ** 2))
        wave = (
            0.56 * np.sin(2.0 * np.pi * 4.5 * u)
            + 0.30 * np.sin(2.0 * np.pi * (12.0 * u + 0.7))
            + 0.16 * np.sin(2.0 * np.pi * 24.0 * u)
        ) * env
    pts = [(float(x * ss), float((y_center - yv * amp) * ss)) for x, yv in zip(xs, wave)]
    dg.line(pts, fill=(*outer_col, 232), width=26)
    dg.line(pts, fill=(*core_col, 248), width=12)
    dc.line(pts, fill=(254, 252, 248, 255), width=6)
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
    """High-contrast top-right trust/audio badge (e.g. '0% AI · 0 SAMPLES' — crisp, clean, zero generic clipart!)."""
    w, h = img.size
    out = img.copy()
    d = ImageDraw.Draw(out)
    f_bpm = _load_font(fonts_dir, mono, 30)
    tw = int(d.textlength(label_txt, font=f_bpm))
    bx1, by0 = w - 28, 26
    bw, bh = tw + (102 if show_bars else 42), 68
    bx0, by1 = bx1 - bw, by0 + bh
    d.rounded_rectangle([bx0 - 4, by0 - 4, bx1 + 4, by1 + 4], radius=14, fill=(4, 5, 10, 224))
    d.rounded_rectangle([bx0, by0, bx1, by1], radius=11, fill=(10, 12, 20, 248), outline=(*crimson, 255), width=3)
    d.text((bx0 + 21, by0 + 18), label_txt, font=f_bpm, fill=(254, 254, 255, 255))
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

    # Deep dark obsidian-charcoal industrial steel backdrop (#06080E) + crisp crimson/amber slash rim-light (NO flat matte brown!)
    rad_spill = np.exp(-(((xx - float(top_x + 40)) / 320.0) ** 2 + ((yy - 360.0) / 340.0) ** 2))
    seam_glow = np.exp(-((np.abs(div_x - xx) / 92.0) ** 2)) * (xx < div_x).astype(np.float32)
    edge_vig = 0.58 + 0.42 * np.exp(-(((xx - 340.0) / 480.0) ** 2 + ((yy - 360.0) / 440.0) ** 2))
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
    cyan_fn = (92, 232, 252, 255)

    heavy_disp = ["DisplayBlack.ttf", "SpaceGrotesk-Bold.ttf", "DisplayBold.ttf"]
    mono = ["JetBrainsMono-Bold.ttf", "CodeMono.ttf"]
    title_up = str(cfg.get("title", "IRON SIGNAL")).upper()

    if variant == "A":
        # FLAGSHIP A (Split Crimson/Gold Portal): Centered right-panel focal core (ZERO right-edge clipping at x=1280!),
        # YouTube Dark Mode rim-separated charcoal left panel + authentic NumPy DSP expression!
        bw0, bh0 = base_bg.size
        # Shift viewport right on source so the ~61%-x portal moves ~120px LEFT into dead-center of the right 45% panel!
        crop_l = int(bw0 * 0.19)
        crop_t = int(bh0 * 0.07)
        crop_r = bw0
        crop_b = int(bh0 * 0.89)
        bg = base_bg.crop((crop_l, crop_t, crop_r, crop_b)).resize((w, h), Image.Resampling.LANCZOS)
        bg = ImageEnhance.Color(bg).enhance(1.30)
        bg = ImageEnhance.Contrast(bg).enhance(1.26)
        bg = ImageEnhance.Brightness(bg).enhance(1.12)
        bg = _aces_highlight_cap(bg, exposure=1.18, max_rgb=236.0)
        img = bg.convert("RGBA")

        panel_a = _build_integrated_diagonal_panel(w, h, top_x=736, bot_x=688, crimson=crimson, gold=gold)
        img = Image.alpha_composite(img, panel_a)
        draw = ImageDraw.Draw(img)

        # Enlarged hero display headlines with +14px extra right breathing room before the orange diagonal slash!
        f_hl = _fit_thumb_font(draw, fonts_dir, heavy_disp, "JUST PYTHON.", 144, 572)
        _draw_crisp_text(draw, (34, 24), "NO ABLETON.", f_hl, white)
        _draw_crisp_text(draw, (34, 132), "JUST PYTHON.", f_hl, (*gold, 255))

        # Hybrid Flagship A: `NO ABLETON. / JUST PYTHON.` + pure 0xRAVE terminal header + enlarged mobile code!
        ca1 = "k = tanh(sin(ph) * 1.55)"
        ca2 = "acid = lpf303(saw, 750)"
        f_ca = _fit_thumb_font(draw, fonts_dir, mono, ca1, 54, 550)
        tx0, ty0, tx1, ty1 = 34, 256, 626, 680
        img = _draw_card_with_glow(img, (tx0, ty0, tx1, ty1), border_col=crimson, fill_rgba=(9, 11, 18, 254))
        bridge = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        db = ImageDraw.Draw(bridge)
        db.ellipse([tx1 - 65, ty0 + 40, tx1 + 95, ty1 - 40], fill=(*crimson, 68))
        bridge = bridge.filter(ImageFilter.GaussianBlur(radius=36))
        img = Image.alpha_composite(img, bridge)
        draw = ImageDraw.Draw(img)
        # Pure 0xRAVE brutalist terminal bar (no generic 3-dot macOS chrome!)
        draw.rounded_rectangle([tx0 + 3, ty0 + 3, tx1 - 3, ty0 + 60], radius=14, fill=(16, 18, 28, 252))
        draw.line([(tx0 + 3, ty0 + 60), (tx1 - 3, ty0 + 60)], fill=(*crimson, 195), width=2)
        run_lbl_a = f"▶ RUN {title_up.lower().replace(' ', '_')}.py"
        f_ta = _fit_thumb_font(draw, fonts_dir, mono, run_lbl_a, 34, (tx1 - tx0) - 44)
        draw.text((tx0 + 22, ty0 + 13), run_lbl_a, font=f_ta, fill=(*gold, 255))
        cx1 = tx0 + 22
        for seg_txt, seg_col in (("k = ", white), ("tanh", cyan_fn), ("(", white), ("sin", cyan_fn), ("(ph) * ", white), ("1.55", (*gold, 255)), (")", white)):
            draw.text((cx1, ty0 + 76), seg_txt, font=f_ca, fill=seg_col)
            cx1 += int(draw.textlength(seg_txt, font=f_ca))
        cx2 = tx0 + 22
        for seg_txt, seg_col in (("acid = ", white), ("lpf303", cyan_fn), ("(saw, ", white), ("750", (*gold, 255)), (")", white)):
            draw.text((cx2, ty0 + 144), seg_txt, font=f_ca, fill=seg_col)
            cx2 += int(draw.textlength(seg_txt, font=f_ca))
        # STRICTLY clamped & clipped inside terminal card inner bounds (ZERO right-border overflow!)
        img = _draw_card_oscilloscope(
            img, (tx0 + 24, tx1 - 24), ty1 - 102, amp=88,
            outer_col=crimson, core_col=gold, phase_shift=0.0,
            clip_box=(tx0 + 8, ty0 + 62, tx1 - 8, ty1 - 8),
        )
        img = _draw_club_audio_badge(img, "0% AI AUDIO · 0 SAMPLES", crimson, gold, fonts_dir, mono, show_bars=False)
    else:
        # CHALLENGER B — HIGH-CONTRAST ELECTRIC ICE-CYAN & ACID-GOLD FULL-CANVAS A/B CHALLENGER:
        # Crisp exposed hexagonal/diamond cathedral (ZERO blown-out white center blob!), shifted right to clear headline,
        # curiosity-first headline (`NO DAW. / PYTHON RAVE.`), ZERO title/BPM duplication, & crisp 2-line NumPy card!
        bw0, bh0 = base_bg.size
        crop_l = int(bw0 * 0.01)
        crop_t = int(bh0 * 0.04)
        crop_r = int(bw0 * 0.87)
        crop_b = int(bh0 * 0.92)
        bg_c = base_bg.crop((crop_l, crop_t, crop_r, crop_b)).resize((w, h), Image.Resampling.LANCZOS)
        bg_c = ImageEnhance.Contrast(bg_c).enhance(1.32)
        # Controlled -40% highlight exposure preserves crisp industrial hexagonal/diamond turbine detail (ZERO white glare!)
        bg_c = _aces_highlight_cap(bg_c, exposure=0.80, max_rgb=222.0)
        arr_raw = np.asarray(bg_c, dtype=np.float32) / 255.0
        lum_b = 0.35 * arr_raw[:, :, 0] + 0.50 * arr_raw[:, :, 1] + 0.15 * arr_raw[:, :, 2]
        hi_b = np.power(np.clip(lum_b * 1.06, 0.0, 1.0), 1.12)
        c_r = np.clip(0.02 + 0.08 * hi_b + 0.42 * np.power(hi_b, 2.8), 0.0, 0.86)
        c_g = np.clip(0.05 + 0.66 * hi_b + 0.18 * np.power(hi_b, 2.2), 0.0, 0.92)
        c_b = np.clip(0.10 + 0.86 * hi_b, 0.0, 0.96)
        arr_b = np.stack([c_r, c_g, c_b], axis=-1)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        hl_scrim = 1.0 - 0.64 * np.exp(-(((xx - 320.0) / 430.0) ** 2 + ((yy - 135.0) / 165.0) ** 2))
        bot_scrim = 1.0 - 0.60 * np.exp(-(((xx - 340.0) / 450.0) ** 2 + ((yy - 565.0) / 185.0) ** 2))
        arr_b = np.clip(arr_b * (hl_scrim * bot_scrim)[:, :, None], 0.0, 1.0)
        img = Image.fromarray(np.clip(arr_b * 255.0, 0, 240).astype(np.uint8), mode="RGB").convert("RGBA")

        ice_cyan = (62, 224, 255)
        deep_cyan = (18, 152, 232)
        draw = ImageDraw.Draw(img)

        # Curiosity-first headline with PYTHON + RAVE (ZERO '0% AI' or '138 BPM' duplication, clears right vortex cleanly!)
        f_hb = _fit_thumb_font(draw, fonts_dir, heavy_disp, "PYTHON RAVE.", 138, 660)
        _draw_crisp_text(draw, (38, 26), "NO DAW.", f_hb, white)
        _draw_crisp_text(draw, (38, 134), "PYTHON RAVE.", f_hb, (*ice_cyan, 255))

        # Sleek obsidian 2-line NumPy card matching thumb_A's mobile legibility (ZERO duplicate '138 BPM'!)
        tx0, ty0, tx1, ty1 = 38, 272, 636, 678
        img = _draw_card_with_glow(img, (tx0, ty0, tx1, ty1), border_col=ice_cyan, fill_rgba=(6, 10, 18, 242))
        draw = ImageDraw.Draw(img)
        draw.rounded_rectangle([tx0 + 3, ty0 + 3, tx1 - 3, ty0 + 58], radius=14, fill=(10, 18, 30, 250))
        draw.line([(tx0 + 3, ty0 + 58), (tx1 - 3, ty0 + 58)], fill=(*ice_cyan, 200), width=2)
        f_tb = _load_font(fonts_dir, mono, 28)
        draw.text((tx0 + 22, ty0 + 14), f"{title_up} · 303 ACID · 48kHz", font=f_tb, fill=(*ice_cyan, 255))

        ln_b1 = "k = tanh(sin(ph) * 1.55)"
        f_cb = _fit_thumb_font(draw, fonts_dir, mono, ln_b1, 50, (tx1 - tx0) - 44)
        cx_b1 = tx0 + 22
        for seg_txt, seg_col in (("k = ", white), ("tanh", (*ice_cyan, 255)), ("(", white), ("sin", (*ice_cyan, 255)), ("(ph) * ", white), ("1.55", (*gold, 255)), (")", white)):
            draw.text((cx_b1, ty0 + 74), seg_txt, font=f_cb, fill=seg_col)
            cx_b1 += int(draw.textlength(seg_txt, font=f_cb))
        cx_b2 = tx0 + 22
        for seg_txt, seg_col in (("acid = ", white), ("lpf303", (*ice_cyan, 255)), ("(saw, ", white), ("750", (*gold, 255)), (")", white)):
            draw.text((cx_b2, ty0 + 138), seg_txt, font=f_cb, fill=seg_col)
            cx_b2 += int(draw.textlength(seg_txt, font=f_cb))
        img = _draw_card_oscilloscope(
            img, (tx0 + 24, tx1 - 24), ty1 - 102, amp=86,
            outer_col=deep_cyan, core_col=ice_cyan, phase_shift=0.45,
            clip_box=(tx0 + 8, ty0 + 60, tx1 - 8, ty1 - 8),
        )
        img = _draw_club_audio_badge(img, "0% AI AUDIO · 0 SAMPLES", ice_cyan, gold, fonts_dir, mono, show_bars=False)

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
    # Genuinely distinct right-half artwork: Drop 1 crimson/gold bullseye vortex on A vs Drop 2 cathedral hexagram on B!
    frame_a = kf_a if kf_a.exists() else Path(drop_frame_path)
    frame_b = kf_b if kf_b.exists() else frame_a
    bg_a = Image.open(str(frame_a))
    bg_b = Image.open(str(frame_b)) if frame_b.exists() else bg_a

    out_a = _render_mobile_ctr_thumb(bg_a, out_dir / "thumb_A.png", cfg, Path(fonts_dir), "A")
    out_b = _render_mobile_ctr_thumb(bg_b, out_dir / "thumb_B.png", cfg, Path(fonts_dir), "B")
    return out_a, out_b
