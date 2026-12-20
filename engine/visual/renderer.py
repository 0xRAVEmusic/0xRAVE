"""
0xRAVE v5.5 Real-Time Broadcast GPU Visual & 60 FPS HUD Renderer:
  - Multi-Pass FP16 HDR (RGBA16F) -> Karis Bright-Pass + 4-Pass Dual-Kawase Bloom Pyramid ->
    Linear ACES Filmic -> Exact Piecewise sRGB OETF + Spatiotemporal Animated Dithering
  - CLAMP_TO_EDGE on ALL scene/bloom/FFT/HUD textures (ZERO wraparound edge bleed!)
  - Exact FFmpeg BT.709 color matrix/primaries/transfer/range tagging (ZERO YouTube color shift!)
  - Fixed upright keyframe capture (`keyframes/drop_a.png`, `drop_b.png`)!
  - Critically-damped CPU camera/state interpolation + sample-exact `u_is_drop2` & `u_is_fakeout`!
"""
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Tuple
import numpy as np
import moderngl
from PIL import Image

from .hud import LiveCodeHUD, hex_to_rgb

FULLSCREEN_VERT = """
#version 330
in vec2 in_pos;
out vec2 v_uv;
void main() {
    v_uv = in_pos * 0.5 + 0.5;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

BLOOM_EXTRACT_FRAG = """
#version 330
in vec2 v_uv;
out vec4 fragColor;
uniform sampler2D u_src;
uniform vec2 u_texel;

vec3 karisSample(vec2 uv) {
    vec3 c = max(vec3(0.0), texture(u_src, uv).rgb);
    float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
    return c / (1.0 + l * 0.35);
}

void main() {
    // 5-tap Karis-weighted bright-pass filter (suppresses specular fireflies cleanly!)
    vec3 c = karisSample(v_uv) * 0.40;
    c += karisSample(v_uv + vec2(u_texel.x, u_texel.y)) * 0.15;
    c += karisSample(v_uv + vec2(-u_texel.x, u_texel.y)) * 0.15;
    c += karisSample(v_uv + vec2(u_texel.x, -u_texel.y)) * 0.15;
    c += karisSample(v_uv + vec2(-u_texel.x, -u_texel.y)) * 0.15;
    float lum = dot(c, vec3(0.2126, 0.7152, 0.0722));
    float soft = smoothstep(0.82, 1.48, lum);
    fragColor = vec4(c * soft, 1.0);
}
"""

BLOOM_BLUR_FRAG = """
#version 330
in vec2 v_uv;
out vec4 fragColor;
uniform sampler2D u_src;
uniform vec2 u_texel;
uniform float u_offset;
void main() {
    vec2 d = u_texel * u_offset;
    vec3 c = texture(u_src, v_uv).rgb * 0.28;
    c += texture(u_src, v_uv + vec2(d.x, d.y)).rgb * 0.18;
    c += texture(u_src, v_uv + vec2(-d.x, d.y)).rgb * 0.18;
    c += texture(u_src, v_uv + vec2(d.x, -d.y)).rgb * 0.18;
    c += texture(u_src, v_uv + vec2(-d.x, -d.y)).rgb * 0.18;
    fragColor = vec4(c, 1.0);
}
"""

COMPOSITE_HDR_FRAG = """
#version 330
in vec2 v_uv;
out vec4 fragColor;
uniform sampler2D u_bg;
uniform sampler2D u_bloom;
uniform sampler2D u_bloom_wide;
uniform sampler2D u_hud;
uniform float u_bloom_strength;
uniform float u_kick;
uniform float u_frame_seed;

float ign(vec2 p) {
    // Spatiotemporal Interleaved Gradient Noise (ZERO H.264 fixed-pattern noise!)
    vec3 magic = vec3(0.06711056, 0.00583715, 52.9829189);
    return fract(magic.z * fract(dot(p + vec2(u_frame_seed * 5.588238, u_frame_seed * 13.1731), magic.xy)));
}

vec3 linearToSrgb(vec3 x) {
    vec3 lo = x * 12.92;
    vec3 hi = 1.055 * pow(max(x, vec3(1e-6)), vec3(1.0 / 2.4)) - 0.055;
    return mix(lo, hi, step(vec3(0.0031308), x));
}

void main() {
    vec2 bg_uv = vec2(v_uv.x, 1.0 - v_uv.y);
    float ca = 0.0016 * u_kick;
    vec2 dir = bg_uv - vec2(0.5);
    vec3 hdr;
    hdr.r = texture(u_bg, clamp(bg_uv + dir * ca, 0.0, 1.0)).r;
    hdr.g = texture(u_bg, bg_uv).g;
    hdr.b = texture(u_bg, clamp(bg_uv - dir * ca, 0.0, 1.0)).b;

    vec3 bloomTight = texture(u_bloom, bg_uv).rgb;
    vec3 bloomWide = texture(u_bloom_wide, bg_uv).rgb;
    vec3 lin = max(vec3(0.0), hdr + (bloomTight * 0.62 + bloomWide * 0.55) * u_bloom_strength);

    // Disciplined ACES Filmic Tone-Mapping in linear HDR space
    vec3 mapped = (lin * (2.51 * lin + 0.03)) / (lin * (2.43 * lin + 0.59) + 0.14);
    mapped = clamp(mapped, 0.0, 1.0);

    // Exact piecewise sRGB OETF + spatiotemporal triangular dithering
    vec3 srgb = linearToSrgb(mapped);
    float dither = (ign(gl_FragCoord.xy) + ign(gl_FragCoord.xy + vec2(17.0, 31.0)) - 1.0) / 255.0;
    srgb = clamp(srgb + dither, 0.0, 1.0);

    vec4 hud = texture(u_hud, vec2(v_uv.x, v_uv.y));
    vec3 outCol = mix(srgb, hud.rgb, hud.a);
    fragColor = vec4(outCol, 1.0);
}
"""


def _rgb_norm(hex_color: str) -> Tuple[float, float, float]:
    r, g, b = hex_to_rgb(hex_color)
    return (r / 255.0, g / 255.0, b / 255.0)


def _has_nvenc() -> bool:
    try:
        res = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=5)
        return "h264_nvenc" in res.stdout
    except Exception:
        return False


def _clamp_tex(tex: moderngl.Texture) -> None:
    tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
    tex.repeat_x = False
    tex.repeat_y = False


def render_gpu_video(
    audio_wav: Path,
    telemetry_npz: Path,
    code_events_json: Path,
    out_mp4: Path,
    cfg: Dict[str, Any],
    shaders_dir: Path,
    fonts_dir: Path,
    is_short: bool = False,
    resolution: Tuple[int, int] | None = None,
    save_drop_frame: Path | None = None,
    use_nvenc: bool = True,
) -> Dict[str, Any]:
    """
    0xRAVE v5.5 Headless ModernGL FP16 HDR -> Dual-Kawase Pyramid Bloom -> 60 FPS HUD -> BT.709 NVENC/x264 Renderer.
    """
    t0 = time.time()
    w, h = resolution or ((1080, 1920) if is_short else (1920, 1080))
    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = out_mp4.with_suffix(".tmp.mp4")

    tel = np.load(str(telemetry_npz))
    fps = int(tel["fps"][0])
    dt = 1.0 / float(max(1, fps))
    times = tel["times"]
    kick_env = tel["kick_env"]
    bass_env = tel["bass_env"]
    acid_env = tel["acid_env"]
    lead_env = tel["lead_env"]
    hat_env = tel["hat_env"]
    fft_bands = tel["fft_bands"]
    step_arr = tel["step"]
    bar_arr = tel["bar"]
    sec_idx_arr = tel["section_idx"]
    n_frames = len(times)
    total_sec = float(times[-1]) if n_frames else 1.0
    bpm = float(cfg.get("bpm", 138.0))

    active_steps_arr = tel["active_steps"] if "active_steps" in tel else np.zeros((n_frames, 16), dtype=np.uint8)
    waveform_arr = tel["waveform"] if "waveform" in tel else np.zeros((n_frames, 64), dtype=np.float32)
    cutoff_arr = tel["cutoff_hz"] if "cutoff_hz" in tel else np.full(n_frames, 1200.0, dtype=np.float32)
    q_arr = tel["res_q"] if "res_q" in tel else np.full(n_frames, 6.0, dtype=np.float32)
    mom_lufs_arr = tel["mom_lufs"] if "mom_lufs" in tel else None
    live_pk_arr = tel["live_peak_db"] if "live_peak_db" in tel else None
    is_fakeout_arr = tel["is_fakeout"] if "is_fakeout" in tel else np.zeros(n_frames, dtype=np.float32)
    is_drop2_arr = tel["is_drop2"] if "is_drop2" in tel else np.zeros(n_frames, dtype=np.float32)

    code_meta = json.loads(Path(code_events_json).read_text(encoding="utf-8"))
    sections = code_meta["sections"]
    events = code_meta["events"]
    measured_qc = code_meta.get("measured_qc", {})

    biome = cfg.get("shader_biome", "raymarch_warehouse")
    shader_file = Path(shaders_dir) / f"{biome}.glsl"
    if not shader_file.exists():
        shader_file = Path(shaders_dir) / "raymarch_warehouse.glsl"
    frag_src = shader_file.read_text(encoding="utf-8")

    ctx = moderngl.create_standalone_context()
    quad_vbo = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype="f4").tobytes())

    bg_prog = ctx.program(vertex_shader=FULLSCREEN_VERT, fragment_shader=frag_src)
    bg_vao = ctx.simple_vertex_array(bg_prog, quad_vbo, "in_pos")

    b_ext_prog = ctx.program(vertex_shader=FULLSCREEN_VERT, fragment_shader=BLOOM_EXTRACT_FRAG)
    b_ext_vao = ctx.simple_vertex_array(b_ext_prog, quad_vbo, "in_pos")

    b_blur_prog = ctx.program(vertex_shader=FULLSCREEN_VERT, fragment_shader=BLOOM_BLUR_FRAG)
    b_blur_vao = ctx.simple_vertex_array(b_blur_prog, quad_vbo, "in_pos")

    comp_prog = ctx.program(vertex_shader=FULLSCREEN_VERT, fragment_shader=COMPOSITE_HDR_FRAG)
    comp_vao = ctx.simple_vertex_array(comp_prog, quad_vbo, "in_pos")

    # FP16 HDR scene + 2-octave Dual-Kawase bloom pyramid (1/2 + 1/4 res), ALL strictly CLAMP_TO_EDGE!
    bg_tex = ctx.texture((w, h), 4, dtype="f2")
    _clamp_tex(bg_tex)
    bg_fbo = ctx.framebuffer(color_attachments=[bg_tex])

    bw, bh = max(64, w // 2), max(64, h // 2)
    bloom_tex_a = ctx.texture((bw, bh), 4, dtype="f2")
    _clamp_tex(bloom_tex_a)
    bloom_fbo_a = ctx.framebuffer(color_attachments=[bloom_tex_a])

    bloom_tex_b = ctx.texture((bw, bh), 4, dtype="f2")
    _clamp_tex(bloom_tex_b)
    bloom_fbo_b = ctx.framebuffer(color_attachments=[bloom_tex_b])

    qw, qh = max(32, w // 4), max(32, h // 4)
    bloom_tex_q1 = ctx.texture((qw, qh), 4, dtype="f2")
    _clamp_tex(bloom_tex_q1)
    bloom_fbo_q1 = ctx.framebuffer(color_attachments=[bloom_tex_q1])

    bloom_tex_q2 = ctx.texture((qw, qh), 4, dtype="f2")
    _clamp_tex(bloom_tex_q2)
    bloom_fbo_q2 = ctx.framebuffer(color_attachments=[bloom_tex_q2])

    out_tex = ctx.texture((w, h), 3)
    _clamp_tex(out_tex)
    out_fbo = ctx.framebuffer(color_attachments=[out_tex])

    fft_tex = ctx.texture((32, 1), 1, dtype="f4")
    _clamp_tex(fft_tex)

    hud_tex = ctx.texture((w, h), 4)
    _clamp_tex(hud_tex)

    hud = LiveCodeHUD(
        w,
        h,
        Path(fonts_dir),
        cfg,
        measured_qc=measured_qc,
        is_short=is_short,
        sections=sections,
        slot_labels=code_meta.get("slot_labels"),
    )

    accent_rgb = _rgb_norm(cfg.get("accent_hex", "#FF2244"))
    sec_rgb = _rgb_norm(cfg.get("secondary_hex", "#FF6A1A"))

    # Select genuinely distinct peak Drop 1 (`drop_a`) vs Drop 2 Climax (`drop_b`) non-fakeout keyframes for A/B thumbnails!
    non_fk = (is_fakeout_arr < 0.5).astype(np.float32)
    energy_score = (kick_env * 0.45 + lead_env * 0.30 + acid_env * 0.25) * non_fk
    d1_mask = np.zeros(n_frames, dtype=np.float32)
    for fi in range(n_frames):
        s_o = sections[min(int(sec_idx_arr[fi]), len(sections) - 1)]
        if float(s_o.get("energy", 0.0)) >= 0.96 and float(is_drop2_arr[fi]) < 0.5:
            d1_mask[fi] = 1.0
    if float(np.max(d1_mask)) > 0.5:
        drop_frame_a = int(np.argmax(energy_score * d1_mask))
    else:
        drop_search_start = int(n_frames * 0.18)
        drop_frame_a = int(drop_search_start + np.argmax(energy_score[drop_search_start:max(drop_search_start + 1, int(n_frames * 0.45))])) if n_frames > 10 else 0
    d2_mask = (is_drop2_arr > 0.5).astype(np.float32)
    if float(np.max(d2_mask)) > 0.5:
        drop_frame_b = int(np.argmax(energy_score * d2_mask))
    else:
        second_start = min(n_frames - 1, int(n_frames * 0.65))
        drop_frame_b = int(second_start + np.argmax(energy_score[second_start:])) if n_frames > 20 else drop_frame_a
    if abs(drop_frame_b - drop_frame_a) < 30 and n_frames > 60:
        drop_frame_b = min(n_frames - 1, drop_frame_a + 45)

    nvenc_ok = use_nvenc and _has_nvenc()
    vcodec_args = (
        ["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "18", "-b:v", "0"]
        if nvenc_ok
        else ["-c:v", "libx264", "-preset", "fast", "-crf", "18"]
    )
    acodec_br = "256k" if is_short else "320k"
    # Exact BT.709 color-matrix/primaries/transfer/range flags -> ZERO YouTube color drift!
    ffmpeg_cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
        "-i", "pipe:0",
        "-i", str(audio_wav),
        "-vf", "scale=out_color_matrix=bt709:out_range=tv",
        *vcodec_args,
        "-pix_fmt", "yuv420p",
        "-colorspace", "bt709",
        "-color_primaries", "bt709",
        "-color_trc", "bt709",
        "-color_range", "tv",
        "-c:a", "aac", "-b:a", acodec_br, "-ar", "48000",
        "-movflags", "+faststart",
        "-shortest",
        str(tmp_mp4),
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    # Critically-damped CPU kinematics (ZERO 1-frame camera snaps!)
    cam_z = 0.0
    smooth_energy = float(sections[0].get("energy", 0.84)) if sections else 0.85
    smooth_speed = 2.6
    smooth_drop2 = 0.0
    smooth_fakeout = 0.0
    smooth_break = 0.0

    def _run_hdr_post(bloom_strength: float, kick_v: float, frame_idx: int, include_hud: bool = True) -> None:
        # Pass 1: Karis Bright-Pass -> 1/2 res
        bloom_fbo_a.use()
        bg_tex.use(location=0)
        b_ext_prog["u_src"].value = 0
        b_ext_prog["u_texel"].value = (1.0 / float(w), 1.0 / float(h))
        b_ext_vao.render(moderngl.TRIANGLE_STRIP)

        # Pass 2: 1/2 res Kawase tight blur
        bloom_fbo_b.use()
        bloom_tex_a.use(location=0)
        b_blur_prog["u_src"].value = 0
        b_blur_prog["u_texel"].value = (1.0 / float(bw), 1.0 / float(bh))
        b_blur_prog["u_offset"].value = 1.5
        b_blur_vao.render(moderngl.TRIANGLE_STRIP)

        # Pass 3: Downsample to 1/4 res wide halo
        bloom_fbo_q1.use()
        bloom_tex_b.use(location=0)
        b_blur_prog["u_src"].value = 0
        b_blur_prog["u_texel"].value = (1.0 / float(qw), 1.0 / float(qh))
        b_blur_prog["u_offset"].value = 2.2
        b_blur_vao.render(moderngl.TRIANGLE_STRIP)

        # Pass 4: 1/4 res wide Kawase pass
        bloom_fbo_q2.use()
        bloom_tex_q1.use(location=0)
        b_blur_prog["u_src"].value = 0
        b_blur_prog["u_texel"].value = (1.0 / float(qw), 1.0 / float(qh))
        b_blur_prog["u_offset"].value = 3.6
        b_blur_vao.render(moderngl.TRIANGLE_STRIP)

        # Composite HDR + Dual-Octave Bloom + ACES + Exact sRGB + Animated IGN Dither + HUD
        out_fbo.use()
        bg_tex.use(location=0)
        bloom_tex_b.use(location=1)
        bloom_tex_q2.use(location=2)
        hud_tex.use(location=3)
        comp_prog["u_bg"].value = 0
        comp_prog["u_bloom"].value = 1
        comp_prog["u_bloom_wide"].value = 2
        comp_prog["u_hud"].value = 3
        comp_prog["u_bloom_strength"].value = bloom_strength
        comp_prog["u_kick"].value = kick_v if include_hud else kick_v * 0.55
        comp_prog["u_frame_seed"].value = float(frame_idx % 64)
        comp_vao.render(moderngl.TRIANGLE_STRIP)

    blank_hud = bytes(w * h * 4)

    try:
        for i in range(n_frames):
            t_sec = float(times[i])
            si = int(sec_idx_arr[i])
            sec_obj = sections[min(si, len(sections) - 1)]
            ev_obj = events[0]
            for ev in events:
                if t_sec + 1e-2 >= float(ev.get("time_sec", 0.0)):
                    ev_obj = ev
                else:
                    break

            target_e = float(sec_obj.get("energy", 0.9))
            smooth_energy += (target_e - smooth_energy) * min(1.0, dt * 4.5)
            target_d2 = float(is_drop2_arr[i])
            smooth_drop2 += (target_d2 - smooth_drop2) * min(1.0, dt * 5.0)
            target_fk = float(is_fakeout_arr[i])
            # Instant strobe-cutout snap on fakeout downbeat (ZERO 2-frame lag on Bar 53!)
            smooth_fakeout = 1.0 if target_fk > 0.5 else max(0.0, smooth_fakeout - dt * 12.0)

            sec_start = float(sec_obj.get("start_sec", 0.0))
            sec_end = float(sec_obj.get("end_sec", total_sec))
            sec_prog = float(np.clip((t_sec - sec_start) / max(0.1, sec_end - sec_start), 0.0, 1.0))

            is_outro = (not is_short) and ("outro" in sec_obj.get("name", "").lower())
            is_break = (not is_short) and ("break" in sec_obj.get("name", "").lower())
            smooth_break += ((1.0 if is_break else 0.0) - smooth_break) * min(1.0, dt * 6.0)
            is_drop = smooth_energy >= 0.96
            target_spd = -1.2 if is_outro else (
                (0.7 if smooth_fakeout > 0.5 else 2.6 + float(bass_env[i]) * 1.1 + (3.2 if is_drop else 0.0) + (0.9 * smooth_drop2) - (1.6 if is_break else 0.0))
            )
            smooth_speed += (target_spd - smooth_speed) * min(1.0, dt * 4.0)
            cam_z += dt * smooth_speed

            beat_phase = float((t_sec * bpm / 60.0) % 1.0)
            bar_phase = float((t_sec * bpm / 240.0) % 1.0)
            cutoff_norm = float(np.clip((np.log2(max(80.0, float(cutoff_arr[i])) / 80.0)) / 7.5, 0.0, 1.0))

            fft_tex.write(fft_bands[i].astype("f4").tobytes())
            fft_tex.use(location=0)

            bg_fbo.use()
            if "u_res" in bg_prog: bg_prog["u_res"].value = (float(w), float(h))
            if "u_time" in bg_prog: bg_prog["u_time"].value = t_sec
            if "u_cam_z" in bg_prog: bg_prog["u_cam_z"].value = cam_z
            if "u_beat_phase" in bg_prog: bg_prog["u_beat_phase"].value = beat_phase
            if "u_bar_phase" in bg_prog: bg_prog["u_bar_phase"].value = bar_phase
            if "u_section_progress" in bg_prog: bg_prog["u_section_progress"].value = sec_prog
            if "u_cutoff_norm" in bg_prog: bg_prog["u_cutoff_norm"].value = cutoff_norm
            if "u_kick" in bg_prog: bg_prog["u_kick"].value = float(kick_env[i])
            if "u_bass" in bg_prog: bg_prog["u_bass"].value = float(bass_env[i])
            if "u_acid" in bg_prog: bg_prog["u_acid"].value = float(acid_env[i])
            if "u_lead" in bg_prog: bg_prog["u_lead"].value = float(lead_env[i])
            if "u_hat" in bg_prog: bg_prog["u_hat"].value = float(hat_env[i])
            if "u_energy" in bg_prog: bg_prog["u_energy"].value = smooth_energy
            if "u_section" in bg_prog: bg_prog["u_section"].value = si
            if "u_is_drop2" in bg_prog: bg_prog["u_is_drop2"].value = smooth_drop2
            if "u_is_fakeout" in bg_prog: bg_prog["u_is_fakeout"].value = smooth_fakeout
            if "u_is_break" in bg_prog: bg_prog["u_is_break"].value = smooth_break
            if "u_center_offset" in bg_prog: bg_prog["u_center_offset"].value = (0.0, 0.0)
            if "u_accent" in bg_prog: bg_prog["u_accent"].value = accent_rgb
            if "u_secondary" in bg_prog: bg_prog["u_secondary"].value = sec_rgb
            if "u_fft" in bg_prog: bg_prog["u_fft"].value = 0
            bg_vao.render(moderngl.TRIANGLE_STRIP)

            # Save UPRIGHT tone-mapped HDR keyframes:
            #   drop_a.png -> Brutalist dark-void crimson/tungsten Drop 1 aperture (centered in right half!)
            #   drop_b.png -> High-luminance Brutalist Drop-2 12-blade blast-aperture centered at x~995 (ZERO right-edge clip!)
            if save_drop_frame is not None and i in (drop_frame_a, drop_frame_b):
                is_split_v2 = str((cfg.get("visual") or {}).get("thumb_strategy") or "") == "split_ab_v2" or bool(cfg.get("rack"))
                if "u_center_offset" in bg_prog:
                    if is_split_v2:
                        bg_prog["u_center_offset"].value = (0.34, -0.02) if i == drop_frame_a else (0.12, -0.02)
                    else:
                        bg_prog["u_center_offset"].value = (0.36, -0.02) if i == drop_frame_a else (0.31, -0.02)
                if "u_energy" in bg_prog:
                    bg_prog["u_energy"].value = 1.04
                if "u_section" in bg_prog:
                    bg_prog["u_section"].value = 4 if i == drop_frame_b else 2
                if "u_is_drop2" in bg_prog:
                    bg_prog["u_is_drop2"].value = 1.0 if i == drop_frame_b else 0.0
                if "u_is_fakeout" in bg_prog:
                    bg_prog["u_is_fakeout"].value = 0.0
                if "u_is_break" in bg_prog:
                    bg_prog["u_is_break"].value = 0.0
                if "u_kick" in bg_prog:
                    bg_prog["u_kick"].value = 0.88 if i == drop_frame_b else 0.84
                if "u_lead" in bg_prog:
                    bg_prog["u_lead"].value = 0.96 if i == drop_frame_b else 0.72
                bg_vao.render(moderngl.TRIANGLE_STRIP)

                hud_tex.write(blank_hud)
                _run_hdr_post(bloom_strength=0.26, kick_v=0.55, frame_idx=i, include_hud=False)
                raw_srgb = out_fbo.read(components=3)
                im = Image.frombytes("RGB", (w, h), raw_srgb)

                target_path = Path(save_drop_frame) if i == drop_frame_a else Path(save_drop_frame).with_name("_drop_frame_B.png")
                target_path.parent.mkdir(parents=True, exist_ok=True)
                im.save(str(target_path))
                kf_dir = out_mp4.parent / "keyframes"
                kf_dir.mkdir(parents=True, exist_ok=True)
                im.save(str(kf_dir / ("drop_a.png" if i == drop_frame_a else "drop_b.png")))

                bg_fbo.use()
                if "u_center_offset" in bg_prog: bg_prog["u_center_offset"].value = (0.0, 0.0)
                if "u_energy" in bg_prog: bg_prog["u_energy"].value = smooth_energy
                if "u_section" in bg_prog: bg_prog["u_section"].value = si
                if "u_is_drop2" in bg_prog: bg_prog["u_is_drop2"].value = smooth_drop2
                if "u_is_fakeout" in bg_prog: bg_prog["u_is_fakeout"].value = smooth_fakeout
                if "u_is_break" in bg_prog: bg_prog["u_is_break"].value = smooth_break
                if "u_kick" in bg_prog: bg_prog["u_kick"].value = float(kick_env[i])
                if "u_lead" in bg_prog: bg_prog["u_lead"].value = float(lead_env[i])
                bg_vao.render(moderngl.TRIANGLE_STRIP)

            hud_bytes = hud.render_frame(
                t_sec=t_sec,
                total_sec=total_sec,
                bar=int(bar_arr[i]),
                step=int(step_arr[i]),
                section=sec_obj,
                code_event=ev_obj,
                levels={
                    "kick": float(kick_env[i]),
                    "bass": float(bass_env[i]),
                    "acid": float(acid_env[i]),
                    "lead": float(lead_env[i]),
                },
                active_steps=active_steps_arr[i],
                waveform=waveform_arr[i],
                cutoff_hz=float(cutoff_arr[i]),
                res_q=float(q_arr[i]),
                fft_bands=fft_bands[i],
                mom_lufs=float(mom_lufs_arr[i]) if mom_lufs_arr is not None else None,
                live_peak_db=float(live_pk_arr[i]) if live_pk_arr is not None else None,
                is_fakeout=(target_fk > 0.5),
                dt=dt,
            )
            hud_tex.write(hud_bytes)

            bloom_str = 0.22 if smooth_fakeout > 0.5 else (0.30 if is_drop else 0.22)
            _run_hdr_post(bloom_strength=bloom_str, kick_v=float(kick_env[i]), frame_idx=i, include_hud=True)
            frame_rgb = out_fbo.read(components=3)
            try:
                proc.stdin.write(frame_rgb)
            except BrokenPipeError:
                break
    finally:
        try:
            proc.stdin.close()
        except Exception:
            pass
        stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        ctx.release()

    if ret != 0:
        if tmp_mp4.exists():
            tmp_mp4.unlink(missing_ok=True)
        raise RuntimeError(f"FFmpeg render failed (code {ret}): {stderr_out}")

    tmp_mp4.replace(out_mp4)

    elapsed = time.time() - t0
    size_mb = out_mp4.stat().st_size / (1024 * 1024)
    return {
        "video": str(out_mp4),
        "resolution": f"{w}x{h}",
        "fps": fps,
        "frames": n_frames,
        "encoder": "h264_nvenc" if nvenc_ok else "libx264",
        "render_sec": round(elapsed, 2),
        "effective_fps": round(n_frames / max(0.01, elapsed), 1),
        "size_mb": round(size_mb, 2),
    }
