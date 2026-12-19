#version 330
// 0xRAVE v5.0 Tier-1 Linear-HDR Shader: fwidth-AA 3D Cyber Grid Terrain Canyon
out vec4 fragColor;
uniform vec2 u_res;
uniform float u_time;
uniform float u_cam_z;
uniform float u_beat_phase;
uniform float u_energy;
uniform float u_kick;
uniform float u_bass;
uniform float u_acid;
uniform float u_lead;
uniform float u_hat;
uniform int u_section;
uniform vec2 u_center_offset;
uniform vec3 u_accent;
uniform vec3 u_secondary;
uniform sampler2D u_fft;

void main() {
    float isPortrait = step(u_res.x, u_res.y);
    vec2 uv = (gl_FragCoord.xy - 0.5 * u_res) / min(u_res.x, u_res.y);
    // Portrait focal anchor positioned cleanly below HUD card!
    vec2 baseCenter = mix(vec2(0.08, 0.02), vec2(-0.066, -0.145), isPortrait) + u_center_offset;
    vec2 p = uv - baseCenter;

    float isDrop = smoothstep(0.95, 1.0, u_energy);
    vec3 acc = pow(max(u_accent, vec3(0.02)), vec3(2.2));
    vec3 sec = pow(max(u_secondary, vec3(0.02)), vec3(2.2));
    vec3 col = vec3(0.005, 0.004, 0.012);

    float horizon = 0.0;
    if (p.y < horizon) {
        float z = 0.28 / max(0.014, horizon - p.y);
        float xw = p.x * z;
        float ridge = smoothstep(0.55, 2.8, abs(xw)) * sin(xw * 1.4 + u_cam_z * 0.4) * 0.25;
        vec2 gp = vec2(xw, z + u_cam_z * 0.9 + ridge);
        // Screen-space fwidth() anti-aliasing -> ZERO horizon Moire!
        vec2 g = abs(fract(gp - 0.5) - 0.5) / max(vec2(0.0015), fwidth(gp));
        float line = 1.0 - min(min(g.x, g.y), 1.0);
        float fog = exp(-z * 0.13);
        col += mix(sec, acc, 0.35 + 0.5 * isDrop) * line * fog * (0.55 + 0.55 * u_acid + 0.25 * u_kick);
    } else {
        // Sculpted Horizon Synth Sun with FFT scan bars
        vec2 sp = p - vec2(0.0, 0.18);
        float d = length(sp);
        float sunR = 0.17 + 0.02 * u_kick;
        float sun = smoothstep(sunR + 0.008, sunR - 0.008, d);
        float stripes = smoothstep(0.15, 0.45, fract(sp.y * 22.0 - u_beat_phase * 0.5));
        float fft = texture(u_fft, vec2(clamp(abs(sp.x) * 3.0, 0.04, 0.94), 0.5)).r;
        col += mix(sec, acc, smoothstep(-sunR, sunR, sp.y)) * sun * (0.55 + 0.45 * stripes) * (0.75 + 0.45 * isDrop);
        col += acc * exp(-d * 6.5) * (0.35 + 0.45 * u_lead + 0.25 * fft + 0.2 * u_hat);
    }

    col *= smoothstep(1.5, 0.35, length(uv));
    fragColor = vec4(max(vec3(0.0), col), 1.0);
}
