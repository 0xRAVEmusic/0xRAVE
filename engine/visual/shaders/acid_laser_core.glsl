#version 330
// 0xRAVE v5.0 Tier-1 Linear-HDR Shader: Acid Laser Core (fwidth AA grid + CPU u_cam_z + BPM shockwaves)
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

mat2 rot(float a) { float c = cos(a), s = sin(a); return mat2(c, -s, s, c); }

void main() {
    float isPortrait = step(u_res.x, u_res.y);
    vec2 uv = (gl_FragCoord.xy - 0.5 * u_res) / min(u_res.x, u_res.y);
    vec2 baseCenter = mix(vec2(0.08, 0.05), vec2(-0.066, -0.145), isPortrait) + u_center_offset;
    vec2 p = uv - baseCenter;

    float isDrop = smoothstep(0.95, 1.0, u_energy);
    float isBreak = (1.0 - isDrop) * smoothstep(0.75, 0.66, u_energy) * (1.0 - isPortrait);

    vec3 acc = pow(max(u_accent, vec3(0.02)), vec3(2.2));
    vec3 sec = pow(max(u_secondary, vec3(0.02)), vec3(2.2));
    vec3 col = vec3(0.004, 0.005, 0.009);

    // fwidth()-antialiased perspective acid floor grid driven by continuous u_cam_z!
    float horizon = -0.18;
    if (p.y < horizon) {
        float depth = 0.25 / max(0.015, horizon - p.y);
        vec2 gp = vec2(p.x * depth, depth + u_cam_z * 0.85);
        vec2 grid = abs(fract(gp - 0.5) - 0.5) / max(vec2(0.001), fwidth(gp));
        float line = 1.0 - min(min(grid.x, grid.y), 1.0);
        float fog = exp(-depth * 0.14);
        col += mix(sec, acc, 0.35 + 0.45 * isDrop) * line * fog * (0.45 + 0.45 * u_acid);
    }

    // Periodic symmetric polar FFT core
    float r = length(p);
    float ang = atan(p.y, p.x);
    float symU = abs(fract((ang / 6.2831853) * 4.0) - 0.5) * 2.0;
    float fft = texture(u_fft, vec2(0.05 + 0.75 * symU, 0.5)).r;
    float ringR = 0.16 + u_kick * 0.025 + fft * 0.04 * (0.6 + 0.6 * isDrop);
    float ring = 0.0022 / (abs(r - ringR) + 0.0028);
    col += mix(acc, sec, isBreak) * min(1.8, ring) * (0.55 + 0.55 * isDrop);

    // BPM-locked laser fan (modulated by u_acid & u_hat!)
    float beamPow = (0.12 + 0.65 * isDrop) * (1.0 - 0.6 * isBreak);
    for (int j = 0; j < 4; j++) {
        float fj = float(j);
        vec2 lp = p * rot(sin(u_time * (0.6 + 0.18 * fj) + fj * 1.57) * 0.65 + (fj - 1.5) * 0.42);
        float b = exp(-abs(lp.x) * (58.0 - 18.0 * u_kick)) * smoothstep(0.06, 0.45, abs(lp.y));
        col += mix(acc, sec, mod(fj, 2.0)) * b * beamPow * (0.28 + 0.35 * u_lead + 0.25 * u_hat);
    }

    // BPM-locked kick shockwave
    if (isDrop > 0.4) {
        float sr = u_beat_phase * 0.62;
        col += acc * (0.0018 / (abs(r - sr) + 0.003)) * (1.0 - u_beat_phase) * (0.4 + 0.4 * u_kick);
    }

    col *= smoothstep(1.5, 0.35, length(uv));
    fragColor = vec4(max(vec3(0.0), col), 1.0);
}
