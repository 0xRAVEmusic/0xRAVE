#version 330
// 0xRAVE v5.0 Tier-1 Linear-HDR Shader: Volumetric Voronoi Plasma Cavern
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

vec2 hash22(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.xx + p3.yz) * p3.zy);
}

void main() {
    float isPortrait = step(u_res.x, u_res.y);
    vec2 uv = (gl_FragCoord.xy - 0.5 * u_res) / min(u_res.x, u_res.y);
    vec2 baseCenter = mix(vec2(0.08, 0.05), vec2(-0.066, -0.145), isPortrait) + u_center_offset;
    vec2 p = uv - baseCenter;

    float isDrop = smoothstep(0.95, 1.0, u_energy);
    vec3 acc = pow(max(u_accent, vec3(0.02)), vec3(2.2));
    vec3 sec = pow(max(u_secondary, vec3(0.02)), vec3(2.2));

    vec2 g = p * (4.2 - 0.6 * isDrop) + vec2(0.0, u_cam_z * 0.25);
    vec2 n = floor(g), f = fract(g);
    float d1 = 8.0, d2 = 8.0;
    for (int y = -1; y <= 1; y++) {
        for (int x = -1; x <= 1; x++) {
            vec2 nb = vec2(float(x), float(y));
            vec2 pt = hash22(n + nb);
            pt = 0.5 + 0.42 * sin(u_time * 0.9 + 6.2831 * pt + u_acid * 0.5);
            float d = length(nb + pt - f);
            if (d < d1) { d2 = d1; d1 = d; }
            else if (d < d2) { d2 = d; }
        }
    }

    float edge = smoothstep(0.14, 0.015, d2 - d1);
    float fft = texture(u_fft, vec2(clamp(length(p), 0.04, 0.94), 0.5)).r;
    vec3 col = vec3(0.005, 0.006, 0.011);
    col += mix(sec, acc, smoothstep(0.0, 0.8, d1 + 0.3 * isDrop)) * edge * (0.45 + 0.65 * isDrop + 0.35 * u_kick + 0.25 * fft);
    col += acc * exp(-length(p) * 5.5) * (0.28 + 0.35 * u_lead + 0.18 * u_hat);
    col *= smoothstep(1.5, 0.35, length(uv));
    fragColor = vec4(max(vec3(0.0), col), 1.0);
}
