#version 330
// 0xRAVE v5.0 Tier-1 Linear-HDR Shader: 3D Volumetric Particle Warp Tunnel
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

float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

void main() {
    float isPortrait = step(u_res.x, u_res.y);
    vec2 uv = (gl_FragCoord.xy - 0.5 * u_res) / min(u_res.x, u_res.y);
    vec2 baseCenter = mix(vec2(0.08, 0.05), vec2(-0.066, -0.145), isPortrait) + u_center_offset;
    vec2 p = uv - baseCenter;

    float isDrop = smoothstep(0.95, 1.0, u_energy);
    vec3 acc = pow(max(u_accent, vec3(0.02)), vec3(2.2));
    vec3 sec = pow(max(u_secondary, vec3(0.02)), vec3(2.2));
    vec3 col = vec3(0.004, 0.005, 0.010);

    // Continuous u_cam_z 3D particle warp field (ZERO backward teleportation!)
    for (int i = 0; i < 72; i++) {
        float fi = float(i);
        float z = fract(hash21(vec2(fi, 1.7)) - u_cam_z * 0.08);
        float ang = hash21(vec2(fi, 4.3)) * 6.2831853 + u_time * 0.12;
        float rad = (0.14 + 0.42 * hash21(vec2(fi, 9.1))) / max(0.10, z);
        vec2 sp = vec2(cos(ang), sin(ang)) * rad;
        float d = length(p - sp);
        float sz = (0.0024 + (u_kick + u_hat * 0.4) * 0.0022 * isDrop) / max(0.20, z);
        float fft = texture(u_fft, vec2(fract(fi / 32.0), 0.5)).r;
        vec3 pCol = (mod(fi, 2.0) < 1.0) ? acc : sec;
        col += pCol * (sz / (d + sz)) * (1.0 - z) * (0.28 + 0.55 * isDrop + 0.25 * fft + 0.20 * u_acid);
    }

    float r = length(p);
    col += mix(sec, acc, isDrop) * exp(-r * 6.5) * (0.25 + 0.35 * u_lead + 0.25 * u_kick);
    col *= smoothstep(1.5, 0.35, length(uv));
    fragColor = vec4(max(vec3(0.0), col), 1.0);
}
