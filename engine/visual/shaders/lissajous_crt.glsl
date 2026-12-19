#version 330
// 0xRAVE v5.0 Tier-1 Linear-HDR Shader: Vector Phosphor Lissajous CRT Oscilloscope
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
    vec2 baseCenter = mix(vec2(0.08, 0.05), vec2(-0.066, -0.145), isPortrait) + u_center_offset;
    vec2 p = uv - baseCenter;

    float isDrop = smoothstep(0.95, 1.0, u_energy);
    vec3 acc = pow(max(u_accent, vec3(0.02)), vec3(2.2));
    vec3 sec = pow(max(u_secondary, vec3(0.02)), vec3(2.2));
    vec3 col = vec3(0.004, 0.007, 0.008);

    // Subtle CRT graticule grid
    vec2 gr = abs(fract(p * 6.0 - 0.5) - 0.5) / max(vec2(0.002), fwidth(p * 6.0));
    col += sec * (1.0 - min(min(gr.x, gr.y), 1.0)) * 0.06;

    // Audio-reactive harmonic Lissajous figure (continuous phase via u_cam_z + u_acid!)
    float minD = 9.0;
    float fx = 2.0 + float(u_section % 3);
    float fy = 3.0 + float((u_section + 1) % 3);
    float ph = u_cam_z * 0.35 + u_acid * 0.6;
    for (int i = 0; i < 64; i++) {
        float a = float(i) * (6.2831853 / 64.0);
        float fft = texture(u_fft, vec2(float(i) / 64.0, 0.5)).r;
        float amp = 0.22 + 0.06 * u_kick + 0.05 * fft * (0.5 + 0.6 * isDrop);
        vec2 q = vec2(sin(a * fx + ph), sin(a * fy + u_beat_phase * 6.283 * 0.25)) * amp;
        minD = min(minD, length(p - q));
    }

    float beam = 0.0026 / (minD + 0.0028);
    col += mix(sec, acc, 0.4 + 0.5 * isDrop) * min(1.8, beam) * (0.65 + 0.55 * isDrop + 0.25 * u_lead + 0.15 * u_hat);
    col *= smoothstep(1.5, 0.35, length(uv));
    fragColor = vec4(max(vec3(0.0), col), 1.0);
}
