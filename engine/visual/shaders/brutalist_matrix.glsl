#version 330
// 0xRAVE v5.0 Tier-1 Linear-HDR Shader: 3D Brutalist Concrete Monolith Matrix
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

float sdBox(vec3 p, vec3 b) {
    vec3 q = abs(p) - b;
    return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0);
}

float mapMonoliths(vec3 p, float kickAmt) {
    vec3 q = p;
    q.z = mod(q.z, 3.0) - 1.5;
    q.x = abs(q.x) - 1.55;
    float pillar = sdBox(q, vec3(0.32, 2.2, 0.32 + kickAmt * 0.06));
    float beam = sdBox(vec3(p.x, abs(p.y) - 1.35, q.z), vec3(2.2, 0.14, 0.22));
    return min(pillar, beam);
}

void main() {
    float isPortrait = step(u_res.x, u_res.y);
    vec2 uv = (gl_FragCoord.xy - 0.5 * u_res) / min(u_res.x, u_res.y);
    vec2 baseCenter = mix(vec2(0.08, 0.05), vec2(-0.066, -0.145), isPortrait) + u_center_offset;
    vec2 p = uv - baseCenter;

    float isDrop = smoothstep(0.95, 1.0, u_energy);
    vec3 acc = pow(max(u_accent, vec3(0.02)), vec3(2.2));
    vec3 sec = pow(max(u_secondary, vec3(0.02)), vec3(2.2));
    vec3 col = vec3(0.005, 0.006, 0.009);

    vec3 ro = vec3(0.0, 0.15 * sin(u_time * 0.4), u_cam_z);
    vec3 rd = normalize(vec3(p * rot(0.06 * sin(u_time * 0.5) * isDrop), 1.15 - 0.08 * u_kick));
    float t = 0.0;
    for (int i = 0; i < 44; i++) {
        vec3 pos = ro + rd * t;
        float d = mapMonoliths(pos, u_kick);
        if (d < 0.006) {
            float fft = texture(u_fft, vec2(clamp(abs(pos.y) * 0.4, 0.04, 0.94), 0.5)).r;
            float rim = exp(-abs(mod(pos.z, 3.0) - 1.5) * 14.0);
            vec3 lit = mix(vec3(0.10, 0.11, 0.14), mix(sec, acc, isDrop), 0.35 + 0.55 * rim * (0.4 + fft));
            col = mix(col, lit * (0.65 + 0.65 * u_kick + 0.25 * u_acid), exp(-t * 0.12));
            break;
        }
        t += d * 0.78;
        if (t > 20.0) break;
    }

    // Architectural Brutalist Slit Pulse (distinct from circular ring!)
    float slit = (0.0026 + 0.0025 * u_kick) / (abs(p.x) + 0.004) * smoothstep(0.55, 0.05, abs(p.y));
    float cross = (0.0022 + 0.002 * u_hat) / (abs(p.y) + 0.004) * smoothstep(0.42, 0.05, abs(p.x));
    col += mix(sec, acc, isDrop) * min(1.5, slit + cross) * (0.45 + 0.45 * isDrop + 0.20 * u_lead);

    col *= smoothstep(1.5, 0.35, length(uv));
    fragColor = vec4(max(vec3(0.0), col), 1.0);
}
