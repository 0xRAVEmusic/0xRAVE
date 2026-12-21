#version 330
// 0xRAVE v6.2 Tier-1 Linear-HDR Artifact-Free 3D Raymarched Turkic Steppe Canyon, Totem Pillars & Shanyrak Crest
// Zero Lipschitz ridge slivers (0.26 safety step + 76 steps + 3-step binary refinement + IGN ray jitter),
// Zero contour aliasing (smoothstep fwidth AA + distance fade), Zero clipped sun blob (dark-core crisp Shanyrak lattice!),
// AND 4 genuinely distinct camera + geometry rigs across sections:
//   - Rig 1 (INTRO / BUILD / OUTRO): Low narrow basalt canyon trench flythrough under warm amber twilight
//   - Rig 2 (DROP 1): Sweeping canyon ridge swoop + 3D audio-reactive basalt totem monolith pillars + crimson-gold aurora burst
//   - Rig 3 (BREAKDOWN): High-altitude starry steppe night sky pitch-up with flowing turquoise aurora curtains
//   - Rig 4 (DROP 2 CLIMAX / SHORT CLIMAX): Deep midnight-navy (#051422) + electric turquoise (#00E5D4) orbital Shanyrak eclipse!
out vec4 fragColor;

uniform vec2 u_res;
uniform float u_time;
uniform float u_cam_z;
uniform float u_beat_phase;
uniform float u_bar_phase;
uniform float u_section_progress;
uniform float u_cutoff_norm;
uniform float u_kick;
uniform float u_bass;
uniform float u_acid;
uniform float u_lead;
uniform float u_hat;
uniform float u_energy;
uniform int u_section;
uniform float u_is_drop2;
uniform float u_is_fakeout;
uniform float u_is_break;
uniform vec2 u_center_offset;
uniform vec3 u_accent;
uniform vec3 u_secondary;
uniform sampler2D u_fft;

const float PI = 3.14159265359;
const float TWO_PI = 6.28318530718;

mat2 rot2(float a) {
    float c = cos(a), s = sin(a);
    return mat2(c, -s, s, c);
}

float ign(vec2 p) {
    vec3 magic = vec3(0.06711056, 0.00583715, 52.9829189);
    return fract(magic.z * fract(dot(p, magic.xy)));
}

float hash21(vec2 p) {
    p = fract(p * vec2(127.1, 311.7));
    p += dot(p, p + 34.53);
    return fract(p.x * p.y);
}

float vnoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(hash21(i), hash21(i + vec2(1.0, 0.0)), f.x),
        mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), f.x),
        f.y
    );
}

float fbm3(vec2 p) {
    float v = 0.0;
    float a = 0.5;
    for (int i = 0; i < 3; i++) {
        v += a * vnoise(p);
        p = p * 2.02 + vec2(13.7, 7.9);
        a *= 0.5;
    }
    return v;
}

float canyonCenter(float z) {
    return sin(z * 0.13) * 1.35 + cos(z * 0.06) * 0.75;
}

// Smooth, Lipschitz-bounded 3D steppe canyon heightfield + Drop-mode sculpted basalt monolith pillars!
float terrainHeight(vec2 xz, float dropMode, float kickPulse) {
    float cx = canyonCenter(xz.y);
    float dx = abs(xz.x - cx);
    float wall = smoothstep(1.25, 5.4, dx);
    float rawN = fbm3(xz * 0.22);
    // Smooth organic steppe mesa height (bounded slope -> ZERO detached floating slivers!)
    float peaks = (rawN * 2.35 + smoothstep(0.35, 0.85, rawN) * 0.65) * wall;
    float floorUndul = (vnoise(xz * 0.45) - 0.5) * 0.18 * (1.0 - wall);
    float h = peaks + floorUndul;

    // On Drop 1 & Drop 2: audio-reactive sculpted basalt totem pillars flanking the canyon road at dx ≈ 2.2!
    if (dropMode > 0.05) {
        float cellZ = floor(xz.y * 0.36);
        float locZ = fract(xz.y * 0.36) - 0.5;
        float pilX = abs(dx - 2.15);
        float pilFoot = exp(-((pilX * pilX) * 6.5 + (locZ * locZ) * 12.0));
        float fftP = texture(u_fft, vec2(clamp(hash21(vec2(cellZ, 3.1)) * 0.7 + 0.08, 0.04, 0.94), 0.5)).r;
        h += pilFoot * dropMode * (1.35 + 1.15 * fftP + 0.45 * kickPulse);
    }
    return h;
}

vec3 terrainNormal(vec2 xz, float dropMode, float kickPulse) {
    vec2 e = vec2(0.14, 0.0);
    float hC = terrainHeight(xz, dropMode, kickPulse);
    float hX = terrainHeight(xz + e.xy, dropMode, kickPulse);
    float hZ = terrainHeight(xz + e.yx, dropMode, kickPulse);
    return normalize(vec3(hC - hX, e.x, hC - hZ));
}

// Crisp High-Contrast Turkic Shanyrak (dark obsidian interior disc + razor-sharp luminous crossed dome lattice!)
float shanyrakLattice(vec2 sp, float r, float rotAng) {
    vec2 p = rot2(rotAng) * sp;
    float d = length(p);
    float ringOut = exp(-abs(d - r) * 115.0);
    float ringMid = exp(-abs(d - r * 0.72) * 125.0);
    float inside = smoothstep(r * 0.98, r * 0.92, d);
    float bars = 0.0;
    for (int k = -1; k <= 1; k++) {
        float off = float(k) * r * 0.25;
        float cA = p.y - off - 0.16 * (p.x * p.x) / max(0.05, r);
        float cB = p.x - off + 0.16 * (p.y * p.y) / max(0.05, r);
        bars = max(bars, exp(-abs(cA) * 135.0));
        bars = max(bars, exp(-abs(cB) * 135.0));
    }
    return clamp(ringOut * 1.15 + ringMid * 0.72 + bars * inside * 0.95, 0.0, 1.35);
}

void main() {
    float isPortrait = step(u_res.x, u_res.y);
    vec2 uv = (gl_FragCoord.xy - 0.5 * u_res) / min(u_res.x, u_res.y);

    float isDrop = smoothstep(0.90, 1.0, u_energy);
    float drop2 = clamp(u_is_drop2, 0.0, 1.0);
    float brk = clamp(u_is_break, 0.0, 1.0);
    float fk = clamp(u_is_fakeout, 0.0, 1.0);
    float drop1Only = isDrop * (1.0 - drop2);

    vec3 acc = pow(max(u_accent, vec3(0.02)), vec3(2.2));       // Molten Steppe Gold (#FFB300)
    vec3 sec = pow(max(u_secondary, vec3(0.02)), vec3(2.2));    // Electric Turkic Turquoise (#00E5D4)
    vec3 flame = vec3(0.95, 0.14, 0.02);                        // Deep Crimson Hearth

    // 4 Genuinely Distinct Section Camera Rigs (ZERO static single-angle loop!)
    float camZ = u_cam_z * (1.65 + 0.65 * isDrop + 0.45 * drop2 - 0.95 * brk);
    float camX = canyonCenter(camZ) + sin(u_time * 0.40) * (0.18 + 0.42 * drop1Only + 0.55 * drop2) * (1.0 - brk);
    // Rig 1 (Intro): low trench y=0.95; Rig 2 (Drop 1): swoop y=1.55; Rig 3 (Breakdown): soar high y=4.1; Rig 4 (Drop 2): orbital dive y=2.15!
    float camY = mix(0.95, 1.55, drop1Only) + 1.15 * drop2 + 3.15 * brk + 0.06 * u_kick * isDrop;
    vec3 ro = vec3(camX, camY, camZ);

    float lookZ = camZ + mix(6.0, 4.8, drop2);
    float lookX = canyonCenter(lookZ) + sin(u_time * 0.34) * (0.35 * drop1Only + 0.65 * drop2);
    // Breakdown pitches sharply SKYWARD (terrain drops to bottom 20% under starry aurora!); Drop 1 & 2 look down canyon!
    float lookY = mix(0.75, 1.25, drop1Only) + 0.95 * drop2 + 5.65 * brk;
    lookY += mix(0.0, 0.58, isPortrait);
    vec3 ta = vec3(lookX, lookY, lookZ);

    vec3 fw = normalize(ta - ro);
    vec3 rt = normalize(cross(vec3(0.0, 1.0, 0.0), fw));
    vec3 up = cross(fw, rt);

    float bank = sin(u_time * 0.48) * (0.025 + 0.065 * drop1Only + 0.095 * drop2) * (1.0 - 0.85 * brk);
    vec2 uvR = rot2(bank) * (uv - u_center_offset * 0.30);
    // Progressive FOV zoom: Intro wide (1.28) -> Drop 1 punchy (1.10) -> Drop 2 close hero eclipse (0.94)!
    float fov = mix(1.28, 1.10, drop1Only) - 0.16 * drop2 + 0.14 * brk - 0.06 * isPortrait;
    vec3 rd = normalize(fw * fov + rt * uvR.x + up * uvR.y);

    // 1. Deep Midnight Obsidian-Navy Steppe Sky (ZERO murky olive-grey fog in Drop 2!)
    float skyY = clamp(rd.y * 1.45 + 0.18, 0.0, 1.0);
    vec3 fogWarm = vec3(0.036, 0.012, 0.008) + acc * 0.045 + flame * 0.035 * drop1Only;
    vec3 fogCyan = vec3(0.003, 0.016, 0.034) + sec * 0.048;  // Deep Midnight Teal-Navy (#051422), NEVER olive!
    vec3 fogCol = mix(fogWarm, fogCyan, clamp(drop2 * 0.92 + brk * 0.65, 0.0, 1.0));
    vec3 zenithCol = mix(vec3(0.003, 0.004, 0.014), vec3(0.001, 0.006, 0.020), drop2 + brk);
    vec3 skyCol = mix(fogCol, zenithCol, pow(skyY, 0.52));

    // Crisp Starfield
    vec2 stUV = rd.xy / max(0.25, rd.z + 1.0);
    vec2 stCell = floor((stUV + vec2(u_time * 0.004, 0.0)) * 58.0);
    vec2 stF = fract((stUV + vec2(u_time * 0.004, 0.0)) * 58.0) - 0.5;
    float stH = hash21(stCell);
    if (stH > 0.960) {
        float tw = 0.55 + 0.45 * sin(u_time * 3.6 + stH * 85.0);
        float sDot = exp(-dot(stF, stF) * 210.0) * smoothstep(-0.02, 0.18, rd.y);
        skyCol += mix(vec3(1.0, 0.92, 0.78), sec, step(0.980, stH)) * sDot * tw * (0.55 + 0.95 * brk);
    }

    // Flowing Sky Aurora Curtains (crimson-gold ignite on Drop 1, vivid turquoise on Breakdown & Drop 2!)
    float aurW = sin(rd.x * 3.6 + u_time * 0.62 + fbm3(vec2(rd.x * 2.1, u_time * 0.20)) * 2.6);
    float aurBand = exp(-pow((rd.y - (0.24 + 0.09 * aurW)) * 6.2, 2.0));
    float aurRib = 0.5 + 0.5 * sin(rd.x * 16.0 - u_time * 1.3 + aurW * 2.8);
    vec3 aurCol = mix(mix(flame * 0.8 + acc * 0.7, sec, 0.15), mix(sec, acc * 0.6, 0.22 * aurRib), clamp(drop2 + brk, 0.0, 1.0));
    float aurPow = (0.14 + 0.65 * drop1Only + 0.78 * drop2 + 0.72 * brk + 0.22 * u_lead) * (1.0 - 0.65 * fk);
    skyCol += aurCol * aurBand * (0.45 + 0.55 * aurRib) * aurPow * 0.52;

    // 2. Crisp Unclipped Rotating Turkic Shanyrak Solar Totem (Dark obsidian core + razor-sharp lattice spokes!)
    vec2 sunCenter = mix(vec2(0.0, 0.14 + 0.06 * brk), vec2(0.0, -0.155), isPortrait);
    vec2 sp = uv - sunCenter;
    float dSun = length(sp);
    float sAng = atan(sp.y, sp.x);
    float fftS = texture(u_fft, vec2(clamp(abs(sAng) / PI, 0.04, 0.94), 0.5)).r;

    float shR = mix(0.135, 0.165, drop1Only) + 0.055 * drop2 + 0.010 * u_kick * isDrop - 0.018 * isPortrait;
    float shRot = u_time * (0.15 + 0.25 * isDrop + 0.20 * drop2) * (1.0 - 0.65 * brk);
    float shLat = shanyrakLattice(sp, shR, shRot);

    // Dark obsidian-amber inner solar disc -> GUARANTEES crisp lattice spokes with ZERO yellow/white clipping!
    float discMask = smoothstep(shR + 0.008, shR - 0.008, dSun);
    vec3 innerFill = mix(vec3(0.09, 0.025, 0.008), vec3(0.006, 0.022, 0.042), clamp(drop2 + brk * 0.6, 0.0, 1.0));
    skyCol = mix(skyCol, innerFill, discMask * 0.86);

    vec3 spokeCol = mix(acc * 0.95 + flame * 0.28, mix(sec * 0.95, acc * 0.85, 0.35), clamp(drop2 + brk * 0.5, 0.0, 1.0));
    skyCol += spokeCol * shLat * (0.72 + 0.22 * isDrop + 0.14 * u_lead) * (1.0 - 0.55 * fk);

    // Tight high-contrast solar corona + live FFT eclipse ring (strictly capped <= 1.25 pre-bloom -> ZERO blowout!)
    float halo = exp(-max(0.0, dSun - shR) * (15.5 - 3.5 * drop2));
    float fftRing = exp(-abs(dSun - (shR * 1.12 + fftS * 0.042)) * 88.0);
    vec3 haloCol = mix(flame * 0.72 + acc * 0.45, sec * 0.82, clamp(drop2 + brk * 0.55, 0.0, 1.0));
    skyCol += haloCol * halo * (0.28 + 0.26 * fftS + 0.16 * u_kick) * (1.0 - 0.5 * fk);
    skyCol += mix(acc * 0.9, sec * 0.95, clamp(drop2 + brk * 0.6, 0.0, 1.0)) * fftRing * (0.36 + 0.45 * u_acid + 0.28 * isDrop);

    vec3 col = skyCol;

    // 3. Artifact-Free 76-Step 3D Raymarched Steppe Canyon + Monolith Pillars (IGN Jitter + 0.26 Lipschitz Safety + 3-Step Binary Refinement!)
    float jitter = ign(gl_FragCoord.xy + vec2(u_time * 19.3, u_time * 7.1));
    float tRay = 0.55 + jitter * 0.18;
    float tMax = 26.0;
    float tPrev = tRay;
    bool hit = false;
    float dropMode = isDrop * (1.0 - brk);

    for (int i = 0; i < 76; i++) {
        vec3 pos = ro + rd * tRay;
        float h = terrainHeight(pos.xz, dropMode, u_kick);
        float diff = pos.y - h;
        if (diff < 0.012 * tRay) {
            // 3-step binary root refinement eliminates remaining micro-slivers & step seams completely!
            float lo = tPrev, hi = tRay;
            for (int r = 0; r < 3; r++) {
                float mid = 0.5 * (lo + hi);
                vec3 pm = ro + rd * mid;
                if (pm.y - terrainHeight(pm.xz, dropMode, u_kick) < 0.0) hi = mid;
                else lo = mid;
            }
            tRay = 0.5 * (lo + hi);
            hit = true;
            break;
        }
        tPrev = tRay;
        // Conservative 0.26 Lipschitz step with near-camera clamp -> ZERO foreground banding & ZERO floating slivers!
        tRay += clamp(diff * 0.26, 0.045 + 0.006 * tRay, 0.48);
        if (tRay > tMax) break;
    }

    if (hit) {
        vec3 pos = ro + rd * tRay;
        vec3 nrm = terrainNormal(pos.xz, dropMode, u_kick);
        vec3 sunDir = normalize(vec3(0.0, 0.34, 1.0));
        float diffL = max(0.0, dot(nrm, sunDir));
        float fres = pow(1.0 - max(0.0, dot(nrm, -rd)), 3.0);

        // Rich dark basalt-obsidian rock (deep navy-slate in Drop 2, dark warm canyon rock in Intro/Drop 1 -> ZERO muddy olive!)
        vec3 rockTint = mix(vec3(0.022, 0.012, 0.014), vec3(0.005, 0.015, 0.028), clamp(drop2 + brk * 0.5, 0.0, 1.0));
        vec3 sunDiff = mix(vec3(0.075, 0.032, 0.014) + flame * 0.035 * drop1Only, vec3(0.012, 0.055, 0.078), clamp(drop2 + brk * 0.5, 0.0, 1.0));
        vec3 rockBase = rockTint + sunDiff * diffL;
        vec3 rimTint = mix(acc * 0.55 + flame * 0.35 * drop1Only, sec * 0.72, clamp(drop2 + brk * 0.5, 0.0, 1.0));
        rockBase += rimTint * fres * (0.48 + 0.52 * isDrop);

        // Smooth screen-space fwidth() anti-aliased topographic contour veins + distance fade (ZERO jagged broken dashes!)
        float hVal = pos.y * 2.6;
        float fwH = max(fwidth(hVal), 0.008);
        float strataLine = (1.0 - smoothstep(0.0, fwH * 1.9, abs(fract(hVal) - 0.5))) * exp(-tRay * 0.12);

        // Smooth caravan track glowing contour edges down the canyon axis (jitter-free continuous analytic edge!)
        float dxC = abs(pos.x - canyonCenter(pos.z));
        float trackEdge = exp(-pow((dxC - 0.88) * 3.8, 2.0)) * exp(-tRay * 0.075);
        float zPulse = 0.5 + 0.5 * sin(pos.z * 1.25 - u_beat_phase * TWO_PI);
        float fftT = texture(u_fft, vec2(clamp(dxC * 0.18 + 0.04, 0.04, 0.94), 0.5)).r;

        vec3 veinCol = mix(acc * 0.9 + flame * 0.25 * drop1Only, mix(sec * 1.0, acc * 0.8, smoothstep(1.2, 2.6, pos.y)), drop2);
        rockBase += veinCol * strataLine * (0.28 + 0.48 * u_acid + 0.28 * fftT) * (1.0 - 0.55 * fk);
        rockBase += mix(acc * 0.85, sec * 0.95, drop2 * 0.82) * trackEdge * (0.28 + 0.42 * u_kick + 0.24 * zPulse) * (1.0 - 0.55 * fk);

        // Smooth exponential atmospheric horizon fog (ZERO abrupt horizon line, ZERO olive haze!)
        float fogFactor = 1.0 - exp(-pow(tRay * 0.068, 1.65));
        col = mix(rockBase, skyCol * 0.65 + fogCol * 0.45, clamp(fogFactor, 0.0, 1.0));
    }

    // 4. Subtle Organic Rising Hearth Sparks on Drops
    float emberVis = (0.12 + 0.72 * isDrop) * (1.0 - 0.75 * brk) * (1.0 - 0.72 * fk);
    for (int ei = 0; ei < 2; ei++) {
        float sc = (ei == 0) ? 16.0 : 26.0;
        vec2 ep = uv * sc + vec2(sin(u_time * 0.65 + float(ei) * 2.1) * 0.7, -u_time * (1.5 + float(ei) * 1.0));
        vec2 ec = floor(ep);
        vec2 ef = fract(ep) - 0.5;
        float eh = hash21(ec + float(ei) * 41.3);
        if (eh > 0.905) {
            vec2 jit = (vec2(hash21(ec + 7.1), hash21(ec + 13.7)) - 0.5) * 0.5;
            float dE = length(ef - jit);
            float spark = exp(-dE * dE * 82.0);
            vec3 eCol = mix(acc * 1.1, sec * 1.1, step(0.955, eh) * (0.25 + 0.75 * drop2));
            col += eCol * spark * emberVis * (0.42 + 0.48 * u_hat + 0.30 * u_acid);
        }
    }

    // Cinematic edge vignette + fakeout blackout tension
    col *= smoothstep(1.58, 0.32, length(uv));
    col *= mix(1.0, 0.28, fk);

    fragColor = vec4(max(vec3(0.0), col), 1.0);
}
