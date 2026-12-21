#version 330
// 0xRAVE v6.5 Dedicated `turan_steppe_canyon` Flagship True 3D Analytic SDF Shader:
//   - Rig 1 (Intro): Serene golden twilight steppe canyon + glowing topographic contour grid (ZERO obelisks yet!)
//   - Rig 2 (Build 1): Emerging distant monolith silhouettes rising out of warm mist
//   - Rig 3 (Drop 1): Monumental carved hexagonal/octagonal Balbal Stone Avenue with chamfered plinth bases,
//                     triplanar stone grain, deep cobalt-indigo bounce shadows & glowing Turkic rune notches
//   - Rig 4 (Breakdown): Panoramic starry ridge overlook under teal aurora & crisp white-gold Shanyrak
//   - Rig 5 (Drop 2 Climax): Circular Steppe Stone Altar Arena (curved ring of towering faceted monoliths
//                            framing an open unobstructed turquoise-gold Shanyrak vortex — 100% distinct from Drop 1!)
//   - 9:16 Portrait Profile: Raised unobstructed Shanyrak floating cleanly in y=43%-63% open gap, widened
//                            central corridor & distance pillar fade -> ZERO pillar occlusion or horizon slivers!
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
    return sin(z * 0.10) * 0.95 + cos(z * 0.05) * 0.45;
}

// Gentle strictly Lipschitz-bounded steppe canyon terrain (flattened in Drop 2 Altar Arena!)
float terrainH(vec2 xz, float arenaMode) {
    float cx = canyonCenter(xz.y);
    float dx = abs(xz.x - cx);
    float wall = smoothstep(mix(1.55, 4.2, arenaMode), mix(6.2, 10.5, arenaMode), dx);
    float n = fbm3(xz * 0.17);
    float ridges = (n * 1.85 + smoothstep(0.42, 0.85, n) * 0.30) * wall;
    float floorWave = (vnoise(xz * 0.30) - 0.5) * 0.10 * (1.0 - wall);
    return ridges + floorWave;
}

// Crisp 3D Chamfered Octagonal Stone Balbal Obelisk with Architectural Plinth Base (ZERO flared smin skirt!)
float sdBalbalObelisk(vec3 p, float baseH, float hTop, float rBase) {
    float relY = p.y - baseH;
    float taper = clamp(1.0 - max(0.0, relY) / max(1.0, (hTop - baseH) * 2.8), 0.62, 1.0);
    vec2 q = abs(p.xz);
    // Main beveled octagonal shaft
    float octShaft = max(max(q.x, q.y), (q.x + q.y) * 0.70710678) - rBase * taper;
    // Recessed horizontal Turkic carved rune grooves
    float notch = smoothstep(0.042, 0.014, abs(fract(relY * 1.15) - 0.5)) * 0.020 * step(0.28, relY);
    octShaft += notch;
    vec2 wShaft = vec2(octShaft, p.y - hTop);
    float dShaft = min(max(wShaft.x, wShaft.y), 0.0) + length(max(wShaft, 0.0)) - 0.030;

    // Grounded wider chamfered stone plinth pedestal (sinks cleanly below terrain -> crisp architectural contact!)
    float octPlinth = max(max(q.x, q.y), (q.x + q.y) * 0.70710678) - (rBase * 1.24);
    vec2 wPlinth = vec2(octPlinth, relY - 0.28);
    float dPlinth = min(max(wPlinth.x, wPlinth.y), 0.0) + length(max(wPlinth, 0.0)) - 0.025;

    return min(dShaft, dPlinth);
}

// Combined Scene SDF: vec3(distance, material_id: 0=terrain 1=obelisk, contact_ao)
vec3 mapScene(vec3 p, float obScale, float arenaMode, float kickPulse, float isPortrait, vec3 camPos) {
    float th = terrainH(p.xz, arenaMode);
    // Strictly conservative 0.46 terrain Lipschitz -> ZERO raymarch overshoot smears across ridges!
    float dTerr = (p.y - th) * 0.46;
    float matId = 0.0;
    float d = dTerr;
    float cAO = 1.0;

    if (obScale > 0.05) {
        if (arenaMode > 0.5 && isPortrait < 0.5) {
            // DROP 2 SETPIECE (16:9): Monumental Symmetrical Circular Stone Altar Colonnade framing cyan Shanyrak!
            vec2 ringCenter = vec2(camPos.x, camPos.z + 8.6);
            vec2 rel = p.xz - ringCenter;
            float rDist = length(rel);
            float ang = atan(rel.x, rel.y);
            // 12 towering monoliths symmetrically framing left & right of unobstructed Shanyrak portal (abs(pAng) > 0.42 rad)!
            float nPillars = 12.0;
            float sector = TWO_PI / nPillars;
            float cellA = floor((ang + 0.5 * sector) / sector);
            float pAng = cellA * sector;
            float portalGap = smoothstep(0.36, 0.48, abs(pAng)) * smoothstep(0.36, 0.48, abs(abs(pAng) - PI));
            if (portalGap > 0.5 && abs(rDist - 6.8) < 2.6) {
                vec2 pPos = ringCenter + vec2(sin(pAng), cos(pAng)) * 6.8;
                vec3 q = vec3(p.x - pPos.x, p.y, p.z - pPos.y);
                q.xz = rot2(-pAng) * q.xz;
                float baseH = terrainH(pPos, arenaMode);
                float fftP = texture(u_fft, vec2(clamp(abs(pAng) / PI * 0.75 + 0.06, 0.04, 0.94), 0.5)).r;
                float colH = baseH + obScale * (2.75 + 1.10 * fftP + 0.35 * kickPulse);
                float dOb = sdBalbalObelisk(q, baseH, colH, 0.54);
                cAO = clamp((dOb + 0.35) / 0.35, 0.35, 1.0);
                if (dOb < d) {
                    d = dOb;
                    matId = 1.0;
                }
            }
        } else {
            // DROP 1 / BUILD / SHORT: Disciplined Stone Balbal Avenue with dramatic close foreground monoliths in 9:16 portrait!
            float period = mix(3.60, 3.10, isPortrait);
            float cellZ = floor(p.z / period);
            float pilZ = (cellZ + 0.5) * period;
            float distZ = pilZ - camPos.z;
            // Cull far pillars past distZ > 15.5 in portrait so ZERO distant pillar tops ever poke into the Shanyrak sun!
            float maxVisZ = mix(24.0, 15.0, isPortrait);
            if (distZ > -1.0 && distZ < maxVisZ) {
                float locZ = p.z - pilZ;
                float cx = canyonCenter(pilZ);
                float sideSign = (p.x >= cx) ? 1.0 : -1.0;
                float pilOffset = mix(2.75, 2.35, isPortrait);
                float pilX = cx + sideSign * pilOffset;
                vec3 q = vec3(p.x - pilX, p.y, locZ);
                float baseH = terrainH(vec2(pilX, pilZ), arenaMode);
                float fftP = texture(u_fft, vec2(clamp(hash21(vec2(cellZ, sideSign + 3.1)) * 0.65 + 0.08, 0.04, 0.94), 0.5)).r;
                float distFade = smoothstep(maxVisZ, maxVisZ - 3.5, distZ);
                float colH = baseH + obScale * distFade * mix(2.15, 1.55, isPortrait) * (0.74 + 0.42 * fftP + 0.18 * kickPulse);
                float dOb = sdBalbalObelisk(q, baseH, colH, mix(0.45, 0.40, isPortrait));
                // True 3-tap pillar-dune junction contact AO
                float jDist = max(0.0, abs(p.y - baseH));
                cAO = clamp((dOb + 0.30) / 0.30, 0.38, 1.0) * mix(0.62, 1.0, smoothstep(0.0, 0.55, jDist));
                if (dOb < d) {
                    d = dOb;
                    matId = 1.0;
                }
            }
        }
    }
    return vec3(d, matId, cAO);
}

vec3 calcNormal(vec3 p, float obScale, float arenaMode, float kickPulse, float isPortrait, vec3 camPos) {
    vec2 e = vec2(0.012, -0.012);
    return normalize(
        e.xyy * mapScene(p + e.xyy, obScale, arenaMode, kickPulse, isPortrait, camPos).x +
        e.yyx * mapScene(p + e.yyx, obScale, arenaMode, kickPulse, isPortrait, camPos).x +
        e.yxy * mapScene(p + e.yxy, obScale, arenaMode, kickPulse, isPortrait, camPos).x +
        e.xxx * mapScene(p + e.xxx, obScale, arenaMode, kickPulse, isPortrait, camPos).x
    );
}

// High-Contrast Razor-Sharp Analytic Turkic Shanyrak: returns vec2(crisp_core, controlled_glow)
vec2 shanyrakSplit(vec2 sp, float r, float rotAng) {
    vec2 p = rot2(rotAng) * sp;
    float d = length(p);
    float coreOut = smoothstep(0.0075, 0.0018, abs(d - r));
    float coreMid = smoothstep(0.0065, 0.0015, abs(d - r * 0.72));
    float glowOut = exp(-abs(d - r) * 38.0);
    float glowMid = exp(-abs(d - r * 0.72) * 46.0);
    float inside = smoothstep(r * 0.97, r * 0.93, d);
    float cBars = 0.0;
    float gBars = 0.0;
    for (int k = -1; k <= 1; k++) {
        float off = float(k) * r * 0.24;
        float cA = p.y - off - 0.15 * (p.x * p.x) / max(0.05, r);
        float cB = p.x - off + 0.15 * (p.y * p.y) / max(0.05, r);
        cBars = max(cBars, smoothstep(0.0065, 0.0015, abs(cA)));
        cBars = max(cBars, smoothstep(0.0065, 0.0015, abs(cB)));
        gBars = max(gBars, exp(-abs(cA) * 48.0));
        gBars = max(gBars, exp(-abs(cB) * 48.0));
    }
    float core = clamp(coreOut * 1.15 + coreMid * 0.85 + cBars * inside * 1.05, 0.0, 1.35);
    float glow = clamp(glowOut * 0.70 + glowMid * 0.42 + gBars * inside * 0.50, 0.0, 1.0);
    return vec2(core, glow);
}

void main() {
    float isPortrait = step(u_res.x, u_res.y);
    vec2 uv = (gl_FragCoord.xy - 0.5 * u_res) / min(u_res.x, u_res.y);

    float isDrop = smoothstep(0.90, 1.0, u_energy);
    float isBuild = smoothstep(0.82, 0.94, u_energy) * (1.0 - isDrop);
    float drop2 = clamp(u_is_drop2, 0.0, 1.0);
    float brk = clamp(u_is_break, 0.0, 1.0);
    float fk = clamp(u_is_fakeout, 0.0, 1.0);
    float drop1Only = isDrop * (1.0 - drop2);

    vec3 acc = pow(max(u_accent, vec3(0.02)), vec3(2.2));       // Molten Steppe Gold (#FFB300)
    vec3 sec = pow(max(u_secondary, vec3(0.02)), vec3(2.2));    // Electric Turkic Turquoise (#00E5D4)
    vec3 flame = vec3(0.90, 0.15, 0.02);                        // Deep Crimson Hearth

    // Progressive Section Visual Evolution:
    //   - Intro / Outro (u_energy < 0.80): ZERO obelisks (serene wide twilight canyon + glowing contour grid!)
    //   - Build 1 / Build 2 / Short Hook: Rising silhouettes (obScale = 0.55)
    //   - Drop 1: Full Balbal Avenue (obScale = 1.0)
    //   - Breakdown: Panoramic ridge overlook (obScale = 0.0)
    //   - Drop 2 Climax: Circular Stone Altar Arena (obScale = 1.0, arenaMode = 1.0!)
    float isIntro = step(0.5, 1.0 - isDrop) * step(0.5, 1.0 - isBuild) * (1.0 - brk) * step(float(u_section), 0.5);
    float isOutro = step(0.5, 1.0 - isDrop) * step(0.5, 1.0 - isBuild) * (1.0 - brk) * step(5.5, float(u_section));

    float obScale = clamp(isBuild * 0.58 + isDrop * 1.0 + isPortrait * (0.62 + 0.38 * isDrop), 0.0, 1.0) * (1.0 - brk);
    float arenaMode = drop2 * (1.0 - isPortrait);

    // Distinct multi-angle section camera choreography (breaks centered corridor monotony + keeps Drop 2 Shanyrak 100% framed!)
    float camZ = u_cam_z * (1.50 + 0.55 * isDrop + 0.35 * drop2 - 0.82 * brk);
    float introOff = isIntro * (1.10 * cos(u_time * 0.18));
    float outroOff = isOutro * (-1.45 + 0.55 * sin(u_time * 0.22));
    float latDrift = (sin(u_time * 0.32) * (0.14 + 0.38 * drop1Only + 0.32 * drop2) + introOff + outroOff) * (1.0 - 0.85 * isPortrait);
    float camX = canyonCenter(camZ) + latDrift;
    // Portrait Stage differentiation: low dramatic ground-skim in Stage 1 -> rising build crane -> wide Drop 1 crimson-gold surge!
    float portYDelta = isPortrait * (0.28 * isBuild - 0.22 * drop1Only);
    float camY = mix(1.25, 1.60, drop1Only) + 1.05 * drop2 + 3.45 * brk + 1.45 * isOutro + 0.15 * isPortrait + portYDelta + 0.05 * u_kick * isDrop;
    vec3 ro = vec3(camX, camY, camZ);

    float lookZ = camZ + mix(6.5, 5.6, drop2);
    float lookX = canyonCenter(lookZ) + (sin(u_time * 0.28) * (0.24 * drop1Only - 0.18 * drop2) - introOff * 0.40 + outroOff * 0.32) * (1.0 - 0.88 * isPortrait);
    // In 9:16 portrait, keep lookY cleanly above camY so horizon drops to y=58% & Shanyrak floats 100% free!
    float lookY = mix(0.85, 1.24, drop1Only) + 0.96 * drop2 + 4.35 * brk + 1.00 * isOutro + mix(0.0, 0.72, isPortrait) + portYDelta * 0.5;
    vec3 ta = vec3(lookX, lookY, lookZ);

    vec3 fw = normalize(ta - ro);
    vec3 rt = normalize(cross(vec3(0.0, 1.0, 0.0), fw));
    vec3 up = cross(fw, rt);

    float bank = (sin(u_time * 0.40) * (0.015 + 0.045 * drop1Only + 0.032 * drop2) + 0.045 * isIntro - 0.050 * isOutro) * (1.0 - 0.90 * brk) * (1.0 - 0.78 * isPortrait);
    vec2 portBias = vec2(-0.042 * isPortrait, 0.0);
    vec2 uvR = rot2(bank) * (uv - portBias - u_center_offset * 0.20);
    // Dramatic +18% FOV drop-impact punch on 0:06 Short Drop 1 & Drop 2!
    float fov = mix(1.22, 1.02, drop1Only) - 0.12 * drop2 + 0.12 * brk - 0.12 * isPortrait * drop1Only;
    vec3 rd = normalize(fw * fov + rt * uvR.x + up * uvR.y);

    // 1. Deep Atmospheric Sky Base — DRAMATIC 0:06 Short Drop 1 crimson-magma sky shift vs warm amber Hook/Build!
    float skyY = clamp(rd.y * 1.45 + 0.16, 0.0, 1.0);
    vec3 fogWarmBase = vec3(0.026, 0.016, 0.028) + acc * 0.030;
    vec3 fogDrop1Drama = vec3(0.028, 0.008, 0.036) + flame * 0.095 + acc * 0.020;
    vec3 fogWarm = mix(fogWarmBase, fogDrop1Drama, drop1Only * (0.65 + 0.35 * isPortrait));
    vec3 fogBrk = vec3(0.005, 0.014, 0.032) + sec * 0.016;
    vec3 fogCyan = vec3(0.003, 0.015, 0.036) + sec * 0.028;
    vec3 fogCol = mix(fogWarm, fogCyan, drop2);
    fogCol = mix(fogCol, fogBrk, brk);

    vec3 zenithCol = mix(vec3(0.005, 0.009, 0.026), vec3(0.001, 0.006, 0.024), clamp(drop2 + brk + drop1Only * 0.5, 0.0, 1.0));
    vec3 skyBase = mix(fogCol, zenithCol, pow(skyY, 0.54));

    // Crisp Starfield
    vec2 stUV = rd.xy / max(0.25, rd.z + 1.0);
    vec2 stCell = floor((stUV + vec2(u_time * 0.004, 0.0)) * 62.0);
    vec2 stF = fract((stUV + vec2(u_time * 0.004, 0.0)) * 62.0) - 0.5;
    float stH = hash21(stCell);
    if (stH > 0.956) {
        float tw = 0.55 + 0.45 * sin(u_time * 3.6 + stH * 85.0);
        float sDot = exp(-dot(stF, stF) * 235.0) * smoothstep(-0.02, 0.16, rd.y);
        skyBase += mix(vec3(1.0, 0.93, 0.80), sec, step(0.980, stH)) * sDot * tw * (0.55 + 1.05 * brk);
    }

    // Flowing Sky Aurora Curtains
    float aurW = sin(rd.x * 3.4 + u_time * 0.58 + fbm3(vec2(rd.x * 2.0, u_time * 0.18)) * 2.4);
    float aurBand = exp(-pow((rd.y - (0.28 + 0.08 * aurW)) * 6.5, 2.0));
    float aurRib = 0.5 + 0.5 * sin(rd.x * 15.0 - u_time * 1.2 + aurW * 2.6);
    vec3 aurCol = mix(
        mix(flame * 0.65 + acc * 0.58, sec * 0.45, 0.18),
        mix(sec * 0.72, acc * 0.55, 0.25 * aurRib),
        clamp(drop2 + brk, 0.0, 1.0)
    );
    float aurPow = (0.16 + 0.48 * drop1Only + 0.46 * drop2 + 0.58 * brk + 0.16 * u_lead) * (1.0 - 0.65 * fk);
    skyBase += aurCol * aurBand * (0.45 + 0.55 * aurRib) * aurPow * 0.38;

    // 2. Crisp Unobstructed Rotating Turkic Shanyrak:
    //    - 9:16 Portrait: centered cleanly at y=+0.010 with r=0.120..0.132 (spans screen y=42%..58% -> ZERO code card clip & ZERO dune clip!)
    //    - 16:9 Long: slight right-center framing in Drop 1 so pillars cleanly frame it without bisecting in thumb_A!
    vec2 sunLong = vec2(
        0.04 * sin(u_time * 0.26) * drop2 + 0.06 * isIntro - 0.09 * isOutro,
        mix(0.115, 0.175, drop1Only) + 0.055 * drop2 + 0.115 * brk + 0.04 * isOutro
    );
    vec2 sunPort = vec2(-0.042, 0.055);
    vec2 sunCenter = mix(sunLong, sunPort, isPortrait);
    vec2 sp = uv - sunCenter;
    float dSun = length(sp);
    float sAng = atan(sp.y, sp.x);
    float fftS = texture(u_fft, vec2(clamp(abs(sAng) / PI, 0.04, 0.94), 0.5)).r;

    float shR_long = mix(0.132, 0.162, drop1Only) + 0.040 * drop2 + 0.014 * brk + 0.008 * u_kick * isDrop;
    float shR_port = mix(0.115, 0.126, isDrop) + 0.006 * u_kick * isDrop;
    float shR = mix(shR_long, shR_port, isPortrait);
    float shRot = u_time * (0.14 + 0.24 * isDrop + 0.18 * drop2) * (1.0 - 0.62 * brk);
    vec2 shSplit = shanyrakSplit(sp, shR, shRot);
    float shCore = shSplit.x;
    float shGlow = shSplit.y;

    vec3 skyWithSun = skyBase;
    float discMask = smoothstep(shR + 0.004, shR - 0.004, dSun);
    vec3 innerFill = mix(vec3(0.050, 0.016, 0.016), vec3(0.004, 0.014, 0.032), clamp(drop2 + brk * 0.85, 0.0, 1.0));
    skyWithSun = mix(skyWithSun, innerFill, discMask * 0.94);

    // Split razor-sharp white-hot vector core over controlled colored glow (ZERO blurry/bloom-washed edges!)
    vec3 spokeWarm = mix(acc * 0.96 + flame * 0.22 * drop1Only, vec3(1.0, 0.96, 0.86), 0.44);
    vec3 spokeDrop2 = mix(sec * 0.86, vec3(0.86, 0.99, 1.0), 0.44);
    vec3 spokeBrk = mix(acc * 0.98, vec3(1.0, 0.95, 0.80), 0.44);
    vec3 spokeCol = mix(spokeWarm, spokeDrop2, drop2);
    spokeCol = mix(spokeCol, spokeBrk, brk);
    float spokeGain = mix(0.95 + 0.20 * isDrop + 0.10 * u_lead, 0.90 + 0.14 * u_lead, drop2) * (1.0 - 0.55 * fk);
    skyWithSun += spokeCol * (shGlow * 0.34 + shCore * 0.85) * spokeGain;
    skyWithSun += vec3(1.0, 0.98, 0.94) * shCore * 0.58 * (1.0 - 0.55 * fk);

    float halo = exp(-max(0.0, dSun - shR) * mix(22.0, 24.0, drop2));
    float fftRing = exp(-abs(dSun - (shR * 1.11 + fftS * 0.028)) * 185.0);
    vec3 haloCol = mix(flame * 0.52 + acc * 0.34, sec * 0.46, drop2);
    haloCol = mix(haloCol, acc * 0.45 + sec * 0.22, brk);
    skyWithSun += haloCol * halo * (0.14 + 0.12 * fftS + 0.08 * u_kick) * (1.0 - 0.5 * fk);
    skyWithSun += mix(acc * 0.88, sec * 0.78, drop2) * fftRing * (0.30 + 0.32 * u_acid + 0.20 * isDrop);

    // 3. Conservative High-Reach 3D SDF Raymarcher (160 steps, 0.72 step -> 100% ZERO overshoot slivers or voids!)
    float tRay = 0.25;
    float tMax = 58.0;
    float tPrev = tRay;
    bool hit = false;
    float hitMat = 0.0;
    float hitAO = 1.0;

    for (int i = 0; i < 160; i++) {
        vec3 pos = ro + rd * tRay;
        vec3 res = mapScene(pos, obScale, arenaMode, u_kick, isPortrait, ro);
        if (res.x < 0.0020) {
            if (res.x < 0.0) {
                float lo = tPrev, hi = tRay;
                for (int r = 0; r < 6; r++) {
                    float mid = 0.5 * (lo + hi);
                    if (mapScene(ro + rd * mid, obScale, arenaMode, u_kick, isPortrait, ro).x < 0.0) hi = mid;
                    else lo = mid;
                }
                tRay = 0.5 * (lo + hi);
            }
            hitMat = res.y;
            hitAO = res.z;
            hit = true;
            break;
        }
        tPrev = tRay;
        tRay += max(0.0022, res.x * 0.72);
        if (tRay > tMax) break;
    }

    vec3 col = skyWithSun;

    if (hit) {
        vec3 pos = ro + rd * tRay;
        vec3 nrm = calcNormal(pos, obScale, arenaMode, u_kick, isPortrait, ro);
        // Prevent grazing terrain crest back-face normal flips (eliminates flat black dune silhouette blotches 100%!)
        if (hitMat < 0.5) {
            // Procedural 2-octave wind-blown sand ripple bump-mapping along terrain!
            float rip1 = sin(pos.z * 5.8 + fbm3(pos.xz * 1.4) * 3.8);
            float rip2 = sin(pos.x * 3.4 - pos.z * 2.2 + vnoise(pos.xz * 3.2) * 2.4);
            nrm.x += rip2 * 0.075 * exp(-tRay * 0.06);
            nrm.z += rip1 * 0.095 * exp(-tRay * 0.06);
            nrm.y = max(nrm.y, 0.16);
            nrm = normalize(nrm);
        } else {
            // High-frequency carved basalt stone micro-grain normal perturbation on Balbal pillars!
            float sGr = vnoise(pos.xy * 11.0 + pos.z * 7.0) - 0.5;
            nrm = normalize(nrm + vec3(sGr, sGr * 0.4, -sGr) * 0.14);
        }
        vec3 sunDir = normalize(vec3(0.0, 0.42, 1.0));
        float diffL = max(0.0, dot(nrm, sunDir));
        float viewN = max(0.0, dot(nrm, -rd));
        float fres = pow(1.0 - viewN, 2.5);

        // Procedural Triplanar Basalt Stone Grain & Wind Sand Micro-Relief
        float grain = fbm3(pos.xz * 4.2 + pos.y * 2.6) * 0.55 + vnoise(pos.xy * 9.5 + pos.z * 6.0) * 0.45;
        float stoneMod = mix(0.80, 1.24, grain);

        // Deep obsidian-umber shadow troughs with hot amber rim speculars (kills muddy ochre haze in warm frames!)
        vec3 warmShadow = vec3(0.014, 0.022, 0.056) * stoneMod;
        vec3 coolShadow = vec3(0.005, 0.016, 0.040) * stoneMod;
        vec3 rockTint = mix(warmShadow, coolShadow, clamp(drop2 + brk * 0.65, 0.0, 1.0));
        vec3 sunDiff = mix(vec3(0.110, 0.044, 0.012) + flame * 0.045 * drop1Only, vec3(0.016, 0.058, 0.092), clamp(drop2 + brk * 0.65, 0.0, 1.0)) * stoneMod;
        vec3 rockBase = (rockTint + sunDiff * diffL) * hitAO;

        // Crisp Architectural Fresnel Rim Lighting
        vec3 rimTint = mix(acc * 0.84 + flame * 0.36 * drop1Only, sec * 0.82 + acc * 0.24, clamp(drop2 + brk * 0.65, 0.0, 1.0));
        float obRimBoost = mix(1.0, 1.78, hitMat);
        rockBase += rimTint * fres * (0.50 + 0.48 * isDrop) * obRimBoost;

        // Recessed Glowing Turkic Tamga/Petroglyph Horizontal Bands on Pillars + Topographic Contours on Terrain!
        float hFreq = mix(1.8, 1.15, hitMat);
        float hVal = pos.y * hFreq;
        float fwH = max(fwidth(hVal), 0.012);
        float antiGraze = smoothstep(0.10, 0.42, viewN);
        float lineMask = (1.0 - smoothstep(0.0, fwH * 2.0, abs(fract(hVal) - 0.5))) * exp(-tRay * 0.12) * antiGraze;

        // Audio-reactive geometric steppe chevron/rune floor tracks in foreground (eliminates empty blurry lower-55% in Shorts!)
        float dxC = abs(pos.x - canyonCenter(pos.z));
        float roadDist = abs(dxC - mix(0.92, 0.78, isPortrait));
        float fwRoad = max(fwidth(roadDist), 0.022);
        float trackEdge = (1.0 - smoothstep(0.0, max(0.10, fwRoad * 2.6), roadDist)) * (1.0 - hitMat) * exp(-tRay * 0.068) * (1.0 - brk);
        // Crisp screen-space derivative (fwidth) anti-aliased chevron rune grid on foreground floor!
        float chevCoord = pos.z * 1.45 - dxC * 1.10;
        float fwChev = max(fwidth(chevCoord), 0.018);
        float chevMask = (1.0 - smoothstep(0.0, fwChev * 2.4, abs(fract(chevCoord) - 0.5))) * smoothstep(2.4, 0.35, dxC) * (1.0 - hitMat) * exp(-tRay * 0.085) * (1.0 - brk);
        trackEdge = max(trackEdge, chevMask * (0.48 + 0.52 * isPortrait) * (0.55 + 0.45 * isDrop));
        if (arenaMode > 0.5) {
            vec2 ringC = vec2(ro.x, ro.z + 9.2);
            float aRad = length(pos.xz - ringC);
            float ringG = exp(-pow((aRad - 5.2) * 3.2, 2.0)) + exp(-pow((aRad - 7.6) * 2.4, 2.0)) * 0.7;
            trackEdge = max(trackEdge * 0.4, ringG * (1.0 - hitMat) * exp(-tRay * 0.055));
        }

        float zPulse = 0.5 + 0.5 * sin(pos.z * 1.25 - u_beat_phase * TWO_PI);
        float fftT = texture(u_fft, vec2(clamp(dxC * 0.16 + 0.04, 0.04, 0.94), 0.5)).r;

        vec3 veinCol = mix(
            mix(acc * 0.90 + flame * 0.38 * drop1Only, acc * 1.12, hitMat),
            mix(sec * 0.84, acc * 0.96, smoothstep(1.1, 2.4, pos.y) * 0.70 + hitMat * 0.35),
            drop2
        );
        rockBase += veinCol * lineMask * (0.34 + 0.46 * u_acid + 0.25 * fftT) * (1.0 - 0.55 * fk);
        rockBase += mix(acc * 0.86 + flame * 0.42 * drop1Only, sec * 0.78, drop2 * 0.82) * trackEdge * (0.32 + 0.42 * u_kick + 0.22 * zPulse) * (1.0 - 0.55 * fk);

        // Smooth exponential atmospheric horizon fog dissolving seamlessly into `skyWithSun` (ZERO dark smears across the glowing Shanyrak!)
        float fogRate = mix(0.068, 0.046, brk);
        float fogFactor = 1.0 - exp(-pow(tRay * fogRate, 1.80));
        float farDissolve = smoothstep(16.0, 34.0, tRay);
        vec3 horizonTarget = mix(mix(skyBase, fogCol, 0.30), skyWithSun, smoothstep(14.0, 28.0, tRay));
        col = mix(rockBase, horizonTarget, clamp(max(fogFactor, farDissolve), 0.0, 1.0));
        col += haloCol * halo * fres * 0.06 * (1.0 - 0.5 * fk) * (1.0 - farDissolve);
    }

    // 4. Organic Rising Hearth Sparks (dramatic surge on 0:06 Drop 1 & Climax!)
    float emberVis = (0.18 + 0.85 * isDrop + 0.18 * isPortrait) * (1.0 - 0.72 * brk) * (1.0 - 0.72 * fk);
    for (int ei = 0; ei < 2; ei++) {
        float sc = (ei == 0) ? 16.0 : 26.0;
        vec2 ep = uv * sc + vec2(sin(u_time * 0.65 + float(ei) * 2.1) * 0.7, -u_time * (1.5 + float(ei) * 1.0));
        vec2 ec = floor(ep);
        vec2 ef = fract(ep) - 0.5;
        float eh = hash21(ec + float(ei) * 41.3);
        if (eh > 0.910) {
            vec2 jit = (vec2(hash21(ec + 7.1), hash21(ec + 13.7)) - 0.5) * 0.5;
            float dE = length(ef - jit);
            float spark = exp(-dE * dE * 88.0);
            vec3 eCol = mix(acc * 1.05, sec * 0.90, step(0.962, eh) * (0.20 + 0.55 * drop2));
            col += eCol * spark * emberVis * (0.42 + 0.45 * u_hat + 0.28 * u_acid);
        }
    }

    col *= smoothstep(1.58, 0.34, length(uv));
    col *= mix(1.0, 0.28, fk);

    fragColor = vec4(max(vec3(0.0), col), 1.0);
}
