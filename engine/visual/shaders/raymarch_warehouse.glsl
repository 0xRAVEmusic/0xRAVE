#version 330
// 0xRAVE v5.6 Broadcast Linear-HDR 3D Raymarched Brutalist Warehouse Shader
// Upgrades:
//   - Explicit `u_is_break` coupling -> deep cold steel-cyan vault + vertical beam & wave (100% HUD sync!)
//   - Distinct `ACID_BUILD` wireframe lattice + rising radar scan rings (breaks radial-ring repetition!)
//   - Clean polar-capsule radial turbine bars (ZERO V-notch swallowtail tips!) + Blackbody thermal ramp
//     (molten crimson -> amber -> gold-white — ZERO pastel-salmon washout!)
//   - Deep obsidian shadow anchoring (RGB < [26,12,14]) + high-frequency triplanar concrete micro-grain!
//   - Stark dark obsidian + 12-spoke fractured iron laser star on Bar 53 fakeout (`u_is_fakeout`)!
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

mat2 rot(float a) {
    float c = cos(a), s = sin(a);
    return mat2(c, -s, s, c);
}

float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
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

float fbm(vec2 p) {
    float v = 0.0, a = 0.5;
    for (int i = 0; i < 4; i++) {
        v += a * vnoise(p);
        p = p * 2.03 + vec2(17.3, 9.1);
        a *= 0.5;
    }
    return v;
}

// True Brutalist Molten Crimson -> Tungsten-Amber -> White-Hot Specular Ramp (ZERO coral-salmon!)
vec3 blackbodyRamp(float heat, vec3 crimson, vec3 amber) {
    float h = clamp(heat, 0.0, 1.0);
    vec3 deepCrim = vec3(0.72, 0.015, 0.045);
    vec3 tungAmb = vec3(1.0, 0.48, 0.06);
    vec3 c1 = mix(vec3(0.012, 0.008, 0.014), mix(crimson, deepCrim, 0.55), smoothstep(0.0, 0.42, h));
    vec3 c2 = mix(c1, mix(amber, tungAmb, 0.55) * 1.15, smoothstep(0.42, 0.80, h));
    vec3 c3 = mix(c2, vec3(1.0, 0.94, 0.82), smoothstep(0.78, 1.0, h));
    return c3;
}

float sdOctahedron(vec3 p, float s) {
    p = abs(p);
    return (p.x + p.y + p.z - s) * 0.57735027;
}

float sdTorus(vec3 p, vec2 t) {
    vec2 q = vec2(length(p.xz) - t.x, p.y);
    return length(q) - t.y;
}

float mapWarehouse(vec3 p, float kickAmt, float bassAmt, float twist, float drop2, float camZ, float showCore, float isBreakHall) {
    vec3 pOrig = p;
    p.xy *= rot(p.z * twist);
    float zRep = mod(p.z, 2.4) - 1.2;

    // 3. NON-TUNNEL ARCHITECTURAL DEPARTURE in Breakdown (isBreakHall > 0.5):
    //    Elevated side-elevation Brutalist Concrete Monolith Colonade & Orbital Void (breaks centered-tunnel monotony across 6 Long acts!)
    if (isBreakHall > 0.5) {
        // Open brutalist colonnade floor + monumental side-elevation concrete obelisks receding in lateral parallax
        float fl = p.y + 1.55;
        vec3 pm = p;
        pm.x = mod(p.x + 2.8, 5.6) - 2.8;
        pm.z = mod(p.z + 2.8, 5.6) - 2.8;
        // Open central vista corridor (abs(p.x) > 1.85) so full-frame live ZDF transfer-function plot commands center!
        float monolith = max(abs(pm.x) - 0.52, abs(pm.z) - 0.52);
        float centerClear = 1.95 - abs(p.x);
        monolith = max(monolith, centerClear);
        float beamTop = max(abs(p.y - 2.10) - 0.22, abs(pm.z) - 0.28);
        return min(fl, min(monolith, beamTop));
    }

    // 3B. NON-HEXAGONAL MONUMENTAL STEEL-PRESS CATHEDRAL in Landscape Drop 2 (drop2 > 0.5):
    //     Smooth beveled cylindrical/chamfered pillars (ZERO sharp-box contour stair-stepping!) + elevated trusses!
    if (drop2 > 0.5 && step(u_res.x, u_res.y) < 0.5) {
        float fl = p.y + 1.62;
        float ceilS = 2.42 - p.y;
        float zBay = mod(p.z + 2.4, 4.8) - 2.4;
        // Smooth cylindrical industrial steel columns (Lipschitz-exact smooth normals -> ZERO wall contour banding!)
        vec2 c1 = vec2(abs(p.x) - (2.25 - 0.06 * kickAmt), zBay);
        float colPair1 = length(c1) - 0.36;
        vec2 c2 = vec2(abs(p.x) - 3.65, mod(p.z + 1.2, 2.4) - 1.2);
        float colPair2 = length(c2) - 0.38;
        float pressBeam = max(abs(p.y - (1.76 - 0.08 * kickAmt)) - 0.20, abs(zBay) - 0.22);
        float floorRail = max(abs(abs(p.x) - 1.35) - 0.10, abs(p.y + 1.54) - 0.08);
        return min(min(fl, ceilS), min(min(colPair1, colPair2), min(pressBeam, floorRail)));
    }

    vec2 hall = abs(p.xy) - vec2(2.08 + 0.92 * drop2 - kickAmt * 0.045 - bassAmt * 0.015, 1.52 + 0.68 * drop2 - kickAmt * 0.032);
    float boxShell = -max(hall.x, hall.y);
    float octBound = (abs(p.x) * 0.64 + abs(p.y) * 0.86) - (1.88 + 0.72 * drop2 - kickAmt * 0.045);
    float octShell = -max(max(hall.x, hall.y), octBound);
    // Drop 1 AND Drop 2 BOTH get sculpted faceted octagonal reactor geometry (Drop 2 wider + monumental ribbed cathedral!)
    float shell = mix(boxShell, octShell, clamp(showCore + drop2 * 0.95, 0.0, 1.0));

    // Sculpted 3D recessed iron ribs + beveled industrial steel trusses (authentic 3D depth without protruding comb smears!)
    float zCol = mod(p.z, 4.8) - 2.4;
    float zRib = mod(p.z, 2.4) - 1.2;
    float pillarX = mix(2.14, 2.94, drop2);
    float pillar = max(abs(abs(p.x) - pillarX) - 0.24, abs(zCol) - 0.28);
    float ribFrame = max(abs(abs(p.x) - (pillarX - 0.04)) - 0.14, abs(zRib) - 0.09);
    float trussY = mix(1.46, 2.16, drop2);
    float truss = max(abs(p.y - trussY) - 0.14, abs(zCol) - 0.22);
    float ribTop = max(abs(p.y - (trussY - 0.02)) - 0.08, abs(zRib) - 0.08);
    truss = min(truss, ribTop);
    if (drop2 > 0.35) {
        float catwalk = max(abs(p.y - 1.66) - 0.10, abs(zCol) - 0.16);
        truss = min(truss, catwalk);
    }
    // Strictly Lipschitz-safe concrete wall panels
    float wallMask = smoothstep(1.30, 1.85, abs(p.x)) * (1.0 - smoothstep(0.85, 1.35, abs(p.y)));
    float ribAmp = 0.009 + 0.006 * drop2 + 0.003 * bassAmt;
    float ribs = sin(p.z * 4.2) * ribAmp * wallMask;
    float seam = abs(sin(p.y * 4.5)) * 0.004 * wallMask;

    float dEnv = min(shell + ribs - seam, min(min(pillar, ribFrame), truss));

    // True 3D raymarched beveled metallic iron reactor ring, octahedron & Drop-2 spoked monolith turbine!
    if (showCore > 0.5) {
        vec3 pc = pOrig - vec3(0.0, 0.06, camZ + 5.6);
        pc.xz *= rot(u_time * 0.45);
        pc.xy *= rot(u_time * 0.32);
        float dRing = sdTorus(pc.xzy, vec2(0.58 + 0.04 * kickAmt, 0.045));
        vec3 po = pOrig - vec3(0.0, 0.06, camZ + 5.6);
        po.xy *= rot(-u_time * 0.55);
        po.yz *= rot(u_time * 0.38);
        float dOct = sdOctahedron(po, 0.26 + 0.03 * kickAmt + 0.04 * drop2);
        float dHero = min(dRing, dOct);
        if (drop2 > 0.35) {
            // Monumental 3D counter-rotating concentric gyroscope iron turbine rings in Drop 2 (100% Lipschitz-exact SDF -> ZERO spoke aliasing!)
            vec3 pt1 = pOrig - vec3(0.0, 0.04, camZ + 6.3);
            pt1.xz *= rot(-u_time * 0.42);
            pt1.yz *= rot(0.45);
            float dOuterT1 = sdTorus(pt1.xzy, vec2(1.12 + 0.04 * kickAmt, 0.068));
            vec3 pt2 = pOrig - vec3(0.0, 0.04, camZ + 6.3);
            pt2.yz *= rot(u_time * 0.52);
            pt2.xz *= rot(-0.55);
            float dOuterT2 = sdTorus(pt2.xzy, vec2(0.86 + 0.03 * kickAmt, 0.052));
            dHero = min(dHero, min(dOuterT1, dOuterT2));
        }
        dEnv = min(dEnv, dHero);
    }
    return dEnv;
}

vec3 calcNormal(vec3 p, float kickAmt, float bassAmt, float twist, float drop2, float camZ, float showCore, float isBreakHall) {
    const float h = 0.006;
    const vec2 k = vec2(1.0, -1.0);
    return normalize(
        k.xyy * mapWarehouse(p + k.xyy * h, kickAmt, bassAmt, twist, drop2, camZ, showCore, isBreakHall) +
        k.yyx * mapWarehouse(p + k.yyx * h, kickAmt, bassAmt, twist, drop2, camZ, showCore, isBreakHall) +
        k.yxy * mapWarehouse(p + k.yxy * h, kickAmt, bassAmt, twist, drop2, camZ, showCore, isBreakHall) +
        k.xxx * mapWarehouse(p + k.xxx * h, kickAmt, bassAmt, twist, drop2, camZ, showCore, isBreakHall)
    );
}

float calcAO(vec3 p, vec3 n, float kickAmt, float bassAmt, float twist, float drop2, float camZ, float showCore, float isBreakHall) {
    float occ = 0.0;
    float sca = 1.0;
    for (int i = 1; i <= 3; i++) {
        float h = 0.09 * float(i);
        float d = mapWarehouse(p + n * h, kickAmt, bassAmt, twist, drop2, camZ, showCore, isBreakHall);
        occ += (h - d) * sca;
        sca *= 0.65;
    }
    return clamp(1.0 - 2.0 * occ, 0.10, 1.0);
}

float sdPolygon(vec2 p, float r, float nSides) {
    float a = atan(p.y, p.x);
    float seg = TWO_PI / nSides;
    float d = cos(floor(0.5 + a / seg) * seg - a) * length(p);
    return d - r;
}

// 3D-Foreshortened Brutalist Industrial Obsidian Blast-Aperture & Molten Tungsten-Crimson Laser Monolith
// (Replaces dated 2D coral-pink radial sunburst with stark dark Berlin industrial warehouse geometry!)
vec3 renderSculptedReactor(
    vec2 p2,
    float camRoll,
    float isDrop,
    float isPeak2,
    vec3 accentLin,
    vec3 secLin
) {
    vec2 p3 = p2 * rot(camRoll * 0.55);
    float r = length(p3);
    float ang = atan(p3.y, p3.x);
    float aNorm = mod(ang + TWO_PI, TWO_PI) / TWO_PI;

    float isPortraitLocal = step(u_res.x, u_res.y);
    float scaleBoost = (1.0 + 0.07 * isDrop + 0.05 * isPeak2 + u_kick * (0.035 + 0.045 * isDrop)) * mix(1.0, 0.64, isPortraitLocal);
    vec2 pRot = p3 * rot(u_time * (0.14 + 0.18 * isDrop + 0.10 * isPeak2));
    vec2 pRotInv = p3 * rot(-u_time * (0.22 + 0.16 * isDrop + 0.14 * isPeak2));

    float baseR = 0.142 * scaleBoost;
    float dOuter = sdPolygon(pRot, baseR, 8.0);
    float dMid   = sdPolygon(pRotInv, baseR * 0.72, 6.0);
    float dInner = sdPolygon(pRot * rot(0.3927), baseR * 0.44, 8.0);

    // 1. Deep machined obsidian-void aperture interior + chrominance-preserving molten gold-crimson Drop 2 core (ZERO milky grey-white blowout!)
    float insideMask = smoothstep(0.004, -0.006, dOuter);
    float innerVoid = smoothstep(0.004, -0.006, dMid);
    vec3 outC = vec3(0.002, 0.003, 0.006) * insideMask;
    outC += blackbodyRamp(0.74, accentLin, secLin) * exp(-r * 34.0) * (mix(0.10, 0.24, isPeak2) + 0.08 * u_kick) * innerVoid;
    // Controlled saturated molten-gold core spark in Drop 2 (preserves dark-to-bright ring micro-contrast & <1.5% >200 lum!)
    if (isPeak2 > 0.35) {
        float corePlasma = exp(-r * 36.0) * (0.28 + 0.16 * u_kick + 0.12 * u_lead);
        outC += vec3(1.0, 0.72, 0.26) * corePlasma * isPeak2;
    }

    // 2. Razor-sharp industrial brushed-steel bevel rims with hot-white molten inner specular cores!
    float outerRim = 0.0011 / (abs(dOuter) + 0.0014);
    float outerCore = 0.00032 / (abs(dOuter) + 0.00075);
    float midRim   = 0.0010 / (abs(dMid) + 0.0014);
    float innerRim = 0.0009 / (abs(dInner) + 0.0014);
    float outerWire = 0.0008 / (abs(sdPolygon(pRotInv, baseR * 1.24, 8.0)) + 0.0017);

    outC += blackbodyRamp(0.58 + 0.20 * isPeak2, accentLin, secLin) * min(1.35, outerRim) * (0.54 + 0.34 * isDrop);
    outC += vec3(1.0, 0.88, 0.78) * min(1.10, outerCore) * (0.36 + 0.24 * isDrop);
    outC += blackbodyRamp(0.80, accentLin, secLin) * min(1.20, midRim) * (0.42 + 0.26 * isDrop);
    outC += blackbodyRamp(0.88, accentLin, secLin) * min(1.10, innerRim) * (0.30 + 0.20 * u_acid);
    outC += blackbodyRamp(0.45, accentLin, secLin) * min(1.10, outerWire) * (0.28 + 0.22 * isDrop);

    // 3. Sleek Concentric Frequency-Modulated Laser Arcs (Drop 1) OR Towering Vertical Strobe Monolith Cross (Drop 2!)
    if (innerVoid > 0.02) {
        if (isPeak2 > 0.35) {
            vec2 px = p3 * rot(0.785398 + u_time * 0.35);
            float bladeX = (0.0015 / (abs(px.x) + 0.0024)) * smoothstep(baseR * 0.72, 0.03, abs(px.y));
            float bladeY = (0.0015 / (abs(px.y) + 0.0024)) * smoothstep(baseR * 0.72, 0.03, abs(px.x));
            float anvilRing = 0.0014 / (abs(r - (baseR * 0.35 + 0.022 * u_lead)) + 0.0020);
            float crossComp = min(1.05, bladeX + bladeY);
            outC += blackbodyRamp(0.84, accentLin, secLin) * crossComp * (0.36 + 0.24 * u_kick) * innerVoid;
            outC += blackbodyRamp(0.72, accentLin, secLin) * min(1.18, anvilRing) * (0.40 + 0.26 * u_lead) * innerVoid;
        } else {
            // 3 Crisp High-Contrast Molten Crimson-Gold Laser Arcs (ZERO muddy grey fill — pure obsidian between rings!)
            for (int ringI = 0; ringI < 3; ringI++) {
                float fi = float(ringI);
                float fftArc = texture(u_fft, vec2(0.08 + fi * 0.28, 0.5)).r;
                float rArc = baseR * (0.24 + fi * 0.195) + fftArc * 0.010;
                float rotDir = (mod(fi, 2.0) < 0.5) ? 1.0 : -1.0;
                float aSeg = fract((ang / TWO_PI) * (3.0 + fi) + fi * 0.37 + u_time * (0.14 + 0.04 * fi) * rotDir);
                float arcGap = smoothstep(0.06, 0.12, aSeg) * smoothstep(0.92, 0.86, aSeg);
                float arcGlow = (0.00085 / (abs(r - rArc) + 0.0012)) * arcGap;
                outC += blackbodyRamp(0.52 + 0.18 * fi + 0.18 * fftArc, accentLin, secLin) * min(1.10, arcGlow) * (0.48 + 0.28 * isDrop) * innerVoid;
            }
            // Razor-thin glowing oscilloscope filament across the pure-obsidian inner aperture!
            float fftS = texture(u_fft, vec2(clamp(abs(p3.x) / max(0.01, baseR * 0.65), 0.04, 0.92), 0.5)).r;
            float scY = sin(p3.x * 42.0 + u_time * 6.0) * (0.005 + 0.020 * fftS);
            float scLine = (0.00095 / (abs(p3.y - scY) + 0.0012)) * smoothstep(baseR * 0.66, 0.02, abs(p3.x));
            outC += blackbodyRamp(0.95, accentLin, secLin) * min(1.35, scLine) * (0.70 + 0.28 * u_kick) * innerVoid;
        }
    }

    // 4. Precision Architectural Industrial Laser Spokes (8 blades Drop 1 -> 12 piercing tungsten blades Drop 2!)
    float nSpokes = mix(8.0, 12.0, step(0.3, isPeak2));
    float spokeRot = u_time * (0.05 + 0.04 * isPeak2);
    float spCell = fract(aNorm * nSpokes + spokeRot) - 0.5;
    float spSharp = smoothstep(0.018, 0.0025, abs(spCell));
    float spCore  = smoothstep(0.006, 0.0010, abs(spCell));
    float spIdx = floor(mod(aNorm * nSpokes + spokeRot, nSpokes));
    float fftSp = texture(u_fft, vec2(0.05 + 0.82 * abs(mod(spIdx, 6.0) - 2.5) / 2.5, 0.5)).r;
    float spLen = baseR * (1.28 + 0.34 * isPeak2) + pow(clamp(fftSp, 0.0, 1.0), 1.5) * (0.075 + 0.045 * isPeak2) + u_kick * 0.022;
    float spRad = smoothstep(baseR * 0.96, baseR * 1.06, r) * smoothstep(spLen, baseR * 1.12, r);
    outC += blackbodyRamp(0.68, accentLin, secLin) * spSharp * spRad * (0.68 + 0.48 * isDrop);
    outC += blackbodyRamp(0.96, accentLin, secLin) * spCore * spRad * (0.85 + 0.65 * isPeak2 + 0.35 * u_lead);

    // 5. Razor Horizontal Strobe Monolith Crosshair + Beat Shockwave
    float crossH = (0.0009 / (abs(p3.y) + 0.0017)) * smoothstep(0.46, 0.14, abs(p3.x)) * smoothstep(baseR * 0.85, baseR * 1.05, r);
    outC += blackbodyRamp(0.88, accentLin, secLin) * min(1.5, crossH) * (0.36 + 0.42 * u_kick);

    // Drop 2 Architectural Escalation: deep obsidian moat + razor-sharp single hero segmented iron collar (ZERO muddy overlapping triangles/wings!)
    if (isPeak2 > 0.05) {
        vec2 pCollar = p3 * rot(-u_time * 0.44 + u_bar_phase * 0.4);
        float dCollar = sdPolygon(pCollar, baseR * 1.46 + 0.010 * u_lead, 8.0);
        // Deep obsidian negative-space moat isolates blazing molten core cleanly from outer crimson ribs!
        float bulkheadMask = smoothstep(0.060, 0.010, abs(dCollar));
        outC *= mix(1.0, 0.24, bulkheadMask * 0.85 * isPeak2);
        float dashC = smoothstep(0.12, 0.20, abs(fract(aNorm * 8.0) - 0.5));
        float collarRim = (0.0012 / (abs(dCollar) + 0.0019)) * dashC;
        float collarCore = (0.00038 / (abs(dCollar) + 0.0009)) * dashC;
        outC += blackbodyRamp(0.72, accentLin, secLin) * min(1.15, collarRim) * (0.42 + 0.28 * u_lead) * isPeak2;
        outC += vec3(1.0, 0.94, 0.84) * min(1.00, collarCore) * (0.34 + 0.22 * u_kick) * isPeak2;
    }

    if (isDrop > 0.4) {
        float shockR = u_beat_phase * 0.54;
        float shock = (0.0011 / (abs(r - shockR) + 0.0028)) * (1.0 - u_beat_phase);
        outC += blackbodyRamp(0.62, accentLin, secLin) * shock * (0.26 + 0.32 * u_kick);
    }

    // Chrominance-preserving ACES highlight shoulder keeping Drop 2 razor-sharp molten crimson/gold & hot-white core (SHARPER than Drop 1!)
    float peakAtten = mix(1.22, 1.85, isPeak2);
    float coreAtten = mix(peakAtten, mix(0.56, 0.78, isPeak2), smoothstep(0.14, 0.30, r));
    outC = outC / (1.0 + outC * coreAtten);
    return outC * mix(1.0, 0.92, isPeak2) * mix(1.0, 1.26, isPortraitLocal * isDrop);
}

// DROP 2 UNIQUE ARCHITECTURE: 3D Receding Chamfered Diamond-Turbine Cathedral & Molten Wavefolder Core
// (Visually ESCALATES beyond Drop 1 with receding 3D perspective frames & volumetric diagonals — ZERO 2D flat box, ZERO detached vertical needles!)
vec3 renderDrop2SteelCathedral(vec2 p2, vec3 accentLin, vec3 secLin) {
    vec3 outC = vec3(0.0);
    float r = length(p2);

    // 1. 5 Receding 3D Perspective Chamfered Diamond-Frame Cathedral Arches (deep Z-motion & true architectural escalation!)
    for (int zi = 0; zi < 5; zi++) {
        float fz = float(zi);
        float zFrac = fract(fz * 0.20 - u_time * 0.34);
        float sc = mix(0.085, 0.46, zFrac * zFrac);
        float depthFade = smoothstep(0.04, 0.22, zFrac) * smoothstep(1.0, 0.56, zFrac);
        vec2 pArch = p2 * rot(0.785398 + (mod(fz, 2.0) < 0.5 ? 0.04 : -0.04) * sin(u_time * 0.6));
        // Beveled diamond-square industrial frame SDF (completely distinct from Drop 1's centered octagon tunnel!)
        float dSq = max(abs(pArch.x) - sc, abs(pArch.y) - sc);
        float dCh = (abs(pArch.x) + abs(pArch.y)) * 0.7071 - sc * 1.18;
        float dFrame = max(dSq, dCh);
        float rim = 0.00070 / (abs(dFrame) + 0.0014);
        float rimCore = 0.00022 / (abs(dFrame) + 0.00065);
        vec3 aCol = blackbodyRamp(0.42 + 0.44 * (1.0 - zFrac) + 0.12 * u_kick, accentLin, secLin);
        outC += aCol * min(1.25, rim) * depthFade * (0.58 + 0.36 * u_kick);
        outC += vec3(1.0, 0.90, 0.74) * min(0.95, rimCore) * depthFade * 0.36;
    }

    // 2. Crisp Volumetric Diagonal Cathedral Strobe Beams (tighter falloff eliminates hazy center washout!)
    float diag1 = abs(p2.x - p2.y) * 0.7071;
    float diag2 = abs(p2.x + p2.y) * 0.7071;
    float beamZone = smoothstep(0.09, 0.17, r) * smoothstep(0.56, 0.18, r);
    float dBeam = (0.00075 / (diag1 + 0.0018) + 0.00075 / (diag2 + 0.0018)) * beamZone;
    float volDiag = (exp(-diag1 * 42.0) + exp(-diag2 * 42.0)) * beamZone * 0.14;
    outC += blackbodyRamp(0.62, accentLin, secLin) * (min(1.15, dBeam) * 0.50 + volDiag) * (0.72 + 0.36 * u_kick);

    // 3. High-Contrast Crimson/Gold Molten Wavefolder Core inside Deep Obsidian Aperture!
    for (int ri = -1; ri <= 1; ri++) {
        float fi = float(ri);
        float yBase = fi * 0.062;
        float fftR = texture(u_fft, vec2(clamp(0.14 + abs(fi) * 0.28, 0.05, 0.92), 0.5)).r;
        float foldAmp = (0.014 + 0.026 * fftR + 0.018 * u_lead + 0.014 * u_kick) * (1.0 - 0.14 * abs(fi));
        float wfCurve = sin(2.75 * sin(p2.x * 20.0 + u_time * 6.2 + fi * 1.1)) * foldAmp;
        float xEnv = smoothstep(0.32, 0.04, abs(p2.x));
        float ribGlow = (0.00075 / (abs(p2.y - (yBase + wfCurve)) + 0.0011)) * xEnv;
        float ribCore = (0.00024 / (abs(p2.y - (yBase + wfCurve)) + 0.00055)) * xEnv;
        outC += blackbodyRamp(0.68 - 0.16 * abs(fi) + 0.16 * fftR, accentLin, secLin) * min(1.35, ribGlow) * (0.72 + 0.36 * u_lead);
        outC += vec3(1.0, 0.92, 0.80) * min(1.10, ribCore) * (0.58 + 0.34 * u_kick);
    }

    // 4. Razor Molten Horizon Laser Axis + Tight High-Contrast Electric Furnace Spark (ZERO milky beige fog!)
    float hAxis = (0.00075 / (abs(p2.y) + 0.0014)) * smoothstep(0.60, 0.04, abs(p2.x));
    float coreSpark = exp(-r * 26.0) * (0.20 + 0.18 * u_kick + 0.14 * u_lead);
    outC += blackbodyRamp(0.76, accentLin, secLin) * min(1.25, hAxis) * (0.52 + 0.34 * u_kick);
    outC += vec3(1.0, 0.82, 0.42) * coreSpark;

    // 5. Electric High-Voltage Arcs + Velocity-Stretched Radial Ember Streaks (makes Drop 2 visually EXCEED Drop 1!)
    float spAng2 = atan(p2.y, p2.x);
    vec2 pol2 = vec2(spAng2 * 5.0, log(max(0.001, r) + 0.08) * 5.6 - u_time * 1.75);
    vec2 spId2 = floor(pol2);
    vec2 spF2 = fract(pol2) - 0.5;
    float spRnd2 = hash21(spId2);
    float spOn2 = step(0.80, spRnd2);
    vec2 off2 = spF2 - vec2((spRnd2 - 0.5) * 0.32, (fract(spRnd2 * 17.3) - 0.5) * 0.28);
    float stDist2 = length(vec2(off2.x * 6.0, off2.y * 0.82));
    float stTail2 = smoothstep(0.46, 0.03, stDist2) * smoothstep(-0.42, 0.25, off2.y);
    float stHead2 = smoothstep(0.14, 0.01, length(vec2(off2.x * 7.4, (off2.y - 0.16) * 2.4)));
    float spZone2 = smoothstep(0.58, 0.16, r) * smoothstep(0.10, 0.18, r);
    outC += blackbodyRamp(0.54 + 0.44 * stHead2, accentLin, secLin) * spOn2 * (stTail2 * 0.72 + stHead2 * 1.05) * (0.55 + 0.65 * u_kick) * spZone2;

    // Tighter ACES shoulder preserves deep crimson/gold saturation & dark obsidian contrast (NEVER milky beige!)
    outC = outC / (1.0 + outC * 1.68);
    return outC;
}

// Razor-Thin Angular Industrial Prism & Anti-Aliased Radial Spectrum Ticks (NO chunky 2D yellow EQ blocks!)
vec3 renderAcidBuildLattice(vec2 p2, vec3 accentLin, vec3 secLin) {
    float isPortraitB = step(u_res.x, u_res.y);
    vec2 ps = p2 / mix(1.0, 0.78, isPortraitB);
    float r = length(ps);
    float ang = atan(ps.y, ps.x);
    float aNorm = mod(ang + TWO_PI, TWO_PI) / TWO_PI;
    vec3 outC = vec3(0.0);

    // 1. Nested counter-rotating angular industrial diamond prisms locked to 303 cutoff (scaled ~10% tighter -> ZERO top-right HUD clip!)
    vec2 pD1 = ps * rot(0.785398 + u_time * 0.22);
    vec2 pD2 = ps * rot(-0.785398 - u_time * 0.16);
    float dDia1 = sdPolygon(pD1, 0.130 + 0.020 * u_cutoff_norm, 4.0);
    float dDia2 = sdPolygon(pD2, 0.192 + 0.014 * u_cutoff_norm, 4.0);
    float dHexI = sdPolygon(ps * rot(u_time * 0.30), 0.078 + 0.012 * u_acid, 6.0);
    float rim1 = 0.0014 / (abs(dDia1) + 0.0028);
    float rim2 = 0.0012 / (abs(dDia2) + 0.0030);
    float rim3 = 0.0011 / (abs(dHexI) + 0.0024);
    outC += blackbodyRamp(0.84, accentLin, secLin) * min(1.5, rim1) * 0.78;
    outC += blackbodyRamp(0.58 + 0.24 * u_cutoff_norm, accentLin, secLin) * min(1.3, rim2) * 0.54;
    outC += blackbodyRamp(0.95, accentLin, secLin) * min(1.3, rim3) * (0.56 + 0.32 * u_acid);

    // 2. Perspective-foreshortened radial spectrum ticks receding inside the 3D corridor (breaks flat 2D overlay feel!)
    float nTicks = 48.0;
    vec2 pTick = ps * vec2(1.0, 1.0 + 0.14 * abs(ps.x));
    float rTick = length(pTick);
    float tCell = fract(aNorm * nTicks - u_time * 0.03) - 0.5;
    float tSharp = smoothstep(0.085, 0.015, abs(tCell));
    float tIdx = floor(mod(aNorm * nTicks, nTicks));
    float fftT = texture(u_fft, vec2(0.05 + 0.85 * abs(mod(tIdx, 12.0) - 5.5) / 5.5, 0.5)).r;
    float rIn = 0.198 + 0.010 * u_cutoff_norm;
    float rOut = rIn + 0.009 + fftT * (0.034 + 0.024 * u_cutoff_norm);
    float tRad = smoothstep(rIn - 0.004, rIn + 0.004, rTick) * smoothstep(rOut + 0.004, rOut - 0.004, rTick);
    float perspFade = 0.65 + 0.35 * smoothstep(0.35, 0.12, rTick);
    outC += blackbodyRamp(0.76 + 0.20 * fftT, accentLin, secLin) * tSharp * tRad * perspFade * 0.82;

    // 3. Razor 1px horizontal filter-sweep crosshair + expanding octagonal BPM radar pulse!
    float sweepLine = (0.0008 / (abs(ps.y) + 0.0012)) * smoothstep(0.50, 0.04, abs(ps.x));
    float scan1 = fract(u_beat_phase) * 0.36;
    float dSc1 = sdPolygon(ps * rot(0.3927), scan1, 8.0);
    float r1 = (0.0012 / (abs(dSc1) + 0.0016)) * (1.0 - fract(u_beat_phase));
    outC += blackbodyRamp(0.95, accentLin, secLin) * min(1.5, sweepLine) * 0.58;
    outC += blackbodyRamp(0.75, accentLin, secLin) * min(1.4, r1) * 0.58;
    return outC;
}

// Volumetric Crimson-to-White Industrial Fakeout Vortex (soft Gaussian beams + center forge scatter!)
vec3 renderFakeoutCutout(vec2 p2, vec3 accentLin, vec3 secLin) {
    float r = length(p2);
    float ang = atan(p2.y, p2.x);
    float aNorm = mod(ang + TWO_PI, TWO_PI) / TWO_PI;

    float centerFog = exp(-r * 6.5) * (0.55 + 0.35 * u_lead);
    float crossH = (0.0014 / (abs(p2.y) + 0.0022)) * smoothstep(0.50, 0.04, abs(p2.x));
    float crossV = (0.0014 / (abs(p2.x) + 0.0022)) * smoothstep(0.38, 0.04, abs(p2.y));
    vec2 pHex = p2 * rot(u_time * 0.85);
    float dBroken = sdPolygon(pHex, 0.148 + 0.020 * u_lead, 6.0);
    float dash = smoothstep(0.14, 0.24, abs(fract(aNorm * 6.0) - 0.5));
    float hexWire = (0.0020 / (abs(dBroken) + 0.0022)) * dash;

    // Volumetric crimson-to-white laser beams with soft Gaussian radial falloff!
    float shardA = abs(fract(aNorm * 12.0 - u_time * 0.12) - 0.5);
    float beamSoft = exp(-shardA * 48.0) * smoothstep(0.11, 0.18, r) * exp(-max(0.0, r - 0.18) * 5.0);
    float beamCore = exp(-shardA * 180.0) * smoothstep(0.13, 0.19, r) * exp(-max(0.0, r - 0.19) * 6.5);
    float strobe = 0.65 + 0.35 * smoothstep(0.1, 0.9, u_lead);

    vec3 outC = blackbodyRamp(0.52, accentLin, secLin) * centerFog;
    outC += blackbodyRamp(0.84, accentLin, secLin) * min(1.8, crossH + crossV) * 0.55 * strobe;
    outC += blackbodyRamp(0.62, accentLin, secLin) * min(2.0, hexWire) * 0.95;
    outC += blackbodyRamp(0.58, accentLin, secLin) * beamSoft * (0.75 + 0.65 * u_lead);
    outC += blackbodyRamp(0.95, accentLin, secLin) * beamCore * (0.85 + 0.85 * u_lead);
    return outC;
}

void main() {
    float isPortrait = step(u_res.x, u_res.y);
    vec2 uv = (gl_FragCoord.xy - 0.5 * u_res) / min(u_res.x, u_res.y);

    // Explicit section guard ensures ACID_BUILD (u_section==1 in landscape) NEVER triggers Drop 1 crimson reactor!
    float isDrop = smoothstep(0.95, 1.0, u_energy) * ((isPortrait < 0.5 && u_section == 1) ? 0.0 : 1.0);
    // Allow Drop 2 / Short Drop distinct anvil-flash monolith in BOTH 16:9 and 9:16!
    float isPeak2 = clamp(u_is_drop2, 0.0, 1.0) * isDrop;
    float isFakeout = clamp(u_is_fakeout, 0.0, 1.0) * (1.0 - isPortrait);
    // Explicit section-driven breakdown coupling (ZERO fragile u_energy threshold bugs!)
    float isBreak = clamp(u_is_break, 0.0, 1.0) * (1.0 - isPortrait);
    float isBuild = (1.0 - isDrop) * (1.0 - isBreak) * (isPortrait > 0.5 ? float(u_section == 2) : float(u_section == 1));
    float isInit = (1.0 - isDrop) * float(u_section == 0);
    float isOutro = (1.0 - isPortrait) * float(u_section >= 5);

    vec3 accentLin = pow(max(u_accent, vec3(0.02)), vec3(2.2));
    vec3 secLin = pow(max(u_secondary, vec3(0.02)), vec3(2.2));
    // Short 3-Stage Thermal Escalation: Cold Electric Cyan (Hook L1-L2) -> Hot Amber/Orange (Build L3) -> Molten Crimson/Gold (Drop L4)!
    float isPortraitPreDrop = isPortrait * (1.0 - isDrop);
    float isPortraitHook = isPortraitPreDrop * (1.0 - isBuild);
    vec3 coldCyanAcc = vec3(0.04, 0.56, 0.96);
    vec3 coldCyanSec = vec3(0.26, 0.84, 1.00);
    vec3 hotAmbAcc = vec3(1.00, 0.44, 0.05);
    vec3 hotAmbSec = vec3(1.00, 0.78, 0.24);
    if (isPortraitHook > 0.5) {
        accentLin = mix(accentLin, coldCyanAcc, 0.94);
        secLin = mix(secLin, coldCyanSec, 0.94);
    } else if (isPortraitPreDrop > 0.5 && isBuild > 0.5) {
        accentLin = mix(accentLin, hotAmbAcc, 0.94);
        secLin = mix(secLin, hotAmbSec, 0.94);
    }
    vec3 obsidian = vec3(0.0025, 0.0032, 0.0052);
    // Cool brutalist charcoal-slate concrete (eliminates muddy warm brown wash in Build & Outro!)
    vec3 concrete = vec3(0.088, 0.108, 0.145);
    vec3 coldSteel = vec3(0.05, 0.42, 0.68);
    vec3 hotCore = mix(vec3(1.0, 0.88, 0.72), vec3(0.84, 0.97, 1.0), isPortraitHook);

    float camRoll = 0.0;
    float camY = -0.20;
    float fov = 1.20;
    if (isInit > 0.5) {
        camY = mix(-0.56, -0.26, isPortrait); camRoll = 0.0; fov = mix(1.30, 1.24 - u_kick * 0.06, isPortrait);
    } else if (isBuild > 0.5) {
        camY = -0.18 + 0.10 * sin(u_time * 0.55); camRoll = 0.07 * sin(u_time * 0.4); fov = mix(1.18, 1.24, isPortrait) - 0.06 * u_section_progress;
    } else if (isBreak > 0.5) {
        // Elevated side-elevation brutalist colonnade camera (breaks centered-tunnel monotony!)
        camY = 0.28 + 0.12 * sin(u_time * 0.30); camRoll = 0.0; fov = 1.18;
    } else if (isOutro > 0.5) {
        camY = 0.04; camRoll = 0.04; fov = 1.32;  // level vanishing camera eliminates dark floor dome silhouette!
    } else if (isFakeout > 0.5) {
        camY = 0.22; camRoll = -0.10; fov = 1.30;
    } else if (isPeak2 > 0.5) {
        // Monumental low-angle sweeping perspective with aggressive Dutch-angle roll & FOV kick inside Drop 2 Cathedral!
        camY = mix(-0.62, 0.04, isPortrait); camRoll = 0.13 * sin(u_time * 0.72 + 0.8) * (1.0 - isPortrait); fov = mix(1.16, 0.90, isPortrait) - u_kick * 0.09;
    } else {
        camY = -0.04; camRoll = 0.05 * sin(u_time * 0.90) * (1.0 - isPortrait); fov = mix(1.06, 0.92, isPortrait) - u_kick * 0.08;
    }

    // Optical center: landscape cleanly framed between bottom-left HUD & top-right telemetry;
    // portrait strictly coaxial with HUD center x=486px (-0.050); raised to -0.055 on Drop so upper vertex clears code card & lower clears y=1230 CTA!
    vec2 baseCenter = mix(vec2(0.22, 0.075), vec2(-0.050, mix(-0.175 - 0.015 * isBuild, -0.055, isDrop)), isPortrait) + u_center_offset;
    vec2 p2 = uv - baseCenter;
    vec2 pCam = p2 * rot(camRoll);

    float twist = (isInit > 0.5 || isOutro > 0.5 || isBreak > 0.5 || isPeak2 > 0.5) ? 0.0 : (0.012 + 0.014 * isDrop);
    // Keep portrait camera X strictly locked to 0.0 so portal centers at exact x=486px under HUD!
    vec3 ro = vec3(isPortrait > 0.5 ? 0.0 : (sin(u_time * 0.30) * 0.14), camY, u_cam_z);
    vec3 rd = normalize(vec3(pCam, fov));

    float showCore3D = step(0.5, isDrop) * (1.0 - isFakeout);
    float t = 0.0;
    float hit = 0.0;
    float glowAccum = 0.0;
    // Conservative 0.50 step multiplier + 120 max steps + physical step-weighted volumetric integration (ZERO far-wall grey box or jagged edges!)
    for (int i = 0; i < 120; i++) {
        vec3 p = ro + rd * t;
        float d = mapWarehouse(p, u_kick, u_bass, twist, isPeak2, u_cam_z, showCore3D, isBreak);
        if (d < 0.0030) {
            hit = 1.0;
            break;
        }
        float stepLen = max(0.012, d * mix(0.50, 0.38, isPeak2 * (1.0 - isPortrait)));
        float zLight = abs(mod(p.z, 4.8) - 2.4);
        float fixture = exp(-zLight * 3.8) * exp(-abs(p.y - 1.12) * 4.8) * exp(-abs(p.x) * 1.35);
        float zFadeVol = exp(-t * t * 0.0090) * smoothstep(19.5, 4.5, t);
        glowAccum += fixture * stepLen * zFadeVol * (0.042 + 0.024 * u_cutoff_norm) / (1.0 + t * 0.16);
        t += stepLen;
        if (t > 26.0) break;
    }

    vec3 col = obsidian;

    if (hit > 0.5) {
        vec3 p = ro + rd * t;
        vec3 n = calcNormal(p, u_kick, u_bass, twist, isPeak2, u_cam_z, showCore3D, isBreak);
        float ao = calcAO(p, n, u_kick, u_bass, twist, isPeak2, u_cam_z, showCore3D, isBreak);
        // Smoothly lift AO beyond 9m so distant wall joints NEVER silhouette as jagged black streaks!
        ao = mix(ao, 1.0, smoothstep(9.0, 16.0, t));

        float cellBase = floor((p.z - 2.4) / 4.8) * 4.8 + 2.4;
        vec3 lPos0 = vec3(0.0, 1.05, cellBase);
        vec3 lPos1 = vec3(0.0, 1.05, cellBase + 4.8);
        vec3 lDir0 = normalize(lPos0 - p);
        vec3 lDir1 = normalize(lPos1 - p);
        float att0 = 1.0 / (1.0 + 0.22 * dot(lPos0 - p, lPos0 - p));
        float att1 = 1.0 / (1.0 + 0.22 * dot(lPos1 - p, lPos1 - p));

        float isFloor = smoothstep(0.65, 0.95, n.y);
        float isCeiling = smoothstep(0.65, 0.95, -n.y);
        // True isotropic high-frequency triplanar concrete/steel micro-bump (suppressed on Drop 2 steel walls to eliminate curved Moire banding!)
        vec3 tw = pow(abs(n), vec3(4.0));
        tw /= max(0.001, tw.x + tw.y + tw.z);
        float d2AntiMoire = mix(1.0, 0.22 * smoothstep(7.5, 2.2, t), isPeak2 * (1.0 - isPortrait));
        float detailFade = exp(-t * 0.10) * smoothstep(16.0, 1.8, t) * (1.0 - 0.85 * isFloor) * (1.0 + 0.65 * isBreak) * d2AntiMoire;
        float bX = (vnoise(vec2(p.y * 28.0, p.z * 14.0)) - 0.5) + 0.55 * (vnoise(vec2(p.y * 74.0, p.z * 38.0)) - 0.5);
        float bY = (vnoise(vec2(p.x * 16.0, p.z * 8.0)) - 0.5) + 0.50 * (vnoise(vec2(p.x * 52.0, p.z * 26.0)) - 0.5);
        float bZ = (vnoise(p.xy * 28.0) - 0.5) + 0.55 * (vnoise(p.xy * 78.0) - 0.5);
        float rivet = smoothstep(0.068, 0.016, length(fract(vec2(p.z * 0.85, p.y * 2.4)) - 0.5)) * (1.0 - isFloor);
        float grooveY = smoothstep(0.038, 0.006, abs(fract(p.y * 1.25) - 0.5)) * (1.0 - isFloor);
        float grooveZ = smoothstep(0.038, 0.006, abs(fract(p.z * 0.84) - 0.5)) * (1.0 - isFloor);
        n = normalize(n + (vec3(bY - bZ, bZ - bX, bX - bY) * 0.14 + vec3(0.0, rivet * 0.18 - grooveY * 0.24, -grooveZ * 0.22)) * detailFade);

        float diff = max(0.0, dot(n, lDir0)) * att0 + max(0.0, dot(n, lDir1)) * att1;
        float spec = pow(max(0.0, dot(n, normalize(lDir0 - rd))), mix(54.0, 76.0, isFloor)) * att0
                   + pow(max(0.0, dot(n, normalize(lDir1 - rd))), mix(54.0, 76.0, isFloor)) * att1;

        // Crisp high-frequency brushed-iron & concrete micro-detail (removes blurry low-frequency wall grid artifact!)
        float gFine   = (vnoise(vec2(p.y * 44.0, p.z * 42.0)) * tw.x + vnoise(vec2(p.x * 28.0, p.z * 28.0)) * tw.y + vnoise(p.xy * 44.0) * tw.z) * detailFade;
        float gMicro  = (vnoise(vec2(p.y * 96.0, p.z * 92.0)) * tw.x + vnoise(vec2(p.x * 54.0, p.z * 54.0)) * tw.y + vnoise(p.xy * 96.0) * tw.z) * detailFade;
        float weldZ = smoothstep(0.010, 0.026, abs(fract(p.z * 0.84) - 0.5));
        float weldY = smoothstep(0.010, 0.024, abs(fract(p.y * 1.25) - 0.5));
        float bevelEdge = (1.0 - weldZ) + (1.0 - weldY);
        float panelLines = mix(weldZ * weldY, 0.84 + 0.16 * weldZ, isFloor);
        vec3 matAlbedo = concrete * (0.22 + 0.38 * gFine + 0.44 * gMicro + 0.32 * rivet) * (0.26 + 0.74 * panelLines);
        float specAmt = mix((0.60 + 0.34 * isPeak2) * (0.72 + 0.48 * gFine + 0.45 * bevelEdge), 0.92, isFloor);

        float strobe = 0.55 + 0.45 * smoothstep(0.25, 0.92, u_kick) + 0.10 * cos(u_bar_phase * TWO_PI);
        vec3 warmCol = mix(secLin, accentLin, 0.35 + 0.50 * isDrop);
        if (isOutro > 0.5) warmCol = mix(coldSteel * 0.72, accentLin * 0.25, 0.22);  // crisp obsidian-steel Outro (ZERO muddy brown fog!)
        // High-contrast molten crimson + electric tungsten-white Drop 2 (eliminates hazy yellow-brown wash!)
        if (isPeak2 > 0.5) warmCol = mix(accentLin * 1.18, vec3(1.0, 0.72, 0.32), 0.16 + 0.12 * sin(p.z * 0.6 + u_time * 3.2));
        vec3 lightCol = mix(warmCol, coldSteel * 1.15, isBreak);
        if (isFakeout > 0.5) lightCol = mix(coldSteel * 0.35, accentLin * 0.50, u_lead);
        // Cool slate-blue shadow contrast against molten warm highlights!
        vec3 wallDiffCol = mix(vec3(dot(lightCol, vec3(0.299, 0.587, 0.114))), lightCol, isBreak > 0.5 ? 0.90 : 0.64);
        vec3 slateAmbient = vec3(0.032, 0.052, 0.095);

        float fftWall = texture(u_fft, vec2(clamp(abs(p.y) * 0.55, 0.04, 0.92), 0.5)).r;
        // Distance-antialiased wall strip prevents vertical stair-step aliasing on near side walls (long_01)!
        float zStripD = abs(mod(p.z, 2.4) - 1.2);
        float wallStrip = exp(-zStripD * mix(16.0, 24.0, smoothstep(2.0, 7.0, t))) * smoothstep(0.65, 1.85, t) * (0.28 + 0.72 * fftWall);
        vec3 stripCol = mix(mix(secLin, accentLin, isDrop), coldSteel, isBreak);
        if (isOutro > 0.5) stripCol = mix(coldSteel * 0.65, accentLin, 0.48);

        // Deep obsidian black-level anchoring + cool slate shadow fill + +32% Layer-1 portrait rim-light punch!
        float fakeDim = mix(1.0, 0.44, isFakeout);
        float initPortBoost = 1.0 + 0.34 * isPortrait * isInit;
        float coreDist3D = length(p - vec3(0.0, 0.04, u_cam_z + 5.6));
        float coreSpill = (0.38 / (1.0 + 0.25 * coreDist3D * coreDist3D)) * (0.55 + 0.65 * isDrop + 0.40 * isPeak2 + 0.58 * isInit + 0.35 * isBuild) * (1.0 - 0.55 * isFakeout);
        float ceilLift = isPortrait * isCeiling * 0.20 * (0.55 + 0.45 * wallStrip);
        // Keep Drop 2 mid-wall albedo crisp & dark (-20% vs v44 -> deep negative space behind molten octagon!) while preserving Breakdown 3D visibility!
        float drop2RimBoost = 1.0 + 0.14 * isPeak2 + 0.85 * isBreak;
        vec3 lit = matAlbedo * mix(1.0, 0.80, isPeak2) * ao * (slateAmbient + vec3(ceilLift) + diff * wallDiffCol * 1.55 * strobe * initPortBoost * drop2RimBoost + coreSpill * lightCol * (0.80 + 1.25 * isFloor)) * fakeDim;
        lit += lightCol * spec * specAmt * (1.55 + 0.65 * isFloor) * strobe * initPortBoost * drop2RimBoost * fakeDim;
        // Analytical fwidth()-antialiased 3D perspective floor grid + architectural side monolith rim strips in Breakdown!
        if (isBreak > 0.5) {
            vec2 gCoord = p.xz * 0.5;
            vec2 gDeriv = max(fwidth(gCoord), vec2(0.0045));
            vec2 gDist = abs(fract(gCoord - 0.5) - 0.5) / gDeriv;
            float gLine = 1.0 - min(min(gDist.x, gDist.y), 1.0);
            float bFloorGrid = gLine * isFloor * exp(-t * 0.12) * smoothstep(1.2, 3.2, t);
            float bPillarRim = smoothstep(0.08, 0.015, abs(fract(p.z * 0.1785 + 0.5) - 0.5)) * (1.0 - isFloor) * exp(-t * 0.09);
            float bWallFrame = smoothstep(0.05, 0.008, abs(fract(p.y * 0.65) - 0.5)) * (1.0 - isFloor) * smoothstep(18.0, 2.5, t) * 0.22;
            lit += mix(coldSteel, vec3(0.55, 0.92, 1.0), 0.45) * (bFloorGrid * 0.44 + bPillarRim * 0.52 + bWallFrame);
        }
        // Cool brutalist iron concrete wall desaturation in Drops so crimson/gold laser ribs pop off cold steel instead of warm brown midtones!
        float litLum = dot(lit, vec3(0.299, 0.587, 0.114));
        lit = mix(lit, vec3(litLum) * vec3(0.84, 0.90, 1.02), 0.40 * isDrop);
        // Hot-white inner neon core on crimson tunnel ribs (makes Drop 1 & Drop 2 ribs razor-sharp molten steel!)
        float wallStripCore = exp(-abs(mod(p.z, 2.4) - 1.2) * 85.0) * (0.35 + 0.65 * fftWall);
        lit += stripCol * wallStrip * (0.32 + 0.52 * isDrop + 0.28 * isPortrait * isInit + 0.14 * isPortrait * isCeiling) * (1.0 - 0.18 * isOutro) * mix(1.0, 0.48, isFakeout);
        lit += vec3(1.0, 0.88, 0.78) * wallStripCore * (0.36 * isDrop + 0.24 * isPeak2) * (1.0 - isOutro) * mix(1.0, 0.35, isFakeout);

        float fogDensity = 0.145 + 0.03 * isBreak + 0.03 * isOutro - 0.015 * u_cutoff_norm + 0.05 * isFakeout;
        // Quadratic + exponential obsidian abyss fog smoothly fades ALL walls to #04060A well before MAX_DIST (ZERO flat far-plane cutoff!)
        float fog = exp(-t * max(0.085, fogDensity * 0.75) - t * t * 0.0082) * smoothstep(22.0, 9.5, t);
        col = mix(obsidian, lit, fog);
    }

    vec3 shaftCol = mix(mix(secLin, accentLin, 0.35 + 0.45 * isDrop), coldSteel * 0.75, isBreak);
    col += shaftCol * clamp(glowAccum, 0.0, 0.38) * (0.40 + 0.44 * u_kick * isDrop + 0.20 * isPeak2) * (1.0 - 0.42 * isOutro) * mix(1.0, 0.16, isFakeout);

    float haze = fbm(p2 * 2.2 + vec2(u_time * 0.08, -u_time * 0.05));
    col += mix(secLin * 0.022, coldSteel * 0.072, isBreak) * haze * (0.22 + 0.34 * isBreak) * mix(1.0, 0.35, isFakeout);

    // Stronger depth-occlusion factor: attenuates screen-space waveforms cleanly where foreground 3D tunnel walls sit!
    float effT = (hit > 0.5) ? t : 26.0;
    float sigilVis = smoothstep(3.8, 7.2, effT);

    // 6 COMPLETELY DISTINCT SECTION ARCHITECTURES (depth-integrated inside the 3D warehouse corridor!)
    if (isFakeout > 0.5) {
        col += renderFakeoutCutout(p2, accentLin, secLin) * sigilVis;
    } else if (isBreak > 0.5) {
        // TRUE 3D VOLUMETRIC COLD-CYAN ARCHITECTURAL SHAFT: receding 3D depth-Z filter-wave rings + volumetric cyan mist inside monolith colonnade!
        float brVertFade = smoothstep(0.46, 0.22, abs(p2.y));
        vec3 brSigil = vec3(0.0);
        // 5 receding 3D perspective filter-resonance arches/rings mapped along depth Z (depth-integrated into the colonnade!)
        for (int zi = 0; zi < 5; zi++) {
            float fz = float(zi);
            float zFrac = fract(fz * 0.20 - u_time * 0.18);
            float rRing = mix(0.055, 0.40, zFrac * zFrac);
            float wMod = sin(atan(p2.y, p2.x) * 4.0 + u_time * 1.8 + fz * 1.2) * (0.008 + 0.014 * u_cutoff_norm) * zFrac;
            float dArch = abs(sdPolygon(p2 * vec2(1.0, 1.18), rRing + wMod, 6.0));
            float archRim = (0.00095 / (dArch + 0.0018)) * smoothstep(0.04, 0.25, zFrac) * smoothstep(1.0, 0.55, zFrac);
            brSigil += mix(coldSteel, vec3(0.76, 0.97, 1.0), 0.35 + 0.45 * (1.0 - zFrac)) * min(1.3, archRim) * 0.48;
        }
        // Suspended 3D glowing cyan filter-cutoff horizon ribbon inside the architectural vault (replaces flat 2D bell-curve chart!)
        float fftLow = texture(u_fft, vec2(0.14, 0.5)).r;
        float fcX = -0.22 + 0.44 * u_cutoff_norm;
        float resPk = exp(-pow((p2.x - fcX) * 12.0, 2.0)) * (0.09 + 0.08 * u_acid);
        float ribbonY = sin(p2.x * 16.0 + u_time * 2.2) * (0.024 + 0.028 * fftLow) + resPk;
        float ribbonLine = (0.0016 / (abs(p2.y - ribbonY) + 0.0018)) * smoothstep(0.56, 0.06, abs(p2.x));
        float ribbonCore = (0.00048 / (abs(p2.y - ribbonY) + 0.0009)) * smoothstep(0.52, 0.06, abs(p2.x));
        float fbmSmoke = fbm(p2 * 5.2 + vec2(u_time * 0.10, -u_time * 0.16)) * 0.65 + fbm(p2 * 13.0 - vec2(u_time * 0.18, u_time * 0.12)) * 0.35;
        float volShaft = exp(-length(p2 * vec2(1.4, 2.2)) * 3.8) * (0.35 + 0.45 * fbmSmoke);
        // Volumetric vertical cold-cyan cathedral light shafts cutting down between concrete colonnade obelisks!
        float colShaftL = exp(-pow((p2.x + 0.26) * 11.0, 2.0)) * (0.45 + 0.55 * fbmSmoke) * smoothstep(0.48, -0.35, p2.y);
        float colShaftR = exp(-pow((p2.x - 0.26) * 11.0, 2.0)) * (0.45 + 0.55 * fbmSmoke) * smoothstep(0.48, -0.35, p2.y);
        brSigil += mix(coldSteel, vec3(0.84, 0.99, 1.0), 0.58) * min(1.5, ribbonLine) * 0.85
                 + vec3(0.92, 0.99, 1.0) * min(1.4, ribbonCore) * 0.65
                 + coldSteel * (volShaft * 0.45 + (colShaftL + colShaftR) * 0.38);
        col += brSigil * brVertFade * (0.52 + 0.48 * smoothstep(2.0, 7.5, effT));
    } else if (isInit > 0.5) {
        float fftH = texture(u_fft, vec2(clamp(abs(p2.x) * 1.45, 0.04, 0.92), 0.5)).r;
        float wave1 = sin(p2.x * 26.0 + u_time * 4.8) * (0.020 + 0.064 * fftH) + sin(p2.x * 58.0 - u_time * 9.0) * (0.008 * u_acid + 0.008 * u_kick);
        float wave2 = -sin(p2.x * 19.0 - u_time * 3.4) * (0.014 + 0.040 * fftH);
        float xFade = smoothstep(0.50, 0.06, abs(p2.x)) * (0.68 + 0.32 * exp(-length(p2) * 2.0));
        float line1 = (0.0022 / (abs(p2.y - wave1) + 0.0017)) * xFade;
        float line1Core = (0.00070 / (abs(p2.y - wave1) + 0.0009)) * xFade;
        float line2 = (0.0016 / (abs(p2.y - wave2) + 0.0017)) * xFade;
        float initBounce = exp(-abs(p2.y + 0.25 + wave1 * 0.22) * 14.0) * xFade * 0.26;
        float axisLine = (0.0010 / (abs(p2.y) + 0.0018)) * smoothstep(0.56, 0.06, abs(p2.x));
        vec2 pHex = p2 * rot(u_time * 0.22);
        float dHex = sdPolygon(pHex, 0.148 + 0.016 * u_kick, 6.0);
        float hexRim = 0.0018 / (abs(dHex) + 0.0018);
        float hexCore = 0.00055 / (abs(dHex) + 0.0009);
        // Portrait Layer-1 audio-reactive expanding bass shockwave ring boosts bottom-55% scroll-stop energy!
        float pShock = 0.0;
        if (isPortrait > 0.5) {
            float shR = 0.15 + u_beat_phase * 0.34;
            pShock = (0.0015 / (abs(length(p2) - shR) + 0.0028)) * (1.0 - u_beat_phase) * (0.45 + 0.55 * u_kick);
        }
        float initBoost = 1.0 + 0.85 * isPortrait;
        vec3 initSigil = mix(secLin, hotCore, 0.52) * min(1.9, line1) * (0.94 + 0.46 * u_kick)
                       + hotCore * min(1.6, line1Core) * (0.52 + 0.30 * u_kick)
                       + accentLin * min(1.4, line2) * 0.62
                       + secLin * initBounce
                       + secLin * min(1.1, axisLine) * 0.34
                       + mix(secLin, accentLin, 0.36) * min(1.6, hexRim) * (0.54 + 0.36 * u_kick)
                       + hotCore * min(1.4, hexCore) * 0.40
                       + mix(secLin, hotCore, 0.45) * min(1.2, pShock) * 0.55;
        col += initSigil * sigilVis * initBoost;
    } else if (isBuild > 0.5) {
        // Distinct 3D Wireframe Lattice + Rising Radar Rings for ACID_BUILD & Short BUILD (clean dark lower safe zone, ZERO stray horizontal lines!)
        col += renderAcidBuildLattice(p2, accentLin, secLin) * sigilVis;
        if (isPortrait > 0.5) {
            float lowY = smoothstep(-0.35, -0.82, uv.y);
            float floorGlow = exp(-abs(uv.x + 0.05) * 3.2) * lowY * (0.10 + 0.06 * u_cutoff_norm);
            col += mix(accentLin, secLin, 0.55) * floorGlow;
        }
    } else if (isOutro > 0.5) {
        // DISTINCT NON-HEXAGONAL OUTRO: Closing Industrial Blast-Shutter Louvers + Receding Perspective Runway (never echoes long_01!)
        float outFade = smoothstep(0.56, 0.05, abs(p2.x)) * smoothstep(0.36, 0.04, abs(p2.y));
        vec3 outSigil = vec3(0.0);
        for (int li = -3; li <= 3; li++) {
            float fl = float(li);
            float ly = fl * 0.048 * (1.0 - 0.35 * u_section_progress);
            float lW = 0.36 - abs(fl) * 0.042;
            float barG = (0.0010 / (abs(p2.y - ly) + 0.0018)) * smoothstep(lW + 0.04, lW * 0.35, abs(p2.x));
            outSigil += blackbodyRamp(0.74 - abs(fl) * 0.08, accentLin, secLin) * min(1.2, barG) * (0.42 + 0.22 * u_kick);
        }
        float vGateL = (0.0011 / (abs(p2.x + 0.32) + 0.0022)) * smoothstep(0.24, 0.04, abs(p2.y));
        float vGateR = (0.0011 / (abs(p2.x - 0.32) + 0.0022)) * smoothstep(0.24, 0.04, abs(p2.y));
        float outFloorBounce = exp(-abs(p2.y + 0.28) * 11.0) * smoothstep(0.45, 0.04, abs(p2.x)) * 0.28;
        outSigil += blackbodyRamp(0.58, accentLin, secLin) * (min(1.1, vGateL + vGateR) * 0.48 + outFloorBounce) * outFade;
        col += outSigil * sigilVis;
    } else if (isPeak2 > 0.5 && isPortrait < 0.5) {
        // Deep obsidian negative-space anchor inside Drop 2 diamond bay (crisp high-contrast dark core behind molten arcs!)
        float d2BayDark = smoothstep(0.36, 0.10, length(p2));
        col = mix(col * 0.78, vec3(0.002, 0.003, 0.006), d2BayDark * 0.90);
        col += renderDrop2SteelCathedral(p2, accentLin, secLin) * mix(0.75, 1.0, sigilVis);
        // Subtle radial sparks inside the 3D diamond turbine cathedral
        vec2 emUv = p2 * 7.5 + vec2(sin(u_time * 0.4), u_time * 0.55);
        vec2 emId = floor(emUv);
        vec2 emF = fract(emUv) - 0.5;
        float emRnd = hash21(emId);
        if (emRnd > 0.90) {
            float emD = length(emF);
            float emGlow = exp(-emD * 30.0) * smoothstep(0.55, 0.14, length(p2));
            col += blackbodyRamp(0.72 + 0.24 * fract(emRnd * 13.7), accentLin, secLin) * emGlow * (0.42 + 0.40 * u_kick);
        }
    } else {
        // Clean obsidian interior aperture mask BEFORE additive reactor rings (ZERO triangular raymarch clipping!)
        float coreScaleM = (1.0 + 0.07 * isDrop + 0.05 * isPeak2 + u_kick * (0.035 + 0.045 * isDrop)) * mix(1.0, 0.80, isPortrait);
        vec2 pMask = p2 * rot(camRoll * 0.55) * rot(u_time * (0.14 + 0.18 * isDrop + 0.10 * isPeak2));
        float dCoreMask = sdPolygon(pMask, 0.155 * coreScaleM, 8.0);
        float apertureBlock = smoothstep(0.008, -0.010, dCoreMask);
        col = mix(col, vec3(0.005, 0.007, 0.012), apertureBlock * 0.92);
        col += renderSculptedReactor(p2, camRoll, isDrop, isPeak2, accentLin, secLin) * mix(sigilVis, 1.0, apertureBlock);
        // Subtle 3D kick-reactive foreground warehouse dust/ember sparks occluded by tunnel geometry depth!
        vec2 sparkUv = p2 * 7.5 + vec2(sin(u_time * 0.35), u_time * 0.45);
        vec2 spId = floor(sparkUv);
        vec2 spLocal = fract(sparkUv) - 0.5;
        float spRnd = hash21(spId);
        if (spRnd > 0.90) {
            vec2 spOff = (vec2(hash21(spId + 3.1), hash21(spId + 7.7)) - 0.5) * 0.65;
            float spD = length(spLocal - spOff);
            float spGlow = exp(-spD * 32.0) * (0.35 + 0.65 * u_kick) * smoothstep(2.5, 6.5, effT);
            col += mix(secLin, hotCore, 0.55) * spGlow * 0.45;
        }
        // Portrait Drop silky smooth multi-harmonic oscilloscope + boosted peak drop detonation bloom!
        if (isPortrait > 0.5 && isDrop > 0.4) {
            float pyW = p2.y + 0.01;
            float fftD = texture(u_fft, vec2(clamp(abs(p2.x) * 1.35, 0.04, 0.92), 0.5)).r;
            float ampD = 0.024 + 0.052 * fftD + 0.028 * u_kick + 0.022 * u_lead;
            float rawW = sin(p2.x * 20.0 + u_time * 6.4) + 0.42 * sin(p2.x * 42.0 - u_time * 10.2) + 0.18 * sin(p2.x * 68.0 + u_time * 14.0);
            float dw1 = tanh(rawW * 0.95) * ampD;
            float dw2 = -sin(p2.x * 16.0 - u_time * 4.8) * (ampD * 0.58);
            float dxFade = smoothstep(0.48, 0.06, abs(p2.x));
            float dLine1 = (0.0020 / (abs(pyW - dw1) + 0.0015)) * dxFade;
            float dCore1 = (0.00065 / (abs(pyW - dw1) + 0.0008)) * dxFade;
            float dLine2 = (0.0012 / (abs(pyW - dw2) + 0.0018)) * dxFade;
            col += (accentLin * min(1.75, dLine1) * (0.98 + 0.50 * u_kick)
                  + hotCore * min(1.55, dCore1) * (0.78 + 0.36 * u_lead)
                  + blackbodyRamp(0.76, accentLin, secLin) * min(1.2, dLine2) * 0.54) * sigilVis;
        }
        // Velocity-stretched anisotropic industrial ember streaks (blackbody white-gold head -> orange -> crimson tail, NO circular polka-dots!)
        if (isDrop > 0.5) {
            float radLen = max(0.001, length(p2));
            vec2 radDir = p2 / radLen;
            vec2 tanDir = vec2(-radDir.y, radDir.x);
            float spAng = atan(p2.y, p2.x);
            vec2 polarCell = vec2(spAng * 4.5, log(radLen + 0.08) * 5.2 - u_time * 1.45);
            vec2 spId = floor(polarCell);
            vec2 spF = fract(polarCell) - 0.5;
            float spRnd = hash21(spId);
            float spOn = step(0.84, spRnd);
            vec2 off = spF - vec2((spRnd - 0.5) * 0.35, (fract(spRnd * 19.3) - 0.5) * 0.30);
            float streakDist = length(vec2(off.x * 5.8, off.y * 0.85));
            float streakTail = smoothstep(0.46, 0.03, streakDist) * smoothstep(-0.42, 0.25, off.y);
            float streakHead = smoothstep(0.14, 0.01, length(vec2(off.x * 7.2, (off.y - 0.16) * 2.4)));
            float spZone = smoothstep(0.56, 0.15, radLen) * smoothstep(0.09, 0.17, radLen);
            vec3 emberCol = blackbodyRamp(0.48 + 0.48 * streakHead, accentLin, secLin);
            col += emberCol * spOn * (streakTail * 0.65 + streakHead * 0.95) * (0.45 + 0.65 * u_kick) * spZone * sigilVis;
        }
    }

    // Stronger obsidian edge vignette + portrait full-bleed bottom vignette (preserves 3D floor perspective through y=1920!)
    float radVign = smoothstep(1.48, 0.30, length(uv * vec2(isPortrait > 0.5 ? 0.96 : 0.84, isPortrait > 0.5 ? 0.68 : 1.0)));
    col = mix(obsidian, col, radVign);
    if (isPortrait > 0.5) {
        float pyNorm = gl_FragCoord.y / max(1.0, u_res.y);
        // Keep floor grid & reflection crisp into bottom 25% of short_01_hook (eliminates empty dark haze!)
        float botSafe = mix(mix(0.46, 0.62, isInit), 1.0, smoothstep(0.0, 0.18, pyNorm));
        // Smooth top-down dark vignette across Hook, Build & Drop so bright ceiling beams NEVER distract behind top HUD pills!
        float topSafe = mix(1.0, 0.14, smoothstep(0.80, 0.96, pyNorm) * max(isInit, max(isBuild, isDrop)));
        col = mix(obsidian, col, botSafe * topSafe);
    }

    fragColor = vec4(max(vec3(0.0), col), 1.0);
}
