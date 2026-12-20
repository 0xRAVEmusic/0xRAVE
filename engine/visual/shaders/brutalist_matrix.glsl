#version 330
// 0xRAVE v6.0 Broadcast Linear-HDR 3D Brutalist Hydraulic Piston Canyon & 32-Band FFT Monolith Cathedral
// 100% FREE OF CUBE / TORUS / OCTAHEDRON CLICHES (ZERO architectural overlap with 0x001 raymarch_warehouse!):
//   - Rig 1 (INIT / BUILD / OUTRO): Open-Sky Brutalist Rift Canyon with glowing laser floor fissure,
//     stepped beveled titanium-concrete monolith walls & kick-reactive acid-volt pulses from t=0.0s!
//   - Rig 2A (DROP 1): Heavy Opposing Hydraulic Steel Piston Press Chamber slamming horizontally on kick,
//     dual-tone acid-volt + electric-cyan rim lights & radial Z-velocity tunnel sparks!
//   - Rig 2B (DROP 2 / THUMBNAILS): 32-Band Audio-Reactive 3D Frequency Monolith Cathedral where towering
//     anodized steel columns physically rise/fall from live u_fft + dual-tone neon light blades!
//   - Rig 3 (BREAKDOWN): Towering Vertical Monolithic Chasm with sweeping suspended vertical laser harp curtains!
// Includes spatiotemporal raymarch jitter eliminating left-wall moire/step-banding completely!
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

float sdBox(vec3 p, vec3 b) {
    vec3 q = abs(p) - b;
    return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0);
}

// 4 COMPLETELY DISTINCT CUBE-FREE ARCHITECTURAL SDF RIGS:
float mapWorld(
    vec3 p,
    float kickAmt,
    float bassAmt,
    float leadAmt,
    float isDrop,
    float isPeak2,
    float isBreak,
    float isBuild,
    float isThumb
) {
    // RIG 3: BREAKDOWN VERTICAL MONOLITHIC LIGHT-CURTAIN CHASM (rich stepped basalt ribs + acoustic alcoves!)
    if (isBreak > 0.5) {
        vec3 ps = vec3(p.x, p.y, p.z - u_cam_z);
        float wallX = 4.10 - abs(ps.x);
        float yRep = mod(p.y - u_time * 0.55 + 1.4, 2.8) - 1.4;
        float zRep = mod(ps.z + 1.8, 3.6) - 1.8;
        // Massive recessed brutalist structural fins + tiered vertical basalt alcoves
        float wallFin = sdBox(vec3(abs(ps.x) - 3.15, yRep, zRep), vec3(0.95, 0.22, 0.38)) - 0.04;
        float pil = sdBox(vec3(abs(ps.x) - 2.65, p.y * 0.0, zRep), vec3(0.28, 8.0, 0.30)) - 0.04;
        float tierBay = sdBox(vec3(abs(ps.x) - 3.55, yRep + 0.70, zRep), vec3(0.55, 0.14, 0.85)) - 0.03;
        float floorSlab = p.y + 3.20;
        float backSlab = 11.8 - ps.z;
        return min(min(min(wallX, backSlab), floorSlab), min(min(wallFin, pil), tierBay));
    }

    // RIG 2B: DROP 2 / THUMBNAIL B — 32-BAND AUDIO-REACTIVE 3D FREQUENCY MONOLITH CATHEDRAL (Drop 1 Thumb A renders Rig 2A Pistons!)
    if (isDrop > 0.5 && isPeak2 > 0.45) {
        float bayZ = 2.60;
        float zRep = mod(p.z + bayZ * 0.5, bayZ) - bayZ * 0.5;
        float zCell = floor((p.z + bayZ * 0.5) / bayZ);
        float floorY = p.y + 1.85;
        float ceilY = 4.45 - p.y;

        // Exact Lipschitz-1 pillar heights indexed strictly by zCell (ZERO p.x FFT discontinuity -> ZERO serrated pillar banding!)
        float binU = clamp(fract(abs(zCell) * 0.13), 0.04, 0.92);
        float fftVal = texture(u_fft, vec2(binU, 0.5)).r;
        float colH = 0.85 + 1.55 * fftVal + 0.32 * kickAmt + 0.24 * leadAmt;

        // Inner & outer staggered monolith colonnade (clear central sightline -> epic depth!)
        float innerCol = sdBox(vec3(abs(p.x) - 2.05, p.y + 1.85 - colH * 0.5, zRep), vec3(0.36, colH, 0.46)) - 0.045;
        float outerCol = sdBox(vec3(abs(p.x) - 3.55, p.y - 0.10, zRep), vec3(0.62, 2.80, 0.72)) - 0.05;
        // Raised smooth-abs cathedral arch ribs (eliminates top-center ceiling-clipping void in 9:16 portrait Short Climax!)
        float sabsX = sqrt(p.x * p.x + 0.08);
        vec3 pRib = vec3(sabsX - 1.65, p.y - 2.68, zRep);
        pRib.xy *= rot(-0.46);
        float archRib = sdBox(pRib, vec3(1.95, 0.20, 0.28)) - 0.080;
        // Central elevated floor shock-rail spine splitting the hall
        float centerSpine = sdBox(vec3(p.x, p.y + 1.72, zRep), vec3(0.24 + 0.06 * bassAmt, 0.16, 1.25)) - 0.03;
        // Open soaring cathedral apex (removed solid black overhead skyBeam so Drop 2 long_06 stays cavernous & unobstructed!)
        return min(min(floorY, ceilY), min(min(innerCol, outerCol), min(archRib, centerSpine)));
    }

    // RIG 2A: DROP 1 — HEAVY OPPOSING HYDRAULIC STEEL PISTON PRESS CHAMBER!
    if (isDrop > 0.5) {
        float bayZ = 3.10;
        float zRep = mod(p.z + bayZ * 0.5, bayZ) - bayZ * 0.5;
        float zCell = floor((p.z + bayZ * 0.5) / bayZ);
        float floorY = p.y + 1.78;
        float ceilY = 2.65 - p.y;

        // Alternating horizontal hydraulic pistons slamming inward on every kick beat!
        float sideSign = (mod(zCell, 2.0) < 0.5) ? 1.0 : -1.0;
        float stroke = 0.42 * kickAmt + 0.22 * sin(zCell * 1.4 + u_time * 3.2);
        float pistX = 2.45 - stroke;
        float pistonHead = sdBox(vec3(abs(p.x) - pistX, p.y - 0.15 * sideSign, zRep), vec3(0.52, 0.58, 0.48)) - 0.05;
        float pistonShaft = sdBox(vec3(abs(p.x) - (pistX + 1.35), p.y - 0.15 * sideSign, zRep), vec3(1.10, 0.24, 0.24)) - 0.03;
        // Heavy structural side bulkhead walls + floor hydraulic trenches
        float wallX = 3.85 - abs(p.x);
        float floorRib = sdBox(vec3(abs(p.x) - 1.45, p.y + 1.60, zRep), vec3(0.32, 0.22, 1.35)) - 0.03;
        // Overhead steel gantry cross-beams
        float gantry = sdBox(vec3(p.x, p.y - 2.18, zRep), vec3(3.80, 0.18, 0.26)) - 0.03;

        return min(min(min(floorY, ceilY), wallX), min(min(pistonHead, pistonShaft), min(floorRib, gantry)));
    }

    // RIG 1B: PRE_DROP_BUILD_2 — ROTATING INDUSTRIAL RIB ARCHES & CONVERGING REACTOR CANYON (distinct from Build 1!)
    if (isBuild > 0.5 && u_section == 4) {
        float bayZ = 3.20;
        float zRep = mod(p.z + bayZ * 0.5, bayZ) - bayZ * 0.5;
        float zCell = floor((p.z + bayZ * 0.5) / bayZ);
        float deckL = sdBox(vec3(abs(p.x) - 2.15, p.y + 1.65, zRep), vec3(1.55, 0.22, 1.55)) - 0.04;
        // Rotating octagonal steel turbine rings framing the Build 2 descent!
        vec3 pR = vec3(p.x, p.y - 0.10, zRep);
        pR.xy *= rot(zCell * 0.32 + u_time * 0.55);
        vec2 qR = abs(pR.xy);
        float ringHex = abs(max(qR.x * 0.866 + qR.y * 0.5, qR.y) - (2.45 - 0.25 * u_section_progress)) - 0.14;
        float ribFrame = max(ringHex, abs(zRep) - 0.22) - 0.03;
        float sideButtress = sdBox(vec3(abs(p.x) - 3.65, p.y - 0.15, zRep), vec3(0.75, 2.55, 0.90)) - 0.05;
        return min(min(deckL, ribFrame), sideButtress);
    }

    // RIG 1: INIT / BUILD 1 / OUTRO — OPEN-SKY BRUTALIST HYDRAULIC RIFT CANYON + STEPPED MONOLITH DECKS!
    float bayZ = 4.20;
    float zRep = mod(p.z + bayZ * 0.5, bayZ) - bayZ * 0.5;
    float zCell = floor((p.z + bayZ * 0.5) / bayZ);
    // Split canyon deck with deep central glowing energy trench (abs(p.x) > 0.65)
    float deckL = sdBox(vec3(abs(p.x) - 2.25, p.y + 1.65, zRep), vec3(1.65, 0.22, 2.05)) - 0.04;
    // Stepped tiered brutalist monolith towers lining both sides of the open night sky
    float tierH = 0.48 + 0.85 * fract(sin(zCell * 19.7 + 3.1) * 437.5) + 0.25 * isBuild * u_section_progress;
    float sideMonolith = sdBox(vec3(abs(p.x) - 2.75, p.y + 1.45 - tierH * 0.5, zRep), vec3(0.82, tierH, 1.25)) - 0.05;
    float outerTower = sdBox(vec3(abs(p.x) - 4.45, p.y + 0.45, zRep), vec3(1.05, 2.65, 1.55)) - 0.06;
    // Cantilevered overhead diagonal orbital gantry spars (high open sky above!)
    vec3 pG = vec3(p.x, p.y - 2.35, zRep);
    pG.xy *= rot(0.24 * (mod(zCell, 2.0) < 0.5 ? 1.0 : -1.0));
    float skySpar = sdBox(pG, vec3(4.60, 0.11, 0.20)) - 0.03;
    return min(min(deckL, sideMonolith), min(outerTower, skySpar));
}

vec3 calcNormal(vec3 p, float kickAmt, float bassAmt, float leadAmt, float isDrop, float isPeak2, float isBreak, float isBuild, float isThumb, float distT) {
    float h = 0.0024 * (1.0 + distT * 0.03);
    const vec2 k = vec2(1.0, -1.0);
    return normalize(
        k.xyy * mapWorld(p + k.xyy * h, kickAmt, bassAmt, leadAmt, isDrop, isPeak2, isBreak, isBuild, isThumb) +
        k.yyx * mapWorld(p + k.yyx * h, kickAmt, bassAmt, leadAmt, isDrop, isPeak2, isBreak, isBuild, isThumb) +
        k.yxy * mapWorld(p + k.yxy * h, kickAmt, bassAmt, leadAmt, isDrop, isPeak2, isBreak, isBuild, isThumb) +
        k.xxx * mapWorld(p + k.xxx * h, kickAmt, bassAmt, leadAmt, isDrop, isPeak2, isBreak, isBuild, isThumb)
    );
}

float calcAO(vec3 p, vec3 n, float kickAmt, float bassAmt, float leadAmt, float isDrop, float isPeak2, float isBreak, float isBuild, float isThumb) {
    float occ = 0.0;
    float sca = 1.0;
    for (int i = 1; i <= 3; i++) {
        float h = 0.14 * float(i);
        float d = mapWorld(p + n * h, kickAmt, bassAmt, leadAmt, isDrop, isPeak2, isBreak, isBuild, isThumb);
        occ += (h - d) * sca;
        sca *= 0.62;
    }
    return clamp(1.0 - 1.65 * occ, 0.14, 1.0);
}

void main() {
    float isPortrait = step(u_res.x, u_res.y);
    float isThumb = step(0.05, abs(u_center_offset.x));
    vec2 uv = (gl_FragCoord.xy - 0.5 * u_res) / min(u_res.x, u_res.y);

    float isDrop = smoothstep(0.95, 1.0, u_energy) * ((isPortrait < 0.5 && (u_section == 1 || u_section == 4)) ? 0.0 : 1.0);
    float isPeak2 = clamp(u_is_drop2, 0.0, 1.0) * isDrop;
    float isFakeout = clamp(u_is_fakeout, 0.0, 1.0) * (1.0 - isPortrait);
    float isBreak = clamp(u_is_break, 0.0, 1.0) * (1.0 - isPortrait);
    float isBuild1 = (1.0 - isDrop) * (1.0 - isBreak) * (isPortrait > 0.5 ? float(u_section == 2) : float(u_section == 1));
    float isBuild2 = (1.0 - isDrop) * (1.0 - isBreak) * (1.0 - isPortrait) * float(u_section == 4);
    float isBuild = clamp(isBuild1 + isBuild2, 0.0, 1.0);
    float isInit = (1.0 - isDrop) * float(u_section == 0);
    float isOutro = (1.0 - isPortrait) * (1.0 - isDrop) * float(u_section >= 6);

    vec3 accLin = pow(max(u_accent, vec3(0.02)), vec3(2.2));      // #B8FF00 Acid-Volt
    vec3 secLin = pow(max(u_secondary, vec3(0.02)), vec3(2.2));   // #00E5FF Electric-Cyan
    vec3 coldCyan = vec3(0.00, 0.78, 1.00);
    vec3 emeraldBuild = vec3(0.04, 0.94, 0.56);
    vec3 hotRedline = vec3(1.00, 0.16, 0.02);                     // #FF5A1F Industrial Redline peak accent!

    // Pure 0x002-Native Saturated Chromatic Identity:
    //   - Drop 1: Acid-Volt (#B8FF00) + Electric Cyan (#00E5FF)
    //   - Drop 2 Climax (BOTH Long BAR 81+ & Short STAGE 5/5): Cohesive High-Voltage Plasma-Crimson (#FF1A66) + Electric Volt-Gold (#F2FF2A) — distinct from BOTH Drop 1 AND 0x001 orange-amber!
    vec3 keyCol = accLin;
    vec3 rimCol = secLin;
    if (isPeak2 > 0.5 && isThumb < 0.5) {
        vec3 plasmaOverdrive = vec3(1.00, 0.08, 0.34);   // #FF1A66 High-Voltage Plasma-Crimson Overdrive!
        vec3 voltGoldRim = vec3(1.00, 0.76, 0.14);       // Pure Warm Volt-Gold Rim (eliminates olive-green side-wall smear!)
        keyCol = mix(plasmaOverdrive, vec3(1.00, 0.72, 0.84), 0.22 * smoothstep(0.25, 0.92, u_kick));
        rimCol = mix(voltGoldRim, vec3(1.00, 0.36, 0.62), 0.22);
    } else if (isPeak2 > 0.5) {
        // Thumbnails: keep full-spectrum luminance cleanly separated for A (Cyan/Volt) & B (Plasma/Gold) grading!
        keyCol = mix(accLin, vec3(1.00, 0.96, 0.92), 0.22 * smoothstep(0.22, 0.90, u_kick));
        rimCol = secLin;
    } else if (isDrop > 0.5) {
        // Drop 1 Hydraulic Press: Acid-Volt primary + cool slate-cyan shadow rim (eliminates monochrome olive-green wash!)
        keyCol = accLin;
        rimCol = mix(secLin, vec3(0.06, 0.58, 0.92), 0.45);
    } else if (isBreak > 0.5) {
        keyCol = vec3(0.04, 0.62, 1.00);
        rimCol = vec3(0.32, 0.94, 1.00);
    } else if (isBuild2 > 0.5) {
        // Pre-Drop Build 2: Deep Royal Ultraviolet -> Hot Electric Magenta unified 100% with violet HUD (ZERO brownish-copper clash!)
        keyCol = mix(vec3(0.46, 0.08, 1.00), vec3(0.96, 0.14, 0.82), clamp(u_section_progress * 0.90, 0.0, 1.0));
        rimCol = vec3(0.76, 0.18, 1.00);
    } else if (isBuild > 0.5) {
        // Pre-Drop Build 1: True Warm Amber-Gold harmonizing 100% with gold HUD (ZERO swampy olive-green cast!)
        keyCol = mix(vec3(1.00, 0.56, 0.04), vec3(1.00, 0.72, 0.10), clamp(u_section_progress, 0.0, 1.0));
        rimCol = vec3(1.00, 0.38, 0.05);
    } else if (isOutro > 0.5) {
        // Distinct Deep Violet-Indigo Dusk Cooldown Palette (zero visual clone of Cyan RAW_INTRO!)
        keyCol = vec3(0.28, 0.16, 0.88);
        rimCol = vec3(0.10, 0.44, 0.92);
    } else if (isInit > 0.5) {
        keyCol = mix(coldCyan, accLin, 0.38 * u_kick);
        rimCol = coldCyan;
    }

    // Dynamic Camera Choreography (7 genuinely distinct framing archetypes — ZERO identical cyan trench clones!)
    float camX = 0.0, camY = -0.25, camPitch = 0.0, camRoll = 0.0, fov = 1.15;
    if (isThumb > 0.5) {
        // Thumb A (Drop 1): dramatic Dutch-tilted industrial press; Thumb B (Drop 2): soaring crimson cathedral!
        camX = (isPeak2 > 0.45) ? 0.0 : 0.38;
        camY = (isPeak2 > 0.45) ? -0.35 : 0.34;
        camPitch = (isPeak2 > 0.45) ? -0.06 : 0.14;
        camRoll = (isPeak2 > 0.45) ? 0.0 : -0.085;
        fov = 1.06;
    } else if (isBreak > 0.5) {
        camX = 0.0; camY = 0.20; camPitch = -0.28; camRoll = 0.0; fov = 1.14;
    } else if (isBuild2 > 0.5) {
        // Pre-Drop Build 2: elevated orbital angled view looking across rotating 3D hexagonal turbine rings (breaks corridor silhouette!)
        camX = 1.10 * cos(u_time * 0.52);
        camY = 1.28;
        camPitch = 0.38;
        camRoll = -0.14;
        fov = 0.94 - 0.08 * u_section_progress;
    } else if (isBuild > 0.5) {
        camX = (1.0 - isPortrait) * 0.28 * sin(u_time * 0.55);
        camY = mix(0.32, 0.58, isPortrait);
        camPitch = mix(0.14, 0.22, isPortrait);
        camRoll = mix(0.06 * sin(u_time * 0.65), 0.0, isPortrait);
        fov = mix(1.04, 0.98, isPortrait) - 0.07 * u_section_progress;
    } else if (isOutro > 0.5) {
        // Outro Shutdown: dramatic high-altitude retreating overhead crane looking steeply down over dimming monoliths!
        camX = 0.55 * sin(u_time * 0.22);
        camY = 1.68;
        camPitch = 0.58;
        camRoll = -0.06;
        fov = 1.38;
    } else if (isInit > 0.5) {
        // Landscape RAW_INTRO: elevated angled isometric monolith overlook (breaks 1-point corridor repetition vs Drop 1/2!)
        camX = (1.0 - isPortrait) * (-0.78 + 0.22 * sin(u_time * 0.25));
        camY = mix(0.92, -0.14, isPortrait);
        camPitch = mix(0.26, -0.05, isPortrait);
        camRoll = (1.0 - isPortrait) * 0.045;
        fov = mix(1.12, 1.06 - 0.04 * u_kick, isPortrait);
    } else if (isPeak2 > 0.5) {
        // Landscape Drop 2 Overload: elevated sweeping cathedral-balcony camera breaking 1-point corridor silhouette!
        camX = (1.0 - isPortrait) * (0.92 * sin(u_time * 0.44) + 0.38);
        camY = mix(0.74, -0.34, isPortrait);
        camPitch = mix(0.21, -0.13, isPortrait);
        camRoll = (1.0 - isPortrait) * 0.085 * sin(u_time * 0.82);
        fov = mix(0.98, 0.84, isPortrait) - 0.07 * u_kick;
    } else {  // Drop 1 Piston Chamber: elevated angled industrial crane view breaking 1-point corridor symmetry!
        camX = (1.0 - isPortrait) * (0.48 + 0.30 * cos(u_time * 0.48));
        camY = mix(0.60, -0.04, isPortrait);
        camPitch = mix(0.24, 0.0, isPortrait);
        camRoll = (1.0 - isPortrait) * (-0.095 + 0.04 * sin(u_time * 0.92));
        fov = mix(1.04, 0.96, isPortrait) - 0.05 * u_kick;
    }

    vec2 baseCenter = (isThumb > 0.5)
        ? vec2(0.28, 0.00)
        // Align 9:16 Portrait vanishing point to x=540px (0.0) locking dead-center with the centered bottom countdown/CTA pill!
        : (mix(vec2(0.06, 0.05), vec2(0.0, mix(-0.10, -0.05, isDrop)), isPortrait) + u_center_offset);
    vec2 p2 = uv - baseCenter;
    vec2 pCam = p2 * rot(camRoll);

    vec3 ro = vec3(camX, camY, u_cam_z);
    vec3 rd = normalize(vec3(pCam, fov));
    if (abs(camPitch) > 0.001) rd.yz *= rot(camPitch);
    rd = normalize(rd);

    // Tighter raymarch step scale (0.32) + tighter hit eps (0.0014) + 160 iterations eliminates grazing-edge column speckling cleanly!
    float jitter = hash21(gl_FragCoord.xy + fract(u_time * 13.7) * 53.0) * 0.018;
    float t = jitter;
    float hit = 0.0;
    float volGlow = 0.0;

    for (int i = 0; i < 184; i++) {
        vec3 p = ro + rd * t;
        float d = mapWorld(p, u_kick, u_bass, u_lead, isDrop, isPeak2, isBreak, isBuild, isThumb);
        // Pixel-cone AA epsilon eliminates staircase shimmer on thin diagonal overhead V-trusses in Drop 2!
        float coneEps = max(0.0012, t * 0.0016);
        if (d < coneEps) {
            hit = 1.0;
            break;
        }
        float stepLen = max(0.008, d * 0.32);
        // Volumetric light shaft glow rising out of the central canyon/cathedral floor rift (crisp obsidian depth!)
        float riftGlow = exp(-abs(p.x) * 3.1) * exp(-abs(p.y + 1.55) * 2.1) * exp(-t * 0.105);
        volGlow += riftGlow * stepLen * (0.032 + 0.036 * u_kick + 0.022 * isDrop);
        t += stepLen;
        if (t > 40.0) break;
    }

    // Deep obsidian void backdrop + subtle atmospheric upper-canopy glow on Portrait Init (kills empty black top 15%!)
    vec3 obsidian = vec3(0.002, 0.004, 0.009);
    float topCanopy = isPortrait * isInit * smoothstep(0.05, 0.72, p2.y) * exp(-abs(p2.x) * 2.2) * 0.055;
    vec3 skyCol = obsidian + mix(rimCol, keyCol, 0.35 * isDrop) * (exp(-abs(p2.y + 0.06) * 8.5) * (0.025 + 0.022 * isDrop) + topCanopy) * (1.0 - isBreak);
    vec3 col = skyCol;

    if (hit > 0.5) {
        vec3 p = ro + rd * t;
        vec3 n = calcNormal(p, u_kick, u_bass, u_lead, isDrop, isPeak2, isBreak, isBuild, isThumb, t);
        float ao = calcAO(p, n, u_kick, u_bass, u_lead, isDrop, isPeak2, isBreak, isBuild, isThumb);
        ao = mix(ao, 1.0, smoothstep(10.0, 18.0, t));

        // High-craft Tri-Planar Forged Titanium/Concrete Panel Seams with Grazing-Angle Noise Attenuation (ZERO blocky beam smudge!)
        vec3 tw = pow(abs(n), vec3(4.0));
        tw /= max(0.001, tw.x + tw.y + tw.z);
        float graze = smoothstep(0.18, 0.56, abs(dot(n, rd)));
        float dFade = exp(-t * 0.095) * smoothstep(18.0, 1.8, t) * graze;
        float g1 = (vnoise(p.yz * 18.0) * tw.x + vnoise(p.xz * 10.0) * tw.y + vnoise(p.xy * 18.0) * tw.z) * dFade;
        float g2 = (vnoise(p.yz * 38.0) * tw.x + vnoise(p.xz * 22.0) * tw.y + vnoise(p.xy * 38.0) * tw.z) * dFade;
        float sx = smoothstep(0.012, 0.035, abs(fract(p.x * 0.75) - 0.5));
        float sy = smoothstep(0.012, 0.035, abs(fract(p.y * 1.10) - 0.5));
        float sz = smoothstep(0.012, 0.035, abs(fract(p.z * 0.60) - 0.5));
        float panel = mix(1.0, sx * sy * sz, graze);
        // Crisp tri-planar forged concrete greeble seams & micro-roughness (grazing-angle guarded -> tactile industrial craft!)
        float greeble = smoothstep(0.04, 0.14, abs(fract(p.z * 1.5 + p.y * 0.5) - 0.5));
        n = normalize(n + vec3(g1 - 0.5, g2 - 0.5, (1.0 - panel * greeble) * 0.44) * 0.15 * dFade);

        float isFloor = smoothstep(0.68, 0.96, n.y);
        float ribSeam = 0.70 + 0.30 * smoothstep(0.04, 0.12, abs(fract(p.y * 2.4) - 0.5)) * (0.85 + 0.15 * greeble);
        vec3 drop1Boost = mix(vec3(0.036, 0.048, 0.068), vec3(0.058, 0.076, 0.102), isDrop * (1.0 - isPeak2));
        // Luminous Drop 2 Overload crimson-titanium monoliths so Drop 2 visibly out-intensifies Drop 1 (ZERO 51% black silhouette slabs!)
        drop1Boost = mix(drop1Boost, vec3(0.148, 0.058, 0.108), isPeak2);
        vec3 baseMetal = drop1Boost * (0.50 + 0.38 * g1 + 0.24 * g2) * (0.52 + 0.48 * panel) * ribSeam;

        float cellZ = floor((p.z + 1.55) / 3.10) * 3.10;
        vec3 lPos0 = vec3(0.0, 0.85, cellZ);
        vec3 lPos1 = vec3(0.0, -1.25, cellZ + 1.55);
        vec3 ld0 = normalize(lPos0 - p);
        vec3 ld1 = normalize(lPos1 - p);
        float att0 = 1.0 / (1.0 + 0.18 * dot(lPos0 - p, lPos0 - p));
        float att1 = 1.0 / (1.0 + 0.20 * dot(lPos1 - p, lPos1 - p));

        float diff0 = max(0.0, dot(n, ld0)) * att0;
        float diff1 = max(0.0, dot(n, ld1)) * att1;
        float specPow = mix(36.0 + 48.0 * g1, 84.0, isFloor);
        float spec0 = pow(max(0.0, dot(n, normalize(ld0 - rd))), specPow) * att0;
        float spec1 = pow(max(0.0, dot(n, normalize(ld1 - rd))), 58.0) * att1;
        float fresnel = pow(1.0 - max(0.0, dot(n, -rd)), 3.2);

        float strobe = 0.62 + 0.34 * smoothstep(0.18, 0.90, u_kick);
        // Keep Drop 1 cutout monoliths cleanly rim-lit (0.62 instead of muddy 0.28!) + clamp foreground pillar bloom!
        float fakeDim = mix(1.0, 0.62, isFakeout);
        float nearClamp = mix(0.68, 1.0, smoothstep(1.8, 5.2, t));

        vec3 ambBase = mix(vec3(0.009, 0.015, 0.028), vec3(0.062, 0.022, 0.048), isPeak2);
        vec3 lit = baseMetal * ao * (ambBase + diff0 * keyCol * (1.20 + 0.36 * isPeak2) * strobe + diff1 * rimCol * (1.14 + 0.32 * isPeak2)) * fakeDim * nearClamp;
        lit += (keyCol * spec0 * (1.62 + 0.48 * isPeak2) + rimCol * spec1 * (1.32 + 0.40 * isPeak2)) * strobe * fakeDim * nearClamp;
        float initPop = 1.0 + 1.05 * (isInit + 0.55 * isBuild) * isPortrait;
        lit += mix(rimCol, keyCol, 0.65 * isDrop) * fresnel * (0.38 + 0.48 * isDrop + 0.28 * isBuild + 0.42 * isPeak2) * fakeDim * initPop;
        // Emissive vertical neon-crimson + gold light strips on Drop 2 foreground monolith pillar faces (breaks up dark silhouettes!)
        float isDrop2Pillar = isPeak2 * smoothstep(0.45, 0.92, abs(n.x) + abs(n.z)) * smoothstep(18.0, 1.4, t);
        float d2Strip = smoothstep(0.065, 0.015, abs(fract(p.z * 1.15) - 0.5)) * smoothstep(0.42, 0.12, abs(fract(p.y * 1.8) - 0.5));
        lit += mix(keyCol, rimCol, 0.45) * d2Strip * isDrop2Pillar * (0.55 + 0.55 * u_kick) * fakeDim;

        // Sharp Emissive Architectural Edge Trim Strips + Industrial Piston Face Vents (kills flat untextured matte cubes in Drop 1!)
        float edgePulse = smoothstep(0.06, 0.008, abs(fract(p.z * 0.38) - 0.5)) * smoothstep(1.2, 3.0, t);
        float fftEdge = texture(u_fft, vec2(clamp(abs(p.y) * 0.45, 0.04, 0.92), 0.5)).r;
        vec3 trimCol = (abs(p.x) < 2.65 && (isPeak2 > 0.45 || isThumb > 0.5)) ? keyCol : rimCol;
        lit += trimCol * edgePulse * (0.28 + 0.72 * fftEdge) * (0.42 + 0.50 * isDrop + 0.28 * isBuild) * (1.0 - isBreak) * fakeDim;
        // Industrial vertical architectural slit vents on Intro/Build foreground monoliths (eliminates smooth plastic blocks!)
        float isRig1Wall = (1.0 - isDrop) * (1.0 - isBreak) * smoothstep(0.55, 0.95, abs(n.x) + abs(n.z)) * smoothstep(14.0, 1.8, t);
        float rig1Slit = smoothstep(0.055, 0.014, abs(fract(p.z * 1.25) - 0.5)) * smoothstep(0.38, 0.15, abs(fract(p.y * 1.4) - 0.5));
        lit += mix(rimCol, keyCol, 0.35) * rig1Slit * isRig1Wall * (0.28 + 0.42 * u_kick + 0.25 * isPortrait);
        // Forged hydraulic press front-face industrial slits + bolted plate seams on Drop 1 rams
        float isDrop1Front = isDrop * (1.0 - isPeak2) * smoothstep(0.65, 0.95, abs(n.z)) * smoothstep(14.0, 2.0, t);
        float ventSlit = smoothstep(0.06, 0.015, abs(fract(p.y * 3.8) - 0.5)) * smoothstep(0.32, 0.14, abs(fract(p.x * 1.4) - 0.5));
        float boltGrid = smoothstep(0.08, 0.02, length(fract(p.xy * 3.0) - 0.5));
        lit += mix(rimCol, keyCol, 0.45) * ventSlit * isDrop1Front * (0.30 + 0.45 * u_kick) * fakeDim;
        lit += vec3(0.08, 0.13, 0.16) * boltGrid * isDrop1Front * fakeDim;

        // Anti-Aliased Floor Shockwave Grid + Glowing Central Energy Fissure
        vec2 gCoord = p.xz * 0.72;
        vec2 gDeriv = max(fwidth(gCoord) * 1.85, vec2(0.024));
        vec2 gDist = abs(fract(gCoord - 0.5) - 0.5) / gDeriv;
        float gLine = 1.0 - min(min(gDist.x, gDist.y), 1.0);
        float floorGrid = gLine * isFloor * exp(-t * 0.11) * smoothstep(1.0, 2.8, t);
        lit += mix(rimCol, keyCol, 0.82 * isDrop) * floorGrid * (0.36 + 0.34 * u_kick) * (1.0 - isBreak);

        // Central glowing floor laser fissure pulsing with bass/kick
        float fissure = isFloor * exp(-abs(p.x) * 4.5) * exp(-t * 0.08) * (0.55 + 0.75 * u_kick + 0.35 * u_bass);
        lit += mix(keyCol, vec3(0.92, 1.00, 0.96), 0.35) * fissure * (1.0 - isBreak) * fakeDim;

        // Clean Deep Exponential Fog (crisp obsidian blacks + extended far plane eliminates ceiling cutoff in Short Climax!)
        float fogD = 0.128 + 0.020 * isBreak + 0.025 * isOutro + 0.045 * isFakeout;
        float fog = exp(-t * fogD - t * t * 0.0052) * smoothstep(38.0, 10.0, t);
        col = mix(skyCol, lit, fog);
    }
    // Smooth away any sub-pixel far-plane convergence dot in Build 2 hexagonal apex
    col *= mix(1.0, smoothstep(0.006, 0.026, length(p2)), isBuild2);

    // Volumetric central rift god-ray glow
    col += mix(rimCol, keyCol, 0.60 * isDrop) * clamp(volGlow, 0.0, 0.42) * (1.0 - 0.65 * isFakeout);

    // True 3D Z-buffer depth for strict occlusion of ALL screen-space particles, chevrons, and vault rings!
    float effT = (hit > 0.5) ? t : 40.0;

    // SCENE-AWARE 3D PARTICLES (strictly Z-occluded behind foreground monoliths & hex ribs!):
    if (isDrop > 0.5 || isThumb > 0.5) {
        float rP = length(p2);
        float aP = atan(p2.y, p2.x);
        vec2 rPol = vec2(aP * 10.0, log(max(0.02, rP) + 0.06) * 5.0 - u_time * (1.8 + 0.8 * isPeak2));
        vec2 rId = floor(rPol);
        vec2 rF = fract(rPol) - 0.5;
        float rnd = hash21(rId + 23.1);
        float on = step(0.86, rnd);
        vec2 off = rF - vec2((rnd - 0.5) * 0.35, (fract(rnd * 19.7) - 0.5) * 0.28);
        float streak = smoothstep(0.052, 0.007, abs(off.x)) * smoothstep(0.36 + 0.14 * u_kick, 0.03, abs(off.y)) * on;
        float zone = smoothstep(0.12, 0.24, rP) * smoothstep(0.95, 0.35, rP);
        float zOccP = smoothstep(5.4, 8.6, effT);
        vec3 pTint = mix(keyCol, rimCol, step(0.45, fract(rnd * 9.3)));
        col += pTint * streak * zone * zOccP * (0.36 + 0.38 * u_kick) * (1.0 - 0.7 * isFakeout);
    } else if (isFakeout < 0.5) {
        vec2 dGrid = uv * 12.0 + vec2(sin(u_time * 0.12) * 0.5, -u_time * 0.10);
        vec2 dId = floor(dGrid);
        vec2 dF = fract(dGrid) - 0.5;
        float dr = hash21(dId + 41.9);
        float don = step(0.90, dr);
        vec2 doff = dF - (vec2(fract(dr * 13.7), fract(dr * 29.3)) - 0.5) * 0.56;
        float mote = smoothstep(0.055, 0.010, length(doff)) * don * (0.45 + 0.55 * sin(u_time * 2.0 + dr * 17.0));
        col += mix(rimCol, keyCol, 0.4 * isBuild) * mote * 0.24 * smoothstep(2.4, 5.2, effT);
    }

    // HERO AUDIO-REACTIVE LASER OPTICS ON TRUE 3D DEPTH PLANE (strict Z-occlusion behind foreground pistons/pillars on Drops, Builds & Breakdown!)
    float vis = mix(smoothstep(5.6, 6.8, effT), smoothstep(7.4, 9.4, effT), max(isDrop * (1.0 - isThumb), isOutro));
    if (isFakeout > 0.5) {
        // Stark high-voltage blackout laser cross-flash
        float d1 = abs(p2.x - p2.y) * 0.7071;
        float d2 = abs(p2.x + p2.y) * 0.7071;
        float xFlash = (0.0014 / (d1 + 0.0018) + 0.0014 / (d2 + 0.0018)) * smoothstep(0.55, 0.06, length(p2));
        col += mix(keyCol, vec3(0.95, 1.0, 0.95), 0.4) * min(1.5, xFlash) * (0.55 + 0.50 * u_lead);
    } else if (isBreak > 0.5) {
        // Vertical Volumetric Fog Shafts + Z-Occluded Laser Harp Curtains + Acoustic Rings!
        vec3 brLaser = vec3(0.0);
        // Soft volumetric cathedral god-rays descending through vault shaft
        float shaft = (0.5 + 0.5 * sin(p2.x * 14.0 + u_time * 0.45)) * exp(-abs(p2.x) * 2.6) * smoothstep(-0.65, 0.55, p2.y);
        brLaser += mix(keyCol, rimCol, 0.45) * shaft * 0.14;
        for (int ci = -4; ci <= 4; ci++) {
            float fx = float(ci) * 0.095 + 0.035 * sin(u_time * 0.9 + float(ci));
            float curtain = (0.00055 / (abs(p2.x - fx) + 0.0016)) * smoothstep(0.72, 0.04, abs(p2.y));
            float distCut = exp(-abs(fx - (-0.25 + 0.50 * u_cutoff_norm)) * 4.5);
            brLaser += mix(keyCol, rimCol, distCut) * min(1.15, curtain) * (0.30 + 0.68 * distCut);
        }
        // Strictly Z-occluded concentric resonance arcs behind foreground basalt fins (effT > 5.8)!
        float ringOcc = smoothstep(4.6, 7.6, effT);
        for (int ri = 0; ri < 3; ri++) {
            float rad = 0.14 + float(ri) * 0.10 + 0.018 * sin(u_time * 1.4 + float(ri));
            float ringD = abs(length(p2) - rad);
            brLaser += rimCol * min(0.88, 0.00072 / (ringD + 0.0020)) * 0.46 * ringOcc;
        }
        float fftB = texture(u_fft, vec2(clamp(abs(p2.x) * 1.4, 0.05, 0.92), 0.5)).r;
        float rY = (sin(p2.x * 16.0 + u_time * 2.2) * 0.7 + sin(p2.x * 38.0 - u_time * 4.0) * 0.3) * (0.022 + 0.032 * fftB);
        float rLine = (0.0012 / (abs(p2.y - rY) + 0.0014)) * smoothstep(0.58, 0.05, abs(p2.x));
        brLaser += vec3(0.78, 0.97, 1.0) * min(1.30, rLine) * 0.80;
        col += brLaser * smoothstep(2.6, 5.4, effT);
    } else if (isDrop > 0.5 || isThumb > 0.5) {
        // Hard-clipped spiky rawstyle transient oscilloscope (aggressive saw/clip peaks + subtle redline crest, NOT a smooth sine!)
        float fftH = texture(u_fft, vec2(clamp(abs(p2.x) / 0.44, 0.04, 0.92), 0.5)).r;
        float fftHi = texture(u_fft, vec2(clamp(0.35 + abs(p2.x) * 1.1, 0.25, 0.96), 0.5)).r;
        float ampH = 0.022 + 0.056 * fftH + 0.030 * u_lead + 0.024 * u_kick;
        float spikeEnv = 0.65 + 0.75 * exp(-pow(fract(p2.x * 5.2 + u_time * 1.2) - 0.5, 2.0) * 34.0);
        float gritWave = (sin(p2.x * 32.0 + u_time * 8.4) * 0.58
                        + sin(p2.x * 74.0 - u_time * 15.2) * (0.34 + 0.28 * fftHi)
                        + sin(p2.x * 148.0 + u_time * 24.0) * (0.22 * (0.5 + u_kick))) * spikeEnv;
        float w1 = clamp(tanh(gritWave * 2.15), -0.92, 0.92) * ampH;
        float w2 = (sin(p2.x * 20.0 - u_time * 5.2) * 0.66 + sin(p2.x * 54.0 + u_time * 12.0) * 0.34) * ampH * 0.62;
        float envX = smoothstep(0.56, 0.04, abs(p2.x));
        float g1 = (0.0014 / (abs(p2.y - w1) + 0.0013)) * envX;
        float g2 = (0.00085 / (abs(p2.y - w2) + 0.0014)) * envX;
        float redPeak = smoothstep(0.76, 0.94, abs(w1) / max(0.001, ampH));
        vec3 waveCol1 = mix(keyCol, hotRedline, 0.38 * redPeak);
        col += waveCol1 * min(1.55, g1) * (0.82 + 0.48 * u_kick) * vis;
        col += rimCol * min(1.20, g2) * (0.64 + 0.38 * u_lead) * vis;
        // Twin flanking vertical laser pylon beams + upper-corridor strobe beams (brightens Portrait top-20%!)
        float bL = (0.00085 / (abs(abs(p2.x) - mix(0.28, 0.22, isPortrait)) + 0.0016)) * smoothstep(0.68, 0.04, abs(p2.y));
        col += mix(rimCol, keyCol, isPeak2 * 0.65) * min(1.30, bL) * (0.58 + 0.42 * u_kick) * vis;
        float shockY = abs(p2.y) - (0.04 + u_beat_phase * 0.38);
        float shLine = (0.00070 / (abs(shockY) + 0.0020)) * (1.0 - u_beat_phase) * smoothstep(0.60, 0.08, abs(p2.x));
        col += keyCol * min(1.05, shLine) * (0.40 + 0.46 * u_kick) * vis;
        // 3D Kick-Reactive Expanding Architectural Shockwave Ring adding depth focal momentum on Drops!
        float ringR = 0.08 + u_beat_phase * 0.46;
        float ringGlow = (0.00080 / (abs(length(p2) - ringR) + 0.0024)) * (1.0 - u_beat_phase) * smoothstep(0.55, 0.12, length(p2));
        col += mix(rimCol, keyCol, 0.55) * min(0.95, ringGlow) * (0.38 + 0.52 * u_kick) * vis * (1.0 - isThumb);
    } else if (isBuild > 0.5) {
        // Build 1: Z-occluded V-Chevrons + Waveform; Build 2: Orbital Rotating Polar Ring Gauge (ZERO recycled chevrons!)
        float fftB = texture(u_fft, vec2(clamp(abs(p2.x) / 0.40, 0.04, 0.92), 0.5)).r;
        float oscB = (sin(p2.x * 32.0 + u_time * 9.5) * 0.72 + sin(p2.x * 74.0 - u_time * 16.0) * 0.28) * (0.018 + 0.038 * fftB + 0.024 * u_lead);
        float wB = (0.0014 / (abs(p2.y - oscB) + 0.0014)) * smoothstep(0.56, 0.04, abs(p2.x));
        col += mix(rimCol, keyCol, 0.55 + 0.45 * u_section_progress) * min(1.45, wB) * 0.98 * vis;
        if (isBuild2 > 0.5) {
            // Distinct Build 2 Orbital Polar Arcs strictly Z-occluded behind rotating 3D hexagonal ribs!
            float zOccB2 = smoothstep(7.2, 10.6, effT);
            float r2 = length(p2);
            float ang2 = atan(p2.y, p2.x);
            for (int ri2 = 0; ri2 < 3; ri2++) {
                float rad2 = 0.16 + float(ri2) * 0.11 + 0.03 * u_section_progress;
                float segMask = smoothstep(-0.2, 0.35, sin(ang2 * 6.0 + u_time * (1.8 + 0.6 * float(ri2)) + float(ri2)));
                float arcG = (0.00095 / (abs(r2 - rad2) + 0.0016)) * segMask;
                col += mix(rimCol, keyCol, float(ri2) * 0.45) * min(1.15, arcG) * 0.85 * zOccB2;
            }
        } else {
            // Build 1 Chevrons strictly Z-occluded against raymarch hit depth `effT`!
            float zOccC = smoothstep(7.8, 11.4, effT);
            for (int zi = 0; zi < 4; zi++) {
                float zf = fract(float(zi) * 0.25 + u_time * (0.35 + 0.25 * u_section_progress));
                float yb = mix(-0.28, 0.42, zf);
                float dC = abs(p2.y - yb + abs(p2.x) * 0.38);
                float fC = smoothstep(0.05, 0.22, zf) * smoothstep(1.0, 0.62, zf) * smoothstep(0.48, 0.04, abs(p2.x));
                col += mix(rimCol, keyCol, zf) * min(1.28, (0.00088 / (dC + 0.0014)) * fC) * 0.90 * zOccC;
            }
        }
        // Subtle upper diagonal architectural beams so top-20% of Portrait Short never falls to pure black void!
        float topBeam = (0.00065 / (abs(abs(p2.x) - 0.18 - max(0.0, p2.y) * 0.42) + 0.0022)) * smoothstep(0.05, 0.62, p2.y);
        col += mix(rimCol, keyCol, 0.5) * min(0.75, topBeam) * (0.35 + 0.45 * u_section_progress) * isPortrait;
    } else {
        // INIT / Portrait Hook / Outro: Gritty Oscilloscope (collapses gently during Outro Shutdown!)
        float fftI = texture(u_fft, vec2(clamp(abs(p2.x) / 0.44, 0.04, 0.92), 0.5)).r;
        float outScale = mix(1.0, 0.34, isOutro);
        float oscI = (sin(p2.x * 28.0 + u_time * 8.2) * 0.70 + sin(p2.x * 64.0 - u_time * 14.0) * 0.30) * (0.020 + 0.046 * u_kick + 0.032 * fftI) * outScale;
        float wI = (0.0014 / (abs(p2.y - oscI) + 0.0014)) * smoothstep(0.58, 0.04, abs(p2.x));
        float wCore = (0.00042 / (abs(p2.y - oscI) + 0.00075)) * smoothstep(0.48, 0.04, abs(p2.x));
        // Keep Portrait Stage-1 wave strictly cohesive Icy Mint-Cyan (ZERO yellow-green clash against cyan HUD!)
        vec3 initWaveCol = (isPortrait > 0.5)
            ? mix(rimCol, vec3(0.40, 1.00, 0.94), 0.42 * u_kick)
            : mix(rimCol, accLin, 0.55 * u_kick * (1.0 - isOutro));
        float iGain = 1.0 + 0.72 * isPortrait * (1.0 - isOutro);
        col += initWaveCol * min(1.75, wI) * (0.95 + 0.52 * u_kick) * iGain * vis;
        col += vec3(0.94, 1.0, 0.98) * min(1.30, wCore) * (0.65 + 0.40 * u_kick) * iGain * vis;
        float rail = (0.00095 / (abs(abs(p2.x) - mix(0.26, 0.20, isPortrait)) + 0.0016)) * smoothstep(0.75, 0.02, abs(p2.y));
        col += rimCol * min(1.25, rail) * (0.70 + 0.25 * isPortrait) * vis;
        // Subtle upper architectural laser chevrons so top 15% of short_01_hook.png never sits in pure black void!
        float topChev = (0.00065 / (abs(abs(p2.x) - 0.14 - max(0.0, p2.y) * 0.36) + 0.0022)) * smoothstep(0.10, 0.72, p2.y);
        col += mix(rimCol, accLin, 0.35) * min(0.80, topChev) * 0.65 * isPortrait * (1.0 - isOutro);
    }

    // Deeper S-curve contrast on Drops + deep obsidian shadow anchor (ZERO murky maroon fog or beige-peach washout!)
    col = mix(col, col * col * 1.65, (0.30 + 0.14 * isPeak2) * isDrop);
    col = min(col, vec3(1.72));
    // Subtle visual shutdown scanline cool-down on Long Outro (differentiates Outro from Intro!)
    if (isOutro > 0.5) {
        float scan = 0.86 + 0.14 * sin(gl_FragCoord.y * 1.5);
        col *= scan * (0.92 - 0.22 * u_section_progress);
    }
    // Disciplined peripheral vignette + 9:16 Bottom-25% Caption-Safe Scrim (keeps floor glare lum<=85 behind YT/TikTok captions!)
    col *= smoothstep(1.62, 0.30, length(uv));
    float yNormBot = 1.0 - (gl_FragCoord.y / max(1.0, u_res.y));  // 0 at top, 1 at bottom of screen
    float botScrim = 1.0 - 0.72 * smoothstep(0.72, 0.98, yNormBot) * isPortrait;
    col *= botScrim;
    float dth = (hash21(gl_FragCoord.xy + fract(u_time) * 37.0) - 0.5) * (3.0 / 255.0) * mix(1.0, 0.55, isBreak);
    fragColor = vec4(max(vec3(0.0), col + vec3(dth)), 1.0);
}
