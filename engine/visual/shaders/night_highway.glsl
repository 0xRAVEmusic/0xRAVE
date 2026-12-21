#version 330
// 0xRAVE Gece otoyolu: ıslak asfaltta giden markasız spor araba.
//   INTRO/BUILD : şehir silüetine giden açık otoyol, build'de kamera arabaya yaklaşır
//   DROP 1      : hız, sokak lambaları kick'le parlar, silüet FFT ekolayzır olur
//   BREAKDOWN   : kamera yükselir, yağmurlu şehir manzarası
//   DROP 2      : neon halkalı tünel, araba yan gider (drift) ve lastik dumanı çıkar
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

const float PI = 3.14159265;
const float ROAD_HALF = 5.4;

mat2 rot(float a) { float c = cos(a), s = sin(a); return mat2(c, -s, s, c); }
float hash11(float p) { p = fract(p * 0.1031); p *= p + 33.33; return fract(p * (p + p)); }
float hash21(vec2 p) { vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
float vnoise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash21(i), hash21(i + vec2(1, 0)), f.x), mix(hash21(i + vec2(0, 1)), hash21(i + vec2(1, 1)), f.x), f.y);
}
float fftAt(float x) { return texture(u_fft, vec2(clamp(x, 0.02, 0.98), 0.5)).r; }

float gScroll, gDrop, gDrop2, gBreak, gFake, gPower, gCurve, gYaw;
vec3 gAcc, gSec;

float bend(float z) { return gCurve * z * z * 0.0016; }

// ---------------------------------------------------------------- gökyüzü + şehir
vec3 skyline(vec3 rd) {
    float el = rd.y / max(0.05, length(rd.xz));
    float az = atan(rd.x, rd.z) - gCurve * 0.10;
    vec3 c = mix(vec3(0.030, 0.012, 0.042), vec3(0.002, 0.004, 0.014), smoothstep(0.0, 0.55, el));
    c += (gAcc * 0.30 + vec3(0.10, 0.02, 0.09)) * exp(-max(el, 0.0) * 9.0) * (0.55 + 0.35 * gDrop + 0.25 * u_bass) * gPower;
    vec2 st = vec2(az, el) * 90.0;
    float sh = hash21(floor(st));
    vec2 sf = fract(st) - 0.5;
    c += step(0.985, sh) * exp(-dot(sf, sf) * 60.0) * smoothstep(0.12, 0.5, el) * (0.4 + 0.3 * sin(u_time * 3.0 + sh * 90.0));
    for (int layer = 0; layer < 2; layer++) {
        float fl = float(layer);
        float w = mix(0.034, 0.052, fl);
        float id = floor(az / w + fl * 17.0);
        float fx = fract(az / w + fl * 17.0);
        float centre = exp(-pow((id - fl * 17.0 + 0.5) * w, 2.0) * 1.6);
        float h = (0.035 + 0.15 * hash11(id * 3.7 + fl * 9.0)) * mix(1.0, 0.62, fl) * (0.40 + 0.80 * centre);
        h += fftAt(abs((id - fl * 17.0 + 0.5) * w) * 0.75 + 0.04) * 0.085 * gDrop * centre;
        float body = step(el, h) * step(0.05, fx) * step(fx, 0.95) * step(0.0, el);
        vec3 wall = mix(vec3(0.010, 0.008, 0.022), vec3(0.004, 0.004, 0.011), fl);
        vec2 win = vec2(fx * 7.0, el * mix(170.0, 135.0, fl));
        vec2 wf = fract(win);
        float lit = step(0.62, hash21(floor(win) + id * 13.1)) * step(0.22, wf.x) * step(wf.x, 0.78) * step(0.28, wf.y) * step(wf.y, 0.76);
        vec3 wc = mix(vec3(1.0, 0.62, 0.28), mix(gSec, gAcc, step(0.5, hash11(id))), step(0.72, hash11(id * 1.7)));
        wall += wc * lit * (0.20 + 0.34 * u_hat * gDrop) * gPower;
        wall += mix(gAcc, gSec, step(0.5, hash11(id * 2.3))) * smoothstep(0.004, 0.0, abs(el - h)) * (0.25 + 0.9 * gDrop * u_kick) * gPower;
        wall += (gAcc * 0.35 + vec3(0.06, 0.02, 0.07)) * exp(-el * 42.0) * gPower;
        c = mix(c, wall, body);
    }
    return c;
}

// Sokak lambaları: ışına en yakın mesafeden analitik parlama. Yansımada düşeyde uzar.
vec3 lamps(vec3 ro, vec3 rd, float maxT, float stretch) {
    vec3 c = vec3(0.0);
    const float SP = 13.0;
    float off = mod(gScroll, SP);
    for (int i = 0; i < 11; i++) {
        float z = float(i) * SP - off + 2.0;
        for (int s = 0; s < 2; s++) {
            float side = s == 0 ? -1.0 : 1.0;
            vec3 lp = vec3(side * (ROAD_HALF + 0.1) + bend(z), 4.9, z);
            vec3 v = lp - ro;
            float t = dot(v, rd);
            if (t < 0.3 || t > maxT) continue;
            vec3 d = v - rd * t;
            d.y /= stretch;
            float dd = dot(d, d);
            float fog = exp(-t * 0.016);
            float hot = 0.030 / (dd + 0.010) + 0.10 * exp(-dd * 1.1);
            vec3 lc = mix(vec3(1.0, 0.52, 0.20), side < 0.0 ? gAcc : gSec, 0.30 + 0.45 * gDrop);
            c += lc * hot * fog * (0.40 + 0.75 * u_kick * gDrop);
        }
    }
    return c * gPower * (1.0 - gDrop2);
}

// ---------------------------------------------------------------- tünel (drop 2)
vec3 tunnel(vec3 ro, vec3 rd, out float tHit) {
    const float R = 7.4;
    vec2 o = vec2(ro.x, ro.y - 0.4), d = rd.xy;
    float a = dot(d, d), b = dot(o, d), cc = dot(o, o) - R * R;
    tHit = (-b + sqrt(max(0.0, b * b - a * cc))) / max(a, 1e-5);
    vec3 p = ro + rd * tHit;
    float z = p.z + gScroll;
    float ang = atan(p.x, p.y - 0.4);
    float cell = floor(z / 9.0);
    float fz = abs(fract(z / 9.0) - 0.5) * 9.0;
    float aa = clamp(tHit * 0.006, 0.03, 0.6);
    float ring = smoothstep(0.17 + aa, 0.17, fz) + 0.32 * exp(-fz * 1.5);
    float beat = 0.55 + 0.9 * u_kick * step(0.5, fract(cell * 0.5)) + 0.6 * fftAt(abs(ang) / PI);
    vec3 rc = mix(gAcc, gSec, step(0.5, fract(cell * 0.5)));
    vec3 wall = vec3(0.010, 0.010, 0.018) * (0.6 + 0.7 * vnoise(vec2(ang * 9.0, z * 0.7)));
    wall *= 0.55 + 0.45 * smoothstep(0.0, 0.05, abs(fract(z / 3.0) - 0.5));
    float strip = smoothstep(0.030, 0.012, abs(abs(ang) - 1.18));
    vec3 c = wall + rc * ring * beat * 0.95 + vec3(1.0, 0.86, 0.70) * strip * 0.40;
    return c * gPower * exp(-tHit * 0.013) + gAcc * 0.05 * (1.0 - exp(-tHit * 0.02));
}

// ---------------------------------------------------------------- araba
float sdBox(vec3 p, vec3 b, float r) { vec3 q = abs(p) - b + r; return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0) - r; }

vec2 wmin(vec2 a, vec2 b) { return a.x < b.x ? a : b; }

// x: uzaklık, y: malzeme (1 gövde, 2 cam, 3 lastik, 4 stop, 5 mat siyah, 6 jant, 7 egzoz)
vec2 car(vec3 p) {
    p.xz = rot(gYaw) * p.xz;
    float ax = abs(p.x);
    vec3 q = vec3(ax, p.y, p.z);
    // Alt gövde: arkada geniş çamurluk, öne doğru alçalan burun
    float wide = 0.92 + 0.07 * exp(-pow((p.z + 1.25) * 1.5, 2.0)) + 0.05 * exp(-pow((p.z - 1.30) * 1.6, 2.0));
    float top = 0.80 - 0.055 * smoothstep(0.3, 2.2, p.z) * (p.z - 0.3) - 0.03 * smoothstep(0.55, 0.95, ax);
    vec3 b = vec3(q.x / wide * 0.92, p.y - 0.5 * (top + 0.24), p.z);
    float body = sdBox(b, vec3(0.92, 0.5 * (top - 0.24), 2.18), 0.13) * 0.85;
    // Kabin: yukarı daralan, arkaya akan tavan
    float ty = clamp((p.y - 0.75) / 0.48, 0.0, 1.0);
    vec3 cb = vec3(q.x + ty * 0.23, p.y - 0.96, p.z + 0.22 + (p.z > -0.2 ? ty * 0.62 : -ty * 0.72));
    float cabin = sdBox(cb, vec3(0.78, 0.29, 1.28), 0.12) * 0.72;
    vec2 res = vec2(body, 1.0);
    // Davlumbaz boşlukları
    float arch = min(length(vec2(p.y - 0.35, p.z + 1.32)), length(vec2(p.y - 0.35, p.z - 1.36))) - 0.42;
    res.x = max(res.x, -max(arch, 0.70 - ax));
    float roof = smoothstep(1.13, 1.17, p.y);
    float pillar = step(0.60, q.x + ty * 0.23) * step(abs(p.z + 0.35), 0.10);
    res = wmin(res, vec2(cabin, (roof > 0.5 || pillar > 0.5) ? 1.0 : 2.0));
    // Tekerlekler
    for (int i = 0; i < 2; i++) {
        vec3 w = q - vec3(0.80, 0.35, i == 0 ? -1.32 : 1.36);
        float r = length(w.yz);
        float tyre = max(r - 0.35, abs(w.x) - 0.13) - 0.02;
        float rim = max(r - 0.24, abs(w.x) - 0.155);
        res = wmin(res, vec2(tyre, 3.0));
        res = wmin(res, vec2(rim, 6.0));
    }
    // Arka: stop şeridi, difüzör, kanat, egzozlar
    res = wmin(res, vec2(sdBox(q - vec3(0.0, 0.655, -2.165), vec3(0.80, 0.030, 0.035), 0.012), 4.0));
    res = wmin(res, vec2(sdBox(q - vec3(0.0, 0.29, -2.12), vec3(0.72, 0.085, 0.10), 0.02), 5.0));
    res = wmin(res, vec2(sdBox(p - vec3(0.0, 0.47, -2.165), vec3(0.24, 0.060, 0.035), 0.01), 5.0));
    res = wmin(res, vec2(sdBox(q - vec3(0.0, 1.13, -1.98), vec3(0.88, 0.018, 0.17), 0.012), 5.0));
    res = wmin(res, vec2(sdBox(q - vec3(0.56, 0.98, -1.96), vec3(0.018, 0.16, 0.10), 0.008), 5.0));
    float ex = length(q.xy - vec2(0.52, 0.30));
    res = wmin(res, vec2(max(abs(ex - 0.062) - 0.012, abs(p.z + 2.20) - 0.07), 6.0));
    res = wmin(res, vec2(max(ex - 0.052, abs(p.z + 2.16) - 0.06), 7.0));
    return res;
}

vec3 carNormal(vec3 p) {
    vec2 e = vec2(0.0025, -0.0025);
    return normalize(e.xyy * car(p + e.xyy).x + e.yyx * car(p + e.yyx).x + e.yxy * car(p + e.yxy).x + e.xxx * car(p + e.xxx).x);
}

float marchCar(vec3 ro, vec3 rd, float tMax, int steps, out float mat) {
    // Önce sınır küresi: arabayı görmeyen piksel hiç yürümez
    vec3 oc = ro - vec3(0.0, 0.6, 0.0);
    float b = dot(oc, rd), h = b * b - dot(oc, oc) + 6.9;
    mat = 0.0;
    if (h < 0.0) return -1.0;
    float t = max(0.02, -b - sqrt(h)), far = min(tMax, -b + sqrt(h));
    for (int i = 0; i < steps; i++) {
        vec2 d = car(ro + rd * t);
        if (d.x < 0.0016 * t) { mat = d.y; return t; }
        t += d.x * 0.88;
        if (t > far) break;
    }
    return -1.0;
}

vec3 envLight(vec3 ro, vec3 rd) {
    if (gDrop2 > 0.5) { float th; return tunnel(ro, normalize(rd + vec3(0.0, 0.02, 0.0)), th); }
    return skyline(normalize(vec3(rd.x, abs(rd.y), rd.z))) + lamps(ro, rd, 90.0, 1.0) * 0.8;
}

float brakeLight() { return 0.85 + 1.0 * u_kick * gDrop + 0.9 * gFake + 0.5 * gBreak; }

vec3 shadeCar(vec3 p, vec3 rd, float mat) {
    vec3 n = carNormal(p), r = reflect(rd, n);
    float fr = pow(1.0 - max(0.0, dot(n, -rd)), 4.0);
    vec3 tail = vec3(1.0, 0.035, 0.03);
    if (mat > 3.5 && mat < 4.5) return tail * 2.1 * brakeLight();
    if (mat > 6.5) return vec3(1.0, 0.36, 0.06) * (0.10 + 1.8 * u_kick * u_kick * gDrop2);
    vec3 env = envLight(p + n * 0.03, r);
    vec3 up = (gAcc * 0.5 + gSec * 0.5) * max(0.0, n.y) * (0.05 + 0.10 * gDrop + 0.10 * u_kick * gDrop) * gPower;
    float rim = pow(1.0 - max(0.0, dot(n, -rd)), 2.2);
    vec3 side = (n.x < 0.0 ? gAcc : gSec) * rim * (0.16 + 0.22 * gDrop) * gPower;
    vec3 under = gSec * smoothstep(0.55, 0.15, p.y) * (0.22 + 0.5 * u_bass) * gPower * 0.5;
    if (mat > 5.5) return vec3(0.012) + env * 0.45 + under * 0.35;
    if (mat > 4.5) return vec3(0.006) + env * 0.05 + side * 0.5 + under * 0.4;
    if (mat > 2.5) return vec3(0.005) + side * 0.25 + under * 0.5;
    if (mat > 1.5) return vec3(0.002, 0.003, 0.006) + env * (0.22 + 0.65 * fr) + side * 0.3;
    vec3 paint = vec3(0.004, 0.004, 0.009);
    vec3 c = paint + env * (0.16 + 0.75 * fr) + up * 0.6 + side * 0.8 + under * 0.6;
    // Stop şeridinin gövdeye vuran dar ışığı
    float dy = abs(p.y - 0.655), dz = max(0.0, p.z + 2.17);
    c += tail * exp(-dy * 16.0 - dz * 7.0) * smoothstep(0.95, 0.70, abs(p.x)) * 0.34 * brakeLight();
    return c;
}

// ---------------------------------------------------------------- yol
vec3 road(vec3 p, vec3 rd, float t) {
    float x = p.x - bend(p.z), z = p.z + gScroll;
    float n = vnoise(vec2(x * 1.3, z * 0.55)) * 0.6 + vnoise(vec2(x * 5.0, z * 2.0)) * 0.4;
    float wet = smoothstep(0.30, 0.72, n) * 0.6 + 0.4;
    vec3 c = vec3(0.010, 0.010, 0.015) * (0.6 + 0.6 * vnoise(vec2(x, z) * 9.0));
    // Yansıma: bulanık ıslak zemin, düşeyde uzayan ışıklar
    vec3 rr = normalize(vec3(rd.x + (vnoise(vec2(x * 7.0, z * 3.0)) - 0.5) * 0.06, abs(rd.y) + 0.015, rd.z));
    float fr = 0.10 + 0.72 * pow(1.0 - abs(rd.y), 5.0);
    vec3 refl;
    if (gDrop2 > 0.5) { float th; refl = tunnel(p, rr, th); }
    else refl = skyline(rr) + lamps(p, rr, 120.0, 3.2);
    c += refl * fr * wet;
    // Şerit çizgileri: kesikli orta, düz kenar
    float aa = clamp(t * 0.0035, 0.012, 0.25);
    float dash = smoothstep(0.52, 0.48, abs(fract(z / 8.0) - 0.5) * 2.0);
    float lane = smoothstep(0.065 + aa, 0.065, abs(abs(x) - 1.8)) * dash;
    float edge = smoothstep(0.075 + aa, 0.075, abs(abs(x) - ROAD_HALF + 0.35));
    float far = exp(-t * 0.022);
    c += vec3(0.85, 0.88, 0.95) * lane * far * (0.22 + 0.10 * gDrop) * gPower;
    c += (x < 0.0 ? gAcc : gSec) * edge * far * (0.45 + 0.85 * u_kick * gDrop) * gPower;
    // Farlar: önde iki huzme
    float ahead = p.z - 2.1;
    vec2 cl = (rot(gYaw) * p.xz);
    float beam = exp(-pow((abs(cl.x) - 0.62) / (0.45 + 0.10 * max(0.0, ahead)), 2.0)) * smoothstep(0.0, 1.5, ahead) * exp(-max(0.0, ahead) * 0.10);
    c += vec3(0.80, 0.90, 1.0) * beam * (0.10 + 0.05 * n);
    // Araç altı neon ve gölge
    vec2 q = abs(cl) - vec2(0.86, 2.05);
    float dc = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0);
    c *= mix(0.12, 1.0, smoothstep(-0.25, 0.35, dc));
    c += gSec * exp(-max(dc, 0.0) * 2.6) * smoothstep(-0.7, 0.05, dc) * (0.16 + 0.50 * u_bass) * gPower;
    // Stop ışığının ıslak yoldaki izi
    float back = -(cl.y + 2.15);
    c += vec3(1.0, 0.03, 0.03) * smoothstep(-0.2, 0.9, back) * exp(-max(back, 0.0) * 0.85) * exp(-pow(max(0.0, abs(cl.x) - 0.45) * 1.5, 2.0)) * (0.15 + 0.95 * n * n) * 0.34 * brakeLight();
    // Yol dışı: bariyer ötesi karanlık
    if (gDrop2 < 0.5) {
        float out_ = smoothstep(ROAD_HALF + 0.1, ROAD_HALF + 0.9, abs(x));
        c = mix(c, vec3(0.004, 0.004, 0.009), out_ * 0.85);
    }
    return c;
}

vec3 rail(vec3 ro, vec3 rd, vec3 c, float tMax) {
    for (int s = 0; s < 2; s++) {
        float side = s == 0 ? -1.0 : 1.0;
        float X = side * (ROAD_HALF + 0.35);
        float t = (X - ro.x) / (abs(rd.x) < 1e-4 ? 1e-4 : rd.x);
        for (int k = 0; k < 2; k++) t = (X + bend(ro.z + rd.z * t) - ro.x) / (abs(rd.x) < 1e-4 ? 1e-4 : rd.x);
        if (t < 0.2 || t > tMax || t > 130.0) continue;
        vec3 p = ro + rd * t;
        float z = p.z + gScroll;
        float bar = smoothstep(0.17, 0.15, abs(p.y - 0.62));
        float post = step(abs(fract(z / 4.0) - 0.5), 0.02) * step(0.0, p.y) * step(p.y, 0.62);
        if (max(bar, post) < 0.01) continue;
        vec3 rc = vec3(0.018, 0.018, 0.026) + (side < 0.0 ? gAcc : gSec) * smoothstep(0.035, 0.0, abs(p.y - 0.70)) * (0.55 + 1.2 * u_kick * gDrop) * gPower;
        c = mix(c, rc * exp(-t * 0.012), max(bar, post));
    }
    return c;
}

void main() {
    float portrait = step(u_res.x, u_res.y);
    vec2 uv = (gl_FragCoord.xy - 0.5 * u_res) / min(u_res.x, u_res.y);
    // HUD boşluğu: yatay videoda araba iki panelin arasına, dikeyde geri sayım kutusunun üstüne oturur
    vec2 hudGap = mix(vec2(0.235, 0.155), vec2(0.0, 0.075), portrait);
    // Kapak karesi (renderer u_center_offset verir): araba sağ yarının ortasında, savrulmadan durur
    bool thumb = dot(u_center_offset, u_center_offset) > 0.0;
    uv -= thumb ? vec2(mix(0.22, 0.12, step(0.5, u_is_drop2)), 0.04) : hudGap;

    gDrop = smoothstep(0.93, 0.99, u_energy);
    gDrop2 = smoothstep(0.35, 0.65, u_is_drop2);
    gBreak = u_is_break;
    gFake = u_is_fakeout;
    gPower = 1.0 - 0.93 * gFake;
    gAcc = pow(u_accent, vec3(2.2));
    gSec = pow(u_secondary, vec3(2.2));
    gScroll = u_cam_z * 6.5;
    gCurve = sin(u_time * 0.21) * (1.0 - gDrop2) * 1.4;
    float sway = sin(u_time * 0.9) * 0.6 + sin(u_time * 0.37) * 0.4;
    if (thumb) sway = 0.22 * gDrop2;
    gYaw = sway * (0.035 + 0.05 * gDrop + 0.34 * gDrop2);

    // Kamera: build'de yaklaşır, drop'ta geniş, breakdown'da yükselir
    float build = (1.0 - gDrop) * (1.0 - gBreak) * smoothstep(0.86, 0.92, u_energy) * u_section_progress;
    float dist = mix(5.9, 6.4, gDrop) - 1.3 * build + 2.2 * gBreak + mix(1.5, 1.0, portrait);
    float orbit = (thumb ? 0.55 : sin(u_time * 0.17)) * (0.10 + 0.10 * gDrop) - 0.30 * gDrop2 * sway;
    vec3 ro = vec3(sin(orbit) * dist, 1.55 + 0.35 * sin(u_time * 0.23) + 2.6 * gBreak - 0.25 * build, -cos(orbit) * dist);
    ro.y += 0.020 * u_kick * gDrop;
    vec3 ta = vec3(0.0, 1.12 + 0.75 * gBreak + 0.40 * portrait, 3.0 + 6.0 * gBreak);
    vec3 fw = normalize(ta - ro), rt = normalize(cross(vec3(0, 1, 0), fw)), up = cross(fw, rt);
    uv = rot(sway * 0.035 * gDrop) * uv;
    vec3 rd = normalize(fw * (1.32 - 0.13 * gDrop - 0.10 * portrait) + rt * uv.x + up * uv.y);

    // Arka plan
    float tFar = 400.0;
    vec3 col;
    if (gDrop2 > 0.5) col = tunnel(ro, rd, tFar);
    else col = skyline(rd) + lamps(ro, rd, 400.0, 1.0);

    // Zemin
    if (rd.y < -0.0005) {
        float t = -ro.y / rd.y;
        if (t < tFar || gDrop2 < 0.5) {
            vec3 rc = road(ro + rd * t, rd, t);
            float fog = 1.0 - exp(-t * 0.0065);
            vec3 hz = gDrop2 > 0.5 ? gAcc * 0.06 : (gAcc * 0.10 + vec3(0.045, 0.012, 0.050)) * (0.5 + 0.5 * gPower);
            col = mix(rc, hz, fog);
            if (gDrop2 < 0.5) col += lamps(ro, rd, t, 1.0);
            tFar = t;
        }
    }
    if (gDrop2 < 0.5) col = rail(ro, rd, col, tFar);

    // Araba
    float mat;
    float tc = marchCar(ro, rd, tFar, 84, mat);
    if (tc > 0.0) col = shadeCar(ro + rd * tc, rd, mat);

    // Stop şeridi parlaması
    vec3 tl = vec3(0.0, 0.655, -2.2);
    tl.xz = rot(-gYaw) * tl.xz;
    vec3 tv = tl - ro;
    float tt = dot(tv, rd);
    vec3 td = tv - rd * tt;
    col += vec3(1.0, 0.03, 0.03) * exp(-max(0.0, abs(dot(td, rt)) - 0.72) * 5.0) * exp(-abs(dot(td, up)) * 11.0) * 0.10 * brakeLight();

    // Lastik dumanı (drop 2)
    if (gDrop2 > 0.01) {
        for (int i = 0; i < 4; i++) {
            float fi = float(i);
            vec3 sp = vec3((mod(fi, 2.0) < 0.5 ? -1.0 : 1.0) * (1.0 + 0.25 * fi), 0.45 + 0.16 * fi, -2.1 - 0.75 * fi);
            sp.xz = rot(-gYaw) * sp.xz;
            vec3 v = sp - ro;
            float ts = dot(v, rd);
            if (ts < 0.2) continue;
            vec3 d = v - rd * ts;
            float puff = exp(-dot(d, d) * (2.6 - 0.35 * fi));
            float n = vnoise(uv * 6.0 + vec2(fi * 3.1, u_time * 1.4)) * 0.6 + vnoise(uv * 14.0 - vec2(u_time * 2.0, fi)) * 0.4;
            col = mix(col, mix(gAcc, gSec, 0.5 + 0.5 * sway) * 0.35 + vec3(0.07), puff * n * 0.62 * gDrop2 * gPower * smoothstep(0.1, 0.8, abs(sway)));
        }
    }

    // Yağmur: hızla merkezden dışa akan ince çizgiler
    float rainAmt = (0.10 + 0.24 * gBreak + 0.10 * gDrop) * (1.0 - gDrop2);
    vec2 rp = uv - vec2(0.0, 0.05);
    float ra = atan(rp.y, rp.x) * 38.0, rr = length(rp);
    float rid = floor(ra);
    float rz = fract(rr * 0.9 - u_time * (1.1 + hash11(rid) * 1.3) + hash11(rid * 7.7));
    float drop = step(0.70, hash11(rid * 3.3)) * smoothstep(0.90, 1.0, rz) * smoothstep(0.35, 0.05, abs(fract(ra) - 0.5)) * smoothstep(0.18, 0.7, rr);
    col += vec3(0.55, 0.70, 0.95) * drop * rainAmt * (0.35 + 0.65 * gPower);

    col *= smoothstep(1.75, 0.30, length(uv));
    fragColor = vec4(max(vec3(0.0), col), 1.0);
}
