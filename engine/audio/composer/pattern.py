"""
0xRAVE v6.0 Expressive Musical Pattern Parser, Groove Profiles & Seeded Motif Generator.
Replaces robotic 16-step [1,0,0,1] walls with real note durations, rests, portamento slides,
accents, multi-bar anthems, and selectable genre groove pockets!

Compact Pattern Syntax (whitespace-separated tokens, `|` ignored as visual beat/bar guide):
  - `.`    : silent rest
  - `-`    : hold/extend previous note by +1 step
  - `7`    : scale degree 7 (0 = tonic, 7 = +1 octave in 7-note scale)
  - `5~6`  : scale degree 5 sliding smoothly into degree 6 (or `~7` sliding from previous note)
  - `7!`   : accented note (higher velocity + filter bite)
"""
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple
import numpy as np


@dataclass
class NoteEvent:
    step_start: int
    dur_steps: int
    degree: int
    velocity: float = 0.85
    accent: bool = False
    slide_from_prev: bool = False
    slide_to_deg: int | None = None


def parse_pattern_tokens(pattern_spec: str | Sequence[str]) -> Tuple[List[NoteEvent], int]:
    """Parse single-bar or multi-bar pattern string(s) into structured NoteEvents + total step length."""
    if isinstance(pattern_spec, str):
        lines = [pattern_spec]
    else:
        lines = [str(x) for x in pattern_spec]

    tokens: List[str] = []
    for ln in lines:
        cleaned = ln.replace("|", " ")
        for tok in cleaned.split():
            if tok:
                tokens.append(tok)

    if not tokens:
        return [], 16

    events: List[NoteEvent] = []
    for idx, tok in enumerate(tokens):
        if tok == ".":
            continue
        if tok == "-":
            if events:
                events[-1].dur_steps += 1
            continue
        accent = "!" in tok
        t_clean = tok.replace("!", "")
        slide_from_prev = t_clean.startswith("~")
        if slide_from_prev:
            t_clean = t_clean[1:]
        slide_to_deg = None
        if "~" in t_clean:
            left, right = t_clean.split("~", 1)
            try:
                deg = int(left)
                slide_to_deg = int(right)
            except ValueError:
                continue
        else:
            try:
                deg = int(t_clean)
            except ValueError:
                continue
        vel = 1.05 if accent else 0.84
        events.append(
            NoteEvent(
                step_start=idx,
                dur_steps=1,
                degree=deg,
                velocity=vel,
                accent=accent,
                slide_from_prev=slide_from_prev,
                slide_to_deg=slide_to_deg,
            )
        )
    total_steps = max(16, ((len(tokens) + 15) // 16) * 16)
    return events, total_steps


def groove_step_sec(
    step_idx: int,
    step_dur: float,
    role: str = "drums",
    groove: str = "raw_offbeat_push",
    swing: float = 0.16,
    humanize_ms: float = 3.5,
    rng: np.random.Generator | None = None,
) -> float:
    """
    Genre-aware micro-timing groove engine:
      - `raw_offbeat_push`: phase-locked kick/sub, +12..18ms MPC swing on odd 16ths,
        snappy offbeat push on hats/screech, organic phrasing humanize!
      - `mpc_56`: classic 56% MPC club shuffle
      - `dnb_2step`: tight two-step breakbeat pocket with ghost snare pull
      - `straight_tight`: crisp machine-tight EBM / Schranz pocket
    """
    t = step_idx * step_dur
    is_odd = (step_idx % 2 == 1)
    g = str(groove or "raw_offbeat_push").lower()

    if role in ("kick", "sub", "bass"):
        if role == "kick":
            return max(0.0, t)
        # Reverse bass / sub stays phase-locked to beat grid (micro +-0.25ms only)
        jit = 0.25 if rng is not None else 0.0
        return max(0.0, t + (float(np.clip(rng.normal(0.0, jit), -0.6, 0.6)) * 0.001 if jit > 0 else 0.0))

    if g == "straight_tight":
        sw_ratio = float(np.clip(swing * 0.35, 0.0, 0.10))
        pocket_ms = 0.0
        sigma_ms = min(1.5, humanize_ms * 0.3)
    elif g == "dnb_2step":
        sw_ratio = float(np.clip(swing * 0.65, 0.0, 0.18))
        pocket_ms = -2.2 if (step_idx % 16 in (4, 12)) else (3.5 if is_odd else 0.0)
        sigma_ms = min(2.8, humanize_ms * 0.45)
    elif g == "mpc_56":
        sw_ratio = float(np.clip(max(0.14, swing), 0.0, 0.26))
        pocket_ms = 3.2 if (step_idx % 4 == 2) else 0.5
        sigma_ms = min(3.2, humanize_ms * 0.48)
    else:  # raw_offbeat_push
        sw_ratio = float(np.clip(max(0.16, swing), 0.0, 0.26))
        if role == "clap":
            pocket_ms = -2.8 if (step_idx % 16 == 4) else 4.2
        elif role in ("hats", "drums"):
            pocket_ms = 5.5 if (step_idx % 4 == 2) else 1.5
        else:
            pocket_ms = 2.8 if (step_idx % 4 == 2) else 0.0
        sigma_ms = min(3.6, max(1.8, humanize_ms * 0.45))

    if is_odd:
        t += sw_ratio * step_dur
    t += pocket_ms * 0.001
    if rng is not None and sigma_ms > 0.0:
        t += float(np.clip(rng.normal(0.0, sigma_ms), -2.2 * sigma_ms, 2.2 * sigma_ms)) * 0.001
    return max(0.0, t)


def phrase_velocity_contour(local_bar: int, step: int, rng: np.random.Generator | None = None) -> float:
    """Organic 4-bar + 1-bar phrasing wave (+-18%) eliminating flat robotic velocity walls."""
    bar_wave = 0.84 + 0.22 * (0.5 - 0.5 * np.cos(2.0 * np.pi * (local_bar % 4) / 4.0))
    step_wave = 1.06 if (step % 4 == 2) else (0.94 if (step % 2 == 1) else 1.00)
    jit = float(rng.uniform(0.91, 1.09)) if rng is not None else 1.0
    return float(bar_wave * step_wave * jit)


def generate_seeded_motif(role: str, seed: int) -> List[str]:
    """Deterministic musical fallback motif when user omits `patterns:` in YAML."""
    rng = np.random.default_rng(seed + (101 if role == "anthem" else 37))
    if role == "anthem":
        pool = [
            ["7 - - 6 | 5 - 4 - | 3 - - 4 | 5 - - .", "7 - - 9 | 8 - 7 - | 6 - 7 - | 7 - - ."],
            ["7 - 5 - | 6 - 4 - | 5 - - 3 | 4 - - .", "7 - 9 - | 8 - 7 - | 6 - 7 - | 7 - - ."],
        ]
        return pool[int(rng.integers(0, len(pool)))]
    pool_hook = [
        ["0! . . 0 | . 5~6 . . | 0! . 3 . | . 6~7! . ."],
        ["0! . 0 . | . . 6~5 . | 0! . . 3 | . 5~7! . ."],
    ]
    return pool_hook[int(rng.integers(0, len(pool_hook)))]
