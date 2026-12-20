"""
0xRAVE v6.0 Pluggable DSP Rack Module Registry & Base Contract.
Every instrument/FX module in `engine/audio/rack/` is a small self-contained unit owning:
  - `render(ctx, params, section, n_samples)` -> real 48 kHz stereo NumPy/Numba audio
  - `hud_expr(slot_name, params, sec_ctx)`    -> 1:1 literal Python HUD expression (<= 54 chars!)
  - `dsp_note(params)`                        -> 1-line educational DSP annotation for HUD & YPP
  - `standalone_code()`                       -> real Python DSP function source exported to `tracks/track_0xNNN.py`
"""
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np


@dataclass
class RenderContext:
    sr: int
    bpm: float
    key: str
    scale: str
    root_f1: float
    bass_scale: List[float]
    lead_scale: List[float]
    step_dur: float
    beat_dur: float
    bar_dur: float
    swing: float
    humanize_ms: float
    seed: int
    patterns: Dict[str, Any]
    rng: np.random.Generator
    is_short: bool = False


@dataclass
class SectionRenderContext:
    name: str
    start_bar: int
    n_bars: int
    start_sample: int
    end_sample: int
    energy: float
    cutoff_start: float
    cutoff_end: float
    res_q: float
    active_slots: List[str]
    vacuum_beats: int = 0
    cutout_bar: Optional[int] = None
    cutout_bars: int = 1
    fakeout_bar: Optional[int] = None
    kick_switch_after: Optional[int] = None
    hpf_sweep: Any = False
    riser_last_bars: int = 0
    fade_last_bars: int = 0
    is_drop: bool = False
    is_drop2: bool = False
    is_break: bool = False
    is_build: bool = False
    is_outro: bool = False
    sub_phase: str = "A"
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ModuleOutput:
    audio: np.ndarray                             # (n_samples, 2) float64
    reverb_send: Optional[np.ndarray] = None      # optional stereo send
    delay_send: Optional[np.ndarray] = None       # optional stereo send
    kick_triggers: List[int] = field(default_factory=list)   # sample indices triggering sidechain
    step_mask: Optional[np.ndarray] = None        # (n_bars, 16) uint8 active trigger mask for HUD SEQ


class RackModule:
    name: str = ""
    role: str = "synth"          # kick | bass | drums | hook | anthem | break | fx
    default_label: str = "SYNTH"
    sidechain_duck: float = 0.72 # default sidechain depth for this module
    mix_gain: float = 1.0

    def render(
        self,
        ctx: RenderContext,
        params: Dict[str, Any],
        sec: SectionRenderContext,
        n_samples: int,
    ) -> ModuleOutput:
        raise NotImplementedError

    def hud_expr(
        self,
        slot_name: str,
        params: Dict[str, Any],
        sec: SectionRenderContext,
    ) -> str:
        return f"{slot_name} = {self.name}()"

    def dsp_note(self, params: Dict[str, Any]) -> str:
        return f"{self.name}: pure Python 48kHz NumPy/Numba DSP"

    def standalone_code(self) -> str:
        return ""


_REGISTRY: Dict[str, RackModule] = {}


def register_module(mod: RackModule) -> RackModule:
    if not mod.name:
        raise ValueError("RackModule must define a non-empty `name`")
    _REGISTRY[mod.name] = mod
    return mod


def get_module(name: str) -> RackModule:
    if not _REGISTRY:
        # Auto-discover built-in rack modules on first access
        from .. import rack  # noqa: F401
    if name not in _REGISTRY:
        raise KeyError(f"Unknown v6 rack module {name!r}. Available: {sorted(_REGISTRY.keys())}")
    return _REGISTRY[name]


def list_modules() -> List[str]:
    if not _REGISTRY:
        from .. import rack  # noqa: F401
    return sorted(_REGISTRY.keys())
