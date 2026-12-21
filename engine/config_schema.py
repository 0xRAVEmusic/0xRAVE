"""
0xRAVE v5.5 Pydantic v2 Track & Preset Config Schema Validation.
Validates BPM, keys/scales (including aeolian), 16/32-step patterns, hex colors,
presets, and auto-derives exact short_drop_sec BEFORE rendering starts!
"""
from typing import Any, Dict, List, Optional
import re
from pydantic import BaseModel, Field, field_validator, model_validator

VALID_KEYS = {"C", "C#", "Db", "D", "D#", "Eb", "E", "F", "F#", "Gb", "G", "G#", "Ab", "A", "A#", "Bb", "B"}
VALID_SCALES = {"minor", "aeolian", "phrygian", "harmonic_minor", "dorian", "locrian"}
VALID_SUBGENRES = {
    "berlin_dark", "neon_acid_rave", "industrial_hard", "cyberpunk_ebm", "hypnotic_melodic",
    "raw_gym_hardstyle", "schranz", "neurofunk_dnb", "phonk_techno", "steppe_ethno_rave",
}
HEX_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")


class AcidConfig(BaseModel):
    drive: float = Field(default=2.2, ge=0.5, le=6.0)
    square_mix: float = Field(default=0.18, ge=0.0, le=1.0)
    pattern: List[int] = Field(default_factory=lambda: [1,0,1,0,0,1,0,0,1,0,0,1,0,1,0,0])
    notes: List[int] = Field(default_factory=lambda: [0,0,1,0,0,0,0,0,4,0,0,1,0,0,0,0])
    slides: List[int] = Field(default_factory=lambda: [0,0,1,0,0,0,0,0,0,0,0,1,0,1,0,0])
    accents: List[int] = Field(default_factory=lambda: [1,0,1,0,0,0,0,0,1,0,0,1,0,0,0,0])
    pattern_b: Optional[List[int]] = None
    notes_b: Optional[List[int]] = None
    slides_b: Optional[List[int]] = None
    accents_b: Optional[List[int]] = None

    @field_validator("pattern", "notes", "slides", "accents", "pattern_b", "notes_b", "slides_b", "accents_b")
    @classmethod
    def check_step_len(cls, v: Optional[List[int]]) -> Optional[List[int]]:
        if v is not None and len(v) not in (16, 32, 64):
            raise ValueError(f"Acid step array must be length 16, 32, or 64, got {len(v)}")
        return v


class SectionConfig(BaseModel):
    model_config = {"extra": "allow"}
    name: str
    chapter_label: Optional[str] = None
    bars: int = Field(ge=1, le=64)
    layers: List[str] = Field(default_factory=list)
    use: Optional[List[str]] = None
    energy: float = Field(default=0.9, ge=0.1, le=1.35)
    cutoff_start: float = Field(default=800.0, ge=80.0, le=16000.0)
    cutoff_end: float = Field(default=1600.0, ge=80.0, le=16000.0)
    cutoff: Optional[List[float]] = None
    res_q: float = Field(default=4.2, ge=0.7, le=14.0)
    snare_roll: bool = False
    industrial_fill: bool = False
    fill_bars: Optional[int] = None
    mute_kick_last_bars: int = Field(default=0, ge=0, le=8)
    riser: bool = False
    riser_last_bars: int = Field(default=0, ge=0, le=8)
    hpf_sweep: Any = False
    vacuum_last_beats: int = Field(default=0, ge=0, le=8)
    vacuum_beats: int = Field(default=0, ge=0, le=8)
    crash_in: bool = False
    kick_fakeout_bar: Optional[int] = None
    fakeout_bar: Optional[int] = None
    cutout_bar: Optional[int] = None
    cutout_bars: int = Field(default=1, ge=1, le=4)
    kick_switch_after: Optional[int] = None
    fade_last_bars: int = Field(default=0, ge=0, le=16)
    short_turnaround_bar: Optional[int] = None
    seamless_loop: bool = False
    code_block: Optional[List[str]] = None

    @model_validator(mode="after")
    def normalize_v6_aliases(self) -> "SectionConfig":
        if self.use and not self.layers:
            self.layers = list(self.use)
        elif self.layers and not self.use:
            self.use = list(self.layers)
        if self.cutoff and len(self.cutoff) >= 2:
            self.cutoff_start = float(self.cutoff[0])
            self.cutoff_end = float(self.cutoff[1])
        if self.vacuum_beats and not self.vacuum_last_beats:
            self.vacuum_last_beats = int(self.vacuum_beats)
        if self.fakeout_bar is not None and self.kick_fakeout_bar is None:
            self.kick_fakeout_bar = int(self.fakeout_bar)
        return self


class TrackConfig(BaseModel):
    model_config = {"extra": "allow"}
    track_id: str = Field(min_length=3)
    title: str = Field(min_length=2)
    preset: Optional[str] = None
    subgenre: str = "berlin_dark"
    bpm: float = Field(ge=90.0, le=195.0)
    key: str = "F"
    scale: str = "phrygian"
    swing: float = Field(default=0.09, ge=0.0, le=0.35)
    humanize_ms: float = Field(default=3.0, ge=0.0, le=15.0)
    seed: int = 2002
    kick_style: str = "berlin"
    hat_style: str = "909"
    shader_biome: str = "raymarch_warehouse"
    accent_hex: str = "#FF2244"
    secondary_hex: str = "#FF6A1A"
    target_lufs: float = Field(default=-9.1, ge=-12.0, le=-7.5)
    rumble_level: float = Field(default=0.27, ge=0.0, le=1.0)
    reverb_lp: float = Field(default=6000.0, ge=800.0, le=16000.0)
    reverb_mix: float = Field(default=0.34, ge=0.0, le=1.0)
    delay_mix: float = Field(default=0.38, ge=0.0, le=1.0)
    sidechain_depth: float = Field(default=0.86, ge=0.0, le=0.98)
    perc_pulses: int = Field(default=5, ge=1, le=15)
    sonic_tag_youtube: bool = True
    short_drop_sec: Optional[float] = None
    short_hook_title: Optional[str] = None
    short_build_title: Optional[str] = None
    short_drop_title: Optional[str] = None
    short_climax_title: Optional[str] = None
    short_platform: str = "yt_shorts"
    github_repo_url: str = "https://github.com/0xRAVEmusic/0xRAVE"
    technical_note: Optional[str] = None
    engineering_note: Optional[str] = None
    camera_archetype: Optional[str] = None
    thumb_headline_a: Optional[List[str]] = None
    thumb_headline_b: Optional[List[str]] = None
    extra_tags: Optional[List[str]] = None
    yt_title_override: Optional[str] = None
    yt_short_title_override: Optional[str] = None
    pinned_comment_long: Optional[str] = None
    pinned_comment_short: Optional[str] = None
    tiktok_caption_override: Optional[str] = None
    reels_caption_override: Optional[str] = None
    # v6.0 Modular Rack (Patch-Bay) First-Class Config Blocks
    rack: Optional[Dict[str, Any]] = None
    patterns: Optional[Dict[str, Any]] = None
    mastering: Optional[Dict[str, Any]] = None
    visual: Optional[Dict[str, Any]] = None
    chord_degrees: List[int] = Field(default_factory=lambda: [0, 1, 0, 4])
    acid: AcidConfig = Field(default_factory=AcidConfig)
    lead_pattern: List[int] = Field(default_factory=lambda: [1,0,0,1,0,0,1,0,0,1,0,0,1,0,1,0])
    lead_degrees: List[int] = Field(default_factory=lambda: [0,0,0,1,0,0,4,0,0,3,0,0,1,0,0,0])
    lead_degrees_b: List[int] = Field(default_factory=lambda: [7,0,0,8,0,0,7,0,0,5,0,0,4,0,1,0])
    sections: List[SectionConfig] = Field(min_length=1)
    short_sections: Optional[List[SectionConfig]] = None

    @field_validator("key")
    @classmethod
    def check_key(cls, v: str) -> str:
        if v not in VALID_KEYS:
            raise ValueError(f"Invalid musical key {v!r}; expected one of {sorted(VALID_KEYS)}")
        return v

    @field_validator("scale")
    @classmethod
    def check_scale(cls, v: str) -> str:
        if v not in VALID_SCALES:
            raise ValueError(f"Invalid scale {v!r}; expected one of {sorted(VALID_SCALES)}")
        return v

    @field_validator("subgenre")
    @classmethod
    def check_subgenre(cls, v: str) -> str:
        if v not in VALID_SUBGENRES:
            raise ValueError(f"Invalid subgenre {v!r}; expected one of {sorted(VALID_SUBGENRES)}")
        return v

    @field_validator("accent_hex", "secondary_hex")
    @classmethod
    def check_hex(cls, v: str) -> str:
        if not HEX_RE.match(v):
            raise ValueError(f"Invalid hex color {v!r}; expected #RRGGBB")
        return v

    @model_validator(mode="after")
    def compute_derived_fields(self) -> "TrackConfig":
        # Sync v6 visual & mastering top-level conveniences so downstream renderer/metadata stay seamless
        if self.visual:
            if self.visual.get("biome"):
                self.shader_biome = str(self.visual["biome"])
            pal = self.visual.get("palette")
            if isinstance(pal, list) and len(pal) >= 2:
                self.accent_hex = str(pal[0])
                self.secondary_hex = str(pal[1])
        if self.mastering and self.mastering.get("target_lufs") is not None:
            self.target_lufs = float(self.mastering["target_lufs"])
        # Always compute exact short_drop_sec from short_sections when present!
        if self.short_sections:
            bar_dur = (60.0 / self.bpm) * 4.0
            acc = 0.0
            for s in self.short_sections:
                if "drop" in s.name.lower() or "layer_04" in s.name.lower() or s.energy >= 0.99:
                    self.short_drop_sec = round(acc, 2)
                    break
                acc += s.bars * bar_dur
        return self


def validate_track_dict(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Validate merged preset+track dictionary via Pydantic v2 and return clean normalized dict."""
    model = TrackConfig.model_validate(cfg)
    return model.model_dump()
