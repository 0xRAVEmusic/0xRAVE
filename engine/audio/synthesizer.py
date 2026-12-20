"""
0xRAVE v6.0 Thin Audio Synthesis Router:
  - Configs with a `rack:` block route cleanly to the v6.0 Modular Rack Composer (`engine.audio.composer`).
  - Legacy v5 configs (e.g. `0x001 — NEON PROTOCOL`) route untouched to frozen `engine.audio.legacy_v5`
    for 100% zero-regression backwards compatibility.
"""
from pathlib import Path
from typing import Any, Dict
import yaml

from ..config_schema import validate_track_dict
from .legacy_v5 import (
    SR,
    TELEMETRY_FPS,
    _extract_telemetry,
    _format_chapter_name,
    build_default_short_sections,
    synthesize_track as _synthesize_legacy_v5,
)


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_track_config(config_path: Path, presets_dir: Path) -> Dict[str, Any]:
    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    preset_name = raw.get("preset") or raw.get("subgenre") or "berlin_dark"
    preset_file = Path(presets_dir) / f"{preset_name}.yaml"
    cfg: Dict[str, Any] = {}
    if preset_file.exists():
        cfg = yaml.safe_load(preset_file.read_text(encoding="utf-8")) or {}
    merged = _deep_merge(cfg, raw)
    return validate_track_dict(merged)


def is_v6_rack_config(cfg: Dict[str, Any]) -> bool:
    return bool(cfg.get("rack"))


def synthesize_track(
    config_path: Path,
    presets_dir: Path,
    out_dir: Path,
    render_short: bool = True,
    preview_bars: int | None = None,
    cfg_override: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    cfg = validate_track_dict(cfg_override) if cfg_override is not None else load_track_config(config_path, presets_dir)
    if is_v6_rack_config(cfg):
        from .composer.engine import render_rack_track
        return render_rack_track(
            cfg=cfg,
            out_dir=Path(out_dir),
            render_short=render_short,
            preview_bars=preview_bars,
        )
    return _synthesize_legacy_v5(
        config_path=config_path,
        presets_dir=presets_dir,
        out_dir=out_dir,
        render_short=render_short,
        preview_bars=preview_bars,
        cfg_override=cfg,
    )
