"""
0xRAVE v5.5 LRU Shader Biome Rotation & Uniform Contract Guard:
  - True Least-Recently-Used (LRU) rotation across ALL 7 biomes (fixes first-fit starvation of biomes 4-6!)
  - Filters catalog history strictly to approved/published/awaiting tracks ordered chronologically
  - Validates Tier-1 GLSL uniform contract (u_cam_z, u_beat_phase, u_energy, u_center_offset, u_accent, u_secondary)
"""
from pathlib import Path
from typing import List, Tuple
from ..catalog import CatalogDB

ALL_BIOMES: List[str] = [
    "raymarch_warehouse",
    "acid_laser_core",
    "brutalist_matrix",
    "lissajous_crt",
    "voronoi_plasma",
    "particle_tunnel",
    "cyber_grid_terrain",
    "turan_steppe_canyon",
    "night_highway",
]

REQUIRED_UNIFORMS = ("u_res", "u_cam_z", "u_beat_phase", "u_energy", "u_center_offset", "u_accent", "u_secondary", "u_fft")


def validate_shader_contract(shader_path: Path) -> List[str]:
    """Return list of missing Tier-1 uniform declarations in a GLSL fragment shader."""
    src = Path(shader_path).read_text(encoding="utf-8")
    return [u for u in REQUIRED_UNIFORMS if u not in src]


def enforce_biome_rotation(
    requested_biome: str,
    track_id: str,
    db_path: Path,
    shaders_dir: Path,
    window: int = 3,
) -> Tuple[str, bool]:
    available = [
        b for b in ALL_BIOMES
        if (Path(shaders_dir) / f"{b}.glsl").exists()
        and not validate_shader_contract(Path(shaders_dir) / f"{b}.glsl")
    ]
    if not available:
        available = [b for b in ALL_BIOMES if (Path(shaders_dir) / f"{b}.glsl").exists()]
    if not available:
        return requested_biome, False

    history_biomes: List[str] = []
    if Path(db_path).exists():
        db = CatalogDB(Path(db_path))
        others = [
            r for r in db.list_tracks(order_by="created_at DESC")
            if r["track_id"] != track_id and r.get("status") in ("approved", "published", "awaiting_jury")
        ]
        history_biomes = [r["shader_biome"] for r in others]

    recent_biomes = history_biomes[:window]
    if requested_biome in available and requested_biome not in recent_biomes:
        return requested_biome, False

    # True LRU selection: pick the biome used least recently (never-used biomes rank first!)
    def _recency_rank(b: str) -> int:
        try:
            return history_biomes.index(b)
        except ValueError:
            return 10**6  # Never used -> highest priority!

    lru_sorted = sorted(available, key=_recency_rank, reverse=True)
    for candidate in lru_sorted:
        if candidate not in recent_biomes:
            return candidate, True

    return lru_sorted[0], True
