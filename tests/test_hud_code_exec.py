"""
CI Authenticity Guard: Literally executes EVERY emitted Long & Short HUD code_block
inside the standalone `synth_snippet.py` runtime namespace (ZERO hidden wrappers!)
for BOTH frozen v5 legacy tracks (0x001) AND v6 Modular Rack tracks (0x002+).
"""
import importlib.util
import tempfile
import time
from pathlib import Path
import numpy as np
import pytest

from engine.audio.synthesizer import load_track_config
from engine.audio.code_gen import (
    build_verifiable_snippet,
    generate_canonical_code_block,
)
from engine.audio.composer.code_exporter import (
    build_rack_hud_events,
    export_rack_standalone_script,
)
from engine.audio.composer.timeline import build_timeline


def _verify_v5_legacy_track(ty: Path, cfg: dict) -> None:
    snippet_src = build_verifiable_snippet(cfg)
    tid = str(cfg["track_id"]).lower()
    slug = f"{tid}_{str(cfg['title']).lower().replace(' ', '_')}"

    with tempfile.TemporaryDirectory() as td:
        mod_name = f"track_{slug}"
        sp = Path(td) / f"{mod_name}.py"
        sp.write_text(snippet_src, encoding="utf-8")
        spec = importlib.util.spec_from_file_location(mod_name, str(sp))
        mod = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        spec.loader.exec_module(mod)

        n_loop = int(mod.N_LOOP)
        base_ns = {k: v for k, v in vars(mod).items() if not k.startswith("_")}
        for req_sym in (
            "t", "saw_a", "saw_b", "kick", "sub", "hats", "clap", "ride", "perc",
            "pad", "stab", "acid", "acid_rev", "iron", "hoover", "fdn_tail", "drums",
            "n_vac", "bar_cut", "fade_out", "kick_2x", "turn_win", "ride_24",
        ):
            assert req_sym in base_ns, f"[{ty.name}] Missing module-level export for `from {mod_name} import *`: {req_sym}"

        for is_short, secs in ((False, cfg["sections"]), (True, cfg["short_sections"])):
            for sec in secs:
                layers = sorted(sec.get("layers", []))
                c0, c1 = int(sec["cutoff_start"]), int(sec["cutoff_end"])
                c_mid = int(round((c0 * c1) ** 0.5))
                phases = ("A", "A2", "B", "B2", "C", "C2") if not is_short else ("A", "B")
                for ph in phases:
                    lines = generate_canonical_code_block(
                        sec, cfg, layers, is_short=is_short, sub_phase=ph,
                        split_cut=c_mid, c_start_override=c0, c_end_override=c_mid if ph == "A" else c1,
                    )
                    for ln in lines:
                        assert len(ln) <= 62, f"[{ty.name}] HUD line too long ({len(ln)} chars) -> font shrink risk: {ln}"
                    ns = dict(base_ns)
                    ns["kick"] = base_ns["kick"].copy()
                    ns["sub"] = base_ns["sub"].copy()
                    ns["acid"] = base_ns["acid"].copy()
                    exec("\n".join(lines), ns)
                    assert ns["mix"].shape == (n_loop, 2), f"[{ty.name}] mix shape mismatch for {sec['name']} {ph}: {ns['mix'].shape}"
                    assert np.all(np.isfinite(ns["mix"]))


def _verify_v6_rack_track(ty: Path, cfg: dict) -> None:
    snippet_src = export_rack_standalone_script(cfg)
    tid = str(cfg["track_id"]).lower()
    slug = f"{tid}_{str(cfg['title']).lower().replace(' ', '_')}"

    with tempfile.TemporaryDirectory() as td:
        mod_name = f"track_{slug}"
        sp = Path(td) / f"{mod_name}.py"
        sp.write_text(snippet_src, encoding="utf-8")

        # PEP 562 lazy import must be instant (< 1.5s) and NEVER burn CPU on import!
        t0 = time.perf_counter()
        spec = importlib.util.spec_from_file_location(mod_name, str(sp))
        mod = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        spec.loader.exec_module(mod)
        import_dt = time.perf_counter() - t0
        assert import_dt < 1.5, f"[{ty.name}] Lazy import took too long ({import_dt:.2f}s)"

        # Write live HUD events next to the standalone module so verify_hud_symbols() also asserts
        # sequential-vs-fresh np.allclose(m_fresh, m_seq) parity across ALL Long & Short events!
        import json as _json
        for is_short, fname in ((False, "code_events_long.json"), (True, "code_events_short.json")):
            sec_key = "short_sections" if is_short else "sections"
            tl_v = build_timeline(cfg[sec_key], bpm=float(cfg["bpm"]), is_short=is_short)[0]
            evs_v = build_rack_hud_events(cfg, tl_v, cfg["rack"], is_short=is_short)
            (Path(td) / fname).write_text(_json.dumps({"events": evs_v}), encoding="utf-8")

        # Built-in verify_hud_symbols() returns count of verified blocks (>= 1) and asserts np.allclose(m_fresh, m_seq)
        assert mod.verify_hud_symbols() >= 1

        # Materialize lazy exports as `from track_<slug> import *` would
        base_ns = {name: getattr(mod, name) for name in mod.__all__}
        n_loop = int(mod.N_LOOP)

        for is_short in (False, True):
            sec_key = "short_sections" if is_short else "sections"
            tl = build_timeline(cfg[sec_key], bpm=float(cfg["bpm"]), is_short=is_short)[0]
            events = build_rack_hud_events(cfg, tl, cfg["rack"], is_short=is_short)
            assert events, f"[{ty.name}] No HUD events generated for is_short={is_short}"
            for ev in events:
                lines = ev.get("code_block") or [ev.get("code_line", "")]
                for ln in lines:
                    assert len(ln) <= 56, f"[{ty.name}] v6 HUD line exceeds 56 chars ({len(ln)}): {ln}"
                assert ev.get("dsp_note"), f"[{ty.name}] Missing educational dsp_note on {ev.get('section')}"
                ns = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in base_ns.items()}
                exec("\n".join(lines), ns)
                assert "mix" in ns, f"[{ty.name}] HUD block did not assign `mix`: {lines}"
                assert ns["mix"].shape == (n_loop, 2), f"[{ty.name}] mix shape mismatch: {ns['mix'].shape}"
                assert np.all(np.isfinite(ns["mix"]))


ROOT = Path(__file__).resolve().parents[1]
TRACK_YAMLS = sorted((ROOT / "configs" / "tracks").glob("*.yaml"))


def test_track_configs_exist():
    assert TRACK_YAMLS, "No track YAML configs found under configs/tracks/"


# Her parça ayrı test: `-k 0x003` ile tek parça, ayrı süreçlerle paralel çalıştırılabilir.
@pytest.mark.parametrize("ty", TRACK_YAMLS, ids=lambda p: p.stem)
def test_all_hud_code_blocks_execute_verbatim_in_snippet(ty):
    cfg = load_track_config(ty, ROOT / "configs" / "presets")
    if cfg.get("rack"):
        _verify_v6_rack_track(ty, cfg)
    else:
        _verify_v5_legacy_track(ty, cfg)
