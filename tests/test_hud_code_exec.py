"""
CI Authenticity Guard: Literally executes EVERY emitted Long & Short HUD code_block
inside the standalone `synth_snippet.py` runtime namespace (ZERO hidden wrappers!).
"""
import importlib.util
import tempfile
from pathlib import Path
import numpy as np
import yaml

from engine.audio.code_gen import (
    build_verifiable_snippet,
    generate_canonical_code_block,
    validate_code_events_authenticity,
)


def test_all_hud_code_blocks_execute_verbatim_in_snippet():
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / "configs" / "tracks" / "0x001_neon_protocol.yaml").read_text(encoding="utf-8"))
    snippet_src = build_verifiable_snippet(cfg)

    with tempfile.TemporaryDirectory() as td:
        mod_name = "track_0x001_neon_protocol"
        sp = Path(td) / f"{mod_name}.py"
        sp.write_text(snippet_src, encoding="utf-8")
        spec = importlib.util.spec_from_file_location(mod_name, str(sp))
        mod = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        spec.loader.exec_module(mod)

        # Literal `from track_0x002_iron_signal import *` reproducibility check (ZERO manual mocks!)
        n_loop = int(mod.N_LOOP)
        base_ns = {k: v for k, v in vars(mod).items() if not k.startswith("_")}
        for req_sym in ("t", "saw_a", "saw_b", "kick", "sub", "hats", "clap", "ride", "perc", "pad", "stab", "acid", "acid_rev", "iron", "hoover", "fdn_tail", "drums", "n_vac", "bar_cut", "fade_out", "kick_2x", "turn_win", "ride_24"):
            assert req_sym in base_ns, f"Missing module-level export for `from {mod_name} import *`: {req_sym}"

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
                        assert len(ln) <= 62, f"HUD line too long ({len(ln)} chars) -> font shrink risk: {ln}"
                    ns = dict(base_ns)
                    ns["kick"] = base_ns["kick"].copy()
                    ns["sub"] = base_ns["sub"].copy()
                    ns["acid"] = base_ns["acid"].copy()
                    exec("\n".join(lines), ns)
                    assert ns["mix"].shape == (n_loop, 2), f"mix shape mismatch for {sec['name']} {ph}: {ns['mix'].shape}"
                    assert np.all(np.isfinite(ns["mix"]))
