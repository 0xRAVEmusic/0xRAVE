"""
0xRAVE Parallel 5-Category System Architecture Audit (executed via Antigravity `run_workflow`).

Splits the entire 0xRAVE production system into 5 independent engineering subsystems and spawns
5 blind `research` agents (model='inherit') in parallel to score each subsystem 0.0-10.0 and
identify the exact architectural bottlenecks preventing 9.0+ flagship output.
"""
import json
from pathlib import Path

PROJECT_ROOT = Path(args.get("project_root", str(Path.cwd())))
RENDER_DIR = Path(args.get("render_dir", str(PROJECT_ROOT / "renders" / "0x001_neon_protocol_final")))
OUT_PATH = Path(args.get("out_path", str(PROJECT_ROOT / "docs" / "system_audit_report.json")))

AUDIT_SCHEMA = {
    "type": "object",
    "properties": {
        "subsystem_id": {"type": "string"},
        "subsystem_name": {"type": "string"},
        "score": {"type": "number", "minimum": 0.0, "maximum": 10.0},
        "subscores": {"type": "object"},
        "strengths": {"type": "array", "items": {"type": "string"}},
        "structural_bottlenecks": {"type": "array", "items": {"type": "string"}},
        "breakthrough_upgrades_for_9plus": {"type": "array", "items": {"type": "string"}},
        "files_inspected": {"type": "array", "items": {"type": "string"}},
        "verdict_note": {"type": "string"},
    },
    "required": [
        "subsystem_id",
        "subsystem_name",
        "score",
        "subscores",
        "strengths",
        "structural_bottlenecks",
        "breakthrough_upgrades_for_9plus",
        "files_inspected",
        "verdict_note",
    ],
}

ROOT_STR = str(PROJECT_ROOT)

AUDITS = [
    {
        "subsystem_id": "dsp_synthesis",
        "role": "DSP & Sound Synthesis Architect",
        "prompt": f"""You are an independent, ruthless Principal Audio DSP & Synthesizer Architect auditing the 0xRAVE Pure-Python Techno Synthesis Engine (0 DAW, 0 Samples).
You MUST read the actual source files inside `{ROOT_STR}` before scoring:
- `{ROOT_STR}\\engine\\audio\\dsp\\oscillators.py`
- `{ROOT_STR}\\engine\\audio\\dsp\\filters.py`
- `{ROOT_STR}\\engine\\audio\\dsp\\drums.py`
- `{ROOT_STR}\\engine\\audio\\dsp\\groove.py`
- `{ROOT_STR}\\engine\\audio\\synthesizer.py`
- `{ROOT_STR}\\configs\\tracks\\0x002_iron_signal.yaml`

Evaluate strictly out of 10.0 (9.0+ = flagship world-class hardware/commercial techno DSP parity in Python; 7.5-8.4 = strong solid indie DSP; <7.5 = toy/amateur).
Score subscores for: `oscillator_and_filter_topology`, `drum_and_percussion_realism`, `musical_composition_and_arrangement_expressiveness`, `groove_and_microtiming`, `pure_python_9plus_ceiling`.
CRITICAL QUESTION: What exact DSP/algorithmic upgrades (e.g., ZDF/TPT 4-pole ladder filter with per-sample nonlinear feedback instead of block-32 biquad, physical-modeling percussion / modal resonators, true sample-accurate automation, polyphonic voice architecture, convolution/algorithmic spatial design, motif/variation generators) are REQUIRED for this pure-Python engine to reliably hit 9.0–9.5/10 against professional Berlin techno productions?
Cite exact file paths & line numbers. Return valid JSON matching the schema.""",
    },
    {
        "subsystem_id": "mixing_mastering",
        "role": "Mixing, Mastering & Audio QC Architect",
        "prompt": f"""You are an independent, ruthless Mastering & Audio Systems Engineer auditing the 0xRAVE Mixing, Sidechain, Mastering & Automated QC Subsystem.
You MUST read the actual source files inside `{ROOT_STR}` before scoring:
- `{ROOT_STR}\\engine\\audio\\mastering.py`
- `{ROOT_STR}\\engine\\audio\\qc.py`
- `{ROOT_STR}\\engine\\audio\\synthesizer.py` (especially buses, sidechain, reverb/delay, macro_ride, mastering handoff)
- `{str(RENDER_DIR)}\\jury_packet\\audio_analysis.json`

Evaluate strictly out of 10.0 (9.0+ = commercial Berlin club mastering grade, consistent -9.0 LUFS / <= -1.0 dBTP / effortless punch & translation).
Score subscores for: `gain_staging_and_bus_architecture`, `sidechain_and_low_end_control`, `loudness_crest_and_true_peak`, `spectral_and_stereo_imaging`, `automated_qc_gate_rigor`.
Identify every structural architectural flaw (e.g. static EQ vs adaptive/multiband dynamics, fixed macro_ride vs true bus automation, reverb/delay topology, Short vs Long mastering parity, QC blind spots) and list concrete breakthrough engineering upgrades for 9.2+.
Cite exact file paths & line numbers. Return valid JSON matching the schema.""",
    },
    {
        "subsystem_id": "visual_gpu_hud",
        "role": "Real-Time 3D GLSL & Broadcast HUD Architect",
        "prompt": f"""You are an independent, ruthless Real-Time Graphics / GLSL Shader & Motion-Design Systems Architect auditing the 0xRAVE Visual & HUD Engine.
You MUST read the actual source files inside `{ROOT_STR}` before scoring:
- `{ROOT_STR}\\engine\\visual\\renderer.py`
- `{ROOT_STR}\\engine\\visual\\hud.py`
- `{ROOT_STR}\\engine\\visual\\biome_guard.py`
- `{ROOT_STR}\\engine\\visual\\shaders\\raymarch_warehouse.glsl`
- Check the list of other shaders in `{ROOT_STR}\\engine\\visual\\shaders\\`

Evaluate strictly out of 10.0 (9.0+ = broadcast-grade 60fps audio-reactive GPU cinema + zero-defect mobile/desktop HUD).
Score subscores for: `glsl_rendering_architecture`, `audio_reactivity_and_pacing`, `hud_compositing_and_typography`, `short_9x16_safe_zone_engineering`, `anti_template_biome_diversity`.
Identify deep architectural limits (e.g., 20fps HUD redraw throttling `i % 3 == 0` vs smooth 60fps GPU-rendered overlays, single-pass shader vs multi-pass bloom/post-FX FBO pipeline, camera choreography, shader uniform expressiveness, 7-biome consistency) and specify exact upgrades for 9.2+.
Cite exact file paths & line numbers. Return valid JSON matching the schema.""",
    },
    {
        "subsystem_id": "authenticity_jury_shield",
        "role": "Code Authenticity, Jury & Policy Architect",
        "prompt": f"""You are an independent, ruthless Creative-Coding Authenticity, Automated Evaluation & YouTube YPP Policy Architect auditing the 0xRAVE Authenticity & Blind-Jury Subsystem.
You MUST read the actual source files inside `{ROOT_STR}` before scoring:
- `{ROOT_STR}\\engine\\audio\\code_gen.py`
- `{ROOT_STR}\\engine\\jury\\rubric.py`
- `{ROOT_STR}\\engine\\jury\\evidence.py`
- `{ROOT_STR}\\engine\\jury\\run_blind_jury.py`
- `{ROOT_STR}\\docs\\PRODUCTION_STANDARDS.md`

Evaluate strictly out of 10.0 (9.0+ = airtight 'real executable code' provenance, zero template/YPP repetitious-content risk, ironclad blind evaluation).
Score subscores for: `code_to_audio_provenance`, `hud_telemetry_truthfulness`, `blind_jury_methodology`, `youtube_policy_and_anti_slop_resilience`, `reproducibility_and_verification`.
CRITICAL QUESTION: Currently `code_gen.py` generates simplified display snippets rather than executing/introspecting the actual live synthesis graph. What architectural upgrades make the code-to-audio proof 100% undeniable (9.5+) and eliminate any chance of code-vs-audio drift or YouTube Inauthentic Content flags?
Cite exact file paths & line numbers. Return valid JSON matching the schema.""",
    },
    {
        "subsystem_id": "packaging_pipeline_ops",
        "role": "Viral Packaging, Catalog & Pipeline Architect",
        "prompt": f"""You are an independent, ruthless Content-Growth Systems & Production-Pipeline Architect auditing the 0xRAVE Packaging, Catalog & CLI Operations Subsystem.
You MUST read the actual source files inside `{ROOT_STR}` before scoring:
- `{ROOT_STR}\\engine\\packaging\\thumbnail.py`
- `{ROOT_STR}\\engine\\packaging\\metadata.py`
- `{ROOT_STR}\\engine\\catalog.py`
- `{ROOT_STR}\\engine\\cli.py`
- `{ROOT_STR}\\configs\\tracks\\0x002_iron_signal.yaml`
- `{ROOT_STR}\\configs\\presets\\berlin_dark.yaml`

Evaluate strictly out of 10.0 (9.0+ = scalable global daily Long+Short factory with high mobile CTR, zero template fatigue, clean ops & testing).
Score subscores for: `thumbnail_ctr_system`, `metadata_and_cross_platform_hooks`, `short_form_retention_architecture`, `catalog_diversity_and_config_design`, `pipeline_ops_speed_and_reliability`.
Identify structural bottlenecks (e.g., hardcoded thumbnail templates vs dynamic layout/theme system, config schema validation, caching audio vs video for faster iteration, automated regression tests) and propose concrete 9.2+ architectural upgrades.
Cite exact file paths & line numbers. Return valid JSON matching the schema.""",
    },
]

phase("1. Parallel 5-Subsystem System Architecture Audit (model=inherit)")
log("Launching 5 independent system architects in parallel across all 0xRAVE subsystems...")
results = await parallel(
    AUDITS,
    lambda job: agent(
        job["prompt"],
        schema=AUDIT_SCHEMA,
        role=job["role"],
        type_name="research",
        model="inherit",
    ),
)

phase("2. Aggregate System Scorecard")
weights = {
    "dsp_synthesis": 0.30,
    "mixing_mastering": 0.25,
    "visual_gpu_hud": 0.20,
    "authenticity_jury_shield": 0.15,
    "packaging_pipeline_ops": 0.10,
}
weighted = sum(float(r["score"]) * weights.get(r["subsystem_id"], 0.2) for r in results)
summary = {
    "system_weighted_score": round(weighted, 2),
    "scores": {r["subsystem_id"]: r["score"] for r in results},
    "subsystems": results,
}
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
OUT_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
log(f"SYSTEM AUDIT COMPLETE | Weighted Score: {summary['system_weighted_score']}/10 | Scores: {summary['scores']}")
print(json.dumps(summary, indent=2, ensure_ascii=False))
