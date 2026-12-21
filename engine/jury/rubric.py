from typing import Any, Dict, List

# =============================================================================
# 0xRAVE DOUBLE-GATE BLIND JURY STANDARDS (Zero-Defect 8.0+ Edition)
# =============================================================================
PASS_AVG_THRESHOLD = 8.0        # Weighted average required for PUBLISH (zero-defect 8.0+)
MIN_CATEGORY_FLOOR = 7.5        # No single category may fall below 7.5
AUTHENTICITY_VETO_FLOOR = 8.0   # Category 5 (Anti-Slop / Policy) hard veto floor
REJECT_AVG_THRESHOLD = 7.0      # Below 7.0 -> Immediate REJECT (discard, don't waste revisions)
AUTHENTICITY_HARD_REJECT = 6.5  # Below 6.5 on authenticity -> Immediate REJECT
MAX_REVISIONS = None            # Unlimited iterative improvement until zero-defect 8.0+ PUBLISH!

CRITIC_CATEGORIES: List[Dict[str, Any]] = [
    {
        "id": "audio_engineer",
        "role": "Blind Audio & Mastering Critic",
        "weight": 0.25,
        "target_module": "audio",
        "focus": (
            "Kick-bass separation, mono sub-bass (<120Hz) phase tightness, low-mid mud vs clarity, "
            "high-end sizzle vs harshness, loudness/true-peak headroom, stereo imaging, transition cleanliness, "
            "and zero clicks/distortion artifacts in BOTH Long and Short masters."
        ),
        "evidence_keys": ["long_audio_mp3", "short_audio_wav", "audio_analysis_json"],
    },
    {
        "id": "ar_dj",
        "role": "Blind Underground A&R & DJ Critic",
        "weight": 0.30,
        "target_module": "audio",
        "focus": (
            "Pure musical impact, groove/swing feel (non-robotic), drop explosiveness, tension & release, "
            "melodic/acid memorability, club playability, energy arc across sections, and genuine musical "
            "distinctiveness compared to recent catalog tracks."
        ),
        "evidence_keys": ["long_audio_mp3", "short_audio_wav", "audio_analysis_json", "catalog_history_json"],
    },
    {
        "id": "art_director",
        "role": "Blind Visual, HUD & Thumbnail Critic",
        "weight": 0.20,
        "target_module": "visual",
        "focus": (
            "GLSL visual craftsmanship & depth, color harmony & contrast, live code HUD typography & readability, "
            "strict 9:16 Short safe-zone compliance (bottom 25% & right 15% completely unobstructed), "
            "and mobile clickability of thumb_A.png and thumb_B.png (zero text clipping or cluttered overlap)."
        ),
        "evidence_keys": ["long_frames", "short_frames", "thumb_a_png", "thumb_b_png"],
    },
    {
        "id": "growth_strategist",
        "role": "Blind Viral Growth & Packaging Critic",
        "weight": 0.15,
        "target_module": "packaging",
        "focus": (
            "First 2-second scroll-stop hook in the 9:16 Short, layer-by-layer curiosity escalation into the drop, "
            "English global title-thumbnail synergy, chapter structure, TikTok/Reels/Shorts caption punchiness, "
            "and overall CTR + AVD retention potential against top global electronic channels."
        ),
        "evidence_keys": [
            "short_audio_wav", "short_frames", "thumb_a_png", "thumb_b_png",
            "publish_meta_json", "chapters_txt",
        ],
    },
    {
        "id": "authenticity_shield",
        "role": "Blind Authenticity & Policy Critic",
        "weight": 0.10,
        "target_module": "authenticity",
        "veto": True,
        "focus": (
            "YouTube Inauthentic/Repetitious Content risk, visual & structural freshness vs last 5 catalog tracks, "
            "100% alignment between displayed Python DSP code and actual audio events (zero 'fake code' vibe), "
            "unique non-templated description/metadata, and clear differentiation from generic AI-slop music channels."
        ),
        "evidence_keys": [
            "long_audio_mp3", "short_audio_wav", "audio_analysis_json",
            "long_frames", "short_frames", "code_events_long_json", "code_events_short_json",
            "synth_snippet_py", "publish_meta_json", "catalog_history_json",
        ],
    },
]

# Strict JSON Schema enforced by run_workflow agent(..., schema=CRITIC_RESULT_SCHEMA)
CRITIC_RESULT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": [
        "category_id",
        "score",
        "subscores",
        "evidence_cited",
        "critical_issues",
        "actionable_fixes",
        "verdict_note",
    ],
    "properties": {
        "category_id": {"type": "string"},
        "score": {"type": "number", "minimum": 0.0, "maximum": 10.0},
        "subscores": {
            "type": "object",
            "additionalProperties": {"type": "number"},
        },
        "evidence_cited": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 2,
        },
        "critical_issues": {
            "type": "array",
            "items": {"type": "string"},
        },
        "actionable_fixes": {
            "type": "array",
            "items": {"type": "string"},
        },
        "verdict_note": {"type": "string"},
    },
}

ANTI_INFLATION_CALIBRATION = """
SCORING CALIBRATION (STRICT ANTI-INFLATION RUBRIC — GLOBAL CODE-TO-TECHNO BENCHMARK):
You are an independent, ruthless, blind evaluator. You do NOT know who made this track and you owe them zero politeness.
- 9.0 – 10.0: Benchmark-setting flagship for the global Code-to-Techno / Rave lane. Instant replay/click/share magnet with exceptional polish.
- 8.0 – 8.9:  Publish-ready zero-defect quality. Clean, tight, distinctive, and free of glaring audio/visual/HUD/code defects; only minor polish or taste preferences remain.
- 7.0 – 7.9:  Solid foundation but has 1–2 noticeable flaws, mix mud/harshness, visual/HUD blemishes, or weak hook/drop. Needs targeted revision.
- 6.0 – 6.9:  Amateurish, repetitive, weak energy, or visibly sloppy. Reject or major rework.
- < 6.0:      Broken, harsh, unreadable, or spammy/inauthentic.

MANDATORY RULES:
1. You MUST inspect EVERY file listed in your Evidence Packet using `read_file` before scoring.
2. NEVER give >= 8.0 if there is any real defect (clipping, harsh distortion, visual glitch, HUD overlap/clipping, broken code, safe-zone breach, or templated slop) — drop the affected category below 7.5.
3. Every deduction MUST cite concrete evidence (timestamp, metric value, exact visual element, or text line).
4. Keep `actionable_fixes` laser-specific so an engineer can fix them directly in Python/GLSL/YAML.
5. Do NOT modify any files. Return your final structured evaluation via `finish`.
"""


def build_critic_prompt(category: Dict[str, Any], manifest: Dict[str, Any]) -> str:
    artifacts = manifest["artifacts"]
    files_to_inspect: List[str] = []
    for k in category["evidence_keys"]:
        val = artifacts.get(k)
        if isinstance(val, list):
            files_to_inspect.extend([p for p in val if p])
        elif isinstance(val, str) and val:
            files_to_inspect.append(val)

    file_list_md = "\n".join(f"- `{p}`" for p in files_to_inspect)
    # Strictly blind: do NOT leak revision_round to critics!
    return (
        f"You are the **{category['role']}** (category_id: `{category['id']}`) on a strictly blind evaluation panel.\n\n"
        f"YOUR EXCLUSIVE EVALUATION SCOPE:\n{category['focus']}\n\n"
        f"EVIDENCE FILES TO INSPECT (read ALL of these via `read_file`):\n{file_list_md}\n\n"
        f"{ANTI_INFLATION_CALIBRATION}\n"
        f"Set `category_id` to `\"{category['id']}\"` and return your ruthless, evidence-backed JSON assessment."
    )


def evaluate_jury_verdict(
    reviews: List[Dict[str, Any]],
    revision_round: int = 1,
) -> Dict[str, Any]:
    """
    Deterministic Double-Gate Jury Decision Engine:
      - PUBLISH: weighted_avg >= 8.0 AND all categories >= 7.5 AND authenticity_shield >= 8.0
      - REJECT:  weighted_avg < 7.0 OR authenticity_shield < 6.5 OR revision_round >= MAX_REVISIONS
      - REVISE:  otherwise -> returns targeted fix tickets per failing module
    """
    cat_map = {c["id"]: c for c in CRITIC_CATEGORIES}
    by_id = {r["category_id"]: r for r in reviews}

    missing = [cid for cid in cat_map if cid not in by_id]
    if missing:
        raise ValueError(f"Incomplete jury panel; missing categories: {missing}")

    weighted_sum = 0.0
    floor_breaches: List[str] = []
    veto_triggered = False
    fix_tickets: List[Dict[str, Any]] = []
    scores_summary: Dict[str, float] = {}

    for cid, cdef in cat_map.items():
        rev = by_id[cid]
        sc = round(float(rev["score"]), 2)
        scores_summary[cid] = sc
        weighted_sum += sc * cdef["weight"]

        floor = AUTHENTICITY_VETO_FLOOR if cdef.get("veto") else MIN_CATEGORY_FLOOR
        if sc < floor:
            floor_breaches.append(f"{cid}={sc:.2f} (< {floor:.1f})")
            if cdef.get("veto"):
                veto_triggered = True
            fix_tickets.append({
                "category_id": cid,
                "target_module": cdef["target_module"],
                "score": sc,
                "required_floor": floor,
                "critical_issues": rev.get("critical_issues", []),
                "actionable_fixes": rev.get("actionable_fixes", []),
            })

    weighted_avg = round(weighted_sum, 2)
    auth_score = scores_summary["authenticity_shield"]

    # Double-Gate verdict logic
    if weighted_avg >= PASS_AVG_THRESHOLD and not floor_breaches and not veto_triggered:
        verdict = "PUBLISH"
        reason = f"Passed Double Gate: avg {weighted_avg:.2f} >= {PASS_AVG_THRESHOLD}, all categories >= floor, Authenticity {auth_score:.2f} >= {AUTHENTICITY_VETO_FLOOR}."
    elif auth_score < AUTHENTICITY_HARD_REJECT:
        verdict = "REJECT"
        reason = f"Hard Authenticity Veto: authenticity_shield={auth_score:.2f} (< {AUTHENTICITY_HARD_REJECT}). Track discarded."
    elif weighted_avg < REJECT_AVG_THRESHOLD:
        verdict = "REJECT"
        reason = f"Below minimum salvage threshold: avg {weighted_avg:.2f} < {REJECT_AVG_THRESHOLD}. Discard and generate fresh concept."
    elif MAX_REVISIONS is not None and revision_round >= MAX_REVISIONS:
        verdict = "REJECT"
        reason = f"Failed to reach {PASS_AVG_THRESHOLD}+ after {revision_round}/{MAX_REVISIONS} revision rounds (avg={weighted_avg:.2f}, breaches={floor_breaches}). Discarded."
    else:
        verdict = "REVISE"
        # If avg < PASS_AVG_THRESHOLD even with no floor breach, collect fixes from lowest scoring categories
        if not fix_tickets:
            lowest = sorted(cat_map.keys(), key=lambda k: scores_summary[k])[:2]
            for cid in lowest:
                rev = by_id[cid]
                fix_tickets.append({
                    "category_id": cid,
                    "target_module": cat_map[cid]["target_module"],
                    "score": scores_summary[cid],
                    "required_floor": PASS_AVG_THRESHOLD,
                    "critical_issues": rev.get("critical_issues", []),
                    "actionable_fixes": rev.get("actionable_fixes", []),
                })
        reason = f"Revision round {revision_round}: avg={weighted_avg:.2f} (target >= {PASS_AVG_THRESHOLD}), breaches={floor_breaches or 'none'}. Keep upgrading until {PASS_AVG_THRESHOLD}+!"

    return {
        "verdict": verdict,
        "weighted_score": weighted_avg,
        "revision_round": revision_round,
        "max_revisions": MAX_REVISIONS,
        "thresholds": {
            "pass_avg": PASS_AVG_THRESHOLD,
            "min_category_floor": MIN_CATEGORY_FLOOR,
            "authenticity_veto_floor": AUTHENTICITY_VETO_FLOOR,
            "reject_avg": REJECT_AVG_THRESHOLD,
        },
        "scores": scores_summary,
        "floor_breaches": floor_breaches,
        "veto_triggered": veto_triggered,
        "reason": reason,
        "fix_tickets": fix_tickets,
        "reviews": reviews,
    }
