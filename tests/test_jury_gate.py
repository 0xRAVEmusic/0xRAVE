import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.jury.rubric import evaluate_jury_verdict, CRITIC_CATEGORIES
from engine.catalog import CatalogDB


def _make_reviews(scores: dict) -> list:
    out = []
    for c in CRITIC_CATEGORIES:
        cid = c["id"]
        out.append({
            "category_id": cid,
            "score": scores[cid],
            "subscores": {"core": scores[cid]},
            "evidence_cited": ["0:40 drop check", "metric verified"],
            "critical_issues": [] if scores[cid] >= 9.0 else [f"{cid} below flagship bar"],
            "actionable_fixes": [] if scores[cid] >= 9.0 else [f"Tighten {cid}"],
            "verdict_note": f"{cid} evaluated at {scores[cid]}",
        })
    return out


def test_double_gate_logic():
    # 1. Clean PUBLISH: avg >= 9.0, all >= 8.5, auth >= 9.0
    r_pub = evaluate_jury_verdict(_make_reviews({
        "audio_engineer": 9.1,
        "ar_dj": 9.2,
        "art_director": 8.8,
        "growth_strategist": 8.9,
        "authenticity_shield": 9.3,
    }), revision_round=1)
    assert r_pub["verdict"] == "PUBLISH", f"Expected PUBLISH, got {r_pub}"

    # 2. Floor Breach forces REVISE even when weighted avg >= 9.0!
    r_floor = evaluate_jury_verdict(_make_reviews({
        "audio_engineer": 9.5,
        "ar_dj": 9.5,
        "art_director": 8.1,  # < 8.5 floor!
        "growth_strategist": 9.2,
        "authenticity_shield": 9.2,
    }), revision_round=1)
    assert r_floor["weighted_score"] >= 9.0
    assert r_floor["verdict"] == "REVISE", f"Expected REVISE on floor breach, got {r_floor}"
    assert any("art_director" in b for b in r_floor["floor_breaches"])

    # 3. Authenticity Veto (< 9.0) blocks PUBLISH even if avg >= 9.0!
    r_veto = evaluate_jury_verdict(_make_reviews({
        "audio_engineer": 9.3,
        "ar_dj": 9.3,
        "art_director": 9.2,
        "growth_strategist": 9.1,
        "authenticity_shield": 8.7,  # < 9.0 veto floor!
    }), revision_round=1)
    assert r_veto["veto_triggered"] is True
    assert r_veto["verdict"] == "REVISE", f"Expected REVISE on auth veto, got {r_veto}"

    # 4. Hard Authenticity Reject (< 7.0) -> immediate REJECT on round 1
    r_hard_auth = evaluate_jury_verdict(_make_reviews({
        "audio_engineer": 9.0,
        "ar_dj": 9.0,
        "art_director": 9.0,
        "growth_strategist": 9.0,
        "authenticity_shield": 6.5,
    }), revision_round=1)
    assert r_hard_auth["verdict"] == "REJECT", f"Expected REJECT on hard auth fail, got {r_hard_auth}"

    # 5. Low average (< 7.8) -> immediate REJECT
    r_low = evaluate_jury_verdict(_make_reviews({
        "audio_engineer": 7.4,
        "ar_dj": 7.5,
        "art_director": 7.6,
        "growth_strategist": 7.2,
        "authenticity_shield": 8.2,
    }), revision_round=1)
    assert r_low["verdict"] == "REJECT", f"Expected REJECT on low avg, got {r_low}"

    # 6. Unlimited revision mode: Round 3 at 8.8 stays REVISE (keeps upgrading until 9.0+!)
    r_max = evaluate_jury_verdict(_make_reviews({
        "audio_engineer": 8.8,
        "ar_dj": 8.8,
        "art_director": 8.7,
        "growth_strategist": 8.8,
        "authenticity_shield": 9.1,
    }), revision_round=3)
    assert r_max["verdict"] == "REVISE", f"Expected REVISE in unlimited improvement mode, got {r_max}"

    # 7. SQLite Jury DB Recording on temporary DB
    tmp_db = ROOT / "tests" / "_tmp_jury_test.sqlite"
    if tmp_db.exists():
        tmp_db.unlink()
    db = CatalogDB(tmp_db)
    db.upsert_track({
        "track_id": "0xTEST",
        "title": "UNIT TEST",
        "subgenre": "berlin_dark",
        "bpm": 134,
        "musical_key": "F",
        "scale": "phrygian",
        "seed": 1,
        "shader_biome": "raymarch_warehouse",
        "config_path": "tests/smoke_test_track.yaml",
        "qc_passed": True,
        "lufs": -10.2,
        "true_peak_dbtp": -1.05,
        "sub_corr": 0.999,
        "duration_sec": 120.0,
    })
    db.record_jury_verdict("0xTEST", r_pub)
    row = db.get_track("0xTEST")
    assert row["status"] == "approved"
    assert row["jury_verdict"] == "PUBLISH"
    assert abs(row["jury_score"] - r_pub["weighted_score"]) < 1e-6
    tmp_db.unlink()
    print("ALL 7 BLIND JURY GATE & CATALOG TESTS PASSED!")


if __name__ == "__main__":
    test_double_gate_logic()
