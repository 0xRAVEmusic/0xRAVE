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
            "critical_issues": [] if scores[cid] >= 8.0 else [f"{cid} below publish bar"],
            "actionable_fixes": [] if scores[cid] >= 8.0 else [f"Tighten {cid}"],
            "verdict_note": f"{cid} evaluated at {scores[cid]}",
        })
    return out


def test_double_gate_logic():
    # 1. Clean PUBLISH: avg >= 8.0, all >= 7.5, auth >= 8.0 (matches 0x003 8.18 profile)
    r_pub = evaluate_jury_verdict(_make_reviews({
        "audio_engineer": 8.5,
        "ar_dj": 7.6,
        "art_director": 8.3,
        "growth_strategist": 8.3,
        "authenticity_shield": 8.7,
    }), revision_round=1)
    assert r_pub["verdict"] == "PUBLISH", f"Expected PUBLISH, got {r_pub}"

    # 2. Floor Breach forces REVISE even when weighted avg >= 8.0!
    r_floor = evaluate_jury_verdict(_make_reviews({
        "audio_engineer": 8.6,
        "ar_dj": 8.6,
        "art_director": 7.2,  # < 7.5 floor!
        "growth_strategist": 8.4,
        "authenticity_shield": 8.5,
    }), revision_round=1)
    assert r_floor["weighted_score"] >= 8.0
    assert r_floor["verdict"] == "REVISE", f"Expected REVISE on floor breach, got {r_floor}"
    assert any("art_director" in b for b in r_floor["floor_breaches"])

    # 3. Authenticity Veto (< 8.0) blocks PUBLISH even if avg >= 8.0!
    r_veto = evaluate_jury_verdict(_make_reviews({
        "audio_engineer": 8.5,
        "ar_dj": 8.5,
        "art_director": 8.4,
        "growth_strategist": 8.3,
        "authenticity_shield": 7.7,  # < 8.0 veto floor!
    }), revision_round=1)
    assert r_veto["veto_triggered"] is True
    assert r_veto["verdict"] == "REVISE", f"Expected REVISE on auth veto, got {r_veto}"

    # 4. Hard Authenticity Reject (< 6.5) -> immediate REJECT on round 1
    r_hard_auth = evaluate_jury_verdict(_make_reviews({
        "audio_engineer": 8.4,
        "ar_dj": 8.4,
        "art_director": 8.4,
        "growth_strategist": 8.4,
        "authenticity_shield": 6.2,
    }), revision_round=1)
    assert r_hard_auth["verdict"] == "REJECT", f"Expected REJECT on hard auth fail, got {r_hard_auth}"

    # 5. Low average (< 7.0) -> immediate REJECT
    r_low = evaluate_jury_verdict(_make_reviews({
        "audio_engineer": 6.6,
        "ar_dj": 6.8,
        "art_director": 6.9,
        "growth_strategist": 6.5,
        "authenticity_shield": 7.5,
    }), revision_round=1)
    assert r_low["verdict"] == "REJECT", f"Expected REJECT on low avg, got {r_low}"

    # 6. Unlimited revision mode: Round 3 at 7.8 stays REVISE (keeps upgrading until 8.0+!)
    r_max = evaluate_jury_verdict(_make_reviews({
        "audio_engineer": 7.8,
        "ar_dj": 7.8,
        "art_director": 7.7,
        "growth_strategist": 7.8,
        "authenticity_shield": 8.2,
    }), revision_round=3)
    assert r_max["verdict"] == "REVISE", f"Expected REVISE in unlimited improvement mode, got {r_max}"

    # 7. SQLite Jury DB Recording & Publish Log on temporary DB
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

    db.log_publish(
        track_id="0xTEST",
        platform="youtube",
        fmt="long_16x9",
        url="https://www.youtube.com/watch?v=TEST123",
        status="scheduled",
        notes="video_id=TEST123",
        scheduled_at="2026-12-22T18:00:00Z",
    )
    assert db.get_track("0xTEST")["status"] == "scheduled"
    db.log_publish(
        track_id="0xTEST",
        platform="youtube",
        fmt="short_9x16",
        url="https://youtube.com/shorts/TEST456",
        status="published",
        notes="video_id=TEST456",
    )
    assert db.get_track("0xTEST")["status"] == "published"
    logs = db.list_publish_log("0xTEST")
    assert len(logs) == 2
    assert logs[0]["format"] == "long_16x9" and logs[0]["scheduled_at"] == "2026-12-22T18:00:00Z"
    assert logs[1]["format"] == "short_9x16" and logs[1]["status"] == "published"
    tmp_db.unlink()
    print("ALL 7 BLIND JURY GATE & CATALOG PUBLISH LOG TESTS PASSED!")


if __name__ == "__main__":
    test_double_gate_logic()
