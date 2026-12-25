"""Decision rules for one face (pure logic, no models)."""

from modules.classroom_capture import (
    FLAGGED, NEEDS_REVIEW, PRESENT, UNKNOWN, SIGNAL_WEIGHTS,
    evaluate_face, mark_duplicates,
)


def match(sid, conf):
    return {"student_id": sid, "confidence": conf}


def test_normal_case_is_present():
    r = evaluate_face(0.05, match("S1", 0.82), face_px=120)
    assert r["status"] == PRESENT
    assert r["student_id"] == "S1"
    assert any("Recognised as S1" in x for x in r["reasons"])


def test_spoof_is_flagged_with_reason():
    r = evaluate_face(0.97, match("S1", 0.75), face_px=120)
    assert r["status"] == FLAGGED
    assert r["severity"] == "high"
    assert any("failed the anti-spoofing" in x for x in r["reasons"])


def test_medium_spoof_is_flagged_medium():
    r = evaluate_face(0.6, match("S1", 0.75), face_px=120)
    assert (r["status"], r["severity"]) == (FLAGGED, "medium")


def test_closest_face_of_a_shared_identity_is_reviewed():
    r = evaluate_face(0.05, match("S1", 0.85), face_px=120, shares_identity=True)
    assert (r["status"], r["severity"]) == (NEEDS_REVIEW, "medium")


def test_severity_always_matches_risk_score():
    from modules.classroom_capture import severity_for
    for ml in (0.0, 0.2, 0.35, 0.45, 0.6, 0.8, 0.95):
        for conf in (0.42, 0.52, 0.58, 0.8):
            for px in (40, 120):
                for dup in (False, True):
                    r = evaluate_face(ml, match("S1", conf), face_px=px, duplicate=dup)
                    if r["severity"]:
                        assert r["severity"] == severity_for(r["risk_score"])


def test_uncertain_spoof_goes_to_review_not_present():
    r = evaluate_face(0.42, match("S1", 0.9), face_px=120)
    assert r["status"] == NEEDS_REVIEW
    assert any("uncertain" in x for x in r["reasons"])


def test_weak_match_goes_to_review():
    r = evaluate_face(0.05, match("S1", 0.55), face_px=120)
    assert r["status"] == NEEDS_REVIEW
    assert any("Weak match" in x for x in r["reasons"])


def test_possible_match_below_threshold_goes_to_review():
    r = evaluate_face(0.05, match("S1", 0.45), face_px=120)
    assert r["status"] == NEEDS_REVIEW
    assert any("Possible match" in x for x in r["reasons"])


def test_stranger_is_unknown_and_not_recorded():
    r = evaluate_face(0.05, match("S1", 0.2), face_px=120)
    assert r["status"] == UNKNOWN
    assert r["student_id"] is None


def test_missing_spoof_model_never_marks_present():
    r = evaluate_face(None, match("S1", 0.95), face_px=120)
    assert r["status"] == NEEDS_REVIEW


def test_small_face_goes_to_review():
    r = evaluate_face(0.05, match("S1", 0.9), face_px=40)
    assert r["status"] == NEEDS_REVIEW
    assert any("too small" in x for x in r["reasons"])


def test_duplicate_identity_is_flagged():
    r = evaluate_face(0.05, match("S1", 0.7), face_px=120, duplicate=True)
    assert (r["status"], r["severity"]) == (FLAGGED, "high")


def test_every_result_has_reasons_and_contract_signals():
    for ml, conf, px, dup in [(0.05, 0.9, 120, False), (0.95, 0.9, 120, False),
                              (0.4, 0.9, 120, False), (0.05, 0.1, 120, False),
                              (None, 0.9, 120, False), (0.05, 0.7, 120, True)]:
        r = evaluate_face(ml, match("S1", conf), face_px=px, duplicate=dup)
        assert r["reasons"], r
        names = {s["name"] for s in r["signals"]}
        assert names == set(SIGNAL_WEIGHTS)
        for s in r["signals"]:
            assert abs(s["contribution"] - s["value"] * s["weight"]) < 1e-3
        assert 0.0 <= r["risk_score"] <= 1.0


def test_risk_score_is_sum_of_contributions():
    r = evaluate_face(0.97, match("S1", 0.75), face_px=120)
    assert abs(r["risk_score"] - sum(s["contribution"] for s in r["signals"])) < 1e-3


def test_mark_duplicates_keeps_closest_face():
    faces = [match("S1", 0.62), match("S1", 0.81), match("S2", 0.9), match("S2", 0.2)]
    assert mark_duplicates(faces) == {0}
