"""Faculty review queue: approve / reject, locking, and validation."""

import pytest

from tests.test_classroom_capture import axis, capture  # reuse the fakes
from database.db_handler import DatabaseHandler


@pytest.fixture
def db(tmp_path):
    d = DatabaseHandler(db_path=str(tmp_path / "r.db"), key=b"k" * 32)
    d.enroll_student("S1", "Asha", axis(1))
    d.enroll_student("S2", "Ravi", axis(2))
    return d


def test_uncertain_and_flagged_records_are_queued(db):
    capture(db, [((50, 50, 120, 120), 0.4, 1), ((300, 50, 120, 120), 0.95, 2)])
    queue = db.get_review_queue()
    assert sorted(r.status for r in queue) == ["FLAGGED", "NEEDS_REVIEW"]


def test_present_records_are_not_queued(db):
    capture(db, [((50, 50, 120, 120), 0.05, 1)])
    assert db.get_review_queue() == []


def test_approve_marks_present_and_keeps_audit_trail(db):
    capture(db, [((50, 50, 120, 120), 0.4, 1)])
    rec = db.get_review_queue()[0]
    db.review_record(rec.id, "approve", "Prof. Mehta", "Seen in class")
    rec = db.get_all_attendance()[0]
    assert rec.status == "PRESENT"
    assert rec.status_before_review == "NEEDS_REVIEW"
    assert rec.review_decision == "APPROVED"
    assert rec.reviewed_by == "Prof. Mehta" and rec.reviewed_at
    assert db.get_review_queue() == []
    assert db.get_review_history()[0].id == rec.id


def test_reject_marks_absent(db):
    capture(db, [((50, 50, 120, 120), 0.95, 1)])
    rec = db.get_review_queue()[0]
    db.review_record(rec.id, "reject", "Prof. Mehta")
    assert db.get_all_attendance()[0].status == "ABSENT"


def test_approving_flagged_needs_a_note(db):
    capture(db, [((50, 50, 120, 120), 0.95, 1)])
    rec = db.get_review_queue()[0]
    with pytest.raises(ValueError, match="note"):
        db.review_record(rec.id, "approve", "Prof. Mehta", "")
    db.review_record(rec.id, "approve", "Prof. Mehta", "Student was present; glare on glasses")
    assert db.get_all_attendance()[0].status == "PRESENT"


def test_reviewed_record_is_not_changed_by_later_captures(db):
    capture(db, [((50, 50, 120, 120), 0.4, 1)])
    rec = db.get_review_queue()[0]
    db.review_record(rec.id, "reject", "Prof. Mehta")
    capture(db, [((50, 50, 120, 120), 0.95, 1)])  # a later spoof would normally FLAG
    capture(db, [((50, 50, 120, 120), 0.05, 1)])  # and a clean one would mark PRESENT
    assert db.get_all_attendance()[0].status == "ABSENT"
    assert db.get_review_queue() == []


def test_cannot_review_twice(db):
    capture(db, [((50, 50, 120, 120), 0.4, 1)])
    rec = db.get_review_queue()[0]
    db.review_record(rec.id, "approve", "A")
    with pytest.raises(ValueError, match="already"):
        db.review_record(rec.id, "reject", "B")


@pytest.mark.parametrize("decision,reviewer", [("maybe", "A"), ("approve", ""), ("approve", "  ")])
def test_bad_input_rejected(db, decision, reviewer):
    capture(db, [((50, 50, 120, 120), 0.4, 1)])
    rec = db.get_review_queue()[0]
    with pytest.raises(ValueError):
        db.review_record(rec.id, decision, reviewer)


def test_unknown_record(db):
    with pytest.raises(ValueError, match="not found"):
        db.review_record(9999, "approve", "A")
