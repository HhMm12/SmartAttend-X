"""ClassroomCapture end to end with stand-in models (no camera, no faces needed)."""

import json

import numpy as np
import pytest

from database.db_handler import DatabaseHandler
from modules.classroom_capture import ClassroomCapture


class FakeDetector:
    """Returns the boxes it was given for every frame."""
    def __init__(self, boxes):
        self.boxes = boxes

    def detect_faces(self, frame, min_size=48):
        out = []
        for (x, y, w, h) in self.boxes:
            out.append((frame[y:y + h, x:x + w], (x, y, w, h), w))
        return out


class FakeSpoof:
    """Spoof score is encoded in the red channel of the crop (0-255 -> 0-1)."""
    def ml_spoof_score(self, crop):
        return float(crop[..., 2].mean()) / 255.0


class FakeAligner:
    def align_face(self, crop):
        return crop


class FakeRecognizer:
    """Embedding is encoded in the green channel: value g -> unit vector on axis g//50."""
    def generate_embedding(self, crop):
        v = np.zeros(8, dtype=np.float32)
        v[int(crop[..., 1].mean()) // 50] = 1.0
        return v

    def match_face(self, emb, stored, threshold=0.5):
        best, score = None, 0.0
        for sid, e in stored.items():
            s = float(np.dot(emb, e))
            if s > score:
                best, score = sid, s
        return {"matched": score >= threshold, "student_id": best, "confidence": score}


def axis(i):
    v = np.zeros(8, dtype=np.float32)
    v[i] = 1.0
    return v


@pytest.fixture
def db(tmp_path):
    d = DatabaseHandler(db_path=str(tmp_path / "c.db"), key=b"k" * 32)
    d.enroll_student("S1", "Asha", axis(1))
    d.enroll_student("S2", "Ravi", axis(2))
    return d


def frame_with(faces):
    """faces: list of (box, spoof_0_1, identity_axis)."""
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    for (x, y, w, h), spoof, ident in faces:
        img[y:y + h, x:x + w, 2] = int(spoof * 255)
        img[y:y + h, x:x + w, 1] = ident * 50 + 10
    return img


def capture(db, faces, n_frames=1):
    boxes = [f[0] for f in faces]
    cc = ClassroomCapture(FakeDetector(boxes), FakeAligner(), FakeSpoof(), FakeRecognizer(), db)
    return cc.process([frame_with(faces)] * n_frames, session_id="CS101_test")


def test_two_students_present(db):
    r = capture(db, [((50, 50, 120, 120), 0.05, 1), ((300, 50, 120, 120), 0.05, 2)])
    assert [f["status"] for f in r["faces"]] == ["PRESENT", "PRESENT"]
    assert r["counts"]["PRESENT"] == 2
    recs = {x.student_id: x for x in db.get_attendance_by_session("CS101_test")}
    assert recs["S1"].status == "PRESENT" and recs["S1"].source == "classroom"
    assert recs["S1"].reason
    assert r["annotated_image"].startswith("data:image/jpeg;base64,")


def test_photo_of_student_is_flagged_with_alert(db):
    r = capture(db, [((50, 50, 120, 120), 0.95, 1)])
    f = r["faces"][0]
    assert f["status"] == "FLAGGED"
    rec = db.get_attendance_by_session("CS101_test")[0]
    assert rec.status == "FLAGGED"
    alerts = db.get_explainable_alerts(session_id="CS101_test")
    assert len(alerts) == 1
    a = db.alert_to_dict(alerts[0])
    assert a["severity"] == "high" and a["reasons"] and a["signals"]
    assert a["attendance_id"] == rec.id


def test_uncertain_face_needs_review(db):
    r = capture(db, [((50, 50, 120, 120), 0.4, 1)])
    assert r["faces"][0]["status"] == "NEEDS_REVIEW"
    assert db.get_attendance_by_session("CS101_test")[0].status == "NEEDS_REVIEW"


def test_no_faces(db):
    r = capture(db, [])
    assert r["faces_detected"] == 0 and r["faces"] == []
    assert db.get_attendance_by_session("CS101_test") == []


def test_same_student_twice_flags_one_and_reviews_other(db):
    r = capture(db, [((50, 50, 120, 120), 0.05, 1), ((300, 50, 120, 120), 0.05, 1)])
    statuses = sorted(f["status"] for f in r["faces"])
    assert statuses == ["FLAGGED", "NEEDS_REVIEW"]
    # one shared record, and both faces report its final status
    assert {f["recorded_status"] for f in r["faces"]} == {"FLAGGED"}
    assert db.get_attendance_by_session("CS101_test")[0].status == "FLAGGED"


def test_uncertain_capture_does_not_undo_present(db):
    capture(db, [((50, 50, 120, 120), 0.05, 1)])
    capture(db, [((50, 50, 120, 120), 0.4, 1)])
    assert db.get_attendance_by_session("CS101_test")[0].status == "PRESENT"


def test_review_upgraded_to_present_by_later_capture(db):
    capture(db, [((50, 50, 120, 120), 0.4, 1)])
    capture(db, [((50, 50, 120, 120), 0.05, 1)])
    assert db.get_attendance_by_session("CS101_test")[0].status == "PRESENT"


def test_burst_averages_and_drops_one_off_detections(db):
    r = capture(db, [((50, 50, 120, 120), 0.05, 1)], n_frames=6)
    assert r["frames_used"] == 6
    assert r["faces"][0]["frames_seen"] == 6


def test_unknown_face_not_recorded(db):
    r = capture(db, [((50, 50, 120, 120), 0.05, 4)])
    assert r["faces"][0]["status"] == "UNKNOWN"
    assert db.get_attendance_by_session("CS101_test") == []


def test_old_database_gets_new_columns(tmp_path):
    import sqlite3
    path = tmp_path / "old.db"
    con = sqlite3.connect(path)
    con.execute("""CREATE TABLE attendance (id INTEGER PRIMARY KEY, student_id VARCHAR(50) NOT NULL,
        student_name VARCHAR(100) NOT NULL, session_id VARCHAR(100) NOT NULL, confidence FLOAT NOT NULL,
        spoof_probability FLOAT NOT NULL, status VARCHAR(20) NOT NULL, timestamp DATETIME)""")
    con.execute("INSERT INTO attendance VALUES (1,'S1','Asha','X',0.9,0.1,'PRESENT',NULL)")
    con.commit(); con.close()
    d = DatabaseHandler(db_path=str(path), key=b"k" * 32)
    rec = d.get_all_attendance()[0]
    assert rec.status == "PRESENT" and rec.reason is None
