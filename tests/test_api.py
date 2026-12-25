"""HTTP endpoints with the real models loaded (no camera needed)."""

import io

import cv2
import numpy as np
import pytest


@pytest.fixture(scope="module")
def client():
    import app as app_module
    app_module.app.config["TESTING"] = True
    return app_module.app.test_client()


def png_bytes(img):
    ok, buf = cv2.imencode(".png", img)
    return io.BytesIO(buf.tobytes())


def test_features_endpoint(client):
    r = client.get("/features").get_json()
    assert r == {"classroom_capture": True, "review_queue": True}


def test_capture_with_no_faces(client):
    blank = np.full((480, 640, 3), 200, np.uint8)
    r = client.post("/classroom_capture", data={"images": (png_bytes(blank), "blank.png"),
                                                "course_id": "CS101"},
                    content_type="multipart/form-data")
    body = r.get_json()
    assert r.status_code == 200 and body["success"]
    assert body["faces_detected"] == 0
    assert body["session_id"].startswith("CS101_")


def test_capture_reuses_session_id(client):
    blank = np.full((100, 100, 3), 200, np.uint8)
    r = client.post("/classroom_capture", data={"images": (png_bytes(blank), "b.png"),
                                                "session_id": "CS101_keep"},
                    content_type="multipart/form-data")
    assert r.get_json()["session_id"] == "CS101_keep"


def test_bad_upload_is_rejected(client):
    r = client.post("/classroom_capture", data={"images": (io.BytesIO(b"not an image"), "x.png")},
                    content_type="multipart/form-data")
    assert r.status_code == 400


def test_capture_needs_input(client):
    r = client.post("/classroom_capture", json={})
    assert r.status_code == 400


def test_attendance_includes_reason_and_source(client):
    r = client.get("/attendance")
    assert r.status_code == 200
    assert isinstance(r.get_json(), list)


def test_dashboard_has_classroom_page(client):
    html = client.get("/").get_data(as_text=True)
    assert 'id="page-classroom"' in html


def test_review_queue_endpoints(client):
    import app as app_module
    from modules.classroom_capture import NEEDS_REVIEW
    db = app_module.controller.db
    rec, _ = db.upsert_classroom_record("API1", "Api Student", "CS101_api", 0.55, 0.1,
                                        NEEDS_REVIEW, "Weak match")
    body = client.get("/review_queue").get_json()
    assert any(p["id"] == rec.id for p in body["pending"])

    bad = client.post("/review_decision", json={"record_id": rec.id, "decision": "approve"})
    assert bad.status_code == 400  # reviewer missing

    ok = client.post("/review_decision", json={"record_id": rec.id, "decision": "approve",
                                               "reviewer": "Prof. Test"})
    assert ok.status_code == 200 and ok.get_json()["record"]["status"] == "PRESENT"
    body = client.get("/review_queue").get_json()
    assert not any(p["id"] == rec.id for p in body["pending"])
    assert body["history"][0]["id"] == rec.id


def test_dashboard_has_review_page(client):
    assert 'id="page-review"' in client.get("/").get_data(as_text=True)


def test_features_can_be_turned_off(client, monkeypatch):
    import config
    monkeypatch.setattr(config, "FEATURE_CLASSROOM_CAPTURE", False)
    monkeypatch.setattr(config, "FEATURE_REVIEW_QUEUE", False)
    assert client.post("/classroom_capture", json={"source": "camera"}).status_code == 404
    assert client.get("/review_queue").status_code == 404
    assert client.get("/features").get_json() == {"classroom_capture": False, "review_queue": False}
