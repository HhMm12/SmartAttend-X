from flask import Flask, render_template, jsonify, request, Response
import cv2
import threading
import time
from datetime import datetime
import numpy as np
import config
from database.models import Student, AttendanceRecord
from modules.session_controller import AttendanceSessionController
from modules.classroom_capture import ClassroomCapture

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # classroom photo uploads

# ── GLOBALS ──
controller = AttendanceSessionController()
classroom = ClassroomCapture(
    detector=controller.detector,
    aligner=controller.aligner,
    spoof=controller.spoof,
    recognizer=controller.recognizer,
    db=controller.db,
)
camera = None
session_active = False
latest_result = {}
frame_lock = threading.Lock()
current_frame = None
latest_raw_frame = None      # unprocessed frame from the live session, for classroom capture
camera_lock = threading.Lock()  # one reader of the physical camera at a time
pipeline_lock = threading.Lock()  # the models and DB session are not thread-safe


# ── CAMERA ──
def get_camera():
    global camera
    if camera is None:
        camera = cv2.VideoCapture(0)
    return camera


def release_camera():
    global camera
    if camera is not None:
        camera.release()
        camera = None


def capture_frames():
    global current_frame, latest_result, session_active, latest_raw_frame
    with camera_lock:
        cam = get_camera()
        while session_active:
            ret, frame = cam.read()
            if not ret:
                break
            with frame_lock:
                latest_raw_frame = frame.copy()
            with pipeline_lock:
                result, processed_frame = controller.process_frame(frame)
            latest_result = result
            _, buffer = cv2.imencode(".jpg", processed_frame)
            with frame_lock:
                current_frame = buffer.tobytes()
        release_camera()


def generate_frames():
    last = None
    while True:
        with frame_lock:
            frame = current_frame
        if frame is None or frame is last:
            time.sleep(0.03)  # wait for a new frame instead of spinning a CPU core
            continue
        last = frame
        yield (b"--frame\r\n" b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")


def grab_burst(n_frames):
    """
    Frames for a classroom capture. While a live session owns the camera,
    sample its latest frames; otherwise open the camera briefly.
    """
    frames = []
    if session_active:
        last_id = None
        deadline = time.time() + 3.0
        while len(frames) < n_frames and time.time() < deadline:
            with frame_lock:
                f = latest_raw_frame
            if f is not None and id(f) != last_id:
                frames.append(f.copy())
                last_id = id(f)
            time.sleep(0.05)
        return frames

    if not camera_lock.acquire(timeout=5):
        return frames
    try:
        cam = cv2.VideoCapture(0)
        if not cam.isOpened():
            return frames
        for _ in range(5):  # let exposure settle
            cam.read()
        for _ in range(n_frames):
            ok, f = cam.read()
            if ok:
                frames.append(f)
            time.sleep(0.04)
        cam.release()
    finally:
        camera_lock.release()
    return frames


# ── PAGES ──
@app.route("/")
def index():
    return render_template("dashboard.html")


@app.route("/video_feed")
def video_feed():
    return Response(
        generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame"
    )


# ── SESSION ──
@app.route("/start_session", methods=["POST"])
def start_session():
    global session_active
    data = request.json
    course_id = data.get("course_id", "CS101")

    controller.start_session(course_id)
    session_active = True

    thread = threading.Thread(target=capture_frames, daemon=True)
    thread.start()

    return jsonify(
        {
            "success": True,
            "session_id": controller.session_id,
            "message": f"Session {controller.session_id} started",
        }
    )


@app.route("/end_session", methods=["POST"])
def end_session():
    global session_active
    session_active = False
    summary = controller.end_session()

    try:
        controller.db.session.commit()
    except Exception as e:
        controller.db.session.rollback()
        print(f"DB commit error: {e}")

    return jsonify({"success": True, "summary": summary})


# ── ENROLL ──
@app.route("/enroll", methods=["POST"])
def enroll():
    data = request.json
    student_id = data.get("student_id")
    name = data.get("name")

    if not student_id or not name:
        return jsonify(
            {"success": False, "message": "student_id and name are required"}
        )

    def do_enroll():
        controller.enroll_student(student_id, name)

    thread = threading.Thread(target=do_enroll, daemon=True)
    thread.start()

    return jsonify(
        {"success": True, "message": f"Enrolling {name} — please look at the camera."}
    )


# ── LATEST RESULT ──
@app.route("/latest_result")
def get_latest_result():
    return jsonify(latest_result)


# ── ATTENDANCE ──
@app.route("/attendance")
def get_attendance():
    try:
        controller.db.session.expire_all()
        records = controller.db.get_all_attendance()
        data = [
            {
                "student_id": r.student_id,
                "name": r.student_name,
                "session_id": r.session_id,
                "confidence": r.confidence,
                "spoof_prob": r.spoof_probability,
                "status": r.status,
                "timestamp": str(r.timestamp),
                "reason": r.reason,
                "source": r.source or "live",
            }
            for r in records
        ]
        return jsonify(data)
    except Exception as e:
        print(f"Attendance fetch error: {e}")
        return jsonify([])


# ── ALERTS ──
@app.route("/alerts")
def get_alerts():
    try:
        controller.db.session.expire_all()
        alerts = controller.db.get_spoof_alerts()
        data = [
            {
                "session_id": a.session_id,
                "spoof_prob": a.spoof_probability,
                "blink_count": a.blink_count,
                "head_movement": a.head_movement,
                "ear_value": a.ear_value,
                "reason": a.reason,
                "timestamp": str(a.timestamp),
            }
            for a in alerts
        ]
        return jsonify(data)
    except Exception as e:
        print(f"Alerts fetch error: {e}")
        return jsonify([])


# ── STUDENTS ──
@app.route("/students_page")
def students_page():
    try:
        controller.db.session.expire_all()
        students = controller.db.session.query(Student).all()
        data = [
            {
                "student_id": s.student_id,
                "name": s.name,
                "enrolled_at": str(s.enrolled_at),
            }
            for s in students
        ]
        return jsonify(data)
    except Exception as e:
        print(f"Students fetch error: {e}")
        return jsonify([])


@app.route("/delete_student", methods=["POST"])
def delete_student():
    try:
        data = request.json
        student_id = data.get("student_id")
        student = (
            controller.db.session.query(Student)
            .filter_by(student_id=student_id)
            .first()
        )
        if student:
            controller.db.session.delete(student)
            controller.db.session.commit()
            return jsonify(
                {"success": True, "message": f"Student {student_id} deleted"}
            )
        return jsonify({"success": False, "message": "Student not found"})
    except Exception as e:
        controller.db.session.rollback()
        return jsonify({"success": False, "message": str(e)})


# ── MANUAL MARK ──
@app.route("/manual_mark", methods=["POST"])
def manual_mark():
    try:
        data = request.json
        student_id = data.get("student_id")
        session_id = data.get("session_id")
        student_name = data.get("student_name", student_id)
        status = data.get("status")  # 'PRESENT' or 'ABSENT'

        record = (
            controller.db.session.query(AttendanceRecord)
            .filter_by(student_id=student_id, session_id=session_id)
            .first()
        )

        if record:
            record.status = status
            # A faculty member decided; classroom captures must not change it again.
            controller.db.mark_manual_decision(record, note=f"Manually marked {status}")
            controller.db.session.commit()
            return jsonify(
                {"success": True, "message": f"{student_name} marked {status}"}
            )
        else:
            # Create new record if it doesn't exist
            controller.db.record_attendance(
                student_id=student_id,
                student_name=student_name,
                session_id=session_id,
                confidence=0.0,
                spoof_probability=0.0,
                status=status,
            )
            return jsonify(
                {"success": True, "message": f"{student_name} manually marked {status}"}
            )
    except Exception as e:
        controller.db.session.rollback()
        return jsonify({"success": False, "message": str(e)})


# ── OVERRIDE ALERT ──
@app.route("/override_alert", methods=["POST"])
def override_alert():
    try:
        data = request.json
        student_id = data.get("student_id")
        student_name = data.get("student_name", student_id)
        session_id = data.get("session_id")
        status = data.get("status")

        existing = (
            controller.db.session.query(AttendanceRecord)
            .filter_by(student_id=student_id, session_id=session_id)
            .first()
        )

        if existing:
            existing.status = status
        else:
            controller.db.record_attendance(
                student_id=student_id,
                student_name=student_name,
                session_id=session_id,
                confidence=data.get("confidence", 0.0),
                spoof_probability=data.get("spoof_prob", 0.0),
                status=status,
            )

        controller.db.session.commit()
        return jsonify(
            {
                "success": True,
                "message": f"Override applied — {student_name} marked {status}",
            }
        )
    except Exception as e:
        controller.db.session.rollback()
        return jsonify({"success": False, "message": str(e)})


# ── CLASSROOM (MULTI-FACE) CAPTURE ──
def _decode_upload(file_storage):
    data = np.frombuffer(file_storage.read(), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


@app.route("/features")
def features():
    return jsonify(
        {
            "classroom_capture": config.FEATURE_CLASSROOM_CAPTURE,
            "review_queue": config.FEATURE_REVIEW_QUEUE,
        }
    )


@app.route("/classroom_capture", methods=["POST"])
def classroom_capture():
    """
    Marks attendance for every face in one classroom capture.
    Send either multipart images (field "images", one or more files) or JSON
    {"source": "camera"} to grab a short burst from the webcam.
    Optional: course_id, session_id (to add to an existing session).
    """
    if not config.FEATURE_CLASSROOM_CAPTURE:
        return jsonify({"success": False, "message": "Classroom capture is turned off"}), 404

    payload = request.form if request.files else (request.get_json(silent=True) or {})
    course_id = (payload.get("course_id") or "CS101").strip() or "CS101"

    if request.files:
        frames = [_decode_upload(f) for f in request.files.getlist("images")]
        frames = [f for f in frames if f is not None]
        if not frames:
            return jsonify({"success": False, "message": "Could not read the uploaded image(s)"}), 400
    elif payload.get("source") == "camera":
        frames = grab_burst(config.CLASSROOM_BURST_FRAMES)
        if not frames:
            return jsonify({"success": False, "message": (
                "Could not read from the camera. Close other apps using it, and on macOS allow "
                "camera access for the app you started SmartAttend-X from (System Settings > "
                "Privacy & Security > Camera), then restart it."
            )}), 503
    else:
        return jsonify({"success": False, "message": "Upload an image or use source=camera"}), 400

    # Reuse the live session if one is running, else the session the page is
    # already using, else start a new classroom session id.
    session_id = (
        (controller.session_id if session_active else None)
        or payload.get("session_id")
        or f"{course_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )

    try:
        with pipeline_lock:
            controller.db.session.expire_all()
            result = classroom.process(frames, session_id)
    except Exception as e:
        controller.db.session.rollback()
        print(f"Classroom capture error: {e}")
        return jsonify({"success": False, "message": f"Capture failed: {e}"}), 500

    c = result["counts"]
    result["success"] = True
    result["message"] = (
        f"{result['faces_detected']} face(s): {c['PRESENT']} present, "
        f"{c['NEEDS_REVIEW']} need review, {c['FLAGGED']} flagged, {c['UNKNOWN']} unknown"
    )
    return jsonify(result)


# ── FACULTY REVIEW QUEUE ──
def _review_enabled():
    return config.FEATURE_REVIEW_QUEUE


@app.route("/review_queue")
def review_queue():
    if not _review_enabled():
        return jsonify({"success": False, "message": "Review queue is turned off"}), 404
    db = controller.db
    db.session.expire_all()
    items = []
    for r in db.get_review_queue():
        d = db.record_to_dict(r)
        d["alerts"] = [db.alert_to_dict(a) for a in db.get_explainable_alerts(attendance_id=r.id)]
        items.append(d)
    history = [db.record_to_dict(r) for r in db.get_review_history()]
    return jsonify({"success": True, "pending": items, "history": history})


@app.route("/review_decision", methods=["POST"])
def review_decision():
    """
    Faculty decision on a NEEDS_REVIEW or FLAGGED record.
    JSON: {record_id, decision: "approve" | "reject", reviewer, note}
    """
    if not _review_enabled():
        return jsonify({"success": False, "message": "Review queue is turned off"}), 404
    data = request.get_json(silent=True) or {}
    try:
        with pipeline_lock:
            record = controller.db.review_record(
                data.get("record_id"), data.get("decision"),
                data.get("reviewer"), data.get("note", ""),
            )
    except (ValueError, TypeError) as e:
        controller.db.session.rollback()
        return jsonify({"success": False, "message": str(e)}), 400
    return jsonify({
        "success": True,
        "message": f"{record.student_name} marked {record.status}",
        "record": controller.db.record_to_dict(record),
    })


@app.route("/explainable_alerts")
def explainable_alerts():
    controller.db.session.expire_all()
    rows = controller.db.get_explainable_alerts(session_id=request.args.get("session_id"))
    return jsonify([controller.db.alert_to_dict(r) for r in rows])


if __name__ == "__main__":
    app.run(debug=True, threaded=True, port=config.PORT)
