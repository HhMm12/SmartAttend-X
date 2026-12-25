# SmartAttend-X

Face-recognition attendance with explainable anti-spoofing and proxy alerts.
SmartAttend-X is the major-project extension of the minor project
*Smart Attendance: A Real-Time Face Recognition System with Explainable
Dual-Layer Anti-Spoofing*.

## Features

**From the minor project**
- Live single-face session: Haar-cascade detection, FaceMesh alignment,
  blink and head-movement liveness, a CNN spoof classifier and ArcFace
  recognition.
- Student enrollment from the webcam. Embeddings are stored AES-256 encrypted.
- Proxy alerts with human-readable reasons, attendance records, reports and
  manual overrides.

**New in SmartAttend-X**
- **Classroom capture (multi-face).** Mark many students from one classroom
  photo or a short camera burst. Each face is checked on its own and given:
  - `PRESENT`: passed anti-spoofing and matched confidently.
  - `NEEDS_REVIEW`: the system is not sure (uncertain spoof score, weak match,
    face too small, or the model is unavailable).
  - `FLAGGED`: proxy suspected (failed anti-spoofing, or the same student
    appears twice in one capture).
  - `UNKNOWN`: not an enrolled student. Nothing is recorded.

  Every decision lists its reasons, and the signals behind its risk score
  (value × weight = contribution, risk = sum, capped at 1). Severity comes
  from the risk score: high ≥ 0.75, medium ≥ 0.4, otherwise low.
- **Faculty review queue.** Uncertain and flagged records wait for a faculty
  member, who approves (present) or rejects (absent). The reviewer, note, time
  and previous status are kept. A decided record is never changed
  automatically again.

Design rules followed:
- *Fail safe*: never mark a student present on uncertain evidence.
- *Human in the loop*: alerts advise, faculty decides.
- *Privacy*: capture images are processed in memory and never saved.
  Biometric data never leaves the machine.

## Setup

Requires Python 3.9–3.12 and a webcam. On macOS, allow camera access for your
terminal app.

```bash
git clone https://github.com/Samarth-ahlawat2507/attendance-system.git
cd attendance-system
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open http://localhost:5001.

1. Enroll students on the **Students** page.
2. Use **Live Session** for one student at a time, or **Classroom Capture**
   for a whole group.
3. Check **Review Queue** for anything the system was unsure about.

## Configuration

All settings are environment variables. You can also put them in a `.env`
file; see `.env.example`.

| Variable | Default | Meaning |
|---|---|---|
| `SMARTATTEND_AES_KEY` | *(generated)* | 64 hex chars. If unset, a key is generated once in `instance/aes.key` (git-ignored). Keep it safe: embeddings cannot be decrypted without it. |
| `SMARTATTEND_DB` | `attendance.db` | SQLite database path |
| `SMARTATTEND_CLASSROOM_CAPTURE` | `true` | Turn classroom capture on or off |
| `SMARTATTEND_REVIEW_QUEUE` | `true` | Turn the review queue on or off |
| `SMARTATTEND_BURST_FRAMES` | `8` | Frames per camera capture |
| `SMARTATTEND_SPOOF_REJECT` | `0.5` | Spoof probability above which a face is flagged |
| `SMARTATTEND_SPOOF_UNCERTAIN` | `0.3` | Spoof probability from which a face needs review |
| `SMARTATTEND_MATCH_CONFIDENT` | `0.6` | Similarity needed to mark present without review |

Databases from the minor project keep working. New columns are added on
first start, and embeddings encrypted with the old hardcoded key are
re-encrypted with the new key.

## API (new endpoints)

| Method | Path | Body | Purpose |
|---|---|---|---|
| POST | `/classroom_capture` | multipart `images` (one or more), or JSON `{"source": "camera"}`; optional `course_id`, `session_id` | Multi-face capture |
| GET | `/review_queue` | | Pending records with their alerts, plus recent decisions |
| POST | `/review_decision` | `{"record_id", "decision": "approve"\|"reject", "reviewer", "note"}` | Faculty decision |
| GET | `/explainable_alerts` | `?session_id=` | Alerts in the explainable alert format |
| GET | `/features` | | Which feature flags are on |

Alert format:

```json
{
  "alert_id": "uuid", "session_id": "CS101_20261225_101500", "student_id": "S1",
  "risk_score": 0.97, "severity": "high", "status": "FLAGGED",
  "signals": [{"name": "spoof_probability", "value": 0.97, "weight": 1.0, "contribution": 0.97}],
  "reasons": ["Face failed the anti-spoofing check (spoof probability 0.97, limit 0.50) ..."],
  "created_at": "2026-12-25T10:15:00Z"
}
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The suite (`tests/`) covers:
- decision rules: normal, spoof, uncertain, no-face, duplicate, small face,
  and missing model
- the capture pipeline and the review queue
- database migration and key handling
- the HTTP endpoints

It needs no camera and no face images: the models are replaced by small
stand-ins. The `test_*.py` scripts in the project root are older manual
checks that open the webcam.

## Project layout

```
app.py                     Flask app and routes
config.py                  Settings and feature flags (env driven)
database/                  SQLAlchemy models, encrypted storage, key loading
modules/
  classroom_capture.py     Multi-face capture and decision rules (new)
  session_controller.py    Live single-face pipeline
  face_detection.py        Haar cascade (single and multi-face)
  face_alignment.py        MediaPipe FaceMesh alignment
  liveness.py              Blink and head-movement liveness
  spoof_engine.py          CNN spoof classifier + rule fusion
  recognition.py           ArcFace embeddings and matching
  alert_engine.py          Explanations for live-session alerts
templates/dashboard.html   Web dashboard
models/                    ONNX models
tests/                     Automated tests
train_spoof_model.py       Retrain the spoof CNN (requirements-train.txt)
```

## Limitations

- Classroom capture uses the CNN spoof score only. Blink and head-movement
  checks need one face tracked over time, so they stay in the live session.
  Uncertain scores go to review instead of being trusted.
- Haar-cascade detection misses faces that are strongly turned, very small
  (under about 48 px) or badly lit.
- `models/shape_predictor_68_face_landmarks.dat` and `models/buffalo_sc.zip`
  are not used by the code. They are kept only for reference.
