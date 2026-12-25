"""
Multi-face classroom capture (SmartAttend-X).

One capture is a single photo or a short burst of camera frames. Every face in
it is checked for spoofing and matched against enrolled students, and each face
gets a status with the reasons behind it:

  PRESENT       live, recognised with a confident match
  NEEDS_REVIEW  the system is not sure (uncertain spoof score, weak match,
                face too small, model unavailable); a faculty member decides
  FLAGGED       proxy suspected (failed anti-spoofing, or the same student
                appears twice in one capture)
  UNKNOWN       no enrolled student resembles this face; nothing is recorded

Principles from the handoff document: fail safe (never silently mark present),
explain every alert, and leave the final call to the faculty member.
"""

import base64
import uuid
from datetime import datetime, timezone

import cv2
import numpy as np

import config

PRESENT = "PRESENT"
NEEDS_REVIEW = "NEEDS_REVIEW"
FLAGGED = "FLAGGED"
UNKNOWN = "UNKNOWN"

# Risk score = min(1, sum of value x weight). Each weight is how much risk
# that signal carries on its own, so one decisive signal (a certain spoof,
# a duplicate identity) is enough for a high score.
SIGNAL_WEIGHTS = {
    "spoof_probability": 1.0,      # CNN spoof probability, averaged over the burst
    "duplicate_identity": 0.8,     # 1 = a closer face has this identity, 0.5 = shares it with a weaker one
    "identity_uncertainty": 0.4,   # how far the match is below "confident"
    "face_too_small": 0.3,         # face too small to verify reliably
}

# Severity follows the risk score, so the two never disagree.
SEVERITY_BANDS = ((0.75, "high"), (0.4, "medium"), (0.0, "low"))


def severity_for(risk):
    for floor, name in SEVERITY_BANDS:
        if risk >= floor:
            return name
    return "low"

STATUS_COLORS = {  # BGR, for the annotated image
    PRESENT: (129, 185, 16),
    NEEDS_REVIEW: (11, 158, 245),
    FLAGGED: (68, 68, 239),
    UNKNOWN: (139, 116, 100),
}


def _signal(name, value):
    weight = SIGNAL_WEIGHTS[name]
    value = float(max(0.0, min(1.0, value)))
    return {
        "name": name,
        "value": round(value, 3),
        "weight": weight,
        "contribution": round(value * weight, 3),
    }


def evaluate_face(ml_score, best_match, face_px, duplicate=False, shares_identity=False, cfg=config):
    """
    Decide the status of one face. Pure function: no models, no database.

    ml_score   CNN spoof probability in [0, 1], or None if unavailable
    best_match {"student_id": str | None, "confidence": float} (best cosine similarity)
    face_px    detected face width in pixels
    duplicate  True if another face in the same capture matched this student
               with a higher similarity
    shares_identity  True if this is the closest of several faces matching
               the same student (it may be the real student, so it is reviewed)
    """
    sid = best_match.get("student_id")
    conf = float(best_match.get("confidence") or 0.0)
    reasons = []

    # Signals (always computed, so every result carries its evidence)
    spoof_value = ml_score if ml_score is not None else 0.5
    span = max(1e-6, cfg.MATCH_CONFIDENT_THRESHOLD - cfg.MATCH_POSSIBLE_THRESHOLD)
    identity_unc = (cfg.MATCH_CONFIDENT_THRESHOLD - conf) / span
    too_small = face_px < cfg.CLASSROOM_VERIFY_MIN_FACE_PX
    signals = [
        _signal("spoof_probability", spoof_value),
        _signal("identity_uncertainty", identity_unc),
        _signal("duplicate_identity", 1.0 if duplicate else 0.5 if shares_identity else 0.0),
        _signal("face_too_small", 1.0 if too_small else 0.0),
    ]
    risk = round(min(1.0, sum(s["contribution"] for s in signals)), 3)

    def result(status):
        severity = severity_for(risk) if status in (NEEDS_REVIEW, FLAGGED) else None
        return {
            "status": status,
            "student_id": sid if status != UNKNOWN else None,
            "suggested_student_id": sid,
            "confidence": round(conf, 3),
            "spoof_probability": None if ml_score is None else round(ml_score, 3),
            "risk_score": risk,
            "severity": severity,
            "signals": signals,
            "reasons": reasons,
        }

    # 1. Spoof check could not run: never mark present on missing evidence.
    if ml_score is None:
        reasons.append("Anti-spoofing check could not run on this face, so it cannot be verified automatically.")
        if conf < cfg.MATCH_POSSIBLE_THRESHOLD:
            return result(UNKNOWN)
        return result(NEEDS_REVIEW)

    # 2. Failed anti-spoofing: proxy suspected.
    if ml_score > cfg.SPOOF_REJECT_THRESHOLD:
        reasons.append(
            f"Face failed the anti-spoofing check (spoof probability {ml_score:.2f}, "
            f"limit {cfg.SPOOF_REJECT_THRESHOLD:.2f}); it looks like a printed photo or a screen."
        )
        if sid and conf >= cfg.MATCH_POSSIBLE_THRESHOLD:
            reasons.append(f"The face resembles enrolled student {sid} (similarity {conf:.2f}).")
        else:
            reasons.append("The face does not match any enrolled student closely.")
        return result(FLAGGED)

    # 3. Nobody enrolled looks like this face.
    if not sid or conf < cfg.MATCH_POSSIBLE_THRESHOLD:
        reasons.append(
            f"No enrolled student matched this face (best similarity {conf:.2f}, "
            f"needs {cfg.MATCH_THRESHOLD:.2f})."
        )
        return result(UNKNOWN)

    # 4. Same student appears twice in one capture.
    if duplicate:
        reasons.append(
            f"Another face in this capture matched {sid} more closely; two faces "
            f"cannot both be the same student, which suggests a photo or a look-alike."
        )
        return result(FLAGGED)

    # 4b. Closest of several faces matching one student: may be the real one.
    if shares_identity:
        reasons.append(
            f"Another face in this capture also resembles {sid}; please confirm who is who."
        )
        return result(NEEDS_REVIEW)

    # 5. Too small to trust either check.
    if too_small:
        reasons.append(
            f"Face is only {face_px} px wide (needs {cfg.CLASSROOM_VERIFY_MIN_FACE_PX} px) — "
            f"too small to verify reliably. Ask the student to move closer or capture again."
        )
        return result(NEEDS_REVIEW)

    # 6. Spoof score in the uncertain band.
    if ml_score >= cfg.SPOOF_UNCERTAIN_THRESHOLD:
        reasons.append(
            f"Anti-spoofing result is uncertain (spoof probability {ml_score:.2f}, "
            f"between {cfg.SPOOF_UNCERTAIN_THRESHOLD:.2f} and {cfg.SPOOF_REJECT_THRESHOLD:.2f})."
        )
        reasons.append(f"Best match is {sid} (similarity {conf:.2f}).")
        return result(NEEDS_REVIEW)

    # 7. Weak identity match.
    if conf < cfg.MATCH_CONFIDENT_THRESHOLD:
        kind = "Possible" if conf < cfg.MATCH_THRESHOLD else "Weak"
        reasons.append(
            f"{kind} match to {sid} (similarity {conf:.2f}; confident matches are "
            f"above {cfg.MATCH_CONFIDENT_THRESHOLD:.2f})."
        )
        reasons.append(f"Passed anti-spoofing (spoof probability {ml_score:.2f}).")
        return result(NEEDS_REVIEW)

    # 8. All checks passed.
    reasons.append(f"Passed anti-spoofing (spoof probability {ml_score:.2f}).")
    reasons.append(f"Recognised as {sid} with similarity {conf:.2f}.")
    return result(PRESENT)


def mark_duplicates(faces):
    """
    faces: list of dicts with "student_id" (best candidate) and "confidence".
    Returns a set of indexes whose student also matched a closer face.
    Only candidates at or above the "possible" threshold count.
    """
    best = {}
    for i, f in enumerate(faces):
        sid = f.get("student_id")
        if not sid or f.get("confidence", 0) < config.MATCH_POSSIBLE_THRESHOLD:
            continue
        if sid not in best or f["confidence"] > faces[best[sid]]["confidence"]:
            best[sid] = i
    dups = set()
    for i, f in enumerate(faces):
        sid = f.get("student_id")
        if sid in best and best[sid] != i and f.get("confidence", 0) >= config.MATCH_POSSIBLE_THRESHOLD:
            dups.add(i)
    return dups


def _iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x0, y0 = max(ax, bx), max(ay, by)
    x1, y1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


class ClassroomCapture:
    """Runs one classroom capture through detection, anti-spoofing and recognition."""

    def __init__(self, detector, aligner, spoof, recognizer, db):
        self.detector = detector
        self.aligner = aligner
        self.spoof = spoof
        self.recognizer = recognizer
        self.db = db

    # ---------- tracking across a burst ----------

    def _track(self, frames):
        """
        Groups detections of the same face across the burst (students sit
        still, so overlapping boxes are the same person). Each track keeps
        every crop's spoof score and its largest crop for recognition.
        """
        tracks = []
        for frame in frames:
            for crop, box, face_px in self.detector.detect_faces(
                frame, min_size=config.CLASSROOM_MIN_FACE_PX
            ):
                score = self.spoof.ml_spoof_score(crop)
                best, best_iou = None, 0.3
                for t in tracks:
                    iou = _iou(t["box"], box)
                    if iou > best_iou:
                        best, best_iou = t, iou
                if best is None:
                    best = {"box": box, "crop": crop, "face_px": face_px, "scores": [], "hits": 0}
                    tracks.append(best)
                elif face_px > best["face_px"]:
                    best.update(box=box, crop=crop, face_px=face_px)
                best["hits"] += 1
                if score is not None:
                    best["scores"].append(score)

        # In a burst, ignore one-off detections (usually false positives).
        if len(frames) >= 3:
            tracks = [t for t in tracks if t["hits"] >= max(2, len(frames) // 3)]
        return sorted(tracks, key=lambda t: t["box"][0])

    # ---------- main entry point ----------

    def process(self, frames, session_id, persist=True):
        frames = [f for f in frames if f is not None and getattr(f, "size", 0)]
        if not frames:
            raise ValueError("No usable image in this capture")

        tracks = self._track(frames)
        stored = self.db.get_all_embeddings()
        emb_dict = {sid: d["embedding"] for sid, d in stored.items()}

        candidates = []
        for t in tracks:
            match = {"student_id": None, "confidence": 0.0}
            if emb_dict:
                aligned = self.aligner.align_face(t["crop"])
                emb = self.recognizer.generate_embedding(aligned)
                m = self.recognizer.match_face(emb, emb_dict, threshold=0.0)
                match = {"student_id": m["student_id"], "confidence": float(m["confidence"])}
            ml = float(np.mean(t["scores"])) if t["scores"] else None
            candidates.append({"track": t, "ml": ml, **match})

        dups = mark_duplicates(candidates)
        dup_ids = {candidates[j]["student_id"] for j in dups}

        faces = []
        for i, c in enumerate(candidates):
            ev = evaluate_face(
                c["ml"], c, c["track"]["face_px"],
                duplicate=i in dups,
                shares_identity=i not in dups and c["student_id"] in dup_ids,
            )
            sid = ev["student_id"]
            ev.update(
                face_index=i + 1,
                box=list(c["track"]["box"]),
                face_px=c["track"]["face_px"],
                frames_seen=c["track"]["hits"],
                student_name=stored[sid]["name"] if sid in stored else None,
                alert_id=None,
            )
            faces.append(ev)

        if persist:
            self._persist(faces, session_id)

        counts = {s: sum(1 for f in faces if f["status"] == s) for s in (PRESENT, NEEDS_REVIEW, FLAGGED, UNKNOWN)}
        return {
            "session_id": session_id,
            "frames_used": len(frames),
            "faces_detected": len(faces),
            "counts": counts,
            "faces": faces,
            "annotated_image": self.annotate(frames[-1], faces),
            "enrolled_students": len(stored),
        }

    def _persist(self, faces, session_id):
        now = datetime.now(timezone.utc).isoformat()
        records = {}
        for f in faces:
            record = None
            if f["student_id"]:
                record, _ = self.db.upsert_classroom_record(
                    student_id=f["student_id"],
                    student_name=f["student_name"] or f["student_id"],
                    session_id=session_id,
                    confidence=f["confidence"],
                    spoof_probability=f["spoof_probability"] or 0.0,
                    status=f["status"],
                    reason=" ".join(f["reasons"]),
                )
                f["attendance_id"] = record.id
                records[record.id] = record
            if f["status"] in (NEEDS_REVIEW, FLAGGED):
                alert = {
                    "alert_id": str(uuid.uuid4()),
                    "session_id": session_id,
                    "student_id": f["student_id"],
                    "risk_score": f["risk_score"],
                    "severity": f["severity"] or "low",
                    "signals": f["signals"],
                    "reasons": f["reasons"],
                    "created_at": now,
                }
                self.db.record_explainable_alert(
                    alert, f["status"], attendance_id=record.id if record else None
                )
                f["alert_id"] = alert["alert_id"]
        # Several faces can share one record (duplicates); report its final status.
        for f in faces:
            if f.get("attendance_id") in records:
                f["recorded_status"] = records[f["attendance_id"]].status

    # ---------- annotated preview (kept in memory, never saved) ----------

    @staticmethod
    def annotate(frame, faces):
        img = frame.copy()
        scale = max(1.0, img.shape[1] / 900.0)
        for f in faces:
            x, y, w, h = f["box"]
            color = STATUS_COLORS[f["status"]]
            cv2.rectangle(img, (x, y), (x + w, y + h), color, max(2, int(2 * scale)))
            label = f"#{f['face_index']} {f['student_id'] or 'Unknown'} - {f['status'].replace('_', ' ')}"
            fs = 0.5 * scale
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
            ty = max(th + 6, y - 6)
            cv2.rectangle(img, (x, ty - th - 6), (x + tw + 8, ty + 4), color, -1)
            cv2.putText(img, label, (x + 4, ty), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)
        # Downscale the preview to keep the response small
        if img.shape[1] > 1280:
            r = 1280 / img.shape[1]
            img = cv2.resize(img, (1280, int(img.shape[0] * r)))
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return "data:image/jpeg;base64," + base64.b64encode(buf).decode() if ok else None
