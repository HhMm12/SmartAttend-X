import numpy as np
import pickle
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
import json
from datetime import datetime
from database.models import (
    Base,
    Student,
    AttendanceRecord,
    SpoofAlert,
    ExplainableAlert,
)
from database.keys import load_key, LEGACY_KEY
from Crypto.Cipher import AES
from Crypto.Util.Padding import pad, unpad
import config


class DatabaseHandler:
    def __init__(self, db_path=None, key=None):
        # Create SQLite database
        db_path = db_path or config.DB_PATH
        self.engine = create_engine(f"sqlite:///{db_path}")
        Base.metadata.create_all(self.engine)
        Session = sessionmaker(bind=self.engine)
        self.session = Session()

        self._add_missing_columns()

        # AES-256 key: from SMARTATTEND_AES_KEY or a git-ignored key file
        self.key = key or load_key()
        self._migrate_legacy_key()

        print("✅ Database initialized")

    # Columns added after the minor project. create_all() makes new tables but
    # never alters existing ones, so older attendance.db files get them here.
    _NEW_COLUMNS = {
        "attendance": {
            "reason": "TEXT",
            "source": "VARCHAR(20) DEFAULT 'live'",
            "review_decision": "VARCHAR(20)",
            "review_note": "TEXT",
            "reviewed_by": "VARCHAR(100)",
            "reviewed_at": "DATETIME",
            "status_before_review": "VARCHAR(20)",
        },
    }

    def _add_missing_columns(self):
        with self.engine.begin() as conn:
            for table, columns in self._NEW_COLUMNS.items():
                existing = {
                    row[1]
                    for row in conn.exec_driver_sql(f"PRAGMA table_info({table})")
                }
                for name, ddl in columns.items():
                    if name not in existing:
                        conn.exec_driver_sql(
                            f"ALTER TABLE {table} ADD COLUMN {name} {ddl}"
                        )

    def _migrate_legacy_key(self):
        """
        Older versions encrypted embeddings with a key hardcoded in this file.
        Re-encrypt any such rows with the current key (runs once, then no-ops).
        """
        if self.key == LEGACY_KEY:
            return
        migrated = 0
        for student in self.session.query(Student).all():
            try:
                self.decrypt_embedding(student.embedding)
                continue  # already uses the current key
            except Exception:
                pass
            try:
                embedding = self.decrypt_embedding(student.embedding, key=LEGACY_KEY)
            except Exception:
                print(f"⚠️  Could not decrypt embedding for {student.student_id}; re-enroll this student")
                continue
            student.embedding = self.encrypt_embedding(embedding)
            migrated += 1
        if migrated:
            self.session.commit()
            print(f"🔑 Re-encrypted {migrated} embedding(s) with the new key")

    # ---------- ENCRYPTION ----------

    def encrypt_embedding(self, embedding):
        """
        Encrypts numpy embedding array using AES-256
        """
        # Convert numpy array to bytes
        embedding_bytes = pickle.dumps(embedding)

        # AES encryption
        cipher = AES.new(self.key, AES.MODE_CBC)
        encrypted = cipher.encrypt(pad(embedding_bytes, AES.block_size))

        # Store IV + encrypted data together
        return cipher.iv + encrypted

    def decrypt_embedding(self, encrypted_data, key=None):
        """
        Decrypts AES-256 encrypted embedding back to numpy array
        """
        # Extract IV (first 16 bytes) and encrypted data
        iv = encrypted_data[:16]
        encrypted = encrypted_data[16:]

        # AES decryption
        cipher = AES.new(key or self.key, AES.MODE_CBC, iv)
        decrypted = unpad(cipher.decrypt(encrypted), AES.block_size)

        # Embeddings are always stored as numpy float arrays; refuse anything else
        embedding = pickle.loads(decrypted)
        if not isinstance(embedding, np.ndarray):
            raise ValueError("Decrypted data is not an embedding array")
        return embedding

    # ---------- STUDENT ENROLLMENT ----------

    def enroll_student(self, student_id, name, embedding):
        """
        Enrolls a new student with encrypted embedding
        """
        # Check if already enrolled
        existing = self.session.query(Student).filter_by(student_id=student_id).first()

        if existing:
            # Update existing embedding
            existing.embedding = self.encrypt_embedding(embedding)
            self.session.commit()
            print(f"✅ Updated enrollment for {name}")
            return True

        # Create new student record
        student = Student(
            student_id=student_id,
            name=name,
            embedding=self.encrypt_embedding(embedding),
        )
        self.session.add(student)
        self.session.commit()
        print(f"✅ Enrolled new student: {name} ({student_id})")
        return True

    def get_all_embeddings(self):
        """
        Returns all stored embeddings as dict
        Format: {student_id: (name, embedding)}
        """
        students = self.session.query(Student).all()
        embeddings = {}

        for student in students:
            embedding = self.decrypt_embedding(student.embedding)
            embeddings[student.student_id] = {
                "name": student.name,
                "embedding": embedding,
            }

        return embeddings

    def get_student(self, student_id):
        """
        Returns a single student record
        """
        return self.session.query(Student).filter_by(student_id=student_id).first()

    # ---------- ATTENDANCE RECORDING ----------

    def record_attendance(
        self,
        student_id,
        student_name,
        session_id,
        confidence,
        spoof_probability,
        status,
    ):
        """
        Records attendance entry in database
        """
        record = AttendanceRecord(
            student_id=student_id,
            student_name=student_name,
            session_id=session_id,
            confidence=confidence,
            spoof_probability=spoof_probability,
            status=status,
        )
        self.session.add(record)
        self.session.commit()
        print(f"✅ Attendance recorded: {student_name} - {status}")
        return True

    def get_attendance_by_session(self, session_id):
        """
        Returns all attendance records for a session
        """
        return (
            self.session.query(AttendanceRecord).filter_by(session_id=session_id).all()
        )

    def get_all_attendance(self):
        """
        Returns all attendance records
        """
        return self.session.query(AttendanceRecord).all()

    # ---------- SPOOF ALERTS ----------

    def record_spoof_alert(
        self,
        session_id,
        spoof_probability,
        blink_count,
        head_movement,
        ear_value,
        reason,
    ):
        """
        Records a spoof alert in database
        """
        alert = SpoofAlert(
            session_id=session_id,
            spoof_probability=spoof_probability,
            blink_count=blink_count,
            head_movement=head_movement,
            ear_value=ear_value,
            reason=reason,
        )
        self.session.add(alert)
        self.session.commit()
        print(f"⚠️  Spoof alert recorded: probability {spoof_probability}")
        return True

    def get_spoof_alerts(self, session_id=None):
        """
        Returns spoof alerts, optionally filtered by session
        """
        if session_id:
            return self.session.query(SpoofAlert).filter_by(session_id=session_id).all()
        return self.session.query(SpoofAlert).all()

    # ---------- CLASSROOM CAPTURE ----------

    # How much each status "outranks" the others when a student is seen more
    # than once in a session. A later, weaker result never overwrites a
    # stronger one (e.g. an uncertain capture cannot undo PRESENT), and a
    # proxy suspicion (FLAGGED) always surfaces for the faculty member.
    STATUS_RANK = {"NEEDS_REVIEW": 1, "PRESENT": 2, "ABSENT": 3, "FLAGGED": 3}

    def upsert_classroom_record(
        self, student_id, student_name, session_id, confidence,
        spoof_probability, status, reason,
    ):
        """
        Creates or updates the attendance record for one student from a
        classroom capture. Returns (record, changed).
        """
        record = (
            self.session.query(AttendanceRecord)
            .filter_by(student_id=student_id, session_id=session_id)
            .first()
        )
        if record is None:
            record = AttendanceRecord(
                student_id=student_id,
                student_name=student_name,
                session_id=session_id,
                confidence=confidence,
                spoof_probability=spoof_probability,
                status=status,
                reason=reason,
                source="classroom",
            )
            self.session.add(record)
            self.session.commit()
            return record, True

        if self._is_locked(record):
            return record, False

        old_rank = self.STATUS_RANK.get(record.status, 0)
        new_rank = self.STATUS_RANK.get(status, 0)
        if new_rank > old_rank or (new_rank == old_rank and confidence > (record.confidence or 0)):
            record.status = status
            record.confidence = confidence
            record.spoof_probability = spoof_probability
            record.reason = reason
            record.source = "classroom"
            self.session.commit()
            return record, True
        return record, False

    def _is_locked(self, record):
        """Records a faculty member has already decided on are never changed automatically."""
        return record.reviewed_at is not None

    def record_explainable_alert(self, alert, status, attendance_id=None):
        row = ExplainableAlert(
            alert_id=alert["alert_id"],
            session_id=alert["session_id"],
            student_id=alert.get("student_id"),
            attendance_id=attendance_id,
            risk_score=alert["risk_score"],
            severity=alert["severity"],
            status=status,
            signals_json=json.dumps(alert["signals"]),
            reasons_json=json.dumps(alert["reasons"]),
        )
        self.session.add(row)
        self.session.commit()
        return row

    def get_explainable_alerts(self, session_id=None, attendance_id=None):
        q = self.session.query(ExplainableAlert)
        if session_id:
            q = q.filter_by(session_id=session_id)
        if attendance_id is not None:
            q = q.filter_by(attendance_id=attendance_id)
        return q.order_by(ExplainableAlert.created_at.desc()).all()

    @staticmethod
    def alert_to_dict(row):
        return {
            "alert_id": row.alert_id,
            "session_id": row.session_id,
            "student_id": row.student_id,
            "attendance_id": row.attendance_id,
            "risk_score": row.risk_score,
            "severity": row.severity,
            "status": row.status,
            "signals": json.loads(row.signals_json),
            "reasons": json.loads(row.reasons_json),
            "created_at": row.created_at.isoformat() + "Z" if row.created_at else None,
        }

    # ---------- FACULTY REVIEW QUEUE ----------

    REVIEWABLE = ("NEEDS_REVIEW", "FLAGGED")

    def get_review_queue(self):
        """Records waiting for a faculty decision, oldest first."""
        return (
            self.session.query(AttendanceRecord)
            .filter(AttendanceRecord.status.in_(self.REVIEWABLE))
            .filter(AttendanceRecord.reviewed_at.is_(None))
            .order_by(AttendanceRecord.timestamp.asc())
            .all()
        )

    def get_review_history(self, limit=50):
        return (
            self.session.query(AttendanceRecord)
            .filter(AttendanceRecord.reviewed_at.isnot(None))
            .order_by(AttendanceRecord.reviewed_at.desc())
            .limit(limit)
            .all()
        )

    def review_record(self, attendance_id, decision, reviewer, note=""):
        """
        Applies a faculty decision. decision: "approve" (mark PRESENT) or
        "reject" (mark ABSENT). Approving a FLAGGED record overrides a proxy
        suspicion, so it needs a note explaining why.
        Returns the updated record. Raises ValueError for invalid input.
        """
        decision = (decision or "").strip().lower()
        if decision not in ("approve", "reject"):
            raise ValueError("decision must be 'approve' or 'reject'")
        reviewer = (reviewer or "").strip()
        if not reviewer:
            raise ValueError("Enter the reviewer's name")
        note = (note or "").strip()

        record = self.session.get(AttendanceRecord, int(attendance_id))
        if record is None:
            raise ValueError("Attendance record not found")
        if record.reviewed_at is not None:
            raise ValueError("This record has already been reviewed")
        if record.status not in self.REVIEWABLE:
            raise ValueError(f"Record is {record.status}, not waiting for review")
        if decision == "approve" and record.status == "FLAGGED" and not note:
            raise ValueError("Add a note to approve a flagged record (it overrides a proxy alert)")

        record.status_before_review = record.status
        record.status = "PRESENT" if decision == "approve" else "ABSENT"
        record.review_decision = "APPROVED" if decision == "approve" else "REJECTED"
        record.review_note = note or None
        record.reviewed_by = reviewer[:100]
        record.reviewed_at = datetime.utcnow()
        self.session.commit()
        return record

    def mark_manual_decision(self, record, reviewer="Faculty", note=None):
        """A faculty member changed a status by hand; protect it from automatic updates."""
        if record.reviewed_at is None:
            record.status_before_review = record.status_before_review or record.status
        record.review_decision = "MANUAL"
        record.reviewed_by = reviewer
        record.review_note = note
        record.reviewed_at = datetime.utcnow()

    @staticmethod
    def record_to_dict(r):
        return {
            "id": r.id,
            "student_id": r.student_id,
            "name": r.student_name,
            "session_id": r.session_id,
            "confidence": r.confidence,
            "spoof_prob": r.spoof_probability,
            "status": r.status,
            "reason": r.reason,
            "source": r.source or "live",
            "timestamp": str(r.timestamp),
            "review_decision": r.review_decision,
            "review_note": r.review_note,
            "reviewed_by": r.reviewed_by,
            "reviewed_at": str(r.reviewed_at) if r.reviewed_at else None,
            "status_before_review": r.status_before_review,
        }
