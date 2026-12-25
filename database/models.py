from sqlalchemy import Column, Integer, String, Float, DateTime, LargeBinary, Text
from sqlalchemy.ext.declarative import declarative_base
from datetime import datetime

Base = declarative_base()


class Student(Base):
    __tablename__ = "students"

    id = Column(Integer, primary_key=True)
    student_id = Column(String(50), unique=True, nullable=False)
    name = Column(String(100), nullable=False)
    embedding = Column(LargeBinary, nullable=False)  # encrypted embedding
    enrolled_at = Column(DateTime, default=datetime.utcnow)

    def __repr__(self):
        return f"<Student {self.student_id} - {self.name}>"


class AttendanceRecord(Base):
    __tablename__ = "attendance"

    id = Column(Integer, primary_key=True)
    student_id = Column(String(50), nullable=False)
    student_name = Column(String(100), nullable=False)
    session_id = Column(String(100), nullable=False)
    confidence = Column(Float, nullable=False)
    spoof_probability = Column(Float, nullable=False)
    # PRESENT / ABSENT, plus NEEDS_REVIEW / FLAGGED from classroom capture
    status = Column(String(20), nullable=False)
    timestamp = Column(DateTime, default=datetime.utcnow)
    # Human-readable reason for the status (classroom capture fills this in)
    reason = Column(Text, nullable=True)
    # Where the record came from: "live" (single-face session) or "classroom"
    source = Column(String(20), nullable=True, default="live")
    # Faculty review (set once a person has decided; the system then leaves
    # the record alone)
    review_decision = Column(String(20), nullable=True)  # APPROVED / REJECTED / MANUAL
    review_note = Column(Text, nullable=True)
    reviewed_by = Column(String(100), nullable=True)
    reviewed_at = Column(DateTime, nullable=True)
    status_before_review = Column(String(20), nullable=True)

    def __repr__(self):
        return f"<Attendance {self.student_id} - {self.status}>"


class ExplainableAlert(Base):
    """
    Alert in the shape defined by the SmartAttend-X handoff document:
    a risk score, the signals behind it (value, weight, contribution)
    and an ordered list of human-readable reasons.
    """

    __tablename__ = "explainable_alerts"

    id = Column(Integer, primary_key=True)
    alert_id = Column(String(36), unique=True, nullable=False)
    session_id = Column(String(100), nullable=False)
    student_id = Column(String(50), nullable=True)  # None = unidentified face
    attendance_id = Column(Integer, nullable=True)
    risk_score = Column(Float, nullable=False)
    severity = Column(String(10), nullable=False)  # low / medium / high
    status = Column(String(20), nullable=False)  # NEEDS_REVIEW / FLAGGED
    signals_json = Column(Text, nullable=False)
    reasons_json = Column(Text, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    def __repr__(self):
        return f"<ExplainableAlert {self.alert_id} {self.severity}>"


class SpoofAlert(Base):
    __tablename__ = "spoof_alerts"

    id = Column(Integer, primary_key=True)
    session_id = Column(String(100), nullable=False)
    spoof_probability = Column(Float, nullable=False)
    blink_count = Column(Integer, nullable=False)
    head_movement = Column(Float, nullable=False)
    ear_value = Column(Float, nullable=False)
    reason = Column(String(500), nullable=False)
    timestamp = Column(DateTime, default=datetime.utcnow)

    def __repr__(self):
        return f"<SpoofAlert {self.session_id} - {self.spoof_probability}>"
