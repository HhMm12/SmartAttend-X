"""
Central configuration for SmartAttend-X.

Every value can be overridden with an environment variable, so features can be
switched off or tuned without editing code. Copy .env.example to .env (it is
git-ignored) or export the variables in your shell.
"""

import os


def _load_dotenv(path=".env"):
    """Read KEY=VALUE lines from .env without overriding real environment variables."""
    if not os.path.exists(path):
        return
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            value = value.strip().strip('"').strip("'")
            if value:
                os.environ.setdefault(key.strip(), value)


_load_dotenv()


def _flag(name, default):
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def _float(name, default):
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def _int(name, default):
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


# ── Storage ──
DB_PATH = os.environ.get("SMARTATTEND_DB", "attendance.db")
INSTANCE_DIR = os.environ.get("SMARTATTEND_INSTANCE_DIR", "instance")

# AES-256 key for face embeddings: 64 hex characters (32 bytes).
# If unset, a random key is generated once and stored in instance/aes.key,
# which is git-ignored.
AES_KEY_HEX = os.environ.get("SMARTATTEND_AES_KEY")

# ── Feature flags ──
FEATURE_CLASSROOM_CAPTURE = _flag("SMARTATTEND_CLASSROOM_CAPTURE", True)
FEATURE_REVIEW_QUEUE = _flag("SMARTATTEND_REVIEW_QUEUE", True)

# ── Classroom (multi-face) capture ──
# Frames grabbed from the camera for one classroom capture (a short burst).
CLASSROOM_BURST_FRAMES = _int("SMARTATTEND_BURST_FRAMES", 8)
# Smallest face (in pixels) the detector looks for in a classroom frame.
CLASSROOM_MIN_FACE_PX = _int("SMARTATTEND_MIN_FACE_PX", 48)
# Faces smaller than this are too small to verify and go to review.
CLASSROOM_VERIFY_MIN_FACE_PX = _int("SMARTATTEND_VERIFY_MIN_FACE_PX", 64)

# ── Decision thresholds (shared with the single-face pipeline) ──
SPOOF_REJECT_THRESHOLD = _float("SMARTATTEND_SPOOF_REJECT", 0.5)   # ML score > this = spoof
SPOOF_HIGH_THRESHOLD = _float("SMARTATTEND_SPOOF_HIGH", 0.9)       # high-confidence spoof
SPOOF_UNCERTAIN_THRESHOLD = _float("SMARTATTEND_SPOOF_UNCERTAIN", 0.3)  # 0.3–0.5 = unsure
MATCH_THRESHOLD = _float("SMARTATTEND_MATCH", 0.5)                 # cosine similarity
MATCH_CONFIDENT_THRESHOLD = _float("SMARTATTEND_MATCH_CONFIDENT", 0.6)
MATCH_POSSIBLE_THRESHOLD = _float("SMARTATTEND_MATCH_POSSIBLE", 0.4)

# Web server port
PORT = _int("SMARTATTEND_PORT", 5001)
