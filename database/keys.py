"""
Loads the AES-256 key used to encrypt face embeddings.

Order of precedence:
  1. SMARTATTEND_AES_KEY environment variable (64 hex characters).
  2. instance/aes.key, a git-ignored file created automatically on first run.

The key is never stored in the source code.
"""

import os
import secrets

import config

# The key that older versions hardcoded in db_handler.py. It is already public
# in the repository history, so it protects nothing. It is kept only so that
# databases created by older versions can be re-encrypted with the new key.
LEGACY_KEY = b"SmartAttendance!SmartAttendance!"


def _parse_hex(value):
    try:
        key = bytes.fromhex(value.strip())
    except ValueError:
        raise ValueError("SMARTATTEND_AES_KEY must be 64 hexadecimal characters")
    if len(key) != 32:
        raise ValueError("SMARTATTEND_AES_KEY must decode to exactly 32 bytes (AES-256)")
    return key


def load_key(instance_dir=None, env_value=None):
    env_value = env_value if env_value is not None else config.AES_KEY_HEX
    if env_value:
        return _parse_hex(env_value)

    instance_dir = instance_dir or config.INSTANCE_DIR
    path = os.path.join(instance_dir, "aes.key")
    if os.path.exists(path):
        with open(path, "r") as f:
            return _parse_hex(f.read())

    os.makedirs(instance_dir, exist_ok=True)
    key = secrets.token_bytes(32)
    # Create the file readable by the owner only.
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(key.hex())
    print(f"🔑 Generated a new embedding key in {path} (keep this file private)")
    return key
