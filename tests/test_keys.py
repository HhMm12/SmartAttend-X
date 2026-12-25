import numpy as np
import pytest

from database.keys import LEGACY_KEY, load_key
from database.db_handler import DatabaseHandler


def test_key_from_env_value():
    key = load_key(env_value="ab" * 32)
    assert key == bytes.fromhex("ab" * 32)


def test_bad_env_key_is_rejected():
    with pytest.raises(ValueError):
        load_key(env_value="too-short")


def test_key_file_is_generated_once_and_reused(tmp_path):
    first = load_key(instance_dir=str(tmp_path), env_value="")
    second = load_key(instance_dir=str(tmp_path), env_value="")
    assert len(first) == 32
    assert first == second
    assert first != LEGACY_KEY
    assert (tmp_path / "aes.key").stat().st_mode & 0o077 == 0  # owner-only


def test_embedding_round_trip(tmp_path):
    db = DatabaseHandler(db_path=str(tmp_path / "t.db"), key=b"k" * 32)
    emb = np.random.rand(512).astype(np.float32)
    assert np.allclose(db.decrypt_embedding(db.encrypt_embedding(emb)), emb)


def test_legacy_embeddings_are_reencrypted(tmp_path):
    path = str(tmp_path / "legacy.db")
    old = DatabaseHandler(db_path=path, key=LEGACY_KEY)
    emb = np.random.rand(512).astype(np.float32)
    old.enroll_student("S1", "Test Student", emb)
    old.session.close()

    new_key = b"n" * 32
    new = DatabaseHandler(db_path=path, key=new_key)
    stored = new.get_all_embeddings()["S1"]["embedding"]
    assert np.allclose(stored, emb)
    # and it now decrypts with the new key only
    raw = new.get_student("S1").embedding
    with pytest.raises(Exception):
        new.decrypt_embedding(raw, key=LEGACY_KEY)
