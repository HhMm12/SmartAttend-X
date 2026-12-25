import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)  # model paths in the modules are relative to the project root

# Never touch the real database or key file from tests.
_TMP = tempfile.mkdtemp(prefix="smartattend-tests-")
os.environ["SMARTATTEND_DB"] = os.path.join(_TMP, "test.db")
os.environ["SMARTATTEND_INSTANCE_DIR"] = os.path.join(_TMP, "instance")
os.environ.pop("SMARTATTEND_AES_KEY", None)
