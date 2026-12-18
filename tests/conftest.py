import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("DATABASE_URL", "sqlite://")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def _skip_disk_db_seed(monkeypatch):
    """Avoid creating data_config/commerce.db on disk during TestClient lifespan startup."""
    import backend.main as main_mod
    monkeypatch.setattr(main_mod, "initialize_database", lambda: None)
