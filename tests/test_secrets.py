import os
from pathlib import Path

import pytest

st = pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from src import jobs  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def test_uri_comes_from_streamlit_secrets_when_the_environment_has_none(monkeypatch):
    seen = {}

    def fake_get_store():
        seen["uri"] = os.environ.get("MONGODB_URI")
        s = jobs.MemoryStore()
        s.beat("w", jobs.utcnow())
        return s

    monkeypatch.setenv("MONGODB_URI", "")
    monkeypatch.setattr(jobs, "get_store", fake_get_store)
    st.cache_resource.clear()
    at = AppTest.from_file(APP, default_timeout=20)
    at.secrets["MONGODB_URI"] = "mongodb+srv://from-secrets"
    at.run()
    assert not at.exception and seen["uri"] == "mongodb+srv://from-secrets"
    st.cache_resource.clear()