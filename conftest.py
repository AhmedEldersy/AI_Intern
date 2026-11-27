import os

import pytest


def pytest_collection_modifyitems(config, items):
    has_key = bool(os.getenv("GROQ_API_KEY", "").strip())
    skip_groq = pytest.mark.skip(reason="GROQ_API_KEY is not set")
    skip_e2e = pytest.mark.skip(reason="requires GROQ_API_KEY and RUN_E2E=1 with the embedding model available")
    run_e2e = has_key and os.getenv("RUN_E2E") == "1"
    for item in items:
        if "groq" in item.keywords and not has_key:
            item.add_marker(skip_groq)
        if "e2e" in item.keywords and not run_e2e:
            item.add_marker(skip_e2e)
        if "groq" not in item.keywords and "e2e" not in item.keywords:
            item.add_marker(pytest.mark.offline)
