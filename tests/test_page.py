"""The results page: its template and the strength curves it draws."""

import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("make_page", ROOT / "scripts" / "make_page.py")
make_page = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_page)


def test_the_template_has_both_data_slots():
    template = (ROOT / "scripts" / "page_template.html").read_text(encoding="utf-8")
    assert template.count("__HERO__") == 1 and template.count("__SWEEP__") == 1


def test_sweep_uses_only_the_careful_tool():
    rows = pd.DataFrame([
        {"detector": "rules", "kind": "jump", "strength": 100.0, "naive_tool": False, "caught": True},
        {"detector": "rules", "kind": "jump", "strength": 100.0, "naive_tool": False, "caught": False},
        {"detector": "rules", "kind": "jump", "strength": 100.0, "naive_tool": True, "caught": True},
        {"detector": "forest", "kind": "jump", "strength": 100.0, "naive_tool": False, "caught": True},
    ])
    out = make_page.sweep(rows)
    assert out == {"jump": {"strength": [100.0], "rules": [0.5]}}
