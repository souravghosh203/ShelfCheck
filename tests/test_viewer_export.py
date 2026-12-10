import json

import pytest

from shelfcheck.viewer import build_html


def tiny_report(label="x</script><b>"):
    return {"schema": "shelfcheck.report/1", "image": label, "planogram": "p", "compliance_pct": 100.0, "counts": {},
            "rows": [{"row": 0, "slots": []}], "extras": [], "facings": [], "n_rows_detected": 1, "timing_ms": {}, "meta": {}}


def test_demo_page_is_self_contained():
    h = build_html(None, inline_vendor=True)
    assert h.startswith("<!doctype html>") and "THREE" in h and 'id="shelf-data" type="application/json">null<' in h


def test_report_is_embedded_and_cannot_break_out_of_the_script_tag():
    h = build_html(tiny_report(), inline_vendor=False)
    start = h.index('id="shelf-data"')
    blob = h[h.index(">", start) + 1: h.index("</script>", start)]
    assert "</script" not in blob and "<b>" not in blob
    assert json.loads(blob)["image"] == "x</script><b>"                  # round-trips exactly


def test_rejects_non_report_input():
    with pytest.raises(ValueError):
        build_html({"hello": "world"})
