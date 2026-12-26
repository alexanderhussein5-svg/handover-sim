from pathlib import Path
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest
from handover.storage import db

ROOT = Path(__file__).resolve().parents[1]


def _have_results():
    conn = db.connect()
    try:
        return conn.execute("SELECT COUNT(*) FROM results WHERE split = 'system'").fetchone()[0] > 0
    finally:
        conn.close()


@pytest.mark.skipif(not _have_results(), reason="run scripts/evaluate.py first")
@pytest.mark.parametrize("page", ["dashboard/app.py", "dashboard/pages/1_Live_Link.py",
                                  "dashboard/pages/2_Strategy_Comparison.py", "dashboard/pages/3_Model_Insights.py"])
def test_page_runs_without_errors(page):
    at = AppTest.from_file(str(ROOT / page), default_timeout=90).run()
    assert not at.exception
