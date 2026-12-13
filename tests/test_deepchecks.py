"""DeepChecks suites on the real fixtures (2 cities x 2 years).

Integrity must pass; drift between the two fixture years is measured and only
severe drift fails. HTML reports are written to reports/deepchecks/ so CI can
upload them as artefacts.
"""

from __future__ import annotations

import pandas as pd
import pytest

from conftest import fixture_files, requires_fixtures

pytest.importorskip("deepchecks")
pytest.importorskip("pyarrow")

from solarsense.quality import (  # noqa: E402
    DEEPCHECKS_DIR,
    run_drift,
    run_integrity,
    severe_drift,
    split_years,
)
from solarsense.validate import load_raw, validate_frame  # noqa: E402

pytestmark = requires_fixtures


@pytest.fixture(scope="module")
def raw():
    return load_raw(fixture_files()[0].parent)


def test_integrity_gate_passes(raw):
    failed = run_integrity(raw, DEEPCHECKS_DIR)
    assert failed == [], f"DeepChecks integrity failed: {failed}"
    assert (DEEPCHECKS_DIR / "integrity_gate.html").exists()


def test_integrity_gate_catches_duplicates(raw):
    broken = pd.concat([raw, raw.head(200)], ignore_index=True)
    assert run_integrity(broken, out_dir=None), "duplicates should fail the gate"


def test_no_severe_drift_between_years(raw):
    clean, _ = validate_frame(raw)
    years = sorted(pd.to_datetime(clean["date"]).dt.year.unique())
    train, test = split_years(clean, years[:1], years[1:])
    scores = run_drift(train, test, DEEPCHECKS_DIR)
    assert set(scores) == set(clean.columns[5:])
    assert not severe_drift(scores), f"severe drift: {severe_drift(scores)}"
    assert (DEEPCHECKS_DIR / "drift.html").exists()
