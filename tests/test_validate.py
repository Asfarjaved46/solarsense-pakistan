"""Schema, range and cleaning tests for validate.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from solarsense.config import POWER_PARAMETERS, RAW_COLUMNS, VALID_RANGES
from solarsense.validate import (
    DataValidationError,
    extraterrestrial_radiation,
    gap_lengths,
    load_raw,
    validate_frame,
)

from conftest import fixture_files, make_raw, requires_fixtures


def test_gap_lengths():
    missing = pd.Series([False, True, True, False, True])
    assert gap_lengths(missing).tolist() == [0, 2, 2, 0, 1]


def test_extraterrestrial_radiation_matches_fao56_example():
    # FAO-56 Example 8: 20 deg S on 3 September (day 246) -> Ra = 32.2 MJ/m^2/day
    assert extraterrestrial_radiation(-20.0, 246) == pytest.approx(32.2 / 3.6, rel=0.005)


def test_missing_clearness_index_is_derived(raw):
    raw["ALLSKY_KT"] = -999.0  # like NASA before 2001
    clean, report = validate_frame(raw)
    assert report.kt_missing_before_derivation == 1.0
    assert report.kt_values_derived == len(raw)
    assert clean["ALLSKY_KT"].between(0, 1).all()
    assert report.missing_share["ALLSKY_KT"] == 0.0


def test_clean_data_passes(raw):
    clean, report = validate_frame(raw)
    assert report.passed
    assert len(clean) == len(raw)
    assert list(clean.columns) == RAW_COLUMNS


def test_fill_value_becomes_missing_and_short_gap_is_filled(raw):
    raw.loc[10:12, "CLOUD_AMT"] = -999.0  # a 3-day gap: allowed
    clean, report = validate_frame(raw)
    assert report.fill_values_replaced == 3
    assert report.values_interpolated == 3
    assert clean["CLOUD_AMT"].notna().all()
    assert len(clean) == len(raw)
    # interpolated values lie between their neighbours
    lo, hi = sorted([raw.loc[9, "CLOUD_AMT"], raw.loc[13, "CLOUD_AMT"]])
    assert clean.loc[10:12, "CLOUD_AMT"].between(lo, hi).all()


def test_long_gap_rows_are_dropped(raw):
    raw.loc[50:54, "T2M"] = -999.0  # 5 days: too long to invent
    clean, report = validate_frame(raw)
    assert report.rows_dropped_long_gaps == 5
    assert len(clean) == len(raw) - 5
    assert clean["T2M"].notna().all()


def test_missing_date_counts_as_gap(raw):
    raw = raw.drop(index=[20, 21])  # NASA skipped two days entirely
    clean, report = validate_frame(raw)
    assert report.calendar_days_added == 2
    assert report.values_interpolated == 2 * len(POWER_PARAMETERS)
    assert len(clean) == len(raw) + 2


def test_too_much_missing_data_fails():
    raw = make_raw(days=100)
    raw.loc[0:9, "RH2M"] = -999.0  # 10% missing > 5% limit
    with pytest.raises(DataValidationError, match="RH2M is missing"):
        validate_frame(raw)


@pytest.mark.parametrize("value", [-0.5, 12.5])
def test_irradiance_out_of_range_fails(raw, value):
    raw.loc[5, "ALLSKY_SFC_SW_DWN"] = value
    with pytest.raises(DataValidationError, match="ALLSKY_SFC_SW_DWN"):
        validate_frame(raw)


def test_duplicate_dates_fail(raw):
    with pytest.raises(DataValidationError, match="duplicate"):
        validate_frame(pd.concat([raw, raw.iloc[[0]]], ignore_index=True))


def test_future_dates_fail(raw):
    future = make_raw(days=3, start=str((pd.Timestamp.today() + pd.Timedelta(days=30)).date()))
    with pytest.raises(DataValidationError, match="after"):
        validate_frame(pd.concat([raw, future], ignore_index=True))


def test_missing_column_fails(raw):
    with pytest.raises(DataValidationError, match="missing columns"):
        validate_frame(raw.drop(columns=["CLOUD_AMT"]))


def test_cities_are_cleaned_independently():
    a = make_raw("A", days=100)
    b = make_raw("B", days=100, seed=1)
    a.loc[40:41, "WS10M"] = np.nan  # gap in A must not be filled from B
    clean, report = validate_frame(pd.concat([a, b], ignore_index=True))
    assert report.cities == 2
    assert (clean.groupby("city").size() == 100).all()


def test_cities_in_same_grid_cell_fail():
    a = make_raw("Islamabad", days=50)
    b = a.assign(city="Rawalpindi")  # NASA returns the same cell for both
    with pytest.raises(DataValidationError, match="Islamabad and Rawalpindi have identical"):
        validate_frame(pd.concat([a, b], ignore_index=True))


def test_cities_sharing_only_sunlight_pass():
    a = make_raw("Larkana", days=50)
    b = make_raw("Sukkur", days=50, seed=1)
    b["ALLSKY_SFC_SW_DWN"] = a["ALLSKY_SFC_SW_DWN"]  # same ~1 deg solar cell, other weather
    _, report = validate_frame(pd.concat([a, b], ignore_index=True))
    assert report.passed


@requires_fixtures
def test_real_fixtures_pass_validation():
    pytest.importorskip("pyarrow")
    raw = load_raw(fixture_files()[0].parent)
    clean, report = validate_frame(raw)
    assert report.passed, report.failures
    assert report.cities >= 2
    for col, (low, high) in VALID_RANGES.items():
        assert clean[col].between(low, high).all(), col
