"""Tests for prediction input validation. Synthetic data only."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from oncoomics.prediction.validation import read_csv_safe, validate_frame

F = ["g1", "g2", "g3"]


def frame(**kw):
    base = {"g1": [1.0, 2.0], "g2": [3.0, 4.0], "g3": [5.0, 6.0]}
    base.update(kw)
    return pd.DataFrame(base)


def test_reorders_by_name_and_drops_unexpected():
    df = pd.DataFrame({"g3": [3.0], "extra": [9], "g1": [1.0], "g2": [2.0]})
    clean, rep = validate_frame(df, F)
    assert rep.ok
    assert list(clean.columns) == F
    assert clean.iloc[0].tolist() == [1.0, 2.0, 3.0]
    assert rep.unexpected_features == ["extra"]
    assert any("unexpected" in w for w in rep.warnings)
    assert list(clean.index) == ["row_0"]


def test_missing_feature_is_whole_frame_error():
    clean, rep = validate_frame(frame().drop(columns="g2"), F)
    assert not rep.ok
    assert rep.missing_features == ["g2"]
    assert clean.empty


def test_duplicate_columns_rejected():
    df = pd.DataFrame([[1.0, 2.0, 3.0, 4.0]], columns=["g1", "g2", "g3", "g1"])
    _, rep = validate_frame(df, F)
    assert not rep.ok and rep.duplicate_columns == ["g1"]


def test_sample_id_col_and_index():
    df = frame(sid=["a", "b"])
    clean, rep = validate_frame(df, F, sample_id_col="sid")
    assert rep.ok and list(clean.index) == ["a", "b"]
    assert "sid" not in rep.unexpected_features
    df2 = frame()
    df2.index = ["x", "y"]
    clean2, _ = validate_frame(df2, F)
    assert list(clean2.index) == ["x", "y"]
    _, rep3 = validate_frame(frame(), F, sample_id_col="nope")
    assert not rep3.ok


def test_generated_row_ids():
    clean, _ = validate_frame(frame(), F)
    assert list(clean.index) == ["row_0", "row_1"]


def test_duplicate_sample_ids_error():
    _, rep = validate_frame(frame(sid=["a", "a"]), F, sample_id_col="sid")
    assert not rep.ok and any("Duplicate sample ids" in e for e in rep.errors)


def test_empty_sample_id_rejected_row():
    clean, rep = validate_frame(frame(sid=["a", ""]), F, sample_id_col="sid")
    assert rep.ok and list(clean.index) == ["a"]
    assert "row_1" in rep.rejected_rows


def test_non_numeric_value_rejects_row_not_silently():
    df = frame(g2=[3.0, "oops"])
    df["sid"] = ["a", "b"]
    clean, rep = validate_frame(df, F, sample_id_col="sid")
    assert rep.ok
    assert list(clean.index) == ["a"]
    assert "b" in rep.rejected_rows and "g2" in rep.rejected_rows["b"]
    assert rep.non_numeric_columns == ["g2"]


def test_infinite_rejected():
    clean, rep = validate_frame(frame(g1=[np.inf, 1.0]), F)
    assert list(clean.index) == ["row_1"] and "row_0" in rep.rejected_rows


def test_all_rows_bad_is_error():
    clean, rep = validate_frame(frame(g1=["a", "b"]), F)
    assert not rep.ok and clean.empty


def test_nan_counted_not_filled():
    clean, rep = validate_frame(frame(g1=[np.nan, 1.0], g2=["", 4.0]), F)
    assert rep.ok and rep.n_missing_values == 2
    assert clean.isna().sum().sum() == 2


def test_numeric_strings_are_coerced():
    clean, rep = validate_frame(frame(g1=["1.5", "2"]), F)
    assert rep.ok and clean["g1"].tolist() == [1.5, 2.0]


def test_empty_frame():
    _, rep = validate_frame(pd.DataFrame(columns=F), F)
    assert not rep.ok


def test_input_not_mutated():
    df = frame()
    before = df.copy()
    validate_frame(df, F)
    pd.testing.assert_frame_equal(df, before)


def test_read_csv_safe_bytes_and_path(tmp_path):
    raw = b"sid,g1,g2\na,1,2\nb,3,4\n"
    assert read_csv_safe(raw).shape == (2, 3)
    p = tmp_path / "synthetic.csv"
    p.write_bytes(raw)
    assert read_csv_safe(p).shape == (2, 3)
    assert read_csv_safe(str(p)).shape == (2, 3)


def test_read_csv_safe_preserves_duplicate_headers():
    df = read_csv_safe(b"g1,g1,g2\n1,2,3\n")
    assert list(df.columns) == ["g1", "g1", "g2"]
    _, rep = validate_frame(df, ["g1", "g2"])
    assert rep.duplicate_columns == ["g1"] and not rep.ok


def test_read_csv_safe_size_cap():
    with pytest.raises(ValueError, match="too large"):
        read_csv_safe(b"a,b\n1,2\n", max_bytes=3)


@pytest.mark.parametrize("raw", [b"", b"   \n", b"\x00\x01\x02binary", b"\xff\xfe\xfa"])
def test_read_csv_safe_invalid(raw):
    with pytest.raises(ValueError):
        read_csv_safe(raw)


def test_read_csv_safe_malformed():
    with pytest.raises(ValueError, match="Invalid CSV"):
        read_csv_safe(b"a,b\n1,2,3,4,5\n6\n7,8,9,10,11,12\n")


def test_read_csv_safe_missing_file(tmp_path):
    with pytest.raises(ValueError):
        read_csv_safe(tmp_path / "missing.csv")


def test_read_csv_safe_does_not_evaluate_formulas():
    df = read_csv_safe(b"g1\n=1+1\n")
    assert df["g1"].iloc[0] == "=1+1"
