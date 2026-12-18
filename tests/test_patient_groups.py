"""Tests for shared patient grouping and split validation (synthetic data only)."""

import numpy as np
import pandas as pd
import pytest

from oncoomics.pipelines.tissue.settings import GROUP_COLUMN, PATIENT_ID_LENGTH
from oncoomics.pipelines.tissue.splits import build_patient_groups, validate_patient_split


def _manifest(barcodes, sample_ids) -> pd.DataFrame:
    return pd.DataFrame({GROUP_COLUMN: barcodes, "sampleID": sample_ids})


def test_prefix_length_is_tcga_patient_barcode():
    assert PATIENT_ID_LENGTH == 12


def test_valid_barcodes_preserved():
    m = _manifest(["TCGA-AA-0001", "TCGA-AA-0002"], ["TCGA-AA-0001-01", "TCGA-AA-0002-01"])
    assert build_patient_groups(m).tolist() == ["TCGA-AA-0001", "TCGA-AA-0002"]


def test_missing_barcode_uses_sample_prefix():
    m = _manifest([None, np.nan], ["TCGA-AA-0001-01A", "TCGA-AA-0002-11A"])
    assert build_patient_groups(m).tolist() == ["TCGA-AA-0001", "TCGA-AA-0002"]


def test_valid_barcode_whitespace_is_stripped():
    m = _manifest(["  TCGA-AA-0001\t", "TCGA-AA-0001"], ["TCGA-AA-0001-01", "TCGA-AA-0001-11"])
    g = build_patient_groups(m)
    assert g.tolist() == ["TCGA-AA-0001", "TCGA-AA-0001"]


def test_empty_barcode_treated_as_missing():
    m = _manifest([""], ["TCGA-AA-0001-01"])
    assert build_patient_groups(m).tolist() == ["TCGA-AA-0001"]


def test_whitespace_barcode_treated_as_missing():
    m = _manifest(["   \t"], ["TCGA-AA-0001-01"])
    assert build_patient_groups(m).tolist() == ["TCGA-AA-0001"]


def test_same_patient_shares_group_and_different_patients_differ():
    m = _manifest(
        ["TCGA-AA-0001", None, "TCGA-AA-0002"],
        ["TCGA-AA-0001-01", "TCGA-AA-0001-11", "TCGA-AA-0002-01"],
    )
    g = build_patient_groups(m)
    assert g[0] == g[1]
    assert g[0] != g[2]


def test_missing_sample_id_with_fallback_raises():
    m = _manifest([None], [None])
    with pytest.raises(ValueError, match="Cannot derive patient ID"):
        build_patient_groups(m)


def test_empty_sample_id_with_fallback_raises():
    m = _manifest(["  "], [""])
    with pytest.raises(ValueError, match="Cannot derive patient ID"):
        build_patient_groups(m)


def test_too_short_sample_id_raises():
    m = _manifest([None], ["TCGA-AA"])
    with pytest.raises(ValueError, match="shorter than"):
        build_patient_groups(m)


def test_missing_sample_id_ok_when_barcode_present():
    m = _manifest(["TCGA-AA-0001"], [None])
    assert build_patient_groups(m).tolist() == ["TCGA-AA-0001"]


@pytest.mark.parametrize("drop", [GROUP_COLUMN, "sampleID"])
def test_missing_required_column_raises(drop):
    m = _manifest(["TCGA-AA-0001"], ["TCGA-AA-0001-01"]).drop(columns=drop)
    with pytest.raises(ValueError, match="missing required column"):
        build_patient_groups(m)


def test_order_length_and_manifest_preserved():
    m = _manifest(
        ["TCGA-BB-0002", None, "TCGA-AA-0001", ""],
        ["TCGA-BB-0002-01", "TCGA-CC-0003-01", "TCGA-AA-0001-01", "TCGA-DD-0004-01"],
        )
    m.index = [10, 20, 30, 40]
    before = m.copy()
    g = build_patient_groups(m)
    assert isinstance(g, np.ndarray)
    assert g.tolist() == ["TCGA-BB-0002", "TCGA-CC-0003", "TCGA-AA-0001", "TCGA-DD-0004"]
    pd.testing.assert_frame_equal(m, before)


GROUPS = np.array(["P1", "P1", "P2", "P3", "P3", "P4"], dtype=object)


def test_valid_split_passes():
    validate_patient_split(GROUPS, np.array([0, 1, 2]), np.array([3, 4, 5]))


def test_patient_in_both_partitions_raises():
    with pytest.raises(ValueError, match="Patient leakage") as exc:
        validate_patient_split(GROUPS, np.array([0, 2, 3]), np.array([1, 4, 5]))
    assert "P1" in str(exc.value)


def test_multi_sample_patient_split_across_partitions_raises():
    # P3 has two samples, one on each side.
    with pytest.raises(ValueError, match="Patient leakage"):
        validate_patient_split(GROUPS, np.array([0, 1, 3]), np.array([4, 5]))


def test_multi_sample_patient_kept_together_passes():
    validate_patient_split(GROUPS, np.array([0, 1, 3, 4]), np.array([2, 5]))


@pytest.mark.parametrize("bad", [None, np.nan, "", "  "])
def test_invalid_group_ids_rejected(bad):
    groups = np.array(["P1", bad, "P2"], dtype=object)
    with pytest.raises(ValueError, match="missing or empty"):
        validate_patient_split(groups, np.array([0, 1]), np.array([2]))


def test_out_of_range_indices_rejected():
    with pytest.raises(ValueError, match="out of range"):
        validate_patient_split(GROUPS, np.array([0]), np.array([99]))


def test_index_equal_to_group_count_rejected():
    with pytest.raises(ValueError, match="out of range"):
        validate_patient_split(GROUPS, np.array([0]), np.array([len(GROUPS)]))


@pytest.mark.parametrize("which", ["train", "validation"])
@pytest.mark.parametrize("neg", [-1, -len(GROUPS)])
def test_negative_indices_rejected(which, neg):
    train, val = np.array([0, 1]), np.array([3, 4])
    if which == "train":
        train = np.array([0, neg])
    else:
        val = np.array([3, neg])
    with pytest.raises(ValueError, match="non-negative"):
        validate_patient_split(GROUPS, train, val)


@pytest.mark.parametrize("which", ["train", "validation"])
def test_duplicate_indices_rejected(which):
    train, val = np.array([0, 1]), np.array([3, 4])
    if which == "train":
        train = np.array([0, 1, 1])
    else:
        val = np.array([3, 4, 3])
    with pytest.raises(ValueError, match="duplicates"):
        validate_patient_split(GROUPS, train, val)
