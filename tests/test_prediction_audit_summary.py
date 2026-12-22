"""The prediction audit summary is generated, deterministic and consistent with its sources."""
import hashlib
import json
from pathlib import Path

import pytest

from oncoomics.prediction.training import audit_summary as A

DATA_FILES = [p for p in A.AUDITED_FILES if p.startswith("data/")]
needs_data = pytest.mark.skipif(not all(Path(p).is_file() for p in DATA_FILES),
                                reason="git-ignored interim data not present")


def test_build_is_deterministic():
    assert A.render(A.build_summary()) == A.render(A.build_summary())


def test_no_wall_clock_field_at_top_level():
    s = A.build_summary()
    assert "created_utc" not in s and "created_utc" not in s["current_verified"]


def test_every_recorded_hash_matches_disk():
    s = A.build_summary()
    for rel, h in s["current_verified"]["file_sha256"].items():
        assert hashlib.sha256(Path(rel).read_bytes()).hexdigest() == h, rel


def test_check_results_copied_from_check_files():
    s = A.build_summary()["current_verified"]["checks"]
    for key, path in (("tissue", A.TISSUE_CHECKS), ("cfdna", A.CFDNA_CHECKS)):
        raw = json.loads(path.read_text())
        assert s[key]["results"] == {k: bool(v["pass"]) for k, v in raw.items()}
        assert s[key]["source_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_eligibility_matches_registry_and_none_ready():
    from oncoomics.prediction import registry

    s = A.build_summary()["current_verified"]
    assert s["eligibility"] == {m: e.eligibility for m, e in sorted(registry.load_registry().items())}
    assert s["any_ready"] is False


def test_historical_summary_preserved_and_quoted_not_regenerated():
    s = A.build_summary()["historical_reference"]
    assert s is not None
    h = json.loads(A.HISTORICAL.read_text())
    assert s["recorded_git_commit"] == h["git_commit"] and s["recorded_created_utc"] == h["created_utc"]
    assert s["discrepancies_fixed"] == h["discrepancies_fixed"]
    assert set(s["recorded_file_sha256_vs_current"]) == set(h["file_sha256"])


@needs_data
def test_committed_summary_is_up_to_date():
    assert A.main(["--check"]) == 0
