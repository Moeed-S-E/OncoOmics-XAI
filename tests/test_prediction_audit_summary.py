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


TRAINING_COMMIT = "30bb2a12988bf4ff925cf26c354f2d390b3c9f50"


def _committed():
    return json.loads(A.OUT.read_text())


@needs_data
def test_committed_summary_is_up_to_date():
    assert A.main(["--check"]) == 0


# Historical training provenance is separate from this checkout --------------------------------------------

def test_training_revision_comes_from_evaluation_reports_only():
    tp = A.build_summary()["training_provenance"]
    for path in A.EVALUATIONS:
        assert json.loads(path.read_text())["git_commit"] == tp["git_commit_per_report"][str(path)]
    assert tp["git_commit"] == TRAINING_COMMIT and tp["consistent"] is True


def test_committed_training_provenance_is_the_recorded_one():
    c = _committed()
    assert c["training_provenance"]["git_commit"] == TRAINING_COMMIT
    for path in A.EVALUATIONS:
        assert c["recorded_provenance"][str(path)]["git_commit"] == TRAINING_COMMIT


def test_current_head_never_appears_as_training_provenance(monkeypatch):
    real = A._git
    monkeypatch.setattr(A, "_git", lambda *a: "f" * 40 + "\n" if a[:1] == ("rev-parse",) else real(*a))
    s = A.build_summary()
    assert s["generation_context"]["git_head_at_generation"] == "f" * 40
    assert "f" * 40 not in json.dumps(comparable_without_context(s))
    assert s["training_provenance"]["git_commit"] == TRAINING_COMMIT


def comparable_without_context(summary):
    return A.comparable(summary)


def test_later_unrelated_commit_does_not_invalidate_summary(monkeypatch):
    """A new HEAD, and files becoming tracked, change only generation_context."""
    committed = A.build_summary()
    real = A._git

    def later(*args):
        if args[:1] == ("rev-parse",):
            return "1" * 40 + "\n"
        if args[:1] == ("ls-files",):
            return "\n".join(A.audited_paths()) + "\n"        # everything now tracked
        return real(*args)

    monkeypatch.setattr(A, "_git", later)
    fresh = A.build_summary()
    assert fresh["generation_context"] != committed["generation_context"]
    assert A.differences(committed, fresh) == []
    assert A.render(A.comparable(committed)) == A.render(A.comparable(fresh))


# Freshness is still strict about everything that matters --------------------------------------------------

def test_changed_source_artifact_is_detected(monkeypatch):
    committed = A.build_summary()
    target = "models/tissue/tissue_rna_logreg_shared_v1/pipeline.joblib"
    real = A.sha256_file
    monkeypatch.setattr(A, "sha256_file", lambda p: "0" * 64 if str(p).endswith(target) else real(p))
    problems = A.differences(committed, A.build_summary())
    assert f"file changed: {target}" in problems


def test_missing_source_artifact_is_detected(monkeypatch):
    committed = A.build_summary()
    target = "models/tissue/tissue_rna_logreg_v1/features.json"
    real = A._hashes

    def without(paths):
        found, missing = real(paths)
        found.pop(target)
        return found, missing + [target]

    monkeypatch.setattr(A, "_hashes", without)
    fresh = A.build_summary()
    assert f"file no longer present: {target}" in A.differences(committed, fresh)
    assert target in fresh["unreproducible_or_missing"]["missing_files"]


def test_changed_recorded_provenance_is_detected():
    committed = A.build_summary()
    tampered = json.loads(json.dumps(committed))
    key = str(A.EVALUATIONS[0])
    tampered["recorded_provenance"][key]["git_commit"] = "11269b4cad7643450e13fbadfba522385a970a8d"
    tampered["training_provenance"]["git_commit"] = "11269b4cad7643450e13fbadfba522385a970a8d"
    problems = A.differences(tampered, committed)
    assert "section changed: recorded_provenance" in problems and "section changed: training_provenance" in problems


def test_changed_check_results_or_eligibility_are_detected():
    committed = A.build_summary()
    tampered = json.loads(json.dumps(committed))
    tampered["current_verified"]["any_ready"] = True
    assert A.differences(tampered, committed) == ["current_verified: checks, measurements or eligibility changed"]


def test_generation_is_deterministic_apart_from_context():
    a, b = A.build_summary(), A.build_summary()
    assert A.render(a) == A.render(b)
    assert set(a) - set(A.comparable(a)) == {"generation_context"}


def test_check_reports_missing_and_invalid_file(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(A, "OUT", tmp_path / "nope.json")
    monkeypatch.setattr(A, "ROOT", Path("."))
    assert A.main(["--check"]) == 1 and "missing" in capsys.readouterr().out


def test_summary_states_training_commit_does_not_contain_hashed_files():
    """The note is static text (so a shallow clone cannot change --check); here it is verified where the commit exists."""
    import subprocess

    notes = " ".join(_committed()["unreproducible_or_missing"]["notes"])
    assert "does not contain the prediction code, models or reports" in notes and "sha256" in notes
    assert "may not be contained" not in notes
    commit = _committed()["training_provenance"]["git_commit"]
    probe = subprocess.run(["git", "cat-file", "-e", f"{commit}^{{commit}}"], capture_output=True)
    if probe.returncode != 0:
        pytest.skip("training commit not available in this clone")
    in_commit = set(subprocess.run(["git", "ls-tree", "-r", "--name-only", commit], capture_output=True, text=True).stdout.split())
    hashed = [f for f in _committed()["current_verified"]["file_sha256"] if not f.startswith("data/")]
    assert hashed and not [f for f in hashed if f in in_commit]
