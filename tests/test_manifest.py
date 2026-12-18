
import gzip

import pandas as pd
import pytest

from oncoomics.data.loaders.tcga import (
    get_sample_ids,
    read_tsv_header,
)
from oncoomics.data.manifests import build_manifest as manifest_module


def test_read_tsv_header(tmp_path):
    file_path = tmp_path / "matrix.tsv"
    file_path.write_text(
        "gene_id\tTCGA-01\tTCGA-02\n"
        "GENE1\t1.2\t2.3\n"
    )

    result = read_tsv_header(file_path)

    assert result == ["gene_id", "TCGA-01", "TCGA-02"]


def test_read_compressed_tsv_header(tmp_path):
    file_path = tmp_path / "matrix.tsv.gz"

    with gzip.open(file_path, "wt", encoding="utf-8") as file:
        file.write("gene_id\tTCGA-01\tTCGA-02\n")

    result = read_tsv_header(file_path, compressed=True)

    assert result == ["gene_id", "TCGA-01", "TCGA-02"]


def test_get_sample_ids(tmp_path):
    file_path = tmp_path / "matrix.tsv"
    file_path.write_text(
        "gene_id\tTCGA-01\tTCGA-02\tTCGA-03\n"
        "GENE1\t1\t2\t3\n"
    )

    result = get_sample_ids(file_path)

    assert result == {"TCGA-01", "TCGA-02", "TCGA-03"}


def test_get_sample_ids_empty_header(tmp_path):
    file_path = tmp_path / "empty.tsv"
    file_path.write_text("")

    with pytest.raises(StopIteration):
        get_sample_ids(file_path)


def test_build_manifest_intersects_all_modalities(monkeypatch, tmp_path):
    clinical = pd.DataFrame({
        "sampleID": ["S1", "S2", "S3", "S4"],
        "sample_type": [
            "Primary Tumor",
            "Solid Tissue Normal",
            "Primary Tumor",
            "Primary Tumor",
        ],
        "sample_type_id": ["01", "11", "01", "01"],
        "bcr_patient_barcode": ["P1", "P2", "P3", "P4"],
    })

    clinical_path = tmp_path / "clinical.tsv"
    clinical.to_csv(clinical_path, sep="\t", index=False)

    monkeypatch.setattr(
        manifest_module,
        "get_sample_ids",
        lambda path, compressed=False: (
            {"S1", "S2", "S3"}
            if compressed
            else {"S1", "S2", "S4"}
        ),
    )

    result = manifest_module.build_sample_manifest(
        clinical_path=clinical_path,
        methylation_path=tmp_path / "methylation.tsv.gz",
        rna_path=tmp_path / "rna.tsv",
    )

    assert set(result["sampleID"]) == {"S1", "S2"}
    assert len(result) == 2


def test_build_manifest_assigns_correct_labels(monkeypatch, tmp_path):
    clinical = pd.DataFrame({
        "sampleID": ["S1", "S2"],
        "sample_type": ["Primary Tumor", "Solid Tissue Normal"],
        "sample_type_id": ["01", "11"],
        "bcr_patient_barcode": ["P1", "P2"],
    })

    clinical_path = tmp_path / "clinical.tsv"
    clinical.to_csv(clinical_path, sep="\t", index=False)

    monkeypatch.setattr(
        manifest_module,
        "get_sample_ids",
        lambda path, compressed=False: {"S1", "S2"},
    )

    result = manifest_module.build_sample_manifest(
        clinical_path=clinical_path,
        methylation_path=tmp_path / "methylation.tsv.gz",
        rna_path=tmp_path / "rna.tsv",
    )

    labels = dict(zip(result["sampleID"], result["label"]))

    assert labels == {"S1": 1, "S2": 0}


def test_build_manifest_excludes_other_sample_types(monkeypatch, tmp_path):
    clinical = pd.DataFrame({
        "sampleID": ["S1", "S2", "S3"],
        "sample_type": [
            "Primary Tumor",
            "Solid Tissue Normal",
            "Metastatic",
        ],
        "sample_type_id": ["01", "11", "06"],
        "bcr_patient_barcode": ["P1", "P2", "P3"],
    })

    clinical_path = tmp_path / "clinical.tsv"
    clinical.to_csv(clinical_path, sep="\t", index=False)

    monkeypatch.setattr(
        manifest_module,
        "get_sample_ids",
        lambda path, compressed=False: {"S1", "S2", "S3"},
    )

    result = manifest_module.build_sample_manifest(
        clinical_path=clinical_path,
        methylation_path=tmp_path / "methylation.tsv.gz",
        rna_path=tmp_path / "rna.tsv",
    )

    assert set(result["sample_type"]) == {
        "Primary Tumor",
        "Solid Tissue Normal",
    }


def test_build_manifest_rejects_duplicate_sample_ids(monkeypatch, tmp_path):
    clinical = pd.DataFrame({
        "sampleID": ["S1", "S1"],
        "sample_type": ["Primary Tumor", "Primary Tumor"],
        "sample_type_id": ["01", "01"],
        "bcr_patient_barcode": ["P1", "P1"],
    })

    clinical_path = tmp_path / "clinical.tsv"
    clinical.to_csv(clinical_path, sep="\t", index=False)

    monkeypatch.setattr(
        manifest_module,
        "get_sample_ids",
        lambda path, compressed=False: {"S1"},
    )

    with pytest.raises(ValueError, match="duplicate sample IDs"):
        manifest_module.build_sample_manifest(
            clinical_path=clinical_path,
            methylation_path=tmp_path / "methylation.tsv.gz",
            rna_path=tmp_path / "rna.tsv",
        )


def test_build_manifest_sorts_and_preserves_patient_ids(
    monkeypatch, tmp_path
):
    clinical = pd.DataFrame({
        "sampleID": ["S3", "S1", "S2"],
        "sample_type": [
            "Primary Tumor",
            "Solid Tissue Normal",
            "Primary Tumor",
        ],
        "sample_type_id": ["01", "11", "01"],
        "bcr_patient_barcode": ["P3", "P1", "P2"],
    })

    clinical_path = tmp_path / "clinical.tsv"
    clinical.to_csv(clinical_path, sep="\t", index=False)

    monkeypatch.setattr(
        manifest_module,
        "get_sample_ids",
        lambda path, compressed=False: {"S1", "S2", "S3"},
    )

    result = manifest_module.build_sample_manifest(
        clinical_path=clinical_path,
        methylation_path=tmp_path / "methylation.tsv.gz",
        rna_path=tmp_path / "rna.tsv",
    )

    assert result["sampleID"].tolist() == ["S1", "S2", "S3"]
    assert result["bcr_patient_barcode"].tolist() == ["P1", "P2", "P3"]
    assert result["has_rna"].all()
    assert result["has_methylation"].all()


def test_save_sample_manifest(tmp_path):
    manifest = pd.DataFrame({
        "sampleID": ["S1"],
        "label": [1],
    })

    output_path = tmp_path / "nested" / "manifest.parquet"

    result = manifest_module.save_sample_manifest(
        manifest,
        output_path,
    )

    assert result == output_path
    assert output_path.exists()

    loaded = pd.read_parquet(output_path)

    pd.testing.assert_frame_equal(loaded, manifest)
