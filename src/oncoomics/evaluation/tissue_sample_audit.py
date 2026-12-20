"""Phase 01 audit of TCGA-COAD sample alignment and donor integrity.

Reads only file headers, the clinical matrix and the manifest parquet, so it
runs in a few MB of memory and never loads the RNA or methylation matrices.
Writes ``reports/tissue/audit/sample_alignment_audit.json``.

The pure functions (``summarize_alignment``, ``donor_report``,
``duplicate_report``, ``check_partition_integrity``) take DataFrames and are
unit-tested on synthetic data.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from oncoomics.pipelines.tissue.splits import build_patient_groups

TUMOR = "Primary Tumor"
NORMAL = "Solid Tissue Normal"


def patient_from_sample_id(sample_id: str) -> str:
    """TCGA sample IDs ('TCGA-AA-3517-01') start with the 12-char patient barcode."""
    return str(sample_id).strip()[:12]


def summarize_alignment(
    clinical: pd.DataFrame,
    rna_ids: list[str],
    meth_ids: list[str],
    manifest: pd.DataFrame,
) -> dict:
    """Counts at each stage of the clinical/RNA/methylation intersection."""
    clin_ids = set(clinical["sampleID"].dropna())
    rna, meth = set(rna_ids), set(meth_ids)
    all3 = clin_ids & rna & meth
    matched = clinical[clinical["sampleID"].isin(all3)]
    type_counts = matched["sample_type"].value_counts(dropna=False).to_dict()
    kept = set(manifest["sampleID"])
    excluded = matched[~matched["sampleID"].isin(kept)]
    return {
        "n_clinical_records": int(len(clinical)),
        "n_clinical_unique_sample_ids": int(len(clin_ids)),
        "n_rna_samples": len(rna_ids),
        "n_rna_unique": len(rna),
        "n_methylation_samples": len(meth_ids),
        "n_methylation_unique": len(meth),
        "n_rna_and_methylation": len(rna & meth),
        "n_clinical_and_rna": len(clin_ids & rna),
        "n_clinical_and_methylation": len(clin_ids & meth),
        "n_all_three_modalities": len(all3),
        "sample_type_counts_in_all_three": {str(k): int(v) for k, v in type_counts.items()},
        "n_manifest": int(len(manifest)),
        "n_primary_tumor_in_manifest": int((manifest["sample_type"] == TUMOR).sum()),
        "n_solid_tissue_normal_in_manifest": int((manifest["sample_type"] == NORMAL).sum()),
        "excluded_from_manifest_after_alignment": {
            str(k): int(v)
            for k, v in excluded["sample_type"].value_counts(dropna=False).to_dict().items()
        },
        "manifest_sample_types_are_only_binary_classes": bool(
            set(manifest["sample_type"]) <= {TUMOR, NORMAL}
        ),
    }


def donor_report(manifest: pd.DataFrame) -> dict:
    """Donor counts, paired donors and consistency of the grouping column."""
    m = manifest.reset_index(drop=True).copy()
    m["donor"] = build_patient_groups(m)
    m["prefix_donor"] = m["sampleID"].map(patient_from_sample_id)
    per_donor = m.groupby("donor")["label"].agg(["nunique", "size"])
    paired = per_donor[per_donor["nunique"] > 1]
    multi_sample_same_label = per_donor[(per_donor["nunique"] == 1) & (per_donor["size"] > 1)]
    barcode_blank = m["bcr_patient_barcode"].isna() | m["bcr_patient_barcode"].astype(str).str.strip().eq("")
    has_barcode = ~barcode_blank
    mismatch = m[has_barcode & (m["bcr_patient_barcode"].astype(str).str.strip() != m["prefix_donor"])]
    # Grouping must agree with the sample-ID prefix, otherwise two barcodes could hide one donor.
    donors_by_prefix = m.groupby("prefix_donor")["donor"].nunique()
    return {
        "n_samples": int(len(m)),
        "n_unique_donors": int(m["donor"].nunique()),
        "n_paired_tumor_normal_donors": int(len(paired)),
        "paired_donor_ids": sorted(paired.index.tolist()),
        "n_donors_with_multiple_samples_same_label": int(len(multi_sample_same_label)),
        "n_rows_without_bcr_patient_barcode": int(barcode_blank.sum()),
        "sample_ids_without_bcr_patient_barcode": m.loc[barcode_blank, "sampleID"].tolist(),
        "n_barcode_vs_sampleid_prefix_mismatches": int(len(mismatch)),
        "n_prefixes_mapped_to_multiple_groups": int((donors_by_prefix > 1).sum()),
        "donors_with_normal": int(m.loc[m["label"] == 0, "donor"].nunique()),
        "normal_samples_without_tumor_partner": int(
            m.loc[(m["label"] == 0) & ~m["donor"].isin(paired.index), "donor"].nunique()
        ),
    }


def duplicate_report(
    clinical: pd.DataFrame, rna_ids: list[str], meth_ids: list[str], manifest: pd.DataFrame
) -> dict:
    """Duplicate IDs in every source and repeated (donor, sample type) pairs."""
    m = manifest.reset_index(drop=True).copy()
    m["donor"] = build_patient_groups(m)
    dup_pairs = m[m.duplicated(["donor", "sample_type"], keep=False)]
    return {
        "duplicate_ids_clinical": int(clinical["sampleID"].dropna().duplicated().sum()),
        "duplicate_ids_rna_header": int(len(rna_ids) - len(set(rna_ids))),
        "duplicate_ids_methylation_header": int(len(meth_ids) - len(set(meth_ids))),
        "duplicate_ids_manifest": int(m["sampleID"].duplicated().sum()),
        "repeated_donor_and_sample_type_rows": int(len(dup_pairs)),
        "repeated_donor_and_sample_type_sample_ids": dup_pairs["sampleID"].tolist(),
        "sample_id_lengths": {
            str(k): int(v) for k, v in m["sampleID"].str.len().value_counts().to_dict().items()
        },
        "note": (
            "Xena sample IDs are sample-level (e.g. TCGA-AA-3517-01). Vial/portion/analyte "
            "(A/B, -01A-11D) information is already collapsed, so duplicate aliquots can "
            "not be distinguished further from these files."
        ),
    }


def check_partition_integrity(groups: np.ndarray, y: np.ndarray, folds: list[tuple[np.ndarray, np.ndarray]]) -> dict:
    """Donor overlap and class balance across validation folds."""
    groups = np.asarray(groups)
    y = np.asarray(y)
    rows, overlap_total = [], 0
    seen_val = np.zeros(len(y), dtype=int)
    for i, (tr, va) in enumerate(folds, start=1):
        shared = set(groups[tr]) & set(groups[va])
        overlap_total += len(shared)
        seen_val[va] += 1
        rows.append(
            {
                "fold": i,
                "n_train": int(len(tr)),
                "n_validation": int(len(va)),
                "n_validation_tumor": int((y[va] == 1).sum()),
                "n_validation_normal": int((y[va] == 0).sum()),
                "n_train_normal": int((y[tr] == 0).sum()),
                "n_shared_donors": len(shared),
            }
        )
    paired_donors = [d for d, g in pd.DataFrame({"d": groups, "y": y}).groupby("d")["y"].nunique().items() if g > 1]
    paired_split = []
    for d in paired_donors:
        idx = np.where(groups == d)[0]
        fold_of = {int(np.where([j in set(va) for _, va in folds])[0][0]) for j in idx}
        paired_split.append(len(fold_of) > 1)
    return {
        "folds": rows,
        "total_donor_overlap_train_vs_validation": int(overlap_total),
        "every_sample_validated_exactly_once": bool((seen_val == 1).all()),
        "n_paired_donors_split_across_validation_folds": int(sum(paired_split)),
    }


def _resolve_existing(configured: Path, legacy: str) -> Path:
    """Use the configured path, or the pre-migration location if the former is absent."""
    if Path(configured).exists():
        return Path(configured)
    fallback = Path(legacy)
    if fallback.exists():
        return fallback
    raise FileNotFoundError(f"Neither {configured} nor {fallback} exists")


def main() -> None:  # pragma: no cover - needs raw data
    from sklearn.model_selection import StratifiedGroupKFold

    from oncoomics.core import paths
    from oncoomics.data.loaders.tcga import read_tsv_header
    from oncoomics.pipelines.tissue.settings import CV_SHUFFLE, N_SPLITS, RANDOM_STATE

    clinical_path = _resolve_existing(paths.TCGA_CLINICAL, "data/raw/clinical/COAD_clinicalMatrix")
    rna_path = _resolve_existing(paths.TCGA_RNA_RAW, "data/raw/rna/HiSeqV2")
    meth_path = _resolve_existing(paths.TCGA_METHYLATION_RAW, "data/raw/methylation/HumanMethylation450.gz")
    clinical = pd.read_csv(
        clinical_path,
        sep="\t",
        usecols=["sampleID", "sample_type", "sample_type_id", "bcr_patient_barcode", "pathologic_stage"],
    )
    rna_ids = read_tsv_header(rna_path)[1:]
    meth_ids = read_tsv_header(meth_path, compressed=True)[1:]
    manifest = pd.read_parquet(paths.TISSUE_SAMPLE_MANIFEST)

    groups = build_patient_groups(manifest)
    y = manifest["label"].to_numpy(dtype=int)
    folds = list(
        StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=CV_SHUFFLE, random_state=RANDOM_STATE).split(
            np.zeros(len(y)), y, groups
        )
    )

    # Reproducibility: rebuild the manifest from headers + clinical and compare.
    from oncoomics.data.manifests.build_manifest import build_sample_manifest

    rebuilt = build_sample_manifest(clinical_path, meth_path, rna_path)
    cols = ["sampleID", "sample_type", "label", "bcr_patient_barcode"]
    reproducible = rebuilt[cols].reset_index(drop=True).equals(manifest[cols].reset_index(drop=True))

    # Stage coverage of tumours in the manifest (clinical column, not model input).
    stage = manifest[["sampleID"]].merge(clinical[["sampleID", "pathologic_stage"]], on="sampleID", how="left")

    out = {
        "verification_level": "artifact + header inspection (no matrix loaded)",
        "alignment": summarize_alignment(clinical, rna_ids, meth_ids, manifest),
        "donors": donor_report(manifest),
        "duplicates": duplicate_report(clinical, rna_ids, meth_ids, manifest),
        "cv_partition_integrity": check_partition_integrity(groups, y, folds),
        "manifest_rebuild_matches_saved_manifest": bool(reproducible),
        "tumor_stage_counts_in_manifest": {
            str(k): int(v) for k, v in stage["pathologic_stage"].value_counts(dropna=False).to_dict().items()
        },
        "cv_config": {"n_splits": N_SPLITS, "shuffle": CV_SHUFFLE, "random_state": RANDOM_STATE},
    }
    out_dir = paths.report_dir("tissue", "audit")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "sample_alignment_audit.json").write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
