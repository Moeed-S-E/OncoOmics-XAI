"""Build the TCGA-COAD tissue sample manifest.

Keeps samples present in the clinical matrix, RNA matrix and methylation
matrix whose type is Primary Tumor (label 1) or Solid Tissue Normal
(label 0), sorted by sample ID. Moved from ``src/sample_manifest.py``.
"""

import logging
from pathlib import Path

import pandas as pd

from oncoomics.core import paths
from oncoomics.core.config import tissue_config
from oncoomics.data.loaders.tcga import get_sample_ids
from oncoomics.core.logging import configure_logging

logger = logging.getLogger(__name__)

CLINICAL_PATH = paths.TCGA_CLINICAL
METHYLATION_PATH = paths.TCGA_METHYLATION_RAW
RNA_PATH = paths.TCGA_RNA_RAW
MANIFEST_PATH = paths.TISSUE_SAMPLE_MANIFEST

_target = tissue_config()["target"]
ALLOWED_SAMPLE_TYPES = tuple(_target["sample_types"])
LABEL_MAP = dict(_target["label_map"])


def load_clinical_metadata(path: str | Path = CLINICAL_PATH) -> pd.DataFrame:
    return pd.read_csv(
        path,
        sep="\t",
        usecols=[
            "sampleID",
            "sample_type",
            "sample_type_id",
            "bcr_patient_barcode",
        ],
    )


def build_sample_manifest(
    clinical_path: str | Path = CLINICAL_PATH,
    methylation_path: str | Path = METHYLATION_PATH,
    rna_path: str | Path = RNA_PATH,
) -> pd.DataFrame:
    clinical = load_clinical_metadata(clinical_path)
    methylation_samples = get_sample_ids(methylation_path, compressed=True)
    rna_samples = get_sample_ids(rna_path)

    common_samples = (
        methylation_samples
        & rna_samples
        & set(clinical["sampleID"].dropna())
    )

    manifest = clinical[clinical["sampleID"].isin(common_samples)].copy()
    manifest = manifest[
        manifest["sample_type"].isin(ALLOWED_SAMPLE_TYPES)
    ].copy()
    manifest["label"] = manifest["sample_type"].map(LABEL_MAP)
    manifest["has_rna"] = True
    manifest["has_methylation"] = True

    duplicate_ids = manifest["sampleID"].duplicated().sum()
    if duplicate_ids:
        raise ValueError(f"Found {duplicate_ids} duplicate sample IDs in manifest")

    return manifest.sort_values("sampleID").reset_index(drop=True)


def save_sample_manifest(
    manifest: pd.DataFrame,
    output_path: str | Path = MANIFEST_PATH,
) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_parquet(output, index=False)
    return output


def main() -> None:
    manifest = build_sample_manifest()
    output = save_sample_manifest(manifest)

    logger.info("Manifest shape: %s", manifest.shape)
    logger.info("\nLabel distribution:")
    logger.info(manifest["label"].value_counts())
    logger.info("\nSample types:")
    logger.info(manifest["sample_type"].value_counts())
    logger.info(f"\nSaved: {output}")


if __name__ == "__main__":
    configure_logging()
    main()
