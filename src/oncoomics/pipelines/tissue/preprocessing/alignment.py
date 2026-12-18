"""Exploratory inspection of TCGA-COAD raw file headers and sample overlaps.

Logs header statistics and the clinical / RNA / methylation intersection.
Writes nothing. Moved from ``src/sample_alignment.py``.
"""

import logging
from pathlib import Path

import pandas as pd

from oncoomics.core import paths
from oncoomics.data.loaders.tcga import read_tsv_header
from oncoomics.core.logging import configure_logging

logger = logging.getLogger(__name__)

CLINICAL_PATH = paths.TCGA_CLINICAL
METHYLATION_PATH = paths.TCGA_METHYLATION_RAW
RNA_PATH = paths.TCGA_RNA_RAW


def inspect_dataset_headers() -> dict[str, list[str]]:
    files = {
        "clinical": (CLINICAL_PATH, False),
        "methylation": (METHYLATION_PATH, True),
        "rna": (RNA_PATH, False),
    }
    headers: dict[str, list[str]] = {}

    for name, (path, compressed) in files.items():
        header = read_tsv_header(path, compressed=compressed)
        headers[name] = header

        identifiers = header[1:]
        duplicates = len(identifiers) - len(set(identifiers))
        logger.info(f"\n{name.upper()}")
        logger.info("Columns: %s", len(header))
        logger.info("Sample/features: %s", len(identifiers))
        logger.info("Unique identifiers: %s", len(set(identifiers)))
        logger.info("Duplicate identifiers: %s", duplicates)
        logger.info("First 5 identifiers: %s", identifiers[:5])

    return headers


def print_dataset_overlaps(
    headers: dict[str, list[str]],
    clinical_path: str | Path = CLINICAL_PATH,
) -> set[str]:
    clinical = set(
        pd.read_csv(clinical_path, sep="\t", usecols=["sampleID"])["sampleID"].dropna()
    )
    methylation = set(headers["methylation"][1:])
    rna = set(headers["rna"][1:])

    methylation_rna = methylation & rna
    all_three = methylation_rna & clinical

    logger.info("\nOVERLAP")
    logger.info("Methylation ∩ RNA: %s", len(methylation_rna))
    logger.info("Clinical ∩ Methylation: %s", len(clinical & methylation))
    logger.info("Clinical ∩ RNA: %s", len(clinical & rna))
    logger.info("All three: %s", len(all_three))
    return all_three


def inspect_clinical_data(
    path: str | Path = CLINICAL_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    clinical = pd.read_csv(
        path,
        sep="\t",
        usecols=["sampleID", "sample_type", "sample_type_id", "bcr_patient_barcode"],
    )
    preview = pd.read_csv(path, sep="\t", nrows=5)

    logger.info("\nClinical preview")
    logger.info("Shape: %s", preview.shape)
    logger.info("\nColumns:")
    logger.info(preview.columns.tolist())
    logger.info("\nFirst 5 rows:")
    logger.info(preview.iloc[:, :8].to_string(index=False))
    logger.info("\nPotential sample identifier columns:")
    for column in preview.columns:
        if any(key in column.lower() for key in ("sample", "barcode", "patient")):
            logger.info(column)

    return clinical, preview


def print_matched_clinical_summary(clinical: pd.DataFrame, matched_ids: set[str]) -> None:
    matched = clinical[clinical["sampleID"].isin(matched_ids)].copy()

    logger.info("\nMatched clinical samples: %s", len(matched))
    logger.info("Sample type distribution:")
    logger.info(matched["sample_type"].value_counts(dropna=False))
    logger.info("\nSample type ID distribution:")
    logger.info(matched["sample_type_id"].value_counts(dropna=False))
    logger.info("\nMissing sample types: %s", matched["sample_type"].isna().sum())
    logger.info("Duplicate matched sample IDs: %s", matched["sampleID"].duplicated().sum())


def main() -> None:
    headers = inspect_dataset_headers()
    all_three = print_dataset_overlaps(headers)
    clinical, _ = inspect_clinical_data()
    print_matched_clinical_summary(clinical, all_three)


if __name__ == "__main__":
    configure_logging()
    main()
