"""Convert the TCGA-COAD 450K methylation matrix into a probes x samples float32 Parquet file.

Samples are put in manifest order. Moved from
``src/methylation_preprocessing.py``. Loading the full matrix needs several
GB of memory.
"""

import csv
import gzip
import logging
from pathlib import Path

import pandas as pd

from oncoomics.core import paths
from oncoomics.core.logging import configure_logging

logger = logging.getLogger(__name__)

MANIFEST_PATH = paths.TISSUE_SAMPLE_MANIFEST
METHYLATION_RAW_PATH = paths.TCGA_METHYLATION_RAW
METHYLATION_OUT_PATH = paths.TISSUE_METHYLATION_MATRIX


def load_manifest_sample_ids() -> list[str]:
    manifest = pd.read_parquet(MANIFEST_PATH, columns=["sampleID", "label"])
    sample_ids = manifest["sampleID"].tolist()
    if manifest["sampleID"].duplicated().any():
        raise ValueError("Manifest contains duplicate sample IDs")
    if manifest["sampleID"].isna().any():
        raise ValueError("Manifest contains missing sample IDs")
    logger.info(f"Manifest samples loaded: {len(sample_ids)}")
    return sample_ids


def inspect_methylation_header(
    sample_ids: list[str],
) -> tuple[str, list[str]]:
    with gzip.open(
        METHYLATION_RAW_PATH,
        "rt",
        encoding="utf-8",
    ) as file:
        header = next(csv.reader(file, delimiter="\t"))

    if not header:
        raise ValueError("Methylation file has an empty header")

    probe_col = header[0]
    available_samples = set(header[1:])
    missing_samples = [
        sample_id
        for sample_id in sample_ids
        if sample_id not in available_samples
    ]
    if missing_samples:
        raise ValueError(
            "Missing "
            f"{len(missing_samples)} manifest samples in methylation file: "
            f"{missing_samples[:5]}"
        )

    logger.info(
        "Methylation raw columns: "
        f"{len(header)} (probe column: '{probe_col}', "
        f"total samples: {len(header) - 1})"
    )
    return probe_col, header


def load_methylation_matrix(
    probe_col: str,
    sample_ids: list[str],
) -> pd.DataFrame:
    methylation_raw = pd.read_csv(
        METHYLATION_RAW_PATH,
        sep="\t",
        usecols=[probe_col, *sample_ids],
        low_memory=False,
    )
    logger.info(
        "Loaded filtered methylation matrix "
        f"(probes x samples): {methylation_raw.shape}"
    )

    duplicate_probes = methylation_raw[probe_col].duplicated().sum()
    missing_probe_ids = methylation_raw[probe_col].isna().sum()
    logger.info(
        f"Duplicate probe IDs: {duplicate_probes} | "
        f"Missing probe IDs: {missing_probe_ids}"
    )

    if missing_probe_ids > 0:
        methylation_raw = methylation_raw.dropna(subset=[probe_col])
    if duplicate_probes > 0:
        methylation_raw = methylation_raw.groupby(
            probe_col,
            sort=False,
        ).mean(numeric_only=True)
    else:
        methylation_raw = methylation_raw.set_index(probe_col)

    methylation = methylation_raw.T.loc[sample_ids].astype("float32")
    methylation.index.name = "sampleID"
    methylation.columns.name = None
    return methylation


def print_diagnostics(methylation: pd.DataFrame) -> None:
    total_cells = methylation.shape[0] * methylation.shape[1]
    total_nans = int(methylation.isna().sum().sum())
    probes_with_nans = int(
        (methylation.isna().sum(axis=0) > 0).sum()
    )
    samples_with_nans = int(
        (methylation.isna().sum(axis=1) > 0).sum()
    )

    logger.info("\n--- Methylation Matrix Diagnostics ---")
    logger.info(
        "Transposed shape (samples x probes): "
        f"{methylation.shape}"
    )
    logger.info(
        f"Total NaNs: {total_nans} / {total_cells} "
        f"({total_nans / total_cells:.4%})"
    )
    logger.info(f"Probes with >=1 NaN: {probes_with_nans}")
    logger.info(f"Samples with >=1 NaN: {samples_with_nans}")
    logger.info(
        f"Value range -> min: {methylation.min().min():.4f}, "
        f"median: {methylation.stack().median():.4f}, "
        f"max: {methylation.max().max():.4f}"
    )


def main() -> None:
    sample_ids = load_manifest_sample_ids()
    probe_col, _ = inspect_methylation_header(sample_ids)
    methylation = load_methylation_matrix(probe_col, sample_ids)
    print_diagnostics(methylation)

    if methylation.index.tolist() != sample_ids:
        raise RuntimeError(
            "Sample order mismatch against manifest"
        )

    METHYLATION_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    methylation.T.to_parquet(METHYLATION_OUT_PATH, index=True)

    methylation_check = pd.read_parquet(METHYLATION_OUT_PATH).T
    if methylation_check.shape != methylation.shape:
        raise RuntimeError("Saved methylation matrix shape mismatch")
    if methylation_check.index.tolist() != sample_ids:
        raise RuntimeError("Saved methylation sample order mismatch")

    logger.info(
        f"\nSaved and verified: {METHYLATION_OUT_PATH} "
        f"| shape={methylation_check.shape} "
        f"| dtype={methylation_check.dtypes.iloc[0]}"
    )


if __name__ == "__main__":
    configure_logging()
    main()