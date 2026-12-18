"""Check that the interim RNA and methylation matrices follow the manifest's sample order.

Reads only Parquet metadata and index columns, so it never loads the full
probe matrix. Exits with status 1 on a mismatch. Moved from
``src/cross-modality-alignment.py``. This check compares two TCGA tissue
modalities; it does not compare tissue with plasma.
"""

import json
import logging
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from oncoomics.core import paths
from oncoomics.core.logging import configure_logging

logger = logging.getLogger(__name__)

MANIFEST_PATH = paths.TISSUE_SAMPLE_MANIFEST
RNA_PATH = paths.TISSUE_RNA_MATRIX
METHYLATION_PATH = paths.TISSUE_METHYLATION_MATRIX
# Metadata-only read; kept at the original value (smaller than the modelling limit).
METHYLATION_THRIFT_STRING_SIZE_LIMIT = 256_000_000


def _validate_sample_ids(sample_ids: list[str], source: str) -> None:
    if any(pd.isna(sample_id) for sample_id in sample_ids):
        raise ValueError(f"{source} contains missing sample IDs")
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError(f"{source} contains duplicate sample IDs")


def _report_alignment(name: str, actual: list[str], expected: list[str]) -> bool:
    matches = actual == expected
    logger.info(
        f"{name}: {'100%' if matches else 'NOT 100%'} "
        f"sampleID order match ({len(actual)} vs {len(expected)} samples)"
    )
    if not matches:
        first_mismatch = next(
            (
                index
                for index, (expected_id, actual_id) in enumerate(
                    zip(expected, actual)
                )
                if expected_id != actual_id
            ),
            min(len(expected), len(actual)),
        )
        logger.info(f"  First mismatch at position {first_mismatch}")
    return matches


def _read_index_ids(parquet: pq.ParquetFile, source: str) -> tuple[str, list[str]]:
    metadata = parquet.schema_arrow.metadata or {}
    pandas_metadata = metadata.get(b"pandas")
    if pandas_metadata is None:
        raise ValueError(f"{source} has no pandas Parquet metadata")

    index_columns = json.loads(pandas_metadata).get("index_columns", [])
    physical_index_columns = [
        column
        for column in index_columns
        if isinstance(column, str) and column in parquet.schema.names
    ]
    if len(physical_index_columns) != 1:
        raise ValueError(
            f"Expected one physical index column in {source}, "
            f"found {physical_index_columns}"
        )

    index_column = physical_index_columns[0]
    ids = parquet.read(columns=[index_column]).column(index_column).to_pylist()
    return index_column, ids


def main() -> None:
    manifest = pd.read_parquet(MANIFEST_PATH, columns=["sampleID"])
    sample_ids = manifest["sampleID"].tolist()
    _validate_sample_ids(sample_ids, "Manifest")
    logger.info(f"Manifest samples: {len(sample_ids)}")

    rna_parquet = pq.ParquetFile(RNA_PATH)
    _, rna_sample_ids = _read_index_ids(rna_parquet, "RNA")
    _validate_sample_ids(rna_sample_ids, "RNA")

    methylation_parquet = pq.ParquetFile(
        METHYLATION_PATH,
        thrift_string_size_limit=METHYLATION_THRIFT_STRING_SIZE_LIMIT,
    )
    index_column, methylation_index_ids = _read_index_ids(
        methylation_parquet, "Methylation"
    )
    methylation_column_ids = [
        column
        for column in methylation_parquet.schema.names
        if column != index_column
    ]

    manifest_ids = set(sample_ids)
    sample_ids_in_index = sum(
        sample_id in manifest_ids for sample_id in methylation_index_ids
    )
    sample_ids_in_columns = sum(
        sample_id in manifest_ids for sample_id in methylation_column_ids
    )
    if sample_ids_in_index == sample_ids_in_columns:
        raise ValueError(
            f"Cannot determine the sample axis in {METHYLATION_PATH}"
        )
    if sample_ids_in_columns > sample_ids_in_index:
        methylation_sample_ids = methylation_column_ids
    else:
        methylation_sample_ids = methylation_index_ids
    _validate_sample_ids(methylation_sample_ids, "Methylation")

    rna_aligned = _report_alignment("RNA", rna_sample_ids, sample_ids)
    methylation_aligned = _report_alignment(
        "Methylation", methylation_sample_ids, sample_ids
    )
    if not (rna_aligned and methylation_aligned):
        raise SystemExit(1)


if __name__ == "__main__":
    configure_logging()
    main()
