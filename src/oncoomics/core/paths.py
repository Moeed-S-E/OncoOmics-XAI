"""Central registry of filesystem paths.

Every path is absolute and built from the repository root, so scripts work
from any working directory. The relative locations come from
``configs/project.yaml`` and ``configs/datasets.yaml``.
"""

from __future__ import annotations

import os
from pathlib import Path

from oncoomics.core.config import (
    CONFIG_DIR,
    PROJECT_ROOT,
    datasets_config,
    project_config,
)

REPORT_OUTPUT_ENV_VAR = "ONCOOMICS_REPORT_OUTPUT_DIR"

__all__ = [
    "PROJECT_ROOT",
    "CONFIG_DIR",
    "resolve",
    "report_dir",
    "find_report",
    "geo_cohort_file",
    "liquid_biopsy_raw_dir",
]


def resolve(relative: str | Path) -> Path:
    """Return ``relative`` as an absolute path under the repository root."""
    path = Path(relative)
    return path if path.is_absolute() else PROJECT_ROOT / path


_dirs = project_config()["directories"]
DATA_DIR = resolve(_dirs["data"])
RAW_DIR = resolve(_dirs["raw"])
INTERIM_DIR = resolve(_dirs["interim"])
PROCESSED_DIR = resolve(_dirs["processed"])
MANIFESTS_DIR = resolve(_dirs["manifests"])
REFERENCE_DIR = resolve(_dirs["reference"])
MODELS_DIR = resolve(_dirs["models"])
EXPERIMENTS_DIR = resolve(_dirs["experiments"])
REPORTS_DIR = resolve(_dirs["reports"])
DOCS_DIR = resolve(_dirs["docs"])

# TCGA-COAD development cohort
_tcga = datasets_config()["tissue"]["tcga_coad"]
TCGA_CLINICAL = resolve(_tcga["files"]["clinical"])
TCGA_RNA_RAW = resolve(_tcga["files"]["rna"])
TCGA_RNA_RAW_GZ = resolve(_tcga["files"]["rna_gz"])
TCGA_METHYLATION_RAW = resolve(_tcga["files"]["methylation"])
TISSUE_SAMPLE_MANIFEST = resolve(_tcga["interim"]["sample_manifest"])
TISSUE_RNA_MATRIX = resolve(_tcga["interim"]["rna"])
TISSUE_METHYLATION_MATRIX = resolve(_tcga["interim"]["methylation"])

# Reference annotations
_ref = datasets_config()["reference"]
PLATFORM_ANNOTATIONS_DIR = resolve(_ref["platform_annotations_dir"])
GENE_ANNOTATIONS_DIR = resolve(_ref["gene_annotations_dir"])
GENOME_DIR = resolve(_ref["genome_dir"])
GPL16304_ANNOTATION = resolve(_ref["gpl16304"])
GPL570_ANNOTATION = resolve(_ref["gpl570_annot"])


def geo_cohort_file(accession: str) -> Path:
    """Return the on-disk file for a GEO tissue validation cohort."""
    cohorts = datasets_config()["tissue"]["geo_validation"]
    if accession not in cohorts:
        raise KeyError(f"{accession} is not registered in configs/datasets.yaml")
    return resolve(cohorts[accession]["file"])


def liquid_biopsy_raw_dir(dataset_id: str) -> Path:
    """Return the raw-data directory for a planned liquid-biopsy dataset."""
    datasets = datasets_config()["liquid_biopsy"]
    if dataset_id not in datasets:
        raise KeyError(f"{dataset_id} is not registered in configs/datasets.yaml")
    return resolve(datasets[dataset_id]["raw_dir"])


def report_dir(engine: str, category: str) -> Path:
    """Return the report directory for an engine and category.

    Example: ``report_dir("tissue", "benchmarks")``.

    If the ``ONCOOMICS_REPORT_OUTPUT_DIR`` environment variable is set, the
    directory ``$ONCOOMICS_REPORT_OUTPUT_DIR/<engine>/<category>`` is returned
    instead. Use it to re-run a workflow without overwriting published
    results. Reading existing reports through :func:`find_report` is not
    affected.
    """
    reports = project_config()["reports"]
    try:
        configured = resolve(reports[engine][category])
    except KeyError as err:
        raise KeyError(
            f"Unknown report location {engine}/{category}; see configs/project.yaml"
        ) from err
    override = os.environ.get(REPORT_OUTPUT_ENV_VAR)
    if override:
        return Path(override).expanduser().resolve() / engine / category
    return configured


def find_report(filename: str, engine: str = "tissue") -> Path:
    """Return the path of a report file within an engine's report directories.

    Directories are searched in the order listed in ``configs/project.yaml``.
    If the file does not exist anywhere, the path in the first directory is
    returned so callers can report it as missing.
    """
    candidates = [resolve(p) / filename for p in project_config()["reports"][engine].values()]
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]
