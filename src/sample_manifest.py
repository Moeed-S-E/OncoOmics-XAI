from pathlib import Path

import pandas as pd

try:
    from .dataset_inspection import get_sample_ids
except ImportError:
    from dataset_inspection import get_sample_ids


CLINICAL_PATH = "data/raw/clinical/COAD_clinicalMatrix"
METHYLATION_PATH = "data/raw/methylation/HumanMethylation450.gz"
RNA_PATH = "data/raw/rna/HiSeqV2"
MANIFEST_PATH = "data/interim/sample_manifest.parquet"

ALLOWED_SAMPLE_TYPES = ("Primary Tumor", "Solid Tissue Normal")
LABEL_MAP = {"Primary Tumor": 1, "Solid Tissue Normal": 0}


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

    print("Manifest shape:", manifest.shape)
    print("\nLabel distribution:")
    print(manifest["label"].value_counts())
    print("\nSample types:")
    print(manifest["sample_type"].value_counts())
    print(f"\nSaved: {output}")


if __name__ == "__main__":
    main()
