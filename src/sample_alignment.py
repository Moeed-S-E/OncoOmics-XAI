import pandas as pd

try:
    from .dataset_inspection import read_tsv_header
except ImportError:
    from dataset_inspection import read_tsv_header


CLINICAL_PATH = "data/raw/clinical/COAD_clinicalMatrix"
METHYLATION_PATH = "data/raw/methylation/HumanMethylation450.gz"
RNA_PATH = "data/raw/rna/HiSeqV2"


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
        print(f"\n{name.upper()}")
        print("Columns:", len(header))
        print("Sample/features:", len(identifiers))
        print("Unique identifiers:", len(set(identifiers)))
        print("Duplicate identifiers:", duplicates)
        print("First 5 identifiers:", identifiers[:5])

    return headers


def print_dataset_overlaps(
    headers: dict[str, list[str]],
    clinical_path: str = CLINICAL_PATH,
) -> set[str]:
    clinical = set(
        pd.read_csv(clinical_path, sep="\t", usecols=["sampleID"])["sampleID"].dropna()
    )
    methylation = set(headers["methylation"][1:])
    rna = set(headers["rna"][1:])

    methylation_rna = methylation & rna
    all_three = methylation_rna & clinical

    print("\nOVERLAP")
    print("Methylation ∩ RNA:", len(methylation_rna))
    print("Clinical ∩ Methylation:", len(clinical & methylation))
    print("Clinical ∩ RNA:", len(clinical & rna))
    print("All three:", len(all_three))
    return all_three


def inspect_clinical_data(
    path: str = CLINICAL_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    clinical = pd.read_csv(
        path,
        sep="\t",
        usecols=["sampleID", "sample_type", "sample_type_id", "bcr_patient_barcode"],
    )
    preview = pd.read_csv(path, sep="\t", nrows=5)

    print("\nClinical preview")
    print("Shape:", preview.shape)
    print("\nColumns:")
    print(preview.columns.tolist())
    print("\nFirst 5 rows:")
    print(preview.iloc[:, :8].to_string(index=False))
    print("\nPotential sample identifier columns:")
    for column in preview.columns:
        if any(key in column.lower() for key in ("sample", "barcode", "patient")):
            print(column)

    return clinical, preview


def print_matched_clinical_summary(clinical: pd.DataFrame, matched_ids: set[str]) -> None:
    matched = clinical[clinical["sampleID"].isin(matched_ids)].copy()

    print("\nMatched clinical samples:", len(matched))
    print("Sample type distribution:")
    print(matched["sample_type"].value_counts(dropna=False))
    print("\nSample type ID distribution:")
    print(matched["sample_type_id"].value_counts(dropna=False))
    print("\nMissing sample types:", matched["sample_type"].isna().sum())
    print("Duplicate matched sample IDs:", matched["sampleID"].duplicated().sum())


def main() -> None:
    headers = inspect_dataset_headers()
    all_three = print_dataset_overlaps(headers)
    clinical, _ = inspect_clinical_data()
    print_matched_clinical_summary(clinical, all_three)


if __name__ == "__main__":
    main()
