import gzip
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from xgboost import XGBClassifier

MANIFEST_PATH = Path("data/interim/sample_manifest.parquet")
METH_PATH = Path("data/interim/methylation_expression.parquet")
EXT_DIR = Path("data/external")
EXT_MATRIX_PATH = EXT_DIR / "GSE42752_series_matrix.txt.gz"
GSE42752_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE42nnn/GSE42752/matrix/"
    "GSE42752_series_matrix.txt.gz"
)
REPORTS_DIR = Path("reports")

RANDOM_STATE = 42
METH_MAX_MISSING = 0.20
K_METH = 200
VARIANCE_THRESHOLD = 1e-4
DECISION_THRESHOLD = 0.5

METADATA_PREFIXES = ("!Sample_source_name_ch1", "!Sample_characteristics_ch1")
TUMOR_TERMS = ("adenocarcinoma", "carcinoma", "tumor", "tumour")
NORMAL_TERMS = ("normal", "healthy")


# Download

def is_valid_gzip(path: Path) -> bool:
    try:
        with gzip.open(path, "rb") as f:
            while f.read(1 << 20):
                pass
        return True
    except (OSError, EOFError):
        return False


def download_if_missing(url: str, dest: Path) -> None:
    """Download over HTTPS to a temp file, so an interrupted run never leaves a partial file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if is_valid_gzip(dest):
            print(f"Using cached {dest}")
            return
        print(f"Cached {dest} is incomplete; downloading again.")
        dest.unlink()

    print(f"Downloading {url} -> {dest} ...")
    partial = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, partial)
    if not is_valid_gzip(partial):
        partial.unlink()
        raise OSError(f"Download of {url} was incomplete. Run the script again.")
    partial.rename(dest)
    print("Download complete.")


# GSE42752 parsing

def classify_sample(sample_id: str, description: str) -> int:
    """Return 1 for tumor and 0 for normal, and refuse to guess otherwise."""
    is_tumor = any(term in description for term in TUMOR_TERMS)
    is_normal = any(term in description for term in NORMAL_TERMS)
    if is_tumor == is_normal:
        raise ValueError(f"Could not classify {sample_id}: {description}")
    return int(is_tumor)


def parse_gse42752(matrix_path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Read a GEO series matrix: beta values (probes x samples) and tumor/normal labels."""
    sample_ids: list[str] = []
    metadata: list[list[str]] = []

    with gzip.open(matrix_path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                break
            fields = [x.strip('"') for x in line.rstrip("\n").split("\t")]
            if fields[0] == "!Sample_geo_accession":
                sample_ids = fields[1:]
            elif fields[0] in METADATA_PREFIXES:
                metadata.append(fields[1:])

    if not sample_ids:
        raise ValueError("Could not find !Sample_geo_accession in the series matrix.")

    labels = []
    for i, sample_id in enumerate(sample_ids):
        description = " | ".join(row[i] for row in metadata if i < len(row)).lower()
        labels.append(classify_sample(sample_id, description))
    y = pd.Series(labels, index=sample_ids, name="label", dtype=np.int32)

    betas = pd.read_csv(matrix_path, sep="\t", comment="!", index_col=0, low_memory=False)
    betas.index = betas.index.astype(str).str.strip()
    return betas.loc[:, sample_ids].astype(np.float32), y


# TCGA

def orient_methylation(meth_df: pd.DataFrame, sample_ids: list[str]) -> pd.DataFrame:
    """Return the methylation matrix as probes (rows) x samples (columns)."""
    if set(meth_df.columns) == set(sample_ids):
        return meth_df.loc[:, sample_ids]
    if set(meth_df.index) == set(sample_ids):
        return meth_df.loc[sample_ids].T
    raise ValueError("Could not align TCGA methylation sample axis.")


def preprocess(
    tcga: pd.DataFrame, external: pd.DataFrame, y_tcga: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Fit every preprocessing step on TCGA only, then apply it to the external cohort."""
    missing_rate = tcga.isna().mean(axis=1)
    probes = missing_rate[missing_rate <= METH_MAX_MISSING].index

    imputer = SimpleImputer(strategy="median")
    X_tcga = imputer.fit_transform(tcga.loc[probes].T)
    X_ext = imputer.transform(external.loc[probes].T)

    variance_filter = VarianceThreshold(threshold=VARIANCE_THRESHOLD)
    X_tcga = variance_filter.fit_transform(X_tcga)
    X_ext = variance_filter.transform(X_ext)

    selector = SelectKBest(score_func=f_classif, k=min(K_METH, X_tcga.shape[1]))
    X_tcga = selector.fit_transform(X_tcga, y_tcga)
    return X_tcga, selector.transform(X_ext) # type: ignore


def build_models(y_train: np.ndarray) -> dict:
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=300, max_depth=8, class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, scale_pos_weight=scale_pos_weight,
            eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=-1, verbose=-1,
        ),
    }


def evaluate(name: str, y_true: pd.Series, probs: np.ndarray) -> dict:
    preds = (probs >= DECISION_THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    return {
        "cohort": "GSE42752",
        "modality": "Meth_only",
        "model": name,
        "n_tumor": int((y_true == 1).sum()),
        "n_normal": int((y_true == 0).sum()),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "pr_auc": float(average_precision_score(y_true, probs)),
        "f1": float(f1_score(y_true, preds)),
        "sensitivity": float(tp / (tp + fn)) if tp + fn else 0.0,
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    download_if_missing(GSE42752_URL, EXT_MATRIX_PATH)

    print("Parsing GSE42752 series matrix...")
    ext_meth, y_ext = parse_gse42752(EXT_MATRIX_PATH)
    print(
        f"GSE42752 loaded: {ext_meth.shape[1]} samples "
        f"(Tumor={int((y_ext == 1).sum())}, Normal={int((y_ext == 0).sum())}), "
        f"{ext_meth.shape[0]} probes"
    )
    if y_ext.nunique() < 2:
        raise ValueError("GSE42752 labels contain only one class; check classify_sample().")

    manifest = pd.read_parquet(MANIFEST_PATH, columns=["sampleID", "label"])
    tcga_ids = manifest["sampleID"].tolist()
    y_tcga = manifest["label"].to_numpy(dtype=np.int32)

    print("Loading TCGA-COAD methylation matrix...")
    tcga_meth = pd.read_parquet(METH_PATH, thrift_string_size_limit=1_000_000_000)
    tcga_meth = orient_methylation(tcga_meth, tcga_ids)

    shared = tcga_meth.index.intersection(ext_meth.index)
    print(f"Shared CpG probes (TCGA-COAD ∩ GSE42752): {len(shared)}")

    X_tcga, X_ext = preprocess(
        tcga_meth.loc[shared, tcga_ids], ext_meth.loc[shared, y_ext.index], y_tcga
    )

    results = []
    for name, model in build_models(y_tcga).items():
        model.fit(X_tcga, y_tcga)
        results.append(evaluate(name, y_ext, model.predict_proba(X_ext)[:, 1]))

    table = pd.DataFrame(results).sort_values("roc_auc", ascending=False)
    table.to_csv(REPORTS_DIR / "external_validation_gse42752.csv", index=False)

    print("\n--- Zero-Shot External Validation (TCGA-COAD -> GSE42752) ---")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()