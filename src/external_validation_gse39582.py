"""Zero-shot external validation: train on TCGA-COAD RNA-seq, test on GSE39582 (GPL570)."""

import gzip
import http.client
import io
import time
import urllib.error
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from xgboost import XGBClassifier

MANIFEST_PATH = Path("data/interim/sample_manifest.parquet")
RNA_PATH = Path("data/interim/rna_expression.parquet")
EXT_MATRIX_PATH = Path("data/external/GSE39582/GSE39582_series_matrix.txt.gz")
GPL_DIR = Path("data/external/platforms")
REPORTS_DIR = Path("reports")

GEO_FTP = "https://ftp.ncbi.nlm.nih.gov/geo"
MATRIX_URL = f"{GEO_FTP}/series/GSE39nnn/GSE39582/matrix/GSE39582_series_matrix.txt.gz"
GPL_ID = "GPL570"
# The annotation file is small; the SOFT file is a larger fallback with the same table.
GPL_URLS = [
    f"{GEO_FTP}/platforms/GPLnnn/{GPL_ID}/annot/{GPL_ID}.annot.gz",
    f"{GEO_FTP}/platforms/GPLnnn/{GPL_ID}/soft/{GPL_ID}_family.soft.gz",
]

RANDOM_STATE = 42
K_RNA = 200
VARIANCE_THRESHOLD = 1e-4
DECISION_THRESHOLD = 0.5
EARLY_STAGES = ["1", "2"]
TASKS = ["All_Tumors_vs_Normal", "Early_Stage_I_II_vs_Normal"]
METRICS = ["roc_auc", "pr_auc", "f1", "sensitivity", "specificity"]


# Downloading, with retries and resume (a dropped connection keeps the bytes so far)

def is_valid_gzip(path: Path) -> bool:
    try:
        with gzip.open(path, "rb") as f:
            while f.read(1 << 20):
                pass
        return True
    except (OSError, EOFError):
        return False


def fetch_with_resume(url: str, partial: Path, max_attempts: int = 10) -> None:
    """Download url into partial, resuming after dropped connections."""
    for attempt in range(1, max_attempts + 1):
        have = partial.stat().st_size if partial.exists() else 0
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        if have:
            request.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                mode = "ab" if response.status == 206 else "wb"
                expected = int(response.headers.get("Content-Length", -1))
                received = 0
                with open(partial, mode) as out:
                    try:
                        while chunk := response.read(1 << 16):
                            out.write(chunk)
                            received += len(chunk)
                    except http.client.IncompleteRead as err:
                        out.write(err.partial)
                        raise
                # A closed connection can end a fixed-size body without any error
                if 0 <= expected != received:
                    raise OSError(f"got {received} of {expected} bytes")
            return
        except urllib.error.HTTPError as err:
            if err.code == 416:  # already have the whole file
                return
            if err.code in (404, 403):
                raise
        except (http.client.IncompleteRead, OSError) as err:
            print(f"  attempt {attempt}/{max_attempts} interrupted ({err.__class__.__name__}); retrying...")
        time.sleep(min(2 * attempt, 15))
    raise OSError(f"Could not finish downloading {url}")


def download_gzip(urls: list[str], dest: Path) -> Path:
    """Download the first working URL to dest. A complete cached file is reused."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and is_valid_gzip(dest):
        print(f"Using cached {dest}")
        return dest
    dest.unlink(missing_ok=True)

    partial = dest.with_suffix(dest.suffix + ".part")
    for url in urls:
        print(f"Downloading {url} ...")
        try:
            fetch_with_resume(url, partial)
        except OSError as err:
            print(f"  failed: {err}")
            partial.unlink(missing_ok=True)
            continue
        if is_valid_gzip(partial):
            partial.rename(dest)
            return dest
        partial.unlink(missing_ok=True)
    raise OSError(
        f"Could not download {dest.name}. Download it in a browser from {urls[0]} "
        f"and save it as {dest}."
    )


# GEO parsing

def read_platform_table(path: Path) -> pd.DataFrame:
    """Read the probe table from a GEO .annot or .soft file."""
    lines = []
    in_table = False
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("!platform_table_begin"):
                in_table = True
            elif line.startswith("!platform_table_end"):
                break
            elif in_table:
                lines.append(line)
    if not lines:
        raise ValueError(f"No platform table found in {path}")
    return pd.read_csv(io.StringIO("".join(lines)), sep="\t", low_memory=False)


def load_gpl_gene_map(gpl_id: str) -> pd.Series:
    """Return probe ID -> gene symbol for a GEO platform."""
    print(f"Loading platform annotation {gpl_id}...")
    path = download_gzip(GPL_URLS, GPL_DIR / f"{gpl_id}.annot.gz")
    table = read_platform_table(path)

    exact = [c for c in table.columns if c.lower() in {"gene symbol", "gene_symbol", "gene"}]
    partial = [c for c in table.columns if "symbol" in c.lower()]
    candidates = exact or partial
    if not candidates:
        raise ValueError(f"No gene symbol column in {gpl_id}: {list(table.columns)}")
    symbol_col = candidates[0]

    mapping = table[["ID", symbol_col]].dropna()
    genes = mapping[symbol_col].astype(str).str.split("///").str[0].str.strip()
    keep = ~genes.isin(["", "---"]) & (genes.str.lower() != "nan")
    return pd.Series(genes[keep].to_numpy(), index=mapping["ID"].astype(str).str.strip()[keep])


def load_gse39582(
    matrix_path: Path, probe_to_gene: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return gene-level expression (samples x genes) and labels with TNM stage."""
    sample_ids: list[str] = []
    sources: list[str] = []
    stages: list[str] = []

    with gzip.open(matrix_path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                break
            fields = [x.strip('"') for x in line.rstrip("\r\n").split("\t")]
            if fields[0] == "!Sample_geo_accession":
                sample_ids = fields[1:]
            elif fields[0] == "!Sample_source_name_ch1":
                sources = fields[1:]
            elif fields[0] == "!Sample_characteristics_ch1":
                if any(p.lower().startswith("tnm.stage:") for p in fields[1:]):
                    stages = fields[1:]

    labels, stage_values = [], []
    for i, sample_id in enumerate(sample_ids):
        source = sources[i].lower() if i < len(sources) else ""
        if "non tumoral" in source:
            labels.append(0)
        elif "adenocarcinoma" in source:
            labels.append(1)
        else:
            raise ValueError(f"Unrecognized phenotype for {sample_id}: {source}")
        has_stage = i < len(stages) and ":" in stages[i]
        stage_values.append(stages[i].split(":", 1)[1].strip() if has_stage else "N/A")
    meta = pd.DataFrame({"label": labels, "tnm_stage": stage_values}, index=sample_ids)

    betas = pd.read_csv(matrix_path, sep="\t", comment="!", index_col=0, low_memory=False)
    betas.index = betas.index.astype(str).str.strip()
    probes = betas.index.intersection(probe_to_gene.index)
    expression = betas.loc[probes, sample_ids].astype(np.float32)

    # Several probes can map to one gene; take their median
    genes = probe_to_gene.loc[probes].to_numpy()
    return expression.groupby(genes, sort=True).median().T.astype(np.float32), meta


# Modelling

def row_zscore(X: np.ndarray) -> np.ndarray:
    """Z-score each sample across genes, so platforms share a scale."""
    std = X.std(axis=1, keepdims=True)
    return (X - X.mean(axis=1, keepdims=True)) / np.where(std < 1e-6, 1.0, std)


def preprocess(
    X_tcga: np.ndarray, X_ext: np.ndarray, y_tcga: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Fit feature selection on TCGA only, then apply it to the external cohort."""
    variance_filter = VarianceThreshold(threshold=VARIANCE_THRESHOLD)
    X_tcga = variance_filter.fit_transform(X_tcga)
    X_ext = variance_filter.transform(X_ext) # type: ignore

    selector = SelectKBest(score_func=f_classif, k=min(K_RNA, X_tcga.shape[1]))
    X_tcga = selector.fit_transform(X_tcga, y_tcga)
    return X_tcga.astype(np.float32), selector.transform(X_ext).astype(np.float32) # type: ignore


def build_models(y_train: np.ndarray) -> dict:
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=300, max_depth=8, class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=-1,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=-1, verbose=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, scale_pos_weight=scale_pos_weight,
            eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1,
        ),
    }


def evaluate(name: str, task: str, probs: np.ndarray, y_true: np.ndarray) -> dict:
    preds = (probs >= DECISION_THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    return {
        "cohort": "GSE39582",
        "modality": "RNA_only",
        "task": task,
        "model": name,
        "n_pos": int((y_true == 1).sum()),
        "n_neg": int((y_true == 0).sum()),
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


# Figures

def save_figure(fig: plt.Figure, title: str, filename: str, y: float = 1.0) -> Path: # type: ignore
    fig.suptitle(title, fontsize=14, fontweight="bold", y=y)
    path = REPORTS_DIR / filename
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_metrics(results: pd.DataFrame) -> Path:
    melted = results.melt(
        id_vars=["task", "model"], value_vars=METRICS, var_name="Metric", value_name="Score"
    )
    melted["Metric"] = melted["Metric"].str.upper().str.replace("_", "-")
    grid = sns.catplot(
        data=melted, x="Metric", y="Score", hue="model", col="task", col_order=TASKS,
        kind="bar", height=4.8, aspect=1.1,
    )
    grid.set_titles("{col_name}", fontweight="bold", fontsize=11)
    grid.set_axis_labels("", "Score")
    grid.set(ylim=(0, 1.1))
    for ax in grid.axes.flat:
        ax.tick_params(axis="x", rotation=20)
        for container in ax.containers:
            ax.bar_label(container, fmt="%.2f", fontsize=7, padding=2)
    return save_figure(
        grid.figure, "GSE39582 External Validation Metrics (TCGA-COAD → GSE39582)",
        "external_validation_gse39582_metrics.png", y=1.03,
    )


def plot_curves(curves: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(12, 9.5))
    models = list(next(iter(curves.values())))
    colors = dict(zip(models, sns.color_palette("muted", len(models))))
    # One curve = one line. Without estimator=None, seaborn would average repeated x values.
    line = dict(estimator=None, sort=False, errorbar=None, linewidth=2)

    for col, task in enumerate(TASKS):
        roc_ax, pr_ax = axes[0, col], axes[1, col]
        for name, (y_true, probs) in curves[task].items():
            fpr, tpr, _ = roc_curve(y_true, probs)
            sns.lineplot(x=fpr, y=tpr, ax=roc_ax, color=colors[name],
                         label=f"{name} (AUC={roc_auc_score(y_true, probs):.3f})", **line) # type: ignore
            precision, recall, _ = precision_recall_curve(y_true, probs)
            sns.lineplot(x=recall, y=precision, ax=pr_ax, color=colors[name],
                         label=f"{name} (AP={average_precision_score(y_true, probs):.3f})", **line) # type: ignore

        prevalence = float(np.mean(next(iter(curves[task].values()))[0]))
        roc_ax.plot([0, 1], [0, 1], "--", color="gray", lw=1, label="Random (0.500)")
        pr_ax.axhline(prevalence, linestyle="--", color="gray", lw=1,
                      label=f"Baseline ({prevalence:.3f})")
        name = task.replace("_", " ")
        roc_ax.set(title=f"ROC: {name}", xlabel="False positive rate",
                   ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.02))
        pr_ax.set(title=f"PR: {name}", xlabel="Recall (sensitivity)",
                  ylabel="Precision (PPV)", xlim=(0, 1), ylim=(0, 1.02))
        roc_ax.legend(loc="lower right", fontsize=8)
        pr_ax.legend(loc="lower left", fontsize=8)

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return save_figure(
        fig, "External Validation Curves (TCGA-COAD → GSE39582)",
        "external_validation_gse39582_roc_pr.png", y=0.98,
    )


def plot_confusion_matrices(results: pd.DataFrame) -> Path:
    models = list(results["model"].unique())
    fig, axes = plt.subplots(len(models), len(TASKS), figsize=(10, 4 * len(models)))
    axes = np.atleast_2d(axes)
    for r, model in enumerate(models):
        for c, task in enumerate(TASKS):
            row = results[(results["model"] == model) & (results["task"] == task)].iloc[0]
            sns.heatmap(
                [[row["tn"], row["fp"]], [row["fn"], row["tp"]]],
                annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Normal (0)", "Tumor (1)"], yticklabels=["Normal (0)", "Tumor (1)"],
                annot_kws={"size": 11, "weight": "bold"}, ax=axes[r, c],
            )
            axes[r, c].set(xlabel="Predicted", ylabel="True")
            axes[r, c].set_title(
                f"{model} | {task}\nAUC={row['roc_auc']:.3f}, F1={row['f1']:.3f}",
                fontsize=10, fontweight="bold",
            )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return save_figure(
        fig, f"Confusion Matrices: GSE39582 (threshold = {DECISION_THRESHOLD})",
        "external_validation_gse39582_confusion_matrices.png", y=0.99,
    )


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    probe_to_gene = load_gpl_gene_map(GPL_ID)

    print("Loading GSE39582 expression matrix...")
    download_gzip([MATRIX_URL], EXT_MATRIX_PATH)
    ext_rna, meta = load_gse39582(EXT_MATRIX_PATH, probe_to_gene)
    print(
        f"GSE39582 loaded: {len(meta)} samples "
        f"(Tumor={int((meta['label'] == 1).sum())}, Normal={int((meta['label'] == 0).sum())})"
    )

    manifest = pd.read_parquet(MANIFEST_PATH, columns=["sampleID", "label"])
    tcga_ids = manifest["sampleID"].tolist()
    y_tcga = manifest["label"].to_numpy(dtype=np.int32)

    print("Loading TCGA-COAD RNA-seq matrix...")
    tcga_rna = pd.read_parquet(RNA_PATH).loc[tcga_ids].astype(np.float32)

    shared = tcga_rna.columns.intersection(ext_rna.columns)
    print(f"Shared genes (TCGA-COAD ∩ GSE39582): {len(shared)}")
    X_tcga, X_ext = preprocess(
        row_zscore(tcga_rna[shared].to_numpy()), row_zscore(ext_rna[shared].to_numpy()), y_tcga
    )

    is_early = meta["tnm_stage"].isin(EARLY_STAGES)
    splits = {
        TASKS[0]: np.ones(len(meta), dtype=bool),
        TASKS[1]: ((meta["label"] == 0) | ((meta["label"] == 1) & is_early)).to_numpy(),
    }

    results = []
    curves: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {t: {} for t in TASKS}
    for name, model in build_models(y_tcga).items():
        model.fit(X_tcga, y_tcga)
        probs = model.predict_proba(X_ext)[:, 1]
        for task, mask in splits.items():
            y_sub = meta.loc[mask, "label"].to_numpy(dtype=np.int32)
            results.append(evaluate(name, task, probs[mask], y_sub))
            curves[task][name] = (y_sub, probs[mask])

    table = pd.DataFrame(results).sort_values(["task", "roc_auc"], ascending=[True, False])
    table.to_csv(REPORTS_DIR / "external_validation_gse39582.csv", index=False)

    paths = [plot_metrics(table), plot_curves(curves), plot_confusion_matrices(table)]
    print("Saved visualizations to:\n" + "\n".join(f"  - {p}" for p in paths))
    print("\n--- Zero-Shot External Validation (TCGA-COAD -> GSE39582) ---")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()