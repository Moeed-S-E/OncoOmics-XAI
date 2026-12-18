import gc
import gzip
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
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
METH_PATH = Path("data/interim/methylation_expression.parquet")
EXT_MATRIX_PATH = Path("data/raw/external/GSE193535/GSE193535_series_matrix.txt.gz")
REPORTS_DIR = Path("reports")

RANDOM_STATE = 42
METH_MAX_MISSING = 0.20
K_METH = 200


def orient_methylation_features(
    meth_df: pd.DataFrame, sample_ids: list[str]
) -> pd.DataFrame:
    if set(meth_df.columns) == set(sample_ids):
        return meth_df.loc[:, sample_ids]
    if set(meth_df.index) == set(sample_ids):
        return meth_df.loc[sample_ids].T
    raise ValueError("Could not align TCGA methylation sample axis.")


def load_gse193535_streaming(
    matrix_path: Path, keep_probes: set[str]
) -> tuple[pd.DataFrame, pd.Series]:
    if not matrix_path.exists():
        raise FileNotFoundError(f"Missing {matrix_path}")

    sample_ids: list[str] = []
    disease_states: list[str] = []
    source_names: list[str] = []

    probe_ids: list[str] = []
    rows: list[np.ndarray] = []

    with gzip.open(matrix_path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("!Sample_geo_accession"):
                sample_ids = [x.strip('"') for x in line.rstrip("\r\n").split("\t")[1:]]
            elif line.startswith("!Sample_source_name_ch1"):
                source_names = [x.strip('"') for x in line.rstrip("\r\n").split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1"):
                parts = [x.strip('"') for x in line.rstrip("\r\n").split("\t")[1:]]
                if parts and any("disease state:" in p.lower() for p in parts):
                    disease_states = parts
            elif line.startswith("!series_matrix_table_begin"):
                break

        if not sample_ids:
            raise ValueError("Could not parse !Sample_geo_accession from GSE193535.")

        # Read header line ("ID_REF" + GSM IDs)
        header = next(f).rstrip("\r\n").split("\t")
        col_ids = [x.strip('"') for x in header[1:]]
        if col_ids != sample_ids:
            sample_ids = col_ids

        # Stream probe rows, keeping only probes present in TCGA-COAD
        for line in f:
            if line.startswith("!series_matrix_table_end"):
                break
            parts = line.rstrip("\r\n").split("\t")
            probe_id = parts[0].strip('"').strip()
            if probe_id not in keep_probes:
                continue
            vals = np.array(
                [
                    np.nan
                    if (v == "" or v.upper() == "NA" or v.lower() == "null")
                    else float(v)
                    for v in parts[1:]
                ],
                dtype=np.float32,
            )
            probe_ids.append(probe_id)
            rows.append(vals)

    labels = []
    for i, gsm_id in enumerate(sample_ids):
        state = disease_states[i].lower() if i < len(disease_states) else ""
        src = source_names[i].lower() if i < len(source_names) else ""
        if "tumor" in state or "crc" in src:
            labels.append(1)
        elif "normal" in state or "normal" in src:
            labels.append(0)
        else:
            raise ValueError(
                f"Unrecognized phenotype for {gsm_id}: state={state!r}, src={src!r}"
            )

    ext_meth_df = pd.DataFrame(
        np.vstack(rows), index=probe_ids, columns=sample_ids, dtype=np.float32
    )
    del rows, probe_ids
    gc.collect()

    y_ext = pd.Series(labels, index=sample_ids, name="label", dtype=np.int32)
    return ext_meth_df, y_ext


def save_sns_visualizations(
    res_df: pd.DataFrame,
    y_true: np.ndarray,
    model_probs: dict[str, np.ndarray],
    reports_dir: Path,
) -> None:
    sns.set_theme(style="whitegrid", context="notebook", palette="muted")

    # 1. Grouped Bar Chart of Evaluation Metrics
    metrics = ["roc_auc", "pr_auc", "f1", "sensitivity", "specificity"]
    melted = res_df.melt(
        id_vars="model",
        value_vars=metrics,
        var_name="Metric",
        value_name="Score",
    )
    melted["Metric"] = melted["Metric"].str.upper().str.replace("_", "-")

    plt.figure(figsize=(10, 6))
    ax = sns.barplot(data=melted, x="Metric", y="Score", hue="model")
    ax.set_ylim(0, 1.08)
    ax.set_title(
        "GSE193535 Zero-Shot External Validation Metrics (TCGA-COAD → GSE193535)",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_ylabel("Score")
    ax.set_xlabel("")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)  # type: ignore
    plt.legend(title="Model", loc="lower right")
    plt.tight_layout()
    metrics_path = reports_dir / "gse193535_metrics_comparison.png"
    plt.savefig(metrics_path, dpi=300, bbox_inches="tight")
    plt.close()

    # 2. Confusion Matrix Heatmaps
    n_models = len(res_df)
    fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 4.5))
    if n_models == 1:
        axes = [axes]

    for ax_cm, (_, row) in zip(axes, res_df.iterrows()):
        cm = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Normal (0)", "Tumor (1)"],
            yticklabels=["Normal (0)", "Tumor (1)"],
            annot_kws={"size": 12, "weight": "bold"},
            ax=ax_cm,
        )
        ax_cm.set_title(
            f"{row['model']}\nAUC={row['roc_auc']:.3f} | F1={row['f1']:.3f}",
            fontsize=11,
            fontweight="bold",
        )
        ax_cm.set_xlabel("Predicted")
        ax_cm.set_ylabel("True")

    fig.suptitle(
        "Confusion Matrices — GSE193535 (Threshold = 0.5)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    cm_path = reports_dir / "gse193535_confusion_matrices.png"
    plt.savefig(cm_path, dpi=300, bbox_inches="tight")
    plt.close()

    # 3. ROC and Precision-Recall Curves
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(12, 5.5))
    colors = sns.color_palette("muted", n_colors=len(model_probs))
    baseline_prev = float(np.mean(y_true))

    for (name, probs), color in zip(model_probs.items(), colors):
        fpr, tpr, _ = roc_curve(y_true, probs)
        roc_auc = roc_auc_score(y_true, probs)
        sns.lineplot(
            x=fpr,
            y=tpr,
            ax=ax_roc,
            lw=2,
            color=color,
            label=f"{name} (AUC = {roc_auc:.3f})",
        )

        precision, recall, _ = precision_recall_curve(y_true, probs)
        pr_auc = average_precision_score(y_true, probs)
        sns.lineplot(
            x=recall,
            y=precision,
            ax=ax_pr,
            lw=2,
            color=color,
            label=f"{name} (AP = {pr_auc:.3f})",
        )

    ax_roc.plot([0, 1], [0, 1], linestyle="--", color="gray", lw=1, label="Random (0.500)")
    ax_roc.set_title("ROC Curve — GSE193535", fontsize=12, fontweight="bold")
    ax_roc.set_xlabel("False Positive Rate (1 - Specificity)")
    ax_roc.set_ylabel("True Positive Rate (Sensitivity)")
    ax_roc.set_xlim(0, 1)
    ax_roc.set_ylim(0, 1.02)
    ax_roc.legend(loc="lower right", fontsize=9)

    ax_pr.axhline(
        baseline_prev,
        linestyle="--",
        color="gray",
        lw=1,
        label=f"Baseline ({baseline_prev:.3f})",
    )
    ax_pr.set_title("Precision-Recall Curve — GSE193535", fontsize=12, fontweight="bold")
    ax_pr.set_xlabel("Recall (Sensitivity)")
    ax_pr.set_ylabel("Precision (PPV)")
    ax_pr.set_xlim(0, 1)
    ax_pr.set_ylim(0, 1.02)
    ax_pr.legend(loc="lower left", fontsize=9)

    fig.suptitle(
        "Zero-Shot External Validation Curves (TCGA-COAD → GSE193535)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])  # type: ignore
    curves_path = reports_dir / "gse193535_roc_pr_curves.png"
    fig.savefig(curves_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved plots to:\n  - {metrics_path}\n  - {cm_path}\n  - {curves_path}")


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_parquet(MANIFEST_PATH, columns=["sampleID", "label"])
    tcga_ids = manifest["sampleID"].tolist()
    y_tcga = manifest["label"].to_numpy(dtype=np.int32)
    del manifest

    print("Loading TCGA-COAD methylation matrix...")
    tcga_meth = pd.read_parquet(METH_PATH, thrift_string_size_limit=1_000_000_000)
    tcga_meth = orient_methylation_features(tcga_meth, tcga_ids).astype(np.float32, copy=False)  # type: ignore
    tcga_meth.index = tcga_meth.index.astype(str).str.strip()

    missing_rate = tcga_meth.isna().mean(axis=1)
    tcga_keep = missing_rate[missing_rate <= METH_MAX_MISSING].index
    tcga_meth = tcga_meth.loc[tcga_keep]
    del missing_rate
    gc.collect()

    print(f"TCGA-COAD probes after missingness filter: {len(tcga_keep)}")

    print(f"Streaming GSE193535 (keeping only {len(tcga_keep)} TCGA probes)...")
    ext_meth_df, y_ext = load_gse193535_streaming(EXT_MATRIX_PATH, set(tcga_keep))

    shared_probes = tcga_keep.intersection(ext_meth_df.index)
    print(
        f"GSE193535 loaded: {len(y_ext)} samples "
        f"(Tumor={int((y_ext == 1).sum())}, Normal={int((y_ext == 0).sum())})"
    )
    print(f"Shared CpG probes (TCGA-COAD ∩ GSE193535): {len(shared_probes)}")
    if len(shared_probes) == 0:
        raise ValueError("No overlapping CpG probes found between TCGA-COAD and GSE193535.")

    X_tr = tcga_meth.loc[shared_probes, tcga_ids].to_numpy(dtype=np.float32, copy=True).T
    del tcga_meth
    gc.collect()

    X_ext = ext_meth_df.loc[shared_probes, y_ext.index].to_numpy(dtype=np.float32, copy=True).T
    del ext_meth_df, tcga_keep, shared_probes
    gc.collect()

    # Fit preprocessing strictly on TCGA-COAD in float32
    imputer = SimpleImputer(strategy="median", copy=False)
    X_tr = imputer.fit_transform(X_tr).astype(np.float32, copy=False)
    X_ext = imputer.transform(X_ext).astype(np.float32, copy=False)  # type: ignore
    del imputer

    vt = VarianceThreshold(threshold=1e-4)
    X_tr = vt.fit_transform(X_tr).astype(np.float32, copy=False)
    X_ext = vt.transform(X_ext).astype(np.float32, copy=False)
    del vt

    skb = SelectKBest(score_func=f_classif, k=min(K_METH, X_tr.shape[1]))
    X_tr = skb.fit_transform(X_tr, y_tcga).astype(np.float32, copy=False)
    X_ext = skb.transform(X_ext).astype(np.float32, copy=False)  # type: ignore
    del skb
    gc.collect()

    n_pos = int((y_tcga == 1).sum())
    n_neg = int((y_tcga == 0).sum())

    models = {
        "LightGBM": LGBMClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=n_neg / n_pos,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    results = []
    model_probs: dict[str, np.ndarray] = {}
    y_ext_np = y_ext.to_numpy(dtype=np.int32)

    for name, model in models.items():
        model.fit(X_tr, y_tcga)
        probs = model.predict_proba(X_ext)[:, 1]
        model_probs[name] = probs

        preds = (probs >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_ext_np, preds, labels=[0, 1]).ravel()
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0

        results.append(
            {
                "cohort": "GSE193535",
                "modality": "Meth_only",
                "model": name,
                "n_tumor": int((y_ext_np == 1).sum()),
                "n_normal": int((y_ext_np == 0).sum()),
                "roc_auc": float(roc_auc_score(y_ext_np, probs)),
                "pr_auc": float(average_precision_score(y_ext_np, probs)),
                "f1": float(f1_score(y_ext_np, preds)),
                "sensitivity": float(sens),
                "specificity": float(spec),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            }
        )
        del model
        gc.collect()

    res_df = pd.DataFrame(results).sort_values("roc_auc", ascending=False)
    res_df.to_csv(REPORTS_DIR / "external_validation_gse193535.csv", index=False)

    save_sns_visualizations(res_df, y_ext_np, model_probs, REPORTS_DIR)

    print("\n--- Zero-Shot External Validation (TCGA-COAD -> GSE193535) ---")
    print(res_df.to_string(index=False))


if __name__ == "__main__":
    main()