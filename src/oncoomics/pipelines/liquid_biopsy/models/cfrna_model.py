from __future__ import annotations

import gc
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from oncoomics.evaluation.calibration import compute_calibration_summary
from oncoomics.evaluation.confidence_intervals import bootstrap_metric_cis

INTERIM_DIR = Path("data/interim/liquid_biopsy")
REPORTS_DIR = Path("reports/liquid_biopsy/benchmarks")
N_SPLITS = 5
K_FEATURES = 200
N_BOOT = 300
RANDOM_STATE = 42


def get_models(n_pos: int, n_neg: int) -> dict[str, object]:
    scale_pos = n_neg / max(n_pos, 1)
    return {
        "LogisticRegression": LogisticRegression(
            alpha=10.0,  # = 1/C; same fit as the former C=0.1 (sklearn>=1.10)
            class_weight="balanced",
            max_iter=2000,
            random_state=RANDOM_STATE,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            verbose=-1,
            n_jobs=-1,
        ),
    }


def sensitivity_at_specificity(
    y_true: np.ndarray, y_prob: np.ndarray, target_spec: float
) -> float:
    neg_probs = y_prob[y_true == 0]
    thresh = float(np.quantile(neg_probs, target_spec))
    pos_probs = y_prob[y_true == 1]
    return float(np.mean(pos_probs >= thresh))


def run_cv_task(
    X: np.ndarray,
    y: np.ndarray,
    task_name: str,
    feature_set_name: str,
) -> tuple[list[dict], pd.DataFrame]:
    print(
        f"-> Running {task_name} | {feature_set_name} "
        f"(samples={X.shape[0]}, features={X.shape[1]}, "
        f"pos={int((y == 1).sum())}, neg={int((y == 0).sum())})..."
    )
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    model_names = list(get_models(1, 1).keys())
    oof_probs = {name: np.zeros(len(y), dtype=np.float32) for name in model_names}

    for tr_idx, va_idx in skf.split(X, y):
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_va = X[va_idx]

        vt = VarianceThreshold(threshold=1e-4)
        X_tr_vt = vt.fit_transform(X_tr)
        X_va_vt = vt.transform(X_va)

        skb = SelectKBest(score_func=f_classif, k=min(K_FEATURES, X_tr_vt.shape[1]))
        X_tr_sel = skb.fit_transform(X_tr_vt, y_tr)
        X_va_sel = skb.transform(X_va_vt)

        scaler = StandardScaler()
        X_tr_sc = scaler.fit_transform(X_tr_sel)
        X_va_sc = scaler.transform(X_va_sel)

        models = get_models(int((y_tr == 1).sum()), int((y_tr == 0).sum()))
        for name, clf in models.items():
            clf.fit(X_tr_sc, y_tr)  # type: ignore
            oof_probs[name][va_idx] = clf.predict_proba(X_va_sc)[:, 1]  # type: ignore

    summary_rows = []
    oof_df = pd.DataFrame({"y_true": y})
    for name, probs in oof_probs.items():
        oof_df[f"prob_{name}"] = probs
        ci_df = bootstrap_metric_cis(
            y, probs, n_boot=N_BOOT, random_state=RANDOM_STATE
        ).set_index("metric")
        cal, _ = compute_calibration_summary(y, probs)
        summary_rows.append(
            {
                "task": task_name,
                "feature_set": feature_set_name,
                "model": name,
                "n_samples": len(y),
                "n_pos": int((y == 1).sum()),
                "n_neg": int((y == 0).sum()),
                "roc_auc": ci_df.loc["roc_auc", "point_estimate"],
                "roc_auc_ci_low": ci_df.loc["roc_auc", "ci_lower_95"],
                "roc_auc_ci_high": ci_df.loc["roc_auc", "ci_upper_95"],
                "pr_auc": ci_df.loc["pr_auc", "point_estimate"],
                "sens_at_90_spec": sensitivity_at_specificity(y, probs, 0.90),
                "sens_at_95_spec": sensitivity_at_specificity(y, probs, 0.95),
                "brier_score": cal["brier_score"],
            }
        )
    return summary_rows, oof_df


def save_visualizations(
    res_df: pd.DataFrame,
    oof_store: dict[tuple[str, str], pd.DataFrame],
    reports_dir: Path,
) -> None:
    sns.set_theme(style="whitegrid", context="notebook", palette="muted")
    tasks = ["CRC_vs_Healthy", "CRC_vs_OtherCancers"]
    fset_order = ["all_cfrna", "mRNA_only", "circRNA_only"]

    # 1. ROC-AUC by Feature Set & Model
    g_auc = sns.catplot(
        data=res_df,
        x="feature_set",
        y="roc_auc",
        hue="model",
        col="task",
        order=fset_order,
        col_order=tasks,
        kind="bar",
        height=4.8,
        aspect=1.1,
    )
    g_auc.set_titles("{col_name}", fontweight="bold", fontsize=12)
    g_auc.set_axis_labels("Feature Set", "ROC-AUC (5-Fold OOF)")
    g_auc.set(ylim=(0, 1.08))
    for ax in g_auc.axes.flat:
        ax.axhline(0.5, linestyle="--", color="gray", lw=1)
        for container in ax.containers:
            ax.bar_label(container, fmt="%.2f", fontsize=7, padding=2)  # type: ignore
    g_auc.fig.suptitle(
        "GSE174302 cfRNA Benchmark — ROC-AUC (Intron-Spanning)",
        fontsize=14,
        fontweight="bold",
        y=1.03,
    )
    auc_path = reports_dir / "gse174302_cfrna_roc_auc.png"
    g_auc.savefig(auc_path, dpi=300, bbox_inches="tight")
    plt.close(g_auc.fig)

    # 2. Sensitivity at 90% and 95% Specificity
    melted_sens = res_df.melt(
        id_vars=["task", "feature_set", "model"],
        value_vars=["sens_at_90_spec", "sens_at_95_spec"],
        var_name="Spec_Target",
        value_name="Sensitivity",
    )
    melted_sens["Spec_Target"] = melted_sens["Spec_Target"].map(
        {
            "sens_at_90_spec": "Sens @ 90% Spec",
            "sens_at_95_spec": "Sens @ 95% Spec",
        }
    )
    g_sens = sns.catplot(
        data=melted_sens,
        x="feature_set",
        y="Sensitivity",
        hue="model",
        col="Spec_Target",
        row="task",
        order=fset_order,
        row_order=tasks,
        kind="bar",
        height=4.0,
        aspect=1.15,
    )
    g_sens.set_titles("{row_name} | {col_name}", fontweight="bold", fontsize=10)
    g_sens.set_axis_labels("Feature Set", "Sensitivity")
    g_sens.set(ylim=(0, 1.08))
    for ax in g_sens.axes.flat:
        for container in ax.containers:
            ax.bar_label(container, fmt="%.2f", fontsize=7, padding=2)  # type: ignore
    g_sens.fig.suptitle(
        "GSE174302 cfRNA — High-Specificity Sensitivity Benchmarks",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    sens_path = reports_dir / "gse174302_cfrna_sens_at_spec.png"
    g_sens.savefig(sens_path, dpi=300, bbox_inches="tight")
    plt.close(g_sens.fig)

    # 3. ROC & PR Curves for each task's best feature set
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.5))
    model_names = list(get_models(1, 1).keys())
    colors = sns.color_palette("muted", n_colors=len(model_names))

    for col, task in enumerate(tasks):
        best_fset = (
            res_df[res_df["task"] == task]
            .groupby("feature_set")["roc_auc"]
            .mean()
            .idxmax()
        )
        oof_df = oof_store[(task, best_fset)] # type: ignore
        y_true = oof_df["y_true"].to_numpy()
        baseline_prev = float(np.mean(y_true))

        ax_roc = axes[0, col]
        ax_pr = axes[1, col]

        for m_name, color in zip(model_names, colors):
            probs = oof_df[f"prob_{m_name}"].to_numpy()
            fpr, tpr, _ = roc_curve(y_true, probs)
            auc_val = roc_auc_score(y_true, probs)
            sns.lineplot(
                x=fpr,
                y=tpr,
                ax=ax_roc,
                lw=2,
                color=color,
                label=f"{m_name} (AUC={auc_val:.3f})",
            )

            precision, recall, _ = precision_recall_curve(y_true, probs)
            ap_val = average_precision_score(y_true, probs)
            sns.lineplot(
                x=recall,
                y=precision,
                ax=ax_pr,
                lw=2,
                color=color,
                label=f"{m_name} (AP={ap_val:.3f})",
            )

        ax_roc.plot([0, 1], [0, 1], linestyle="--", color="gray", lw=1, label="Random")
        ax_roc.set_title(
            f"ROC — {task.replace('_', ' ')} ({best_fset})",
            fontsize=11,
            fontweight="bold",
        )
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate")
        ax_roc.set_xlim(0, 1)
        ax_roc.set_ylim(0, 1.02)
        ax_roc.legend(loc="lower right", fontsize=8)

        ax_pr.axhline(
            baseline_prev,
            linestyle="--",
            color="gray",
            lw=1,
            label=f"Baseline ({baseline_prev:.3f})",
        )
        ax_pr.set_title(
            f"PR — {task.replace('_', ' ')} ({best_fset})",
            fontsize=11,
            fontweight="bold",
        )
        ax_pr.set_xlabel("Recall (Sensitivity)")
        ax_pr.set_ylabel("Precision (PPV)")
        ax_pr.set_xlim(0, 1)
        ax_pr.set_ylim(0, 1.02)
        ax_pr.legend(loc="lower left", fontsize=8)

    fig.suptitle(
        "GSE174302 cfRNA — ROC & PR Curves (Best Feature Set per Task)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])  # type: ignore
    curves_path = reports_dir / "gse174302_cfrna_roc_pr_curves.png"
    fig.savefig(curves_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 4. Brier Score (Calibration Error — lower is better)
    g_brier = sns.catplot(
        data=res_df,
        x="feature_set",
        y="brier_score",
        hue="model",
        col="task",
        order=fset_order,
        col_order=tasks,
        kind="bar",
        height=4.5,
        aspect=1.1,
    )
    g_brier.set_titles("{col_name}", fontweight="bold", fontsize=12)
    g_brier.set_axis_labels("Feature Set", "Brier Score (lower is better)")
    for ax in g_brier.axes.flat:
        for container in ax.containers:
            ax.bar_label(container, fmt="%.3f", fontsize=7, padding=2)  # type: ignore
    g_brier.fig.suptitle(
        "GSE174302 cfRNA — Calibration Error (Brier Score)",
        fontsize=14,
        fontweight="bold",
        y=1.03,
    )
    brier_path = reports_dir / "gse174302_cfrna_brier_score.png"
    g_brier.savefig(brier_path, dpi=300, bbox_inches="tight")
    plt.close(g_brier.fig)

    print(
        "Saved visualizations to:\n"
        f"  - {auc_path}\n"
        f"  - {sens_path}\n"
        f"  - {curves_path}\n"
        f"  - {brier_path}"
    )


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_parquet(INTERIM_DIR / "gse174302_manifest.parquet")
    X_all = pd.read_parquet(INTERIM_DIR / "gse174302_intron_spanning_log1p_cpm.parquet")
    fmeta = pd.read_parquet(INTERIM_DIR / "gse174302_intron_spanning_features.parquet")

    tasks = {
        "CRC_vs_Healthy": manifest["disease"].isin(
            ["Colorectal Cancer patient", "Healthy donor"]
        ),
        "CRC_vs_OtherCancers": manifest["disease"] != "Healthy donor",
    }
    feature_sets = {
        "all_cfrna": X_all.columns,
        "mRNA_only": fmeta.index[fmeta["biotype"] == "mRNA"],
        "circRNA_only": fmeta.index[fmeta["biotype"] == "circRNA"],
    }

    all_rows = []
    oof_store: dict[tuple[str, str], pd.DataFrame] = {}

    for task_name, mask in tasks.items():
        sub_m = manifest.loc[mask]
        y = (sub_m["disease"] == "Colorectal Cancer patient").to_numpy(dtype=np.int32)
        for fset_name, cols in feature_sets.items():
            X = X_all.loc[sub_m.index, cols].to_numpy(dtype=np.float32)
            rows, oof_df = run_cv_task(X, y, task_name, fset_name)
            all_rows.extend(rows)
            oof_df.to_csv(
                REPORTS_DIR / f"gse174302_{task_name}_{fset_name}_oof.csv",
                index=False,
            )
            oof_store[(task_name, fset_name)] = oof_df
            del X
            gc.collect()

    res_df = pd.DataFrame(all_rows).sort_values(
        ["task", "roc_auc"], ascending=[True, False]
    )
    res_df.to_csv(REPORTS_DIR / "gse174302_cfrna_benchmark.csv", index=False)

    save_visualizations(res_df, oof_store, REPORTS_DIR)

    print("\n=== GSE174302 cfRNA Benchmark (5-Fold CV, Intron-Spanning) ===")
    print(res_df.to_string(index=False))


if __name__ == "__main__":
    main()