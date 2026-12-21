from __future__ import annotations

import gc
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from oncoomics.evaluation.calibration import compute_calibration_summary
from oncoomics.explainability.uncertainty import gse174302_cohort_caveats

INTERIM_LB = Path("data/interim/liquid_biopsy")
OUT_DIR = Path("reports/liquid_biopsy/explainability")
EVIDENCE_PATH = Path("reports/integration/biomarker_evidence/cross_compartment_biomarker_evidence.csv")

N_SPLITS = 5
K_FEATURES = 200
RANDOM_STATE = 42


def binary_entropy(p: np.ndarray) -> np.ndarray:
    p_clip = np.clip(p, 1e-7, 1.0 - 1e-7)
    return -(p_clip * np.log2(p_clip) + (1.0 - p_clip) * np.log2(1.0 - p_clip))


def save_visualizations(
    cal_summary: dict,
    cal_curve: pd.DataFrame,
    unc_df: pd.DataFrame,
    examples: list[dict],
    out_dir: Path,
) -> None:
    sns.set_theme(style="whitegrid", context="notebook")

    # 1. Calibration Curve (Reliability Diagram)
    prob_col = next(
        (c for c in ["mean_pred_prob", "prob_pred", "predicted_prob"] if c in cal_curve.columns),
        cal_curve.columns[0],
    )
    obs_col = next(
        (c for c in ["observed_freq", "prob_true", "fraction_positives"] if c in cal_curve.columns),
        cal_curve.columns[1],
    )

    plt.figure(figsize=(7.5, 6))
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", lw=1.2, label="Perfect Calibration")
    sns.lineplot(
        data=cal_curve,
        x=prob_col,
        y=obs_col,
        marker="o",
        markersize=7,
        lw=2,
        color="#0072B2",
        label=f"LogisticRegression (Brier={cal_summary.get('brier_score', float('nan')):.3f})",
    )
    plt.title(
        "GSE174302 Plasma mRNA — Calibration Curve (5-Fold OOF)",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    plt.xlabel("Mean Predicted Probability (CRC)")
    plt.ylabel("Observed Fraction Positive (CRC)")
    plt.xlim(-0.02, 1.02)
    plt.ylim(-0.02, 1.02)
    plt.legend(loc="upper left", fontsize=9)
    plt.tight_layout()
    cal_path = out_dir / "gse174302_calibration_curve.png"
    plt.savefig(cal_path, dpi=300, bbox_inches="tight")
    plt.close()

    # 2. Uncertainty & Outcome Group Distributions
    group_order = [g for g in ["TP", "TN", "FP", "FN"] if g in unc_df["outcome_group"].values]
    group_palette = {"TP": "#009E73", "TN": "#0072B2", "FP": "#E69F00", "FN": "#D55E00"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    sns.stripplot(
        data=unc_df,
        x="outcome_group",
        y="pred_prob",
        order=group_order,
        hue="outcome_group",
        palette=group_palette,
        alpha=0.7,
        size=5,
        jitter=0.22,
        legend=False,
        ax=ax1,
    )
    ax1.axhline(0.5, linestyle="--", color="gray", lw=1)
    ax1.set_title("Predicted Probability by Outcome Group", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Outcome Group")
    ax1.set_ylabel("Predicted Probability (CRC)")
    ax1.set_ylim(-0.03, 1.03)

    sns.boxplot(
        data=unc_df,
        x="outcome_group",
        y="entropy_bits",
        order=group_order,
        hue="outcome_group",
        palette=group_palette,
        legend=False,
        ax=ax2,
    )
    ax2.set_title("Predictive Entropy (Uncertainty) by Outcome Group", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Outcome Group")
    ax2.set_ylabel("Binary Entropy (bits)")
    ax2.set_ylim(-0.03, 1.05)

    fig.suptitle(
        "GSE174302 Plasma mRNA — Prediction Uncertainty Diagnostics",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    unc_path = out_dir / "gse174302_uncertainty_analysis.png"
    fig.savefig(unc_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 3. Representative Patient Log-Odds Driver Waterfall/Bar Grid
    if examples:
        n_ex = len(examples)
        n_cols = min(3, n_ex)
        n_rows = int(np.ceil(n_ex / n_cols))
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.2 * n_cols, 4.2 * n_rows))
        axes_flat = np.atleast_1d(axes).ravel()

        for ax, ex in zip(axes_flat, examples):
            d_df = pd.DataFrame(ex["top_gene_drivers"]).head(10)
            d_df = d_df.sort_values("log_odds_contribution", ascending=True)
            colors = ["#D55E00" if v > 0 else "#0072B2" for v in d_df["log_odds_contribution"]]
            ax.barh(d_df["gene_symbol"], d_df["log_odds_contribution"], color=colors)
            ax.axvline(0, color="gray", lw=0.9, linestyle="--")
            ax.set_title(
                f"{ex['case_type']}: {ex['sample_id']}\n"
                f"p={ex['pred_prob']:.3f} | H={ex['entropy_bits']:.3f} bits",
                fontsize=10,
                fontweight="bold",
            )
            ax.set_xlabel("Log-Odds Contribution")
            ax.set_ylabel("")
            ax.tick_params(axis="y", labelsize=8)

        for ax in axes_flat[n_ex:]:
            ax.set_axis_off()

        fig.suptitle(
            "Representative Patient Explanations (Orange = CRC Driver, Blue = Healthy Driver)",
            fontsize=13,
            fontweight="bold",
            y=1.02,
        )
        fig.tight_layout()
        drv_path = out_dir / "gse174302_patient_examples_drivers.png"
        fig.savefig(drv_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
    else:
        drv_path = None

    print(
        "\nSaved visualizations to:\n"
        f"  - {cal_path}\n"
        f"  - {unc_path}\n"
        + (f"  - {drv_path}" if drv_path else "")
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_parquet(INTERIM_LB / "gse174302_manifest.parquet")
    X_df = pd.read_parquet(INTERIM_LB / "gse174302_intron_spanning_log1p_cpm.parquet")
    fmeta = pd.read_parquet(INTERIM_LB / "gse174302_intron_spanning_features.parquet")

    mask = manifest["disease"].isin(["Colorectal Cancer patient", "Healthy donor"])
    sub_m = manifest.loc[mask].copy()
    mrna_cols = fmeta.index[fmeta["biotype"] == "mRNA"]

    X = X_df.loc[sub_m.index, mrna_cols].to_numpy(dtype=np.float32)
    y = (sub_m["disease"] == "Colorectal Cancer patient").to_numpy(dtype=np.int32)
    sample_ids = sub_m.index.to_numpy()
    redacted_ids = {
        str(sid): f"Redacted sample {i:03d}"
        for i, sid in enumerate(sorted(map(str, sample_ids)), start=1)
    }
    del X_df
    gc.collect()

    evidence_lookup: dict[str, dict] = {}
    if EVIDENCE_PATH.exists():
        ev_df = pd.read_csv(EVIDENCE_PATH).drop_duplicates("gene_symbol").set_index("gene_symbol")
        evidence_lookup = ev_df[["evidence_tier", "total_evidence_score", "n_sig_pathways"]].to_dict("index") # type: ignore

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    oof_probs = np.zeros(len(y), dtype=float)
    oof_folds = np.zeros(len(y), dtype=int)
    patient_contribs: dict[str, list[dict]] = {}

    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(X, y), start=1):
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_va = X[va_idx]

        vt = VarianceThreshold(threshold=1e-4)
        X_tr_vt = vt.fit_transform(X_tr)
        X_va_vt = vt.transform(X_va)
        kept_vt = mrna_cols[vt.get_support()]

        skb = SelectKBest(score_func=f_classif, k=min(K_FEATURES, X_tr_vt.shape[1]))
        X_tr_sel = skb.fit_transform(X_tr_vt, y_tr)
        X_va_sel = skb.transform(X_va_vt)
        kept_skb = kept_vt[skb.get_support()]

        scaler = StandardScaler()
        X_tr_sc = scaler.fit_transform(X_tr_sel)
        X_va_sc = scaler.transform(X_va_sel)

        clf = LogisticRegression(
            alpha=10.0,  # = 1/C; same fit as the former C=0.1 (sklearn>=1.10) # type: ignore
            class_weight="balanced",
            max_iter=2000,
            random_state=RANDOM_STATE,
        )
        clf.fit(X_tr_sc, y_tr)

        probs_va = clf.predict_proba(X_va_sc)[:, 1]
        oof_probs[va_idx] = probs_va
        oof_folds[va_idx] = fold_idx

        weights = clf.coef_[0]
        # Exact linear SHAP / log-odds contribution relative to training mean (0 in z-space)
        contrib_mat = X_va_sc * weights[None, :]

        for row_i, global_i in enumerate(va_idx):
            sid = str(sample_ids[global_i])
            c_vec = contrib_mat[row_i]
            top_idx = np.argsort(np.abs(c_vec))[::-1][:12]
            drivers = []
            for j in top_idx:
                fid = kept_skb[j]
                gene = str(fmeta.loc[fid, "gene_symbol"])
                ev = evidence_lookup.get(gene, {})
                drivers.append(
                    {
                        "gene_symbol": gene,
                        "log_odds_contribution": round(float(c_vec[j]), 4),
                        "z_score": round(float(X_va_sc[row_i, j]), 3), # type: ignore
                        "evidence_tier": ev.get("evidence_tier", "Single-Compartment Candidate"),
                        "n_sig_pathways": int(ev.get("n_sig_pathways", 0)),
                    }
                )
            patient_contribs[sid] = drivers

    del X
    gc.collect()

    # Calibration & uncertainty table
    cal_summary, cal_curve = compute_calibration_summary(y, oof_probs)
    cal_curve.to_csv(OUT_DIR / "gse174302_calibration_curve.csv", index=False)

    unc_df = pd.DataFrame(
        {
            "sample_id": [redacted_ids[str(sid)] for sid in sample_ids],
            "disease": sub_m["disease"].to_numpy(),
            "y_true": y,
            "oof_fold": oof_folds,
            "pred_prob": np.round(oof_probs, 4),
            "pred_label": (oof_probs >= 0.5).astype(int),
            "entropy_bits": np.round(binary_entropy(oof_probs), 4),
            "confidence_margin": np.round(np.abs(oof_probs - 0.5), 4),
        }
    )
    unc_df["outcome_group"] = np.select(
        [
            (unc_df["y_true"] == 1) & (unc_df["pred_label"] == 1),
            (unc_df["y_true"] == 0) & (unc_df["pred_label"] == 0),
            (unc_df["y_true"] == 0) & (unc_df["pred_label"] == 1),
            (unc_df["y_true"] == 1) & (unc_df["pred_label"] == 0),
        ],
        ["TP", "TN", "FP", "FN"],
        default="Other",
    )
    unc_df.to_csv(OUT_DIR / "gse174302_uncertainty_summary.csv", index=False)

    # Select representative patient examples
    examples = []
    for grp, asc in [("TP", False), ("TN", True), ("FP", False), ("FN", True)]:
        sub_g = unc_df[unc_df["outcome_group"] == grp].sort_values("pred_prob", ascending=asc)
        if not sub_g.empty:
            row = sub_g.iloc[0]
            examples.append(
                {
                    "case_type": grp,
                    "sample_id": row["sample_id"],
                    "disease": row["disease"],
                    "pred_prob": float(row["pred_prob"]),
                    "entropy_bits": float(row["entropy_bits"]),
                    "top_gene_drivers": patient_contribs[
                        next(
                            sid for sid in patient_contribs
                            if redacted_ids[sid] == row["sample_id"]
                        )
                    ],
                }
            )

    # Also add highest-uncertainty (borderline) sample
    borderline = unc_df.sort_values("confidence_margin", ascending=True).iloc[0]
    examples.append(
        {
            "case_type": "Borderline_Highest_Uncertainty",
            "sample_id": borderline["sample_id"],
            "disease": borderline["disease"],
            "pred_prob": float(borderline["pred_prob"]),
            "entropy_bits": float(borderline["entropy_bits"]),
            "top_gene_drivers": patient_contribs[
                next(
                    sid for sid in patient_contribs
                    if redacted_ids[sid] == borderline["sample_id"]
                )
            ],
        }
    )

    neg_mask = unc_df["y_true"] == 0
    tn = int((unc_df.loc[neg_mask, "pred_label"] == 0).sum())
    n_healthy = int(neg_mask.sum())

    payload = {
        "model": "LogisticRegression (mRNA_only, intron_spanning)",
        "cohort_caveats": gse174302_cohort_caveats(tn, n_healthy),
        "calibration_summary": cal_summary,
        "outcome_counts": unc_df["outcome_group"].value_counts().to_dict(),
        "mean_entropy_correct": round(
            float(unc_df.loc[unc_df["y_true"] == unc_df["pred_label"], "entropy_bits"].mean()), 4
        ),
        "mean_entropy_incorrect": round(
            float(unc_df.loc[unc_df["y_true"] != unc_df["pred_label"], "entropy_bits"].mean()), 4
        )
        if (unc_df["y_true"] != unc_df["pred_label"]).any()
        else None,
        "patient_examples": examples,
        "all_patients": {
            redacted_ids[sid]: drivers
            for sid, drivers in patient_contribs.items()
        },
    }
    with open(OUT_DIR / "gse174302_patient_explanations.json", "w") as f:
        json.dump(payload, f, indent=2)

    save_visualizations(cal_summary, cal_curve, unc_df, examples, OUT_DIR)

    print("Calibration summary:", cal_summary)
    print("Outcome counts:", payload["outcome_counts"])
    print(
        f"Mean entropy (correct vs incorrect): "
        f"{payload['mean_entropy_correct']} vs {payload['mean_entropy_incorrect']}"
    )
    print(f"Saved patient explanations -> {OUT_DIR / 'gse174302_patient_explanations.json'}")


if __name__ == "__main__":
    main()