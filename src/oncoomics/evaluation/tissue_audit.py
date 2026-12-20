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
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from oncoomics.evaluation.calibration import compute_calibration_summary
from oncoomics.evaluation.permutation_tests import permute_labels_patient_aware
from oncoomics.pipelines.tissue.splits import build_patient_groups

INTERIM_TISSUE = Path("data/interim/tissue")
OUT_DIR = Path("reports/tissue")

N_SPLITS = 5
K_RNA = 200
N_BOOT = 1000
N_PERM = 200
RANDOM_STATE = 42


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    if n <= 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    denom = 1.0 + (z**2) / n
    center = (p + (z**2) / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + (z**2) / (4.0 * n)) / n)) / denom
    return float(p), float(max(0.0, center - half)), float(min(1.0, center + half))


def run_fold_isolated_rna_cv(
    X: np.ndarray, y: np.ndarray, groups: np.ndarray
) -> np.ndarray:
    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    oof_probs = np.zeros(len(y), dtype=float)
    for tr_idx, va_idx in sgkf.split(X, y, groups):
        vt = VarianceThreshold(threshold=1e-4)
        X_tr = vt.fit_transform(X[tr_idx])
        X_va = vt.transform(X[va_idx])

        skb = SelectKBest(f_classif, k=min(K_RNA, X_tr.shape[1]))
        X_tr = skb.fit_transform(X_tr, y[tr_idx])
        X_va = skb.transform(X_va)

        sc = StandardScaler()
        X_tr = sc.fit_transform(X_tr)
        X_va = sc.transform(X_va)

        clf = LogisticRegression(
            alpha=10.0,  # = 1/C; same fit as the former C=0.1 (sklearn>=1.10) # type: ignore
            class_weight="balanced",
            max_iter=2000,
            random_state=RANDOM_STATE,
        )
        clf.fit(X_tr, y[tr_idx])
        oof_probs[va_idx] = clf.predict_proba(X_va)[:, 1]
    return oof_probs


def save_visualizations(
    perm_aucs: list[float],
    obs_auc: float,
    perm_p: float,
    spec_df: pd.DataFrame,
    out_dir: Path,
) -> None:
    sns.set_theme(style="whitegrid", context="notebook")

    # 1. Permutation Null AUC Distribution
    plt.figure(figsize=(9, 5))
    ax1 = sns.histplot(perm_aucs, bins=25, kde=True, color="#4C72B0", alpha=0.65)
    ax1.axvline(
        obs_auc,
        color="#D55E00",
        linestyle="--",
        linewidth=2.2,
        label=f"Observed OOF AUC = {obs_auc:.4f}\nPermutation p = {perm_p:.4g}",
    )
    ax1.axvline(
        0.5,
        color="gray",
        linestyle=":",
        linewidth=1.2,
        label="Random Chance (0.50)",
    )
    ax1.set_title(
        f"TCGA-COAD Patient-Aware Permutation Test (n={len(perm_aucs)} permutations)",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax1.set_xlabel("ROC-AUC")
    ax1.set_ylabel("Frequency")
    ax1.set_xlim(min(min(perm_aucs), 0.35) - 0.02, max(max(perm_aucs), obs_auc) + 0.04)
    ax1.legend(loc="upper left", fontsize=9, frameon=True)
    plt.tight_layout()
    perm_path = out_dir / "phase1_permutation_null_auc.png"
    plt.savefig(perm_path, dpi=300, bbox_inches="tight")
    plt.close()

    # 2. Specificity Wilson 95% CI
    row = spec_df.iloc[0]
    spec = float(row["specificity"])
    lo = float(row["wilson_95_ci_low"])
    hi = float(row["wilson_95_ci_high"])

    fig, ax2 = plt.subplots(figsize=(8, 3.6))
    ax2.errorbar(
        x=[spec],
        y=[0],
        xerr=[[spec - lo], [hi - spec]],
        fmt="o",
        color="#0072B2",
        ecolor="#0072B2",
        elinewidth=2.5,
        capsize=8,
        markersize=10,
        label=f"Specificity = {spec:.1%} (95% CI: {lo:.1%}–{hi:.1%})",
    )
    ax2.axvline(0.95, linestyle="--", color="#009E73", lw=1.2, label="95% Target")
    ax2.text(
        spec,
        0.16,
        f"{int(row['tn'])}/{int(row['n_normal'])} TN\n[{lo:.3f}, {hi:.3f}]",
        ha="center",
        va="bottom",
        fontsize=9,
        fontweight="bold",
    )
    ax2.set_yticks([0])
    ax2.set_yticklabels([row["cohort"]], fontsize=10, fontweight="bold")
    ax2.set_xlim(max(0.0, lo - 0.15), 1.03)
    ax2.set_ylim(-0.5, 0.6)
    ax2.set_xlabel("Specificity (Wilson 95% CI)")
    ax2.set_title(
        "TCGA-COAD Internal OOF Specificity — Wilson 95% Confidence Interval",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax2.legend(loc="lower left", fontsize=8.5, frameon=True)
    fig.tight_layout()
    spec_path = out_dir / "phase1_specificity_wilson_ci.png"
    fig.savefig(spec_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(
        "\nSaved visualizations to:\n"
        f"  - {perm_path}\n"
        f"  - {spec_path}"
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_parquet(INTERIM_TISSUE / "sample_manifest.parquet")
    rna = pd.read_parquet(INTERIM_TISSUE / "rna_expression.parquet")

    # Align manifest['sampleID'] with rna.index (samples x genes)
    manifest = manifest.set_index("sampleID")
    manifest.index = manifest.index.astype(str)
    rna.index = rna.index.astype(str)

    common_ids = [sid for sid in manifest.index if sid in rna.index]
    if not common_ids:
        raise ValueError(
            "No overlapping sample IDs between manifest['sampleID'] and rna.index."
        )

    m = manifest.loc[common_ids].copy()
    X = rna.loc[common_ids].to_numpy(dtype=np.float32)
    del rna
    gc.collect()

    label_col = "label"
    group_col = "bcr_patient_barcode"
    y = m[label_col].to_numpy(dtype=int)
    # 3 samples have no bcr_patient_barcode; build_patient_groups falls back to the sampleID prefix.
    m["patient_group"] = build_patient_groups(m.reset_index())
    groups = m["patient_group"].astype(str).to_numpy()

    # 1. Paired donor & fold-isolation audit
    donor_classes = m.groupby("patient_group")[label_col].nunique()
    paired_donors = donor_classes[donor_classes > 1].index.tolist()

    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    fold_leaks = 0
    for tr_idx, va_idx in sgkf.split(X, y, groups):
        if set(groups[tr_idx]) & set(groups[va_idx]):
            fold_leaks += 1

    # 2. OOF predictions, bootstrap CI, calibration & specificity Wilson CI
    oof_probs = run_fold_isolated_rna_cv(X, y, groups)
    obs_auc = float(roc_auc_score(y, oof_probs))
    cal_summary, _ = compute_calibration_summary(y, oof_probs)

    rng = np.random.default_rng(RANDOM_STATE)
    boot_aucs = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(y), size=len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        boot_aucs.append(roc_auc_score(y[idx], oof_probs[idx]))
    auc_ci = [float(np.quantile(boot_aucs, 0.025)), float(np.quantile(boot_aucs, 0.975))]

    neg_mask = y == 0
    n_normal = int(neg_mask.sum())
    tn = int((oof_probs[neg_mask] < 0.5).sum())
    spec, spec_lo, spec_hi = wilson_ci(tn, n_normal)

    # 3. Patient-aware permutation test (N_PERM = 200)
    unique_donors = np.unique(groups)
    perm_aucs = []
    for _ in range(N_PERM):
        # Keeps class counts and tumor/normal pairing within paired donors.
        y_perm = permute_labels_patient_aware(y, groups, rng)
        if len(np.unique(y_perm)) < 2:
            continue
        p_probs = run_fold_isolated_rna_cv(X, y_perm, groups)
        perm_aucs.append(float(roc_auc_score(y_perm, p_probs)))

    perm_p = float((1 + sum(a >= obs_auc for a in perm_aucs)) / (1 + len(perm_aucs)))

    spec_df = pd.DataFrame(
        [
            {
                "cohort": "TCGA-COAD (Internal OOF RNA)",
                "tn": tn,
                "n_normal": n_normal,
                "specificity": round(spec, 4),
                "wilson_95_ci_low": round(spec_lo, 4),
                "wilson_95_ci_high": round(spec_hi, 4),
            }
        ]
    )
    spec_df.to_csv(OUT_DIR / "phase1_specificity_cis.csv", index=False)

    summary = {
        "group_column_used": f"{group_col} (sampleID prefix fallback)",
        "n_samples": len(y),
        "n_tumor": int((y == 1).sum()),
        "n_normal": n_normal,
        "n_unique_donors": len(unique_donors),
        "n_paired_donors": len(paired_donors),
        "fold_donor_overlap_count": fold_leaks,
        "oof_roc_auc": round(obs_auc, 4),
        "oof_roc_auc_95_ci": [round(x, 4) for x in auc_ci],
        "specificity_tn_over_n": f"{tn}/{n_normal}",
        "specificity_wilson_95_ci": [round(spec_lo, 4), round(spec_hi, 4)],
        "calibration": cal_summary,
        "n_permutations": len(perm_aucs),
        "perm_max_null_auc": round(float(max(perm_aucs)), 4),
        "perm_p_value": round(perm_p, 5),
    }
    with open(OUT_DIR / "phase1_audit_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    save_visualizations(perm_aucs, obs_auc, perm_p, spec_df, OUT_DIR)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()