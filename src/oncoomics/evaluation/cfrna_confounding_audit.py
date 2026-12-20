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
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

INTERIM_LB = Path("data/interim/liquid_biopsy")
OUT_DIR = Path("reports/liquid_biopsy/confounding_audit")

N_SPLITS = 5
K_FEATURES = 200
RANDOM_STATE = 42


def extract_center_tag(title: str) -> str:
    if "_" in title:
        after = title.split("_", 1)[1]
        if "-" in after and not after.split("-")[0].isdigit():
            return after.split("-")[0]
    return "No_Center_Tag"


def eval_tabular_cv(X: np.ndarray, y: np.ndarray, n_splits: int = N_SPLITS) -> float:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    oof = np.zeros(len(y), dtype=float)
    for tr, va in skf.split(X, y):
        imp = SimpleImputer(strategy="median")
        X_tr = imp.fit_transform(X[tr])
        X_va = imp.transform(X[va])
        sc = StandardScaler()
        X_tr = sc.fit_transform(X_tr)
        X_va = sc.transform(X_va)
        clf = LogisticRegression(
            alpha=10.0, # type: ignore
            class_weight="balanced",
            max_iter=2000,
            random_state=RANDOM_STATE,
        )
        clf.fit(X_tr, y[tr])
        oof[va] = clf.predict_proba(X_va)[:, 1]
    return float(roc_auc_score(y, oof))


def eval_cfrna_cv(X: np.ndarray, y: np.ndarray, n_splits: int = N_SPLITS) -> float:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    oof = np.zeros(len(y), dtype=float)
    for tr, va in skf.split(X, y):
        vt = VarianceThreshold(threshold=1e-4)
        X_tr = vt.fit_transform(X[tr])
        X_va = vt.transform(X[va])
        skb = SelectKBest(f_classif, k=min(K_FEATURES, X_tr.shape[1]))
        X_tr = skb.fit_transform(X_tr, y[tr])
        X_va = skb.transform(X_va)
        sc = StandardScaler()
        X_tr = sc.fit_transform(X_tr)
        X_va = sc.transform(X_va)
        clf = LogisticRegression(
            alpha=10.0, # type: ignore
            class_weight="balanced",
            max_iter=2000,
            random_state=RANDOM_STATE,
        )
        clf.fit(X_tr, y[tr])
        oof[va] = clf.predict_proba(X_va)[:, 1]
    return float(roc_auc_score(y, oof))


def _categorize_experiment(name: str) -> str:
    if name.startswith("Negative_Control"):
        return "Negative Control"
    if name.startswith("Healthy_Only_Center_Effect"):
        return "Healthy-Only Center Effect"
    if name.startswith("Centre_Split"):
        return "Centre Split"
    if name.startswith("Within_Centre_Check"):
        return "Within-Centre Check"
    return "Baseline"


def save_visualizations(res_df: pd.DataFrame, out_dir: Path) -> None:
    plot_df = res_df.dropna(subset=["roc_auc"]).copy()
    plot_df["category"] = plot_df["experiment"].map(_categorize_experiment)
    plot_df = plot_df.sort_values("roc_auc", ascending=False).reset_index(drop=True)

    palette = {
        "Baseline": "#0072B2",
        "Negative Control": "#D55E00",
        "Healthy-Only Center Effect": "#CC79A7",
        "Centre Split": "#E69F00",
        "Within-Centre Check": "#009E73",
    }

    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(11, 6.2))
    sns.barplot(
        data=plot_df,
        y="experiment",
        x="roc_auc",
        hue="category",
        dodge=False,
        palette=palette,
        ax=ax,
    )

    ax.axvline(
        0.5,
        color="gray",
        linestyle="--",
        linewidth=1.3,
        label="Random Chance (0.50)",
    )

    for i, row in plot_df.iterrows():
        ax.text(
            min(float(row["roc_auc"]) + 0.012, 1.02),
            i, # type: ignore
            f"{row['roc_auc']:.4f}  (n={int(row['n'])})",
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold",
            color="#222222",
        )

    ax.set_xlim(0.0, 1.18)
    ax.set_xlabel("Out-of-Fold ROC-AUC (5-Fold Stratified CV)")
    ax.set_ylabel("")
    ax.set_title(
        "GSE174302 Plasma cfRNA — Confounding & Center-Effect Audit (ROC-AUC Comparison)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.legend(
        title="Audit Category",
        loc="lower right",
        fontsize=8.5,
        title_fontsize=9,
        frameon=True,
    )
    fig.tight_layout()
    plot_path = out_dir / "gse174302_confounding_audit_roc_auc.png"
    fig.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"\nSaved visualization to:\n  - {plot_path}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_parquet(INTERIM_LB / "gse174302_manifest.parquet")
    X_df = pd.read_parquet(INTERIM_LB / "gse174302_intron_spanning_log1p_cpm.parquet")
    fmeta = pd.read_parquet(INTERIM_LB / "gse174302_intron_spanning_features.parquet")
    mrna_cols = fmeta.index[fmeta["biotype"] == "mRNA"]

    manifest = manifest.copy()
    manifest["age"] = pd.to_numeric(
        manifest["characteristics"].str.extract(r"age:\s*(\d+)", expand=False), errors="coerce"
    )
    manifest["is_male"] = (
        manifest["characteristics"]
        .str.extract(r"gender:\s*([^|]+)", expand=False)
        .fillna("")
        .str.strip()
        .str.lower()
        .eq("male")
        .astype(float)
    )
    manifest["center_tag"] = manifest.index.astype(str).map(extract_center_tag)
    manifest["has_center_tag"] = (manifest["center_tag"] != "No_Center_Tag").astype(float)

    # 1. CRC vs Healthy negative controls
    sub = manifest[manifest["disease"].isin(["Colorectal Cancer patient", "Healthy donor"])].copy()
    y_crc = (sub["disease"] == "Colorectal Cancer patient").to_numpy(dtype=int)

    auc_age_sex = eval_tabular_cv(sub[["age", "is_male"]].to_numpy(dtype=float), y_crc)
    auc_prefix = eval_tabular_cv(sub[["has_center_tag"]].to_numpy(dtype=float), y_crc)

    X_sub = X_df.loc[sub.index, mrna_cols].to_numpy(dtype=np.float32)
    tech_feats = np.column_stack(
        [
            (X_sub > 0).sum(axis=1),
            (X_sub == 0).mean(axis=1),
            X_sub.mean(axis=1),
            X_sub.std(axis=1),
        ]
    )
    auc_tech = eval_tabular_cv(tech_feats, y_crc)
    auc_mrna = eval_cfrna_cv(X_sub, y_crc)

    # 2. Healthy-only inter-centre test: NC_ChQ vs NC_PKU
    h_sub = sub[sub["center_tag"].isin(["ChQ", "PKU"])].copy()
    y_center = (h_sub["center_tag"] == "PKU").to_numpy(dtype=int)
    X_h = X_df.loc[h_sub.index, mrna_cols].to_numpy(dtype=np.float32)
    auc_healthy_center = eval_cfrna_cv(X_h, y_center)
    tech_h = np.column_stack(
        [(X_h > 0).sum(axis=1), (X_h == 0).mean(axis=1), X_h.mean(axis=1), X_h.std(axis=1)]
    )
    auc_healthy_tech = eval_tabular_cv(tech_h, y_center)

    # 3. CRC vs single healthy centre
    crc_chq = sub[sub["disease"].eq("Colorectal Cancer patient") | sub["center_tag"].eq("ChQ")]
    auc_crc_vs_chq = eval_cfrna_cv(
        X_df.loc[crc_chq.index, mrna_cols].to_numpy(dtype=np.float32),
        (crc_chq["disease"] == "Colorectal Cancer patient").to_numpy(dtype=int),
    )

    crc_pku = sub[sub["disease"].eq("Colorectal Cancer patient") | sub["center_tag"].eq("PKU")]
    auc_crc_vs_pku = eval_cfrna_cv(
        X_df.loc[crc_pku.index, mrna_cols].to_numpy(dtype=np.float32),
        (crc_pku["disease"] == "Colorectal Cancer patient").to_numpy(dtype=int),
    )

    # 4. Within-centre positive control: HCC_ChQ vs NC_ChQ
    chq_all = manifest[
        (manifest["center_tag"] == "ChQ")
        & manifest["disease"].isin(["Liver Cancer patient", "Healthy donor"])
    ]
    auc_hcc_vs_nc_chq = None
    if len(chq_all) >= 10 and chq_all["disease"].nunique() == 2:
        auc_hcc_vs_nc_chq = round(
            eval_cfrna_cv(
                X_df.loc[chq_all.index, mrna_cols].to_numpy(dtype=np.float32),
                (chq_all["disease"] == "Liver Cancer patient").to_numpy(dtype=int),
            ),
            4,
        )

    del X_df, X_sub, X_h
    gc.collect()

    results = [
        {"experiment": "CRC_vs_Healthy (mRNA_only baseline)", "n": len(sub), "roc_auc": round(auc_mrna, 4)},
        {"experiment": "Negative_Control: Prefix / has_center_tag only", "n": len(sub), "roc_auc": round(auc_prefix, 4)},
        {"experiment": "Negative_Control: Age + Gender only", "n": len(sub), "roc_auc": round(auc_age_sex, 4)},
        {"experiment": "Negative_Control: Technical summary (depth/sparsity)", "n": len(sub), "roc_auc": round(auc_tech, 4)},
        {"experiment": "Healthy_Only_Center_Effect: NC_ChQ vs NC_PKU (mRNA)", "n": len(h_sub), "roc_auc": round(auc_healthy_center, 4)},
        {"experiment": "Healthy_Only_Center_Effect: NC_ChQ vs NC_PKU (Tech)", "n": len(h_sub), "roc_auc": round(auc_healthy_tech, 4)},
        {"experiment": "Centre_Split: CRC vs NC_ChQ only", "n": len(crc_chq), "roc_auc": round(auc_crc_vs_chq, 4)},
        {"experiment": "Centre_Split: CRC vs NC_PKU only", "n": len(crc_pku), "roc_auc": round(auc_crc_vs_pku, 4)},
        {"experiment": "Within_Centre_Check: HCC_ChQ vs NC_ChQ (mRNA)", "n": len(chq_all), "roc_auc": auc_hcc_vs_nc_chq},
    ]

    res_df = pd.DataFrame(results)
    res_df.to_csv(OUT_DIR / "gse174302_confounding_audit.csv", index=False)
    with open(OUT_DIR / "gse174302_confounding_summary.json", "w") as f:
        json.dump(results, f, indent=2)

    save_visualizations(res_df, OUT_DIR)

    print(res_df.to_string(index=False))


if __name__ == "__main__":
    main()