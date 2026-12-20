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
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

INTERIM_DIR = Path("data/interim/liquid_biopsy")
OUT_DIR = Path("reports/liquid_biopsy/cfdna_methylation")

N_SPLITS = 5
K_LOCI = 200
N_BOOT = 300
RANDOM_STATE = 42


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    p = k / n
    denom = 1.0 + (z**2) / n
    center = (p + (z**2) / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + (z**2) / (4.0 * n)) / n)) / denom
    return [round(float(max(0.0, center - half)), 4), round(float(min(1.0, center + half)), 4)]


def run_loci_cv(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    oof = np.zeros(len(y), dtype=float)
    for tr, va in skf.split(X, y):
        vt = VarianceThreshold(threshold=1e-4)
        X_tr = vt.fit_transform(X[tr])
        X_va = vt.transform(X[va])

        skb = SelectKBest(f_classif, k=min(K_LOCI, X_tr.shape[1]))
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
    return oof


def run_tabular_cv(X: np.ndarray, y: np.ndarray) -> float:
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    oof = np.zeros(len(y), dtype=float)
    for tr, va in skf.split(X, y):
        sc = StandardScaler()
        X_tr = sc.fit_transform(X[tr])
        X_va = sc.transform(X[va])
        clf = LogisticRegression(
            alpha=10.0, # type: ignore
            class_weight="balanced",
            max_iter=2000,
            random_state=RANDOM_STATE,
        )
        clf.fit(X_tr, y[tr])
        oof[va] = clf.predict_proba(X_va)[:, 1]
    return float(roc_auc_score(y, oof))


def evaluate_task(name: str, X: np.ndarray, y: np.ndarray) -> dict[str, object]:
    oof = run_loci_cv(X, y)
    auc = float(roc_auc_score(y, oof))
    rng = np.random.default_rng(RANDOM_STATE)
    boots = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(y), size=len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        boots.append(roc_auc_score(y[idx], oof[idx]))
    neg = y == 0
    pos = y == 1
    tn = int((oof[neg] < 0.5).sum())
    tp = int((oof[pos] >= 0.5).sum())
    return {
        "task": name,
        "n_pos": int(pos.sum()),
        "n_neg": int(neg.sum()),
        "roc_auc": round(auc, 4),
        "roc_auc_95_ci": [
            round(float(np.quantile(boots, 0.025)), 4),
            round(float(np.quantile(boots, 0.975)), 4),
        ],
        "sensitivity": round(tp / int(pos.sum()), 4),
        "specificity": round(tn / int(neg.sum()), 4),
        "specificity_tn_over_n": f"{tn}/{int(neg.sum())}",
        "specificity_wilson_95_ci": wilson_ci(tn, int(neg.sum())),
        "brier_score": round(float(brier_score_loss(y, oof)), 4),
    }


def save_visualizations(
    results: list[dict[str, object]],
    neg_controls: dict[str, float],
    out_dir: Path,
) -> None:
    sns.set_theme(style="whitegrid", context="notebook")

    # 1. ROC-AUC Comparison: Benchmarks vs Negative Controls
    rows = []
    for r in results:
        ci = r["roc_auc_95_ci"]
        rows.append(
            {
                "label": str(r["task"]),
                "roc_auc": float(r["roc_auc"]), # type: ignore
                "ci_lo": float(ci[0]), # type: ignore
                "ci_hi": float(ci[1]), # type: ignore
                "category": "5mC Benchmark",
                "has_ci": True,
            }
        )
    rows.append(
        {
            "label": "Negative Control: has_m_tag only",
            "roc_auc": float(neg_controls["negative_control_has_m_tag_auc"]),
            "ci_lo": float(neg_controls["negative_control_has_m_tag_auc"]),
            "ci_hi": float(neg_controls["negative_control_has_m_tag_auc"]),
            "category": "Negative Control",
            "has_ci": False,
        }
    )
    rows.append(
        {
            "label": "Negative Control: Technical summary",
            "roc_auc": float(neg_controls["negative_control_tech_summary_auc"]),
            "ci_lo": float(neg_controls["negative_control_tech_summary_auc"]),
            "ci_hi": float(neg_controls["negative_control_tech_summary_auc"]),
            "category": "Negative Control",
            "has_ci": False,
        }
    )

    auc_df = pd.DataFrame(rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    palette = {"5mC Benchmark": "#0072B2", "Negative Control": "#D55E00"}

    fig, ax1 = plt.subplots(figsize=(10, 4.8))
    sns.barplot(
        data=auc_df,
        y="label",
        x="roc_auc",
        hue="category",
        dodge=False,
        palette=palette,
        ax=ax1,
    )

    for i, r in auc_df.iterrows():
        if r["has_ci"]:
            err_lo = max(0.0, r["roc_auc"] - r["ci_lo"])
            err_hi = max(0.0, r["ci_hi"] - r["roc_auc"])
            ax1.errorbar(
                x=r["roc_auc"],
                y=i, # type: ignore
                xerr=[[err_lo], [err_hi]],
                fmt="none",
                ecolor="#1A1A1A",
                elinewidth=1.8,
                capsize=5,
            )
            text_x = min(r["ci_hi"] + 0.015, 1.03)
            label_txt = f"{r['roc_auc']:.4f}  [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]"
        else:
            text_x = min(r["roc_auc"] + 0.015, 1.03)
            label_txt = f"{r['roc_auc']:.4f}"

        ax1.text(
            text_x,
            i, # type: ignore
            label_txt,
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold",
            color="#222222",
        )

    ax1.axvline(0.5, color="gray", linestyle="--", linewidth=1.3, label="Random Chance (0.50)")
    ax1.set_xlim(0.0, 1.24)
    ax1.set_xlabel("Out-of-Fold ROC-AUC (5-Fold Stratified CV)")
    ax1.set_ylabel("")
    ax1.set_title(
        "GSE124600 5mC MCTA-Seq — Benchmarks vs. Negative Controls (ROC-AUC)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax1.legend(loc="lower right", fontsize=8.5, frameon=True)
    fig.tight_layout()
    auc_path = out_dir / "gse124600_5mc_roc_auc_vs_neg_controls.png"
    fig.savefig(auc_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 2. Specificity Wilson 95% CI Forest Plot
    spec_rows = []
    for r in results:
        ci = r["specificity_wilson_95_ci"]
        spec_rows.append(
            {
                "task": str(r["task"]),
                "specificity": float(r["specificity"]), # type: ignore
                "lo": float(ci[0]), # type: ignore
                "hi": float(ci[1]), # type: ignore
                "tn_over_n": str(r["specificity_tn_over_n"]), # type: ignore
            }
        )
    spec_df = pd.DataFrame(spec_rows)

    fig, ax2 = plt.subplots(figsize=(9, 4.0))
    y_pos = np.arange(len(spec_df))
    for i, r in spec_df.iterrows():
        ax2.errorbar(
            x=[r["specificity"]],
            y=[i], # type: ignore
            xerr=[[r["specificity"] - r["lo"]], [r["hi"] - r["specificity"]]],
            fmt="o",
            color="#009E73",
            ecolor="#009E73",
            elinewidth=2.5,
            capsize=8,
            markersize=9,
        )
        ax2.text(
            r["specificity"],
            i + 0.16, # type: ignore
            f"{r['specificity']:.1%}  ({r['tn_over_n']} TN)  [{r['lo']:.3f}, {r['hi']:.3f}]",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#222222",
        )

    ax2.axvline(0.95, linestyle="--", color="#0072B2", lw=1.2, label="95% Target")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(spec_df["task"], fontsize=9.5, fontweight="bold")
    ax2.set_xlim(max(0.0, float(spec_df["lo"].min()) - 0.12), 1.04)
    ax2.set_ylim(-0.5, len(spec_df) - 0.3)
    ax2.set_xlabel("Specificity (Wilson 95% CI)")
    ax2.set_title(
        "GSE124600 5mC MCTA-Seq — Specificity with Wilson 95% Confidence Intervals",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax2.legend(loc="lower left", fontsize=8.5, frameon=True)
    fig.tight_layout()
    spec_path = out_dir / "gse124600_5mc_specificity_wilson_ci.png"
    fig.savefig(spec_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(
        "\nSaved visualizations to:\n"
        f"  - {auc_path}\n"
        f"  - {spec_path}"
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_parquet(INTERIM_DIR / "gse124600_manifest.parquet")
    X_df = pd.read_parquet(INTERIM_DIR / "gse124600_log1p_umepm.parquet")
    X_all = X_df.loc[manifest.index].to_numpy(dtype=np.float32)
    del X_df
    gc.collect()

    y_all = manifest["label"].to_numpy(dtype=int)

    tech_all = np.column_stack(
        [(X_all > 0).sum(axis=1), (X_all == 0).mean(axis=1), X_all.mean(axis=1), X_all.std(axis=1)]
    )

    early_mask = manifest["stage"].isin(["Normal", "Stage_I", "Stage_II"]).to_numpy()
    results = [
        evaluate_task("CRC_vs_Normal (5mC MCTA-Seq)", X_all, y_all),
        evaluate_task("Early_Stage_I_II_vs_Normal (5mC MCTA-Seq)", X_all[early_mask], y_all[early_mask]),
    ]
    neg_controls = {
        "negative_control_has_m_tag_auc": round(
            run_tabular_cv(manifest[["has_m_tag"]].to_numpy(dtype=float), y_all), 4
        ),
        "negative_control_tech_summary_auc": round(run_tabular_cv(tech_all, y_all), 4),
    }

    pd.DataFrame(results).to_csv(OUT_DIR / "gse124600_5mc_benchmark.csv", index=False)
    with open(OUT_DIR / "gse124600_5mc_summary.json", "w") as f:
        json.dump({"benchmarks": results, "negative_controls": neg_controls}, f, indent=2)

    save_visualizations(results, neg_controls, OUT_DIR)

    print(pd.DataFrame(results).to_string(index=False))
    print("\nNegative controls:", json.dumps(neg_controls, indent=2))


if __name__ == "__main__":
    main()