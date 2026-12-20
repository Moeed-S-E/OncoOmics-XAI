from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

EVIDENCE_PATH = Path("reports/integration/biomarker_evidence/cross_compartment_biomarker_evidence.csv")
OUT_DIR = Path("reports/integration/biomarker_evidence")

WEIGHT_SCHEMES: dict[str, tuple[float, float, float]] = {
    "baseline_40_40_20": (40.0, 40.0, 20.0),
    "tissue_heavy_60_25_15": (60.0, 25.0, 15.0),
    "plasma_heavy_25_60_15": (25.0, 60.0, 15.0),
    "equal_33_33_33": (33.3333, 33.3333, 33.3334),
    "no_bonus_50_50_0": (50.0, 50.0, 0.0),
}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(EVIDENCE_PATH)
    t_norm = df["tissue_score"].fillna(0.0) / 40.0
    p_norm = df["plasma_score"].fillna(0.0) / 40.0
    i_norm = df["integration_bonus"].fillna(0.0) / 20.0

    base_scores = df["total_evidence_score"]
    base_top20 = set(df.sort_values("total_evidence_score", ascending=False).head(20)["gene_symbol"])
    base_top50 = set(df.sort_values("total_evidence_score", ascending=False).head(50)["gene_symbol"])

    rows = []
    score_cols = pd.DataFrame({"gene_symbol": df["gene_symbol"], "baseline_score": base_scores})

    for name, (wt, wp, wi) in WEIGHT_SCHEMES.items():
        alt = (wt * t_norm + wp * p_norm + wi * i_norm).round(2)
        score_cols[name] = alt
        rho, _ = spearmanr(base_scores, alt)
        tau, _ = kendalltau(base_scores, alt)

        alt_df = pd.DataFrame({"gene_symbol": df["gene_symbol"], "alt": alt}).sort_values("alt", ascending=False)
        top20 = set(alt_df.head(20)["gene_symbol"])
        top50 = set(alt_df.head(50)["gene_symbol"])

        rows.append(
            {
                "scheme": name,
                "weights_tissue_plasma_integ": f"{wt:.0f}/{wp:.0f}/{wi:.0f}",
                "spearman_rho": round(float(rho), 4), # type: ignore
                "kendall_tau": round(float(tau), 4), # type: ignore
                "top20_jaccard": round(len(base_top20 & top20) / len(base_top20 | top20), 4),
                "top50_jaccard": round(len(base_top50 & top50) / len(base_top50 | top50), 4),
                "top5_genes": ", ".join(alt_df.head(5)["gene_symbol"].tolist()),
            }
        )

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT_DIR / "evidence_weight_sensitivity.csv", index=False)
    score_cols.to_csv(OUT_DIR / "evidence_weight_sensitivity_scores.csv", index=False)
    with open(OUT_DIR / "evidence_weight_sensitivity.json", "w") as f:
        json.dump(rows, f, indent=2)

    print(res_df.to_string(index=False))


if __name__ == "__main__":
    main()