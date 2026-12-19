from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

MANIFEST_PATH = Path("data/interim/liquid_biopsy/gse174302_manifest.parquet")
UNC_PATH = Path("reports/liquid_biopsy/explainability/gse174302_uncertainty_summary.csv")
OUT_DIR = Path("reports/integration/final_validation")


def extract_center_tag(title: str) -> str:
    # e.g., CRC-2280766 -> Standard_Prefix, ESCA_KZ-10 -> KZ, HD-123 -> Standard_Prefix
    if "_" in title:
        after = title.split("_", 1)[1]
        if "-" in after and not after.split("-")[0].isdigit():
            return after.split("-")[0]
    return "Standard_Prefix"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_parquet(MANIFEST_PATH).reset_index(drop=True)
    unc = pd.read_csv(UNC_PATH)

    df = unc.merge(
        manifest[["title", "characteristics", "sample_prefix"]],
        left_on="sample_id",
        right_on="title",
        how="left",
    )
    df["age"] = pd.to_numeric(
        df["characteristics"].str.extract(r"age:\s*(\d+)", expand=False), errors="coerce"
    )
    df["gender"] = (
        df["characteristics"]
        .str.extract(r"gender:\s*([^|]+)", expand=False)
        .fillna("Unknown")
        .str.strip()
    )
    df["center_tag"] = df["sample_id"].astype(str).map(extract_center_tag)

    # Fixed-specificity thresholds from healthy controls
    healthy_probs = df.loc[df["y_true"] == 0, "pred_prob"].to_numpy()
    t90 = float(np.quantile(healthy_probs, 0.90))
    t95 = float(np.quantile(healthy_probs, 0.95))

    subgroup_rows = []
    for col in ["gender", "center_tag"]:
        for val, g in df.groupby(col):
            pos = g[g["y_true"] == 1]
            neg = g[g["y_true"] == 0]
            subgroup_rows.append(
                {
                    "subgroup_type": col,
                    "subgroup": val,
                    "n_total": len(g),
                    "n_crc": len(pos),
                    "n_healthy": len(neg),
                    "accuracy": float((g["y_true"] == g["pred_label"]).mean()),
                    "sens_at_90_spec": float((pos["pred_prob"] >= t90).mean()) if len(pos) else None,
                    "sens_at_95_spec": float((pos["pred_prob"] >= t95).mean()) if len(pos) else None,
                    "spec_at_05_thresh": float((neg["pred_prob"] < 0.5).mean()) if len(neg) else None,
                }
            )

    # Age-stratified CRC sensitivity (<60 vs >=60)
    crc_age = df[df["y_true"] == 1].dropna(subset=["age"]).copy()
    crc_age["age_group"] = np.where(crc_age["age"] >= 60, "Age >= 60", "Age < 60")
    for val, g in crc_age.groupby("age_group"):
        subgroup_rows.append(
            {
                "subgroup_type": "age_group_crc_only",
                "subgroup": val,
                "n_total": len(g),
                "n_crc": len(g),
                "n_healthy": 0,
                "accuracy": float((g["y_true"] == g["pred_label"]).mean()),
                "sens_at_90_spec": float((g["pred_prob"] >= t90).mean()),
                "sens_at_95_spec": float((g["pred_prob"] >= t95).mean()),
                "spec_at_05_thresh": None,
            }
        )

    sub_df = pd.DataFrame(subgroup_rows)
    sub_df.to_csv(OUT_DIR / "gse174302_subgroup_audit.csv", index=False)

    summary = {
        "threshold_90_spec": round(t90, 4),
        "threshold_95_spec": round(t95, 4),
        "crc_mean_age": round(float(df.loc[df["y_true"] == 1, "age"].mean()), 2),
        "healthy_mean_age": round(float(df.loc[df["y_true"] == 0, "age"].mean()), 2),
    }
    with open(OUT_DIR / "gse174302_audit_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("Audit Summary:", json.dumps(summary, indent=2))
    print("\nSubgroup Audit:")
    print(sub_df.to_string(index=False))


if __name__ == "__main__":
    main()