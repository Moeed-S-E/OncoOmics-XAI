from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

LOCI_PATH = Path("data/interim/liquid_biopsy/gse124600_loci.parquet")
OUT_DIR = Path("reports/liquid_biopsy/cfdna_methylation")


def summarize_mcta_loci(loci_path: Path = LOCI_PATH) -> dict[str, object]:
    loci = pd.read_parquet(loci_path)
    summary = {
        "n_unique_loci": int(len(loci)),
        "chromosomes": int(loci["#chr"].nunique()),
        "with_cgi_overlap": int((pd.to_numeric(loci["CGI_num"], errors="coerce").fillna(0) > 0).sum()),
        "median_cg_count": float(pd.to_numeric(loci["cg_num"], errors="coerce").median()),
        "top_chromosomes": loci["#chr"].value_counts().head(5).to_dict(),
    }
    return summary


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = summarize_mcta_loci()
    with open(OUT_DIR / "gse124600_loci_provenance.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()