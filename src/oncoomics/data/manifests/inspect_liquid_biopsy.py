from __future__ import annotations

import gzip
from pathlib import Path

import GEOparse
import pandas as pd

RAW_LB_DIR = Path("data/raw/liquid_biopsy")
MANIFEST_OUT = Path("data/manifests/dataset_manifest.csv")
REPORT_OUT = Path("reports/liquid_biopsy/dataset_feasibility/feasibility_summary.csv")

COHORTS = {
    "gse124600": ("GSE124600", "5mC_methylation", "MCTA-Seq"),
    "gse174302": ("GSE174302", "cfRNA", "cfRNA-seq"),
    "gse186607": ("GSE186607", "multiomics_superseries", "Multi-assay"),
    "gse263030": ("GSE263030", "5hmC", "5hmC-Seal"),
    "gse83353": ("GSE83353", "cfRNA", "HuGene-1.0-ST"),
}

def inspect_matrix_header(path: Path) -> tuple[int, list[str]]:
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        header = f.readline().rstrip("\r\n").split("\t")
        n_rows = sum(1 for _ in f)
    return n_rows, header

def main() -> None:
    MANIFEST_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    summary_rows = []

    for folder, (acc, modality, assay) in COHORTS.items():
        cdir = RAW_LB_DIR / folder
        soft_files = list(cdir.glob("*_family.soft.gz"))
        extra_files = [p.name for p in sorted(cdir.iterdir()) if not p.name.endswith("_family.soft.gz")]

        if not soft_files:
            print(f"[SKIP] No *_family.soft.gz in {cdir}")
            continue

        print(f"\n=== {acc} ({folder}) ===")
        gse = GEOparse.get_GEO(filepath=str(soft_files[0]), silent=True)
        print(f"GSM samples in SOFT: {len(gse.gsms)} | Subseries/SuperSeries: {len(gse.gpls)} GPLs") # type: ignore
        print(f"Additional files: {extra_files}")

        for gsm_id, gsm in gse.gsms.items(): # type: ignore
            meta = gsm.metadata
            chars = " | ".join(meta.get("characteristics_ch1", []))
            source = " | ".join(meta.get("source_name_ch1", []))
            title = " | ".join(meta.get("title", []))
            manifest_rows.append(
                {
                    "sample_id": gsm_id,
                    "dataset_id": acc,
                    "specimen": "plasma",
                    "modality": modality,
                    "assay": assay,
                    "title": title,
                    "source": source,
                    "characteristics": chars,
                    "has_processed_matrix": len(extra_files) > 0,
                }
            )

        # Peek at processed .txt.gz matrices if present
        matrix_info = []
        for fname in extra_files:
            if fname.endswith(".txt.gz"):
                n_rows, cols = inspect_matrix_header(cdir / fname)
                matrix_info.append(f"{fname}: {n_rows} rows x {len(cols)} cols (first 5 cols: {cols[:5]})")
                print(f"  Matrix -> {matrix_info[-1]}")

        summary_rows.append(
            {
                "dataset_id": acc,
                "modality": modality,
                "n_gsm_records": len(gse.gsms), # type: ignore
                "extra_files": "; ".join(extra_files),
                "matrix_shapes": "; ".join(matrix_info),
            }
        )

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv(MANIFEST_OUT, index=False)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(REPORT_OUT, index=False)

    print(f"\nSaved {len(manifest_df)} sample records -> {MANIFEST_OUT}")
    print(f"Saved feasibility summary -> {REPORT_OUT}")

if __name__ == "__main__":
    main()
