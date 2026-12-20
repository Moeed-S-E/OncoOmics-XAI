"""Phase 01 audit of the five external GEO cohorts: profile, confounds, overlap.

Low-memory by design. Series-matrix and SOFT files are streamed line by line
and only a fixed random subset of 450K probes is retained for the
cross-cohort duplicate check. Only the probe columns of the TCGA methylation
parquet are read. Writes ``reports/tissue/audit/external_cohort_profile.json``.

Overlap method: identical biological specimens deposited under two accessions
would have near-identical beta vectors. For every cross-cohort sample pair the
mean absolute beta difference over shared probes is computed and compared with
the same statistic for distinct samples inside one cohort. This detects
re-deposited data; it cannot prove independence of participants.
"""

from __future__ import annotations

import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

N_PROBES = 5000
SEED = 42
MAD_DUPLICATE_THRESHOLD = 0.005


def mean_abs_diff_matrix(A: np.ndarray, B: np.ndarray, min_shared: int = 500) -> np.ndarray:
    """Pairwise mean |a-b| over probes observed in both samples. A: (n,p), B: (m,p)."""
    out = np.full((A.shape[0], B.shape[0]), np.nan)
    for i in range(A.shape[0]):
        d = np.abs(B - A[i])
        ok = ~np.isnan(d)
        n_ok = ok.sum(axis=1)
        s = np.where(ok, d, 0.0).sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            m = s / n_ok
        m[n_ok < min_shared] = np.nan
        out[i] = m
    return out


def cross_cohort_overlap(cohorts: dict[str, np.ndarray], threshold: float = MAD_DUPLICATE_THRESHOLD) -> dict:
    """Report near-identical sample pairs between and within cohorts."""
    names = list(cohorts)
    result: dict = {"threshold_mean_abs_beta_diff": threshold, "pairs": {}, "within_cohort_min_mad": {}}
    for a in names:
        M = mean_abs_diff_matrix(cohorts[a], cohorts[a])
        np.fill_diagonal(M, np.nan)
        result["within_cohort_min_mad"][a] = float(np.nanmin(M)) if np.isfinite(M).any() else None
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            M = mean_abs_diff_matrix(cohorts[a], cohorts[b])
            result["pairs"][f"{a}__{b}"] = {
                "n_pairs_compared": int(np.isfinite(M).sum()),
                "min_mean_abs_diff": float(np.nanmin(M)),
                "n_pairs_below_threshold": int((M < threshold).sum()),
            }
    return result


def _stream_matrix(path: Path, keep_probes: set[str]) -> tuple[list[str], dict[str, list[str]], pd.DataFrame]:
    """Stream a GEO series matrix: sample ids, header metadata lines, kept-probe betas."""
    meta: dict[str, list[list[str]]] = defaultdict(list)
    ids: list[str] = []
    rows: dict[str, list[float]] = {}
    in_table = False
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not in_table:
                if line.startswith("!series_matrix_table_begin"):
                    if not keep_probes:  # metadata-only request
                        break
                    in_table = True
                    header = next(fh).rstrip("\n").split("\t")
                    ids = [x.strip('"') for x in header[1:]]
                    continue
                p = line.rstrip("\n").split("\t")
                meta[p[0]].append([x.strip('"') for x in p[1:]])
                continue
            if line.startswith("!series_matrix_table_end"):
                break
            probe, _, rest = line.partition("\t")
            probe = probe.strip('"')
            if probe in keep_probes:
                rows[probe] = [float(v) if v not in ("", "NA", "null", '"NA"') else np.nan for v in rest.rstrip("\n").split("\t")]
    if not ids:
        ids = [x.strip('"') for x in meta["!Sample_geo_accession"][0]]
    df = pd.DataFrame(rows, index=ids if rows else None, dtype=np.float32)
    return ids, meta, df


def _stream_soft(path: Path, keep_probes: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stream a GEO SOFT family file; return (sample x probe betas, metadata)."""
    meta_rows: list[dict] = []
    vals: dict[str, dict[str, float]] = {}
    gsm = None
    in_platform = False
    in_table = False
    cur: dict = {}
    id_col = val_col = None
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("^PLATFORM"):
                in_platform, in_table = True, False
                continue
            if line.startswith("^SAMPLE"):
                if gsm is not None:
                    meta_rows.append(cur)
                gsm = line.split("=", 1)[1].strip()
                cur = {"gsm": gsm, "title": "", "source": "", "characteristics": []}
                vals[gsm] = {}
                in_platform, in_table, id_col, val_col = False, False, None, None
                continue
            if in_platform or gsm is None:
                continue
            if not in_table:
                if line.startswith("!Sample_title"):
                    cur["title"] = line.split("=", 1)[1].strip()
                elif line.startswith("!Sample_source_name_ch1"):
                    cur["source"] = line.split("=", 1)[1].strip()
                elif line.startswith("!Sample_characteristics_ch1"):
                    cur["characteristics"].append(line.split("=", 1)[1].strip())
                elif line.startswith("!sample_table_begin"):
                    in_table = True
                continue
            if line.startswith("!sample_table_end"):
                in_table = False
                continue
            parts = line.rstrip("\n").split("\t")
            if id_col is None:
                id_col, val_col = parts.index("ID_REF"), parts.index("VALUE")
                continue
            pid = parts[id_col].strip()
            if pid in keep_probes and len(parts) > val_col and parts[val_col] not in ("", "NA", "null"):
                try:
                    vals[gsm][pid] = float(parts[val_col])
                except ValueError:
                    pass
    if gsm is not None:
        meta_rows.append(cur)
    betas = pd.DataFrame.from_dict(vals, orient="index").astype(np.float32)
    return betas, pd.DataFrame(meta_rows)


def _counter(values) -> dict[str, int]:
    return {str(k): int(v) for k, v in Counter(values).most_common()}


def _char_table(meta: dict[str, list[list[str]]], n: int) -> pd.DataFrame:
    """Series-matrix characteristic rows -> sample x field table."""
    cols: dict[str, list] = {}
    for row in meta.get("!Sample_characteristics_ch1", []):
        keys = {x.split(":", 1)[0].strip() for x in row if ":" in x}
        if len(keys) == 1:
            k = keys.pop()
            cols[k] = [x.split(":", 1)[1].strip() if ":" in x else "" for x in row]
    return pd.DataFrame(cols, index=range(n))


def main() -> None:  # pragma: no cover - needs raw data
    import pyarrow.parquet as pq

    from oncoomics.core import paths

    root = Path(".")
    files = {
        "GSE42752": root / "data/external/GSE42752/GSE42752_series_matrix.txt.gz",
        "GSE44076": root / "data/raw/external/GSE44076/GSE44076_series_matrix.txt.gz",
        "GSE39582": root / "data/raw/external/GSE39582/GSE39582_series_matrix.txt.gz",
        "GSE193535": root / "data/raw/external/GSE193535/GSE193535_series_matrix.txt.gz",
        "GSE48684": root / "data/raw/external/GSE48684/GSE48684_family.soft.gz",
    }
    profile: dict = {}

    # Probe subset drawn from TCGA's own probe columns.
    meth_pq = Path(paths.TISSUE_METHYLATION_MATRIX)
    pf = pq.ParquetFile(meth_pq, thrift_string_size_limit=1_000_000_000)
    all_probes = [c for c in pf.schema_arrow.names if c != "sampleID"]
    rng = np.random.default_rng(SEED)
    probes = [all_probes[i] for i in sorted(rng.choice(len(all_probes), N_PROBES, replace=False))]
    keep = set(probes)
    tcga = pf.read(columns=probes).to_pandas()
    manifest = pd.read_parquet(paths.TISSUE_SAMPLE_MANIFEST, columns=["sampleID"])
    tcga_arr = tcga.to_numpy(dtype=np.float32)
    del tcga

    betas_by_cohort: dict[str, np.ndarray] = {"TCGA-COAD": tcga_arr}
    tcga_hits: dict[str, int] = {}

    for name, f in files.items():
        if name in ("GSE44076", "GSE39582"):
            ids, meta, _ = _stream_matrix(f, set())  # RNA: metadata only
            n = len(ids)
            chars = _char_table(meta, n)
            source = meta.get("!Sample_source_name_ch1", [[""] * n])[0]
            title = meta.get("!Sample_title", [[""] * n])[0]
            all_meta_text = " ".join(x for rows in meta.values() for r in rows for x in r)
            tcga_hits[name] = len(re.findall(r"TCGA", all_meta_text, flags=re.I))
            entry = {
                "platform": [x for r in meta.get("!Series_platform_id", []) for x in r],
                "pubmed": [x for r in meta.get("!Series_pubmed_id", []) for x in r],
                "n_samples": n,
                "source_name_counts": _counter(source),
            }
            if name == "GSE39582":
                lab = np.where(["non tumoral" in s.lower() for s in source], "normal", "tumor")
                entry["tnm_stage_by_group"] = {g: _counter(chars.loc[lab == g, "tnm.stage"]) for g in ("tumor", "normal")}
                entry["rna_extraction_method_by_group"] = {
                    g: _counter(chars.loc[lab == g, "rna.extraction.method"]) for g in ("tumor", "normal")
                }
                entry["dataset_split_by_group"] = {g: _counter(chars.loc[lab == g, "dataset"]) for g in ("tumor", "normal")}
                entry["age_by_group_mean"] = {
                    g: float(pd.to_numeric(chars.loc[lab == g, "age.at.diagnosis (year)"], errors="coerce").mean())
                    for g in ("tumor", "normal")
                }
                entry["sex_by_group"] = {g: _counter(chars.loc[lab == g, "Sex"]) for g in ("tumor", "normal")}
            else:
                grp = np.array(["healthy" if "healthy" in s.lower() else ("adjacent_normal" if "normal" in s.lower() else "tumor") for s in source])
                entry["groups"] = _counter(grp)
                entry["stage_by_group"] = {g: _counter(chars.loc[grp == g, "Stage"]) for g in np.unique(grp)}
                ind = chars["individual id"].to_numpy()
                tum = set(ind[grp == "tumor"])
                adj = set(ind[grp == "adjacent_normal"])
                hea = set(ind[grp == "healthy"])
                entry["donor_structure"] = {
                    "n_tumor_donors": len(tum),
                    "n_adjacent_normal_donors": len(adj),
                    "n_tumor_donors_with_adjacent_normal": len(tum & adj),
                    "n_healthy_donors": len(hea),
                    "healthy_donors_also_tumor_or_adjacent": len(hea & (tum | adj)),
                }
                entry["age_by_group_mean"] = {g: float(pd.to_numeric(chars.loc[grp == g, "age"], errors="coerce").mean()) for g in np.unique(grp)}
                entry["sex_by_group"] = {g: _counter(chars.loc[grp == g, "gender"]) for g in np.unique(grp)}
                entry["location_by_group"] = {g: _counter(chars.loc[grp == g, "location"]) for g in np.unique(grp)}
            profile[name] = entry
            continue

        if name == "GSE48684":
            betas, meta_df = _stream_soft(f, keep)
            text = (meta_df["title"] + " | " + meta_df["source"] + " | " + meta_df["characteristics"].map(" | ".join)).str.lower()
            grp = np.where(text.str.contains("normal"), "Normal", np.where(text.str.contains("adenoma"), "Adenoma", "CRC"))
            chars = meta_df["characteristics"].map(lambda L: {x.split(":", 1)[0].strip(): x.split(":", 1)[1].strip() for x in L if ":" in x})
            ch = pd.DataFrame(list(chars))
            tcga_hits[name] = int(text.str.contains("tcga").sum())
            entry = {
                "platform": ["GPL13534"],
                "n_samples": int(len(meta_df)),
                "groups": _counter(grp),
                "source_name_counts": _counter(meta_df["source"]),
                "characteristic_fields": sorted(ch.columns.tolist()),
            }
            for field in ("gender", "age", "tissue", "disease", "stage", "Stage"):
                if field in ch.columns:
                    entry[f"{field}_by_group"] = {g: _counter(ch.loc[grp == g, field]) for g in np.unique(grp)} if field not in ("age",) else {
                        g: float(pd.to_numeric(ch.loc[grp == g, field], errors="coerce").mean()) for g in np.unique(grp)
                    }
            profile[name] = entry
            betas_by_cohort[name] = betas.reindex(columns=probes).to_numpy(dtype=np.float32)
            continue

        ids, meta, df = _stream_matrix(f, keep)
        chars = _char_table(meta, len(ids))
        all_meta_text = " ".join(x for rows in meta.values() for r in rows for x in r)
        tcga_hits[name] = len(re.findall(r"TCGA", all_meta_text, flags=re.I))
        source = meta.get("!Sample_source_name_ch1", [[""] * len(ids)])[0]
        entry = {
            "platform": [x for r in meta.get("!Series_platform_id", []) for x in r],
            "pubmed": [x for r in meta.get("!Series_pubmed_id", []) for x in r],
            "n_samples": len(ids),
            "source_name_counts": _counter(source),
        }
        for c in chars.columns:
            if chars[c].nunique() <= 8:
                entry[f"characteristic_{c}"] = _counter(chars[c])
        if name == "GSE42752":
            entry["note_pairing"] = "22 tumours, 22 normals from the same cancer patients, 19 normals from cancer-free individuals"
        if name == "GSE193535":
            titles = meta.get("!Sample_title", [[]])[0]
            pair_ids = [re.sub(r"[TN]$", "", t) for t in titles]
            c = Counter(pair_ids)
            entry["n_pair_ids"] = len(c)
            entry["n_pair_ids_with_two_samples"] = sum(1 for v in c.values() if v == 2)
        profile[name] = entry
        betas_by_cohort[name] = df.reindex(columns=probes).to_numpy(dtype=np.float32)

    profile["_tcga_string_hits_in_geo_metadata"] = tcga_hits
    profile["_overlap_check"] = {
        "n_probes_used": N_PROBES,
        "seed": SEED,
        "methylation_cohorts_compared": list(betas_by_cohort),
        **cross_cohort_overlap(betas_by_cohort),
    }
    out_dir = paths.report_dir("tissue", "audit")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "external_cohort_profile.json").write_text(json.dumps(profile, indent=2, default=str))
    print(json.dumps(profile, indent=2, default=str))


if __name__ == "__main__":
    main()
