"""Audit helpers for the cfDNA methylation datasets (GSE124600 5mC, GSE263030 5hmC).

Pure functions so they can be tested on synthetic data. The two assays are kept
apart on purpose: 5mC (MCTA-Seq, bisulfite-based, CpG-anchored loci) and 5hmC
(5hmC-Seal, chemical-labelling enrichment, gene-body counts) measure different
things, so nothing here concatenates, aligns or transfers features between them.
"""

from __future__ import annotations

import gzip
import re

import numpy as np
import pandas as pd

# Standard hg19 (GRCh37) chromosome lengths.
HG19_LENGTHS = {
    "chr1": 249250621, "chr2": 243199373, "chr3": 198022430, "chr4": 191154276, "chr5": 180915260, "chr6": 171115067,
    "chr7": 159138663, "chr8": 146364022, "chr9": 141213431, "chr10": 135534747, "chr11": 135006516, "chr12": 133851895,
    "chr13": 115169878, "chr14": 107349540, "chr15": 102531392, "chr16": 90354753, "chr17": 81195210, "chr18": 78077248,
    "chr19": 59128983, "chr20": 63025520, "chr21": 48129895, "chr22": 51304566, "chrX": 155270560, "chrY": 59373566,
}
META_COLS = ["#chr", "str", "end", "CGI_num", "cgcgcgg_num", "strand", "cg_num"]


class ModalityMixError(ValueError):
    """Raised when 5mC and 5hmC data would be combined."""


class UnverifiedLabelsError(ValueError):
    """Raised when a supervised experiment is attempted without verified outcome labels."""


# ----------------------------------------------------------------------------
# Guards
# ----------------------------------------------------------------------------

def modality_of_feature_ids(ids) -> str:
    """Classify a feature-ID list as 5mC loci (chr:start-end...) or 5hmC gene symbols; raise if mixed."""
    ids = [str(i) for i in ids]
    locus = [bool(re.match(r"^chr[0-9XYM]+:\d+-\d+", i)) for i in ids]
    if all(locus):
        return "5mC_locus"
    if not any(locus):
        return "gene_level"
    raise ModalityMixError("feature identifiers mix genomic loci and gene-level names")


def require_same_modality(a: str, b: str) -> None:
    """Refuse to combine, align or transfer features between different assays."""
    if a != b:
        raise ModalityMixError(f"refusing to combine '{a}' with '{b}': 5mC and 5hmC measure different quantities")


def require_verified_labels(labels: pd.DataFrame | None) -> pd.DataFrame:
    """Return labels only if each row carries verified provenance; otherwise raise.

    A label table needs ``sample_id``, ``label`` and ``provenance`` columns, and every provenance
    must start with ``verified:`` (for example ``verified:NCI-CDAS-2025-001``). Sample names, file
    order and similar proxies are not provenance.
    """
    if labels is None or len(labels) == 0:
        raise UnverifiedLabelsError("no outcome labels are available")
    missing = {"sample_id", "label", "provenance"} - set(labels.columns)
    if missing:
        raise UnverifiedLabelsError(f"label table lacks columns {sorted(missing)}")
    bad = labels[~labels["provenance"].astype(str).str.startswith("verified:")]
    if len(bad):
        raise UnverifiedLabelsError(f"{len(bad)} label(s) lack verified provenance")
    if labels["sample_id"].duplicated().any():
        raise UnverifiedLabelsError("duplicate sample identifiers in the label table")
    return labels


# ----------------------------------------------------------------------------
# GSE124600 metadata and matrix
# ----------------------------------------------------------------------------

def parse_gse124600_soft(path) -> pd.DataFrame:
    """One row per GEO sample record."""
    rows, cur = [], None
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("^SAMPLE"):
                cur = {"gsm": line.split("=", 1)[1].strip()}
                rows.append(cur)
                continue
            if line.startswith(("^SERIES", "^PLATFORM")):
                cur = None
                continue
            if cur is None:
                continue
            k, _, v = line.rstrip("\n").partition(" = ")
            if k == "!Sample_title":
                cur["title"] = v
            elif k == "!Sample_characteristics_ch1":
                a, _, b = v.partition(": ")
                cur[a.strip()] = b.strip()
            elif k == "!Sample_source_name_ch1":
                cur["source"] = v
            elif k == "!Sample_description":
                cur["file"] = v
            elif k == "!Sample_relation":
                if v.startswith("BioSample"):
                    cur["biosample"] = v.rsplit("/", 1)[-1]
                elif v.startswith("SRA"):
                    cur["sra"] = v.rsplit("=", 1)[-1]
    return pd.DataFrame(rows)


def base_sample_id(col: str) -> str:
    """``Pcrc1_m_dup1.5`` -> ``Pcrc1``: remove processing suffixes to expose repeated measurements."""
    return re.sub(r"_dup1\.5$", "", re.sub(r"_m(?=_dup1\.5$|$)", "", col))


def serial_number(col: str) -> float:
    m = re.match(r"^P(?:crc|n)(\d+)", base_sample_id(col))
    return float(m.group(1)) if m else float("nan")


def read_mcta_matrix(path):
    """Read an MCTA-Seq uMePM supplementary matrix: (row metadata, values rows x samples float32, sample columns)."""
    with gzip.open(path, "rt") as f:
        header = re.split(r"\s+", f.readline().strip())
    meta_cols, sample_cols = header[:7], header[7:]
    df = pd.read_csv(path, sep="\t", skiprows=1, header=None, names=meta_cols + sample_cols, low_memory=False)
    meta = df[meta_cols].copy()
    X = df[sample_cols].to_numpy(dtype=np.float32)
    return meta, X, sample_cols


def locus_key(meta: pd.DataFrame, anchored: bool) -> pd.Series:
    """Row key. Historical: chr:start-end:strand. Anchored: adds the CGCGCGG anchor index.

    In MCTA-Seq the value of a CpG is defined relative to the CGCGCGG anchor from which fully
    methylated reads extend, so the same CpG reached from two anchors is two measurements.
    """
    k = meta["#chr"].astype(str) + ":" + meta["str"].astype(str) + "-" + meta["end"].astype(str) + ":" + meta["strand"].astype(str)
    return k + ":a" + meta["cgcgcgg_num"].astype(str) if anchored else k


def duplicate_locus_report(meta: pd.DataFrame, X: np.ndarray) -> dict:
    """What 'keep first' on the historical key discards."""
    hist, anch = locus_key(meta, False), locus_key(meta, True)
    dup = hist.duplicated(keep=False)
    identical = differing = 0
    if dup.any():
        for _, idx in hist[dup].groupby(hist[dup]).groups.items():
            v = X[meta.index.get_indexer(list(idx))]
            if (v == v[0]).all():
                identical += 1
            else:
                differing += 1
    return {
        "rows": int(len(meta)), "unique_historical_keys": int(hist.nunique()), "unique_anchored_keys": int(anch.nunique()),
        "rows_dropped_by_keep_first": int(hist.duplicated().sum()), "duplicate_groups": int(identical + differing),
        "duplicate_groups_with_identical_values": int(identical), "duplicate_groups_with_differing_values": int(differing),
        "anchored_key_unique": bool(anch.is_unique),
    }


def validate_coordinates(meta: pd.DataFrame, lengths: dict[str, int] = HG19_LENGTHS) -> dict:
    """Coordinate sanity: chromosome names, 1-bp intervals, positions inside hg19 chromosome lengths, strands."""
    chrom = meta["#chr"].astype(str)
    start, end = pd.to_numeric(meta["str"], errors="coerce"), pd.to_numeric(meta["end"], errors="coerce")
    known = chrom.isin(lengths)
    limit = chrom.map(lengths)
    return {
        "n_rows": int(len(meta)),
        "unknown_chromosome": int((~known).sum()),
        "non_numeric_position": int(start.isna().sum() + end.isna().sum()),
        "start_not_positive": int((start <= 0).sum()),
        "interval_length_not_1": int(((end - start) != 1).sum()),
        "position_beyond_chromosome_end": int((end > limit).fillna(False).sum()),
        "bad_strand": int((~meta["strand"].isin(["+", "-"])).sum()),
        "chromosomes": sorted(chrom.unique().tolist()),
        "convention": "end = start + 1 for every row, which is BED-style (0-based start, half-open); the CpG's 1-based position would then be 'end'. The files do not state it, so it was not verified against a reference genome.",
    }


def sample_technical_features(X: np.ndarray) -> pd.DataFrame:
    """Per-sample technical summaries from raw uMePM (samples x loci input)."""
    X = np.asarray(X, dtype=np.float64)
    return pd.DataFrame({
        "n_detected_loci": (X > 0).sum(axis=1), "zero_fraction": (X == 0).mean(axis=1), "total_umepm": X.sum(axis=1),
        "mean_log1p": np.log1p(X).mean(axis=1), "sd_log1p": np.log1p(X).std(axis=1),
    })


# ----------------------------------------------------------------------------
# Annotation
# ----------------------------------------------------------------------------

def gene_overlap(meta: pd.DataFrame, genes: pd.DataFrame, upstream: int = 2000, downstream: int = 500) -> pd.DataFrame:
    """Overlap each locus with gene bodies and promoter windows of an hg19 gene table.

    ``genes`` needs ``gene, chrom, chromStart, chromEnd, strand`` (UCSC/Xena 0-based half-open).
    A locus is the position ``str``. The promoter is TSS - upstream to TSS + downstream, strand aware.
    Overlap is positional only and says nothing about regulation.
    """
    g = genes.copy()
    tss = np.where(g["strand"] == "+", g["chromStart"], g["chromEnd"])
    g["pstart"] = np.where(g["strand"] == "+", tss - upstream, tss - downstream)
    g["pend"] = np.where(g["strand"] == "+", tss + downstream, tss + upstream)
    out = pd.DataFrame(index=meta.index)
    for tag, a, b in (("gene_body", "chromStart", "chromEnd"), ("promoter", "pstart", "pend")):
        hits: dict = {}
        for chrom, loci in meta.groupby("#chr"):
            gc = g[g["chrom"] == chrom]
            if gc.empty:
                continue
            pos = loci["str"].to_numpy()
            order = np.argsort(pos)
            ps, rows = pos[order], loci.index.to_numpy()[order]
            for gene, s0, e0 in zip(gc["gene"], gc[a], gc[b]):
                lo, hi = np.searchsorted(ps, s0, side="left"), np.searchsorted(ps, e0, side="left")
                for r in rows[lo:hi]:
                    hits.setdefault(r, set()).add(gene)
        out[tag] = pd.Series({r: ";".join(sorted(v)) for r, v in hits.items()}, dtype=object).reindex(out.index).fillna("")
        out["n_" + tag] = out[tag].map(lambda t: 0 if not t else t.count(";") + 1)
    return out


# ----------------------------------------------------------------------------
# Incremental value over technical covariates
# ----------------------------------------------------------------------------

def oof_with_covariates(X: np.ndarray, C: np.ndarray, y: np.ndarray, seed: int = 42, k: int = 200, n_splits: int = 5) -> np.ndarray:
    """Out-of-fold probabilities from locus features plus technical covariates.

    Variance filter and ``SelectKBest`` act on the loci ``X`` only. The covariates ``C`` are appended
    after selection, so they are never filtered out. The scaler and model are fitted on training rows.
    Used to ask whether loci add information beyond technical covariates, not to remove covariates.
    """
    import warnings

    from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler

    X, C, y = np.asarray(X, dtype=np.float32), np.asarray(C, dtype=np.float64), np.asarray(y).astype(int)
    oof = np.zeros(len(y))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for tr, va in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(X, y):
            vt = VarianceThreshold(1e-4)
            a, b = vt.fit_transform(X[tr]), vt.transform(X[va])
            skb = SelectKBest(f_classif, k=min(k, a.shape[1]))
            a, b = skb.fit_transform(a, y[tr]), skb.transform(b)
            A, B = np.hstack([a, C[tr]]), np.hstack([b, C[va]])
            sc = StandardScaler().fit(A)
            clf = LogisticRegression(alpha=10.0, class_weight="balanced", max_iter=2000, random_state=42)  # type: ignore
            clf.fit(sc.transform(A), y[tr])
            oof[va] = clf.predict_proba(sc.transform(B))[:, 1]
    return oof
