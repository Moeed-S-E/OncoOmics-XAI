"""Helpers for the GSE186587 external validation of the GSE174302 cfRNA pipeline.

Pure functions only, so they can be tested on synthetic data.

Design rules
------------
* ``freeze_model`` receives discovery data and the *list of external feature
  identifiers* (no external values, no external labels). Its output is a plain
  JSON-serialisable dict, so the frozen model is inspectable and needs no pickle.
* ``predict_from_params`` looks features up by identifier, never by position, so
  a different column order in the external matrix cannot change predictions.
* Nothing here fits anything on external samples.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

VARIANCE_THRESHOLD = 1e-4
K_FEATURES = 200
SEED = 42
TITLE_PREFIX_TO_DISEASE = {"CRC": "colorectal cancer", "NC": "healthy donor", "STAD": "stomach cancer"}


# ----------------------------------------------------------------------------
# Identifiers and sample metadata
# ----------------------------------------------------------------------------

def split_feature_id(fid: str) -> dict:
    """Split a count-matrix row name into gene ID, optional biotype and length.

    External rows look like ``ENSG00000223972.5|1735``. Discovery rows look like
    ``ENSG00000000003.14|mRNA|TSPAN6|ENSG...|ENSG...|0|3796``. The length is the
    trailing integer when present. The biotype is only read when the second field
    is not numeric.
    """
    parts = str(fid).split("|")
    length = int(parts[-1]) if len(parts) > 1 and parts[-1].isdigit() else None
    biotype = parts[1] if len(parts) > 2 and not parts[1].isdigit() else None
    gid = parts[0]
    return {
        "gene_id": gid,
        "gene_id_unversioned": re.sub(r"\.\d+$", "", gid),
        "biotype": biotype,
        "length": length,
        "kind": "ensembl" if gid.startswith("ENSG") else "custom",
    }


def parse_title(title: str) -> dict:
    """``CRC-PKU-10-pico`` -> group CRC, centre PKU, serial 10; ``NC-PKU-mix1-2-pico`` -> flagged mix.

    Returns ``parsed=False`` rather than guessing when the pattern does not match.
    """
    t = str(title).strip()
    m = re.match(r"^([A-Z]+)-([A-Z]+)-(mix)?(\d+)(?:-(\d+))?-pico$", t)
    if not m:
        return {"parsed": False, "group": None, "centre": None, "mix": None, "serial": None, "replicate": None, "donor_key": None}
    group, centre, mix, serial, rep = m.groups()
    return {"parsed": True, "group": group, "centre": centre, "mix": bool(mix), "serial": int(serial),
            "replicate": int(rep) if rep else None, "donor_key": t[: -len("-pico")]}


def parse_external_samples(parent_soft_path, series: str = "GSE186587") -> pd.DataFrame:
    """Sample rows of one subseries from the parent SuperSeries SOFT file."""
    rows: list[dict] = []
    cur: dict | None = None
    with gzip.open(parent_soft_path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("^SAMPLE"):
                cur = {"gsm": line.split("=", 1)[1].strip(), "series": [], "desc": []}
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
            elif k == "!Sample_series_id":
                cur["series"].append(v)
            elif k == "!Sample_description":
                cur["desc"].append(v)
            elif k == "!Sample_characteristics_ch1":
                a, _, b = v.partition(": ")
                cur[a.strip().lower()] = b.strip()
            elif k == "!Sample_molecule_ch1":
                cur["molecule"] = v
            elif k == "!Sample_source_name_ch1":
                cur["source"] = v
            elif k == "!Sample_library_strategy":
                cur["strategy"] = v
            elif k == "!Sample_instrument_model":
                cur["instrument"] = v
            elif k == "!Sample_relation":
                if v.startswith("BioSample"):
                    cur["biosample"] = v.rsplit("/", 1)[-1]
                elif v.startswith("SRA"):
                    cur["sra"] = v.rsplit("=", 1)[-1]
    df = pd.DataFrame([r for r in rows if series in r["series"]])
    df["description"] = df["desc"].map(" ".join)
    parsed = df["title"].map(parse_title).apply(pd.Series).add_prefix("t_")
    df = pd.concat([df.drop(columns=["series", "desc"]), parsed], axis=1)
    df["provider"] = df["description"].str.extract(r"Provided by ([^;.]+)", expand=False).str.strip()
    df["library"] = df["description"].str.extract(r"Constructed by ([^;]+);", expand=False).str.strip()
    df["disease_from_description"] = df["description"].str.extract(r"RNA-seq of homo sapiens:\s*(.+?)(?:'s plasma|;)", expand=False).str.strip().str.lower()
    df["disease_from_title"] = df["t_group"].map(TITLE_PREFIX_TO_DISEASE)
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    return df


def label_provenance(table: pd.DataFrame) -> dict:
    """Agreement between the two places a disease label is stated."""
    d, t = table["disease_from_description"], table["disease_from_title"]
    agree = d.str.replace(" patient", "", regex=False).eq(t) | (d.eq("healthy donor") & t.eq("healthy donor"))
    return {
        "n_samples": int(len(table)),
        "title_and_description_agree": int(agree.sum()),
        "unparsed_titles": int((~table["t_parsed"].astype(bool)).sum()),
        "disagreements": table.loc[~agree, ["gsm", "title", "disease_from_description", "disease_from_title"]].to_dict("records"),
    }


# ----------------------------------------------------------------------------
# Feature mapping and normalisation
# ----------------------------------------------------------------------------

def build_feature_map(discovery_ids: list[str], external_ids: list[str]) -> pd.DataFrame:
    """Map discovery features to external rows by Ensembl gene ID.

    ``match`` is ``exact_versioned`` (identical ID including version),
    ``unversioned_only`` (same gene, different version), ``ambiguous`` (several
    external rows for the unversioned ID) or ``absent``. Lengths are compared but
    never used to drop a feature.
    """
    dsp = pd.DataFrame([split_feature_id(i) for i in discovery_ids]).assign(discovery_feature=discovery_ids)
    esp = pd.DataFrame([split_feature_id(i) for i in external_ids]).assign(external_feature=external_ids)
    exact = esp.drop_duplicates("gene_id").set_index("gene_id")
    by_unv = esp.groupby("gene_id_unversioned").size()
    out = dsp.copy()
    out["external_feature"] = out["gene_id"].map(exact["external_feature"])
    out["length_external"] = out["gene_id"].map(exact["length"])
    match = np.where(out["external_feature"].notna(), "exact_versioned", "absent").astype(object)
    unv_n = out["gene_id_unversioned"].map(by_unv).fillna(0)
    match[(match == "absent") & (unv_n == 1)] = "unversioned_only"
    match[(match == "absent") & (unv_n > 1)] = "ambiguous"
    out["match"] = match
    out["length_equal"] = out["length"].eq(out["length_external"]) & out["length_external"].notna()
    out["external_duplicate_gene_id"] = out["gene_id"].map(esp["gene_id"].value_counts()).fillna(0).gt(1)
    return out


def log1p_cpm(counts: np.ndarray) -> np.ndarray:
    """Per-sample log1p CPM using the sum over the columns provided as library size."""
    c = np.asarray(counts, dtype=np.float64)
    lib = np.maximum(c.sum(axis=1, keepdims=True), 1.0)
    return np.log1p(c / lib * 1e6).astype(np.float32)


# ----------------------------------------------------------------------------
# Frozen model
# ----------------------------------------------------------------------------

def freeze_model(X: np.ndarray, y: np.ndarray, feature_ids: list[str], k: int = K_FEATURES,
                 *, name: str, training_sample_ids: list[str]) -> dict:
    """Fit the discovery pipeline on discovery samples only and return its parameters.

    Variance filter, ``SelectKBest``, scaler and logistic regression are fitted on
    ``X, y``. The returned dict holds everything needed to predict, keyed by
    feature identifier. Nothing in the signature admits external values or labels.
    """
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y).astype(int)
    vt = VarianceThreshold(VARIANCE_THRESHOLD)
    A = vt.fit_transform(X)
    vt_idx = vt.get_support(indices=True)
    skb = SelectKBest(f_classif, k=min(k, A.shape[1]))
    A = skb.fit_transform(A, y)
    sel = vt_idx[skb.get_support(indices=True)]
    sc = StandardScaler().fit(A)
    clf = LogisticRegression(alpha=10.0, class_weight="balanced", max_iter=2000, random_state=SEED)  # type: ignore
    clf.fit(sc.transform(A), y)
    return {
        "name": name,
        "training_sample_ids": list(training_sample_ids),
        "n_training": int(len(y)),
        "n_training_pos": int((y == 1).sum()),
        "n_training_neg": int((y == 0).sum()),
        "label_mapping": {"1": "colorectal cancer", "0": "healthy donor"},
        "n_candidate_features": int(X.shape[1]),
        "n_after_variance_filter": int(len(vt_idx)),
        "selected_feature_ids": [feature_ids[i] for i in sel],
        "scaler_mean": [float(v) for v in sc.mean_],
        "scaler_scale": [float(v) for v in sc.scale_],
        "coef": [float(v) for v in clf.coef_[0]],
        "intercept": float(clf.intercept_[0]),
        "settings": {"variance_threshold": VARIANCE_THRESHOLD, "k": k, "logistic_alpha": 10.0, "class_weight": "balanced",
                     "max_iter": 2000, "random_state": SEED},
    }


def predict_from_params(params: dict, features: pd.DataFrame) -> np.ndarray:
    """Tumour probability for each row of ``features`` (samples x feature IDs).

    Features are looked up by identifier. A missing selected feature raises, never
    silently becomes zero.
    """
    ids = params["selected_feature_ids"]
    missing = [i for i in ids if i not in features.columns]
    if missing:
        raise KeyError(f"{len(missing)} selected feature(s) missing from input, for example {missing[:3]}")
    Z = (features[ids].to_numpy(dtype=np.float64) - np.asarray(params["scaler_mean"])) / np.asarray(params["scaler_scale"])
    logit = Z @ np.asarray(params["coef"]) + params["intercept"]
    return 1.0 / (1.0 + np.exp(-logit))


def canonical_sha256(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


# ----------------------------------------------------------------------------
# Cohort overlap
# ----------------------------------------------------------------------------

def pearson_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Pearson correlation of every row of A with every row of B."""
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    A = (A - A.mean(1, keepdims=True)) / np.maximum(A.std(1, keepdims=True), 1e-12)
    B = (B - B.mean(1, keepdims=True)) / np.maximum(B.std(1, keepdims=True), 1e-12)
    return A @ B.T / A.shape[1]


def exact_count_match_fraction(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """For each pair, the share of features with identical raw counts among those non-zero in either sample.

    Two libraries re-deposited from the same sequencing run would score near 1.
    Independent libraries score far lower because counts are noisy integers.
    """
    out = np.zeros((A.shape[0], B.shape[0]))
    for i in range(A.shape[0]):
        nz = (B > 0) | (A[i] > 0)
        out[i] = ((B == A[i]) & nz).sum(1) / np.maximum(nz.sum(1), 1)
    return out


def within_cohort_nearest(X: np.ndarray) -> np.ndarray:
    """Highest correlation of each sample with any *other* sample of the same cohort."""
    C = pearson_matrix(X, X)
    np.fill_diagonal(C, -np.inf)
    return C.max(axis=1)


def classify_overlap(corr_best: np.ndarray, exact_best: np.ndarray, identifier_match: np.ndarray,
                     corr_ceiling: float, exact_threshold: float = 0.5) -> np.ndarray:
    """Assign each external sample to an overlap tier using label-free evidence.

    * ``confirmed``: an identical sample or donor identifier exists in the other cohort.
    * ``probable``: raw counts are near-identical to a discovery sample (re-deposited data).
    * ``possible``: the best cross-cohort correlation exceeds ``corr_ceiling``, the highest
      nearest-neighbour correlation seen between distinct samples inside either cohort.
    * ``none_identified``: none of the above. This does not prove independence.
    """
    tier = np.full(len(corr_best), "none_identified", dtype=object)
    tier[corr_best > corr_ceiling] = "possible"
    tier[exact_best >= exact_threshold] = "probable"
    tier[np.asarray(identifier_match, dtype=bool)] = "confirmed"
    return tier


def demographic_coincidence(ext: pd.DataFrame, disc: pd.DataFrame) -> dict:
    """How often an external sample shares (age, sex) with a discovery sample, against a chance proxy.

    The chance proxy is the share of discovery samples that match *another* discovery sample of the same
    class on (age, sex). Those are different people, so the rate shows how often age and sex coincide with
    no shared individual. An external rate near it is not evidence of overlap.
    """
    def key(d):
        return list(zip(d["age"].astype(float), d["gender"].astype(str)))

    dk, ek = key(disc), key(ext)
    counts = pd.Series(dk).value_counts()
    obs = int(sum(k in counts.index for k in ek))
    loo = int(sum(counts[k] > 1 for k in dk))
    return {"observed_matches": obs, "n_external": int(len(ext)), "observed_rate": obs / max(len(ek), 1),
            "chance_proxy_rate_within_discovery": loo / max(len(dk), 1), "n_discovery": int(len(dk)),
            "note": "Age and sex coincide often between different people; a rate near the chance proxy is not evidence of shared individuals."}
