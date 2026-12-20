"""Confounding and validation audit helpers for the GSE174302 plasma cfRNA cohort.

Everything here is a pure function over DataFrames/arrays so it can be tested
on synthetic data. ``cfrna_audit_run.py`` applies it to the real cohort.

Design rules
------------
* Centre is taken only from the explicit ``Provided by ...`` phrase of the GEO
  sample description. Sample-title tags are kept as a separate, weaker field and
  are never promoted to a centre. Nothing is inferred when the phrase is absent.
* No donor or patient identifier exists in the metadata, so every resampling
  unit is the sample and donor independence is reported as unresolved.
* All learned preprocessing (variance filter, ``SelectKBest``, scaler, model)
  is fitted inside each training fold.
"""

from __future__ import annotations

import gzip
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

SEED = 42
N_SPLITS = 5
K_FEATURES = 200
VARIANCE_THRESHOLD = 1e-4
STANDARD_LIBRARY = "SMARTer Stranded Total RNA-Seq Kit - Pico Input Mammalian"

PROVIDER_CODES = {
    "Peking University First Affiliated Hospital": "PKU1H",
    "Southwest Hospital": "SWH",
    "Second Military Medical University": "SMMU",
    "Eastern Hepatobiliary Surgery Hospital, Second Military Medical University": "EHBSH_SMMU",
    "National Center for Liver Cancer": "NCLC",
    "Chinese Academy of Medical Sciences and Peking Union Medical College": "CAMS_PUMC",
}
TITLE_PREFIX_TO_DISEASE = {
    "CRC": "Colorectal Cancer patient",
    "NC": "Healthy donor",
    "ESCA": "Esophagus Cancer patient",
    "HCC": "Liver Cancer patient",
    "LUAD": "Lung Cancer patient",
    "STAD": "Stomach Cancer patient",
}


# ----------------------------------------------------------------------------
# Metadata parsing
# ----------------------------------------------------------------------------

def parse_title(title: str) -> dict:
    """Split a GEO sample title into prefix, optional tag and numeric ID.

    ``CRC-2280766`` -> prefix CRC, tag None; ``NC_ChQ-10`` -> prefix NC, tag ChQ,
    number 10; ``ESCA_569608`` -> prefix ESCA, tag None, number 569608.
    Returns ``parsed=False`` instead of guessing when the pattern does not match.
    """
    t = str(title).strip()
    m = re.match(r"^([A-Za-z]+)(?:[_-](.+))?$", t)
    if not m:
        return {"prefix": None, "tag": None, "number": None, "number_len": None, "parsed": False}
    prefix, rest = m.group(1), m.group(2)
    tag, number = None, None
    if rest is not None:
        m2 = re.match(r"^([A-Za-z]+)-(\d+)$", rest)
        if m2:
            tag, number = m2.group(1), m2.group(2)
        elif re.match(r"^\d+$", rest):
            number = rest
        else:
            return {"prefix": prefix, "tag": None, "number": None, "number_len": None, "parsed": False}
    return {
        "prefix": prefix,
        "tag": tag,
        "number": number,
        "number_len": len(number) if number else None,
        "parsed": True,
    }


def parse_provider(description: str) -> str | None:
    """Return the provider named after ``Provided by`` or ``None``. Never guesses."""
    m = re.search(r"Provided by ([^;]+?)\.?\s*(?:;|$)", str(description))
    return m.group(1).strip().rstrip(".").strip() if m else None


def provider_code(provider: str | None) -> str | None:
    """Short code for a known provider, the normalised name for an unknown one, else None."""
    if provider is None:
        return None
    return PROVIDER_CODES.get(provider, provider)


def parse_library(description: str) -> str | None:
    m = re.search(r"Constructed by ([^;]+?)\s*;", str(description))
    return m.group(1).strip() if m else None


def parse_description_disease(description: str) -> str | None:
    m = re.search(r"RNA-seq of homo sapiens:\s*(.+?)(?:'s plasma|;)", str(description))
    return m.group(1).strip() if m else None


def parse_soft_samples(path: str | Path) -> pd.DataFrame:
    """Read per-sample fields from a GEO SOFT family file (streaming)."""
    rows: list[dict] = []
    cur: dict | None = None
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("^SAMPLE"):
                cur = {"gsm": line.split("=", 1)[1].strip(), "descriptions": [], "extract": []}
                rows.append(cur)
                continue
            if line.startswith(("^SERIES", "^PLATFORM")):
                cur = None
                continue
            if cur is None:
                continue
            key, _, val = line.rstrip("\n").partition(" = ")
            if key == "!Sample_title":
                cur["title"] = val
            elif key == "!Sample_description":
                cur["descriptions"].append(val)
            elif key == "!Sample_characteristics_ch1":
                k, _, v = val.partition(": ")
                cur[k.strip()] = v.strip()
            elif key == "!Sample_instrument_model":
                cur["instrument"] = val
            elif key == "!Sample_extract_protocol_ch1":
                cur["extract"].append(val)
            elif key == "!Sample_relation":
                if val.startswith("BioSample"):
                    cur["biosample"] = val.rsplit("/", 1)[-1]
                elif val.startswith("SRA"):
                    cur["sra"] = val.rsplit("=", 1)[-1]
    df = pd.DataFrame(rows)
    df["description"] = df["descriptions"].map(lambda d: " ".join(d))
    df["extract_protocol"] = df["extract"].map(lambda d: " | ".join(d))
    return df.drop(columns=["descriptions", "extract"])


def build_sample_table(soft: pd.DataFrame) -> pd.DataFrame:
    """Add parsed title, provider, library and label-provenance columns."""
    t = soft.copy()
    parsed = t["title"].map(parse_title).apply(pd.Series)
    t = pd.concat([t, parsed.add_prefix("title_")], axis=1)
    t["provider"] = t["description"].map(parse_provider)
    t["centre"] = t["provider"].map(provider_code)
    t["library"] = t["description"].map(parse_library)
    t["library_is_standard"] = (t["library"] == STANDARD_LIBRARY)
    t["disease_from_description"] = t["description"].map(parse_description_disease)
    t["disease_from_title"] = t["title_prefix"].map(TITLE_PREFIX_TO_DISEASE)
    t["age"] = pd.to_numeric(t["age"], errors="coerce")
    return t


def label_provenance(table: pd.DataFrame) -> dict:
    """Agreement between the three places a disease label is stated."""
    c, d, ti = table["disease"], table["disease_from_description"], table["disease_from_title"]
    return {
        "n_samples": int(len(table)),
        "characteristics_vs_description_agree": int((c == d).sum()),
        "characteristics_vs_title_prefix_agree": int((c == ti).sum()),
        "all_three_agree": int(((c == d) & (c == ti)).sum()),
        "n_missing_disease": int(c.isna().sum()),
        "n_unmapped_title_prefix": int(ti.isna().sum()),
        "disagreements": table.loc[~((c == d) & (c == ti)), ["gsm", "title", "disease"]].to_dict("records"),
    }


def duplicate_report(table: pd.DataFrame) -> dict:
    """Identifier-level duplicate checks. Cannot detect one patient under two IDs."""
    num = table["title_number"].dropna()
    reused = num[num.duplicated(keep=False)]
    triple = table[["title_prefix", "title_tag", "title_number"]].astype(str)
    return {
        "duplicate_titles": int(table["title"].duplicated().sum()),
        "duplicate_gsm": int(table["gsm"].duplicated().sum()),
        "duplicate_biosample": int(table["biosample"].duplicated().sum()) if "biosample" in table else None,
        "duplicate_sra_experiment": int(table["sra"].duplicated().sum()) if "sra" in table else None,
        "numeric_ids_shared_by_several_samples": int(reused.nunique()),
        "duplicate_prefix_tag_number_triples": int(triple.duplicated().sum()),
        "note": (
            "Short serial numbers repeat across different prefix/tag groups (for example NC_ChQ-10 and "
            "ESCA_KZ-10), which is expected. No identifier repeats within a group. This cannot reveal one "
            "patient sampled under two identifiers."
        ),
    }


# ----------------------------------------------------------------------------
# Metrics and splits
# ----------------------------------------------------------------------------

def strict_sensitivity_at_specificity(y_true, y_prob, target_spec: float) -> dict:
    """Highest sensitivity among ROC points whose specificity is at least ``target_spec``.

    Also returns the specificity actually achieved, because with few negatives
    the quantile shortcut used in ``cfrna_model.sensitivity_at_specificity``
    can land at a lower specificity than requested.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    ok = fpr <= (1.0 - target_spec) + 1e-12
    i = int(np.flatnonzero(ok)[np.argmax(tpr[ok])])
    return {"sensitivity": float(tpr[i]), "specificity": float(1.0 - fpr[i])}


def quantile_sensitivity_at_specificity(y_true, y_prob, target_spec: float) -> dict:
    """Historical definition (``cfrna_model.sensitivity_at_specificity``), with achieved specificity."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    neg = y_prob[y_true == 0]
    thr = float(np.quantile(neg, target_spec))
    return {
        "sensitivity": float(np.mean(y_prob[y_true == 1] >= thr)),
        "specificity": float(np.mean(neg < thr)),
    }


def centre_strata(disease: pd.Series, centre: pd.Series) -> np.ndarray:
    """Combined disease x centre label for stratified splitting. Unknown centre stays 'unknown'."""
    return (disease.astype(str) + "|" + centre.fillna("unknown").astype(str)).to_numpy()


def loco_feasibility(
    centre: pd.Series, y: np.ndarray, min_train_per_class: int = 10, min_test_per_class: int = 5
) -> dict:
    """Describe each leave-one-centre-out fold and say whether it can be evaluated.

    A fold is feasible only if the held-out centre has both classes (at least
    ``min_test_per_class`` each) and the remaining centres still hold both
    classes (at least ``min_train_per_class`` each).
    """
    y = np.asarray(y).astype(int)
    c = centre.fillna("unknown").to_numpy()
    folds = []
    for ctr in sorted(set(c)):
        te = c == ctr
        tr = ~te
        row = {
            "held_out_centre": ctr,
            "n_test": int(te.sum()),
            "test_pos": int(((y == 1) & te).sum()),
            "test_neg": int(((y == 0) & te).sum()),
            "n_train": int(tr.sum()),
            "train_pos": int(((y == 1) & tr).sum()),
            "train_neg": int(((y == 0) & tr).sum()),
        }
        reasons = []
        if row["test_pos"] < min_test_per_class:
            reasons.append(f"held-out centre has {row['test_pos']} positives (< {min_test_per_class})")
        if row["test_neg"] < min_test_per_class:
            reasons.append(f"held-out centre has {row['test_neg']} negatives (< {min_test_per_class})")
        if row["train_pos"] < min_train_per_class:
            reasons.append(f"training centres keep {row['train_pos']} positives (< {min_train_per_class})")
        if row["train_neg"] < min_train_per_class:
            reasons.append(f"training centres keep {row['train_neg']} negatives (< {min_train_per_class})")
        row["feasible"] = not reasons
        row["infeasible_reasons"] = reasons
        folds.append(row)
    return {
        "n_centres": len(folds),
        "n_feasible_folds": int(sum(f["feasible"] for f in folds)),
        "feasible": bool(any(f["feasible"] for f in folds)),
        "folds": folds,
    }


# ----------------------------------------------------------------------------
# Fold-isolated modelling
# ----------------------------------------------------------------------------

def _fit_fold(X_tr, y_tr, X_va, select: bool, k: int):
    """Fit variance filter, selector, scaler and model on training rows only."""
    keep = np.arange(X_tr.shape[1])
    if select:
        vt = VarianceThreshold(VARIANCE_THRESHOLD)
        A = vt.fit_transform(X_tr)
        B = vt.transform(X_va)
        skb = SelectKBest(f_classif, k=min(k, A.shape[1]))
        A = skb.fit_transform(A, y_tr)
        B = skb.transform(B)
        keep = vt.get_support(indices=True)[skb.get_support(indices=True)]
    else:
        A, B = X_tr, X_va
    sc = StandardScaler()
    A = sc.fit_transform(A)
    B = sc.transform(B)
    clf = LogisticRegression(alpha=10.0, class_weight="balanced", max_iter=2000, random_state=SEED)  # type: ignore
    clf.fit(A, y_tr)
    return clf, B, keep


def fold_isolated_oof(
    X: np.ndarray,
    y: np.ndarray,
    seed: int = SEED,
    n_splits: int = N_SPLITS,
    k: int = K_FEATURES,
    select: bool = True,
    split_labels: np.ndarray | None = None,
    collect: bool = False,
):
    """Out-of-fold probabilities with all learned steps fitted per training fold.

    Splitting is sample-level ``StratifiedKFold`` (no donor identifier exists).
    ``split_labels`` lets the caller stratify on disease x centre instead of
    disease alone. With ``collect=True`` also returns per-fold selected feature
    indices and exact linear log-odds contributions.
    """
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y).astype(int)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(y), dtype=float)
    folds = np.zeros(len(y), dtype=int)
    selected, contrib_abs = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for f, (tr, va) in enumerate(skf.split(X, y if split_labels is None else split_labels), start=1):
            clf, B, keep = _fit_fold(X[tr], y[tr], X[va], select, k)
            oof[va] = clf.predict_proba(B)[:, 1]
            folds[va] = f
            if collect:
                selected.append(keep)
                contrib_abs.append(np.abs(B * clf.coef_[0][None, :]))
    if collect:
        return oof, folds, selected, contrib_abs
    return oof


def auc_over_seeds(X, y, seeds, **kw) -> list[float]:
    return [float(roc_auc_score(y, fold_isolated_oof(X, y, seed=s, **kw))) for s in seeds]


def permutation_auc_null(X, y, n_perm: int = 200, seed: int = SEED, **kw) -> dict:
    """Global label-permutation null with the same fold-isolated pipeline in every permutation.

    Samples are treated as exchangeable because no donor identifier exists. This
    is an assumption, not a verified property of the cohort.
    """
    y = np.asarray(y).astype(int)
    obs = float(roc_auc_score(y, fold_isolated_oof(X, y, seed=SEED, **kw)))
    rng = np.random.default_rng(seed)
    null = np.array([roc_auc_score(yp, fold_isolated_oof(X, yp, seed=SEED, **kw)) for yp in (rng.permutation(y) for _ in range(n_perm))])
    return {
        "observed_auc": obs,
        "null_mean": float(null.mean()),
        "null_sd": float(null.std(ddof=1)),
        "null_max": float(null.max()),
        "n_permutations": int(n_perm),
        "empirical_p": float((1 + (null >= obs).sum()) / (1 + n_perm)),
        "min_possible_p": float(1 / (1 + n_perm)),
    }


# ----------------------------------------------------------------------------
# Feature association
# ----------------------------------------------------------------------------

def bh_fdr(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(ranked, 1.0)
    return out


def two_group_feature_test(X: np.ndarray, mask_a: np.ndarray, mask_b: np.ndarray) -> pd.DataFrame:
    """Per-feature mean difference (a - b), Mann-Whitney p and BH q."""
    from scipy.stats import mannwhitneyu

    A, B = X[mask_a], X[mask_b]
    with np.errstate(invalid="ignore"):
        p = np.array([mannwhitneyu(A[:, j], B[:, j], alternative="two-sided", method="asymptotic").pvalue for j in range(X.shape[1])])
    p = np.nan_to_num(p, nan=1.0)
    return pd.DataFrame({"delta": A.mean(axis=0) - B.mean(axis=0), "p": p, "q": bh_fdr(p)})


def annotation_flags(feature_meta: pd.DataFrame) -> pd.DataFrame:
    """Flag features whose gene symbol is not a reliable one-to-one annotation."""
    sym = feature_meta["gene_symbol"].astype(str)
    out = pd.DataFrame(index=feature_meta.index)
    out["symbol_is_ensembl_id"] = sym.str.startswith("ENSG")
    out["symbol_duplicated"] = sym.duplicated(keep=False)
    out["clone_based_name"] = sym.str.match(r"^(RP\d+-|CT[ABCD]-|AC\d{6}|AL\d{6}|AP\d{6}|LINC\d+|CTD-)")
    out["unreliable"] = out.any(axis=1)
    return out
