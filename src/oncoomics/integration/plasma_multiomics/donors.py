"""Donor and sample alignment across plasma datasets. Nothing is inferred beyond the evidence passed in."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

ASSAY_SUFFIX = r"-(pico|me|wgs|qia|T|N|PBMC)$"
TIERS = ("confirmed", "pool_level", "probable", "possible", "unmatched", "unidentifiable")


def normalise_gender(v) -> str | None:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    s = str(v).strip().lower()
    return s if s in ("male", "female") else None


def normalise_stage(v) -> str | None:
    """'3A' and '3a' are the same stage; healthy donors have no stage; missing or 'Null' is None."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    s = str(v).strip().lower()
    if s in ("", "null", "nan", "none"):
        return None
    if s.startswith("no stage"):
        return "none"
    return s


def parse_depositor_key(title: str) -> dict:
    """``CRC-PKU-10-pico`` -> key ``CRC-PKU-10``, assay ``pico``. Marks pools and hospital-number keys."""
    t = str(title).strip()
    m = re.search(ASSAY_SUFFIX, t)
    assay = m.group(1) if m else None
    key = re.sub(ASSAY_SUFFIX, "", t)
    g = re.match(r"^([A-Z]+)-", key)
    if "mix" in key:
        kind = "pool"
    elif re.match(r"^[A-Z]+-\d{7}$", key):
        kind = "hospital_number"
    elif re.match(r"^[A-Z]+-PKU-\d+$", key):
        kind = "serial"
    else:
        kind = "other"
    return {"key": key, "assay": assay, "group": g.group(1) if g else None, "kind": kind, "is_pool": kind == "pool"}


def build_sample_table(records: pd.DataFrame) -> pd.DataFrame:
    """Add key, assay, group, kind and normalised metadata. ``records`` needs title, gender, age, stage."""
    parsed = records["title"].map(parse_depositor_key).apply(pd.Series)
    generated = ["key", "assay", "group", "kind", "is_pool"]
    base = records.drop(columns=[c for c in generated if c in records.columns]).reset_index(drop=True)
    out = pd.concat([base, parsed], axis=1)
    out["gender_n"] = out["gender"].map(normalise_gender)
    out["stage_n"] = out["stage"].map(normalise_stage)
    out["age_n"] = pd.to_numeric(out["age"], errors="coerce")
    return out


def key_concordance(table: pd.DataFrame) -> pd.DataFrame:
    """Per key: do all records agree on sex, age and stage after normalisation? Missing values are ignored."""
    def agree(s):
        s = s.dropna()
        return s.nunique() <= 1

    g = table.groupby("key")
    out = g.agg(n_records=("title", "size"), datasets=("dataset", lambda s: sorted(set(s))), group=("group", "first"), kind=("kind", "first"))
    out["sex_agrees"] = g["gender_n"].apply(agree)
    out["age_agrees"] = g["age_n"].apply(agree)
    out["stage_agrees"] = g["stage_n"].apply(agree)
    out["group_agrees"] = g["group"].apply(agree)
    out["concordant"] = out[["sex_agrees", "age_agrees", "stage_agrees", "group_agrees"]].all(axis=1)
    return out


def duplicate_keys_within_dataset(table: pd.DataFrame) -> pd.DataFrame:
    """Keys that appear more than once inside one dataset (replicates or errors)."""
    c = table.groupby(["dataset", "key"]).size()
    return c[c > 1].reset_index(name="n")


def pair_alignment(table: pd.DataFrame, a: str, b: str, study_design_documents_matching: bool, concordance: pd.DataFrame | None = None) -> dict:
    """Donor alignment between two datasets of one table, with an evidence tier per shared key.

    * ``confirmed``: same depositor key, the original study documents that records of this key come
      from one participant's plasma, and sex, age and stage agree. Individuals only.
    * ``pool_level``: same, but the key names a pooled sample, so the match is a pool, not a person.
    * ``probable``: same key and concordant metadata, with no documentation of the matching.
    * ``possible``: only demographics coincide (never counted as a match).
    * ``unmatched``: key present in only one dataset.
    """
    ta, tb = table[table["dataset"] == a], table[table["dataset"] == b]
    conc = concordance if concordance is not None else key_concordance(table)
    ka, kb = set(ta["key"]), set(tb["key"])
    shared = sorted(ka & kb)
    tiers = {}
    for k in shared:
        ok = bool(conc.loc[k, "concordant"])
        pool = bool(conc.loc[k, "kind"] == "pool")
        if not ok:
            tiers[k] = "possible"
        elif pool:
            tiers[k] = "pool_level" if study_design_documents_matching else "probable"
        else:
            tiers[k] = "confirmed" if study_design_documents_matching else "probable"
    counts = pd.Series(tiers).value_counts().to_dict()
    groups = table.drop_duplicates("key").set_index("key")["group"]
    by_group = {t: pd.Series([groups[k] for k, v in tiers.items() if v == t]).value_counts().to_dict() for t in set(tiers.values())}
    return {"a": a, "b": b, "n_a": len(ka), "n_b": len(kb), "shared_keys": len(shared), "tiers": {t: int(counts.get(t, 0)) for t in TIERS},
            "tiers_by_group": by_group, "unmatched_a": len(ka - kb), "unmatched_b": len(kb - ka), "keys": tiers}


def assert_no_donor_overlap(train_keys, test_keys) -> None:
    """Raise if any donor appears on both sides of a split."""
    both = set(train_keys) & set(test_keys)
    if both:
        raise ValueError(f"donor leakage: {len(both)} donor(s) in both partitions, for example {sorted(both)[:3]}")
