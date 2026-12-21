"""Map modality-specific features to genes with a full mapping record. Original identity is always kept."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

CONFIDENCE = ("direct_identifier", "promoter_overlap", "gene_body_overlap", "multiple_genes", "unmapped")


def mapping_record(original_id: str, mapped_entity: str | None, rule: str, annotation_source: str, annotation_version: str, genome_build: str | None,
                   confidence: str, coordinate: str | None = None) -> dict:
    """One row of the mapping table. ``unmapped`` is explicit, never silently dropped."""
    if confidence not in CONFIDENCE:
        raise ValueError(f"unknown mapping confidence {confidence!r}")
    return {"original_feature_id": original_id, "original_coordinate": coordinate, "reference_genome": genome_build, "annotation_source": annotation_source,
            "annotation_version": annotation_version, "mapping_rule": rule, "mapped_entity": mapped_entity, "mapping_confidence": confidence,
            "unmapped": mapped_entity is None}


def genome_compatibility(build_a: str | None, build_b: str | None) -> str:
    """Coordinates can be compared directly only on the same assembly. Anything else needs a liftover that is not done here."""
    if build_a is None or build_b is None:
        return "unknown"
    return "compatible" if build_a == build_b else "liftover_required"


def require_same_build(build_a: str | None, build_b: str | None) -> None:
    if genome_compatibility(build_a, build_b) != "compatible":
        raise ValueError(f"coordinates on {build_a} and {build_b} cannot be compared directly; map both to genes instead")


def normalise_symbol(symbol) -> str | None:
    """Upper-case and trim a gene symbol. No alias resolution is attempted, so renamed genes stay unmatched."""
    if symbol is None or (isinstance(symbol, float) and np.isnan(symbol)):
        return None
    s = str(symbol).strip().upper()
    return s or None


def ensembl_to_symbol(ids: list[str], table: pd.DataFrame, source: str, version: str, genome_build: str) -> pd.DataFrame:
    """Versioned Ensembl gene IDs to symbols using a table with ``gene_id`` and ``gene_symbol`` columns.

    A symbol shared by several Ensembl IDs is marked ``multiple_genes`` because the symbol is then ambiguous.
    """
    t = table.drop_duplicates("gene_id").set_index("gene_id")["gene_symbol"]
    sym = pd.Series(ids).map(t)
    dup = sym.map(sym.value_counts()) > 1
    rows = []
    for gid, s, d in zip(ids, sym, dup):
        s = normalise_symbol(s)
        if s is None:
            rows.append(mapping_record(gid, None, "versioned Ensembl gene ID lookup", source, version, genome_build, "unmapped"))
        else:
            rows.append(mapping_record(gid, s, "versioned Ensembl gene ID lookup", source, version, genome_build, "multiple_genes" if d else "direct_identifier"))
    return pd.DataFrame(rows)


def symbols_direct(symbols: list[str], source: str, version: str, genome_build: str | None, rule: str) -> pd.DataFrame:
    """Features already named by gene symbol (for example promoter or gene-level matrices)."""
    rows = []
    for s in symbols:
        n = normalise_symbol(s)
        rows.append(mapping_record(str(s), n, rule, source, version, genome_build, "direct_identifier" if n else "unmapped"))
    return pd.DataFrame(rows)


def loci_to_gene_records(meta: pd.DataFrame, overlap: pd.DataFrame, id_col: str, source: str, version: str, genome_build: str) -> pd.DataFrame:
    """Turn a locus-by-gene overlap table (gene_body, promoter columns) into mapping records.

    Priority is promoter overlap, then gene body. A locus overlapping several genes keeps all of them in
    ``mapped_entity`` (semicolon separated) and is marked ``multiple_genes``. Overlap is positional only.
    """
    rows = []
    for idx in meta.index:
        coord = f"{meta.at[idx, '#chr']}:{meta.at[idx, 'str']}-{meta.at[idx, 'end']}"
        prom, body = overlap.at[idx, "promoter"], overlap.at[idx, "gene_body"]
        genes = prom or body
        conf = "unmapped" if not genes else ("multiple_genes" if ";" in genes else ("promoter_overlap" if prom else "gene_body_overlap"))
        rule = "promoter (TSS -2000/+500) overlap" if prom else ("gene body overlap" if body else "no overlap")
        rows.append(mapping_record(str(meta.at[idx, id_col]), genes or None, rule, source, version, genome_build, conf, coordinate=coord))
    return pd.DataFrame(rows)


def gene_level_from_features(stats: pd.DataFrame, mapping: pd.DataFrame, feature_col: str = "feature", group_rule: str = "smallest q among features") -> pd.DataFrame:
    """Collapse feature-level statistics to genes. Several features per gene keep the most significant one and a count.

    Features mapped to several genes are not collapsed into any of them; they are reported separately so
    one feature cannot be counted as independent evidence for many genes.
    """
    m = mapping[~mapping["unmapped"] & (mapping["mapping_confidence"] != "multiple_genes")][["original_feature_id", "mapped_entity", "mapping_confidence"]]
    j = stats.merge(m, left_on=feature_col, right_on="original_feature_id", how="inner")
    j = j.sort_values("q").groupby("mapped_entity", as_index=False).agg(
        q=("q", "min"), p=("p", "min"), delta=("delta", "first"), n_features=("q", "size"), mapping_confidence=("mapping_confidence", "first"), best_feature=(feature_col, "first"))
    j["gene_level_rule"] = group_rule
    return j.rename(columns={"mapped_entity": "gene"})
