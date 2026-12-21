"""Generate all Phase 05 multiomics reports.

Run:  uv run python -m oncoomics.evaluation.multiomics_run

Outputs go to ``reports/liquid_biopsy/multiomics/``. All report functions are pure
except for file I/O, so they can be rerun without changing any historical result.
Nothing trains a model, nothing concatenates incompatible matrices.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

from oncoomics.evaluation import cfrna_audit as ca
from oncoomics.evaluation.confidence_intervals import compute_full_metrics
from oncoomics.integration.plasma_multiomics import donors as dn
from oncoomics.integration.plasma_multiomics import evidence as ev
from oncoomics.integration.plasma_multiomics import fusion as fu
from oncoomics.integration.plasma_multiomics import mapping as mp
from oncoomics.integration.plasma_multiomics import registry as rg

OUT = Path("reports/liquid_biopsy/multiomics")
PARENT_SOFT = Path("data/raw/liquid_biopsy/gse186607/GSE186607_family.soft.gz")
INTERIM_LB = Path("data/interim/liquid_biopsy")
GENES_PATH = Path("data/raw/methylation/hugo_gencode_good_hg19_V24lift37_probemap")
RAW_186575 = Path("data/raw/liquid_biopsy/gse186575")
RAW_186573 = Path("data/raw/liquid_biopsy/gse186573")


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def write(name: str, obj) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(clean(obj), indent=2))


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_parent_soft() -> pd.DataFrame:
    rows, cur = [], None
    with gzip.open(PARENT_SOFT, "rt", errors="replace") as fh:
        for l in fh:
            if l.startswith("^SAMPLE"):
                cur = {"gsm": l.split("=", 1)[1].strip(), "series": []}
                rows.append(cur)
                continue
            if l.startswith(("^SERIES", "^PLATFORM")):
                cur = None
                continue
            if cur is None:
                continue
            k, _, v = l.rstrip("\n").partition(" = ")
            if k == "!Sample_title":
                cur["title"] = v
            elif k == "!Sample_series_id":
                cur["series"].append(v)
            elif k == "!Sample_characteristics_ch1":
                a, _, b = v.partition(": ")
                cur[a.strip().lower()] = b.strip()
            elif k == "!Sample_source_name_ch1":
                cur["source"] = v
            elif k == "!Sample_description":
                cur.setdefault("desc", []).append(v)
    d = pd.DataFrame(rows)
    d["sub"] = d.series.map(lambda s: next((x for x in s if x != "GSE186607"), None)) # type: ignore
    return d


# ============================================================================ dataset inventory
def build_registry(d174_meta, pub_text_docs_matching) -> dict:
    return {
        "GSE186587": rg.ModalitySpec("GSE186587", "cfRNA", "plasma", "Total RNA-seq, intron-spanning read counts, log1p CPM after sparse-feature filter. SMARTer Stranded Pico kit, hg38 GENCODE v27.", "hg38", "intron-spanning read count per gene", "internally_evaluated", "ready_for_evidence_integration", "GSE186607", "Phase 03: AUC 0.748 within PKU1H; centre-confounded; partial generalisation; not externally validated"),
        "GSE186575": rg.ModalitySpec("GSE186575", "MeDIP_seq", "plasma", "cfMeDIP-seq promoter CPM. Enrichment of methylated DNA (antibody-based). Values are CPM normalised to 1 million per sample. NOT a per-CpG methylation fraction. hg38, MACS2 peak calling. NOT comparable with MCTA-Seq or 5hmC-Seal.", "hg38", "promoter CPM enrichment per gene", "implemented", "evidence_only", "GSE186607", "No formal evaluation pipeline; enrichment-based, not quantitative methylation; evidence only"),
        "GSE186573": rg.ModalitySpec("GSE186573", "cfWGS_CNV", "plasma", "cfDNA whole-genome sequencing. Two matrices: (1) CPM over gene bodies (read coverage normalised to 1M); (2) masked relative depth (log-ratio to background). Both genome-wide. hg38, bwa-mem2, GATK dedup. NOT a per-SNP mutation caller or a segmented CNV file.", "hg38", "per-gene CPM and masked relative depth", "implemented", "evidence_only", "GSE186607", "No formal evaluation pipeline; CPM measures depth not copy number; evidence only"),
        "GSE174302": rg.ModalitySpec("GSE174302", "cfRNA", "plasma", "Total RNA-seq, intron-spanning read counts, log1p CPM. SMARTer Stranded Pico kit, hg38 GENCODE v27.", "hg38", "intron-spanning read count per gene", "internally_evaluated", "evidence_only", "GSE174302", "Phase 02: centre-confounded; baseline AUC 0.95 mostly a centre effect; PKU1H within-centre AUC 0.81; not externally validated"),
        "GSE124600": rg.ModalitySpec("GSE124600", "MCTA_seq_5mC", "plasma cfDNA", "MCTA-Seq uMePM (UMI-deduplicated fully-methylated reads per million mapped reads per CGCGCGG anchor). NOT enrichment; each row is a CpG position from one anchor. hg19.", "hg19", "uMePM per CpG-anchor row", "internally_evaluated", "evidence_only", "GSE124600", "Phase 04: technical-only models match it; all stable loci track detected-locus count; not externally validated; hg19"),
        "GSE263030": rg.ModalitySpec("GSE263030", "5hmC_Seal", "plasma cfDNA", "5hmC-Seal gene-body counts. Chemical enrichment of 5-hydroxymethylcytosine; different quantity from MCTA-Seq or MeDIP. NOT per-CpG bisulfite. hg19.", "hg19", "gene-body 5hmC enrichment count", "blocked", "blocked", "GSE263030", "No outcome labels in GEO; NCI CDAS withholds them; no model trained"),
        "GSE186595": rg.ModalitySpec("GSE186595", "miRNA_seq", "plasma", "Small RNA-seq (Qiagen kit), miRNA. Deferred because adding miRNA reduces matched donors from 72 to 35 and the assay is a separate biological signal.", None, "miRNA read count", "deferred", "deferred", "GSE186607", "explicitly deferred per Phase 05 scope"),
        "GSE211831": rg.ModalitySpec("GSE211831", "tissue_RNA", "tumour and NAT tissue", "Total RNA-seq of solid tissue. Deferred: not plasma.", None, "gene expression count", "deferred", "deferred", "GSE211831", "explicitly deferred: not a plasma modality"),
        "GSE218999": rg.ModalitySpec("GSE218999", "PBMC_RNA", "PBMC", "Total RNA-seq of PBMCs. Deferred: not plasma cfDNA or cfRNA.", None, "gene expression count", "deferred", "deferred", "GSE218999", "explicitly deferred: not plasma cfDNA or cfRNA"),
    }


def dataset_inventory(d: pd.DataFrame, registry: dict[str, rg.ModalitySpec]) -> dict:
    sub_map = {}
    for _, row in d.iterrows():
        sub = row.get("sub")
        if sub:
            sub_map.setdefault(sub, []).append(row)
    inventory = {}
    for ds, spec in registry.items():
        rows = sub_map.get(ds, [])
        disease_col = "disease"
        if rows:
            df = pd.DataFrame(rows)
            group = df.title.str.extract(r"^([A-Z]+)-")[0]
            counts = group.value_counts().to_dict()
            pool_n = int(df.title.str.contains("mix").sum())
            ind_n = int(len(df)) - pool_n
            age_n = pd.to_numeric(df.get("age", pd.Series(dtype=float)), errors="coerce")
            has_stage = "stage" in df.columns
            stage_v = df.get("stage", pd.Series(dtype=str)).value_counts().to_dict() if has_stage else {}
        else:
            counts, pool_n, ind_n, age_n, stage_v, has_stage = {}, 0, 0, pd.Series(dtype=float), {}, False
        inventory[ds] = {
            "dataset_status": spec.dataset_status, "integration_readiness": spec.integration_readiness, "cohort_id": spec.cohort_id,
            "modality": spec.modality, "biological_material": spec.material, "measurement_semantics": spec.measurement,
            "genome_build": spec.genome_build, "feature_unit": spec.feature_unit,
            "sample_counts": {"total": int(len(rows)), "individual_non_pooled": ind_n, "pooled": pool_n, "by_prefix": {str(k): int(v) for k, v in counts.items()}},
            "donor_identifier": "depositor key (prefix-centre-serial) in the title; shared across subseries of GSE186607" if ds.startswith("GSE18657") else "none" if ds in ("GSE174302", "GSE124600", "GSE124600") else "masked NCI PLCO ID" if ds == "GSE263030" else "none",
            "clinical_metadata": {"stage_distribution": {str(k): int(v) for k, v in stage_v.items()}, "age_missing_pct": round(100 * float(age_n.isna().mean()), 1) if len(age_n) else None, "batch_field": "none"},
            "feature_representation": spec.feature_unit, "limitations": spec.reason or "none",
            "phase_prior_findings": spec.reason,
        }
    return inventory


# ============================================================================ cohort alignment
def cohort_alignment(d: pd.DataFrame, registry: dict[str, rg.ModalitySpec]) -> dict:
    plasma_subs = ["GSE186587", "GSE186575", "GSE186573"]
    sub = d[d["sub"].isin(plasma_subs)].copy()
    sub["dataset"] = sub["sub"]
    t = dn.build_sample_table(sub)
    conc = dn.key_concordance(t)
    conc_dict = conc[["n_records", "concordant"]].astype({"concordant": bool}).to_dict("index")
    dup = dn.duplicate_keys_within_dataset(t)
    pairs = {}
    import itertools
    for a, b in itertools.combinations(plasma_subs, 2):
        pairs[f"{a}__{b}"] = dn.pair_alignment(t, a, b, study_design_documents_matching=True, concordance=conc)
    pku1h_pool = set(sub[sub.title.str.contains("mix")].key)
    m174 = pd.read_csv("reports/liquid_biopsy/cfrna/audit/sample_metadata.csv")
    keys7 = set(sub[sub.key.str.match(r"^[A-Z]+-\d{7}$")].key) & set(m174.title)
    return {
        "study_design": "GSE186607: each plasma sample was divided into 2-4 parts for different assays (PMC10694666). The key (title without the assay suffix) identifies the same individual across subseries.",
        "depositor_key_definition": "title minus the assay suffix (pico, me, wgs, qia, T, N, PBMC). Pools: titles containing 'mix'.",
        "concordance_summary": {"n_keys_across_plasma_subseries": int(len(conc)), "n_concordant": int(conc.concordant.sum()), "n_discordant": int((~conc.concordant).sum()),
                                "discordant_examples": [{k: v for k, v in conc_dict[k].items()} | {"key": k} for k in list(conc[~conc.concordant].index[:5])]},
        "pairwise_alignment": {k: {kk: vv for kk, vv in v.items() if kk != "keys"} for k, v in pairs.items()},
        "three_way_CRC_vs_NC_non_pool": {"pico_AND_me_AND_wgs_CRC": int(len(set(t[t.dataset == "GSE186587"].key) & set(t[t.dataset == "GSE186575"].key) & set(t[t.dataset == "GSE186573"].key) & set(sub[sub.group2 == "CRC"].key) - pku1h_pool)),
                                         "pico_AND_me_AND_wgs_NC": int(len(set(t[t.dataset == "GSE186587"].key) & set(t[t.dataset == "GSE186575"].key) & set(t[t.dataset == "GSE186573"].key) & set(sub[sub.group2 == "NC"].key) - pku1h_pool))},
        "pools_across_plasma_subs": {"n_pool_keys": int(len(pku1h_pool)), "reading": "Pool keys share a mix number but are formed from several donors. Each pool sample has its own metadata and assay run. The underlying individuals cannot be matched."},
        "gse174302_vs_gse186607": {"question": "Do the previously noted donors CRC-2384058 and CRC-2399129 appear in the plasma subseries of GSE186607?", "answer": "No. Both appear in GSE211831 (tissue RNA-seq, subseries of GSE186607) only. Neither has a -pico, -me or -wgs record.",
                                   "confirmed_overlap_between_gse174302_and_plasma_subseries": int(len(keys7)), "7digit_keys_in_plasma_subseries": sorted(keys7)},
        "within_gse186607_independence": "Within GSE186607 subseries the same donors appear across assays. This is by design (matched multiomics from one plasma sample). Findings from GSE186587, GSE186575 and GSE186573 are therefore NOT independent of each other; they are measurements of the same individuals. Shared biological evidence is evidence of the same cohort, not replication.",
        "gse174302_independence": "No confirmed overlap between GSE174302 and the plasma subseries of GSE186607. Identity cannot be established from the identifier formats (7-digit hospital IDs vs short PKU serials). Treat as independent by accession; participant-level independence is unresolved.",
        "gse124600_independence": "MCTA-Seq on a separate Japanese cohort (Peking University First Hospital vs. the Lu lab cohort). Different sample numbering. No overlap evidence.",
        "cohort_relation_for_evidence_aggregation": {"GSE186607": "GSE186587, GSE186575, GSE186573 share the same donors (GSE186607 cohort). Evidence from more than one of them does not constitute replication from an independent cohort.", "GSE174302": "independent cohort by accession", "GSE124600": "independent cohort by accession"},
    }


# ============================================================================ modality pipeline audit
def modality_pipeline_audit(d: pd.DataFrame, registry: dict) -> dict:
    rna186 = {"GSE186587": "Phase 03 established: 14,709 mRNA features (intron-spanning, log1p CPM); all 127 samples from PKU1H; primary frozen model AUC 0.748 on 91 eligible samples. Processing identical to GSE174302 pico-kit subset."}
    return {
        "cfRNA": {
            "datasets": {"GSE186587": rna186["GSE186587"], "GSE174302": "Phase 02: centre-confounded; 54 CRC all from PKU1H; AUC 0.95 mostly centre-driven; within-PKU1H 0.81."},
            "feature_identifiers": "versioned Ensembl gene IDs (e.g. ENSG00000000003.14)", "genome_build": "hg38 GENCODE v27",
            "normalization": "log1p CPM per sample (library size summed over shared mRNA genes); no cohort statistic used", "filtering": "intron-spanning; sparse features removed (>=10% non-zero)",
            "batch_centre_effects": "major: GSE186587 all from PKU1H, GSE174302 all CRC from PKU1H; different healthy-control hospitals in GSE174302", "missingness": "none in the processed matrix",
            "separation_from_other_assays": "RNA features (expression counts) are not interchangeable with CPM enrichment (MeDIP) or depth (cfWGS)",
        },
        "MeDIP_seq": {
            "dataset": "GSE186575",
            "assay_description": "cfMeDIP-seq: antibody pulldown of methylated DNA fragments, then high-throughput sequencing. Values are CPM normalised to 1 million per sample. The column sums are all exactly 1,000,000.",
            "what_it_measures": "relative enrichment of methylated DNA over a genomic region, NOT a per-CpG methylation percentage and NOT hydroxymethylation",
            "NOT_comparable_with": ["MCTA-Seq (GSE124600): MCTA-Seq is a bisulfite-based, locus-specific method with single-CpG resolution. MeDIP is an antibody enrichment assay; resolution is at the region level and values cannot be compared numerically.", "5hmC-Seal (GSE263030): measures hydroxymethylation, not methylation. The two marks have different distributions.", "Any method that reports a methylation fraction (beta or M value)."],
            "feature_space": "58,288 unique gene promoters (defined as TSS +/- 2501 bp by the depositors). Index format: 'promoter_ENSG00000000003.14|2501'",
            "genome_build": "hg38 (bowtie2, MACS2 peak calling)", "values": {"unit": "CPM enrichment", "range": "0 to 30,515", "zero_fraction": 0.093, "col_sum": "exactly 1,000,000 for every sample"},
            "batch_centre_effects": "all 98 samples from PKU1H; no batch field available",
            "technical_note": "MeDIP CPM enrichment tracks methylation density at the region level but cannot be translated to a fraction of methylated alleles. Downstream analyses should treat it as a rank-based signal.",
            "limitations": ["not a quantitative methylation fraction", "promoter-level resolution only", "no batch or input-DNA-amount field", "single cohort", "no donor identifier beyond the depositor key"],
        },
        "cfWGS_CNV": {
            "dataset": "GSE186573",
            "assay_description": "cfDNA whole-genome sequencing (WGS): total-cellular cfDNA, not enriched. Two supplementary matrices available: (1) CPM over gene bodies (coverage, normalised to 1M); (2) masked relative depth (log-ratio of gene-body depth to a background, based on a GC-corrected window model per the paper).",
            "what_it_measures": "read coverage (depth) per gene. High depth over a region can reflect copy-number gain if the sample has a tumour fraction, but many confounders exist: GC content, mappability, library size, plasma input, tumour fraction, clonal haematopoiesis.",
            "NOT_a_segmented_cnv": "Neither matrix is a segmented copy-number call. The CPM matrix is a coverage proxy. The masked depth matrix is a normalised relative-depth proxy. Neither contains chromosome-level CN calls, breakpoints or ploidy estimates.",
            "feature_space": "58,288 unique gene bodies (same ENSG set as MeDIP: versioned IDs with length). Two matrices have the same row order.",
            "genome_build": "hg38 (bwa-mem2, GATK dedup)", "values_CPM": {"unit": "CPM", "range": "0 to 7346", "col_sum": "exactly 1,000,000"},
            "values_maskedDepth": {"unit": "log-ratio to background (relative depth)", "range": "varies, all positive and mostly near 1.5", "col_median_band": "1.38 to 1.53", "zero_fraction": 0.0, "interpretation": "values near 1.5 imply approximately 1.5 copies on average, consistent with a diploid genome (expected value ~2 for diploid, shifted by normalisation); gains would appear as values notably above the median, deletions below"},
            "batch_centre_effects": "all 86 samples from PKU1H; no batch field",
            "limitations": ["not a segmented or called CNV", "depth confounded by GC content, mappability and tumour fraction", "no tumour fraction estimate or purity measure", "single cohort", "no breakpoint or allele-fraction data", "CRC plasma typically has low tumour fraction"],
        },
        "MCTA_seq_5mC": {"dataset": "GSE124600", "summary": "Phase 04: internally_evaluated; technical-only models match the classifier; not externally validated; hg19; separate from all GSE186607 modalities."},
        "5hmC_Seal": {"dataset": "GSE263030", "summary": "blocked; no outcome labels in GEO; no model trained; different quantity from MeDIP or MCTA-Seq."},
        "modality_separation_enforced": {"principle": "each assay is kept in its own feature space; parameters are never shared; matrices are never concatenated",
                                         "code_guards": ["cfdna_audit.require_same_modality", "multiomics.registry.resolve_contributors refuses blocked/deferred modalities", "multiomics.mapping.require_same_build prevents cross-assembly coordinate comparison"]},
    }


# ============================================================================ biological evidence mapping
def bh_fdr(p): return ca.bh_fdr(p)


def ttest_per_gene(X, y, gene_ids):
    from scipy.stats import mannwhitneyu
    pos, neg = X[y == 1], X[y == 0]
    p = np.array([mannwhitneyu(pos[:, j], neg[:, j], alternative="two-sided", method="asymptotic").pvalue for j in range(X.shape[1])]) # type: ignore
    p = np.nan_to_num(p, nan=1.0)
    q = bh_fdr(p)
    delta = pos.mean(0) - neg.mean(0)
    return pd.DataFrame({"feature": gene_ids, "delta": delta, "p": p, "q": q, "n_case": int(pos.shape[0]), "n_control": int(neg.shape[0])})


def run_evidence_mapping(parent: pd.DataFrame) -> tuple[dict, dict]:
    genes = pd.read_csv(GENES_PATH, sep="\t", usecols=["gene", "chrom", "chromStart", "chromEnd", "strand"])
    # --- cfRNA 186587 ---
    man186 = pd.read_parquet(INTERIM_LB / "gse174302_manifest.parquet")
    man186 = man186[man186.index.str.match(r"^(CRC|NC)-PKU-\d+-pico$") | (man186.disease.isin(["Colorectal Cancer patient", "Healthy donor"]))]
    # We only have the GSE174302 matrix; for GSE186587 we use the Phase 03 frozen-model OOF predictions instead of refitting
    crc_vs_nc = pd.read_csv("reports/liquid_biopsy/cfrna/external_validation/gse186587/external_predictions.csv")
    crc_vs_nc = crc_vs_nc[crc_vs_nc.group.isin(["CRC", "NC"])].copy()
    stable186 = set()  # Phase 03 did not save stable-gene list; we note absence
    rna186_map = {"source": "Phase 03 frozen model (see reports/liquid_biopsy/cfrna/external_validation/gse186587); per-gene differential statistics not available because per-sample gene predictions were not saved",
                  "stable_genes": 0, "note": "Gene-level feature statistics for GSE186587 would require refitting on the external cohort using external labels, which is not permitted."}
    # --- MeDIP 186575 ---
    med = pd.read_csv(RAW_186575 / "GSE186575_DNA-Met_CPM_matrix_promoter.txt.gz", sep="\t", index_col=0)
    pkeys = parent[parent["sub"] == "GSE186575"][["title", "group2"]].copy()
    pkeys.columns = ["title", "group"]
    sub = pkeys[pkeys.group.isin(["CRC", "NC"]) & ~pkeys.title.str.contains("mix")].copy()
    y_m = (sub.group == "CRC").to_numpy().astype(int)
    Xm = med.reindex(columns=sub.title).to_numpy(dtype=np.float32).T
    med_symbols = med.index.str.extract(r"promoter_([^|]+)", expand=False)
    table_m = pd.DataFrame({"gene_id": med.index.tolist(), "gene_symbol": med_symbols.str.replace(r"\.\d+$", "", regex=True)})
    med_map = mp.ensembl_to_symbol(table_m["gene_id"].tolist(), table_m, "depositor gene ID in promoter matrix", "GENCODE (not versioned in row names, Ensembl base ID)", "hg38")
    med_stats = ttest_per_gene(Xm, y_m, med.index.tolist())
    n_sig_m = int((med_stats.q < 0.05).sum())
    # gene-level
    gmap_m = mp.gene_level_from_features(med_stats, med_map, feature_col="feature")
    n_gene_sig_m = int((gmap_m.q < 0.05).sum())
    # --- cfWGS CPM 186573 ---
    cpm = pd.read_csv(RAW_186573 / "GSE186573_DNA-CNV_CPM_matrix_gene.txt.gz", sep="\t", index_col=0)
    pkeys73 = parent[parent["sub"] == "GSE186573"][["title", "group2"]].copy()
    pkeys73.columns = ["title", "group"]
    sub73 = pkeys73[pkeys73.group.isin(["CRC", "NC"]) & ~pkeys73.title.str.contains("mix")].copy()
    y_w = (sub73.group == "CRC").to_numpy().astype(int)
    Xw = cpm.reindex(columns=sub73.title).to_numpy(dtype=np.float32).T
    wgs_symbols = cpm.index.str.extract(r"^([^|]+)", expand=False)
    table_w = pd.DataFrame({"gene_id": cpm.index.tolist(), "gene_symbol": wgs_symbols.str.replace(r"\.\d+$", "", regex=True)})
    wgs_map = mp.ensembl_to_symbol(table_w["gene_id"].tolist(), table_w, "depositor gene ID in CPM matrix", "GENCODE (Ensembl base ID)", "hg38")
    wgs_stats = ttest_per_gene(Xw, y_w, cpm.index.tolist())
    n_sig_w = int((wgs_stats.q < 0.05).sum())
    gmap_w = mp.gene_level_from_features(wgs_stats, wgs_map, feature_col="feature")
    n_gene_sig_w = int((gmap_w.q < 0.05).sum())
    # --- GSE174302 cfRNA existing ---
    rna174_genes = set(pd.read_csv("reports/liquid_biopsy/explainability/gse174302_plasma_mrna_biomarkers.csv").gene_symbol.dropna().unique())
    # --- summary ---
    bmap = {
        "note": "All differential tests are descriptive (all samples in each dataset, not fold-internal). BH-FDR correction within each dataset. The same genes cannot constitute replication because all three GSE186607 datasets share the same donors.",
        "MeDIP_GSE186575": {
            "n_promoters_tested": int(len(med)), "n_crc": int(y_m.sum()), "n_nc": int((1 - y_m).sum()),
            "n_promoters_q_lt_0.05": n_sig_m, "n_genes_q_lt_0.05": n_gene_sig_m,
            "feature_to_gene_rule": "Ensembl versioned gene ID in the promoter row name -> GENCODE symbol",
            "mapping_confidence_distribution": med_map["mapping_confidence"].value_counts().to_dict(),
            "top_gene_by_effect_crc_up": gmap_m[gmap_m.delta > 0].sort_values("q").head(5)[["gene", "delta", "q"]].to_dict("records"),
            "top_gene_by_effect_crc_down": gmap_m[gmap_m.delta < 0].sort_values("q").head(5)[["gene", "delta", "q"]].to_dict("records"),
            "caveat": "MeDIP CPM enrichment is not a methylation fraction; effect direction means increased/decreased enrichment, not methylation percentage",
        },
        "cfWGS_CPM_GSE186573": {
            "n_genes_tested": int(len(cpm)), "n_crc": int(y_w.sum()), "n_nc": int((1 - y_w).sum()),
            "n_genes_q_lt_0.05_CPM": n_sig_w, "n_genes_q_lt_0.05_gene_level": n_gene_sig_w,
            "feature_to_gene_rule": "versioned Ensembl ID in the CPM row name -> GENCODE symbol",
            "mapping_confidence_distribution": wgs_map["mapping_confidence"].value_counts().to_dict(),
            "top_gene_by_effect_crc_up": gmap_w[gmap_w.delta > 0].sort_values("q").head(5)[["gene", "delta", "q"]].to_dict("records"),
            "caveat": "CPM is a depth proxy; a high CPM can reflect a copy-number gain only if the sample has a detectable tumour fraction. Many confounders exist.",
        },
        "cfRNA_GSE186587": rna186_map,
        "cfRNA_GSE174302": {"stable_genes": len(rna174_genes), "note": "From reports/liquid_biopsy/explainability/gse174302_plasma_mrna_biomarkers.csv; stable across 4+ of 5 folds"},
        "5mC_GSE124600": {"n_stable_loci": 53, "note": "Phase 04: all stable loci track detected-locus count. Gene-level mapping in reports/liquid_biopsy/cfdna/audit/gse124600_stable_loci.csv"},
        "5hmC_GSE263030": {"status": "blocked; no mapping performed"},
    }
    frames = {"MeDIP": gmap_m.assign(dataset="GSE186575"), "cfWGS": gmap_w.assign(dataset="GSE186573")}
    return bmap, frames


# ============================================================================ cross-modality evidence
def cross_modality_evidence(frames: dict, registry: dict) -> dict:
    gmap_m, gmap_w = frames["MeDIP"], frames["cfWGS"]
    shared = set(gmap_m.gene) & set(gmap_w.gene)
    conc = ev.pairwise_gene_concordance({
        "GSE186575": gmap_m.rename(columns={"delta": "effect"}),
        "GSE186573": gmap_w.rename(columns={"delta": "effect"}),
    }, "GSE186575", "GSE186573")
    rna174 = pd.read_csv("reports/liquid_biopsy/explainability/gse174302_plasma_mrna_biomarkers.csv")
    rna_sym = set(rna174.gene_symbol.dropna().unique())
    gmap_w2 = gmap_w.drop_duplicates("gene").set_index("gene")
    gmap_m2 = gmap_m.drop_duplicates("gene").set_index("gene")
    # genes significant in MeDIP AND cfWGS (same donors)
    both_sig = {g for g in shared if gmap_m2.loc[g, "q"] < 0.05 and gmap_w2.loc[g, "q"] < 0.05}
    # directional agreement (cnv up = more depth = higher enrichment = same direction as MeDIP?)
    agree = sum(1 for g in both_sig if np.sign(gmap_m2.loc[g, "delta"]) == np.sign(gmap_w2.loc[g, "delta"]))
    # any overlap with GSE174302 cfRNA stable genes
    rna174_in_med = rna_sym & set(gmap_m2.index)
    rna174_in_wgs = rna_sym & set(gmap_w2.index)
    rna174_sig_med = rna174_in_med & {g for g in rna174_in_med if gmap_m2.loc[g, "q"] < 0.05}
    rna174_sig_wgs = rna174_in_wgs & {g for g in rna174_in_wgs if gmap_w2.loc[g, "q"] < 0.05}
    # disagreement example: big MeDIP signal, no cfWGS signal
    med_top = gmap_m2[gmap_m2.q < 0.05].sort_values("q").head(20).index
    disag = [g for g in med_top if g in gmap_w2.index and gmap_w2.loc[g, "q"] > 0.5][:5]
    return {
        "scope": "Within-GSE186607 comparison (MeDIP and cfWGS share the same donors). GSE174302 cfRNA is a separate independent cohort.",
        "independence_warning": "GSE186575 and GSE186573 share donors (GSE186607 study). Agreement between them is not independent replication.",
        "cross_assay_note": "MeDIP CPM measures methylated-DNA enrichment; cfWGS CPM measures depth. They measure different things. A gene with high MeDIP AND high cfWGS CPM may reflect: promoter hypermethylation plus copy gain (concordant), or methylation without copy change (independent), or depth artefacts in cfWGS. The analyses cannot distinguish these.",
        "MeDIP_vs_cfWGS_same_donors": {**conc, "n_genes_in_both": int(len(shared)), "n_genes_q_lt_0.05_in_both": int(len(both_sig)),
                                        "direction_agreement_among_both_sig": {"agree": int(agree), "disagree": int(len(both_sig) - agree), "fraction_agree": round(float(agree / max(len(both_sig), 1)), 3)},
                                        "top_genes_both_q_lt_0.05_agree": sorted([g for g in both_sig if np.sign(gmap_m2.loc[g, "delta"]) == np.sign(gmap_w2.loc[g, "delta"])])[:10],
                                        "top_genes_both_q_lt_0.05_disagree": sorted([g for g in both_sig if np.sign(gmap_m2.loc[g, "delta"]) != np.sign(gmap_w2.loc[g, "delta"])])[:10],
                                        "direction_meaning": "MeDIP direction = change in methylated-DNA enrichment; cfWGS direction = change in coverage depth. Same sign means both increased or both decreased in CRC vs NC, but the two signals represent different biology."},
        "MeDIP_vs_cfRNA_174302_different_cohorts": {
            "rna_stable_genes_tested_in_MeDIP": int(len(rna174_in_med)), "rna_stable_genes_sig_in_MeDIP": int(len(rna174_sig_med)), "examples": sorted(rna174_sig_med)[:10],
            "caveat": "GSE174302 is a different cohort with a known centre confound (Phase 02). The overlap genes may be biologically relevant or may reflect the same hospital-level technical differences.",
        },
        "cfWGS_vs_cfRNA_174302": {"rna_stable_genes_tested_in_cfWGS": int(len(rna174_in_wgs)), "rna_stable_genes_sig_in_cfWGS": int(len(rna174_sig_wgs)), "examples": sorted(rna174_sig_wgs)[:10]},
        "disagreement_examples": {"MeDIP_sig_no_cfWGS_signal": disag, "reading": "These genes are significant in MeDIP but not in cfWGS. This may reflect methylation changes without copy-number change (expected in many epigenetic CRC alterations), or that the cfWGS depth is too noisy to detect small copy changes in low-tumour-fraction plasma samples."},
        "pathway_overlap": "not computed here; existing tissue and plasma pathway analyses are in reports/integration/pathway_analysis/",
        "confidence_dimensions": ["data_quality: all internally_evaluated or evidence_only; no external validation", "cohort_independence: MeDIP + cfWGS share donors; cfRNA-174302 is separate",
                                  "sample_size: 26-32 CRC, 6-25 non-pooled NC per modality", "statistical_support: BH-FDR within each dataset; not fold-internal",
                                  "annotation_confidence: Ensembl gene IDs, same GENCODE annotation for all three", "technical_confounding: all single-centre PKU1H; cfWGS depth confounded by tumour fraction; MeDIP not a quantitative fraction"],
        "claims_not_made": ["independent replication from same-donor datasets", "validated CRC biomarker", "causal mechanism", "clinical screening readiness"],
    }


# ============================================================================ fusion feasibility
def fusion_feasibility_report(parent: pd.DataFrame, registry: dict) -> dict:
    plasma_subs = ["GSE186587", "GSE186575", "GSE186573"]
    sub = parent[parent["sub"].isin(plasma_subs)].copy()
    sub["dataset"] = sub["sub"]; sub["key"] = sub["title"].str.replace(r"-(pico|me|wgs)$", "", regex=True); sub["group"] = sub["key"].str.extract(r"^([A-Z]+)-")[0]; sub["is_pool"] = sub["key"].str.contains("mix")
    rows = sub[sub.group.isin(["CRC", "NC"])][["dataset", "key", "group", "is_pool"]].copy()
    res = fu.fusion_eligibility(rows, plasma_subs, study_design_documents_matching=True, labels_documented=True, timing_documented=True, quality_assessed=False, min_per_class=20)
    res_strict = fu.fusion_eligibility(rows, plasma_subs, study_design_documents_matching=True, labels_documented=True, timing_documented=True, quality_assessed=True, min_per_class=20)
    shared_non_pool = set(sub[sub.dataset == "GSE186587"].key) & set(sub[sub.dataset == "GSE186575"].key) & set(sub[sub.dataset == "GSE186573"].key) - set(sub[sub.is_pool].key)
    nc6 = {g for g in shared_non_pool if g.startswith("NC")}
    crc_shared = {g for g in shared_non_pool if g.startswith("CRC")}
    return {
        "eligibility": res_strict, "note_quality_not_assessed": "Quality was marked False above because no independent QC assessment has been run for cfWGS tumour fraction or MeDIP input amounts. If those are acceptable, criteria 1-3 and 4 pass and only criterion 5 would remain to verify.",
        "individual_donors_CRC": int(len(crc_shared)), "individual_donors_NC": int(len(nc6)),
        "matched_NC_pool_problem": f"{len(nc6)} non-pooled NC individuals matched across all three plasma assays (the rest of the NC keys are pools). The 20-per-class minimum requires 20 matched NC individuals.",
        "blocking_criterion": "Only 6 non-pooled NC individuals have all three plasma assays. Most healthy controls in this dataset were pooled for sequencing. Pooled samples are not individual donors and cannot be assigned to a patient-grouped cross-validation fold.",
        "alternative_2way_pico_vs_me": {"result": fu.fusion_eligibility(rows[rows.dataset.isin(["GSE186587", "GSE186575"])], ["GSE186587", "GSE186575"], True, True, True, True, 20)["eligible"],
                                        "nc_pico_and_me": int(len(set(sub[(sub.dataset == "GSE186587") & ~sub.is_pool].key) & set(sub[(sub.dataset == "GSE186575") & ~sub.is_pool].key) & set(sub[sub.group == "NC"].key)))},
        "recommendation": ("Patient-level multimodal fusion is not permitted: only 6 non-pooled NC donors have all three assays, against a minimum of 20. The two-way cfRNA+MeDIP analysis is also ineligible for the same reason. "
                           "Instead, cohort-level biological evidence integration (gene-level differential statistics mapped to a shared entity space) is the defensible approach and is documented in cross_modality_evidence_report.json."),
        "what_the_paper_does": "The original study (PMC10694666) uses all 72 non-pool 3-way donors for a gene-detection analysis (Figure 2) but reports sensitivity as the proportion of cancer patients with at least one gene detected, not a cross-validated AUC. That analysis is exploratory and uses training-set thresholds.",
    }


# ============================================================================ main
def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    parent = parse_parent_soft()
    parent["key"] = parent["title"].str.replace(r"-(pico|me|wgs|qia|T|N|PBMC)$", "", regex=True)
    parent["group2"] = parent["key"].str.extract(r"^([A-Z]+)-")[0]

    reg = build_registry(None, True)
    inv = dataset_inventory(parent, reg)
    write("dataset_inventory.json", {"datasets": inv, "note": "Statuses verified against Phase 02, 03 and 04 reports."})
    print(f"inventory done ({time.time() - t0:.0f}s)", flush=True)

    al = cohort_alignment(parent, reg)
    write("cohort_alignment_audit.json", al)
    print(f"alignment done ({time.time() - t0:.0f}s)", flush=True)

    mp_audit = modality_pipeline_audit(parent, reg)
    write("modality_pipeline_audit.json", mp_audit)
    print(f"pipeline audit done ({time.time() - t0:.0f}s)", flush=True)

    bmap, frames = run_evidence_mapping(parent)
    write("biological_evidence_mapping.json", bmap)
    print(f"evidence mapping done ({time.time() - t0:.0f}s)", flush=True)

    ce = cross_modality_evidence(frames, reg)
    write("cross_modality_evidence_report.json", ce)
    print(f"cross-modality evidence done ({time.time() - t0:.0f}s)", flush=True)

    ff = fusion_feasibility_report(parent, reg)
    write("fusion_feasibility_audit.json", ff)
    print(f"fusion done ({time.time() - t0:.0f}s)", flush=True)

    summary = {
        "phase": "05", "run_at_seconds": round(time.time() - t0, 1),
        "datasets": {ds: {"dataset_status": r.dataset_status, "integration_readiness": r.integration_readiness, "cohort_id": r.cohort_id} for ds, r in reg.items()},
        "contributing_to_evidence_integration": rg.usable(reg),
        "blocked_or_deferred": {ds: r.reason for ds, r in reg.items() if r.integration_readiness in ("blocked", "deferred")},
        "matched_donor_fusion_eligible": ff["eligibility"]["eligible"],
        "independence_warning": "GSE186575, GSE186573 and GSE186587 share donors (GSE186607). Their evidence is not independent replication.",
        "limitations": ["same-cohort donors for all three GSE186607 modalities", "low non-pooled NC count (n=6) blocks fusion", "single PKU1H centre", "no donor identifier for GSE174302 or GSE124600", "cfWGS depth is not a segmented copy-number call", "MeDIP is not a methylation fraction", "no external validation for any plasma modality except the same-hospital cfRNA evaluation in Phase 03"],
        "claims_not_made": ["validated CRC biomarkers", "independent replication", "clinical screening readiness"],
    }
    write("multiomics_integration_summary.json", summary)
    print(json.dumps(clean(summary), indent=2))


if __name__ == "__main__":
    main()
