"""Write entry.json files for liquid-biopsy datasets that have no loadable model (blocked / unavailable).

No model is trained here. Every statement cites a repository document. Run:
    uv run python -m oncoomics.prediction.training.liquid_biopsy_entries
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from oncoomics.prediction.schemas import Eligibility, ModelEntry

MODELS_DIR = Path("models/liquid_biopsy")
NO_PIPELINE = {"pipeline_file": None, "sha256": None, "format": "joblib", "library_versions": {}}
NO_SCHEMA = {"n_features": None, "features_file": None, "features_sha256": None, "feature_type": None, "value_scale": None}
NO_PREP = {"version": "none", "description": "No pipeline artifact exists.", "steps": []}
EMPTY_METRICS = {"internal_cv": None, "held_out": None, "external": [], "calibration": None}
RESEARCH = "Research prototype. Not a diagnostic device and not for medical decisions."


def entry(model_id, name, target, labels, dataset, eligibility, reason, limitations, *, metrics=None, validation=None,
          sources=None, version="0.0.0"):
    return ModelEntry(
        model_id=model_id, name=name, engine="liquid_biopsy", target=target, class_labels=labels, positive_class=1,
        training_dataset=dataset, feature_schema=dict(NO_SCHEMA), preprocessing=dict(NO_PREP), artifact=dict(NO_PIPELINE),
        model_version=version, eligibility=eligibility.value, eligibility_reason=reason, score_type="model_score",
        threshold=None, metrics=metrics or dict(EMPTY_METRICS),
        validation=validation or {"methodology": "none", "grouping": "none", "external_validation": "none", "reproduced": False},
        limitations=limitations + [RESEARCH], training_date=None, training_sample_ids_file=None,
        explanation={"supported": False, "method": None, "note": "No loadable pipeline."}, sample_sources=sources or [],
    )


CRC_HEALTHY = {"0": "Healthy individual (plasma)", "1": "Colorectal cancer (plasma)"}

ENTRIES = [
    entry(
        "cfrna_gse174302_logreg_v1", "Plasma cfRNA (GSE174302) logistic regression, frozen coefficients only",
        "Colorectal cancer plasma vs healthy plasma (cfRNA)", CRC_HEALTHY,
        "GSE174302 (54 CRC, 46 healthy, 130 other cancers; intron-spanning cfRNA)", Eligibility.BLOCKED,
        "No loadable pipeline exists: models/liquid_biopsy/cfrna/gse174302_frozen_models.json holds plain coefficients looked up by "
        "feature identifier (docs/cfrna_external_validation.md, section 4). The task is also blocked on evidence: all 54 CRC samples "
        "come from one hospital (PKU1H); the all-centre AUC 0.951 is mostly a centre effect (same-hospital healthy 0.883; trained "
        "within PKU1H 0.809, CI 0.672-0.932, only 19 healthy); healthy-only expression predicts centre with AUC 1.0; age is not "
        "adjusted; leave-one-centre-out is impossible; no donor identifier (docs/cfrna_audit.md). The only external evaluation "
        "(GSE186587, same hospital) gave AUC 0.748 and does not clearly exceed age alone (0.699). A pipeline was not rebuilt "
        "in this phase. The frozen model's input rule (log1p CPM with library size summed over the shared mRNA genes of each sample, "
        "no cohort statistic; docs/cfrna_external_validation.md section 3) is a stateless per-sample transform that a custom "
        "transformer could implement, so this is a scope decision and not a technical impossibility. It would only repackage a "
        "centre-confounded model and add no new validation.",
        ["All CRC samples are from one centre (PKU1H); centre and disease overlap heavily.",
         "Sample-level folds; no donor identifier (donor independence unresolved).",
         "Within-centre CRC vs healthy has only 19 healthy controls; age (CRC ~10 years older) not adjusted.",
         "Status per docs/status.md: internally_evaluated, not externally validated."],
        metrics={"internal_cv": {"roc_auc_all_centre": 0.951, "roc_auc_same_centre_healthy": 0.883,
                                 "roc_auc_within_PKU1H": 0.809, "within_PKU1H_ci95": [0.672, 0.932]},
                 "held_out": None,
                 "external": [{"dataset": "GSE186587", "roc_auc": 0.748, "ci95": [0.645, 0.844],
                               "note": "same hospital; age alone 0.699; not independent validation"}],
                 "calibration": None, "source": "docs/cfrna_audit.md; docs/cfrna_external_validation.md"},
        validation={"methodology": "5-fold sample-level CV; within-centre CV; one frozen-model evaluation",
                    "grouping": "none (no donor identifier)", "external_validation": "partial (same hospital)", "reproduced": True},
    ),
    entry(
        "cfrna_gse186587_eval_v1", "Plasma cfRNA GSE186587 (evaluation cohort only)",
        "Colorectal cancer plasma vs healthy plasma (cfRNA)", CRC_HEALTHY, "GSE186587 (41 CRC, 50 healthy, 36 stomach)",
        Eligibility.UNAVAILABLE,
        "GSE186587 was used once as an evaluation cohort for frozen GSE174302 models (docs/cfrna_external_validation.md); no model "
        "was trained on it and none is shipped. All 127 samples come from PKU1H, the GSE174302 CRC hospital; 44 of 50 healthy samples "
        "carry an undocumented 'mix' title against 3 of 41 CRC. The donors CRC-2384058 and CRC-2399129 flagged earlier are tissue "
        "samples of subseries GSE211831, not GSE186587 (docs/cfrna_external_validation.md, docs/status.md).",
        ["Evaluation cohort only, not a trained model.", "Same hospital as the discovery CRC samples; not independent validation.",
         "Label confounded with an undocumented 'mix' title group."],
    ),
    entry(
        "plasma_medip_gse186575_v1", "Plasma MeDIP-seq (GSE186575)", "Colorectal cancer vs normal plasma (MeDIP-seq)", CRC_HEALTHY,
        "GSE186575 (32 CRC / 31 NC / 35 STAD)", Eligibility.UNAVAILABLE,
        "No model exists. MeDIP-seq antibody-enrichment promoter CPM is not a methylation fraction and is not equivalent to MCTA-Seq "
        "5mC (GSE124600) or 5hmC (docs/dataset_registry.md, docs/gse186607_feasibility.md); it must not be combined with or scored "
        "by the GSE124600 model. Registered as evidence-only with no frozen model.",
        ["Different assay from GSE124600 (MCTA-Seq) and GSE263030 (5hmC-Seal).",
         "Shares individual keys with GSE186587 inside GSE186607, so agreement across subseries is not independent replication."],
    ),
    entry(
        "plasma_multiomics_gse186607_v1", "Plasma multiomics superseries (GSE186607)", "Colorectal cancer vs normal plasma (multiomic)",
        CRC_HEALTHY, "GSE186607 (404 GSMs, 144 donors: 47 CRC, 61 NC, 36 STAD)", Eligibility.UNAVAILABLE,
        "Metadata audit only (status metadata_audited); no model and no fusion pipeline exist (docs/status.md, "
        "docs/gse186607_feasibility.md). Matched multimodal fusion is blocked; subseries are feasibility candidates only. Donors "
        "CRC-2384058 and CRC-2399129 appear in GSE174302 and in tissue subseries GSE211831 (not GSE186587).",
        ["Feasibility candidates only; samples share donors across subseries.", "Centre: 43 of 47 CRC donors, all 61 NC and all 36 STAD donors carry a PKU tag; 4 CRC donors (including CRC-2384058 and CRC-2399129) have no centre tag in the metadata. Title tags are not reliable centre labels (docs/cfrna_audit.md)."],
    ),
    entry(
        "cfdna_5hmc_gse263030_v1", "Plasma cfDNA 5hmC-Seal (GSE263030, PLCO)", "Cancer case vs control (5hmC)",
        {"0": "Control", "1": "Case"}, "GSE263030 (602 plasma samples, 19,100 genes)", Eligibility.BLOCKED,
        "GEO contains no case/control, timing, age, sex or race fields; NCI CDAS withholds them. No labels were inferred and no model "
        "was trained (docs/cfdna_methylation_audit.md, section 9; docs/status.md). Unblocking needs an approved CDAS request.",
        ["No verified labels.", "Counts look raw despite the 'normalised' description.", "5hmC gene-body counts are a different "
         "quantity from MCTA-Seq 5mC."],
    ),
    entry(
        "cfrna_gse83353_v1", "Plasma cfRNA microarray (GSE83353)", "Colorectal cancer vs healthy plasma (cfRNA)", CRC_HEALTHY,
        "GSE83353 (3 CRC, 3 healthy, 4 adenoma)", Eligibility.UNAVAILABLE,
        "Dropped: n=10, empty series matrix (CEL files only), exon-level Affymetrix arrays incompatible with GSE174302 RNA-seq, "
        "healthy controls all younger females (docs/gse83353_feasibility.md, docs/status.md).",
        ["Too few samples for any estimate.", "Demographic confounding of controls."],
    ),
    entry(
        "plasma_wgs_egad00001008999_v1", "Plasma cfDNA WGS (EGAD00001008999)", "Colorectal cancer vs control (fragmentomics)",
        CRC_HEALTHY, "EGAD00001008999 (controlled access, ~109.9 GB)", Eligibility.UNAVAILABLE,
        "Dropped: controlled-access EGA dataset, stage IV CRC only, a WGS dataset rather than a 5mC/5hmC set; fragmentomics is not "
        "implemented (docs/dataset_registry.md, docs/status.md).",
        ["Stage IV only; not usable for early detection.", "No pipeline exists."],
    ),
]


def main() -> None:
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for e in ENTRIES:
        d = e.to_dict()
        d["metrics"]["entry_written_utc"] = now
        out = MODELS_DIR / e.model_id / "entry.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(d, indent=2))
        print("wrote", out, e.eligibility)


if __name__ == "__main__":
    main()
