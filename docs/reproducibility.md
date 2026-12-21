# Reproducibility and audit

The portal is report-driven. It reads existing research outputs and does not
retrain models, reselect features, or generate substitute scientific metrics.
The machine-readable audit is generated with:

```bash
uv run python -m oncoomics.portal.audit
```

The command writes JSON reports under `reports/final_audit/`. Checks use
`passed`, `failed`, `warning`, `not_run`, and `not_applicable`; the final
failure and warning lists are derived from those check results. Required
reports are parsed and checked for expected structures and fields. Referenced
report files are checked for existence, and recorded SHA-256 values are
compared with current files.

## Manifest contents and limits

`reproducibility_audit.json` separates:

- `deterministic_provenance`: the Git commit and working-tree state, Python
  version, installed versions of declared dependencies, configuration hashes,
  dataset accessions, discovered random seeds, available serialized model
  artifacts and their hashes, preprocessing artifact references, and report
  references with checksums.
- `execution_metadata`: audit-generation timestamp, Python executable, and
  platform details.

Model artifact paths are discovered from the repository. When none are
available, the manifest reports that explicitly; it does not invent a model
path. No raw sample or patient identifiers are placed in the manifest. The
recorded Git commit is the current `HEAD`; an uncommitted working tree is
reported as `dirty` and means the commit alone does not identify all source
changes.

Existing metrics are historical reports, not a claim that the full analysis
was reproduced in this audit. Raw-data downloads and preprocessing are not
rerun. Missing datasets, absent model serialization, centre or donor
confounding, and the lack of independent clinical validation remain
limitations.

## Identifier scan

The privacy audit parses every JSON and CSV beneath `reports/`, including
sample-level outputs, rather than searching only named example files. It
counts exact known forms of TCGA barcodes, GEO GSM accessions, BioSample SAMN
accessions, SRA SRR accessions, and the project’s `CRC-<digits>`,
`NC-<digits>`, and `STAD-<digits>` sample keys. It separately treats
presentation-artifact findings as failures and retained identifiers in other
historical structured reports as warnings.

The TCGA SHAP examples and GSE174302 patient explanations and uncertainty
table use stable redacted labels. Predictions, true labels, feature
contributions, uncertainty values, and other scientific values were preserved.
The plasma driver figure was regenerated from the redacted explanation data.
The Streamlit sample selector uses the same redacted labels.

The scan does not OCR binary plots, inspect data under `data/`, or inspect Git
history. The known patient-level plasma driver plot is regenerated from
redacted data, but binary images are not text-scanned. Thirteen historical
structured reports outside the portal presentation set still contain values
matching the known identifier patterns; they are listed in
`reports/final_audit/portal_data_validation.json` and remain a documented
distribution limitation. Those historical research reports were not rewritten.
One empty historical CSV cannot be parsed and is reported as unscannable, not
as a clean pass.

See [`portal_guide.md`](portal_guide.md) for portal scope and
[`phase_reports/phase_07_portal_reproducibility.md`](phase_reports/phase_07_portal_reproducibility.md)
for the remediation findings and test results.
