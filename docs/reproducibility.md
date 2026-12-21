# Reproducibility

The portal is report-driven and does not retrain models or generate substitute metrics.

The reproducibility audit records:

- repository Git commit,
- Python and platform versions,
- installed dependency versions,
- configuration file hashes,
- dataset identifiers,
- random seed,
- report artifact references,
- privacy restrictions.

Generate the audit with:

```bash
uv run python -m oncoomics.portal.audit
```

The audit writes machine-readable JSON under `reports/final_audit/`. It does not include raw samples or sensitive identifiers.

Historical reports remain the source for displayed metrics. Missing artifacts produce unavailable states in the portal.
