# Deploying the Prediction Lab (Streamlit Cloud)

`data/` is Git-ignored, so a hosted app starts without the research matrices. Everything the
Prediction Lab needs to **score uploaded CSV files** is in Git (`models/`, `configs/`). Only the
**existing research sample** option needs data files.

## How existing samples are resolved

For each model source the app looks, in order, at `$ONCOOMICS_DATA_DIR/<path under data/>`, the repo
`data/` folder, and the download cache in the system temp folder. Status is judged per cohort.

| State | What the user sees |
| :--- | :--- |
| Data found | Normal sample picker. Cohorts whose files are missing are named and not listed. |
| Not found, listed in `configs/remote_data.json` | A notice with the download size and a **Download sample data** button. The download is checksum-verified (SHA-256). |
| Not found, no source | The option is shown disabled with the reason. CSV upload keeps working. |

Nothing is ever substituted for missing data.

## Settings (environment variables or Streamlit secrets)

| Variable | Effect |
| :--- | :--- |
| `ONCOOMICS_DATA_DIR` | Folder that replaces the repo `data/` folder (for example a mounted volume). |
| `ONCOOMICS_REMOTE_DATA` | `off` disables the download option. |
| `ONCOOMICS_DATA_BASE_URL` | Replaces the release URL prefix in the manifest (for a mirror). |

## Publishing the data (maintainer)

```bash
uv run python -m oncoomics.data.remote publish   # writes configs/remote_data.json, prints the gh command
```
Run the printed `gh release create data-v1 ...`, then commit `configs/remote_data.json`. Release
assets do not count toward repository size. Rerun `publish` and use a new tag whenever a data file
changes, because the manifest pins each file by SHA-256.

## Review before publishing

* Size: tissue RNA 36 MB, GSE44076 34 MB, GSE39582 79 MB, cfDNA GSE124600 162 MB. All are over or near
  what is sensible to keep in Git history; releases allow 2 GB per file.
* Licence and privacy: the files are derived from open-access TCGA (UCSC Xena) and GEO tables. They contain
  raw sample identifiers (TCGA barcodes, GSM ids), which the portal pseudonymises on screen. A public release
  exposes those identifiers; host the files elsewhere and point `ONCOOMICS_DATA_BASE_URL` at them (downloads send no credentials, so the URL must be reachable without a login), or set `ONCOOMICS_DATA_DIR` to a mounted volume.
* The 788 MB methylation matrix is not published and no portal model uses it.
