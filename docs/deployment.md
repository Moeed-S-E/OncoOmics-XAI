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
| Not found, listed in `configs/remote_data.json` and verified at its release URL | A notice with the download size and a **Download sample data** button. Nothing is downloaded until the user clicks; the download is checksum-verified (SHA-256). |
| Not found, but the configured release asset is unavailable or cannot be verified | The existing-sample option is disabled with the reason. CSV upload keeps working. A URL in the manifest alone does not make data downloadable. |
| Not found, no source | The option is shown disabled with the reason. CSV upload keeps working. |

Nothing is ever substituted for missing data.

## Settings (environment variables or Streamlit secrets)

| Variable | Effect |
| :--- | :--- |
| `ONCOOMICS_DATA_DIR` | Folder that replaces the repo `data/` folder (for example a mounted volume). |
| `ONCOOMICS_REMOTE_DATA` | `off` disables the download option. |
| `ONCOOMICS_DATA_BASE_URL` | Replaces the release URL prefix in the manifest (for a mirror). |
| `ONCOOMICS_BUILD_ID` | Optional revision displayed in the Prediction Lab when the deployment does not expose its Git checkout. |

## Deployment manifests (privacy minimisation)

Original sample manifests are never uploaded. `oncoomics.data.remote` writes reduced copies to
`data/deploy/` (Git-ignored, like all of `data/`) and only those are published. Row order, index and the
values of retained columns are identical to the originals, and the originals in `data/interim/` are only read.
The portal's picker reads just the sample id and `label`; the other retained columns are kept because they hold
sample types, stages and groups that are part of the research labelling.

| Original (kept local) | Deployment copy (published) | Columns kept (id in brackets) |
| :--- | :--- | :--- |
| `interim/tissue/sample_manifest.parquet` | `deploy/tissue_sample_manifest_deploy.parquet` | `sampleID`, `sample_type`, `sample_type_id`, `label`, `has_rna`, `has_methylation` |
| `interim/liquid_biopsy/gse124600_manifest.parquet` | `deploy/gse124600_manifest_deploy.parquet` | [`sample_id` index], `disease state`, `crc grade`, `tissue`, `label`, `has_m_tag`, `stage` |
| `interim/external_rna/gse44076_manifest.parquet` | `deploy/gse44076_manifest_deploy.parquet` | [`sampleID` index], `group`, `label` |
| `interim/external_rna/gse39582_manifest.parquet` | `deploy/gse39582_manifest_deploy.parquet` | [`sampleID` index], `label`, `tnm_stage`, `group` |

Dropped columns: `bcr_patient_barcode`, `gsm` and `title` (GSE124600; `title` equals the index). This reduces
metadata but **does not anonymise** the data: the sample ids are kept as join keys (TCGA sample barcodes, which embed
the patient barcode; GSM accessions for GSE44076/GSE39582; GSE124600 sample names). The matrices and the model's
training-sample list use the same ids, so removing them would mean re-keying all three. See "Identifiers are
linkable, not anonymous" below.

At run time a source's manifest is the original when it exists locally, otherwise the deployment copy. When a
manifest has to be downloaded, only the deployment copy is fetched.

## Download integrity

Each manifest entry needs `url` (https, or file for mirrors and tests), a lowercase 64-hex `sha256` and a
positive integer `bytes`. A download streams into a temporary file, aborts if more than the declared bytes
arrive, and is moved into place only if size and SHA-256 both match. The temporary file is removed on every
failure. A malformed entry raises `ManifestError` and the picker shows the option as unavailable.

## Publishing the data (maintainer, manual)

```bash
uv run python -m oncoomics.data.remote publish   # builds data/deploy/*, writes configs/remote_data.json, prints the gh command
uv run python -m oncoomics.data.remote check     # offline: unique names, URLs, sizes, hashes, no forbidden columns
```
`publish` uploads nothing. Review the printed `gh release create data-v1 ...` command, run it yourself, then
commit `configs/remote_data.json`. Release assets do not count toward repository size. Upload only the files in
`remote.PUBLISHED`. Rerun `publish` and use a new tag whenever a data file changes, because the manifest pins
each file by SHA-256 and size.

## Public downloads only (private releases are not supported)

The downloader sends no credentials, no token and no custom headers. The release assets are therefore readable
by anyone with the URL.

| Source | Supported | Notes |
| :--- | :--- | :--- |
| Public GitHub Release asset | Yes | The default. Anyone can download the files. |
| Private GitHub Release or private repository | **No** | Needs an authenticated request. A private asset URL returns 404 to this code and the option shows as "could not be downloaded". Token support has not been implemented. |
| Public mirror via `ONCOOMICS_DATA_BASE_URL` | Yes | Must be `https` and reachable without a login. Files are still checked against the pinned SHA-256 and size. |
| Mounted or local folder via `ONCOOMICS_DATA_DIR` | Yes | The way to keep data non-public. No download occurs. |

If the data must not be public, do not publish the release. Use `ONCOOMICS_DATA_DIR`, or leave the existing-sample
option disabled (CSV upload keeps working).

## Identifiers are linkable, not anonymous

The published files are **pseudonymised at most, not anonymous**.

* The matrices are keyed by sample identifiers: TCGA sample barcodes (for example `TCGA-XX-XXXX-01`), GEO `GSM`
  accessions, and GSE124600 sample names.
* A TCGA sample barcode contains the TCGA patient barcode (the first three fields). Dropping the
  `bcr_patient_barcode` column therefore does not remove the patient identifier; it can be recovered by trimming the
  sample barcode.
* TCGA barcodes and GSM accessions can be looked up in public resources (GDC, UCSC Xena, GEO), which hold further
  clinical and descriptive metadata. Anyone who downloads these files can link rows back to those records.
* The portal pseudonymises identifiers **on screen only**. That protection does not apply to the downloaded files.
* Retained columns (stage, group, sample type, disease state) are research labels from those same public sources.

Re-keying the matrices and the model training-sample lists to random identifiers would remove the linkage, but it
has not been done.

## Review before publishing

* Size: tissue RNA 36 MB, GSE44076 34 MB, GSE39582 79 MB, cfDNA GSE124600 162 MB, plus four manifests under
  10 KB each. Releases allow 2 GB per file.
* **Redistribution is an unresolved governance decision.** The data are derived from open-access TCGA (UCSC Xena) and
  GEO tables, but this repository has not recorded an approval to redistribute them, nor checked each source's
  data-use terms, nor obtained sign-off from the data owner or institution. Nothing in this implementation or
  document is a legal or ethical clearance. Decide this before running `gh release create`.
* Release tag: `configs/remote_data.json` points at tag `data-v1`, which does not exist until a maintainer creates
  it. Until then the download option fails cleanly and reports the error.
* Rebuilding `data/deploy/*` with a different pandas or pyarrow version can change the bytes and therefore the
  hashes. Run `check` after any rebuild and republish under a new tag if the hashes change.
* The 788 MB methylation matrix is not published and no portal model uses it.
