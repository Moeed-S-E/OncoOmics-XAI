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

## Settings (environment variables)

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

## CI and Streamlit deployment

GitHub Actions runs `.github/workflows/ci.yml` for pull requests targeting `main` and pushes to `main`.
It uses the Python version in `.python-version` and the locked `uv` environment, validates project configuration and
the remote-data manifest, runs the focused deployment/data tests and the complete pytest suite, and checks the patch
with `git diff --check`. This repository has no configured linter or formatter, so CI does not introduce one.

The repository Homepage points to
[`https://oncoomics-xai.streamlit.app/`](https://oncoomics-xai.streamlit.app/). The Community Cloud app's selected
repository, branch and entry point are configured outside this repository, so they cannot be verified from code.
Keep that app linked to this repository's `main` branch and `app.py`. No deployment action is added: if Community
Cloud's GitHub integration is configured as intended, it deploys automatically. After successful CI on `main`,
`.github/workflows/deployment-smoke.yml` opens the Prediction Lab and verifies its displayed `Build` ID against the
commit SHA. It waits for the Community Cloud update and fails if the app is unavailable, reports an unknown build, or
shows a different commit. The check is skipped when a newer `main` commit has superseded the workflow run.

Keep the repository Homepage URL set to the deployed HTTPS app URL. If the hosted runtime cannot read its Git
checkout, configure the process environment variable `ONCOOMICS_BUILD_ID` to the current full commit SHA; otherwise
the smoke test will correctly fail rather than claim that an unidentified deployment is current. The value must be
updated for each deployed commit. No GitHub Actions secrets are required for CI or the smoke test; the
repository-scoped `GITHUB_TOKEN` is read-only there.

## Publishing the data (maintainer, manual, approval-gated)

```bash
uv run python -m oncoomics.data.remote check
```

`check` is read-only: it validates the eight allowlisted local assets against `configs/remote_data.json`, including
their names, positive sizes, SHA-256 hashes, release URLs and deployment-manifest privacy constraints. It does not
rebuild manifests or modify research data. The automated release workflow also verifies each asset's Parquet
metadata, then uploads only the four matrices and four deployment manifests listed by `remote.PUBLISHED`.

Before enabling release publication, repository administrators must:

1. Record explicit approval to redistribute the data. This remains unresolved; no release should be published
   until approval is granted.
2. Create a GitHub Environment named `data-release` and require designated reviewers.
3. Configure an isolated Linux x64 self-hosted runner with the custom `data-release` label, Git, GitHub CLI (`gh`),
   Python/uv setup support, and network access to GitHub. Place the already-approved eight assets at their exact
   `data/` paths in the runner workspace. The runner must preserve those git-ignored files; the workflow checks out
   with `clean: false` and does not regenerate or modify any data.
4. Where available, enable GitHub immutable releases and protect the `data-v1` tag with a repository ruleset.

No manually created PAT or other repository secret is needed. The workflow gets a short-lived `GITHUB_TOKEN` with
`contents: write` only for the protected release job. It is manually dispatched from `main`, validates all local
assets and the manifest, refuses any pre-existing `data-v1` tag or release, creates a draft, uploads the exact
allowlist, verifies the uploaded asset names and sizes, and only then publishes the release. The approval gate is
the GitHub Environment; configure required reviewers in repository settings, not in this file. No workflow in this
change has been run to publish or tag `data-v1`.

The workflow deliberately does not run `publish` or `build-deploy-manifests`: those maintainer commands write
generated files and the manifest. If source data changes, do not overwrite `data-v1`; review and approve the new
assets and manifest as a separate, versioned change.

### Safe `data-v1` publication procedure

1. Obtain and record redistribution approval before touching the publication workflow.
2. Provision the protected environment and isolated runner as described above; independently verify the exact eight
   files and their provenance on that runner.
3. Run `uv run python -m oncoomics.data.remote check` locally and review the manifest diff, without running
   `publish` unless intentionally preparing a separately reviewed manifest update.
4. From the `main` branch, manually dispatch **Publish data-v1** and approve the `data-release` environment only
   after reviewing the run and its scope.
5. Confirm the workflow validated all assets, created a draft, verified all eight uploaded names/sizes, and
   published the release. Then verify the public release page and Prediction Lab's explicit **Download sample data**
   action. The app must not silently fetch files.

### Recovery

If CI fails, fix the failing check in a reviewed change; do not skip or weaken it. If the deployment smoke test
fails, compare the app's `Build` caption with the expected SHA and inspect/redeploy from Streamlit Community Cloud
before treating `main` as deployed. Do not mask an unknown or stale build ID.

If data validation fails, the workflow stops before creating a tag or release; correct the runner's asset staging or
manifest through the normal reviewed process, then validate again. If a failure occurs after the draft or tag is
created, do not rerun or overwrite `data-v1`: keep the release unpublished, inspect its exact assets and logs, and
have an authorized maintainer decide on a separately reviewed recovery. A partial draft is not proof of
availability.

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
