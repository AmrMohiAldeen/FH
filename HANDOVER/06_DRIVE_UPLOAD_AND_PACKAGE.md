# 06 — Google Drive upload and package guide

This page tells you **exactly what to send** to the professor, what is in the curated archive, what was intentionally left out, and how to handle the multi-GB raw outputs if they are requested.

## 1. The short answer: what to send

### Upload this one archive to Google Drive

**Local path:**

`C:\Users\Pc\Desktop\AUS\FH\FH_Research_Handover_2026-12-30.zip`

A browsable copy of the same folder is left beside it at:

`C:\Users\Pc\Desktop\AUS\FH\FH_Research_Handover_2026-12-30\`

**Suggested Google Drive folder name:** `FH_Research_Handover_2026-12-30`  
**Suggested sharing:** upload the zip into that folder, set the folder/link to “Anyone with the link can view” or restrict it to the professor's email, and paste the link into the email draft (`07_EMAIL_TO_PROFESSOR.md`).

If the zip is too large for an email attachment, **do not attach it**; send the Drive link. The zip contains reports/figures/code/summaries, not raw experiment data. (The actual measured size and SHA-256 of the built archive are reported in the final handover message; they can be included in the email if desired.)

### Push the repository so the email link works

The cleaned repository is committed locally on branch `master`. From the workspace root, once SSH authentication for GitHub is available:

```powershell
git push -u origin master
```

Repository URL for the email: `https://github.com/AmrMohiAldeen/FH`

### Do not send as one zip

- Do **not** try to put all of `Results3` (~23 GB) and `D:\Results` (~4.1 GB) into this archive. C: had only about 22 GB free, and raw results are for archival/secondary access, not needed to read the handover.
- Do **not** upload `.analysis_deps` (~845 MB), `__pycache__`, build artifacts, `.sweep_test_tmp`, or duplicate copies of raw files.
- Do **not** assume datasets/checkpoints are in the zip; they are separate inputs (`Data Compression/Datasets` ~340 MB and `Data Compression/CIPHER_models/checkpoint` ~327 MB) and may have copying/licensing constraints.

## 2. Exact curated archive contents

The archive extracts to a single top-level folder, `FH_Research_Handover_2026-12-30/`. Inside it mirrors the useful parts of the workspace so that paths in the handover and report READMEs make sense. It contains:

| Path in archive | Included | Excluded / notes |
|---|---|---|
| `README.md` | Root repository overview and quick links | — |
| `HANDOVER/` | All eight handover documents, including this guide and email draft | — |
| `.gitignore`, `.gitmodules`, `PHASE1_COMMAND_BEHAVIOR.md` | Repository config and Phase-1 caveat documentation | — |
| `compression_analysis/` | All Python source, tests, `c_bridge` sources, docs, `requirements.txt` | `build/` DLLs, `__pycache__`, `.pyc` |
| `Data Compression/CIPHER_models/cifar10_models/` | Model definition source needed to understand/load checkpoints | `checkpoint/` and `weights_import/` omitted (large; upload separately only if needed and permitted) |
| `Data Compression/CIPHER-PCM-DNN-Weight-Compression-main/` | Upstream CIPHER reference material (small) | — |
| `Data Compression/Datasets/` | — | CIFAR-10 copied separately; standard dataset |
| `BDICompression/` | Upstream `compression.c` and README for offline reference | `.git` metadata omitted; `.gitmodules` points to upstream |
| `professor_report/` | Main and supplement HTML/PDF, methodology, findings, follow-ups, scripts, `figures/` (28.2 MB), `tables/` (59.3 MB), `raw/canonical_data.json` | `qa/` (38.8 MB screenshots/QA) and superseded `versions/` (9.2 MB) omitted; still on original workspace |
| `experiments_report_v2/` | Consolidated all-experiment HTML/PDF, README, tail findings, scripts, JSON indexes, `figures/` | `tables/` (296.9 MB, including 132.6 MB `source_histograms.csv`) and `qa/` (63.4 MB) omitted; still on original workspace |
| `bdi_fpc_comparison/` | Comprehensive MD/HTML/PDF, comparison CSVs, figures, build scripts, preview | `comprehensive_qa/` (13.6 MB PNGs) omitted |
| `Compression_Study_Professor_Package/` | Reports, key CSV results, figures, configuration, reproducibility files, notes, manifests | `03_Histograms_and_Distributions/` (259.5 MB) and `07_Raw_Results/` (2,905.9 MB) omitted; legacy full raw is preserved at `D:\Results\bdi_fpc` |
| `Results3/validated_20261014/` | README, methodology, findings, verification/inventory JSONs, `tables/` (30.1 MB), `accuracy/`, `accuracy_full_fp32/` | `raw/` (675.8 MB) and `activation_sources/` (19.7 MB) omitted |
| `Results3/weight_widths_20261019/` | README, findings, plan/status/verification, `tables/` (0.2 MB), `figures/`, `report.html` | `raw/` (5,988.5 MB) and `sources/` (142.7 MB) omitted |
| `Results3/weight_widths_all_models_20261019/` | README, findings, plan/status/verification/execution JSONs, `tables/` (0.9 MB), `figures/`, `report.html` | `raw/` (15,677.8 MB) and `sources/` (375.8 MB) omitted |
| `Results3/full_accuracy_20261019/` | All top-level docs, `accuracy.csv`, `ablation.csv`, `accuracy_storage.csv`, `report.html`, per-policy JSON/NPZ predictions and calibrations, `verification.json`, `verification_partial.json` | `parts/` (61.4 MB resumable batch commits) and lock/PID files omitted |
| `Results3/convnext_checkpoint_audit_20261020/` | Complete batch (1.1 MB), including audit/parameter JSONs, diagnostics, findings, parts | — |
| `Results2/phase1_preview/` | Three preview HTML reports, guide, manifests, `plots/` | `summaries/` (41.2 MB synthetic) and `synthetic_raw/` (13.7 MB) omitted; synthetic preview is clearly labeled |
| `Results2/phase1_smoke/` and `phase1_smoke_v2/` | Complete small smoke runs | — |
| `Results2/phase1_reporting_validation/` | HTML reports, guide, manifests | `summaries/`, `plots/` duplicated validation output omitted |
| `External_D_Results_bdi_fpc_summaries/` | Small provenance selection from `D:\Results\bdi_fpc`: `manifest.json`, `experiment_and_data_inventory.md`, legacy HTML reports, `model_summary.csv`, `activation_model_summary.csv`, `layer_family_summary.csv`, `layer_summary.csv` | Full 4.03 GB raw/histograms/plots remain on D:; not part of this zip |
| `PACKAGE_MANIFEST.csv` | Generated list of packaged files with byte sizes and SHA-256 hashes | Excludes itself |

At build time the curated folder was about 254 MB uncompressed and the zip about 77 MB. The exact per-file list and hashes are in `PACKAGE_MANIFEST.csv` inside the archive (and in the browsable folder); the final measured size and SHA-256 of the zip are reported in the handover message.

**Important stale-file note:** `Results3/full_accuracy_20261019/findings.md` is included as part of that batch's original output, but it was written while the run was in progress and still says “running.” Use `README.md`, `status.json`, `accuracy.csv`, `report.html`, and `verification.json` instead; final verification passed 99/99. The handover documents call this out explicitly.

## 3. What was uploaded where — quick checklist

| Item | Where | Needed? |
|---|---|---|
| `FH_Research_Handover_2026-12-30.zip` | Google Drive link (send in email) | **Primary deliverable** |
| Cleaned Git repository | `https://github.com/AmrMohiAldeen/FH` (`master`) | **Primary code link** (push before sending email) |
| Raw `Results3/` (~23 GB) | Original C: workspace; optionally direct-upload to Drive or external drive | Only if professor requests full raw streams/sources/parts |
| Raw `D:\Results\bdi_fpc/` (4.03 GB) | Original D: drive | Already partially summarized in zip + legacy package key results; upload only if requested |
| Legacy heavy histogram/raw folders | Workspace `Compression_Study_Professor_Package/03_...` and `07_...` | Already preserved; redundant with `D:\Results\bdi_fpc`; do not upload by default |
| Checkpoints and CIFAR-10 (`Data Compression/checkpoint`, `Datasets`) | Original workspace | Upload separately only if needed and permitted; needed to run code on another machine |
| `.analysis_deps` | Original workspace / recreate from `requirements.txt` | Never upload; recreate environment |

## 4. Optional raw-data upload (only if requested)

The curated zip is enough to read and understand the project. A new student who wants to inspect every emitted stream will need the raw directories. Because of size, handle them **separately**, not inside the curated zip.

### Option A (recommended if using Google Drive for desktop): upload folders directly

Direct folder upload avoids creating another 20+ GB archive and lets Drive deduplicate/resume file-by-file. It requires enough Google Drive quota and a local Drive-synced folder on a drive with free space (not C: unless you first free space). Example only (adjust drive letter/path; not run during handover):

```powershell
$driveRoot = 'G:\My Drive\FH_Research_Handover_2026-12-30\raw'
robocopy 'C:\Users\Pc\Desktop\AUS\FH\Results3' "$driveRoot\Results3" /E /COPY:DAT /R:1 /W:2
robocopy 'D:\Results\bdi_fpc' "$driveRoot\D_Results_bdi_fpc" /E /COPY:DAT /R:1 /W:2
```

Notes:

- `Results3` has many small files (tens of thousands); expect a long upload and ensure Drive is set to keep files available or let it finish.
- Raw `Results3` includes `raw/`, `sources/`, and `parts/` that are excluded from the curated zip. Uploading only `Results3` without `D:\Results\bdi_fpc` still loses the legacy raw run, though legacy summaries/reports are in the zip.
- The handover docs and HTML reports remain in the curated zip; raw upload is for reproducibility/audit, not required reading.

### Option B: zip raw results on another drive with enough space

This was **not** executed because C: free space (~22 GB at handover) was smaller than `Results3` (~23 GB). If you attach/use another drive (for example `E:`) with enough free space (allow 25–30 GB), you can create a fast-compressed archive or split volumes. PowerShell's `Compress-Archive` is simple but can be slow for thousands of files:

```powershell
# Example only; destination must have enough free space (do NOT write to C:)
New-Item -ItemType Directory -Force -Path 'E:\FH_Handover_Raw' | Out-Null
Compress-Archive -Path 'C:\Users\Pc\Desktop\AUS\FH\Results3' -DestinationPath 'E:\FH_Handover_Raw\FH_Raw_Results3_2026-10-21.zip' -CompressionLevel Optimal
Compress-Archive -Path 'D:\Results\bdi_fpc' -DestinationPath 'E:\FH_Handover_Raw\FH_Raw_D_Results_bdi_fpc_2026-10-21.zip' -CompressionLevel Optimal
```

If 7-Zip is installed, split volumes avoid a single archive-size failure and are friendlier to Drive upload:

```powershell
# Example only; verify 7z.exe path and destination space first.
# -mx=1 is fast store-ish compression; use -mx=5 only if CPU/time permits.
& 'C:\Program Files\7-Zip\7z.exe' a -tzip -mx=1 -mmt=4 -v4g 'E:\FH_Handover_Raw\FH_Raw_Results3_2026-10-21.zip' 'C:\Users\Pc\Desktop\AUS\FH\Results3'
& 'C:\Program Files\7-Zip\7z.exe' a -tzip -mx=1 -mmt=4 -v4g 'E:\FH_Handover_Raw\FH_Raw_D_Results_bdi_fpc_2026-10-21.zip' 'D:\Results\bdi_fpc'
```

Then upload the resulting `.zip`/`.zip.001`, `.002`, … volumes to the Drive raw folder. Verify SHA-256 after copy/upload if possible. **Do not overwrite the original folders while archiving.**

### Small extra raw/summary folders that are optional

- `D:\Results\bdi_fpc` is the only complete legacy raw run; the other eight `D:\Results\*smoke*` directories total only ~63 MB and are not needed for handover (historical smoke artifacts).
- `Results3/validated_20261014/raw` (676 MB) and `activation_sources` (20 MB) are manageable to upload if the professor wants the validated raw streams specifically.
- The width sweeps' `raw/` directories are the bulk (~21.7 GB); they can be uploaded model-by-model or by configuration if storage is limited.

## 5. Email/attachment checklist

1. Confirm `FH_Research_Handover_2026-12-30.zip` exists and its size; optionally compute SHA-256:
   ```powershell
   Get-FileHash 'C:\Users\Pc\Desktop\AUS\FH\FH_Research_Handover_2026-12-30.zip' -Algorithm SHA256
   ```
2. Upload the zip to Google Drive; copy the sharing link.
3. Push the local commit to GitHub (`git push -u origin master`), confirm the GitHub page opens and shows `HANDOVER/README.md`.
4. Fill in the email draft (`07_EMAIL_TO_PROFESSOR.md`): professor name/email, Drive link, optional raw link, GitHub URL.
5. Send. If raw data was not uploaded, keep the sentence that raw outputs remain on the original workstation and are available on request; do not promise they are in the zip.
