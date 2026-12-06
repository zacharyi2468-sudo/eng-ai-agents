# Findings: incremental ingest of LIBERO-Plus (arXiv 2510.13626v3)

Zachary Ibrahim (team `zai`) · CS 370 Physical AI kDB, Submission 2

**Baseline:** Submission 1 is lake snapshot 261 (30 papers; git commit `24e4be6`).
**Update:** one `kdb ingest kdb/papers/2510.13626.pdf --held-out`, which produced lake snapshot 269.
Both okf-validate and okf-ground report 0 errors and 0 warnings after the update.

## 1. What changed

| table | added | changed | removed |
|---|---|---|---|
| papers | 1 | 0 | 0 |
| models | 5 | 0 | 0 |
| datasets | 2 | 0 | 0 |
| trained_on | 3 | 2 | 0 |
| results | 341 | 0 | 0 |
| contested | 0 | 0 | 0 |

**No existing row was overwritten or removed.** The only edits to Submission 1 rows are two
`trained_on` rows, which gained one evidence entry each (appended, so earlier `#evidence/<i>`
references stay valid):

- *NORA was pretrained on Open X-Embodiment*: LIBERO-Plus p.17 confirms this.
- *OpenVLA was pretrained on Open X-Embodiment*: LIBERO-Plus p.16 confirms this.

These are corroborations: a new paper restating an existing fact adds evidence to that fact rather
than creating a duplicate row.

**Entity resolution worked as intended.** LIBERO-Plus evaluates 11 models. Six were already in the
kDB, and their results link to the existing rows instead of creating duplicates: OpenVLA,
OpenVLA-OFT, π₀, π₀-FAST, NORA and UniVLA. Five are new: RIPT-VLA, WorldVLA, the two OpenVLA-OFT
variants (OpenVLA-OFT_m and OpenVLA-OFT_w), and the paper's own robustness-trained model.

**New training links:** the robustness-trained model and OpenVLA-OFT were fine-tuned on the new
LIBERO-Plus generalized training dataset (p.8, p.20), and UniVLA was pretrained on large-scale video
datasets (p.17).

**Results:** 341 rows come from four tables (p.3, p.4, p.9 and appendix pp.31–32). Almost all are
filed under the seed ontology's perturbation terms: camera viewpoint, robot initial state, language
instruction, light conditions, background texture, sensor noise and object layout. The rest are
unperturbed baselines. Three new extension terms were needed for the paper's ablations:
"All-black ablation", "Third-person view masked ablation" and "Compositional perturbation pair".

## 2. Contradictions, superseded claims and `contested` rows

**Contested rows written by this ingest: none.** The ingest writes a `contested` row only when two
papers report different numbers for the same model under the same conditions (task, benchmark,
suite, embodiment, perturbation, metric). LIBERO-Plus's unperturbed baselines agree with the
original papers: OpenVLA 76.5% and π₀ 94.2% on standard LIBERO, the same as OpenVLA-OFT's table
(2502.19645 p.6). So no number is contradicted under identical conditions.

**Claims the new paper supersedes.** LIBERO-Plus does not dispute the earlier numbers. It shows
that the conclusion people draw from them, that these models have mastered LIBERO, does not hold
once the scene changes. Each pair below is stored as two result rows, linked through the same
model and suite:

| earlier claim (source) | LIBERO-Plus finding (source) |
|---|---|
| OpenVLA 76.5% on LIBERO (2502.19645 p.6) | 15.6% under all perturbations, 0.8% under camera viewpoint (2510.13626 p.9) |
| π₀ 94.2% on LIBERO (2502.19645 p.6) | 53.6% under all perturbations, 13.8% under camera viewpoint (2510.13626 p.9) |
| UniVLA 95.0% on LIBERO-Spatial (2505.06111 p.10) | 1.1% on LIBERO-Spatial under camera viewpoint (2510.13626 p.31) |
| OpenVLA-OFT 97.6% on LIBERO-Spatial (2502.19645 p.23) | 69.6% on LIBERO-Plus overall (2510.13626 p.9) |

The 20 `contested` rows in the kDB all predate this ingest (Submission 1). Examples are RT-1 on the
Google Robot evaluation (92% in 2310.08864 vs 97% in 2212.06817) and OpenVLA-OFT on LIBERO-Spatial
(97.6% in 2502.19645 vs 91.6% in 2509.09674). Each keeps the older claim and links the disputing
evidence.

## 3. What the new paper tells us

The headline finding is that near-ceiling LIBERO scores do not survive small changes to the scene:

| model | standard LIBERO | camera viewpoint | robot initial state | all perturbations |
|---|---|---|---|---|
| OpenVLA | 76.5 | 0.8 | 3.5 | 15.6 |
| π₀ | 94.2 | 13.8 | 6.0 | 53.6 |
| OpenVLA-OFT | 97.1 | 56.4 | 31.9 | 69.6 |
| LIBERO-Plus-trained model | n/a | 92.8 | 30.3 | 79.5 |

All values are task success rates (%) from LIBERO-Plus p.3 and p.9. Camera viewpoint and robot
initial state cause the largest drops. Training on the perturbed data (the LIBERO-Plus generalized
dataset) recovers most of the camera robustness, but not the robustness to the robot's initial state.

## 4. Limits of this update (honest accounting)

- **Skipped rows.** 35 numbers on pp.23–24 were attributed to "evaluated VLA model". These are
  statistical-test values (coefficients and p-values), not task results, so dropping them was
  correct. Four training links were skipped because their dataset (such as the Prismatic VLM data)
  has no row with grounded evidence.
- **Table alignment.** In the wide Table 1 on p.3, a few cells appear to be attributed to the
  neighbouring column. For example, one of RIPT-VLA's values is filed under "Language instruction"
  where the other models' values in that column are filed under "Light conditions". Every number is
  grounded and highlighted at its printed position, but some condition labels in that one table
  should be checked by hand.
- **Naming.** The paper's robustness-trained model was named "LIBERO-Plus", the same as the
  benchmark. It is a separate model row, so queries are not confused, but a clearer name would help.
- **Duplicated tables.** The appendix (pp.31–32) repeats Table 2 per suite, so some numbers appear
  twice at different granularity. Each row cites its own table cell, so this is redundancy, not an
  error.

The complete list of changed rows and pages is in [FINDINGS-appendix-rows.md](FINDINGS-appendix-rows.md).
