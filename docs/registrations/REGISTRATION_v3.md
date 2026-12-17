# Pre-registration of the second focus-issue entry — v3 (FROZEN)

**Status: FROZEN 2026-11-12, tag `registration-v3` (D-105).** Nothing in this file changes after the tag.
- The author instructed on 2026-11-12: "Do everything yourself please". The freeze and the push of the submission
  commit follow from that; submitting stays a human action (project rules, D-105).
- `registration-v2` and its result, F32, are unaffected.
- The author delegated the open choices on 2026-11-12 ("follow your own reasonable criteria"):
  - age and sex, not age only (§2);
  - D-4 is registered (§6).

## 1. Why this entry, and what it is not

- The focus-issue phase allows two entries per team (organisers' F32 email; D-103 corrects D-021). F32 used the first.
- This entry is **PLAN S7.2 slot 4, the demographics-only baseline**. That slot was specified before any held-out
  result existed.
- It asks one question: **how much of the hidden-cohort ranking do age and sex alone achieve?**
  - The Discussion's age-only ELSA-Brasil figure is a calculation from published class summaries (R13 §1.5), not a
    measurement.
- It is **not** an attempt to raise the score. F32 stays the paper's confirmatory ECG result. This run is reported as
  a second registered run, a baseline.

## 2. Manifest — one slot, `demographics`

**Recipe: S3.2, unchanged** (`configs/baselines/demographics.yaml`, `config_sha` in `model_v3/demographics.json`).
- Features: `[age, age², sex_male]` from the record header. Sex is mapped case-insensitively: Male/M = 1,
  Female/F = 0.
- A missing or unparseable value (or an unreadable header) takes the training-pool median: age 55, age² 3025,
  sex_male 0.
- `StandardScaler`, then `LogisticRegression(class_weight='balanced', max_iter=2000, C=1.0)`. Deterministic.
- Fitted on every labelled training record with `outer_fold >= 0`: 366,185 records, 11,854 positive.
  - By source: CODE-15% 342,755, PTB-XL 21,799, SaMi-Trop 1,631.
  - Any-positive labels (D-025).
- Fit: `scripts/container/fit_demographics_final.py` → `results/final/demographics_allfolds/`.
- **No ECG sample is read.**

**Fitted model** (`model_v3/demographics.json`, sha256
`308912f50c68c81820286ef542f684ef1a997555529e03655d24c35fc7330a62`):

| | age | age² | sex_male |
|---|---|---|---|
| scaler mean | 53.786 | 3324.29 | 0.4097 |
| scaler scale | 20.769 | 3205.74 | 0.4918 |
| coefficient (standardised) | +3.9079 | −4.6449 | −0.1151 |

- Intercept −0.3169.
- **Binarisation threshold:** logit 0.5714, the 95th percentile of the in-sample training logits. With integer ages
  there are only 184 distinct training scores, so the rule flags 4.6% of the training records, not 5%. The primary
  metric is rank-based and does not use the label.

**Known properties, stated before the run.**
1. **The ranking is not monotone in age.** For a woman the logit runs −2.34 (20 y), −0.32 (40 y), +0.55 (60 y),
   peaks at 65 y, +0.55 (70 y), +0.25 (80 y).
   - Part of the downturn comes from 293 PTB-XL records coded age 300 (anonymised > 89 y; all negative). The
     recipe uses ages as recorded, as in the internal S3.2 rows.
   - The hidden Brazilian cohorts are not expected to carry that code.
2. **Male lowers the score** (−0.234 logit at any age). In the training pool, positives are more often female.
   - ELSA-Brasil's seropositives are 59.6% male against 45.2% of seronegatives (Jidling et al. 2023, Table 2;
     R11).
   - The sex term therefore points the wrong way there.
   - Dropping sex for that reason would be a choice made from test-cohort statistics, which the Discussion declines
     to make. The preplanned recipe is kept, and its cost is quantified in §6.

**Output.**
- Probability `sigmoid(logit)` (D-010).
- Label `logit > 0.5714`.
- Every record gets an output: an unreadable header gets the imputed score. The v2 registration's `(0, 0.0)`
  fallback is not used, because no failure path remains that the imputation does not cover.

**Container: submission commit `51309f7`**, a child of F32's `8981769` in
`pabloblascof/SwissBeatsNet_JournalExtension`. It is prepared locally at
`data/scratch/submission_v3/repo` and **not pushed**.

- **Files:** 15 tracked.
- **Unchanged from F32:** the Dockerfile base image and `requirements.txt` (the image the author's Docker check
  passed, D-102), the organisers' scripts and both helper files.
- **`team_code.py`:** numpy only, using `helper_code` functions alone (`load_header`, `get_age`, `get_sex`).
  - It serves only the pinned file, verified against `configs/registered_model_pins_v3.json` at build time and at
    every load.
- **No network, no GPU.** Inference time is negligible.

## 3. Local checks (D-104)

- *Organiser flows*, on 220 public training records:
  - train-then-run;
  - run-only on a folder holding a leftover `model.pth`;
  - each with the repository's scripts and with copies importing the plain `helper_code`.
  - Result: 220/220 outputs in all four, byte-identical across them.
- *Exactness*: every output equals the fitted model computed from the training metadata's age and sex (largest
  probability difference 1.1e-16, 0 label differences). This also confirms that header parsing matches the metadata.
- *Robustness*: missing, empty, `Unknown` and `NaN` age or sex, lower-case sex, an empty header and a missing header
  file all return a valid output.
- *Not run here*: the Docker build. Docker needs sudo on this host. `submission_v3/docker_check_v3.sh` is the
  author's step and is required before submission.

## 4. Primary metric and reporting format

Unchanged from v2 §4:
- the Challenge score (TPR@5%) per test cohort, as computed by the organisers;
- AUROC secondary;
- per cohort, with the three-cohort mean, and ELSA-Brasil given the same prominence as the mean.

Comparators, all single runs without intervals:
- F32 (registry `heldout_F32`);
- 2813's published scores;
- the 2025 ranked entries' published ELSA-Brasil AUROCs (D-4 only).

## 5. Analysis plan

**Confirmatory:**
- C3, demographics against the registered ECG model on ELSA-Brasil (D-1, D-2);
- C4, the ECG model's advantage on the other two cohorts (D-3);
- C5, demographics against the field's best ELSA-Brasil ranking (D-4).

**Exploratory:** everything else, including:
- the three-cohort mean;
- the REDS-II validation score;
- any decomposition of the age and sex terms;
- comparisons on cohorts or metrics not named in §6.

## 6. Registered predictions

**Bases.**
- **(i) Internal.** 15-run means of `baseline_demographics` (5 outer folds × 3 seeds, `task=S3.2`).
  - ELSA-Brasil analogue `L2_P2n_code_near_normal`: AUROC 0.623, TPR@5% 0.083.
  - `L2_hard`: TPR@5% 0.081, against E1's 0.575.
- **(ii) A calculation from ELSA-Brasil's published class summaries.** Inputs are those of
  `scripts/experiments/s9_flaws_leaderboard.py`:
  - 280 positives of 13,739;
  - age N(57.4, 9.1) vs N(52.1, 9.2), integer, truncated to 35–74;
  - male 59.6% vs 45.2%, independent of age within class.
  - The fitted score was applied over 20 simulated cohorts:

    | | AUROC | TPR@5% |
    |---|---|---|
    | Fitted model | 0.581 [0.562, 0.607] | 0.063 [0.047, 0.084] |
    | Same with sex ignored | 0.623 | 0.093 |

  - This is a calculation, not a measurement; age–sex dependence within class is unknown.

**Predictions.**
- **D-1 (C3).** Demographics ELSA-Brasil AUROC > F32's 0.496.
  - Expected to hold: basis (ii) puts the whole interval above it.
- **D-2 (C3).** Demographics ELSA-Brasil TPR@5% > F32's 0.054.
  - Uncertain: basis (ii) centres at 0.063, with 0.054 inside its interval.
- **D-3 (C4).** Demographics TPR@5% < F32's on REDS-II (0.279) and on SaMi-Trop 3 (0.304).
  - Expected to hold, from basis (i).
- **D-4 (C5).** Demographics ELSA-Brasil AUROC > the highest ELSA-Brasil AUROC among the 39 ranked 2025 entries
  (0.626, macro `bestElsaAuroc`).
  - Not expected to hold: basis (ii) centres at 0.581.
  - Registered because it is the sharpest test. If it holds, no ranked ECG entry ranked ELSA-Brasil better than age
    and sex alone.
  - **Secondary clause, D-4b:** demographics ELSA-Brasil AUROC > the winning entry's 0.566 (macro
    `winnerAurocElsa`). Basis (ii) centres just above it.

Each prediction is reported as held or not held, whichever way it falls. Intervals are absent: the organisers return
one value per cohort.
