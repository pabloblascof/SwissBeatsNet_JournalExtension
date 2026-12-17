# Pre-registration of the single held-out evaluation — v2 (FROZEN)

**Status: FROZEN 2026-10-29, tag `registration-v2` (D-099). In force; supersedes `registration-v1`.**
- `registration-v1` (`docs/journal/REGISTRATION.md`, tag `registration-v1`) registered the anchor recipe and is
  superseded by this file. The author confirmed the predictions in §7 on 2026-10-28.
- **This registration registers `model_v2c/`.** It is the author's single SwissBeatsNet model (D-092): **E1 alone**,
  one frozen per-lead MAE ViT-B encoder with the anchor's per-lead heads, the shape of the CinC model 2813.
- Two earlier drafts are **superseded** and kept for the record only:
  - `model_v2/` (single-slot arm C; D-067/D-069; pins `configs/registered_model_pins_v2.json`);
  - `model_v2b/` (three slots, recipe `e3_cmens_e1`; D-087/D-088; draft `REGISTRATION_v2b_superseded.md`, pins
    `configs/registered_model_pins_v2b.json`).
- Nothing in this file changes after the tag. The manuscript's §4.7 must match it word for word
  on the manifest and the analysis plan.
- Decisions behind it:
  - D-021 (mechanics);
  - D-053 / D-059 (how the organisers run the image);
  - D-067 (provenance: no `good_disco`);
  - D-074 (the S4C programme);
  - D-084 / D-085 (wave A: E1 at tier 1);
  - D-087 / D-091 (waves B and C);
  - D-092 (the author drops stacking: E1 alone).

## 1. Mechanics (unchanged from v1, D-021)

- One container, one model, one run against the sequestered test cohorts
  (REDS-II test, SaMi-Trop 3, ELSA-Brasil). No rehearsal run.
- The harness scores one probability and one binary label per record. The
  probability is `sigmoid(logit)` (D-010); the binary label marks records whose
  logit exceeds the 95th percentile of the training-data scores.
- Weights are baked into the image; no network at run time.
- The organisers accept pre-trained weights in the image (D-067 item 6), so the
  image ships the pinned folder `model_v2c/` and is run in submission mode (c),
  `registered_folder` (D-059; §5).

## 2. Manifest — one slot, the SwissBeatsNet shape

One slot, `final`, as in 2813 and `model_v2`.

**Encoder: E1-final**, `own_final_mc_mse_per_lead_b1_all_s0` (`configs/own_encoder/final_mc_mse.yaml`).
- Architecture: ST-MEM ViT-B, patch 50, 2,250 samples at 250 Hz, per-lead encoding, mask ratio 0.9,
  MSE inter-lead alignment. This is the CinC paper's ViT-Base configuration.
- Initialisation: the MIMIC-only MSE encoder `own_m_mse_per_lead_b1_ext_s0`.
  - Random init, 200 epochs (20 warm-up) on **MIMIC-IV-ECG v1.0 only** (open access, ODbL; admitted for
    self-supervised pretraining only by D-048).
  - `encoder.pt` sha256 `6be03a2c03149b2e6148f11a15fbaa50588eb52a6b8654637ad292d9e2bf8181`.
- Continuation: 60 epochs (6 warm-up) on **every training record** of CODE-15%, SaMi-Trop and PTB-XL (366,185;
  all five outer folds, no inner hold-out), with the E1 pilot recipe (`configs/own_encoder/mc_mse.yaml`):
  - constant β = 1.0, global batch 1,024, lr 4e-4;
  - AdamW, weight decay 0.05, bf16, fresh optimiser.
- `config_sha` `3379ed59d398ce71b146c78adbdeaa8311732555e7d9f285b15ca6546587b745`; `encoder.pt` sha256
  `089d9653ba52e59d33eb9158dfdf73b7820668c63218112ea82cc3499959cea9`.

**Head: the anchor head recipe** (`configs/anchor_rebaseline.yaml`, unchanged).
- 12 per-lead non-linear heads on the CLS token, logits averaged.
- One epoch, AdamW, lr 1e-3·100/256 (effective 1.95e-4), balanced sampler, seed 0.
- Fitted by `scripts/container/fit_final.py` on all five outer folds of the frozen split, with any-positive
  labels (D-025): 366,185 records, 11,854 positive (CODE-15% 10,223, SaMi-Trop 1,631, PTB-XL 0).
- Fit `results/final/own_final_mc_allfolds_s0`, `config_sha`
  `0a0a36973d1ad730d896622ad37938310bf790ba80d7310133c1d5bbbe9524a0`.
- This is the same head and encoder as `model_v2b`'s `e1` slot (identical bytes).

**Output:** the slot's logit, with no combination. A record the slot fails on scores `(0, 0.0)`.

**Binarisation threshold:** logit 1.3080, the 95th percentile of the head's 366,185 in-sample training
scores.

No other data and no other weights. In particular, no released ST-MEM or `good_disco` weights.

**Build.** `scripts/container/build_model_v2.sh` with these overrides:

    RID=own_final_mc_mse_per_lead_b1_all_s0 FIT=results/final/own_final_mc_allfolds_s0 \
    OUT=model_v2c PINS=configs/registered_model_pins_v2c.json

- It runs `export_model.py --slot final=<fit> --output-slot final --binarization top_fraction:0.05
  --encoder-chunk-mb 48`, then pins, verify and the organiser flows.
- The encoder ships as ten byte chunks of at most 48 MiB (`encoder_chunks/`). `JournalModel` concatenates them in
  name order, and the result is byte-identical to `encoder.pt`.
- In this repository `model_v2c` is a gitignored symlink (`/model_v2c`) to
  `data/derived/swissbeatsnet_250hz/model_v2c`; §5 materialises it.
- `model/`, `model_v2/`, `model_v2b/` and registration-v1 are untouched.

Pinned artefacts in `model_v2c/` (`configs/registered_model_pins_v2c.json`). `good_disco_sha256` is null
because every byte the container reads is a pinned file of the folder:

| File | sha256 |
|---|---|
| `encoder_chunks/encoder.pt.part000` | `00927aea431f997ee4b25edb93eb6d5eadaa360cc461b73e7cef5702a4c05e38` |
| `encoder_chunks/encoder.pt.part001` | `018dd3660e0b77b017975053c60b43070d1d0878fb9e6f34c190cdef9157fc2e` |
| `encoder_chunks/encoder.pt.part002` | `5974a6e5764d83b432d6381b013275c77f36b9886828821e0f533cb8d4032244` |
| `encoder_chunks/encoder.pt.part003` | `81c0ee1a3163053a823dd233e11aef9851b2eb3a1f33c6a3a098fed1b420a6ae` |
| `encoder_chunks/encoder.pt.part004` | `422266d52c005faae142f6e81eb937aad1fdf3f8f3ea8ea54310d9a6ff638b4c` |
| `encoder_chunks/encoder.pt.part005` | `db4cd2ad83135bc40f9aeb3fd2757b022693a44ec0ccfc09097b69a6d3332b5c` |
| `encoder_chunks/encoder.pt.part006` | `cf0f38ccfe02adf12bee75a3cc2f8c735f102778caff39b6748bffe6dccbb1d1` |
| `encoder_chunks/encoder.pt.part007` | `01d1d650a8e66a92f625c7a23a0e3f7b337ec9c7e4b831a7bbd3a6814bd9791a` |
| `encoder_chunks/encoder.pt.part008` | `66fdcf9d1f939fcc5f08c57d00616c08171a6a43cbd1ae25420e2dcb745b669e` |
| `encoder_chunks/encoder.pt.part009` | `b443eb2a8a28ed651e31325258ac371be7150ebf0cf1a8212fa6c5ba53c83ac4` |
| `export.json` | `ee368c20f8a0bda58a2a1ce8e51994d8e793c92644c3ebb4db899132ce55fa1c` |
| `head_final.pt` | `52bc495bc4c461cb0ea3804b22215ec143f72700ece462bccb4c3093765dcda8` |
| `journal_manifest.json` | `05992d9806baca1fa311570792338b6f593cbede215ca1cf47df4317a0f3bb3f` |

**Local checks (D-092).** CPU unless stated, on public training records. These are plumbing checks only:
those records are training data.

- *Organiser flows*: the organisers' unmodified `train_model.py` and `run_model.py`, 200 records, each run
  from a fresh empty model folder.
  - Mode (c) train-then-run, mode (c) run-only, and plain `run_model.py -m model_v2c/` all exit 0.
  - Each scores 200/200 records with the pinned bytes and reproduces the head's in-sample logits within
    4.3e-06.
  - The manifest and the folder match every pin.
- *Robustness probe* (`scripts/container/probe_robustness.py --model model_v2c`;
  `results/container/robustness_model_v2c.json`): 84 variants of 4 records, 0 not ok. The variants cover
  other rates, 5–60 s durations, flat and NaN leads, missing demographics, other gain and units, and renamed,
  reordered and extra channels.
- *Systematic rate check* (`--rates-only`, 50 SaMi-Trop + 50 CODE-15% records of ≥ 9.5 s;
  `results/container/rate_check_model_v2c.json`): resampling to 300 / 500 / 600 / 1000 Hz changes the logit by
  a mean of +0.009 / +0.008 / +0.009 / +0.012 (SD 0.02–0.03, max |Δ| 0.18), against a logit SD of 3.32 across
  the records. There is no block offset.
- *Inference time* (single-record mode, as `run_model.py` calls it;
  `results/container/timing_model_v2c_*.json`):
  - CPU, 8 threads: 0.25 s per record (median 0.25, p95 0.30). SaMi-Trop 3's 53,444 records take ≈ 3.8 h,
    8% of the 48 h limit.
  - One A6000 GPU: 0.10 s per record (≈ 1.5 h).
  - Model load: 3 s.

The published entry 2813 is not in the container; its per-cohort test scores are the comparator (§4).

## 3. How the model was chosen

**The S4C programme** (`docs/journal/S4C_IMPROVE.md`, D-074 onward) searched inside the SwissBeatsNet approach
(A2 item 1) for the recipe with the higher expected Challenge score. Its rules:
- selection on inner fold 3 of each outer fold's training pool only (project rule 4);
- the test-aligned composite `T3_test_composite` as primary (one analogue per test cohort);
- A2's guards (rule 6);
- everything fixed before the results it judges.

**Wave A** (D-084):
- E1, the MIMIC-only MSE encoder continued on the fold's training pool, qualified **at tier 1** as a single
  encoder:
  - composite +0.058 [+0.033, +0.082] over base arm C;
  - 4/4 folds positive;
  - Holm-adjusted one-sided p 0.012 over seven variants;
  - every guard held.
- E1 is the encoder of this model.
- Score-level stacks of E1 with MIMIC-only heads were then chosen by the declared combination step and
  wave B (`cmens_e1`, `e3_cmens_e1`; D-085, D-087).
- Wave C (D-091) found no single-model method that beat them by ≥ +0.010 without stacking.

**The author then dropped stacking** for consistency with the CinC paper's single model (D-092). Of the
single-encoder recipes, E1 alone was wave A's tier-1 winner. It was also the better of the two Track-B single
models against the stack: −0.007 on the matched composite on inner fold 3, against the soup's −0.010. It was not
non-inferior to the stack under C1's Track-B rule there: one-sided lower bound −0.015, mostly the ELSA analogue.
That cost is accepted by the author and stated here.

The provenance reason of D-067 still holds:
- `good_disco` is not used;
- every pretraining corpus behind `model_v2c/` is documented: MIMIC-IV-ECG v1.0 and our training records.

**Outer-fold confirmation.** This is reporting only and cannot change the model
(`results/experiments/s4c_final_confirmation_e1.md`).
- E1's fold-wise outer runs, 5 folds × 3 head seeds, are paired with the comparator's runs of the same fold and
  head seed. Each fold takes the mean over seeds, then a t interval is taken over folds.
- Fold 0's E1 encoder is the D-064 pilot (flagged); folds 1–4 alone agree in direction and verdict.

| frame (folds 0–4) | E1 alone | − base arm C [95% CI] (folds > 0) | − good_disco [95% CI] (folds > 0) | − `model_v2b` recipe [95% CI] |
|---|---|---|---|---|
| T3 composite | 0.427 | +0.038 [+0.014, +0.062] (5/5) | +0.006 [−0.006, +0.017] (4/5) | +0.000 [−0.004, +0.004] |
| REDS-II analogue | 0.392 | −0.003 [−0.014, +0.008] (2/5) | −0.007 [−0.023, +0.008] (1/5) | −0.006 [−0.016, +0.004] |
| SaMi-Trop 3 analogue | 0.771 | +0.104 [+0.077, +0.131] (5/5) | +0.011 [+0.006, +0.015] (5/5) | +0.006 [−0.004, +0.017] |
| ELSA-Brasil analogue | 0.118 | +0.013 [−0.038, +0.064] (3/5) | +0.014 [−0.009, +0.037] (4/5) | −0.000 [−0.005, +0.005] |
| `L2_hard` | 0.575 | +0.047 [+0.029, +0.064] (5/5) | +0.004 [−0.008, +0.016] (3/5) | +0.003 [−0.005, +0.010] |
| `L2_P2_near_normal` | 0.309 | +0.002 [−0.014, +0.019] (4/5) | +0.003 [−0.023, +0.028] (3/5) | −0.004 [−0.018, +0.010] |
| all-records TPR@5% | 0.445 | +0.016 [+0.009, +0.024] (5/5) | +0.010 [+0.001, +0.018] (5/5) | +0.000 [−0.005, +0.006] |
| all-records AUROC | 0.862 | +0.005 [+0.003, +0.008] (5/5) | +0.002 [+0.000, +0.005] (4/5) | +0.000 [−0.001, +0.001] |

On the outer folds E1 alone equals the superseded stack (composite +0.000 [−0.004, +0.004]).

**A1 item 3 ("better than good_disco") is not met.**
- The fold-clustered interval on `L2_hard` includes 0: +0.004 [−0.008, +0.016].
- The interval on all-records TPR@5% excludes 0: +0.010 [+0.001, +0.018]. No guard is lost.
- The paper therefore reports **parity with `good_disco`** on `L2_hard` and the composite, with a small
  all-records gain, and the gain over base arm C as measured.
- The fold-wise numbers belong to the fold-specific E1 encoders. The container's E1-final saw every fold and has
  no internal held-out number.

## 4. Primary metric and reporting format (unchanged from v1)

- Primary: the Challenge score (TPR in the top 5%) per test cohort, as computed
  by the organisers; AUROC per cohort secondary.
- Reported per cohort and as the mean over the three, with ELSA-Brasil given
  the same prominence as the mean.
- Comparator: submission 2813's published per-cohort scores (REDS-II 0.286,
  SaMi-Trop 3 0.320, ELSA-Brasil 0.071; mean 0.226). This comparison is
  **before-and-after and uncontrolled** (different encoders, split protocol,
  label handling and training procedure); the text says so every time it is
  made.

## 5. Submission mode (c) — the exact steps (D-059 item 5, for `model_v2c/`)

These run on the branch whose URL goes into the submission form, and are not done here. In this repository
`model_v2c` is a symlink into shared derived storage and is gitignored (`/model_v2c`). Git stores a symlink as
a link, so the submission branch must carry the folder as real files.

1. Start from the commit that freezes this file, in a working copy off the user volume (on the docker host).
   Branch and materialise the folder:

       git switch -c submission_v2c <commit>
       rsync -aL data/derived/swissbeatsnet_250hz/model_v2c/ model_v2c/
       git add -f configs/registered_model_pins_v2c.json model_v2c/journal_manifest.json \
           model_v2c/export.json model_v2c/head_final.pt model_v2c/encoder_chunks

   That is 13 files (≈ 0.45 GB). Every chunk is at most 48 MiB, under a git host's 100 MB file limit.
2. Dockerfile, after the three "DO NOT EDIT" lines:

       COPY ./model_v2c /challenge/registered_model
       ENV SBN_SUBMISSION_MODE=registered_folder
       ENV SBN_REGISTERED_PINS=configs/registered_model_pins_v2c.json
       RUN SBN_REGISTERED_MODEL_DIR=/challenge/registered_model \
           python -m src.container.submission verify

   The `RUN` step fails the build, not the shot, if any byte differs from the pins.
3. Re-check all 13 sha256s in a fresh clone of that commit, with either of:
   - `SBN_REGISTERED_PINS=configs/registered_model_pins_v2c.json python -m src.container.submission verify model_v2c`;
   - `hashlib` alone against the `files` map of the pins.
4. Mode (c) then scores the pinned bytes in either organiser flow:
   - `train_model.py` then `run_model.py`: the pinned files are copied into the mounted model folder and
     re-verified; there is no training.
   - Only `run_model.py` on an empty mount: the pinned folder is verified and loaded in place.

   A mounted folder that holds `model.pth` but no manifest still falls back to the anchor path, with a loud
   warning (D-059 item 6, unchanged).

Submitting is a human action; nothing in this file builds, pushes or submits.

## 6. Analysis plan (unchanged from v1 except the model it refers to)

**Confirmatory** (the only comparisons that may support an abstract claim):

- C1 — Phenotype-specific failure persists: for the submitted model ELSA-Brasil
  is the lowest of the three cohorts on both TPR@5% and AUROC.
- C2 — The submitted model against 2813, per cohort, against the predictions
  in §7.

**Exploratory** (separate, labelled subsection; no abstract claim): anything
else, including comparisons with other teams' published scores and any
decomposition of the returned numbers.

Intervals, where per-record outputs are returned, describe sampling within
this single run, not run-to-run variability (S7.6).

## 7. Registered predictions (restated for `model_v2c`; P-1 gains the AUROC ranking clause)

The predictions keep v2's tolerances. Their bases are restated for the registered model: E1's fold-wise outer
runs in the registry, five outer folds × three head seeds (D-092). P-1 gains one clause at the freeze (D-099), the
AUROC ranking, so that it tests C1 as §6 states it.
**Confirmed by the author on 2026-10-28.**

- **P-1 (C1).** ELSA-Brasil TPR@5% < min(REDS-II, SaMi-Trop 3) TPR@5%, ELSA-Brasil AUROC < min(REDS-II,
  SaMi-Trop 3) AUROC, and ELSA-Brasil AUROC < 0.60.
  - Basis: E1 shows the same near-normal/abnormal phenotype gap as `good_disco`.
    - Raw six-label P2 gap: 0.413 (the anchor's 0.412).
    - Duration-aware `L2_P2_gap`: 0.285 (the anchor's 0.318).
  - Its ELSA-Brasil analogue (`L2_P2n_code_near_normal`) is 0.118 TPR@5% and 0.622 AUROC.
  - The AUROC bound does not come from the analogue, which is above it. Analogues rank candidates and do not
    forecast cohort scores (D-074). The bound rests on the published ELSA-Brasil results: 2813 reached AUROC 0.525,
    and the field median collapses on ELSA-Brasil. The analogue overstates ELSA-Brasil because its negatives are
    CODE-15% records, not a screening population.
- **P-2 (C2).** No material change from 2813.
  - Each per-cohort TPR@5% falls within ±0.05 of 2813's published value (REDS-II 0.286, SaMi-Trop 3 0.320,
    ELSA-Brasil 0.071).
  - The three-cohort mean falls within ±0.03 of 0.226.
  - Basis:
    - The submitted model keeps 2813's architecture family, head recipe and preprocessing.
    - It is at parity with the re-baselined 2813 recipe on the test-aligned composite (+0.006 [−0.006,
      +0.017]) and on `L2_hard` (+0.004 [−0.008, +0.016]).
    - It shows a small all-records gain (TPR@5% +0.010 [+0.001, +0.018]) (§3).
    - None of these internal differences reaches the tolerance.
- **P-3 (battery warrant, D-023, quoted).** "The battery is characterised,
  not validated: it tracks degradation of known, within-corpus type; it says
  nothing verified about the ELSA-Brasil shift itself." The shot tests the
  battery on exactly one configuration: P-1 is its phenotype prediction; it
  makes no prediction about acquisition robustness, which it does not track.

Each prediction is reported as held or not held, whichever way it falls.
