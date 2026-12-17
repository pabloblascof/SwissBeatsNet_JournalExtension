# SwissBeatsNet: ECG-based detection of Chagas disease

Code for our Physiological Measurement paper on self-supervised ECG detection of Chagas disease (focus issue on
the detection of neglected tropical diseases from cardiac signals). It extends our entry to the George B. Moody
PhysioNet Challenge 2025.

The repository holds the code, the results registry from which every number, table and figure of the paper is
generated, the method records of the competing Challenge entries, and the registrations of our two held-out runs.

![Study design](docs/assets/study_design.png)

*Study design: three released training corpora (MIMIC-IV-ECG for pretraining only), patient-disjoint internal
evaluation, and two registered models scored once by the organizers on the three hidden test cohorts.*

![Detection by ECG phenotype](docs/assets/phenotype.png)

*What the models detect: sensitivity is highest for positives with conduction or rhythm abnormalities and
lowest for those with a near-normal ECG (panels a, b); the negatives scored highest share the same phenotype
(panel c).*

## Branches and tags

| Reference | Content |
|---|---|
| `main` | The analysis code of the paper (this README). |
| tag `entry-F32` (commit `8981769`) | Focus-issue entry F32, the registered ECG model, exactly as scored by the organizers, with its weights. |
| tag `entry-F33`, branch `age-sex-baseline` (commit `51309f7`) | Focus-issue entry F33, the registered age-and-sex baseline, exactly as scored. |

## Registrations

Both held-out runs were registered before the organizers scored them. `docs/registrations/` holds the two
registration documents as frozen (`registration-v2` for F32, `registration-v3` for F33). The published copies
differ from the frozen files only in local storage paths, replaced by the relative `data/` paths used here, and
in one internal file name. SHA-256 of the frozen originals: `REGISTRATION_v2.md`
`dd93b926b773a8d6f83f19298d412b7ddf038a193485f78a1e589423a6d7bbb9`, `REGISTRATION_v3.md`
`6cfb51b4dad02399d4fe02f9a84110401bf5f0fbc6a7a3e213f9dd1f37ada6b3`.

## Layout

```
team_code.py, train_model.py, run_model.py, helper_code.py   Challenge entry points (organizers' interface)
prepare_*_data.py                                             CODE-15%, SaMi-Trop, PTB-XL -> WFDB converters
team/, mm_mae/, st_mem/                                       model code of the Challenge entry (ST-MEM ViT, per-lead MAE)
src/
  data/        metadata join, patient-disjoint splits, signal caches, MIMIC-IV-ECG index
  objectives/  self-supervised pretraining objectives and the per-lead encoder
  train/       classifier heads and fine-tuning
  eval/        the metric module (wraps the organizers' scoring code) and registry I/O
  compass/     evaluation frames: corruptions, near-normal and hard-negative frames, worst group
  baselines/   logistic models, gradient boosting, 1D ResNet, the Jidling et al. reference model, ST-MEM
configs/       one YAML per run; configs/splits/frozen_splits.json holds the frozen patient-disjoint folds
scripts/
  data/        corpus conversion and cache building
  experiments/ experiment drivers and analyses (phenotype, acquisition, leave-one-corpus-out, held-out runs)
  paper/       registry -> LaTeX tables, number macros and figures
  container/   packaging of the two registered focus-issue entries
tests/         unit tests
```

## Setup

```bash
conda env create -f environment.yml    # or: pip install -r requirements.txt
make test                              # unit tests
```

## Data

All training data are public; none is redistributed here.

- CODE-15% and SaMi-Trop (Zenodo, CC BY 4.0), with the Chagas labels distributed by the Challenge; PTB-XL 1.0.3
  (PhysioNet, CC BY 4.0).
- MIMIC-IV-ECG 1.0 (PhysioNet, ODbL), used for self-supervised pretraining only.

Convert the corpora with `scripts/data/convert_corpora.py` and build the signal caches with
`scripts/data/build_caches.sh`. Paths are relative to the repository root (`data/raw`, `data/derived`,
`data/scratch`). The hidden test cohorts (REDS-II, SaMi-Trop 3, ELSA-Brasil) were never released; their scores
come from the organizers.

## Reproducing the paper

1. Pretrain and evaluate a model: `python -m src.run --config configs/<name>.yaml --seed <n>`. Each run appends
   rows with bootstrap confidence intervals to `results/registry.jsonl`.
2. Regenerate every table, figure and number macro from the registry: `python -m scripts.paper.build`.

To regenerate the tables without rerunning the experiments, decompress the included registry
(`gunzip -k results/registry.jsonl.gz`) and run step 2. Literature values cited in the paper are registry rows tagged `task=literature`.

## Weights

The registered model's weights are in the tree of tag `entry-F32` (`model_v2c/`) and are archived on Zenodo
(DOI to be added on release). The age-and-sex model is a few coefficients in `model_v3/demographics.json` on
`age-sex-baseline`.

## Citation

If you use this code, please cite the paper (reference to be added on publication) and this repository
(`CITATION.cff`).

## Licenses

- Our code: GNU GPL v3 (`LICENSE`).
- `helper_code.py`, `train_model.py`, `run_model.py`: the organizers' Challenge template, BSD 2-Clause
  (`LICENSES/BSD-2-Clause-PhysioNet.txt`).
- `mm_mae/`: GNU GPL v3 (`mm_mae/LICENSE`).
- `st_mem/repo/` and `team/st_mem_processing.py`: ST-MEM (Na et al., ICLR 2024), CC BY-NC 4.0 (`st_mem/repo/LICENSE`); its non-commercial
  terms apply to that code and to models built from its pretrained weights.

## Authors

See `AUTHORS.txt`.
