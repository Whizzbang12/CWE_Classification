# Semi-supervised learning for rare CWE types in C/C++ vulnerable functions

Code, configurations, manifests, results and figures of a study on one question: does one round of pseudo-labeling help to classify the CWE type of a vulnerable function when only 5%, 10% or 25% of the labels are available, especially for rare classes?

This is a release candidate for author review. Some files wait for review (see "Pending review"). There is no licence file yet.

## Scope

- **RQ1** How does one round of pseudo-labeling compare with supervised training on the same small labeled set, including a supervised baseline with the same number of optimizer steps? **RQ2** How do the differences vary between rare and common classes? **RQ3** Do they also appear on other datasets (BigVul, MegaVul) without further training?
- Data: DiverseVul (train, validation, test); BigVul and MegaVul (external tests). Models: CodeBERT (main), UniXcoder, a code LLM (zero-shot, five-shot) and an adapted router of the published MoEVD method.
- Main result: step-matched supervised training beats standard pseudo-labeling (macro-F1 difference -0.014, interval -0.020 to -0.012). All scores are close to chance. See `results/controlled_experiments/tables.md`.

The repository has two parts. Do not mix their results.

| | Controlled pipeline | Historical notebooks |
|---|---|---|
| What | Fixed protocols, frozen grid of runs, pinned revisions, saved predictions | First study on the historical split, run as notebooks |
| Code | `src/`, `configs/`, `data/manifests/`, `tests/` | `src/notebooks/original/`, `src/notebooks/diagnostics/`, `src/notebooks/model_diagnostics/` (and the data quality notebooks) |
| Needs | Raw data and the pinned public models | Raw data **and private artifacts** of the first study (see "Notebooks") |
| Results | `results/controlled_experiments/` (main evidence) | `results/diagnosis/`, `results/model_diagnostics/` |

## Layout

```
configs/      environment/ (pinned packages), experiments/ (frozen grid, analysis plan, confirmation rule and choice)
data/         manifests/ (protocols and non-vulnerable pools: identifiers and labels only, no code)
docs/         datasets.md
figures/      PNG figures by topic
results/      result tables by topic (no raw code)
src/          data_preparation, data_quality, experiments, model_diagnostics, reproducibility, result_analysis, training,
              notebooks/ (nine unchanged notebooks: original, diagnostics, data_quality, experimental_design, model_diagnostics),
              scripts/ (run_notebooks.py)
tests/        scientific tests (CPU)
```

## Setup

`pip install -r requirements.txt` (Python 3.12 or newer; PyTorch with CUDA for training). The 261 runs used PyTorch 2.8.0, CUDA 12.8, transformers 5.17.0 and bf16 on NVIDIA RTX PRO 6000 GPUs; exact versions are in `configs/environment/`. Pinned revisions: DiverseVul `claudios/DiverseVul` `98c294b3caaa94170e77282f1587ea20c3d59784`; `microsoft/codebert-base` `3b0952feddeffad0063f274080e3c23d75e7eb39`; `microsoft/unixcoder-base` `5604afdc964f6c53782a6813140ade5216b99006`; `Qwen/Qwen2.5-Coder-7B-Instruct` `c03e6d358207e414f1eca0bb1891e29f1db0e242`. Run every command from the repository root. Folders are set by environment variables:

| Variable | Meaning | Default |
|---|---|---|
| `PROJECT_DATA_DIR` | raw datasets (scripts and data quality notebooks) | `./Data` |
| `PROJECT_LOCAL_DIR` | private working folder: caches, run folders, logs, executed notebook copies | `./local` |
| `PROJECT_OUTPUT_DIR` | where `src/training/run.py` writes run folders | `<local>/cloud/runs` |
| `PROJECT_RESULT_RUNS` | finished run folders read by `src/result_analysis` | `PROJECT_OUTPUT_DIR` |
| `PROJECT_CACHE_DIR` | token cache | `<local>/cloud/cache` |
| `PROJECT_EXTERNAL_CODE` | private file with BigVul and MegaVul code of the external test functions | `./data/external_code.parquet` |
| `PROJECT_PROTOCOLS`, `PROJECT_POOL` | protocol and pool manifests | `data/manifests/...` |
| `NOTEBOOK_KERNEL`, `NOTEBOOK_LOG_DIR` | used by `src/scripts/run_notebooks.py` | `python3`, `<local>/logs/notebook_runs` |

## Data and external artifacts

**Raw datasets** are not included. `docs/datasets.md` lists the sources of DiverseVul, BigVul (`MSR_data_cleaned.csv`) and MegaVul (`megavul_simple.json`). The scripts download DiverseVul from Hugging Face at the pinned revision.

The unchanged notebooks `original/analysis`, `original/big-vul`, `original/diverse-vul` and `original/mega-vul` ignore `PROJECT_DATA_DIR` and read `<repository root>/Data/BigVul/MSR_data_cleaned.csv`, `Data/MegaVul/megavul_simple.json` and (only `diverse-vul`) `Data/DiverseVul/diversevul_20230702.json`. Make the datasets available there with links, so scripts and notebooks see the same files:

```
# Windows (PowerShell). Data and data are the same folder here, so link into data\ (no administrator needed)
New-Item -ItemType Junction -Path data\BigVul -Target <folder with MSR_data_cleaned.csv>
New-Item -ItemType Junction -Path data\MegaVul -Target <folder with megavul_simple.json>
New-Item -ItemType Junction -Path data\DiverseVul -Target <folder with diversevul_20230702.json>
# Linux
mkdir -p Data && ln -s <folder with MSR_data_cleaned.csv> Data/BigVul && ln -s <folder with megavul_simple.json> Data/MegaVul && ln -s <folder with diversevul_20230702.json> Data/DiverseVul
```

On macOS (case-insensitive by default) use the Linux commands with `data/` instead of `Data/`. `.gitignore` ignores these three dataset folders.

**Not in the repository** (size, licence or privacy):

| Artifact | How to get it |
|---|---|
| Run folders of the 261 runs (config, metrics, history, predictions, pseudo-labels; about 1.9 GB) | From the authors; set `PROJECT_RESULT_RUNS`. |
| 34 trained models of those runs (about 17 GB) | From the authors. The analysis does not need them. |
| `data/external_code.parquet` (BigVul and MegaVul code of the external test functions) | Build it (step 3 below). Private: do not publish (licences: BigVul MIT, MegaVul GPL-3.0, plus the licences of the projects). |
| Data quality cache and token cache | Built into `PROJECT_LOCAL_DIR` by the commands below. |
| Historical artifacts of the first study | See "Notebooks". |

## Controlled pipeline

**Prepare the data.** The manifests in `data/manifests/protocols/` (controlled `97e5d2067b125a93`, confirmation `ad50b571adc79ab1`, single_label `ee689b6f2a04787a`, historical `e7db7cb4b9083d9d`) fix every training, validation, test and external function and the label budgets; a changed manifest is refused. With the shipped manifests, run in this order (raw BigVul and MegaVul needed):

```
python -c "import sys; sys.path.insert(0, 'src/data_quality'); import common; common.build_cache()"   # 1. hashes and vulnerable code of all datasets, one pass
python src/data_preparation/build_package.py                                                          # 2. data/external_code.parquet (needs 1)
python src/data_preparation/prepare_data.py --tiers core,baselines,confirmation,labels                # 3. models, DiverseVul code, token cache (needs 2)
```

To rebuild the manifests as well, which needs the historical `results/project_split.csv` (see "Notebooks"), insert after step 1: `python src/scripts/run_notebooks.py --prepare-paths`, then `python src/scripts/run_notebooks.py dataset_integrity_and_leakage cwe_label_analysis split_and_validation_protocols`, then `python src/data_preparation/build_protocols.py` and `python src/data_preparation/build_nonvulnerable_pool.py --protocol controlled` (and `--protocol confirmation`). Duplicate rules: `src/data_quality/policy.py`; second split and validation budgets: `results/experimental_design/`.

**Pseudo-labeling** (`src/training/selection.py`, `pool.py`). All arms choose the same number of pseudo-labels, k = 20% of the vulnerable unlabeled functions, from the teacher's predictions after the same single round.
- *Global confidence selection* (`ssl`, `ssllong`): the k most confident predictions over all classes. `ssl` uses the standard supervised model as teacher, `ssllong` the step-matched supervised model.
- *Class-aware selection* (`sslclass`): same k, but the quotas favour rare classes. Classes are ranked by labeled count; the class at rank l (0 = most labels) gets the sampling rate (n[L-1-l] / n[0])^(1/3), so the rarest class gets rate 1 and the most common class the lowest rate. The rate is applied to the functions the teacher assigns to the class, the quotas are scaled to sum to k, and inside a class the most confident are taken.
- *Mixed-pool selection* (`sslpool`): 15 non-vulnerable functions per vulnerable unlabeled function (from `data/manifests/nonvulnerable_pool/`, no labels) join the candidates; global confidence selection then picks k functions from all candidates, so some pseudo-labels belong to non-vulnerable functions.

**Train.** `configs/experiments/experiment_grid.json` is the frozen grid of 336 runs. Run one run per command, teachers first:

```
python src/experiments/make_experiment_grid.py --check                 # the code reproduces the frozen grid
python src/experiments/scheduler.py --tiers core                       # list a tier's runs in dependency order
python src/training/run.py --grid configs/experiments/experiment_grid.json --run-id controlled-codebert-sup-f05-s0 --output runs
python src/experiments/select_confirmation_variant.py --runs runs      # after the 45 candidate runs, from validation scores only
python src/experiments/scheduler.py --tiers confirmation_improved      # only the chosen method
```

**Executed: 261 of the 336 runs**: tiers core (91), baselines (64), confirmation (46), labels (45) and `confirm_ssllong` (15), chosen by the rule in `configs/experiments/confirmation_selection_rule.json` (record: `confirmation_selection.json`). Not run: `confirm_sslclass` (15), `confirm_sslpool` (30), optional ablations (30). The frozen file sets `keep_model` for four more runs than the code (no effect on results). `src/training/llm_baseline.py` splits a batch that does not fit in GPU memory; about 800 LLM answers were made before that change, so the LLM runs mix batch sizes.

**Analyse** (set `PROJECT_RESULT_RUNS`; the scripts overwrite `results/controlled_experiments/` and `figures/controlled/`):

```
python src/training/verify.py --runs "$PROJECT_RESULT_RUNS"   # saved predictions give the saved scores
python src/result_analysis/score_tables.py
python src/result_analysis/paired_bootstrap.py                # plan fixed before results: configs/experiments/analysis_plan.json
python src/result_analysis/figures.py                         # PNG (PDF files are ignored by git)
python src/result_analysis/make_tables.py
python src/result_analysis/error_cases.py
```

Use `predicted_ids` of the saved predictions, never the argmax of the stored probabilities. Tests: `python tests/test_experiment_pipeline.py --suite portable` (CPU, a few minutes; `python -m pytest tests -q` runs the same suite). Without `--suite portable` it also trains small models.

## Notebooks

The nine notebooks are unchanged, with saved outputs. `original/analysis` is the first study (split seed 1060, full-label reference, label budgets, supervised baseline, one round of SSL, step-matched baseline, RQ3). `diagnostics/diagnosis` and `model_diagnostics/training_pipeline_validation` ask why scores are low (majority-class, TF-IDF and frozen-CodeBERT baselines, truncation at 512 tokens, learning curves, split effect). `data_quality/*` and `experimental_design/*` hold the duplicate, leakage, label and split analyses.

**Working directory.** Their code finds files from the current working directory, so the repository root must be the working directory. Use `python src/scripts/run_notebooks.py [--allow-training] <name>` (saves an executed copy to `<local>/notebook_runs/executed/`; notebooks that train models need `--allow-training`, a GPU and hours), or in VS Code set `jupyter.notebookFileRoot` to `${workspaceFolder}`. Run `python src/scripts/run_notebooks.py --prepare-paths` once: it copies `src/notebooks/original/analysis.ipynb` to `src/analysis.ipynb` (ignored by git), which `data_quality/dataset_integrity_and_leakage` reads, and lists missing private files.

**External historical artifacts** (private, not in the repository; paths relative to the repository root):

| Artifact | Needed by | Produced by / how to get it |
|---|---|---|
| `results/project_split.csv` | `dataset_integrity_and_leakage`, `training_pipeline_validation`, `build_protocols.py`, `build_nonvulnerable_pool.py` | split cell of `original/analysis` |
| `results/baseline/*_unlabeled_proba.npy`, `results/ssl/*_pseudo.csv`, `results/long_baseline/*`, `results/rq3/*`, `results/full_supervised_*.csv` | `dataset_integrity_and_leakage` (cell 8), `training_pipeline_validation`, `original/analysis` (skips finished steps) | `original/analysis` (historical SSL results; GPU, hours) |
| `results/rq3_targets.csv` (raw code of the BigVul and MegaVul test functions) | `dataset_integrity_and_leakage` (cell 14), `split_and_validation_protocols` (cell 17) | RQ3 section of `original/analysis`; never published |
| `results/diagnosis/codebert_cls_*.npy` (frozen embeddings) and `reference_test_predictions.csv` (held back); `reference_train_predictions.csv` and `reference_val_predictions.csv` are included | `training_pipeline_validation` (cells 8, 9) | `diagnostics/diagnosis` |
| `models/diagnosis_reference/` (all-labels reference model) | `training_pipeline_validation` | `diagnostics/diagnosis` |
| `models/baseline/`, `models/ssl/` (30 models of the first study) | `original/analysis` (cells 16, 32) | `original/analysis`; from the authors |
| `results/task01/predictions/full_supervised_test.csv`, `results/task01/reused_models.csv` | `training_pipeline_validation` (cells 9, 17) | re-evaluation of the saved models; from the authors |
| `src/plot_rq2_control.py`, `src/task01_rebuild.py` | `original/analysis` (cells 40, 16) | from the authors |

The tables in `results/data_quality/`, `results/experimental_design/` and `results/model_diagnostics/` that the other notebooks read are in the repository. The saved outputs of `original/diverse-vul`, `original/big-vul`, `original/mega-vul` and `diagnostics/diagnosis` show dataset rows or source code, and those of `diverse-vul`, `big-vul` and `diagnosis` also show local paths. These four notebooks are flagged for release review and were not edited.

## Limitations

- **Historical models.** The 30 models of the first study (October 2026) used an unpinned CodeBERT revision and unrecorded package versions. Their result files were missing when the study was re-checked and were rebuilt from the saved models; some manuscript numbers could not be matched to them. Treat the historical part as a record, not as the main evidence.
- **BF16 inference.** In bf16, padding length changes logits slightly. Checkpoints were chosen with the Trainer's evaluation (dataset order); reported scores come from a second pass sorted by length. The two validation macro-F1 values differ in 223 of 259 training runs (mean absolute 0.00015, largest 0.0030) and in 16 of 45 budget checkpoints (largest 0.0063). Local tests on eight models changed test macro-F1 by at most 0.0006. Do not interpret differences of about 0.001 or less; re-running will not reproduce predictions on other hardware.
- **Checkpoint choice.** In 18 of 259 runs the gap between the best and second-best checkpoint is smaller than that difference, so another inference path might have chosen another checkpoint. This cannot be tested, because those checkpoints were deleted. For new experiments use one inference path and fixed padding.
- **Statistics.** Intervals describe the choice of test projects, not numerical variation or checkpoint choice. Secondary comparisons are not corrected for multiple testing. Scores are close to chance, so small differences have little practical meaning. GPU runs are not bit-for-bit repeatable; seeds 0 to 4 fix the labeled sample and the model start.

## Pending review

- The human label audit: a sample of 150 functions is prepared (`label_audit_sample.csv` is held back); two people must label it before any label accuracy or agreement can be reported. No judgments exist yet.
- The three error cases: an author must check the readings. `error_analysis.md` and `error_cases_code.txt` (source code) are held back; `error_cases.csv` needs the same check.
- Also held back: `results/diagnosis/failure_examples.csv` and `reference_test_predictions.csv` (may contain code).
- The licence choice, the licences of data and notebook outputs, and the four flagged notebooks.
