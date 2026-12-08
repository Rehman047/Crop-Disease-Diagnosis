# Code map for the oral exam

This is a plain-words map of the repository: what each file does, which phase made it, the command that runs it and the file it writes. It holds no results; every number is in `docs/REPORT_NUMBERS.md`, and it is the only place to quote them from. Paths starting with `results/` are produced by running the code and are not stored in git.

## Data flow, from photos to the numbers in the report

1. **Photos in.** `src/data.py` reads the PlantVillage folders (the lab photos used for training), keeps the crop and disease names that PlantDoc also has, and splits the images 70/15/15 into train, validation and test. Images that look almost the same (same perceptual hash) stay in one split, so a test photo is never a near copy of a training photo. It writes `results/splits/*.csv`, `class_mapping.csv`, `class_dropped.csv` and `duplicate_report.json`.
2. **Notes.** `src/text.py` writes a short synthetic farmer note for each photo from templates and a symptom bank (`configs/symptom_bank.yaml`). The notes are made by code, not by farmers.
3. **Training.** `src/train.py` (driven by `src/run_ablation.py`) trains the image model (EfficientNet-B0, optionally with a small text encoder) for three seeds. It chooses the best epoch on validation macro F1 only. Each run folder `results/runs/<design>/seed_<n>/` holds `best.pt`, `metrics.json` and saved outputs (logits) for the validation and test sets.
4. **Cost and robustness work.** Phase 3 measures size and CPU speed (`src/benchmark.py`), shrinks models (`src/quantize.py`, `src/distill.py`) and draws the trade-off curves (`src/pareto.py`). Phase 4A trains with strong augmentation (`src/augment.py`, `src/corruptions.py`) and repairs the INT8 copies (`src/quantize_diagnose.py`).
5. **Calibration and "not sure" on saved logits.** Phase 4B never retrains. `src/calibrate.py` fits one temperature per model, `src/hc_adjust.py` picks a small bias for the high-cost diseases, `src/selective.py` picks the confidence threshold tau, `src/ensemble.py` builds and ranks the ensembles. All of it works on saved logits from validation halves.
6. **Freezing.** `src/freeze.py` writes `configs/frozen_final.yaml` and its hash before any PlantDoc scoring. After that file is committed, the plan (temperatures, tau, bias, ensemble members) is not edited.
7. **Stress and explanation.** `src/stress.py`, `src/ood.py`, `src/shortcut.py`, `src/explain.py` and `src/failures.py` test the frozen design on the lab test set only (blur, noise, other crops, background cues, Grad-CAM, failure cases).
8. **The field set, scored once.** `src/shifted.py` is the only code that loads PlantDoc for scoring. It logs every scoring in `results/shifted_access_log.csv` first and refuses a second scoring of the same run. It saves the PlantDoc logits for every member.
9. **Field report.** `src/field_report.py` reads those saved logits and the frozen plan, builds the ensemble scores and writes `results/field_report/*.csv`. It loads no model and no image.
10. **Field adaptation (an extension beyond the brief's rule).** `src/field_split.py` splits PlantDoc into train, validation and test slices, with near-duplicates kept together. `src/field_train.py` fine-tunes on the train slice, `src/field_select.py` chooses the recipe and calibrates on the validation slice, and `src/freeze_field.py` freezes that plan. The test slice is opened only by `src/shifted.py`.
11. **Report material.** `src/model_card.py`, `src/traceability.py`, `src/report_figures.py`, `src/report_numbers.py` and `src/provenance.py` turn the result files and git history into `MODEL_CARD.md` and the `docs/` files. They only read files.
12. **Demo.** `src/export_demo.py` packs the frozen plans and weights into `demo_bundle/`, and checks that the demo engine reproduces the saved logits. `app/engine.py` and `app/streamlit_app.py` are the demo.

## Where the "PlantDoc once only" rule is enforced

- `src/shifted.py`: reads `results/shifted_access_log.csv` and refuses to score a (design, seed) pair that is already in it unless `--repeat-reason` is given; writes the log row before it scores; a dry run changes nothing and needs `--yes-score-once` to really score.
- `src/freeze.py` and `src/freeze_field.py` (`require_frozen`, `require_frozen_field`): scoring and the field report refuse to run unless the frozen plan exists and matches its hash.
- `src/field_data.py`: the held-out field test slice is refused to any caller except `src.shifted` (checked from the call stack).
- `src/metrics.py` holds the metric functions so that training code does not import PlantDoc code through `evaluate.py`; `src/evaluate.py` imports `shifted` only inside functions.
- `tests/test_isolation.py`: checks in fresh processes that training, selection and calibration modules never import `src.shifted`.
- `notebooks/05_scoring.ipynb`: both real scorings sit behind flags that are `False` by default, and the notebook stops if the access log does not have the expected number of lines.
- Phase 5 code (`src/export_demo.py`, `src/report_*.py`, `src/findings.py`, `src/provenance.py`, `app/`) never imports `src.shifted`; `tests/test_phase5_docs.py` checks this.

## Source modules (`src/`)

| Module | Phase | What it does | Command | Writes |
|---|---|---|---|---|
| `utils.py` | 1 | Seeds, config loading, small helpers. | imported | - |
| `data.py` | 1 | Finds the datasets, matches class names, splits without leakage, makes loaders and transforms. | called by the notebooks and `train.py` | `results/splits/`, `class_mapping.csv`, `class_dropped.csv`, `duplicate_report.json` |
| `metrics.py` | 1 | Macro F1, high-cost recall, ECE and other metric functions (no dataset code). | imported | - |
| `plots.py` | 1 | Plot helpers. | imported | - |
| `model.py` | 2 | Image trunk, text encoder and the three fusion types. | imported | - |
| `text.py` | 2 | Synthetic notes and the small text encoder. | imported | `results/text/notes_*.csv` |
| `train.py` | 1-2 | Training loop. Selects the epoch on validation macro F1. | `python -m src.train --config configs/baseline.yaml` | `results/runs/<design>/seed_<n>/` |
| `plan.py` | 2 | Lists the experiments and the ablation groups. | imported | - |
| `run_ablation.py` | 2 | Trains and evaluates every experiment of an ablation group. | `python -m src.run_ablation --ablation A1` | `results/ablation_*.csv` and plots |
| `evaluate.py` | 1-2 | Per-run test metrics and group tables; the PlantDoc call is imported lazily. | `python -m src.evaluate` | `metrics.json`, group tables |
| `shifted.py` | 1-4C | The only PlantDoc scoring code, with the once-only guard. | `python -m src.shifted --score-new-designs` (dry run) | `logits_shifted*.npz`, `metrics.json` (shifted part), `results/shifted_access_log.csv` |
| `benchmark.py` | 3 | Times every design in one session on one machine. | `python -m src.benchmark` | `results/efficiency/benchmark.csv` |
| `quantize.py` | 3 | INT8 post-training quantisation. | `python -m src.quantize` | `q1_int8_*` runs |
| `distill.py` | 3 | Distils a student model from a teacher. | `python -m src.run_ablation --ablation E1` | `e1_distill_mobilenet` runs |
| `pareto.py` | 3 | Accuracy against cost fronts. | `python -m src.pareto` | `results/efficiency/pareto_table.csv` |
| `operating_point.py` | 3-4A | Applies the pre-registered operating-point rules (v1 and v2). | `python -m src.operating_point` | `results/operating_point*.json` |
| `text_sweep.py` | 3 | How the model reacts to worse and worse notes. | `python -m src.text_sweep` | `results/efficiency/text_sweep*.csv` |
| `corruptions.py` | 4A | Eight image corruptions with five severities; builds the distorted validation set. | imported | - |
| `augment.py` | 4A | Strong augmentation and background replacement for the robust designs. | imported by `train.py` | - |
| `quantize_diagnose.py` | 4A | Finds why INT8 broke and repairs it step by step. | `python -m src.quantize_diagnose` | `results/efficiency/quantize_fix_report.json`, `q2_int8_*` runs |
| `logits_inventory.py` | 4B | Checks and regenerates saved logits for every design. | `python -m src.logits_inventory` | `logits_*.npz`, `results/efficiency/logits_inventory.csv` |
| `calibrate.py` | 4B | Temperature scaling and calibration metrics. | `python -m src.calibrate` | `results/calibration/` |
| `hc_adjust.py` | 4B | Bias for the high-cost diseases. | `python -m src.hc_adjust` | `results/hc_adjust/` |
| `selective.py` | 4B | "Not sure" threshold tau and risk-coverage tables. | `python -m src.selective` | `results/selective/` |
| `ensemble.py` | 4B | Ensembles, flip augmentation and selection rule v3. | `python -m src.ensemble` | `results/final_design/candidates.csv`, `results/final_design.json` |
| `freeze.py` | 4B | Writes and checks the frozen lab-only plan. | `python -m src.freeze` | `configs/frozen_final.yaml`, `configs/frozen_final.sha1` |
| `stress.py` | 4B | Image and text stress tests on the lab test set. | `python -m src.stress` | `results/stress/` |
| `ood.py` | 4B | Detects images from other crops and from far away. | `python -m src.ood` | `results/ood/ood_metrics.csv` |
| `shortcut.py` | 4B | Tests whether the model reads the background or colour instead of the leaf. | `python -m src.shortcut` | `results/shortcut/shortcut.csv` |
| `explain.py` | 4B | Grad-CAM, leaf-mass share, text attribution. | `python -m src.explain` | `results/explain/` |
| `failures.py` | 4B | Collects confident mistakes with a hypothesis for each. | `python -m src.failures` | `results/failures/` |
| `field_report.py` | 4B-4C | Field tables from saved PlantDoc logits, with and without the extension. | `python -m src.field_report [--extension]` | `results/field_report/` |
| `field_split.py` | 4C | Splits PlantDoc into train, validation and test slices. | `python -m src.field_split` | `results/field_split.csv` |
| `field_data.py` | 4C | Loads the field slices and refuses the test slice to everyone but `shifted.py`. | imported | - |
| `field_train.py` | 4C | Fine-tunes on the field train slice. | `python -m src.field_train` | `results/runs/fa_*` |
| `field_select.py` | 4C | Chooses the recipe on the validation slice; calibrates it. | `python -m src.field_select grid` | `results/field/` |
| `freeze_field.py` | 4C | Writes and checks the frozen field plan. | `python -m src.freeze_field` | `configs/frozen_field.yaml`, `configs/frozen_field.sha1` |
| `restore.py` | 4A-5 | Rebuilds `results/` from the Kaggle result datasets and checks it. | `python -m src.restore` | `results/` |
| `facts.py` | 5 | Readers that give every number shown to a user; missing files give "not yet scored". | imported | - |
| `findings.py` | 5 | Writes the "findings the report must state" from the files. | imported | - |
| `export_demo.py` | 5 | Builds `demo_bundle/` from the frozen plans and runs the parity check. | `python -m src.export_demo --pv-root <folder>` | `demo_bundle/` |
| `model_card.py` | 5 | Generates the model card. | `python -m src.model_card` | `MODEL_CARD.md` |
| `traceability.py` | 5 | Requirement-by-requirement table with MET / NOT MET. | `python -m src.traceability` | `docs/requirements_traceability.md` |
| `report_figures.py` | 5 | Figures and tables for the report, with a CSV beside each. | `python -m src.report_figures --out docs/figures` | `docs/figures/` |
| `report_numbers.py` | 5 | All report numbers in one file with sources. | `python -m src.report_numbers` | `docs/REPORT_NUMBERS.md` |
| `provenance.py` | 5 | Reads git history and the access log for the order of events. | `python -m src.provenance` | `docs/PROVENANCE.md` |
| `demo_test_log.py` | 5 | Runs real and degraded photos through the demo engine. | `python -m src.demo_test_log` | `docs/demo_test_log.md` |

## Demo (`app/`)

| File | What it does |
|---|---|
| `app/engine.py` | Loads the bundle and gives one answer for one photo and an optional note. Order: logits, divide by each member's temperature, average the members, add the bias to the high-cost classes, compare with tau. It also checks photo quality and can draw a Grad-CAM map. No Streamlit code here. |
| `app/streamlit_app.py` | The web page: model choice, photo upload or example, note box, answer or "not sure", quality warning, explanation tab and speed tab. Run with `streamlit run app/streamlit_app.py`. |

## Notebooks (`notebooks/`, all for Kaggle; each is a thin driver that calls `src/`)

| Notebook | Phase | What it does | Main outputs |
|---|---|---|---|
| `01_data_baseline.ipynb` | 1 | Builds the splits and trains and tests the image-only baseline. | `results/splits/`, baseline runs |
| `02_ablations.ipynb` | 2 | Text branch, fusion and the four ablations; holds the first one-time PlantDoc step. | `results/ablation_*.csv`, first access-log rows |
| `03_efficiency.ipynb` | 3 | Distillation, INT8, benchmark, Pareto fronts, operating point, text sweep. | `results/efficiency/` |
| `04a_robust_training.ipynb` | 4A | Robust training, INT8 repair, selection v2. | A5 and q2 runs, `results/operating_point_v2.json` |
| `04b_evaluation.ipynb` | 4B | Calibration, not-sure, ensembles, stress, OOD, shortcut, explanations, failures, freezing. | `results/calibration/`, `selective/`, `stress/`, `ood/`, `explain/`, `configs/frozen_final.*` |
| `04c_field_adaptation.ipynb` | 4C | Field split, fine-tuning, selection, calibration, freezing the field plan; scoring only as a dry run. | `results/field/`, `configs/frozen_field.*` |
| `05_scoring.ipynb` | 5 | Merges the result datasets, checks the log and hashes, shows dry runs, scores PlantDoc once each behind flags, writes the field reports. | `results/field_report/`, `results/shifted_access_log.csv`, `scoring_outputs.zip` |

## Tests (`tests/`)

`python -m pytest -q` runs all of them on small fake data on a CPU. `test_isolation.py` guards the PlantDoc rule; `test_phase5_*.py` cover the demo engine, the app, the generated documents and the bundle exporter; `test_notebook_05*.py` check that the scoring notebook keeps its flags off and finds the datasets.
