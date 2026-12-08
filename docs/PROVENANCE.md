# Provenance of the frozen and pre-registered configs

Written by `python -m src.provenance` from `git log` and `results/shifted_access_log.csv`. Dates are the author dates stored in git (local time of the author, offset shown). `results/` is not in git, and the date on a result file only shows when the zip was unpacked on this laptop, so result-file dates are not used here. 'Ancestor' means the config's first commit is part of the history of the commit that did the scoring, so the config already existed in that code.

## 1. Commits per config

| Config | What it is | First commit | Date of first commit | Later commits | Subject of first commit |
|---|---|---|---|---|---|
| configs/final_plan_rules.yaml | selection rule v3 for the lab-only final design | 030f9fe | 2026-12-06T12:36:42+05:00 | none | pre-register final plan rules v3 and the stress phrase bank |
| configs/operating_point.yaml | selection rule v1 (operating point) | 3b9c75d | 2026-12-04T21:38:47+05:00 | none | pre-register operating point rule |
| configs/operating_point_v2.yaml | selection rule v2 (operating point) | 2f0f956 | 2026-12-05T16:39:23+05:00 | none | pre-register operating_point_v2 |
| configs/calibration.yaml | calibration, selective-prediction and hard-validation rules | 3e200a4 | 2026-12-06T12:36:42+05:00 | none | pre-register calibration, selective-prediction and hard-validation rules |
| configs/stress.yaml | stress-test settings | 8dfcdcf | 2026-12-06T12:36:42+05:00 | cca706f (2026-12-06), 5a8b416 (2026-12-06) | pre-register stress-test settings |
| configs/ood.yaml | out-of-distribution test settings | a6640cb | 2026-12-06T12:36:42+05:00 | none | pre-register OOD test settings |
| configs/scoring.yaml | scoring plan for the lab-only designs (hashed into the frozen lab-only plan) | c97d1c7 | 2026-12-05T17:15:02+05:00 | none | pre-register scoring plan (Phase 4A) |
| configs/frozen_final.yaml | FROZEN lab-only final plan (temperatures, tau, bias b, ensemble members) | 1fdfe56 | 2026-12-07T00:16:42+05:00 | none | Phase 4B: commit the frozen lab-only final plan from the real run (config only, written before any PlantDoc sc |
| configs/frozen_final.sha1 | hash of the frozen lab-only plan | 1fdfe56 | 2026-12-07T00:16:42+05:00 | none | Phase 4B: commit the frozen lab-only final plan from the real run (config only, written before any PlantDoc sc |
| configs/field_split.yaml | rule for the field (PlantDoc) train/validation/test split | 50890b0 | 2026-12-07T17:48:59+05:00 | none | pre-register field split rule (Phase 4C, config only, before any Phase 4C number) |
| configs/field_adapt.yaml | field-adaptation initial models, recipe grid and selection rule v4 | 28b9b97 | 2026-12-07T17:48:59+05:00 | none | pre-register field-adaptation inits, recipe grid and selection rule v4 (Phase 4C, config only) |
| configs/field_calibration.yaml | field calibration, not-sure threshold and bias rules | 832406d | 2026-12-07T17:48:59+05:00 | none | pre-register field calibration, not-sure threshold and bias rules (Phase 4C, config only) |
| configs/scoring_field.yaml | scoring plan for the field-adapted model | dc62d7c | 2026-12-07T17:53:41+05:00 | none | pre-register field-adapted scoring plan in its own file (scoring.yaml is hashed into the frozen 4B plan; confi |
| configs/frozen_field.yaml | FROZEN field-adapted plan | 46c5ceb | 2026-12-08T20:40:28+05:00 | none | Phase 4C: frozen field plan regenerated from the saved results of the real run (config only, before any scorin |
| configs/frozen_field.sha1 | hash of the frozen field-adapted plan | 46c5ceb | 2026-12-08T20:40:28+05:00 | none | Phase 4C: frozen field plan regenerated from the saved results of the real run (config only, before any scorin |
| configs/field_split.sha1 | hash of the saved field split | 46c5ceb | 2026-12-08T20:40:28+05:00 | none | Phase 4C: frozen field plan regenerated from the saved results of the real run (config only, before any scorin |

For configs with later commits, the subject of each later commit:

- configs/stress.yaml, cca706f (2026-12-06T12:59:14+05:00): Phase 4B: stress, shortcut, explain, failures entry points and OOD runner (CPU smoke on tiny models); stress.yaml quoting fix (syntax only, values unchanged)
- configs/stress.yaml, 5a8b416 (2026-12-06T12:50:03+05:00): pre-register stress subsample and seed (still before any Phase 4B number)

## 2. When the PlantDoc set was scored, and which configs existed then

The access log has 54 scoring rows (file lines including the header: 55). Each row records the git commit of the code that did the scoring and a timestamp without a time zone. Rows are grouped below by that commit and by day.

| Scoring commit | Commit date | Log day | Rows | Experiments (first seeds listed) |
|---|---|---|---|---|
| f177a3a | 2026-12-01T22:16:46+05:00 | 2026-12-03 | 18 | a0_image_only, a1_image_text_crop_only, a1_image_text_full, a1_text_only, a2_cross_attention, a2_late |
| f177a3a | 2026-12-01T22:16:46+05:00 | 2026-12-04 | 12 | a3_ce_label_smoothing, a3_focal, a4_mobilenet_v3_small, a4_resnet18 |
| 5be1f0a | 2026-12-08T22:13:20+05:00 | 2026-12-08 | 24 | e1_distill_mobilenet, fa_fused_R5, q1_int8_a4_resnet18, q2_int8_a1_image_text_full, q2_int8_r2_bgmix_fused, r1a_photometric_image, r1b_bgmix_image, r2_bgmix_fused |

If the log timestamps are UTC, the time between the scoring commit and the first row it scored is:

- f177a3a: commit time 2026-12-01 17:16 UTC, first scored row 2026-12-03T11:30:44, difference 2534 minutes (after the commit).
- 5be1f0a: commit time 2026-12-08 17:13 UTC, first scored row 2026-12-08T17:22:25, difference 9 minutes (after the commit).

### Which configs were already committed in the code that scored each group

| Scoring commit | Rows | final_plan_rules | operating_point | operating_point_v2 | calibration | stress | ood | scoring | frozen_final | field_split | field_adapt | field_calibration | scoring_field | frozen_field |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| f177a3a | 30 | NOT an ancestor | NOT an ancestor | NOT an ancestor | NOT an ancestor | NOT an ancestor | NOT an ancestor | NOT an ancestor | NOT an ancestor | NOT an ancestor | NOT an ancestor | NOT an ancestor | NOT an ancestor | NOT an ancestor |
| 5be1f0a | 24 | committed before | committed before | committed before | committed before | committed before | committed before | committed before | committed before | committed before | committed before | committed before | committed before | committed before |

'committed before' = the config's first commit is an ancestor of the scoring commit. 'NOT an ancestor' = the scoring code was older than the config's first commit (or on a different line of history), so the config did not yet exist when those rows were scored.

## 3. Order of events, as the files show it

- 2026-12-03T11:30:44  access log: 18 scoring rows with code commit f177a3a, log timestamps 2026-12-03T11:30:44 to 2026-12-03T11:44:31 (no time zone stored)
- 2026-12-04T13:46:48  access log: 12 scoring rows with code commit f177a3a, log timestamps 2026-12-04T13:46:48 to 2026-12-04T14:10:04 (no time zone stored)
- 2026-12-04T21:38:47  commit 3b9c75d: configs/operating_point.yaml first committed (selection rule v1 (operating point))
- 2026-12-05T16:39:23  commit 2f0f956: configs/operating_point_v2.yaml first committed (selection rule v2 (operating point))
- 2026-12-05T17:15:02  commit c97d1c7: configs/scoring.yaml first committed (scoring plan for the lab-only designs (hashed into the frozen lab-only plan))
- 2026-12-06T12:36:42  commit 030f9fe: configs/final_plan_rules.yaml first committed (selection rule v3 for the lab-only final design)
- 2026-12-06T12:36:42  commit 3e200a4: configs/calibration.yaml first committed (calibration, selective-prediction and hard-validation rules)
- 2026-12-06T12:36:42  commit 8dfcdcf: configs/stress.yaml first committed (stress-test settings)
- 2026-12-06T12:36:42  commit a6640cb: configs/ood.yaml first committed (out-of-distribution test settings)
- 2026-12-07T00:16:42  commit 1fdfe56: configs/frozen_final.yaml first committed (FROZEN lab-only final plan (temperatures, tau, bias b, ensemble members))
- 2026-12-07T00:16:42  commit 1fdfe56: configs/frozen_final.sha1 first committed (hash of the frozen lab-only plan)
- 2026-12-07T17:48:59  commit 50890b0: configs/field_split.yaml first committed (rule for the field (PlantDoc) train/validation/test split)
- 2026-12-07T17:48:59  commit 28b9b97: configs/field_adapt.yaml first committed (field-adaptation initial models, recipe grid and selection rule v4)
- 2026-12-07T17:48:59  commit 832406d: configs/field_calibration.yaml first committed (field calibration, not-sure threshold and bias rules)
- 2026-12-07T17:53:41  commit dc62d7c: configs/scoring_field.yaml first committed (scoring plan for the field-adapted model)
- 2026-12-08T17:22:25  access log: 24 scoring rows with code commit 5be1f0a, log timestamps 2026-12-08T17:22:25 to 2026-12-08T17:53:38 (no time zone stored)
- 2026-12-08T20:40:28  commit 46c5ceb: configs/frozen_field.yaml first committed (FROZEN field-adapted plan)
- 2026-12-08T20:40:28  commit 46c5ceb: configs/frozen_field.sha1 first committed (hash of the frozen field-adapted plan)
- 2026-12-08T20:40:28  commit 46c5ceb: configs/field_split.sha1 first committed (hash of the saved field split)

The commit dates carry an offset (+05:00 = Pakistan time); the log timestamps do not. Kaggle machines usually run on UTC, which would put a log time five hours earlier than the same moment in Pakistan time, but the log does not say, so the merged list above is only exact to within that offset.

## 4. What the files show about the selection rules v1, v2 and v3

- `results/operating_point_v2.json` contains: v1_winner = a0_image_only, winner = r2_bgmix_fused, best_clean_design = a1_image_text_full, best_distorted_design = r2_bgmix_fused.
- `results/final_design.json` contains: rule = v3 (configs/final_plan_rules.yaml), winner = ENS_M.
- The v1 rule file (operating_point.yaml) was committed first, v2 (operating_point_v2.yaml) next and the v3 rule (final_plan_rules.yaml) last (dates in section 1). The v2 result file names the v1 winner, so v2 was written after the v1 result existed. The v3 file's own commit subject says it was pre-registered; the sensitivity of the v3 winner to the tolerance is in `results/final_design.json` (key `sensitivity`).
- The first PlantDoc scorings in the log (round one: a0 to a4 designs) carry an older code commit than every selection-rule file; compare the table in section 2.

