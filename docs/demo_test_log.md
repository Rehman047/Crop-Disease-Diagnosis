# Demo test log

Written by `python -m src.demo_test_log`. Every row is the real output of the demo engine (`app/engine.py`) for one image file on this laptop (CPU only). The photos are PlantVillage TEST images that exist in the local partial copy of the dataset; degraded copies were made here, saved as JPEG and read back from disk. No PlantDoc image is used. The frozen thresholds were not changed.

Models: `lab_final` = Lab-only final design: ENS_M; `lab_single` = Lab-only single model: r2_bgmix_fused; `lab_int8` = Lab-only INT8: ENS_S_r2_int8; `field_adapted` = Field-adapted (extension): single.

Photo-quality limits in this bundle (`demo_bundle/quality_thresholds.json`): blur below 248.4, brightness below 89.0, glare above 0.05, shorter side below 128 px.

## Start-up and the app code path

The real server (`streamlit run app/streamlit_app.py`, headless) answered its health check after 1.2 s; the target is 30 s. The model weights are loaded when the first photo is processed, not at start-up. The browser upload widget cannot be driven by this test runner, so the example picker stands in for it (the same code runs after the image is chosen).

| step | model | ok | ms | shows |
|---|---|---|---|---|
| first page load (no photo), cold start | - | True | 460 | limits and example picker |
| pick example 1, no note | Lab-only final design: ENS_M | True | 1292 | ANSWER |
| same, with the explanation switched on | Lab-only final design: ENS_M | True | 287 | map drawn (no message) |
| pick example 1, no note | Lab-only single model: r2_bgmix_fused | True | 271 | ANSWER |
| same, with the explanation switched on | Lab-only single model: r2_bgmix_fused | True | 191 | map drawn (no message) |
| pick example 1, no note | Lab-only INT8: ENS_S_r2_int8 | True | 1380 | ANSWER |
| same, with the explanation switched on | Lab-only INT8: ENS_S_r2_int8 | True | 571 | explanation message: The explanation needs gradients, so it is not available for the INT8 model. |
| pick example 1, no note | Field-adapted (extension): single | True | 327 | ANSWER |
| same, with the explanation switched on | Field-adapted (extension): single | True | 277 | explanation message: Field-adapted extension: this model was fine-tuned on a field-photo training slice and goe |

## Summary of what happened (counted from the table below)

- **lab_final**: 36 leaf cases; answered 34, said NOT SURE 2; answered AND wrong 3. Non-leaf pictures (3): answered 1, NOT SURE 2.
- **lab_single**: 36 leaf cases; answered 34, said NOT SURE 2; answered AND wrong 3. Non-leaf pictures (3): answered 0, NOT SURE 3.
- **lab_int8**: 36 leaf cases; answered 28, said NOT SURE 8; answered AND wrong 0. Non-leaf pictures (3): answered 0, NOT SURE 3.
- **field_adapted**: 36 leaf cases; answered 30, said NOT SURE 6; answered AND wrong 1. Non-leaf pictures (3): answered 0, NOT SURE 3.

Confident-and-wrong rows (answered, wrong class, known class): 7. Non-leaf pictures that got an ANSWER: 1.

Photo-quality check on the 5 damaged-photo types (blur, dark, two glare strengths, tiny): it raised a warning on 72 of 80 rows. Of those 80 damaged-photo rows the demo still gave an ANSWER on 66. The quality panel is always shown in the app; 'photo quality too low' is added to the reasons only when the answer is already NOT SURE, and it never changes the answer.

## Time per photo (this laptop, CPU, one photo, empty note; first_call_ms includes loading the weights)

| model | first_call_ms | median_ms | p90_ms | runs |
|---|---|---|---|---|
| lab_final | 657 | 81 | 84 | 10 |
| lab_single | 233 | 30 | 30 | 10 |
| lab_int8 | 1714 | 44 | 91 | 10 |
| field_adapted | 241 | 37 | 38 | 10 |

## Every case (the first photo of each model also pays for loading its weights, so its ms is higher)

| case | model | truth | predicted | confidence | status | reasons | quality_ok | quality_flags | note_used | ms |
|---|---|---|---|---|---|---|---|---|---|---|
| apple___healthy / original | lab_final | apple___healthy | apple___healthy | 0.994 | ANSWER |  | True | none | True | 844 |
| apple___healthy / original | lab_single | apple___healthy | apple___healthy | 1.000 | ANSWER |  | True | none | True | 235 |
| apple___healthy / original | lab_int8 | apple___healthy | apple___healthy | 1.000 | ANSWER |  | True | none | True | 2601 |
| apple___healthy / original | field_adapted | apple___healthy | apple___healthy | 0.998 | ANSWER |  | True | none | True | 230 |
| apple___healthy / heavy blur | lab_final | apple___healthy | blueberry___healthy | 0.281 | NOT SURE | photo quality too low; members disagree | False | blur | True | 87 |
| apple___healthy / heavy blur | lab_single | apple___healthy | apple___healthy | 0.734 | ANSWER |  | False | blur | True | 32 |
| apple___healthy / heavy blur | lab_int8 | apple___healthy | apple___healthy | 0.658 | ANSWER |  | False | blur | True | 664 |
| apple___healthy / heavy blur | field_adapted | apple___healthy | apple___healthy | 0.899 | ANSWER |  | False | blur | True | 53 |
| apple___healthy / very dark | lab_final | apple___healthy | apple___healthy | 0.909 | ANSWER |  | False | blur, darkness | True | 155 |
| apple___healthy / very dark | lab_single | apple___healthy | apple___healthy | 0.980 | ANSWER |  | False | blur, darkness | True | 94 |
| apple___healthy / very dark | lab_int8 | apple___healthy | apple___healthy | 0.985 | ANSWER |  | False | blur, darkness | True | 106 |
| apple___healthy / very dark | field_adapted | apple___healthy | apple___healthy | 0.995 | ANSWER |  | False | blur, darkness | True | 53 |
| apple___healthy / glare (mild) | lab_final | apple___healthy | apple___healthy | 0.997 | ANSWER |  | True | none | True | 102 |
| apple___healthy / glare (mild) | lab_single | apple___healthy | apple___healthy | 1.000 | ANSWER |  | True | none | True | 30 |
| apple___healthy / glare (mild) | lab_int8 | apple___healthy | apple___healthy | 1.000 | ANSWER |  | True | none | True | 53 |
| apple___healthy / glare (mild) | field_adapted | apple___healthy | apple___healthy | 0.999 | ANSWER |  | True | none | True | 41 |
| apple___healthy / glare (strong) | lab_final | apple___healthy | apple___healthy | 0.996 | ANSWER |  | False | blur, glare | True | 87 |
| apple___healthy / glare (strong) | lab_single | apple___healthy | apple___healthy | 1.000 | ANSWER |  | False | blur, glare | True | 32 |
| apple___healthy / glare (strong) | lab_int8 | apple___healthy | apple___healthy | 1.000 | ANSWER |  | False | blur, glare | True | 54 |
| apple___healthy / glare (strong) | field_adapted | apple___healthy | apple___healthy | 0.999 | ANSWER |  | False | blur, glare | True | 40 |
| apple___healthy / colour cast | lab_final | apple___healthy | apple___healthy | 0.963 | ANSWER |  | False | blur | True | 87 |
| apple___healthy / colour cast | lab_single | apple___healthy | apple___healthy | 0.997 | ANSWER |  | False | blur | True | 32 |
| apple___healthy / colour cast | lab_int8 | apple___healthy | apple___healthy | 0.971 | ANSWER |  | False | blur | True | 52 |
| apple___healthy / colour cast | field_adapted | apple___healthy | apple___healthy | 0.994 | ANSWER |  | False | blur | True | 40 |
| apple___healthy / tiny (48 px) | lab_final | apple___healthy | apple___healthy | 0.556 | ANSWER |  | False | size | True | 82 |
| apple___healthy / tiny (48 px) | lab_single | apple___healthy | apple___healthy | 0.999 | ANSWER |  | False | size | True | 30 |
| apple___healthy / tiny (48 px) | lab_int8 | apple___healthy | apple___healthy | 0.987 | ANSWER |  | False | size | True | 49 |
| apple___healthy / tiny (48 px) | field_adapted | apple___healthy | apple___healthy | 0.970 | ANSWER |  | False | size | True | 42 |
| apple___healthy / wrong note | lab_final | apple___healthy | apple___healthy | 0.685 | ANSWER |  | True | none | True | 84 |
| apple___healthy / wrong note | lab_single | apple___healthy | blueberry___healthy | 0.901 | ANSWER |  | True | none | True | 31 |
| apple___healthy / wrong note | lab_int8 | apple___healthy | apple___healthy | 0.605 | NOT SURE | members disagree | True | none | True | 51 |
| apple___healthy / wrong note | field_adapted | apple___healthy | apple___healthy | 0.362 | NOT SURE | low confidence | True | none | True | 39 |
| apple___healthy / original, empty note | lab_final | apple___healthy | apple___healthy | 0.975 | ANSWER |  | True | none | False | 83 |
| apple___healthy / original, empty note | lab_single | apple___healthy | apple___healthy | 0.941 | ANSWER |  | True | none | False | 28 |
| apple___healthy / original, empty note | lab_int8 | apple___healthy | apple___healthy | 0.842 | ANSWER |  | True | none | False | 45 |
| apple___healthy / original, empty note | field_adapted | apple___healthy | apple___healthy | 0.829 | ANSWER |  | True | none | False | 38 |
| apple___rust / original | lab_final | apple___rust | apple___rust | 1.000 | ANSWER |  | True | none | True | 87 |
| apple___rust / original | lab_single | apple___rust | apple___rust | 1.000 | ANSWER |  | True | none | True | 32 |
| apple___rust / original | lab_int8 | apple___rust | apple___rust | 1.000 | ANSWER |  | True | none | True | 54 |
| apple___rust / original | field_adapted | apple___rust | apple___rust | 1.000 | ANSWER |  | True | none | True | 41 |
| apple___rust / heavy blur | lab_final | apple___rust | apple___healthy | 0.161 | ANSWER |  | False | blur | True | 87 |
| apple___rust / heavy blur | lab_single | apple___rust | apple___rust | 0.260 | NOT SURE | photo quality too low; low confidence | False | blur | True | 32 |
| apple___rust / heavy blur | lab_int8 | apple___rust | apple___healthy | 0.287 | NOT SURE | photo quality too low; low confidence | False | blur | True | 53 |
| apple___rust / heavy blur | field_adapted | apple___rust | apple___healthy | 0.299 | NOT SURE | photo quality too low; low confidence | False | blur | True | 41 |
| apple___rust / very dark | lab_final | apple___rust | apple___rust | 1.000 | ANSWER |  | False | blur, darkness | True | 86 |
| apple___rust / very dark | lab_single | apple___rust | apple___rust | 1.000 | ANSWER |  | False | blur, darkness | True | 31 |
| apple___rust / very dark | lab_int8 | apple___rust | apple___rust | 0.839 | ANSWER |  | False | blur, darkness | True | 53 |
| apple___rust / very dark | field_adapted | apple___rust | apple___rust | 0.999 | ANSWER |  | False | blur, darkness | True | 41 |
| apple___rust / glare (mild) | lab_final | apple___rust | apple___rust | 1.000 | ANSWER |  | False | blur | True | 85 |
| apple___rust / glare (mild) | lab_single | apple___rust | apple___rust | 1.000 | ANSWER |  | False | blur | True | 31 |
| apple___rust / glare (mild) | lab_int8 | apple___rust | apple___rust | 1.000 | ANSWER |  | False | blur | True | 52 |
| apple___rust / glare (mild) | field_adapted | apple___rust | apple___rust | 1.000 | ANSWER |  | False | blur | True | 45 |
| apple___rust / glare (strong) | lab_final | apple___rust | apple___rust | 0.999 | ANSWER |  | False | blur, glare | True | 113 |
| apple___rust / glare (strong) | lab_single | apple___rust | apple___rust | 1.000 | ANSWER |  | False | blur, glare | True | 46 |
| apple___rust / glare (strong) | lab_int8 | apple___rust | apple___rust | 1.000 | ANSWER |  | False | blur, glare | True | 65 |
| apple___rust / glare (strong) | field_adapted | apple___rust | apple___rust | 0.998 | ANSWER |  | False | blur, glare | True | 47 |
| apple___rust / colour cast | lab_final | apple___rust | apple___rust | 0.997 | ANSWER |  | True | none | True | 93 |
| apple___rust / colour cast | lab_single | apple___rust | apple___rust | 1.000 | ANSWER |  | True | none | True | 34 |
| apple___rust / colour cast | lab_int8 | apple___rust | apple___rust | 1.000 | ANSWER |  | True | none | True | 63 |
| apple___rust / colour cast | field_adapted | apple___rust | apple___rust | 0.999 | ANSWER |  | True | none | True | 41 |
| apple___rust / tiny (48 px) | lab_final | apple___rust | apple___rust | 0.792 | ANSWER |  | False | size | True | 83 |
| apple___rust / tiny (48 px) | lab_single | apple___rust | apple___rust | 0.973 | ANSWER |  | False | size | True | 30 |
| apple___rust / tiny (48 px) | lab_int8 | apple___rust | apple___rust | 0.768 | ANSWER |  | False | size | True | 50 |
| apple___rust / tiny (48 px) | field_adapted | apple___rust | apple___rust | 0.416 | NOT SURE | photo quality too low; low confidence | False | size | True | 41 |
| apple___rust / wrong note | lab_final | apple___rust | apple___rust | 1.000 | ANSWER |  | True | none | True | 85 |
| apple___rust / wrong note | lab_single | apple___rust | apple___rust | 1.000 | ANSWER |  | True | none | True | 30 |
| apple___rust / wrong note | lab_int8 | apple___rust | apple___rust | 0.998 | ANSWER |  | True | none | True | 50 |
| apple___rust / wrong note | field_adapted | apple___rust | apple___rust | 0.990 | ANSWER |  | True | none | True | 40 |
| apple___rust / original, empty note | lab_final | apple___rust | apple___rust | 1.000 | ANSWER |  | True | none | False | 82 |
| apple___rust / original, empty note | lab_single | apple___rust | apple___rust | 1.000 | ANSWER |  | True | none | False | 28 |
| apple___rust / original, empty note | lab_int8 | apple___rust | apple___rust | 1.000 | ANSWER |  | True | none | False | 43 |
| apple___rust / original, empty note | field_adapted | apple___rust | apple___rust | 0.999 | ANSWER |  | True | none | False | 39 |
| apple___scab / original | lab_final | apple___scab | apple___scab | 1.000 | ANSWER |  | False | blur | True | 84 |
| apple___scab / original | lab_single | apple___scab | apple___scab | 1.000 | ANSWER |  | False | blur | True | 31 |
| apple___scab / original | lab_int8 | apple___scab | apple___scab | 1.000 | ANSWER |  | False | blur | True | 52 |
| apple___scab / original | field_adapted | apple___scab | apple___scab | 0.995 | ANSWER |  | False | blur | True | 40 |
| apple___scab / heavy blur | lab_final | apple___scab | apple___healthy | 0.152 | NOT SURE | photo quality too low; low confidence | False | blur | True | 84 |
| apple___scab / heavy blur | lab_single | apple___scab | potato___late blight | 0.142 | NOT SURE | photo quality too low; low confidence | False | blur | True | 32 |
| apple___scab / heavy blur | lab_int8 | apple___scab | soybean___healthy | 0.099 | NOT SURE | photo quality too low; low confidence | False | blur | True | 51 |
| apple___scab / heavy blur | field_adapted | apple___scab | grape___healthy | 0.182 | NOT SURE | photo quality too low; low confidence | False | blur | True | 39 |
| apple___scab / very dark | lab_final | apple___scab | apple___scab | 1.000 | ANSWER |  | False | blur, darkness | True | 85 |
| apple___scab / very dark | lab_single | apple___scab | apple___scab | 1.000 | ANSWER |  | False | blur, darkness | True | 31 |
| apple___scab / very dark | lab_int8 | apple___scab | apple___scab | 0.614 | NOT SURE | photo quality too low; members disagree | False | blur, darkness | True | 51 |
| apple___scab / very dark | field_adapted | apple___scab | apple___scab | 0.958 | ANSWER |  | False | blur, darkness | True | 41 |
| apple___scab / glare (mild) | lab_final | apple___scab | apple___scab | 1.000 | ANSWER |  | False | blur | True | 86 |
| apple___scab / glare (mild) | lab_single | apple___scab | apple___scab | 1.000 | ANSWER |  | False | blur | True | 31 |
| apple___scab / glare (mild) | lab_int8 | apple___scab | apple___scab | 1.000 | ANSWER |  | False | blur | True | 51 |
| apple___scab / glare (mild) | field_adapted | apple___scab | apple___scab | 0.991 | ANSWER |  | False | blur | True | 40 |
| apple___scab / glare (strong) | lab_final | apple___scab | apple___scab | 0.996 | ANSWER |  | False | blur, glare | True | 85 |
| apple___scab / glare (strong) | lab_single | apple___scab | apple___scab | 0.998 | ANSWER |  | False | blur, glare | True | 31 |
| apple___scab / glare (strong) | lab_int8 | apple___scab | apple___scab | 0.998 | ANSWER |  | False | blur, glare | True | 52 |
| apple___scab / glare (strong) | field_adapted | apple___scab | apple___scab | 0.797 | ANSWER |  | False | blur, glare | True | 41 |
| apple___scab / colour cast | lab_final | apple___scab | apple___rust | 0.757 | ANSWER |  | False | blur | True | 85 |
| apple___scab / colour cast | lab_single | apple___scab | apple___rust | 0.971 | ANSWER |  | False | blur | True | 32 |
| apple___scab / colour cast | lab_int8 | apple___scab | apple___rust | 0.442 | NOT SURE | photo quality too low; low confidence; members disagree | False | blur | True | 51 |
| apple___scab / colour cast | field_adapted | apple___scab | apple___rust | 0.948 | ANSWER |  | False | blur | True | 40 |
| apple___scab / tiny (48 px) | lab_final | apple___scab | apple___scab | 0.564 | ANSWER |  | False | size | True | 84 |
| apple___scab / tiny (48 px) | lab_single | apple___scab | apple___scab | 0.776 | ANSWER |  | False | size | True | 30 |
| apple___scab / tiny (48 px) | lab_int8 | apple___scab | apple___scab | 0.645 | NOT SURE | photo quality too low; members disagree | False | size | True | 50 |
| apple___scab / tiny (48 px) | field_adapted | apple___scab | apple___scab | 0.140 | NOT SURE | photo quality too low; low confidence | False | size | True | 41 |
| apple___scab / wrong note | lab_final | apple___scab | apple___scab | 1.000 | ANSWER |  | False | blur | True | 87 |
| apple___scab / wrong note | lab_single | apple___scab | apple___scab | 1.000 | ANSWER |  | False | blur | True | 31 |
| apple___scab / wrong note | lab_int8 | apple___scab | apple___scab | 0.998 | ANSWER |  | False | blur | True | 51 |
| apple___scab / wrong note | field_adapted | apple___scab | apple___scab | 0.944 | ANSWER |  | False | blur | True | 40 |
| apple___scab / original, empty note | lab_final | apple___scab | apple___scab | 1.000 | ANSWER |  | False | blur | False | 92 |
| apple___scab / original, empty note | lab_single | apple___scab | apple___scab | 1.000 | ANSWER |  | False | blur | False | 37 |
| apple___scab / original, empty note | lab_int8 | apple___scab | apple___scab | 1.000 | ANSWER |  | False | blur | False | 56 |
| apple___scab / original, empty note | field_adapted | apple___scab | apple___scab | 0.987 | ANSWER |  | False | blur | False | 40 |
| blueberry___healthy / original | lab_final | blueberry___healthy | blueberry___healthy | 1.000 | ANSWER |  | True | none | True | 96 |
| blueberry___healthy / original | lab_single | blueberry___healthy | blueberry___healthy | 1.000 | ANSWER |  | True | none | True | 31 |
| blueberry___healthy / original | lab_int8 | blueberry___healthy | blueberry___healthy | 1.000 | ANSWER |  | True | none | True | 55 |
| blueberry___healthy / original | field_adapted | blueberry___healthy | blueberry___healthy | 0.985 | ANSWER |  | True | none | True | 47 |
| blueberry___healthy / heavy blur | lab_final | blueberry___healthy | tomato___yellow virus | 0.252 | ANSWER |  | False | blur | True | 88 |
| blueberry___healthy / heavy blur | lab_single | blueberry___healthy | tomato___yellow virus | 0.666 | ANSWER |  | False | blur | True | 35 |
| blueberry___healthy / heavy blur | lab_int8 | blueberry___healthy | soybean___healthy | 0.161 | NOT SURE | photo quality too low; low confidence; members disagree | False | blur | True | 57 |
| blueberry___healthy / heavy blur | field_adapted | blueberry___healthy | tomato___healthy | 0.202 | NOT SURE | photo quality too low; low confidence | False | blur | True | 42 |
| blueberry___healthy / very dark | lab_final | blueberry___healthy | blueberry___healthy | 0.997 | ANSWER |  | False | blur, darkness | True | 88 |
| blueberry___healthy / very dark | lab_single | blueberry___healthy | blueberry___healthy | 1.000 | ANSWER |  | False | blur, darkness | True | 31 |
| blueberry___healthy / very dark | lab_int8 | blueberry___healthy | blueberry___healthy | 0.999 | ANSWER |  | False | blur, darkness | True | 54 |
| blueberry___healthy / very dark | field_adapted | blueberry___healthy | blueberry___healthy | 0.951 | ANSWER |  | False | blur, darkness | True | 42 |
| blueberry___healthy / glare (mild) | lab_final | blueberry___healthy | blueberry___healthy | 1.000 | ANSWER |  | True | none | True | 84 |
| blueberry___healthy / glare (mild) | lab_single | blueberry___healthy | blueberry___healthy | 1.000 | ANSWER |  | True | none | True | 31 |
| blueberry___healthy / glare (mild) | lab_int8 | blueberry___healthy | blueberry___healthy | 1.000 | ANSWER |  | True | none | True | 54 |
| blueberry___healthy / glare (mild) | field_adapted | blueberry___healthy | blueberry___healthy | 0.987 | ANSWER |  | True | none | True | 41 |
| blueberry___healthy / glare (strong) | lab_final | blueberry___healthy | blueberry___healthy | 0.985 | ANSWER |  | False | glare | True | 87 |
| blueberry___healthy / glare (strong) | lab_single | blueberry___healthy | blueberry___healthy | 1.000 | ANSWER |  | False | glare | True | 33 |
| blueberry___healthy / glare (strong) | lab_int8 | blueberry___healthy | blueberry___healthy | 0.999 | ANSWER |  | False | glare | True | 53 |
| blueberry___healthy / glare (strong) | field_adapted | blueberry___healthy | blueberry___healthy | 0.962 | ANSWER |  | False | glare | True | 42 |
| blueberry___healthy / colour cast | lab_final | blueberry___healthy | blueberry___healthy | 0.314 | ANSWER |  | True | none | True | 86 |
| blueberry___healthy / colour cast | lab_single | blueberry___healthy | blueberry___healthy | 0.594 | ANSWER |  | True | none | True | 31 |
| blueberry___healthy / colour cast | lab_int8 | blueberry___healthy | potato___late blight | 0.450 | NOT SURE | low confidence; members disagree | True | none | True | 54 |
| blueberry___healthy / colour cast | field_adapted | blueberry___healthy | blueberry___healthy | 0.951 | ANSWER |  | True | none | True | 41 |
| blueberry___healthy / tiny (48 px) | lab_final | blueberry___healthy | blueberry___healthy | 0.999 | ANSWER |  | False | size | True | 83 |
| blueberry___healthy / tiny (48 px) | lab_single | blueberry___healthy | blueberry___healthy | 1.000 | ANSWER |  | False | size | True | 31 |
| blueberry___healthy / tiny (48 px) | lab_int8 | blueberry___healthy | blueberry___healthy | 1.000 | ANSWER |  | False | size | True | 51 |
| blueberry___healthy / tiny (48 px) | field_adapted | blueberry___healthy | blueberry___healthy | 0.988 | ANSWER |  | False | size | True | 41 |
| blueberry___healthy / wrong note | lab_final | blueberry___healthy | blueberry___healthy | 1.000 | ANSWER |  | True | none | True | 85 |
| blueberry___healthy / wrong note | lab_single | blueberry___healthy | blueberry___healthy | 1.000 | ANSWER |  | True | none | True | 31 |
| blueberry___healthy / wrong note | lab_int8 | blueberry___healthy | blueberry___healthy | 0.992 | ANSWER |  | True | none | True | 50 |
| blueberry___healthy / wrong note | field_adapted | blueberry___healthy | blueberry___healthy | 0.731 | ANSWER |  | True | none | True | 39 |
| blueberry___healthy / original, empty note | lab_final | blueberry___healthy | blueberry___healthy | 1.000 | ANSWER |  | True | none | False | 81 |
| blueberry___healthy / original, empty note | lab_single | blueberry___healthy | blueberry___healthy | 1.000 | ANSWER |  | True | none | False | 29 |
| blueberry___healthy / original, empty note | lab_int8 | blueberry___healthy | blueberry___healthy | 1.000 | ANSWER |  | True | none | False | 43 |
| blueberry___healthy / original, empty note | field_adapted | blueberry___healthy | blueberry___healthy | 0.719 | ANSWER |  | True | none | False | 37 |
| non-leaf: plain wall | lab_final | (not a known class) | corn___rust | 0.092 | NOT SURE | photo quality too low; low confidence | False | blur | False | 82 |
| non-leaf: plain wall | lab_single | (not a known class) | corn___rust | 0.101 | NOT SURE | photo quality too low; low confidence | False | blur | False | 30 |
| non-leaf: plain wall | lab_int8 | (not a known class) | tomato___yellow virus | 0.052 | NOT SURE | photo quality too low; low confidence | False | blur | False | 44 |
| non-leaf: plain wall | field_adapted | (not a known class) | corn___rust | 0.122 | NOT SURE | photo quality too low; low confidence | False | blur | False | 40 |
| non-leaf: drawing | lab_final | (not a known class) | apple___rust | 0.083 | NOT SURE | photo quality too low; low confidence | False | blur | False | 82 |
| non-leaf: drawing | lab_single | (not a known class) | corn___rust | 0.126 | NOT SURE | photo quality too low; low confidence | False | blur | False | 29 |
| non-leaf: drawing | lab_int8 | (not a known class) | apple___rust | 0.059 | NOT SURE | photo quality too low; low confidence | False | blur | False | 43 |
| non-leaf: drawing | field_adapted | (not a known class) | peach___healthy | 0.142 | NOT SURE | photo quality too low; low confidence | False | blur | False | 37 |
| non-leaf: random noise | lab_final | (not a known class) | squash___powdery mildew | 0.231 | ANSWER |  | True | none | False | 82 |
| non-leaf: random noise | lab_single | (not a known class) | potato___early blight | 0.163 | NOT SURE | low confidence | True | none | False | 29 |
| non-leaf: random noise | lab_int8 | (not a known class) | potato___early blight | 0.054 | NOT SURE | low confidence | True | none | False | 44 |
| non-leaf: random noise | field_adapted | (not a known class) | corn___rust | 0.170 | NOT SURE | low confidence | True | none | False | 38 |
