# Sprint 2 results summary

Written Nov 5, 2026. Every number below comes from the saved tables in `reports/tables/` (notebooks 03 to 06). Intervals are 95 percent agency-bootstrap intervals, PR-AUC has "cleared" as the positive class, and "lift" is PR-AUC minus the baseline named in the row. Same data as the first draft: 116,980 California violent incidents in 2025, 558 agencies, 43.0 percent cleared.

## S2.1 Stronger validation (notebook 03)

**Tuning (nested, agency-grouped folds inside each training set).** Tuning changes almost nothing for the models in the draft.

| Model | Set | Fixed PR-AUC | Tuned PR-AUC [95% CI] | Tuned minus fixed [95% CI] |
|---|---|---|---|---|
| Logistic regression | A | 0.577 | 0.577 [0.552, 0.607] | -0.000 [-0.001, +0.000] |
| Decision tree | A | 0.574 | 0.587 [0.561, 0.619] | +0.013 [+0.008, +0.017] |
| Random forest | A | 0.594 | 0.594 [0.566, 0.627] | +0.000 [-0.001, +0.001] |
| Logistic regression | B | 0.621 | 0.620 [0.592, 0.656] | -0.000 [-0.000, +0.000] |
| Decision tree | B | 0.599 | 0.623 [0.591, 0.662] | +0.024 [+0.015, +0.033] |
| Random forest | B | 0.637 | 0.638 [0.608, 0.675] | +0.001 [+0.000, +0.002] |

Caveat: the decision tree picked the largest depth in the grid (12) in every fold, so its gain may continue past the grid. Random forest picked `max_features` 0.2, the larger of the two options, in every fold. The paper can say the headline results are not an artifact of untuned models; for the tree, either widen the grid (depth 16 and 24) or say the tree was still improving at the grid edge.

**Within-agency random split versus agency-held-out (same fixed models).** Seeing the agency during training adds very little: PR-AUC rises by 0.002 to 0.012 (random forest +0.003 on Set A, +0.008 on Set B). So the main results are not driven by agency-held-out being unusually hard.

The stronger within-agency baseline, each agency's own clearance rate for the offense, scores 0.584 PR-AUC [0.545, 0.616]. Against it:

| Model | Set A lift [95% CI] | Set B lift [95% CI] |
|---|---|---|
| Logistic regression | -0.005 [-0.017, +0.011] | +0.043 [+0.031, +0.060] |
| Decision tree | -0.008 [-0.017, +0.005] | +0.026 [+0.015, +0.042] |
| Random forest | +0.012 [+0.002, +0.025] | +0.060 [+0.050, +0.075] |

**This matters for H1.** Against the offense-type baseline, Set A lift is about 0.11 to 0.13 and H1 (lift of at least 0.03, interval above zero) holds. Against an agency-aware baseline, Set A lift is at most +0.012 and H1 would not hold. Most of what report-time features add over the offense-type baseline is agency-level variation in clearance, which the agency-by-offense rate already captures. Set B still clears the 0.03 bar for logistic regression and random forest. The discussion of H1 should say which baseline it uses.

**Temporal check (2025, 496 agencies that reported all 12 months, agency-by-offense baseline).** Train Jan to Aug and test Sep to Dec: baseline 0.579 [0.538, 0.613]; random forest Set A 0.600 (lift +0.020 [+0.012, +0.036]) and Set B 0.643 (lift +0.064 [+0.054, +0.080]). Train Jan to Jun and test Jul to Dec gives nearly the same (Set A +0.022, Set B +0.065). The pattern from the random split holds across time. The proposal's version (train on an earlier year) is not possible with one year of data; say so in the limitations.

## S2.2 Sensitivity runs (notebook 04)

Lift is over the offense-type rate in the training folds, fixed models, agency-grouped folds.

| Run | Incidents | Cleared | RF Set A lift | RF Set B lift | RF gain, B minus A |
|---|---|---|---|---|---|
| All 12 months (draft) | 116,980 | 43.0% | +0.125 [+0.081, +0.146] | +0.168 [+0.126, +0.188] | +0.043 [+0.038, +0.051] |
| Last 3 months dropped | 88,179 | 43.0% | +0.124 [+0.084, +0.145] | +0.168 [+0.131, +0.188] | +0.043 [+0.038, +0.053] |
| Arrest-only, exceptional removed | 114,408 | 41.7% | +0.134 [+0.086, +0.158] | +0.176 [+0.132, +0.198] | +0.043 [+0.037, +0.052] |
| Arrest-only, exceptional as not cleared | 116,980 | 40.8% | +0.135 [+0.086, +0.154] | +0.176 [+0.132, +0.192] | +0.041 [+0.034, +0.053] |

The monthly clearance rate is flat in these data (41.7 to 44.0 percent), so dropping the last three months changes nothing. The arrest-only outcome gives the same conclusions: the Set A to Set B gain is unchanged at about 0.04.

**SMOTE-NC for rape** (18.0 percent cleared, 10,192 incidents, 419 agencies; oversampling only inside training folds). SMOTE-NC does not help. PR-AUC minus the class-weight version: random forest Set A -0.008 [-0.016, -0.002], Set B -0.016 [-0.025, -0.009]; logistic regression -0.004 and -0.007, intervals including zero. MCC and balanced accuracy are also lower (random forest Set B MCC 0.143 versus 0.172). Keep class weights as the main approach and report SMOTE-NC as a sensitivity result that did not change the answer.

## S2.3 Which feature families drive predictions (notebook 05)

Drop in PR-AUC when a family is shuffled on held-out agencies (random forest, Set B, full-model PR-AUC 0.637):

| Family | Drop [95% CI] | Known at report time? |
|---|---|---|
| Both post-investigation families together | 0.102 [0.095, 0.109] | No |
| Offense type | 0.052 [0.046, 0.059] | Yes |
| Victim-offender relationship | 0.051 [0.041, 0.062] | No |
| Suspect identified (offender count, unknown flag) | 0.031 [0.026, 0.035] | No |
| Weapon or force | 0.018 [0.012, 0.023] | Yes |
| Location | 0.014 [0.011, 0.016] | Yes |
| Injury | 0.013 [0.009, 0.016] | Yes |
| Victims (count, age group) | 0.011 [0.009, 0.013] | Yes |
| Time of day and weekday | 0.005 [0.004, 0.006] | Yes |

On Set A alone the order is offense type (0.073), location (0.059), weapon (0.032), injury (0.018), victims (0.011), time (0.007). Logistic regression on Set B agrees with the forest. The two post-investigation families overlap (each one partly restates the other), so their separate drops understate them; the combined drop of 0.102 is the fair number. This is importance for prediction, not cause: the features are correlated. It replaces the rough coefficient note in section 4.4.

Together with the earlier ablation (each family added to Set A recovers 68 to 77 percent of the full A-to-B gain), H2 is supported in this sense: the post-investigation fields carry the largest single block of predictive signal. Set B adds about 0.04 PR-AUC, which is real but modest next to the report-time lift of 0.11 to 0.13 over the offense-type baseline.

## S2.4 Audit table and lowest-clearance profiles (notebook 05)

`audit_table.csv` has 177 offense-by-category rows (location, weapon, victim age group, sex, race, ethnicity) with raw rate, agency-bootstrap interval, and the within-agency difference in percentage points (the category versus the same agencies' other incidents of that offense). `lowest_clearance_profiles.csv` ranks 68 offense by weapon by location-group profiles with at least 100 incidents and 15 agencies. All of it is descriptive, not causal.

Patterns that survive the within-agency comparison (so they are not just agency differences):

* **Firearms.** Aggravated assault with a firearm is cleared 32.7 percent [29.8, 37.8] versus 49.5 percent for the offense overall (within-agency -15.6 pp [-17.7, -14.2]). Robbery with a firearm: 24.0 percent versus 32.8 (-8.1 pp [-9.9, -6.8]). Murder with a firearm: 65.9 percent versus 68.9 (-6.9 pp [-15.1, -1.9]).
* **Street and bar settings.** Robbery on a street or sidewalk: 23.0 percent (-11.1 pp [-12.3, -9.8]). Aggravated assault at bars and nightclubs: 28.1 percent (-24.6 pp [-27.8, -21.7]); on streets: 40.2 percent (-11.3 pp).
* **Rape.** Location types such as drug store, doctor's office or hospital (6.5 percent, -8.5 pp [-13.8, -4.1]) and other or unknown (11.8 percent, -6.2 pp) are lowest; personal-weapon cases are higher (20.6 percent, +5.8 pp [+3.6, +7.8]).

Lowest raw profiles (all have 95 percent intervals in the table):

| Offense | Weapon | Location | Incidents | Cleared % [95% CI] | Within-agency pp |
|---|---|---|---|---|---|
| Rape | Unknown | Other or unknown | 178 | 3.4 [0.7, 6.1] | -13.2 |
| Rape | Unknown | Business, institution, public place | 217 | 8.3 [4.5, 12.6] | -9.6 |
| Rape | Unknown | Residence | 475 | 11.4 [8.2, 15.4] | -5.8 |
| Rape | Other weapon | Other or unknown | 417 | 12.0 [9.3, 15.2] | -5.4 |
| Robbery | Unknown | Street or sidewalk | 270 | 12.6 [8.9, 20.0] | -19.2 |
| Aggravated assault | Unknown | Other or unknown | 182 | 17.6 [10.9, 24.1] | -31.1 |
| Robbery | Firearm | Street or sidewalk | 2,107 | 18.2 [15.4, 25.5] | -11.1 |

**Read these carefully.** "Unknown" weapon and "Other or unknown" location are data-completeness labels, not kinds of case. Missing report details go with low clearance, which fits the project's theme but is not a case characteristic anyone could act on. Several cells are small; intervals are wide, and the table flags categories under 100 incidents. Race, ethnicity and sex appear only in the audit table, never as model inputs.

## Reproducibility notes

* New packages needed locally: `uv add imbalanced-learn matplotlib` (scikit-learn, pandas and numpy are already in `pyproject.toml`). Everything ran on scikit-learn 1.9.1, pandas 3.0.5, numpy 2.5.3, seed 42.
* Notebook 04's reference run reproduces the draft's Table 3 exactly (offense baseline 0.469, random forest Set A 0.594, Set B 0.637).
* **Small cross-machine difference.** The `per_offense_results.csv` saved in the repo gives murder Set A lift 0.0357, while the draft's Table 4 and Figure 2 say 0.033, and a clean re-run of notebook 02 in this workspace gives 0.0335 (rape 0.0591 versus 0.0588; robbery set B 0.1638 versus 0.1630). Table 3 agrees to within 0.0001. The gap is on the smallest offense (926 incidents) and looks like a floating-point difference between machines. Re-run notebook 02 on your machine and use a stated tolerance of about 0.005 in the S3.3 reproducibility check. The talk's Figure 2 uses the 0.033 values, matching the draft.
* The decision-tree grid hit its upper edge (see S2.1).

## Files added

Notebooks: `03_validation_and_tuning`, `04_sensitivity_runs`, `05_importance_and_audit`, `06_talk_charts`.
Tables (`reports/tables/`): `tuning_results`, `tuning_selected_params`, `validation_comparison`, `temporal_results`, `sensitivity_last3months`, `sensitivity_last3months_gains`, `sensitivity_arrest_only`, `sensitivity_arrest_only_gains`, `sensitivity_smote_rape`, `sensitivity_smote_rape_diff`, `permutation_importance`, `audit_table`, `lowest_clearance_profiles`.
Figures (`reports/figures/`): `talk_fig1_baseline_setA_setB`, `talk_fig2_lift_by_offense`, `talk_fig3_importance_by_family` (PNG and SVG).
