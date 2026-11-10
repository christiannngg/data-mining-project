# Predicting Crime Clearance in California from Report-Time NIBRS Incident Data: How Much Case Solvability Is Visible Before an Investigation?

CSCI 4230 Data Mining research project, California Baptist University. Christian Gonzalez and Adam Aguilar.

The project asks how well a violent crime's clearance (an arrest or an exceptional clearance) can be predicted from information that exists when the incident is **reported** (Set A), and how much more is predicted once fields that are only filled in **after the investigation** are added (Set B: number of known offenders, unknown-offender flag, victim-offender relationship). Models are always evaluated on agencies they were not trained on.

Data: FBI Crime Data Explorer NIBRS download for California, 2025 (downloaded September 15, 2026). 116,980 violent incidents (murder and nonnegligent manslaughter, rape, robbery, aggravated assault) from 558 agencies, 43.0 percent cleared.

## Headline results

Detail and caveats are in [`reports/sprint2_results_summary.md`](reports/sprint2_results_summary.md).

- Report-time features beat the offense-type baseline (PR-AUC 0.469) by about 0.11 to 0.13; post-investigation fields add about 0.04 more.
- Against an agency-aware baseline (each agency's own rate for the offense), the report-time lift is small; most of it is agency-level variation.
- Tuning, a within-agency split, a temporal check, dropping the last three months, an arrest-only outcome, and SMOTE-NC for rape do not change these conclusions.
- Shuffling the two post-investigation families together costs about twice as much PR-AUC as shuffling offense type.
- Lowest clearance: firearm cases, street robbery, and incidents with unknown weapon or location. These are descriptive findings, not causal.

## Setup

Requires Python 3.15 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Put the raw FBI files in `data/raw/fbi/CA-2025/` (the folder with `NIBRS_incident.csv`, `NIBRS_OFFENSE.csv`, and so on). `data/raw/` and `data/processed/` are not tracked by git.

## Run order

Run the notebooks from the `notebooks/` folder, in order. Each one finds the project root from `pyproject.toml`, and 02 to 06 also run on Colab with a Google Drive folder.

| Notebook | What it does | Writes |
|---|---|---|
| `01_build_violent_incident_table` | Builds the incident table from the raw segments and the feature registry (O1, O2) | `data/processed/ca_2025_violent_incidents.csv`, `reports/tables/feature_registry.csv`, `agency_coverage_2025.csv` |
| `02_baselines_and_models` | Baselines, logistic regression, decision tree, random forest, Set A versus Set B, ablation, per-offense results | `model_results_pooled.csv`, `ablation_results.csv`, `per_offense_results.csv`, `fold_results.csv`, and others |
| `03_validation_and_tuning` | Nested agency-grouped tuning, within-agency split, temporal check within 2025 | `tuning_*.csv`, `validation_comparison.csv`, `temporal_results.csv` |
| `04_sensitivity_runs` | Last three months dropped, arrest-only outcome, SMOTE-NC for rape | `sensitivity_*.csv` |
| `05_importance_and_audit` | Permutation importance by feature family, audit table, lowest-clearance profiles | `permutation_importance.csv`, `audit_table.csv`, `lowest_clearance_profiles.csv` |
| `06_talk_charts` | Slide-ready charts from the saved tables | `reports/figures/talk_fig*.png` and `.svg` |

All tables go to `reports/tables/` and figures to `reports/figures/`. Notebooks 03 to 05 read the table from 01 and the registry, and notebook 06 reads the saved result tables, so run them after 02. Every random step uses seed 42, and intervals are agency-cluster bootstrap intervals (1,000 resamples; 500 for permutation importance).

## Reproducibility

Numbers reproduce across machines to within about 0.005 PR-AUC; the largest gap was on murder, the smallest offense (926 incidents). Use that as the tolerance when checking a rerun against the paper's tables.

## Layout

```
data/raw/fbi/CA-2025/   raw FBI CDE files (not tracked)
data/processed/         incident table (not tracked)
notebooks/              01 to 06, run in order
reports/tables/         result tables (formatted/ holds the paper tables)
reports/figures/        paper and talk figures
reports/sprint2_results_summary.md
docs/project_proposal.md
```
