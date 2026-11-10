# CSCI 4230 Data Mining Research Project Proposal

Predicting Crime Clearance in California from Report-Time NIBRS Incident Data: How Much Case Solvability Is Visible Before an Investigation?
Christian Gonzalez & Adam Aguilar
Department of Computer Science, California Baptist University
<757499@calbaptist.edu> · <774958@calbaptist.edu> · October 8, 2026

## Title

   Predicting Crime Clearance in California from Report-Time NIBRS Incident Data: How Much Case Solvability Is Visible Before an Investigation?

## Problem Statement / Research Question(s)

   Law enforcement agencies clear only a fraction of reported violent crimes. Clearance rates have declined for decades and differ widely by offense type and by agency (Baughman, 2021; Cook & Mancik, 2024). Research on which case characteristics decide whether a crime is solved dates to the solvability-factor studies of the 1970s and 1980s (Greenwood et al., 1977; Eck, 1983). The FBI’s National Incident-Based Reporting System (NIBRS) records far more detail per incident than earlier national data, making it possible to study clearance across several violent offenses, not just homicide.
   One feature of NIBRS complicates this kind of prediction. Many fields are completed after the investigation, not when the crime is reported. Offender information and the victim-offender relationship are usually known only after investigators identify a suspect, and an “unknown offender” record closely resembles “not cleared.” A model that uses these fields can score well while mostly learning that cases with a named suspect get cleared, which is a form of target leakage (Kaufman et al., 2012). This project separates information that exists when an incident is reported from information that exists because the investigation progressed, and measures what each contributes to predicting clearance.
   • RQ1. Using only report-time features (offense type, location type, time of day, weapon or force type, injury, and the number and age group of victims), how much better than a simple baseline can a classifier predict whether a violent incident in California is cleared?
   • RQ2. How much additional predictive lift comes from fields that are typically completed after the investigation (number of known offenders, an unknown-offender flag, and the victim-offender relationship), and how much of that gain is explained by “a suspect was identified” alone?
   • RQ3. How do clearance rates and model performance differ across murder and nonnegligent manslaughter, rape, robbery, and aggravated assault, and which case profiles have the lowest clearance rates?
   • Scope: The analysis covers California incidents that include at least one of the four FBI violent offenses, reported through NIBRS. The unit of analysis is the incident. Each incident is assigned the most serious of its violent offenses in the order listed above, and the number of victims and offenders is carried as a feature. The outcome is binary: an incident is cleared if the administrative segment carries an exceptional-clearance code or at least one arrestee record is linked to the incident, and not cleared otherwise.

## DSR Research Approach

   The project follows Design Science Research (DSR), in which a purposeful artifact is built to address a relevant problem and then evaluated (Hevner et al., 2004), using the six activities of Peffers et al. (2007). CRISP-DM (Wirth & Hipp, 2000) is the data mining process used inside the design and development activity, and Table 1 maps the two so that each is carried out once.
   The artifact is a reproducible Python notebook, run on Google Colab, that (a) builds an incident-level analysis table from the NIBRS segments, (b) trains and evaluates clearance classifiers under two information regimes, and (c) outputs an audit table of clearance rates by case profile. It has four design objectives:
   • O1, reproducibility. The pipeline runs from the raw CDE files to every reported number with fixed random seeds.
   • O2, leakage control. A feature registry classifies every candidate field as report-time, post-investigation, outcome-defining, or excluded, with a one-line reason.
   • O3, valid evaluation. Models are tested on agencies they were not trained on and compared with simple baselines.
   • O4, interpretability. Results are reported by feature family and by offense, with uncertainty intervals.
   Table 1. Mapping of DSR activities to CRISP-DM phases and project outputs.
   DSR activity (Peffers et al., 2007) CRISP-DM phase Project output
   Problem identification Business understanding Problem statement, clearance definition, research questions
   Definition of objectives Business understanding, data understanding Design objectives O1 to O4, California coverage audit
   Design and development Data preparation, modeling Incident table, feature registry, model pipeline
   Demonstration Modeling Pipeline run on California 2025 data with both feature sets and all four offenses
   Evaluation Evaluation Unseen-agency validation, ablations, sensitivity analyses, reproducibility rerun
   Communication Deployment Paper, presentation, notebook, audit table

## Method(s): Data Mining Approach (CRISP-DM)

The project follows the CRISP-DM lifecycle (Wirth & Hipp, 2000), with techniques drawn from Han et al. (2022).
• Business understanding. Clearance prediction is framed as binary classification, with the outcome defined in Section 2. A sensitivity analysis uses an arrest-only outcome, in which exceptional clearances are removed from the data, because exceptional clearances are tied to situations where the offender is already known (Jarvis & Regoeczi, 2009).
• Data understanding. The primary source is the FBI CDE NIBRS download for California, which provides segment-level files for administrative, offense, victim, offender, and arrestee records with the FBI’s codes. Jacob Kaplan’s concatenated NIBRS files (Kaplan, n.d.) are an optional cross-check of the join logic and variable names. They are distributed as R and Stata files, and the versions we could confirm end at 2022, so they are not the working dataset. The audit examines class balance, reporting agencies, months reported, missing and “unknown” codes, and how many months each incident had to be cleared before the data were frozen. The FBI accepted 2023 data through March 2024 (Ridgeway, n.d.), so late-year incidents have a short window to be cleared and recorded, and 2025 is likely similar.
• Data preparation. The administrative, offense, victim, and offender segments are joined on incident ID, and the arrestee segment is used only to build the outcome label. Fields are then assigned to feature sets through the registry: Set A (report-time) contains offense type, location type, hour-of-day bin, weekday or weekend, weapon or force type, injury type, number of victims, and victim age group. Set B (full incident) contains Set A plus the number of known offenders, an unknown-offender flag, and the victim-offender relationship category. Arrestee fields, arrest dates, clearance fields, and all race, ethnicity, and sex fields are never predictors, and agency identifiers are used only for grouping and baselines. “Unknown” and “not reported” codes stay as explicit categories because they carry information.
• Modeling. Logistic regression (interpretable baseline), a depth-limited decision tree, and a random forest (Breiman, 2001) are trained on Set A and on Set B, using scikit-learn (Pedregosa et al., 2011). Class weights handle imbalance. If the minority class turns out to be small (under about 20 percent), SMOTE-NC (Chawla et al., 2002), which handles categorical features, is added as a sensitivity analysis and applied only inside training folds. Hyperparameters are tuned on a small grid with agency-grouped cross-validation inside the training data. Each model is fit as a pooled model with offense type as a feature and as separate per-offense models.
• Evaluation. See Section 3c.
• Deployment. Results are delivered as the notebook, the feature registry, the model comparison tables, and an audit table of clearance rates by offense, location type, weapon, and victim demographic group. The output is descriptive and is not a scoring tool for individual cases.

## Expected Results

The project states hypotheses before modeling and treats any outcome as informative.
• H1. Set A models improve on the offense-type baseline by a modest margin. A meaningful lift is defined as an increase in PR-AUC of at least 0.03 whose 95 percent agency-bootstrap interval excludes zero. The threshold will be fixed once class balance is known and before any model is compared. If H1 fails, the answer to the research question is that report-time incident features carry little solvability signal on their own.
• H2. Set B improves substantially over Set A, and the unknown-offender flag and the victim-offender relationship account for most of the gain, as shown by dropping each feature family and re-evaluating. If so, much of the apparent predictability of clearance in NIBRS reflects suspect identification and not case characteristics.
• H3. Clearance rates and model performance differ sharply by offense. Aggravated assault will dominate the incident count, so murder and rape results will be reported separately with wide intervals and flagged where the sample is small. Earlier homicide research suggests weapon type and victim characteristics matter (Roberts, 2007), and whether this holds for the other three offenses is tested, not assumed.
The deliverables are the trained and evaluated models, the ranked feature-family analysis, the feature registry, the audit table, and a paper reporting the Set A versus Set B comparison.

## Evaluation

• Metrics. The primary metric is PR-AUC with “cleared” as the positive class, reported with its value for the baseline so that lift is visible (Saito & Rehmsmeier, 2015). Secondary metrics are Matthews correlation coefficient, balanced accuracy, ROC-AUC, F1, the Brier score for calibration, and confusion matrices. Accuracy is reported but not used to rank models.
• Unseen-agency validation. Five-fold cross-validation grouped by agency (GroupKFold) tests whether models generalize to agencies they were not trained on. Baselines are the majority class and the clearance rate by offense type.
• Within-agency validation. A stratified random split of incidents tests what incident features add when the agency is already known. The baseline here is the clearance rate by offense type within each agency, learned from training incidents only.
• Temporal check. Models trained on an earlier year are tested on 2025, restricted to agencies that reported all twelve months in both years. This is a robustness check, since changes in agency participation and in time to clearance can also move performance.
• Sensitivity analyses. Results are repeated with the last three months of incidents removed (shorter time to clearance), with the arrest-only outcome, and with SMOTE-NC if used.
• Uncertainty. Intervals come from bootstrap resampling of agencies, and differences between models and feature sets are reported with intervals.
• Feature importance. Permutation importance is computed by feature family on held-out agencies, alongside the ablations in H2 and logistic regression coefficients. SHAP values (Lundberg & Lee, 2017) are an optional extension if time allows. Importance describes prediction and is not read as cause, because the features are correlated (weapon, injury, and offense type, for example).
• Audit table. Clearance rates with confidence intervals by offense, location type, weapon, and victim demographic group, shown both raw and within agency so that agency differences are not mistaken for case differences.
• Artifact evaluation. A team member reruns the notebook on a clean Colab runtime and checks that the headline numbers reproduce within a stated tolerance.
Final evaluation criteria will be refined once evaluation techniques are covered in the course. 4. Preliminary Literature Review
• Solvability factors and case clearance. Greenwood, Chaiken, and Petersilia (1977) found that the information available at the initial report, such as a named suspect or witnesses, largely decides whether a case is cleared, and Eck (1983) formalized this into solvability factors used to screen burglary and robbery cases. For homicide, Wellford and Cronin (1999) identified incident and investigative variables associated with clearance. Using NIBRS homicides, Roberts (2007) showed that weapon type, victim characteristics, and other incident features affect both the likelihood and the timing of clearance by arrest, and Jarvis and Regoeczi (2009) found that exceptional clearances differ systematically from arrests. Reviews document that clearance rates have fallen over time and differ sharply between violent and non-violent offenses (Avdija & Akgul, 2021; Baughman, 2021; Cook & Mancik, 2024). The early solvability findings point to the same issue this project isolates: information about a suspect is itself the strongest signal, and it is available only after someone has looked for one.
• Leakage and validation. Leakage occurs when predictors contain information that would not be available when the prediction is needed, and it inflates reported performance (Kaufman et al., 2012). In agency-level data, a second risk is that a random split lets a model learn agency-specific patterns, which is why this project validates on held-out agencies. For outcomes that may be imbalanced, precision-recall measures are more informative than ROC curves (Saito & Rehmsmeier, 2015).
• Machine learning and criminal justice data. Most machine learning work on crime forecasts where and when crime will occur, and not case outcomes, and studies that predict arrest from city incident data generally find tree-based ensembles outperform linear models. This literature also raises ethical concerns: models trained on police records can reproduce biases in how crimes are recorded and investigated (Lum & Isaac, 2016; Richardson et al., 2019). This project therefore reports descriptive differences in outcomes and does not build a tool for targeting individuals or neighborhoods.
• NIBRS structure, coverage, and limitations. NIBRS records each incident as linked segments with far more detail than summary UCR data, which has made it valuable for incident-level research (Roberts, 2009). Agency participation is uneven across years, and California is a clear case: participation was very low in 2021 and partial in 2022, and several of the state’s largest agencies joined in 2024 or later (Asher, n.d.; BJS, n.d.; City of Los Angeles, n.d.). Cross, Wagner, and Bibel (2023) found discrepancies between NIBRS arrest records and agency records, a data quality limitation this project must acknowledge because the outcome is built from arrest and clearance fields. 5. References
Asher, J. (n.d.). Who reported NIBRS data in 2022? [Newsletter post]. <https://jasher.substack.com/p/who-reported-nibrs-data-in-2022>
Avdija, A. S., & Akgul, A. (2021). Examining the clearance rates of violent and non-violent offences in the United States: A trend analysis, 2011-2018. International Journal of Offender Therapy and Comparative Criminology. <https://doi.org/10.1177/0306624X20944688>
Baughman, S. B. (2021). How effective are police? The problem of clearance rates and criminal accountability. Alabama Law Review, 72(1), 47-130. <https://doi.org/10.2139/ssrn.3566383>
Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5-32.
Bureau of Justice Statistics. (n.d.). FY 2023 California Law Enforcement Transition to NIBRS: Rapid Deployment Model Project. <https://bjs.ojp.gov/taxonomy/term/19706>
Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic minority over-sampling technique. Journal of Artificial Intelligence Research, 16, 321-357.
City of Los Angeles. (n.d.). Crime data from 2020 to 2024 [Data set notice on the LAPD transition to NIBRS]. <https://catalog.data.gov/dataset/crime-data-from-2020-to-present>
Cook, P. J., & Mancik, A. (2024). The sixty-year trajectory of homicide clearance rates: Toward a better understanding of the great decline. Annual Review of Criminology, 7. <https://doi.org/10.1146/annurev-criminol-022422-122744>
Cross, T. P., Wagner, A., & Bibel, D. (2023). The accuracy of arrest data in the National Incident-Based Reporting System (NIBRS). Crime & Delinquency. <https://doi.org/10.1177/00111287211067180>
Eck, J. E. (1983). Solving crimes: The investigation of burglary and robbery. Police Executive Research Forum.
Federal Bureau of Investigation. (n.d.). Crime Data Explorer. <https://cde.ucr.cjis.gov/>
Greenwood, P. W., Chaiken, J. M., & Petersilia, J. (1977). The criminal investigation process. D.C. Heath.
Han, J., Pei, J., & Tong, H. (2022). Data mining: Concepts and techniques (4th ed.). Morgan Kaufmann.
Hevner, A. R., March, S. T., Park, J., & Ram, S. (2004). Design science in information systems research. MIS Quarterly, 28(1), 75-105.
Jarvis, J. P., & Regoeczi, W. C. (2009). Homicide clearances: An analysis of arrest versus exceptional outcomes. Homicide Studies, 13(2), 174-188. <https://doi.org/10.1177/1088767909331694>
Kaplan, J. (n.d.). Jacob Kaplan’s concatenated files: National Incident-Based Reporting System (NIBRS) data [Data set]. Inter-university Consortium for Political and Social Research. <https://www.openicpsr.org/openicpsr/project/118281>
Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. ACM Transactions on Knowledge Discovery from Data, 6(4), Article 15.
Lum, K., & Isaac, W. (2016). To predict and serve? Significance, 13(5), 14-19.
Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. Advances in Neural Information Processing Systems, 30.
Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825-2830.
Peffers, K., Tuunanen, T., Rothenberger, M. A., & Chatterjee, S. (2007). A design science research methodology for information systems research. Journal of Management Information Systems, 24(3), 45-77.
Richardson, R., Schultz, J. M., & Crawford, K. (2019). Dirty data, bad predictions: How civil rights violations impact police data, predictive policing systems, and justice. New York University Law Review Online, 94, 15-55.
Ridgeway, G. (n.d.). Working with NIBRS data [Course notes]. <https://raw.githack.com/gregridgeway/R4crim/master/03_Working_with_NIBRS_data.html>
Roberts, A. (2007). Predictors of homicide clearance by arrest: An event history analysis of NIBRS incidents. Homicide Studies, 11(2), 82-93.
Roberts, A. (2009). Contributions of the National Incident-Based Reporting System to substantive knowledge in criminology: A review of research. Sociology Compass, 3(3), 433-458. <https://doi.org/10.1111/j.1751-9020.2009.00209.x>
Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. PLoS ONE, 10(3), e0118432.
United States Department of Justice, Federal Bureau of Investigation. (n.d.). National Incident-Based Reporting System, 2022: Extract files (ICPSR 38925). ICPSR. <https://www.icpsr.umich.edu/web/NACJD/studies/38925>
Wellford, C., & Cronin, J. (1999). An analysis of variables affecting the clearance of homicides: A multistate study. Justice Research and Statistics Association.
Wirth, R., & Hipp, J. (2000). CRISP-DM: Towards a standard process model for data mining. Proceedings of the 4th International Conference on the Practical Applications of Knowledge Discovery and Data Mining, 29-39.
