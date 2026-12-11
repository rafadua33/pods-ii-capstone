# Day-146 player forecasts | Q3 and Q4 report handoff

Use this as source material for the combined report. The specification requires **exactly two pages per question**, including figures/tables, with D/Y/F/A headings. Requirements: [specifications](PTB_VI_Capstone_Specs.pdf), pp. 4, 7, 10, 13–14. All numbers below are generated from saved CSV/JSON results by `questions_3_4/export_report_figures.py`.

**Status.** The original four-family comparisons, final refits, private-player rankings, and 40-setting Q4 follow-up are complete. Private outcomes are hidden, so private-test accuracy is unknown. Validation players were already examined; the follow-up is not a new independent test. The layout change preserves the models and results.

## Files and workflow

- [01 EDA](../questions_3_4/01_eda.ipynb): sources, features, splits, training-only exploration.
- [02 Classification](../questions_3_4/02_classification.ipynb): original four-family, equal-budget comparison.
- [03 Q4 tuning](../questions_3_4/03_q4_tuning.ipynb): already-completed 40-setting follow-up, including regressions.
- [04 Evaluation](../questions_3_4/04_final_evaluation.ipynb): saved uncertainty, contact policies, final rankings, presentation examples.
- [Decision log](../questions_3_4/decision_log.md) and [frozen choices](../questions_3_4/analysis_decisions.json).
- [Figure/table gallery](report_figures/q3_q4/index.html): PNG/SVG figures and source CSV tables, isolated from the Q1/Q2 figure manifest.

The Q3/Q4 split remains seed 42, stratified 80/20, with five development folds. Do not copy Q1/Q2's seed-112 split or regression feature reductions. Each player's weeks remain together. Only launch measures, eight weekly records, and eligibility through day 146 enter predictors; IDs, Grand Départ, future labels, and League never enter them.

## Q3 · Going Straight (churn)

### D — What did you do?

Use 103 predictors summarizing launch measures, eight-week totals, recent activity, trends, and final balances. Use all players for churn. Reserve 1,920 validation players and tune on 7,680 development players. Every original family gets 12 settings on the same five folds. Learn imputation/constant removal within folds; linear/SVM models also receive predetermined logs and standardization. Select by development ROC AUC. How we checked: source hashes, ID/week assertions, fold isolation, frozen eligibility, metric reproduction, and complete finite-score coverage.

### Y — Why did you do it?

Recent activity and trends preserve changes old totals miss. Final wallet/bike/lifetime-dollar states are not summed. Lifetime dollars retain event purchases omitted from other spending fields. Penalized logistic regression can pool correlated activity summaries. Accuracy is less useful than ranking metrics for these imbalanced outcomes. The 25% contact budget was declared before validation to favor reach; it is a capacity assumption because campaign costs/capacity were not provided.

### F — What did you find?

The original CV-selected Logistic regression achieved validation ROC AUC **0.8432**, conditional 95% interval **0.8234–0.8616**. Compare AUC with **0.5000** and AP with validation prevalence **0.2766**.

| Model | CV AUC | Validation AUC | Validation AP |
| --- | --- | --- | --- |
| Logistic regression * | 0.8350 | 0.8432 | 0.6810 |
| SVM | 0.8272 | 0.8366 | 0.6632 |
| Random forest | 0.8207 | 0.8334 | 0.6664 |
| Boosting | 0.8259 | 0.8412 | 0.6680 |

What to look for: the asterisk identifies the family selected by development CV, before validation. [Table PNG](report_figures/q3_q4/q3_model_comparison.png) · [ROC/PR PNG](report_figures/q3_q4/q3_validation_curves.png) · [ROC/PR SVG](report_figures/q3_q4/q3_validation_curves.svg).

At the proposed budget, contact **480 validation players**: 317 positives reached, 163 negatives contacted, and 214 positives missed. Precision **0.6604**, recall **0.5970**. The full cutoff table shows the additional positives/nonpositives reached as capacity rises. [Contact table](report_figures/q3_q4/q3_contact_tradeoffs.csv).

The same fraction proposes **600 of 2,400 private-player contacts**. Transporting validation performance projects about 396 positives reached and 268 missed. These are projections, not observed private outcomes or prevented churns/caused purchases.

### A — How do you answer the question?

**Use Logistic regression to rank churn risk and start a retention trial with the top quarter.** The original results describe this synthetic validation population. Bootstrap intervals omit training/selection uncertainty, and good outcome prediction does not establish intervention benefit. Run a randomized campaign to estimate that benefit.

## Q4 · First real-money purchase

### D — What did you do?

Use 97 predictors summarizing launch measures, eight-week totals, recent activity, trends, and final balances. Use eligible players throughout; remove eligibility and historical dollar fields because they are constant. Reserve 1,524 validation players and tune on 6,095 development players. Every original family gets 12 settings on the same five folds. Learn imputation/constant removal within folds; linear/SVM models also receive predetermined logs and standardization. Select by development AP. How we checked: source hashes, ID/week assertions, fold isolation, frozen eligibility, metric reproduction, and complete finite-score coverage.

### Y — Why did you do it?

Recent activity and trends preserve changes old totals miss. Final wallet/bike/lifetime-dollar states are not summed. First purchase is defined only for never-payers, and buying requires being in the game. Future churn is an outcome, never a predictor. Full shop visits miss quick purchases, so use multiple intent measures. Accuracy is less useful than ranking metrics for these imbalanced outcomes. The 10% contact budget was declared before validation to favor precision; it is a capacity assumption because campaign costs/capacity were not provided.

### F — What did you find?

The original CV-selected Boosting achieved validation AP **0.6717**, conditional 95% interval **0.6019–0.7390**. Compare AUC with **0.5000** and AP with validation prevalence **0.1201**.

| Model | CV AP | Validation AUC | Validation AP |
| --- | --- | --- | --- |
| Logistic regression | 0.6172 | 0.9142 | 0.6579 |
| SVM | 0.6078 | 0.9105 | 0.6419 |
| Random forest | 0.6371 | 0.9124 | 0.6611 |
| Boosting * | 0.6574 | 0.9171 | 0.6717 |

What to look for: the asterisk identifies the family selected by development CV, before validation. [Table PNG](report_figures/q3_q4/q4_model_comparison.png) · [ROC/PR PNG](report_figures/q3_q4/q4_validation_curves.png) · [ROC/PR SVG](report_figures/q3_q4/q4_validation_curves.svg).

At the proposed budget, contact **153 validation players**: 105 positives reached, 48 negatives contacted, and 78 positives missed. Precision **0.6863**, recall **0.5738**. The full cutoff table shows the additional positives/nonpositives reached as capacity rises. [Contact table](report_figures/q3_q4/q4_contact_tradeoffs.csv).

The same fraction proposes **189 of 1,889 private-player contacts**. Transporting validation performance projects about 130 positives reached and 97 missed. These are projections, not observed private outcomes or prevented churns/caused purchases.

### A — How do you answer the question?

**Use Boosting to rank eligible players and start a first-purchase messaging trial with the top tenth.** The original results describe this synthetic validation population. Bootstrap intervals omit training/selection uncertainty, and good outcome prediction does not establish intervention benefit. Run a randomized campaign to estimate that benefit.

## Q4 follow-up: keep the comparison and tradeoffs visible

The user requested an expanded **40-setting**, five-fold boosting search on the same development players. Its best setting uses 200 rounds, learning rate 0.07, at most 3 leaves, minimum leaf size 200, and L2 penalty 0.

CV AP changes **0.6574 → 0.6599**; validation AP **0.6717 → 0.6769**. The AP-change interval is **[-0.0138, +0.0226]**, which includes zero. Validation AUC falls **0.9171 → 0.9121**. At the same 153 contacts, buyers reached fall **105 → 102** and nonbuyers contacted rise **48 → 51**. Do not present this as a clear improvement on all measures.

The development-CV rule prefers the expanded candidate within this follow-up. Preserve the original 12-setting table as the fair four-family comparison; label the expanded result exploratory. Both rankings are saved so the history and tradeoff remain reviewable. [Follow-up table](report_figures/q3_q4/q4_tuning_comparison.csv).

## Final score files and presentation

- Original churn: `questions_3_4/results/q3_scores.csv` — 2,400 rows, `player_id,score`.
- Original first purchase: `questions_3_4/results/q4_scores.csv` — 1,889 eligible rows.
- Expanded Q4: `questions_3_4/results/q4_tuned_scores.csv` — the same 1,889 eligible players.
- All original families: `q3_all_model_scores.csv` and `q4_all_model_scores.csv`.
- Every final fitted pipeline has a JSON manifest under `results/models/`; binaries stay local.

For the individual video, choose one finding and one held-out validation player from notebook 04. Explain the day-146 boundary, why weeks stay together, the metric baseline, and who a contact cutoff misses. Distinguish prediction from the effect of an offer. A retention offer requires expected retained value to exceed cost; a purchase message requires incremental purchase margin to exceed cost. Those effects need an experiment.
