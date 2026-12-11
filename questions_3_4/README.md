# Questions 3 and 4

This work now follows the `questions_1_2` pattern: focused notebooks, Python workflow modules, saved CSV/JSON results, local fitted pipelines, tests, and report handoff graphics. The previous model choices and numerical results are preserved.

## Read in order

1. [01_eda.ipynb](01_eda.ipynb): permitted data, weekly features, fixed player splits, training-only evidence.
2. [02_classification.ipynb](02_classification.ipynb): original four-model comparison, 12 settings per family, five common folds, ROC/PR plots, and answers.
3. [03_q4_tuning.ipynb](03_q4_tuning.ipynb): the completed 40-setting Q4 follow-up and its tradeoffs.
4. [04_final_evaluation.ipynb](04_final_evaluation.ipynb): saved uncertainty, contact recommendations, all-labeled refits, full private-player rankings, and presentation examples.

Every notebook runs independently. Default execution loads the verified completed results. Set the clearly named rerun/refit flags only when you intend to repeat the same computation. There is no new model selection in the layout change.

## Models and decisions retained

- Original feature set: 103 predictors for churn, 97 for eligible first purchase; cutoff day 146.
- Original seed-42 stratified 80/20 splits and five development folds. Q1/Q2's seed-112 split and feature reductions are not used here.
- Logistic regression, SVM, random forest, and histogram gradient boosting each received 12 settings per question.
- Q3 selects L1 logistic regression; original Q4 selects boosting. The expanded Q4 search remains separate, with the same 40 settings and seed as before.
- Contact capacities stay at 25% for churn and 10% for purchase messages. Costs/campaign capacity were not supplied, so these are assumptions rather than economic optima.
- The original validation results have already been seen. The expanded experiment is a follow-up, not a new independent test. Both original and expanded Q4 rankings are preserved.

Full decisions: [decision_log.md](decision_log.md). Machine-readable choices: [analysis_decisions.json](analysis_decisions.json).

## Files

`features_weekly.py` loads only allowed sources, builds player histories, audits data, and reconstructs the frozen splits. `classification_workflow.py` owns preprocessing, development exploration, original searches, and saved-result loading. `evaluation_workflow.py` owns ROC/PR displays, contact accounting, and the original bootstrap. `classification_evaluation.py` checks saved validation records and refits final pipelines. `q4_tuning_workflow.py` owns the separate expanded search. `result_io.py` provides small shared CSV/JSON utilities.

`results/` contains complete original and expanded candidate/fold traces, validation predictions, contact tables, uncertainty, player examples, and final scores. `results/models/` contains tracked JSON manifests and locally saved, ignored `.joblib` pipelines. A fresh checkout can view all completed results without those binaries; use the final notebook's refit flag to recreate them.

Score files all have `player_id,score`, higher meaning more likely:

- `results/q3_scores.csv`: original churn winner, 2,400 players.
- `results/q4_scores.csv`: original Q4 winner, 1,889 eligible players.
- `results/q4_tuned_scores.csv`: expanded Q4 candidate, the same 1,889 eligible players.

## Run from the repository root

```powershell
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.venv\Scripts\python.exe -m unittest discover -s questions_3_4 -p "test_*.py" -v
.venv\Scripts\python.exe questions_3_4\export_report_figures.py
```

The code uses the scikit-learn 1.10 logistic API, as the original notebook did. The recorded versions and source hashes are in `results/run_manifest.json`; layout/refit checks are in `results/layout_verification.json` and `results/refit_verification.json`. Source validation preserves the original raw hashes and also records LF-normalized hashes, so Git's Windows/Unix line-ending conversions do not invalidate identical data. Actual content changes still invalidate saved results.

Report assembly: [docs/q3_q4_report_handoff.md](../docs/q3_q4_report_handoff.md). Exported PNG/SVG/CSV evidence: [figure gallery](../docs/report_figures/q3_q4/index.html). The exporter reads saved results and fits no models. The final team report still requires exactly two pages per question under D/Y/F/A headings (spec pp. 4, 7, 10, 13–14).
