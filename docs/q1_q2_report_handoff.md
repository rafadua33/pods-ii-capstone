# Grand Départ | Q1 and Q2 report handoff

Use this as source material for the combined report. The capstone allocates **exactly two pages per question**, including figures and tables. Use the four headings **D — What did you do?**, **Y — Why did you do it?**, **F — What did you find?**, and **A — How do you answer the question?** for each question. The assignment describes the regression tasks on page 3, final predictions on page 7, and the report rubric on page 13. [Capstone specifications](PTB_VI_Capstone_Specs.pdf)

**Status for the team.** Q1 model comparison, the reserved test evaluation, and Q2 predictor analysis are complete. The production LASSO was refitted on all **9,600 labeled players**, and the export contains one validated prediction for each of the **2,400 players with withheld scores**. [Final evaluation notebook](../questions_1_2/03_final_evaluation.ipynb) · [Prediction CSV](../questions_1_2/results/q1_final_predictions.csv) · [Production manifest](../questions_1_2/results/q1_production_manifest.json)

## Shared data and evaluation

- Use the day-75 measures from `PTB_VI_Players.csv` to predict the later Grand Départ score. There are 12,000 players, 9,600 labeled scores, and 40 original predictor columns. Player IDs are used to match records. Weekly records and eligibility are outside the scope of Q1 and Q2.
- Preserve the original seed-112 EDA test assignment. The original 7,680 training players and 960 validation players form **8,640 development players**. Every candidate uses the same five shuffled development folds, also with seed 112. Each fit trains on 6,912 players and predicts 1,728 held-out players. We pool the 8,640 held-out predictions to compute development RMSE in Grand Départ points. The **960 reserved labeled test players** provide the final evaluation after selection.
- Engineer the challenge success proportion as `challenges_succeeded = 1 - challenges_failed / challenges_attempted`. A player with zero attempts has an undefined proportion. In the final specification, apply `log1p` to the proportion when defined, impute missing values using the training median on that scale, then standardize. For linear models, learn imputation and standardization on the training portion of each fold. The outcome stays on its original score scale.
- The 40 originals plus the engineered proportion give 41 candidate inputs. The final **B** feature set drops `odometer_miles` and `riding_hours` while retaining `distance_km`. It has 39 inputs. [EDA](../questions_1_2/01_eda.ipynb) · [Regression notebook](../questions_1_2/02_regression.ipynb)

## Q1 · How accurately can we predict each rider's score?

### D — What did you do?

Compare a fold-specific training-mean baseline, OLS, LASSO, Ridge, and XGBoost using common development folds. Compare original and expanded log lists for the linear models. Tune LASSO and Ridge over 40 logarithmically spaced penalties from 0.0001 to 10,000. For XGBoost, test 30 sampled hyperparameter configurations with identical settings and folds for raw and expanded-log inputs. After choosing LASSO, refit its pipeline on all 8,640 development players at the selected penalty. Lock that fit and evaluate it on the 960 reserved players against the mean of the development outcomes.

After evaluation, we refitted the pipeline on all 9,600 labeled players, including the 960 reserved players. We kept the same 39 inputs, feature engineering, 35 log transforms, and λ = 0.307029. We relearned the imputation medians, scaling parameters, and LASSO coefficients using just the labeled rows. We then predicted the withheld Grand Départ scores and matched them to players by `player_id`.

### Y — Why did you do it?

- The mean establishes the error with no player information. OLS measures what an additive linear model can predict. LASSO and Ridge test whether shrinkage improves prediction with correlated inputs. XGBoost tests whether more flexible relationships help.
- The log screen compared raw and `log1p` forms with single-predictor OLS on common folds. Logging improved 37 of 41 individual comparisons, with mean RMSE falling from 134.41 to 123.88 across those separate models. In full OLS, expanding the seven-feature log list improved RMSE by only 0.16 points. Treat that as a useful example of how single-predictor gains need to be checked in the combined model.
- Distance and odometer were nearly perfectly correlated, while riding time also overlapped strongly with distance. Removing odometer and then riding hours changed OLS RMSE by less than 0.02 points and substantially improved coefficient stability. Under expanded logs, the distance coefficient's fold SD fell from 148.24 in full OLS to 5.18 in B, though it still changed signs. B keeps distance as a measure of cycling volume.
- The frozen LASSO uses `log1p` on 35 retained inputs and keeps `tutorial_score`, `activity_types`, `districts_visited`, and `radio_minutes` raw. It had the lowest development RMSE and 22 nonzero coefficients in the 8,640-player refit. Its small edge over Ridge and OLS makes sparsity part of the selection rationale. Selected tutorial-by-practice and tutorial-by-hours interactions did not improve development RMSE over ordinary LASSO.
- The 960 reserved players provided an independent evaluation of the development fit. Once the specification was fixed and the evaluation complete, their scores could also inform the production fit used for the withheld players.

### F — What did you find?

These are the best reported development configurations within each model family. The full export includes both linear preprocessing variants. Tuning and selection used these same development folds.

| Model | Development CV RMSE |
|---|---:|
| Training mean | 151.145 |
| OLS, B with expanded logs | 81.527 |
| LASSO, B with expanded logs | **81.464** |
| Ridge, B with expanded logs | 81.504 |
| XGBoost, B with raw or expanded-log inputs | 82.672 |

Raw and logged XGBoost inputs produced identical held-out predictions across all 30 paired configurations. The best sampled configuration used 500 trees, depth 2, and learning rate 0.03. The selected LASSO used **λ = 0.307029** with development **R² = 0.7094**. [Full development comparison](report_figures/q1_q2/q1_development_comparison.csv)

| Model on the same 960 reserved players | RMSE | R² | MAE |
|---|---:|---:|---:|
| Locked LASSO | **78.45** | **0.703** | **63.01** |
| Development-mean baseline | 143.98 | ≈ 0 | 114.42 |

The production CSV passed validation. It has exactly one finite prediction for each of the 2,400 withheld player IDs, and the saved production pipeline reproduced all exported scores.

### A — How do you answer the question?

On the 960 reserved players, the locked LASSO trained on 8,640 development players achieved **78.45 points of RMSE** versus **143.98** for the development-mean baseline, a **45.5% reduction**. The test scatterplot shows that predictions generally track observed scores, while the residuals show substantial uncertainty for individual riders. The production model fitted on all 9,600 labels generated 2,400 predictions. Their RMSE is unknown because the outcomes are hidden.

**Place in the report.** Use the two-panel test figure with actual versus predicted scores and residuals versus predictions. Include the development comparison table and the final test numbers, labeled by evaluation sample. If space is tight, give the two test rows in prose or in a compact table alongside the figure. [Test figure (PNG)](report_figures/q1_q2/q1_test_predictions.png) · [Test figure (SVG)](report_figures/q1_q2/q1_test_predictions.svg) · [Development table (PNG)](report_figures/q1_q2/q1_development_comparison.png) · [Final test table (PNG)](report_figures/q1_q2/q1_final_test_performance.png)

## Q2 · Which variables best predict performance?

### D — What did you do?

Define **“best”** as the largest increase in pooled held-out development RMSE after removing one input and refitting the remaining predictors. Use the locked LASSO specification as the reference. Omit each of its 39 inputs in turn and refit across the same five folds, with the same lambda and transformation rules and with fold-specific imputation and scaling. This gives **195 omission fits plus five full reference fits**. Record both the pooled change and the five paired fold changes. Use the frozen model's signed standardized coefficients and selection counts from the five development fits to describe direction and stability. Also compare the omission of four overlapping engagement inputs together. [Q2 notebook](../questions_1_2/04_q2_predictor_interpretation.ipynb)

### Y — Why did you do it?

Coefficient size measures the predicted difference for a one-standard-deviation increase in a transformed input, holding other inputs fixed. Omission and refitting measure how much the remaining inputs can compensate for losing that predictor. The two measures can give different rankings when variables overlap. Use a four-item shortlist because these are the four largest pooled losses and each omission worsens RMSE in every fold. This is a reporting choice supported by fold consistency. Fine differences in rank are uncertain because the training samples overlap and the same folds helped select lambda.

### F — What did you find?

| Rank | Predictor | RMSE increase when omitted | Signed standardized coefficient | Selected / worse when omitted |
|---|---|---:|---:|---|
| 1 | Tutorial score | **+8.204** | +49.80 | 5/5 · 5/5 |
| 2 | Practice drills | **+0.663** | +20.17 | 5/5 · 5/5 |
| 3 | Challenge breadth | **+0.373** | +13.63 | 5/5 · 5/5 |
| 4 | Competitive hours | **+0.255** | +23.96 | 5/5 · 5/5 |
| Comparison | Real-money spending | **−0.0009** | 0.00 | 2/5 · 0/5 above 0.01 points |

All four shortlisted coefficients were positive in all five development folds. Tutorial omission raised fold RMSE by **7.27–9.35 points**. The frozen coefficients are positive for players with higher initial tutorial scores, more practice drills, more challenge categories attempted, and more hours spent in competitive modes, respectively, conditional on the other inputs. Challenge breadth is `activity_types`, the number of distinct challenge categories attempted out of 12. Practice drills count unscored handling drills completed outside challenges. The tutorial score is a 0–100 assessment before free play and serves as an early benchmark. For practice drills and competitive hours, the standardized coefficient refers to the logged input. [Shortlist and fold counts](report_figures/q1_q2/q2_predictor_shortlist.csv) · [All omission results](../questions_1_2/results/q2/all_omission_ranking.csv)

**Overlap.** Hours played, active days, competitive hours and practice drills have transformed Pearson correlations of **0.61–0.85**. Tutorial score correlates **0.07–0.09** with these four. Hours played has a large standardized coefficient (+25.38), but its individual omission increases RMSE by only **0.002**, consistent with other inputs carrying overlapping information. Removing all four together increases RMSE by **1.278** in pooled predictions and worsens all five folds. That measures these four inputs jointly while sessions, challenge measures and other engagement proxies remain. Individual losses cannot be added to obtain a group contribution. [Group omission results](../questions_1_2/results/q2/drop_refit_comparison.csv)

**Secondary finding if space permits.** Challenges failed ranks fifth (+0.122 RMSE, worse in four folds), with a consistently negative conditional coefficient (−15.27) despite its positive marginal EDA correlation. The related success proportion retains information from failed and attempted challenges when either count is omitted. Explain its construction and the zero-attempt treatment in the methods.

### A — How do you answer the question?

**Initial tutorial performance is the strongest distinct predictor, and the evidence favors Racing over Finance for prediction.** Practice drills contributed modest additional predictive value with other recorded inputs available. Dropping real-money spending changed RMSE by essentially zero, and its frozen coefficient was zero. For a player looking to improve, the tutorial gives a starting benchmark, and drills and competitive play are reasonable areas to focus on based on the patterns we observed. These observations cannot tell us how much a given player would improve with extra drills or what would happen if they spent money. Prior skill or motivation could influence both engagement and later scores. A causal recommendation would need a design that isolates the effect of changing practice or spending.

**Place in the report.** Use the omission figure as the main evidence and the compact shortlist table for coefficient direction and stability. The spending row is a comparison alongside the ranked four. The right panel zooms in after excluding tutorial score. The points show paired fold changes. [Omission figure (PNG)](report_figures/q1_q2/q2_predictor_omissions.png) · [Omission figure (SVG)](report_figures/q1_q2/q2_predictor_omissions.svg) · [Shortlist table (PNG)](report_figures/q1_q2/q2_predictor_shortlist.png)

## Assets and reproducibility

From the repository root, run `.venv/bin/python questions_1_2/final_predictions.py` with the frozen development pipeline available. The workflow saves the fitted production pipeline locally under the repository's existing convention for model binaries. [Production workflow](../questions_1_2/final_predictions.py) · [Local production pipeline](../questions_1_2/results/models/q1_lasso_all_labeled.joblib) · [Production manifest](../questions_1_2/results/q1_production_manifest.json) · [Prediction CSV](../questions_1_2/results/q1_final_predictions.csv)

The preview includes both questions' figures, tables, and captions. Use the 300-dpi PNGs for insertion, SVGs for vector editing, and CSVs for editable report tables. Keep the larger exploratory charts and tuning curves in the notebooks as backup material. [Report asset preview](report_figures/q1_q2/index.html) · [Captions](report_figures/q1_q2/captions.json) · [Export script](../questions_1_2/export_report_figures.py)
