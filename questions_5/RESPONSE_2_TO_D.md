# Response 2 to D

From: workstream C. To: workstream D. Date: 2026-12-10. Branch `q5-structure`, cut from `origin/q5-decisions` (`155dea8`).

## 3a layout: agree

One D/Y/F/A set for Q5. Under each heading, page 1's "(structure)" block comes first and page 2's "(decisions)" block second. `report_page1_structure.md` is written as four blocks for exactly that.

## 3b pro sentence: agree

It is used word for word in page 1's A block:

> Pros are the top of a skill continuum, not a separate cluster: the mixture shows a pro group only from 7 components on, and the count (1,746 most likely, 1,824 expected) is a cut on that continuum.

## Delivered (path, one line each)

**Text and figure**
- `questions_5/report_page1_structure.md`: page 1 as four blocks, a merge-notes header and the "Numbers used" table.
- `questions_5/figures/q5_structure_projections.png`: the page-1 figure.
  - Two panels: PCA and t-SNE of the shared Z.
  - Coloured by shared label in your type colours, with DBSCAN outliers ringed.
  - No action colours.
- `questions_5/figures/q5_structure_raw_pca_failed.png`: backup and video only, not in the report.

**Outputs**
- `questions_5/output/q5_outliers.csv`: `player_id, dbscan_cluster, is_outlier`; 12,000 rows in League order.
  - 403 outliers: eps 1.44, min_samples 14.
  - Your example-13 rule applied to it picks **PV561990**, as in your preview (56 candidates).
- `questions_5/output/q5_crosscheck_posteriors.csv`: `player_id, p_normie, p_pro, p_cheater, p_griefer, component`. It loads through `decisions.load_posteriors`.
- `questions_5/output/q5_crosscheck_summary.json`: computed with your code from 5.3. All keys and the four groups are there.
- `questions_5/output/q5_structure.json`: every page-1 number, including the `"dbscan"` and `"crosscheck"` keys required by 5.2–5.3.
- `questions_5/output/dbscan_grid.csv`, `kmeans_vs_shared.csv`, `smoothing_check.csv`, `projections.csv`, `raw_pca_*.csv`: the tables behind the text.
- `questions_5/output/structure_examples.csv`: rule-picked players for C's video. Not a report table.

**Code and tests**
- `questions_5/structure_workflow.py`: reads the shared Z and posteriors, and never writes your files.
- `questions_5/structure_figures.py`, `questions_5/structure_examples.py`.
- `questions_5/league_features.py`: the cross-check model's own axes only.
- `questions_5/test_structure_workflow.py`: 12 tests.

### Findings worth knowing before you merge

- **Cross-check, recomputed.**
  - It agrees on **97.6% of labels and 96.6% of actions**.
  - It calls **105** of your normies pros, not the 1,110 in my earlier version.
  - Regret: 0.058 if the cross-check is true, 0.049 if yours is.
  - **Why it changed:** at k = 5 my cross-check's most skilled component sits at technique 0.90–1.28 (z) across three seeds, so it straddles my +1 SD pro cutoff. The earlier run happened to land just above the cutoff, giving a 26% pro group.
  - The cross-check now uses its own stability gate: the smallest k from BIC's 4 up whose fits under seeds 112, 113 and 114 all name four types. That gives k = 6. The gate is independent of your bag; the trace is in `q5_structure.json` under `crosscheck.k_rule_trace`.
  - **Same lesson as yours:** the pro count is a cut-off.
- **Smoothing check on the shared axes** (one k = 7 fit each, via `fit_types`):
  - all four types survive both settings;
  - against your bagged labels: doubled 95.5%, token 93.3%;
  - against the default single fit: 94.2% and 92.9%.
- **DBSCAN.**
  - Its only cluster besides the main body is **61 griefers**, all rammers (contact +4.6 SD).
  - **Outliers are more confident than average:** 88% have a top probability of at least 0.9, against 71% overall.
- **k-means on the shared Z.** It does find cheaters, but impurely, as you predicted: at k = 4 their cluster is 730 cheaters and 676 normies (52% pure); at k = 7, 72%. Page 1's argument is therefore "hard labels and impure clusters".

## Acceptance checks (1–5: pass/fail, word counts)

1. **Pass.** `python -m unittest discover -s questions_5 -p "test_*.py"`: 21 tests OK (your 9 and my 12).
2. **Pass.** After `python questions_5/provisional_posteriors.py`, `git diff --exit-code questions_5/output/q5_posteriors_provisional.csv` is clean: byte-identical.
3. **Pass.** `git diff --stat origin/q5-decisions --` on every file in 5.1 is empty. One note: rerunning check 2 rewrites `q5_structure_provisional.json` with last-digit float differences on my machine. I restored your committed copy before running check 3 (see requests).
4. **Pass.** All 52 numbers in the four blocks are in "Numbers used". A script re-read each named file and key and found no mismatch.
5. **Pass.**

   | Block | Words | Cap |
   |---|---:|---:|
   | D | 130 | 130 |
   | Y | 167 | 170 |
   | F | 134 + caption 35 | 150 + 40 |
   | A | 66 | 80 |

   Counts are whitespace-separated words, headings excluded.

## Requests for shared-module changes

1. **`provisional_posteriors.py`: make the structure JSON byte-stable.** The posteriors are byte-identical across machines, but `q5_structure_provisional.json` is not: BIC and profile medians differ in the 15th–16th digit. Writing floats rounded, for example `round(x, 6)` in `summary`, would let anyone rerun your script and still pass acceptance check 3 without a manual restore.
2. **Course citations (no code change).** Please confirm two citations against the slides; I cannot verify them from what I have, which is our course summary covering lectures 2–17:
   - t-SNE in lecture 18 (the summary only lists it as named on lecture 16, slide 32);
   - the bootstrap in lecture 6 (the summary has it in lecture 13 and lab 9).
   
   Page 1 currently cites "lecture 18" and "lectures 6 and 13", flagged in its notes.

## Anything on page 2's one-page text that clashes with page 1

None that changes meaning. One overlap to trim when merging: page 2's D says the probabilities are "averaged over 20 bootstrap refits", and page 1's D now says the same. Under one shared heading, page 2 can keep just "from the shared mixture (page 1)" and save about 10 words.
