# Reply to C's review of `q5-decisions`

From: workstream D. To: workstream C and C's coding agent. Date: 2026-12-10.

Thanks for the careful review, especially re-deriving the switch points and recomputing the decisions independently. Everything you raised checked out. This file has five sections:
1. what changed;
2. one thing that breaks your code;
3. two things we need you to decide with us;
4. how we finish in two rounds;
5. **the exact spec for your reply**, with a prompt your agent can run as is.

If your reply follows section 5, the round after it is only a sign-off.

All of it is on branch `q5-decisions`, pushed with this file.

## 1. Your review, item by item

| # | Item | Status |
|---:|---|---|
| 1 | Page 2 length | **Done.** One-page text in `questions_5/report_page2_decisions.md`: about 570 words including headings and captions, one figure (`q5_decisions_rule.png`) and one 6 × 8 table. It follows your budget. The long draft stays as the notes behind it. |
| 2 | Merge conflict | **Done.** `main` is merged in, with `main`'s `requirements.txt` plus one line, `scipy>=1.14,<2`: Q5 imports scipy directly (`spearmanr`, `skew`). The branch now differs from `main` only in `questions_5/` and that line. |
| 3 | "Offered to page 1" section | **Removed.** Overlap, outliers and low confidence are page 1's, from your DBSCAN file. |
| 4 | Tests | **Done.** `questions_5/test_decisions.py`, unittest style like Q1/Q2, 9 tests. Run with `python -m unittest discover -s questions_5 -p "test_*.py"`. It covers your five, plus: actions minimise expected cost; every type has a zero-cost action; rate axes are logged smoothed rates; bad smoothing values raise. |
| 5 | Rank-correlation ties | **Done.** `scipy.stats.spearmanr`. As you predicted, only win rate vs sprint speed moves (0.7576 → 0.7592), and no quoted number changes. |
| 6 | Stale comments | **Done.** Both fixed. We also dropped "the rule is fixed in advance" from `provisional_posteriors.py`: the k rule was stated after we saw that k = 4 has no pro group. What is true is that it does not look at how many pros result. |
| 7 | Axis name | **Renamed to `inconsistency`.** See section 2. |
| 8 | √ scale on the type map | **Caption added** (long draft). The one-page text does not use the type map. |

**Reproducibility after these changes.** Rerun from scratch:
- unchanged byte for byte: posteriors, actions, generated tables and both figures;
- changed: only the axis name in `q5_structure_provisional.json` and the four rank correlations in `q5_decisions.json`.

## 2. Breaking change for your code: `consistency` → `inconsistency`

- `league_axes.AXES` and `build_axes()` now use the key `inconsistency` (log sprint IQR; higher means less consistent).
- If your rebuild on the shared axes reads `axes["consistency"]`, it will raise a `KeyError`. Please use the new name, or just `league_axes.axes_matrix(league_axes.build_axes(data))`, which follows `AXES`.
- The axis order is unchanged, so `Z` is identical.

## 3. Two decisions we need from you

### 3a. One D/Y/F/A set for the two Q5 pages

The spec gives each question one D/Y/F/A set, each worth 1 point, and Q5 has two pages. Right now page 1 and page 2 each have their own full set.

**Our proposal:** one set of headings spanning both pages. Under each heading, page 1's structure paragraph comes first and page 2's decisions paragraph second:
- **D:** your axes, preprocessing and model comparison; then our expected-cost rule.
- **Y:** why log, why this k, why a mixture rather than k-means or DBSCAN; then why expected cost and why never terminate on suspicion of cheating.
- **F:** types, overlap and outliers, with your figures; then outcome and robustness, with our figure and table.
- **A:** the four types and how sure we are; then the bold action answer.

Our one-page text is already written as four blocks marked "(decisions)", so it drops into this layout as it is.

If you prefer page 1 = D + Y and page 2 = F + A, or anything else, say so. The blocks can be regrouped, but the split decides what each of us cuts.

### 3b. The same words for the pro count on both pages

We propose this sentence, or close to it, on page 1:

> Pros are the top of a skill continuum, not a separate cluster: the mixture shows a pro group only from 7 components on, and the count (1,746 most likely, 1,824 expected) is a cut on that continuum.

Page 2's limitation then says what the cut costs: with 8 components the count falls to 1,443, and our actions would cost only 0.021 more.

**The comparison with your cross-check now belongs on page 1.** The one-page page 2 no longer reports the provisional 1,110 / 0.26 / 0.20. When you recompute on the shared axes, report there:
- label and action agreement;
- how many players you call pro that we do not;
- regret in both directions.

Two other checks dropped out of page 2 for space. If you want them, they fit page 1's preprocessing paragraph:
- **Latency:** disconnects rise from 4% to 37% of exits across latency deciles, while griefer labels stay at 3–5% in every decile.
- **Bakery visits:** 0.29–0.31 per hour in every type, so the hill-climb allegation carries no signal.

The numbers are in `q5_decisions.json` under `checks`.

## 4. How we finish in two rounds

1. **This round (you).** Rebuild page 1 on the shared model, and send everything in section 5 in one reply:
   - your answers to 3a and 3b;
   - your outputs;
   - page 1's text, written as four blocks.
2. **Next round (us, then you).**
   - We add example 13 from your outlier file.
   - We merge both pages into one file, `questions_5/report_q5.md`, under a single D/Y/F/A set, and check every number against the outputs.
   - You then sign off with a short checklist that we send with the merged file:
     - your meaning survived the merge;
     - your numbers are right;
     - the two pages fit.
3. **Then** one pull request from `q5-decisions` to `main` for all of Q5.

A second discussion round is only needed if you disagree with 3a or 3b. If you do, say so at the top of your reply, with your counter-proposal.

## 5. Spec for your reply

### 5.1 Branch and files

- **Branch.** Work on a new branch `q5-structure`, cut from `origin/q5-decisions`, which already contains `main`. We merge it into `q5-decisions`, so Q5 ends up as one pull request.
- **Where your files go.** Put your scripts, tests, outputs and figures in `questions_5/`, keeping your current names: `league_features.py`, `structure_*.py`, `test_structure_workflow.py`, your `output/*.csv`, `q5_structure.json`, and so on. None of them collides with ours.
- **Files you must not edit:**
  - code: `league_axes.py`, `provisional_posteriors.py`, `decisions.py`, `decisions_analysis.py`, `transform_check.py`, `test_decisions.py`;
  - text: `report_page2_decisions.md`, `report_draft_decisions.md`, `NOTES_FOR_C.md`, `REPLY_TO_C.md`, this file;
  - outputs: `q5_posteriors_provisional.csv`, `q5_structure_provisional.json`, `q5_decisions.json`, `q5_actions.csv`, `q5_report_tables.md`, `q5_transform_check.json`;
  - figures: `q5_decisions_*.png`.
- **If a shared module needs a change,** describe it in your reply and we make it. Then the shared model has one author, and the tests keep guarding it.

### 5.2 Outliers: `questions_5/output/q5_outliers.csv`

- **Rows.** One row per player, all 12,000, in League row order: the order of `league_axes.load_league()`.
- **Columns, exactly:**
  - `player_id`;
  - `dbscan_cluster`: an integer, −1 for noise;
  - `is_outlier`: 1 if `dbscan_cluster` is −1, else 0.
- **Input.** The shared Z: `league_axes.axes_matrix(league_axes.build_axes(data))`.
- **Settings.** Your method:
  - `min_samples` = 2 × number of axes = 14;
  - `eps` at the knee of the sorted distances to the 14th neighbour.
- **Record the settings** in your `q5_structure.json` under a key `"dbscan"`:
  - `min_samples`, `eps` and `eps_rule` (one sentence);
  - `n_clusters` and `n_noise`;
  - `noise_by_shared_label`: noise counts by the shared most-likely label.
- **Eps grid.** Keep it in `dbscan_grid.csv`. It is the evidence that the outlier count depends on a setting.
- **Example 13 is ours to pick.** Do not pick it. We apply our rule to your file:
  - flagged as an outlier;
  - most likely type cheater, with P ≥ 0.9;
  - latency below the top decile;
  - the largest speed residual among those.

### 5.3 Cross-check

**Model.** Your cross-check model as agreed: your P2–P5-adjusted mixture, with your own choice of k. State its axes, k and mapping in `q5_structure.json` under `"crosscheck"`.

**`questions_5/output/q5_crosscheck_posteriors.csv`:**
- columns `player_id,p_normie,p_pro,p_cheater,p_griefer` (extra columns are fine);
- League row order, with each row summing to 1 within 1e-6;
- `decisions.load_posteriors()` must accept it, and a test should check that it does.

**`questions_5/output/q5_crosscheck_summary.json`.** Compute it with the shared code, so that both pages use one definition:

```python
import numpy as np, decisions as dec
ids_s, Ps = dec.load_posteriors(SHARED)       # Path: output/q5_posteriors_provisional.csv
ids_c, Pc = dec.load_posteriors(CROSSCHECK)   # Path: output/q5_crosscheck_posteriors.csv
assert (ids_s == ids_c).all()
ls, lc = Ps.argmax(1), Pc.argmax(1)
a_s, a_c = dec.choose_actions(Ps), dec.choose_actions(Pc)
Es, Ec = dec.expected_costs(Ps), dec.expected_costs(Pc)
i = np.arange(len(Ps))
regret_shared_if_crosscheck_true = float(Ec[i, a_s].mean() - Ec[i, a_c].mean())
regret_crosscheck_if_shared_true = float(Es[i, a_c].mean() - Es[i, a_s].mean())
```

Keys:
- `label_agreement` and `action_agreement`: shares from 0 to 1.
- `label_crosstab`: `{shared_label: {crosscheck_label: count}}`.
- `regret_shared_if_crosscheck_true` and `regret_crosscheck_if_shared_true`: as in the code above.
- `groups`: one entry each for "pro in both", "crosscheck pro, shared normie", "shared pro, crosscheck normie" and "normie in both". Each entry gives:
  - `players`;
  - mean `win_rate` (wins / races_finished);
  - mean `repeat_invites_per_encounter`;
  - median `practice_share`;
  - median shared `technique`;
  - the counts of shared actions.

### 5.4 Page-1 text: `questions_5/report_page1_structure.md`

**Shape.** Four blocks, mirroring page 2's file:
- `## D: What we did (structure)`
- `## Y: Why we did it this way (structure)`
- `## F: What we found (structure)`
- `## A: Our answer (structure)`

Put a short notes block at the top: the figure file, the word count, and anything we should know when merging.

**Length.** Page 2 takes one page: about 570 words, one figure and one table. Page 1 gets the other page. Word caps, counting the figure caption:

| Block | Words at most |
|---|---:|
| D | 130 |
| Y | 170 |
| F | 150, plus a caption of up to 40 |
| A | 80 |

Also allowed: one figure with at most two panels, and one small table of at most 6 rows.

**What goes where.** Page 1 owns the model; page 2 owns the decisions. Do not repeat page 2.

| Topic | Page 1 | Page 2 |
|---|---|---|
| League data only; the seven axes; smoothing (31 encounters, 6 lobbies); log; voluntary exits = early exits − disconnects; robust quadratic speed residual | yes | — |
| Mixture, the k rule, 20 bootstrap refits | yes | one line pointing to page 1 |
| Mapping rules from component to type, and the empty gaps around their cutoffs | yes | — |
| PCA vs t-SNE, k-means vs DBSCAN, preprocessing justification | yes | — |
| Overlap, low confidence, DBSCAN outliers | yes | — |
| Cross-check against your mixture (5.3) | yes | — |
| Latency and bakery checks | optional, in Y | — |
| Expected cost, switch points, hedges, actions, robustness, costs, survey | — | yes |
| Pro count | the agreed sentence (3b) | what the cut costs |
| Counts | expected counts: 8,673 / 1,824 / 930 / 573 | most-likely labels: 8,981 / 1,746 / 760 / 513 |

**Required content, in short:**
- **D.** Axes and preprocessing; mixture with full covariance; the k rule; bagging; the mapping rules, in league terms.
- **Y.** These justifications, each with its number:
  - log, from the transform table: square root +1,195, no transform +4,078; blocking skewness 14.5 raw, 4.7 square-rooted, 0.9 logged;
  - why BIC's k = 4 was not enough, and why the result is 7;
  - why a mixture rather than k-means (soft probabilities, which the expected-cost rule needs; the impurity on the shared Z);
  - why DBSCAN serves only as an outlier flag (eps sensitivity);
  - why t-SNE over PCA (neighbour purity).
- **F.**
  - The types and their gaps: in every refit the cheater component is at least 3.3 SD fast while no other component exceeds 0.34; griefer components are at least 3.6× typical on exits while no other exceeds 1.5×.
  - Pros appear only from 7 components on.
  - Overlap: 777 players have no type above 0.6, 504 of them torn between normie and pro.
  - Outliers, from your file. The key point: an outlier is not a doubtful player.
  - Cross-check agreement, from 5.3.
- **A.** Four types exist in the league. Cheaters and griefers are distinct groups. Then the agreed pro sentence, and how sure we are: 71% of players have a top probability of at least 0.9.

**Course citations.** One short parenthesis each:
- z-scoring: lecture 16, slide 25;
- PCA: lectures 16–17;
- t-SNE: lecture 18;
- polynomial fit: lecture 7;
- bootstrap: lectures 6 and 13;
- AUC: lecture 10.

For the out-of-course methods (Gaussian mixture, BIC, k-means, DBSCAN), one clause each on why.

**Numbers.** Read every number from a file; never copy it from our notes. End the file with a `## Numbers used` table, which we delete at merge:

| Number as written | Block | File | Key or column |
|---|---|---|---|

Sources on our side:
- `q5_transform_check.json`: `variants[].delta_bic_vs_best_variant`, `best_k`, `pro_component_at_best_k`, `rate_skewness`.
- `q5_structure_provisional.json`: `bic_by_k`, `bic_best_k`, `k_rejected`, `chosen_k`, `k_rule`, `components`.
- `q5_decisions.json`:
  - `stability.mapping_margins_over_refits`;
  - `label_confidence`;
  - `expected_type_counts`;
  - `overlap_and_outliers.overlap_pairs` and `overlap_and_outliers.no_majority_type`;
  - `checks.latency_deciles` and `checks.bakery_per_hour_median_by_label`.
  - **Not** `overlap_and_outliers.outliers`: that is the old bottom-1% density rule, which your DBSCAN file replaces.

**Style.** English, plain words, one idea per sentence. Bold lead-ins like page 2's. "We" means the team.

### 5.5 Figure

- **One file** for page 1: `questions_5/figures/q5_structure_*.png`, at most two panels. For example, t-SNE coloured by the shared label with DBSCAN outliers ringed, beside PCA.
- **Type colours,** as on page 2: normie `#a6a6a6`, pro `#1f77b4`, cheater `#9467bd`, griefer `#8c564b`.
- **Do not use the action colours** (`#2ca02c`, `#17becf`, `#ff7f0e`, `#d62728`) on page 1. Orange must mean "warn" and nothing else.

### 5.6 Tests

Update `questions_5/test_structure_workflow.py`, unittest style. At least:
- `q5_outliers.csv` has 12,000 rows in League order, and `is_outlier` matches `dbscan_cluster == -1`;
- the cross-check posteriors load through `decisions.load_posteriors`;
- the summary JSON has every key in 5.3;
- no file of yours reads the Players, Weekly or Outcomes data.

### 5.7 Acceptance checks: run all of them before replying

1. `python -m unittest discover -s questions_5 -p "test_*.py"` passes, ours and yours.
2. `python questions_5/provisional_posteriors.py`, then `git diff --exit-code questions_5/output/q5_posteriors_provisional.csv`. The shared posteriors must be byte-identical.
3. `git diff --stat origin/q5-decisions -- <every file listed in 5.1 as ours>` is empty.
4. Every number in `report_page1_structure.md` appears in its `## Numbers used` table, and the file and key named there hold that value.
5. No block is over its word cap (5.4). Report the counts.

### 5.8 Your reply: `questions_5/RESPONSE_2_TO_D.md`

```markdown
# Response 2 to D
## 3a layout: agree / counter-proposal (+ reason)
## 3b pro sentence: agree / wording you prefer
## Delivered (path, one line each)
## Acceptance checks (1–5: pass/fail, word counts)
## Requests for shared-module changes (or "none")
## Anything on page 2's one-page text that clashes with page 1 (or "none")
```

### 5.9 Prompt for your coding agent

Paste this as is:

```text
You are workstream C's coding agent on the PODS II capstone repo (github.com/rafadua33/pods-ii-capstone), Question 5, page 1 (structure). Workstream D owns the shared model and page 2 (decisions). In this round you rebuild page 1 on D's shared model and deliver everything D needs, so that the next round is only a sign-off.

Read first, in this order:
1. questions_5/REPLY_TO_REVIEW.md, sections 2, 3 and 5. Section 5 is the spec; it overrides older notes.
2. questions_5/REPLY_TO_C.md, sections 0 and 5: why the model changed, and the page-1 to-do list.
3. questions_5/report_page2_decisions.md: page 2's one-page text. Page 1 must not repeat it.
4. The docstrings of questions_5/league_axes.py and questions_5/provisional_posteriors.py.

Setup:
- git fetch origin && git switch -c q5-structure origin/q5-decisions
- Copy C's existing work (league_features.py, structure_*.py, test_structure_workflow.py, outputs, figures, md notes) into questions_5/, keeping the names.
- Use the repo's requirements.txt and seed 112. Read only data/PTB_VI_League.csv.

Hard rules:
- Never edit D's files (spec 5.1). If a shared module needs a change, write it up in the reply instead.
- The shared axes are league_axes.axes_matrix(league_axes.build_axes(data)). The sprint-spread axis is now called "inconsistency".
- Never overwrite questions_5/output/q5_posteriors_provisional.csv.
- Every number in the page-1 text comes from an output file and is listed in its "Numbers used" table.
- Fail loudly: raise on missing files, wrong row order or rows that do not sum to 1. Never silently skip.

Tasks, in order:
1. Point the structure pipeline at the shared Z, and the type labels at the shared posteriors.
   Recompute on the shared Z:
   - PCA and t-SNE, with neighbour purity;
   - k-means against the shared labels;
   - the DBSCAN eps grid and the outliers;
   - overlap and confidence;
   - the smoothing check. For each setting, build axes = build_axes(data, m_enc=..., m_lobby=...) and Z = axes_matrix(axes), then P, profiles = provisional_posteriors.fit_types(Z, data, axes, 7).
     - The settings: the default (None, None), doubled (m_enc=62, m_lobby=12) and token (m_enc=2, m_lobby=0.3).
     - Compare each variant's argmax labels with the default single fit, which is the fair baseline, and also with the shared bagged labels.
     - If fit_types raises because a type is missing, report that as a finding.
2. Fit the cross-check model. Write q5_crosscheck_posteriors.csv and q5_crosscheck_summary.json exactly as in spec 5.3, using decisions.py for actions and costs.
3. Write q5_outliers.csv and the "dbscan" and "crosscheck" keys of q5_structure.json (spec 5.2, 5.3).
4. Make the single page-1 figure (spec 5.5).
5. Write questions_5/report_page1_structure.md (spec 5.4): four blocks within their word caps, the agreed pro sentence from section 3b (or C's counter-wording), course citations, and the "Numbers used" table.
6. Update the tests (spec 5.6).
7. Run every acceptance check (spec 5.7) and fix until all pass.
8. Write questions_5/RESPONSE_2_TO_D.md from the template in spec 5.8. Commit and push q5-structure.

Finish by reporting:
- the branch and commit hash;
- the result of each acceptance check;
- the word count of each block;
- anything you could not do, and why.
```
