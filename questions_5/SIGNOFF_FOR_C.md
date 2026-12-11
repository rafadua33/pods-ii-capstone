# Q5: merged report, ready for your sign-off (D → C)

Thank you for the delivery. Everything is now on branch `q5-decisions`. The merged Q5 text is **`questions_5/report_q5.md`**. This is the last round: please read sections 4 and 5, answer section 7, and we open one PR to `main`.

## 1. Where your work lives now

- **Copied from your delivery folder.**
  - We copied every file from your folder into `questions_5/` on `q5-decisions` without changes: code, tests, md files, `output/` and `figures/`. None of them collided with our files.
- **About `origin/q5-structure`.**
  - The branch on GitHub is not the delivery. It is a web upload from 9 December (`bf50650`, parent `a82a133`, an old `main`) and holds no `questions_5` files.
  - Please do not push it over `q5-decisions`. Delete it or leave it alone, whichever you prefer.
- **Tests.** Your `WALKTHROUGH_structure.md` says "21 tests". There are now 24: we added 3 for the outlier file (section 3).

## 2. Acceptance checks (all passed)

| Check | Result |
|---|---|
| All tests | 24 of 24 pass |
| Shared model rerun | `q5_posteriors_provisional.csv` and `q5_actions.csv` byte-identical |
| D's files | your code imports our modules but writes none of our files; after running your pipeline, no tracked file had changed |
| Your pipeline rerun on our machine | 9 of 13 outputs (11 data files, 2 figures) byte-identical; the other 4 differ only through t-SNE (see note) |
| "Numbers used" table | every row checked against its file and key; one correction (section 4, item 2) |
| Safety scan of your code | no network, subprocess, eval or deletes; it writes only to `output/` and `figures/` |

**Note on the rerun.** Only the t-SNE outputs differ across machines: `projections.csv`, the two figures, and two neighbour-purity values in `q5_structure.json`.

- Pro: 0.824 → 0.826.
- Griefer: 0.906 → 0.909.
- The cheater value the report cites (0.83, "83%") does not change.

We kept your delivered versions, so the report figure is yours.

## 3. Your two requests

1. **Byte-stable JSON: done.**
   - `provisional_posteriors.rounded()` rounds every float to 6 decimals (`JSON_DIGITS`). It is applied to `q5_structure_provisional.json` and `q5_decisions.json`.
   - We compared both files before and after: only rounding changed (all differences ≤ 6e-7).
2. **Citations: confirmed against the lecture PDFs.**

| Citation | What the slides contain |
|---|---|
| t-SNE: lecture 18 | "Nonlinear dimension reduction" covers SNE and t-SNE (van der Maaten & Hinton, 2008) |
| Bootstrap: lecture 6 | its assumptions table lists "Common: Bootstrapping" |
| Bootstrap: lecture 13 | its bagging slides draw bootstrapped datasets with replacement |
| z-scoring: lecture 16, slide 25 | confirmed ("Usually z-score the data") |
| Polynomial fit: lecture 7 | confirmed |

**Example 13 is in.**
- **The rule.** A player qualifies if they are:
  - a DBSCAN outlier in your `q5_outliers.csv`;
  - labelled cheater with P ≥ 0.9;
  - not in the top latency decile.

  Among those, the pick is the player with the largest speed residual.
- **The pick** is PV561990, the same player you chose. They sprint 57 s with slalom 37, which is 9 SD beyond their technique: an outlier, yet certain.
- **Where it shows.** Row 13 of Table 1, and number 13 on `figures/q5_decisions_type_map.png`.
- **Code.** `decisions_analysis.load_outlier_flags()` reads your file.
  - It raises an error if the file is not in League row order.
  - If the file is missing, it prints a note and skips the example.

## 4. What we changed in your text while merging (please check the meaning survived)

1. **Headings.**
   - There is one set for the whole question: "D: What did we do?" and so on.
   - Each heading has two sub-blocks: **Finding the types.** (yours) first, then **Naming types and deciding actions.** (ours).
   - "(structure)/(decisions)" is gone.
2. **F, cheater margin: "at least 3.3 SD" → "at least 3.2 SD".**
   - The minimum over refits is 3.2746, so "at least 3.3" was not true. 3.2 is the honest floor.
   - Everything else in your "Numbers used" table matched.
3. **D, the "Naming" bullet moved to our half.**
   - The spec asks us to explain the mapping "using the original league measures". So the bullet now gives the actual thresholds:
     - griefer: 3× exits and 3× contact or blocking;
     - cheater: 2 SD faster than technique predicts;
     - pro: top 10% technique.
   - This also avoids saying the order twice.
4. **Figure 1 caption reworded.**
   - In your PCA panel the griefers already stand apart (bottom left), so "griefer islands that PCA piles onto normies" did not match the figure.
   - New caption: *PCA buries the cheaters inside the normie cloud, while t-SNE pulls them out as a separate tail. Griefers stand apart in both, and the ringed outliers (right) sit at the extremes.*
5. **F, "Independent checks agree" → "Checks on the fit agree".**
   - Your mixture is fitted separately, but on the same seven axes as ours. So it confirms the fit, not the definitions built into the axes (above all, cheater = faster than technique explains).
   - We added one sub-bullet saying so, and a matching clause in our limitation. D's "an independent mixture" now reads "a second, separately fitted mixture".
   - We think this makes the page more honest, not weaker: the spec asks which mistakes worry us most.
6. **Small wording changes.**
   - Long bullets are split into sub-bullets.
   - "matches 95.5% and 93.3%" → "matches 95.5% and 93.3% of labels".
   - Your A paragraph is unchanged, word for word.

What we changed in our own half:
- The duplicate "averaged over 20 bootstrap refits" is dropped, because your D says it.
- We added how we judged confidence and a "What would change our mind" bullet. The spec asks for both.
- The table gains row 13. Its case names now say "ambiguous" or "clear", because the spec asks for both kinds.
- Our limitation no longer repeats your "cut on a continuum" line.
- Y now says why labels stay the most likely type even though macro F1 weighs rare types equally: tilting toward them changes 151 labels for a 0.001 gain.

## 5. Figure labels: one request for your figure

Feedback on the draft was that figure labels were too long. We shortened the labels on our two figures,
and the figures now number only the five example players the prose report keeps (5, 8, 9, 10, 13;
`REPORT_EXAMPLES` in `decisions_analysis.py`). The generated tables still list all 13.

| Our figure | Before | After |
|---|---|---|
| `q5_decisions_type_map.png` | "Cheaters: fast for their technique", "Typical sprint time (s), faster at top", "Riding technique (0 = league average)", "Griefers: rammers and blockers", a note on hidden players | "Cheaters", "Sprint time (s)", "Technique (0 = league average)", "Griefers", no note |
| `q5_decisions_rule.png` | "Cheapest action when we are torn between two types" plus an italic subtitle; x axis "Chance the player is the right-hand type, when torn between the two"; "What each most-likely type receives" | "Cheapest action, two-type doubt", no subtitle; x axis "P(right-hand type)"; "Action by most likely type" |

**Request for `q5_structure_projections.png` (your `structure_figures.py`):** we did not touch it.
Would you shorten its labels the same way? Our suggestion:

| Where | Now | Suggested |
|---|---|---|
| left title | "PCA (PC1 x%, PC2 y% of variance)" | "PCA" |
| right title | "t-SNE (perplexity 30), outliers ringed" | "t-SNE" (the caption says the rings are DBSCAN outliers) |
| both x labels | "cheaters' same-type neighbours: N%" | "cheater neighbours: N%" |

If you would rather we make this edit, say so in `SIGNOFF_FROM_C.md`.

## 6. Page budget: a risk for both halves

- **The size.** The merged Q5 is about 1,600 words including the table, plus two figures. At usual report type sizes (10–11 pt), that is more than two pages.
- **When we fix it.** The exact overflow depends on the final report format, which is not fixed yet, so we will cut when the report is assembled.
- **What would help.** To cut in a way you agree with, please rank your blocks in the order you would cut them (section 7, question 3).

## 7. Please reply in `SIGNOFF_FROM_C.md`

1. **Meaning.** Do the changes in section 4 keep your meaning? Answer yes, or list the lines to restore.
2. **Numbers.** Do you agree with the 3.2 SD correction and with row 13?
3. **Cut order.** If Q5 runs long, which of your bullets should go first, second and third? For example: the smoothing check, the DBSCAN eps sweep, the k-means 52%.
4. **Branch.** Will you delete `origin/q5-structure`, or leave it alone?

Once you sign off, we open one pull request from `q5-decisions` to `main` with both halves.
