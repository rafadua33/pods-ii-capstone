# Q5: aligning page 1 (structure, C) with page 2 (decisions, D)

From: workstream D. To: workstream C and C's coding agent. Date: 2026-12-09.

> **Superseded in part (2026-12-10).** The shared model changed after this note:
> - the rate axes are now logged, not square-rooted;
> - the number of components comes from a stated stability rule, not BIC alone.
>
> The model description in P1, the counts in P1 and section 5, and the tables in section 2 describe the earlier version. `REPLY_TO_C.md` has the current model and numbers. The proposals P1–P9 themselves still stand.

This is a proposal with evidence, not an order. C owns page 1, so C makes the final call on everything below. If you (C, or C's agent) disagree with a point, say which one and why. Don't quietly skip it: the two pages have to tell one story.

**For the agent:**
- Read the whole file before changing anything.
- Section 4 is the task list and section 5 is how to check it's done.
- Every number here was computed on 2026-12-09 from `data/PTB_VI_League.csv`. Section 7 says which code produced it.

---

## 0. Summary

- **The problem.** Page 1 (C's model) and page 2 (D's model) currently report different type shares:
  - pros 16% vs 10%;
  - cheaters 9.7% vs 6.7%.
  
  A grader reading both pages will see two answers to one question.
- **The proposal:**
  - **One model for both pages:** D's seven-axis bagged mixture.
  - **C's page keeps its analyses**, re-run on that shared model: the failed raw PCA, the traps, the k-means and DBSCAN comparison, PCA vs t-SNE, stability. These are better than anything on page 2, and page 2 will not repeat them.
- **Why lean toward D's model.** Three of C's modelling choices work against gifted riders or rest on weak evidence:
  - practice as an axis, which is the main driver;
  - a straight-line speed fit that inflates the best riders' speed excess;
  - reports as an axis: allegations that carry little pro-vs-cheater information.
  
  The evidence is in section 2. When those three choices are changed in C's own pipeline, it moves toward D's answer:
  - agreement on labels rises from 90.6% to 93.2%;
  - the win rate of its pros rises from 0.318 to 0.341 (D's pros: 0.350).
- **Page 1 owns, from now on:**
  - the model description;
  - outliers (C's DBSCAN replaces D's "bottom 1% density" rule);
  - overlap and low confidence.
- **Page 2 owns:** the examples table, the labels and the actions.

## 1. What page 1 should keep from C's work (do not lose these)

1. **The approach that failed first.** Raw PCA on 40 measures gives PC1 = volume (44%), and raw k-means agrees with the types at only ARI 0.09. It's the clearest "why axes" argument we have, and it doesn't depend on the model choice, so the numbers stand as they are.
2. **Three traps, each tested with a number:**
   - bakery visits are flat across types;
   - reports have AUC 0.61 for pro vs cheater but 0.99 for griefer vs normie;
   - latency: disconnect share 0.037 → 0.364 across deciles, which is why we use voluntary exits.
   
   Keep all three. Recompute the type-dependent numbers with the shared posteriors.
3. **Method comparison:**
   - k-means cannot isolate cheaters;
   - DBSCAN finds no density gap between skilled normies and pros. That is the evidence for "pros are a shoulder, not an island", and it answers the spec's "four descriptions needn't yield four clusters".
4. **DBSCAN outliers with a data-chosen eps** (knee of the k-distance curve). This is better than D's fixed 1% rule. D will delete that rule and cite page 1.
5. **PCA vs t-SNE with neighbour purity.** It shows that the cheater signal sits on PC3 and is hidden in a 2-D PCA. Keep it as the main figure.
6. **Stability framework:** bootstrap refits, a k × seed grid, feature-setting variants, per-player agreement, and "the pro count is the least stable result".
7. **Engineering:**
   - every number goes through `record()` into JSON with a note;
   - the unit tests, including `test_league_only`;
   - the decision log;
   - the smoothing-artefact finding (with token smoothing, zero-report players split off).

## 2. Proposed decisions, with evidence

### P1. One model and one posterior file for both pages

- **Shared model:**
  - code: `questions_5/league_axes.py` (axes) and `questions_5/provisional_posteriors.py` (mixture, mapping, bagging);
  - output: `questions_5/output/q5_posteriors_provisional.csv`, with columns `player_id, p_normie, p_pro, p_cheater, p_griefer` in League row order.
  - Run it with `python questions_5/provisional_posteriors.py`.
- **What it is:**
  - Seven axes: technique, speed_residual, contact, blocked, voluntary_exit, commendation, consistency (since renamed `inconsistency`).
  - Full-covariance GMM. BIC over k = 4–11 picks **k = 8**, and all four types appear without overriding BIC.
  - Probabilities are averaged over 20 bootstrap refits (16 kept; a refit is dropped if it loses a type).
  - Mapping rules on each component's median profile, in this order:
    - **griefer:** voluntary exits ≥ 3× typical and contact or blocking ≥ 3× typical;
    - **cheater:** speed residual ≥ 2 SD;
    - **pro:** technique ≥ the 90th percentile of all players (1.21);
    - **normie:** otherwise.
- **Current counts:**
  - most likely type: normie 9,670, pro 1,191, cheater 669, griefer 470;
  - expected (sum of probabilities): 9,477 / 1,215 / 802 / 506.
- **Why one file.**
  - Page 2's actions, examples and figures are all computed from this file.
  - If page 1 shows a different model, every count disagrees between the pages.
- **Why bagged rather than one fit.** C's decision log (D11, note 2) already says single-fit mixture posteriors are overconfident far from the boundary. Averaging refits lets each player's probability carry doubt about the fit itself.

### P2. Pro = exceptional technique; practice is a check, not an axis

- **Spec.** It defines pros as "exceptionally skilled, entirely legitimate riders" and doesn't mention practice. The introduction also has the head of Racing claiming she can pick the best riders "just by looking at their hours of practice", and asks us to settle it. A model that uses practice to define pros has assumed her answer.
- **Evidence from C's own pipeline** (C's `league_features.build_axes`, C's mapping rule and k rule, seed 42, refitted once per variant):

| Variant of C's pipeline | pros | cheaters | griefers | agreement with shared labels | agreement with shared actions | win rate of its pros | D's low-practice pros called cheater |
|---|---:|---:|---:|---:|---:|---:|---:|
| as delivered (9 axes, straight line) | 1,886 | 913 | 468 | 90.6% | 89.8% | 0.318 | 15 of 24 |
| without practice | 1,817 | 889 | 464 | 91.6% | 91.1% | 0.329 | 0 of 24 |
| without reports | 1,892 | 879 | 454 | 91.0% | 89.9% | 0.316 | 13 of 24 |
| without practice and reports | 2,091 | 849 | 455 | 90.4% | 89.6% | 0.313 | 0 of 24 |
| without both, robust quadratic speed | 1,515 | 891 | 456 | 93.2% | 92.9% | 0.341 | 0 of 24 |

- The first row reproduces C's delivered counts exactly, so the refits are comparable.
- For reference, the shared model has 1,191 pros, and their win rate is 0.350.
- Win rate is not a clustering axis in either model, so it is a fair outside check.
- *"Low-practice pros"* means the shared model's pros whose practice share is in the bottom quartile of all players (n = 24).
- With practice as an axis, C's model calls 15 of these 24 riders cheaters. Without it, it calls none of them cheaters.
- **Are those riders really pros?** Across all 30 riders that D calls pro and C calls cheater, the measures neither model was built on say yes:

| Group | n | win rate | repeat invites per encounter | practice share |
|---|---:|---:|---:|---:|
| pro in both models | 1,133 | 0.352 | 0.133 | 0.187 |
| D pro, C cheater | 30 | 0.335 | 0.135 | 0.052 |
| C pro, D normie | 724 | 0.262 | 0.123 | 0.156 |
| normie in both models | 8,667 | 0.096 | 0.088 | 0.073 |

- Notes on these checks:
  - Repeat invites are held out in D's model but are part of C's sociality axis, so for C's model only the win rate is an outside check.
  - Under the cost table, C's actions warn 19 of the 30 (18 points each if they are pros); D retains 29 of them.
- **Practice still earns a place on page 1, as a check.**
  - The shared model never sees practice, yet its pro component has a median practice share of 0.18. Every other component is between 0.059 and 0.088.
  - The cheater component sits at 0.075, inside the normie range.
  - That supports "earned skill" against "unexplained speed", without letting practice decide who is a pro.
- **But practice adds little once technique is known.**
  - Rank correlation with technique: 0.52.
  - After technique is removed, practice separates pros from normies at AUC 0.53 and pros from cheaters at AUC 0.58 (0.5 is a coin flip).
  - These are page 2's numbers (`questions_5/output/q5_decisions.json`).

### P3. Reports out of the clustering; keep them as a trap and a check

- **C's own evidence:**
  - reports separate pros from cheaters at AUC 0.61;
  - dropping the reports axis changes 2.5% of types;
  - griefers are found without them (454 vs 468 in the table above).
- **Reasoning.** Reports are allegations, and pros attract almost as many as cheaters. A clustering axis built on allegations lets complaints help define who is a cheater or a griefer.
- **Side benefit.** Without a reports axis, the zero-report smoothing artefact (C's D3) stops mattering for the model. The finding can still be told as a reason to smooth rates.
- **Where reports stay:**
  - as trap 2 on page 1;
  - as a check on page 2, where example 10 is a gifted pro with many complaints.

### P4. Speed fit: robust quadratic, not a straight line

C's straight line leaves a bend. These are median residuals by technique decile, in the same units (z of sprint speed), with the fast-for-skill tail removed:

| Technique decile | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| straight line (C) | −0.00 | −0.09 | −0.16 | −0.19 | −0.20 | −0.18 | −0.21 | −0.17 | −0.05 | **+0.18** |
| robust quadratic (D) | −0.01 | +0.04 | +0.01 | −0.01 | −0.02 | −0.02 | −0.07 | −0.06 | −0.02 | **+0.05** |

- With the straight line, the top technique decile gets +0.18 of unearned speed excess, and the middle deciles get about −0.2.
  - The +0.18 is about 0.4 of a residual SD (the robust fit's residual SD is 0.475).
  - So the best legitimate riders start closer to the cheater threshold only because of the line's shape.
  - Fast-for-skill riders of middle technique start further from it.
- The quadratic cuts the bend to at most 0.07 either way.
- The robust refit (`league_axes.robust_curve`) also leaves out points more than 2.5 SD away. This stops cheaters from pulling the curve toward themselves, which ordinary least squares on all players allows.
- **A known minor difference, not a request.** D's speed is the mean of z(−median sprint) and z(−best sprint); C's uses the median only. Neither result above depends on it. If C feels strongly about median-only, raise it and D will test it.

### P5. Win rate and repeat invites stay out of the model

- These two measures are what let us check types against evidence the model never saw (the table in P2).
- C's sociality axis uses invites. The shared model uses commendations only, so invites stay available as a check.

### P6. Outliers: C's DBSCAN, on the shared axes, owned by page 1

- **Method.** Run C's `step5_compare` DBSCAN on the shared z-scored axes:
  - `min_samples = 2 × 7 = 14`;
  - eps from the knee, as C does now.
- **Output.** Write `player_id, outlier_flag` to `questions_5/output/q5_outliers.csv`.
- **Page 2 changes.** D will delete its "120 players in the bottom 1% of density" paragraph and refer to page 1.
- **For comparison.** C's current 217 noise points, labelled with the shared model's types: griefer 118, cheater 42, normie 46, pro 11.

### P7. "Unassigned" becomes "low confidence"

- The question asks for a label for every player, and page 2 gives every player a label and an action. So page 1 should not call anyone "unassigned".
- **Suggested wording:** "low confidence (no type above 0.6)".
- **Counts from the shared posteriors:** 8,963 at ≥ 0.9, 2,339 at 0.6–0.9, 698 below 0.6.

### P8. One examples table, on page 2

- The spec asks for clear and ambiguous examples once. Page 2's table has 12 numbered players, and the numbers are drawn into both page-2 figures.
- **Proposal:**
  - Page 1 drops its own examples table from the report and may point to page 2's player numbers.
  - `structure_examples.py` can stay for the video.
  - If C wants a structure-specific case on page 1 (for example, a DBSCAN outlier that isn't a griefer), tell D, and D will add it as a row in the shared table so the numbering stays consistent.

### P9. Housekeeping

- **Folder.** The repo uses `questions_5/`; C's code lives in `question_5/`. Move C's files into `questions_5/`:
  - figures keep the `q5_structure_*` prefix in `questions_5/figures/`;
  - results go to `questions_5/output/`. D's files there are `q5_decisions.json`, `q5_actions.csv`, `q5_report_tables.md`, `q5_posteriors_provisional.csv` and `q5_structure_provisional.json`, so use names that don't clash, for example the current `q5_structure.json`.
- **Seed.** The repo uses `SEED = 112` (Q1/Q2 and all of D's code); C uses 42. Proposal: use 112 everywhere, so the report can say "one seed".
- **Data path.** `ROOT = Path(__file__).resolve().parents[1]` already resolves to the repo root once the files are in `questions_5/`.
- **Requirements.** The shared code needs only numpy, scikit-learn and matplotlib, which are already in `requirements.txt`.

## 3. Optional alternative, if C prefers to keep a separate model

C may want to keep its 9-axis model as its own work. That's fine, as long as page 1's counts still come from the shared file. In that case:

1. Apply P2–P5 to C's pipeline:
   - drop the practice and reports axes;
   - fit speed with `league_axes.robust_curve` on C's speed;
   - drop invites from sociality.
2. Present C's model on page 1 as an **independent cross-check** ("an independently built mixture agrees on 93% of labels"), not as the source of the counts.

The default is section 4, because one model tells a simpler story in two pages.

## 4. Task list for C's agent (default route)

Work on a branch from `q5-decisions`, which holds D's shared code. D will say when it is pushed to the team repo; until then this route can't start. Do not modify these D files:
- `questions_5/league_axes.py`
- `questions_5/provisional_posteriors.py`
- `questions_5/decisions.py`
- `questions_5/decisions_analysis.py`

If a change to them seems needed, write it down and ask D.

1. **Move C's code** into `questions_5/` and set `SEED = 112`. Write results to `questions_5/output/` (P9).
2. **Replace the axes and model source** in `structure_workflow.py`:
   - Axes: `Z = league_axes.axes_matrix(league_axes.build_axes(data))`, with `data` from `league_axes.load_league()`.
   - Posteriors: read `questions_5/output/q5_posteriors_provisional.csv`, checking that the row order matches the League file. If the file is missing, fail with a message saying to run `provisional_posteriors.py`. Do not refit a single GMM for the reported probabilities.
   - Retire `league_features.py` once nothing imports it. Keep C's descriptors (bakery per hour, disconnect share, win rate, report rate) as a small helper, since those are checks, not axes.
3. **Keep step 2 (failed raw PCA) unchanged.**
4. **BIC and the k story:**
   - Report D's BIC scan (`select_k`; k = 8 at the minimum).
   - Replace "smallest k with every type" with a description of the shared rule.
   - Keep C's shoulder insight. The shared model already shows it, in `stability` in `questions_5/output/q5_decisions.json`:
     - at k = 7, 8 of 20 refits find no pro component;
     - at k = 8, one refit found a broad group of 1,971 "good riders" just under the pro cutoff (technique 1.14 vs 1.21).
     
     Quote those numbers. If you also want the smallest k at which a pro component appears on the full data, use `provisional_posteriors.fit_types`; it raises `RuntimeError` naming the missing type.
   - Keep C's DBSCAN grid showing no pro/normie gap, recomputed on the shared axes.
5. **Traps (step3b):** recompute with the shared posteriors. Add the practice check from P2: median practice share by type, and the AUC of practice share for pro vs normie and pro vs cheater.
6. **Comparison and outliers (step5):**
   - k-means vs the shared types.
   - DBSCAN on the shared Z with `min_samples = 14` and the knee eps. Write `q5_outliers.csv` (P6).
7. **Projections (step6):** PCA and t-SNE on the shared Z, coloured by the shared types; recompute neighbour purity.
8. **Stability (step7).** Don't compute a second, different set of stability numbers for the same model. Page 2's script already writes these to `stability` in `questions_5/output/q5_decisions.json`:
   - refits kept: 16 of 20;
   - label-count range over refits (pros 1,008–1,621);
   - the lowest per-type F1 against refits;
   - mapping margins;
   - k = 7 and 9 alternatives;
   - the practice-as-an-axis comparison.
   
   Quote those numbers on page 1. Add only what page 2 does not have:
   - **A k × seed grid.** Use `provisional_posteriors.fit_types` with `seed=`. `fit_rows=` gives bootstrap resamples. Each fit uses `N_INIT = 10` restarts, so keep the grid small and record its size.
   - **Per-player agreement**, if C wants it.
   - **C's current 9-axis model as a cross-check:** its label agreement with the shared model (90.6% today).
   - **Smoothing strength.** A variant needs a parameter that `league_axes.build_axes` does not have yet. Ask D to add it rather than editing the file.
9. **Overlap and low confidence (step8):** recompute the bands and overlap pairs from the shared posteriors, and use the P7 wording. Stop writing a posteriors file; page 1 no longer produces one.
10. **Tests:**
    - Update them to the shared axes.
    - Extend `test_league_only` to the shared modules.
    - Add a test that no clustering axis is built from any of: `practice_minutes`, `reports_received`, `repeat_invites`, `wins`, `latency_ms`, `bakery_visits`.
11. **Docs:** update `DECISIONS.md`, `REPORT_DRAFT_structure.md`, `WALKTHROUGH.md`, `VIDEO_SCRIPT.md` and the README. Every quoted number must come from the regenerated JSON. Record which of P1–P9 C accepted or rejected, and why.

## 5. Done when

- [ ] Page 1's type counts and shares equal page 2's, read from the same file: most likely 9,670 / 1,191 / 669 / 470, unless D reruns and announces new numbers.
- [ ] No clustering axis uses practice, reports, repeat invites, wins, latency or bakery (test passes).
- [ ] `questions_5/output/q5_outliers.csv` exists, and page 1 states its outlier count and method.
- [ ] The words "unassigned" and "left unassigned" no longer appear in page 1's draft.
- [ ] Page 1 has no examples table of its own, or every example it names is a row of page 2's table.
- [ ] All Q5 code runs from the repo root with seed 112, and all unit tests pass.
- [ ] Every number in `REPORT_DRAFT_structure.md` and `DECISIONS.md` appears in the regenerated JSON.

## 6. Not to do

- **Don't put practice back into the pro definition** to make the pro share "look right". The pro count is the least stable result in both models, and page 1 should say so (C's bootstrap range 10.8–21.5% was the right instinct).
- **Don't hard-code page-2 numbers into page-1 code.** Read them from the shared file.
- **Don't change the cost table, labels or actions.** Those are page 2's.
- **Don't drop the failed-approach or traps material to save space.** If page 1 is over length, cut the method-comparison numbers first and tell the editor.

## 7. Where these numbers come from

D's scratch scripts produced the tables in section 2. They read C's `league_features.py` and `question_5/results/q5_posteriors.csv` and D's `questions_5/output/q5_posteriors_provisional.csv`, and write nothing into C's folder. Ask D for them if you want to rerun them; they will move into the repo if the team keeps these comparisons in the report.
