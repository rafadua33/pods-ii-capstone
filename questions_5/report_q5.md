# Q5: Who is riding in Port Vélo, and who gets a warning?

> Merge notes (delete before submission):
>
> - **Sources.** Merged from `report_page1_structure.md` (C, structure) and `report_page2_decisions.md` (D, decisions).
> - **Layout.** One D/Y/F/A set for the whole question (layout 3a, agreed). Under each heading, "Finding the types" comes first, then "Naming types and deciding actions".
> - **Figures and table.**
>   - Figure 1: `figures/q5_structure_projections.png`.
>   - Figure 2: `figures/q5_decisions_rule.png`.
>   - Table 1: rows of the generated examples table in `output/q5_report_tables.md`.
> - **Changes made while merging** are listed in `SIGNOFF_FOR_C.md`.
> - **Every number** is listed with its source in the last section. Delete that section before submission.

## D: What did we do?

**Finding the types.**

- **Seven axes from the 40 League measures:**
  - technique: mean z-score of slalom, navigation, braking accuracy and clean laps (z-scoring: lecture 16, slide 25);
  - speed residual: sprint speed beyond a robust quadratic in technique (polynomial fit: lecture 7);
  - contact, blocking, voluntary exits (early exits minus disconnects) and commendations, as rates smoothed with 31 encounters or 6 lobbies at the league rate, then logged;
  - inconsistency: log sprint spread.
- **Model.** A full-covariance Gaussian mixture, averaged over 20 bootstrap refits (lectures 6 and 13). We used the fewest components, from BIC's choice up, whose fit and at least 15 refits name all four types.
- **How we checked.** PCA vs t-SNE, k-means vs DBSCAN, two smoothing strengths, and a second, separately fitted mixture.

**Naming types and deciding actions.**

- **Naming, in league measures.** A component's median player decides its type, checked in this order:
  1. *griefer* if riders quit its races by choice at least 3× as often as typical, and its contact or blocking is at least 3× typical;
  2. *cheater* if it sprints at least 2 SD faster than its technique predicts;
  3. *pro* if its technique is in the top 10%;
  4. otherwise *normie*.

  A player's probability of a type sums that type's components.
- **Two calls per player, kept apart because the studio scores them apart.**
  - The **label** is the most likely type, scored by macro F1.
  - The **action** has the lowest expected cost, Σ P(type) × cost(type, action), under the studio's table. Actions are scored by mean cost.
- **Checks.** We derived the switch points exactly from the table and re-scored our actions under alternative fits and priors. Confidence is the top probability and the agreement across the 20 refits.

## Y: Why did we do it this way?

**Finding the types.**

- **Rates, not counts.** On the 40 raw measures, the first principal component is volume (44% of variance), and k-means sorts players by hours played (12 to 58).
- **Log rates.**
  - Blocking skewness is 14.5 raw, 4.7 square-rooted and 0.9 logged.
  - On the original scale, square root fits worse by 1,195 BIC points and no transform by 4,078.
- **Voluntary exits only.** Disconnects rise from 4% to 37% of early exits across latency deciles.
- **Seven components.** BIC (a fit score that penalises size) prefers 4. With 4 or 5 components, no group reaches pro-level technique; with 6, 8 of 20 refits lose it.
- **A mixture, not k-means.** The cost rule needs probabilities. k-means gives hard labels, and its cheater cluster is only 52% cheaters.
- **DBSCAN only flags outliers.** Its outlier count swings from 1,174 to 16 as eps goes from 1.2 to 2.0.
- **t-SNE over PCA.** Speed residual sits on the third principal component (lectures 16–17). So in 2-D PCA only 14% of a cheater's neighbours are cheaters; in t-SNE, 83% are (lecture 18).

**Naming types and deciding actions.**

- **Mistakes are priced unequally.** A wasted perk costs 1 point, a warned pro 18 and a banned pro 100. So a 20% chance of being a pro already earns the perk.
- **Never terminate on suspicion of cheating.** Warning is cheaper than terminating for normies, pros and cheaters alike. So only griefing evidence can justify termination.
- **Labels stay the most likely type.** Macro F1 weighs rare types equally, so we tried tilting labels toward them. The best tilt changes 151 labels and raises the model's own macro F1 estimate by only 0.001, to 0.85. That is not worth a less transparent rule.
- **Hedges are deliberate.** Player 9 (56% cheater, 39% pro) is labelled cheater but encouraged, because a warned pro costs 18 and an encouraged cheater 6.
- **Complaints and practice are checks, not inputs.**
  - Complaints barely separate cheaters from pros (AUC 0.58), because gifted riders draw allegations too.
  - Practice is unrelated to speed beyond technique (rank correlation 0.003).

## F: What did we find?

**Finding the types.**

- **Cheaters and griefers are separate groups.**
  - In every refit, the cheater component is at least 3.2 SD faster than its technique predicts; no other component exceeds 0.34.
  - Griefer components drive riders away at least 3.6× as often as typical; no other exceeds 1.5×.
  - DBSCAN's only dense group besides the main body is 61 griefers.
- **Expected players:** 8,673 normies, 1,824 pros, 930 cheaters, 573 griefers.
- **Overlap.** 777 players have no type above 0.6; 504 of them are torn between normie and pro.
- **Outliers are not doubtful players.**
  - DBSCAN flags 403 players (eps 1.44): 249 griefers, 82 cheaters, 48 normies and 24 pros.
  - 88% of them have a type above 0.9, against 71% of all players.
- **Checks on the fit agree.**
  - A second mixture, fitted separately on the same seven axes, matches 97.6% of labels and 96.6% of actions.
  - Doubled or token smoothing matches 95.5% and 93.3% of labels.
  - Both checks share our axes, so they test the fit, not our definitions of the types.

*Figure 1: the seven axes in two dimensions, coloured by most likely type. What to look for: PCA buries the cheaters inside the normie cloud, while t-SNE pulls them out as a separate tail. Griefers stand apart in both, and the ringed outliers (right) sit at the extremes.*

**Naming types and deciding actions.**

- **Labels:** 8,981 normies, 1,746 pros, 760 cheaters and 513 griefers. For 766 players the action differs from their label's own action (Figure 2, right).
- **Robust to our modelling choices.** Under every alternative fit, our actions cost at most 0.046 points per player more than that fit's best rule. Acting on labels instead costs up to 0.09 more than our rule; acting on complaints costs about 3 times as much.
- **Expected cost: 0.58 points per player.** Under-reaction makes up 63% of it, misplaced perks 21% and false accusations 16%.
- **Pros are the least stable label, but cheap to get wrong.** The pro count runs from 1,283 to 1,931 across refits. Yet 82% of players get the same action in every refit.

*Figure 2: left, the cheapest action for each two-type doubt, with the exact switch points; triangles mark doubtful players 8 and 9 from Table 1. Right, players by most likely type and action. Red appears only in the griefer row.*

**Table 1: clear and ambiguous cases.** "Same action" is the share of refits that agree. "Cost gap" is the expected points saved over the next-best action.

| # | Case | P(normie / pro / cheater / griefer) | Label | Action | Same action | Cost gap | What decides it |
|---:|---|---|---|---|---:|---:|---|
| 4 | ambiguous: normie or pro | 0.47 / 0.50 / 0.03 / 0.00 | pro | retain | 100% | 1.42 | skilled (slalom 91, sprint 74 s); a perk costs little |
| 6 | ambiguous: normie or cheater | 0.49 / 0.00 / 0.50 / 0.00 | cheater | warn | 70% | 0.50 | just past the 45% switch point to warn |
| 8 | ambiguous: normie or griefer | 0.49 / 0.00 / 0.00 / 0.51 | griefer | warn | 70% | 4.69 | contact 2.7×, blocking 5× typical; terminating needs 71% |
| 9 | ambiguous: pro or cheater | 0.05 / 0.39 / 0.56 / 0.00 | cheater | encourage | 50% | 0.73 | a warned pro costs 18, an encouraged cheater 6 |
| 10 | clear: gifted pro with complaints | 0.05 / 0.91 / 0.03 / 0.00 | pro | retain | 100% | 3.45 | wins 61%, complaints 16× typical, but steady pro-level riding |
| 11 | judgement call: skilled blocker | 0.27 / 0.72 / 0.00 / 0.00 | pro | retain | 100% | 2.59 | blocks 9× typical, but riders stay (exits 1.1×) |
| 13 | clear: outlier cheater | 0.00 / 0.00 / 1.00 / 0.00 | cheater | warn | 100% | 6.00 | sprint 57 s with slalom 37, 9 SD beyond technique; an outlier, yet certain |

## A: How do we answer the question?

**Finding the types.**

**All four types are in the league. Cheaters and griefers are distinct groups, set apart by wide empty gaps. Pros are the top of a skill continuum, not a separate cluster: the mixture shows a pro group only from 7 components on, and the count (1,746 most likely, 1,824 expected) is a cut on that continuum.** Most players are clear-cut: 71% have a type above 0.9.

**Naming types and deciding actions.**

**Warn 826 players: 722 whose speed their technique cannot explain, and 104 who may be griefing. Terminate the 459 with clear griefing evidence. Give the retention perk to 2,331 likely or possible pros. Encourage the other 8,384.**

- **Banning a gifted pro is designed out.** We expect to terminate no pros and to warn about 11. Player 10 wins often and draws complaints, but rides like a pro, so we retain them.
- **Our commonest mistake is under-reaction.** About 286 of an expected 930 cheaters go unwarned.
  - Warning from P(cheater) ≥ 0.3 would catch about 71 more, for 0.029 points per player.
  - Terminating instead of warning catches none and more than triples the cost.
- **The survey's 0.2% is no reason to soften.** Those players only asked whether stealing bicycles counts. Even with the survey as a prior, the league data justify 462 warnings.
- **Review the 500 riskiest players by hand.** They are 4% of players but hold 34% of the expected cost.
- **What would change our mind:** "cheaters" who ride like pros, with a sprint spread of at most 3.7 s and at least 16% practice (4 of 760 today); "griefers" whose exits are mostly disconnects (none of 513); or a cheat that also raises technique, which only the studio's own detection could reveal.
- **Limitation.** Every count is a model estimate, and every check we ran tests the fit, not our definitions. Above all, a cheater is someone faster than their technique explains; no league measure can confirm that. The pro cut barely matters for cost: with 8 components the count falls to 1,443, and our actions would cost only 0.021 more.

## Sources of every number (delete before submission)

**Finding the types:** C's table, copied unchanged from `report_page1_structure.md`. The one exception is the cheater margin, now 3.2, from `stability.mapping_margins_over_refits.cheater_speed_residual_inside_min` = 3.27.

**Naming types and deciding actions:**

| Number as written | File | Key |
|---|---|---|
| 3×, 2 SD, top 10% (naming rules) | `provisional_posteriors.py` | `GRIEFER_*`, `CHEATER_MIN_SPEED_RESIDUAL`, `PRO_MIN_TECHNIQUE_QUANTILE` |
| 20%, 1 / 18 / 100, 6 / 18 | `decisions.py` | `COSTS`; `pairwise_policy("normie", "pro")` |
| 56%, 39% (player 9) | `q5_report_tables.md` | examples row 9 |
| 151; 0.001; 0.85 (labels) | `q5_decisions.json` | `label_rule_check.labels_changed_by_reweighting`; `model_implied_macro_f1_argmax` / `_reweighted` (0.8505 / 0.8515) |
| 0.58, 0.003 | `q5_decisions.json` | `held_out_discrimination_auc["complaints: cheater above pro"]`; `practice_evidence.spearman_practice_vs_speed_residual` |
| 8,981 / 1,746 / 760 / 513; 766 | `q5_decisions.json` | `label_counts`; `actions_differ_from_label_action` |
| 0.046; up to 0.09; about 3× | `q5_decisions.json` | `policies_cross_scored` |
| 0.58; 63% / 21% / 16% | `q5_decisions.json` | `our_policy.expected_mean_cost`; `cost_breakdown` |
| 1,283–1,931; 82% | `q5_decisions.json` | `stability.label_count_range_over_refits.pro`; `stability.action_same_in_every_refit` / 12,000 |
| Table 1 | `q5_report_tables.md` | examples rows 4, 6, 8, 9, 10, 11, 13 |
| 826 / 722 / 104; 459; 2,331; 8,384 | `q5_decisions.json` | `our_policy.n_*`; `action_drivers` |
| about 11 pros warned; 286 of 930 | `q5_decisions.json` | `our_policy.expected_pros_warned`, `expected_cheaters_unwarned`; `expected_type_counts.cheater` |
| 71 more, 0.029 | `q5_decisions.json` | `cheater_tradeoff.rows[0–1]` (missed 285.9 → 214.6; cost 0.5787 → 0.6075) |
| more than triples | `q5_decisions.json` | `cheater_tradeoff.rows[3]` (1.854 vs 0.579) |
| 462 warnings | `q5_decisions.json` | `sensitivity["cheater prior cut 42x (survey: 0.2%)"].n_warn_after` |
| 500; 4%; 34% | `q5_decisions.json` | `value_of_information.top_500.share_of_expected_cost` |
| 3.7 s, 16%, 4 of 760, none of 513 | `q5_decisions.json` | `reconsider` |
| 1,443; 0.021 | `q5_decisions.json` | `model_alternatives["k=8"].label_counts.pro`; `policies_cross_scored` (k=8 regret) |
