# Q5 page 2: Naming types and deciding actions

> Notes for the merge (delete before submission):
>
> - **Superseded for the report by `report_q5.md`**, which merges this page with page 1 and adds example 13. Edit that file, not this one.
> - This is the one-page text for the report. The full analysis, with every check, stays in `report_draft_decisions.md`. Every number traces to `questions_5/output/`.
> - Each heading holds the decisions half of the shared Q5 heading. Where it sits depends on the layout agreed with page 1 (see `REPLY_TO_REVIEW.md`).
> - Size: about 570 words including headings and captions, plus one figure (`figures/q5_decisions_rule.png`) and one table.
> - The table rows are the players the figure marks (4, 6, 8, 9, 11), plus player 10. Example 13 (page 1's outlier) joins once page 1's file exists.

## D: What we did (decisions)

- **Two calls per player, kept apart, because the studio scores them apart.**
  - The **label** is the most likely type; labels are scored by macro F1.
  - The **action** has the lowest expected cost, Σ P(type) × cost(type, action), under the studio's table; actions are scored by mean cost.
- **Probabilities.** They come from the shared mixture (page 1), averaged over 20 bootstrap refits so that they carry doubt about the fit itself.
- **Checks.** We derived the switch points exactly from the table, and re-scored our actions under alternative fits and priors.

## Y: Why we did it this way (decisions)

- **Mistakes are priced unequally.** A wasted perk costs 1 point, a warned pro 18, a banned pro 100. So a 20% chance of being a pro earns the perk.
- **Never terminate on suspicion of cheating.** Warning is cheaper than terminating for normies, pros and cheaters alike, so only griefing evidence can justify termination.
- **Hedges are deliberate.** Player 9 (56% cheater, 39% pro) is labelled cheater but encouraged: a warned pro costs 18, an encouraged cheater 6.
- **Complaints and practice are checks, not inputs.**
  - Complaints barely separate cheaters from pros (AUC 0.58), because gifted riders draw allegations too.
  - Practice is unrelated to speed beyond technique (rank correlation 0.003).

## F: What we found (decisions)

- **Labels:** 8,981 normies, 1,746 pros, 760 cheaters, 513 griefers. For 766 players the action differs from their label's own action (figure, right).
- **Robust to our modelling choices.** Under every alternative fit, our actions cost at most 0.046 points per player more than that fit's best rule. Acting on labels costs up to 0.09 more; acting on complaints, about 3 times as much.
- **Expected cost: 0.58 points per player.** Under-reaction makes up 63% of it, misplaced perks 21% and false accusations 16%.
- **Pros are the least stable label, but cheap to get wrong.** The pro count runs from 1,283 to 1,931 across refits, yet 82% of players get the same action in every refit.

*Figure: left, the cheapest action for each two-type doubt, with the exact switch points; triangles mark players in the table. Right, players by most likely type and action. Red appears only on the griefer bar.*

**Example decisions.** "Same action": share of refits agreeing. "Cost gap": expected points saved over the next-best action.

| # | Case | P(normie / pro / cheater / griefer) | Label | Action | Same action | Cost gap | What decides it |
|---:|---|---|---|---|---:|---:|---|
| 4 | normie or pro? | 0.47 / 0.50 / 0.03 / 0.00 | pro | retain | 100% | 1.42 | skilled (slalom 91, sprint 74 s); a perk costs little |
| 6 | normie or cheater? | 0.49 / 0.00 / 0.50 / 0.00 | cheater | warn | 70% | 0.50 | just past the 45% switch point to warn |
| 8 | normie or griefer? | 0.49 / 0.00 / 0.00 / 0.51 | griefer | warn | 70% | 4.69 | contact 2.7×, blocking 5× typical; terminating needs 71% |
| 9 | pro or cheater? | 0.05 / 0.39 / 0.56 / 0.00 | cheater | encourage | 50% | 0.73 | a warned pro costs 18, an encouraged cheater 6 |
| 10 | gifted pro with complaints | 0.05 / 0.91 / 0.03 / 0.00 | pro | retain | 100% | 3.45 | wins 61%, complaints 16× typical, but steady pro-level riding |
| 11 | skilled rider who blocks | 0.27 / 0.72 / 0.00 / 0.00 | pro | retain | 100% | 2.59 | blocks 9× typical, but riders stay (exits 1.1×) |

## A: Our answer (decisions)

**Warn 826 players: 722 whose speed their technique cannot explain, and 104 who may be griefing. Terminate the 459 with clear griefing evidence. Give the retention perk to 2,331 likely or possible pros. Encourage the other 8,384.**

- **Banning a gifted pro is designed out.** We expect to terminate no pros and to warn about 11. Player 10 wins often and draws complaints, but rides like a pro, so we retain them.
- **Our commonest mistake is under-reaction.** About 286 of an expected 930 cheaters go unwarned.
  - Warning from P(cheater) ≥ 0.3 would catch about 71 more, for 0.029 points per player.
  - Terminating instead of warning catches none and more than triples the cost.
- **The survey's 0.2% is no reason to soften.** Those players only asked whether stealing bicycles counts. Even with the survey as a prior, the league data justify 462 warnings.
- **Review the 500 riskiest players by hand.** They are 4% of players but hold 34% of the expected cost.
- **Limitation.** Every count is a model estimate, and the pro count is a cut on a skill continuum. With 8 components it falls to 1,443, and our actions would cost only 0.021 more.
