# Q5 page 2 draft: Naming types and deciding actions (workstream D)

> Draft notes, to be removed before the merge:
>
> - Every number comes from files in `questions_5/output/`:
>   - `q5_decisions.json` and `q5_report_tables.md`, written by `questions_5/decisions_analysis.py` from the shared posteriors (`provisional_posteriors.py`);
>   - `q5_structure_provisional.json` for the choice of k;
>   - `q5_transform_check.json` for the transform.
>
>   One exception is marked *provisional*: it compares against page 1's cross-check and will be replaced by page 1's own numbers.
> - If the shared model changes, rerun both scripts and re-copy the numbers. The two tables marked *generated* can be pasted from `q5_report_tables.md` as they are.
> - Page 1 owns the clustering description. This page states only what the decisions rely on. The last section is a paragraph offered to page 1; it goes once page 1 has its own numbers.
> - **Length.** This holds everything worth saying, about four pages; the page needs one. The reviewer suggested these cuts:
>   - the decision-rule figure draws the first four rows of the switch-point table (left) and the label-by-action counts (right), so the table and the outcome bullets can both go;
>   - cut the examples table to about 6 rows and 8 columns (1, 4, 5, 8, 9, 10 carry the story). If rows go, the numbers in both figures must follow: the decision-rule figure marks players 4, 6, 8, 9 and 11.

## D: What we did

- **We made two calls per player and kept them separate, because the studio scores them separately.**
  - **Label:** the most likely type. Labels are scored by macro F1.
  - **Action:** the response with the lowest expected cost, Σ P(type) × cost(type, action), using the studio's table. Actions are scored by mean cost. The label and the action may disagree, and the spec allows this.
- **Probabilities came from a Gaussian mixture on seven interpretable axes built from league measures:**
  - **Technique:** the mean z-score of slalom, navigation, braking accuracy and clean laps.
  - **Speed residual:** sprint speed beyond what technique predicts.
  - **Contact, blocking and voluntary early exits:** smoothed rates, logged.
  - **Commendations:** smoothed rate, logged.
  - **Sprint consistency.**
- **Why log.** The rates have long tails, and a Gaussian mixture spends components chasing tails.
  - Blocking has a skewness of 14.5 raw, 4.7 square-rooted and 0.9 logged.
  - We compared transforms on the original rate scale: BIC plus the log-Jacobian of the transform, so that every transform is scored as a density of the same rates. The lower the score, the better the fit.
  - Log fits best. The square root scores 1,195 worse, and no transform 4,078 worse.
- **Choosing the number of components.**
  - **BIC prefers 4.** BIC is a fit score that penalises extra components.
  - **With 4 or 5 components, no group is skilled enough to be pros.** The most skilled group merges pros with strong normies.
  - **So we used a stated rule.** Start at BIC's choice, and take the smallest number of components whose fit names all four types and whose bootstrap refits keep them: at most 5 of 20 refits may lose a type.
  - **The rule gives 7.** With 6, 8 of 20 refits lose the pro group.
  - **Refits.** We refitted the mixture on 20 bootstrap resamples (players drawn with replacement) and averaged the probabilities. Each player's probability therefore also reflects doubt about the fit itself.
- **Mapping components to types.** Each component's median profile in league measures decided its type. The rules were checked in this order:
  - **Griefer:** riders leave the player's races early by choice at least 3× as often as typical, *and* contact or blocking is at least 3× typical.
  - **Cheater:** sprints at least 2 SD faster than the player's technique predicts.
  - **Pro:** median technique in the top 10% of all players.
  - **Normie:** everything else.
  - Several components may share a type. We found three normie groups, which differ mainly in technique, and two griefer styles: blockers and rammers.
- **Practice time is held out.** It is neither a mixture axis nor part of the pro rule, so it can serve as independent evidence (see Y).
- **How we checked:**
  - We derived the action switch points exactly from the cost table.
  - We scored every policy under other models: an independent bootstrap replicate, 8 components, practice as an axis, and a deliberately less confident version ("temperature": probabilities flattened toward even, as if the model were overconfident). For each, we report regret: how much more our actions cost than the best rule for that model.
  - We halved and doubled the prior odds of pros, cheaters and griefers, and imposed the survey figure.
  - We compared the labels on league measures the mixture never saw.
- **Assumptions these choices depend on:**
  1. **The probabilities are right on average.** The expected-cost rule needs them to be calibrated. We flattened them (temperature 1.5–3) to see what breaks.
  2. **The cost table is complete.** It has no deterrence effect, repeat offences or spill-over beyond what it prices.
  3. **Each player has one type for the whole 28-day league.**
  4. **Players we saw little of are pulled toward typical behaviour** (smoothed rates). This is a deliberate lean toward innocence.
  5. **Cheating shows up as speed, not as technique.** A cheat that also improved slalom or braking would make its user look like a pro to us.
  6. **Each mixture component is one type.**
     - Its members all inherit that type, so a component that mixes types mislabels some of them.
     - The mixture also assumes Gaussian shapes, so it splits a non-Gaussian group into several components. This is harmless here, because several components may share a type. But 7 components does not mean 7 kinds of player.

## Y: Why we did it this way

- **Pros are defined by skill and legitimacy, not by practice.** Management describes pros as "exceptionally skilled, entirely legitimate riders". Skill is technique. Legitimacy is the absence of cheating or griefing signs. Practice time is neither, so we kept it out of the definition and held it out of the model.
  - **Practice cannot help catch cheaters.** It is unrelated to how much faster a player rides than their technique predicts (rank correlation 0.003). Fast-for-their-technique players practise neither more nor less than anyone else.
  - **What practice does track is technique** (rank correlation 0.52), which the model already has.
    - Pros practise 16% of their play time; cheaters and normies 7–8%.
    - Once technique is removed, practice barely separates pros from cheaters (AUC 0.56) or from normies (0.52). AUC is the chance that a random member of the first group scores higher than one of the second; 0.5 means no separation.
    - So practice is consistent with our pros, not proof of them.
  - **Adding practice as an axis would change 662 actions, mostly between encourage and retain.**
    - If that model were right, our actions would cost 0.046 points per player more than its own best rule.
    - On the one held-out measure that is not mostly speed or technique, our version looks slightly better: the 309 pros only we find are invited back 0.113 times per encounter, against 0.101 for the 101 pros only that model finds.
- **Cheating is speed that technique cannot explain.**
  - **As fast as pros, with normie technique.**
    - Cheaters sprint as fast as pros: median 70 s against 72 s (normies 92 s).
    - Their technique is normie-level: slalom 63 (normies 59, pros 87), and braking that misses by 32 cm (pros 14 cm).
  - **Their speed is erratic.** Sprint spread is 7.6 s, against 3.7 s for pros.
  - **Speed beyond almost every pro.** 30% of cheaters have a best sprint faster than all but the fastest 1% of pros (54.4 s). No normie does.
- **Complaints cannot tell a pro from a cheater.**
  - Complaints separate griefers from normies well (AUC 0.96) but cheaters from pros barely (0.58), because gifted players attract allegations too.
  - We used complaints as a check, never as an input.
  - A policy built on complaints alone would cost 3.0 times as much as ours.
- **Network drop-outs are not griefing.**
  - **Drop-outs rise with latency.** Across latency deciles, the share of early exits that are disconnects rises from 4% to 37%.
  - **Our griefer labels do not.** The share labelled griefer stays at 3–5% in every decile, because only exits that riders chose count.
  - Mean P(cheater) is flat across latency too (0.07–0.08).
- **Bakery visits carry no signal.** They run 0.29–0.31 per hour in every type. The hill-climb allegation is no evidence about anyone in the league.
- **Labels stay as the most likely type (argmax).** Reweighting the types to maximise the expected macro F1 would change 151 labels and raise the model-implied macro F1 by only 0.001, to 0.85. That gain is not worth a less transparent rule.
- **How we weighed costs when the type was uncertain.** Expected cost compares actions directly in points. The switch points follow exactly from the table; we fitted nothing to find them.

| If the doubt is between | Cheapest action as P(second type) rises |
|---|---|
| normie and pro | encourage; retain from P(pro) = 0.20 |
| pro and cheater | retain up to 0.50; encourage 0.50–0.70; warn above 0.70 |
| normie and cheater | encourage; warn from P(cheater) = 0.45 |
| normie and griefer | encourage up to 0.26; warn 0.26–0.71; terminate above 0.71 |
| pro and griefer | retain up to 0.40; encourage 0.40–0.50; warn 0.50–0.89; terminate above 0.89 |

  - **A pro is cheap to reward and expensive to punish.** A wasted perk on a normie costs only 1 point, so a 20% chance of being a pro earns the perk. Warning a pro costs 18, and terminating one costs 100.
  - **Never terminate on suspicion of cheating.** Warning costs less than terminating for normies (5 vs 30), pros (18 vs 100) and cheaters (0 vs 20), so no mix of those three types ever makes termination cheapest. Only griefing evidence can justify it.
  - **The label and the action can differ.**
    - Player 9 is 56% cheater and 39% pro. They are labelled cheater but encouraged: a warned pro costs 18, while an encouraged cheater costs 6.
    - In all, 766 players get an action other than the zero-cost action for their label.
- **There are two levers against cheaters, and only one of them catches more.**
  - **Terminating instead of warning catches none.** It only punishes the same players harder.
    - Turning our 722 cheating warnings into terminations misses exactly the same 286 expected cheaters.
    - But it terminates about 9 pros and 79 normies, and costs 1.85 points per player instead of 0.58.
  - **A lower warning bar does catch more, at a price.**
    - Warning everyone with P(cheater) ≥ 0.3 issues 176 more warnings and catches about 71 more cheaters.
    - It also warns 28 more pros and 77 more normies, adding 0.029 points per player.
  - **Some cheaters are out of reach.** 118 of the 286 cheaters we miss are spread over 9,998 players, each under 10% likely to be a cheater.

## F: What we found

- **Outcome:**
  - **826 warnings.** 722 are for likely cheating and 104 for possible griefing.
  - **459 terminations.** All are labelled griefers.
  - **2,331 retention perks.** 1,738 go to labelled pros and 593 to labelled normies with at least a 20% chance of being a pro.
  - **8,384 players encouraged.**
  - **Labels:** 8,981 normies, 1,746 pros, 760 cheaters and 513 griefers.

**How each component became a type** (full-data fit; *generated*). Technique and speed residual are in standard deviations; rates are medians.

| Component | Players | Type | Technique | Speed beyond technique | Slalom | Median sprint (s) | Practice share | Contact / encounter | Blocked / lobby | Voluntary exits / encounter | Rule that decided it |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 2,967 | normie | −0.07 | −0.17 | 62 | 90.8 | 0.080 | 0.134 | 0.118 | 0.061 | no misconduct or elite-skill signature |
| 5 | 2,915 | normie | 0.20 | −0.30 | 66 | 88.5 | 0.085 | 0.137 | 0.273 | 0.109 | no misconduct or elite-skill signature |
| 3 | 2,696 | normie | −1.01 | 0.23 | 44 | 98.0 | 0.056 | 0.175 | 0.200 | 0.094 | no misconduct or elite-skill signature |
| 4 | 2,033 | pro | 1.29 | 0.18 | 86 | 73.5 | 0.154 | 0.111 | 0.164 | 0.080 | technique 1.29, in the top 10% (cutoff 1.21), no misconduct signature |
| 0 | 850 | cheater | 0.03 | 3.33 | 64 | 71.1 | 0.074 | 0.145 | 0.167 | 0.085 | 3.3 SD faster than technique predicts |
| 6 | 337 | griefer | −0.14 | −0.13 | 61 | 91.4 | 0.073 | 0.231 | 1.700 | 0.342 | voluntary exits 3.9×, contact or blocking 8.9× typical |
| 2 | 202 | griefer | −0.37 | −0.16 | 57 | 93.6 | 0.072 | 1.477 | 0.620 | 0.500 | voluntary exits 5.7×, contact or blocking 10.3× typical |

**Expected cost per player, with each policy scored under each model.** Regret is how much more our actions cost than the best rule for that model.

| Scored under | Best possible | **Ours** | Act on label | Complaints only* | Encourage everyone | Regret of ours |
|---|---:|---:|---:|---:|---:|---:|
| Our model | 0.579 | **0.579** | 0.649 | 1.762 | 2.220 | 0 |
| Independent replicate | 0.569 | **0.571** | 0.637 | 1.726 | 2.183 | 0.001 |
| 8 components | 0.516 | **0.536** | 0.555 | 1.627 | 2.093 | 0.021 |
| Practice share as an axis | 0.491 | **0.537** | 0.611 | 1.603 | 2.055 | 0.046 |
| Less confident (temperature 2) | 1.888 | **1.914** | 2.005 | 2.769 | 3.224 | 0.026 |

\*Illustrative: warn the top 5% by complaints per encounter and terminate the top 1%.

- **Our actions are not sensitive to our own modelling choices.** Under every alternative fit, our actions cost at most 0.046 points per player more than that fit's own best rule.
  - **What this does and does not show.** The alternatives share our axes and mapping rules, and all but the replicate reuse our bootstrap draws. So this measures sensitivity to our choices, not closeness to the truth.
  - **The simpler policies lose everywhere.**
    - Acting on the label always costs 0.02–0.09 more than ours.
    - Acting on complaints costs 1.4–3.0 times as much as ours, and encouraging everyone 1.7–3.9 times.
- **The 6-component model could not be scored.** In 8 of its 20 bootstrap fits it found no pro group at all.
- **Where our expected 0.579 points come from:**
  - **Under-reaction: 0.364 (63%).** Cheaters encouraged or retained cost 0.172. Griefers encouraged or retained cost 0.148. Griefers warned rather than terminated cost 0.043.
  - **Perks in the wrong place: 0.121 (21%).** Pros encouraged cost 0.069. Normies given the perk cost 0.053.
  - **False accusation: 0.093 (16%).** Normies warned cost 0.049, normies terminated 0.025, and pros warned or terminated 0.019.

**The labels on measures the model never saw** (medians).

| Measure | Normie | Pro | Cheater | Griefer |
|---|---:|---:|---:|---:|
| Win rate | 0.08 | 0.32 | **0.35** | 0.08 |
| km per moving hour | 18.1 | 21.9 | **22.4** | 18.0 |
| Complaints per encounter | 0.0035 | 0.0091 | 0.0132 | **0.1087** |
| Repeat invitations per encounter | 0.081 | **0.121** | 0.080 | 0.023 |
| Share of play time practising | 0.075 | **0.163** | 0.073 | 0.072 |

- **The types are consistent with this evidence.**
  - **Win rate and km per hour** follow from sprint speed. They show that the cheaters' speed is real in races, not that it is fair.
  - **Invitations and practice are held out, but partly redundant.**
    - Riders invite pros back (0.121 per encounter) far more than cheaters (0.080; AUC 0.69) or griefers (0.023).
    - But invitations correlate with commendations (rank correlation 0.35), which the model uses, and practice tracks technique (see Y).
  - **Complaints are the cleanest independent check for griefers.** The median griefer draws 31 times the normie rate (AUC 0.96).
- **Confidence.** All 20 refits found all four types, so the agreement figures use all 20.
  - **Labels.**
    - 8,512 players (71%) have a top probability of at least 0.9, and 777 (6%) are below 0.6.
    - 10,546 (88%) get the same label in all 20 refits.
  - **Actions.**
    - 9,886 (82%) get the same action in all 20 refits.
    - 10,848 get it in at least 90% of them ("settled"), and 210 in under 60% ("contested").
    - Warnings are the least settled action: 20% of them are not settled, against 18% of retains, 9% of terminations and 6% of encouragements.
  - **Griefer and cheater labels are stable.** Their per-type agreement with any single refit (the F1 score of the refit's labels against ours) is at least 0.91 and 0.95.
  - **Pro labels are the least stable.**
    - The pro count ranges from 1,283 to 1,931 across refits.
    - Per-type agreement falls to 0.84.
    - The model itself expects an F1 of 0.79 for pros and 0.78 for cheaters (normie 0.94, griefer 0.89). All four are optimistic, because they assume the probabilities are right.
  - **Pros are cheap for cost but weak for labels.**
    - 504 of the 777 low-confidence players are torn between normie and pro.
    - For cost this hardly matters. Player 4 is a coin flip between the two labels (refits agree on the label only 55% of the time), yet gets retain in every refit.
    - For macro F1 it matters most, because pros are a quarter of the score.
  - **The pro rule is the one that binds.**
    - **The cheater and griefer rules sit in wide empty gaps.** In every refit:
      - the cheater component is at least 3.3 SD fast, while no other component exceeds 0.34, around a cutoff of 2;
      - griefer components are at least 3.6× typical on exits, while no other exceeds 1.5×, around a cutoff of 3×;
      - griefer components are at least 6.4× typical on contact or blocking, while no other exceeds 2.5×.
    - **The pro rule decides the number of components.**
      - With 4 or 5 components, the most skilled group mixes pros with strong normies (median technique 0.79 and 1.05; cutoff 1.21).
      - With 6, 8 of 20 refits lose the pro group (most skilled 1.01–1.18).
      - With 7, every refit has one. The weakest sits only 0.04 above the cutoff, while no other component in any refit exceeds 0.66.
    - **Our probabilities are therefore conditional on a pro group existing.** Management takes pros as given, and a fit that cannot find them cannot answer the question.
    - **The pro count is a cut on a skill continuum, and the cut barely matters for cost.** With 8 components the model labels 1,443 pros instead of 1,746. That changes 551 actions, 508 of them from retain to encourage. Our actions would still cost only 0.021 more than that model's best rule.
  - **The exit requirement did not bind here, but it stays.** No component other than the two griefer ones reaches 3× typical contact or blocking in any refit. The requirement is management's definition of griefing: griefers drive other riders away.
- **Sensitivity.**
  - Halving or doubling the prior odds of pros, cheaters or griefers changes 79–557 actions. Keeping ours would cost at most 0.018 points per player more than adapting.
  - A much less confident model (temperature 3) changes 913 actions, with a regret of 0.076.
  - The survey scenario is the largest (regret 0.142; see A).

**Stricter alternatives for cheaters** (expected players under our model).

| Policy | Cheaters missed | Pros warned / terminated | Normies warned / terminated | Cost, studio table | Cost, zero-tolerance table* |
|---|---:|---:|---:|---:|---:|
| **Ours** | 286 | 11 / 0 | 119 / 10 | **0.579** | 1.558 |
| Also warn if P(cheater) ≥ 0.3 | 215 | 39 / 0 | 195 / 10 | 0.608 | 1.539 |
| Also warn if P(cheater) ≥ 0.1 | 118 | 159 / 0 | 518 / 10 | 0.848 | 1.711 |
| Terminate instead of warning (cheating) | 286 | 2 / 9 | 50 / 79 | 1.854 | 1.227 |
| Best rule under zero tolerance | 220 | 24 / 3 | 179 / 33 | 1.588 | **1.134** |

\*A what-if, not the studio's table: cheaters cost what griefers cost (terminate 0, warn 10, encourage 24, retain 30).

**Example players** (*generated*).
- Agreement is the share of the 20 refits that give the same label or action.
- Cost gap is the expected points our action saves over the next-best one; near 0 means the choice barely matters.
- The numbers match the figure.

| # | Case | P(normie / pro / cheater / griefer) | Label | Action | Label agreement | Action agreement | Cost gap | Slalom | Clean laps | Median sprint (s) | Practice share | Contact / enc. | Blocked / lobby | Voluntary exits / enc. | Disconnect share of exits | Complaints / enc. | Win rate | Latency (ms) |
|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | clear normie | 1.00 / 0.00 / 0.00 / 0.00 | normie | encourage | 1.00 | 1.00 | 1.00 | 54.5 | 72 | 95.3 | 0.062 | 0.147 | 0.21 | 0.077 | 0.14 | 0.000 | 0.16 | 76 |
| 2 | ambiguous normie | 0.50 / 0.07 / 0.42 / 0.01 | normie | encourage | 0.60 | 0.75 | 0.85 | 65.1 | 90 | 73.9 | 0.062 | 0.117 | 0.66 | 0.140 | 0.12 | 0.027 | 0.27 | 53 |
| 3 | clear pro | 0.03 / 0.97 / 0.01 / 0.00 | pro | retain | 1.00 | 1.00 | 3.82 | 91.4 | 80 | 74.8 | 0.183 | 0.088 | 0.21 | 0.079 | 0.19 | 0.005 | 0.42 | 52 |
| 4 | ambiguous pro | 0.47 / 0.50 / 0.03 / 0.00 | pro | retain | 0.55 | 1.00 | 1.42 | 91.2 | 91 | 73.9 | 0.242 | 0.110 | 0.31 | 0.065 | 0.11 | 0.028 | 0.42 | 44 |
| 5 | clear cheater | 0.00 / 0.00 / 1.00 / 0.00 | cheater | warn | 1.00 | 1.00 | 5.99 | 49.0 | 66 | 72.2 | 0.025 | 0.137 | 0.08 | 0.088 | 0.18 | 0.000 | 0.18 | 76 |
| 6 | ambiguous cheater | 0.49 / 0.00 / 0.50 / 0.00 | cheater | warn | 0.45 | 0.70 | 0.50 | 66.9 | 75 | 76.7 | 0.099 | 0.156 | 0.11 | 0.102 | 0.02 | 0.002 | 0.28 | 36 |
| 7 | clear griefer | 0.00 / 0.00 / 0.00 / 1.00 | griefer | terminate | 1.00 | 1.00 | 9.99 | 65.3 | 57 | 92.2 | 0.067 | 0.425 | 1.94 | 0.354 | 0.04 | 0.087 | 0.13 | 53 |
| 8 | ambiguous griefer | 0.49 / 0.00 / 0.00 / 0.51 | griefer | warn | 0.70 | 0.70 | 4.69 | 54.1 | 66 | 94.2 | 0.075 | 0.393 | 1.00 | 0.163 | 0.06 | 0.011 | 0.03 | 84 |
| 9 | pro or cheater? | 0.05 / 0.39 / 0.56 / 0.00 | cheater | encourage | 0.70 | 0.50 | 0.73 | 75.1 | 89 | 64.1 | 0.072 | 0.185 | 0.00 | 0.074 | 0.00 | 0.000 | 0.79 | 60 |
| 10 | gifted pro with complaints | 0.05 / 0.91 / 0.03 / 0.00 | pro | retain | 1.00 | 1.00 | 3.45 | 89.5 | 95 | 66.7 | 0.269 | 0.121 | 0.00 | 0.030 | 0.67 | 0.091 | 0.61 | 56 |
| 11 | skilled rider who blocks | 0.27 / 0.72 / 0.00 / 0.00 | pro | retain | 0.85 | 1.00 | 2.59 | 88.4 | 92 | 74.3 | 0.158 | 0.059 | 1.73 | 0.098 | 0.29 | 0.049 | 0.33 | 76 |
| 12 | laggy normie, many exits | 0.98 / 0.00 / 0.00 / 0.02 | normie | encourage | 1.00 | 1.00 | 1.10 | 44.3 | 57 | 99.2 | 0.048 | 0.292 | 0.19 | 0.138 | 0.69 | 0.015 | 0.00 | 220 |

Typical player (medians): slalom 63, clean laps 77, median sprint 88.9 s, practice share 0.082, contact 0.143, blocked 0.19, voluntary exits 0.088, complaints 0.006, win rate 0.11.

- **What the examples show:**
  - **Clear cases are far from every boundary.**
    - Player 5 sprints like a pro (72 s) with technique below a typical normie's (slalom 49, clean laps 66) and almost no practice.
    - Player 7 blocks 10× typical, and riders leave 4× as often.
  - **Ambiguous cases mostly sit on cheap boundaries.**
    - Player 4 is a normie/pro coin flip (label agreement 0.55), yet every refit retains them.
    - Player 2 is torn between normie (0.50) and cheater (0.42). That is just below the 45% switch point to warn, so they are encouraged.
    - Player 6 is a normie/cheater coin flip that is warned. The cost gap is only 0.50 points, so the choice barely matters.
  - **Player 12 shows why we count only voluntary exits.** Riders leave their races early 4× as often as typical. But 69% of those exits are disconnects on a 220 ms connection, so the player is a normie (0.98).
- *Figure (q5_decisions_type_map.png):*
  - *Left: technique against sprint time, coloured by label. Technique is the mean z-score of slalom, navigation, −log braking error and clean laps, so 0 is the league average.*
  - *Right: collisions per encounter against blocked deliveries per lobby, both on square-root scales.*
  - *Numbers are rows of the examples table. On the right panel only the griefing cases (7, 8, 11, 12) are numbered; the others sit in the grey corner.*
  - *What to look for: the purple cloud of cheaters above the diagonal, fast for their technique; and the two brown griefer arms, rammers to the right and blockers upward.*
- *Figure (q5_decisions_rule.png):*
  - *Left: each bar is one two-type doubt, from certainly the left-hand type (0%) to certainly the right-hand type (100%). The colour is the cheapest action under the cost table; the percentages are the exact switch points. Triangles mark example players whose doubt lies almost entirely between those two types.*
  - *Right: players by most-likely type and action. Cells off the label's own action (593 + 62 + 8 + 49 + 1 + 53 = 766) are the hedges.*
  - *What to look for: red appears only on the griefer bar, so suspicion of cheating never leads to termination; and player 9, labelled cheater, lands in the green band and is encouraged.*

## A: Our answer

**Warn 826 players: 722 whose speed their technique cannot explain, and 104 who may be griefing. Terminate the 459 with clear griefing evidence. Give the retention perk to 2,331 likely or possible pros. Encourage the other 8,384.**

- **The mistake we fear most is banning a gifted pro (100 points), the televised-final case.**
  - **Our rule expects to terminate no pros and to warn about 11.** No labelled pro is warned or terminated.
  - **Winning and drawing complaints is not enough to be warned.** 118 riders are in the top 5% for wins and draw at least 5× the typical rate of complaints.
    - We retain or encourage 59 of them, and terminate 7 griefers.
    - We warn 52: 51 labelled cheaters and 1 labelled griefer. Together they hold only 0.8 expected pros, and none is more than 21% likely to be a pro.
    - Player 10 draws the most complaints of the confident pros among the top 5% for wins.
      - They win 61% of races and draw complaints at 16× the typical rate.
      - But they ride like a pro: top-decile technique, a sprint spread of 3.8 s (pro median 3.7 s), and 27% of play time spent practising.
      - We retain them.
  - **Of the 1,200 riders with top-10% technique, 1,191 are retained or encouraged.**
    - The 5 we terminate are griefers in every refit. Riders walk out on them at 5–7× the typical rate, and they block up to 34× or ram up to 13.5× typical.
    - The 4 we warn are 55–79% griefer.
  - **Rough play alone gets no skilled rider sanctioned.** Of 62 skilled riders who ram or block at least 3× typical, 54 are encouraged or retained. The 8 who are sanctioned also see riders leave their races early at 2–7× the typical rate.
- **The mistake we make most is under-reaction.**
  - About 286 of an expected 930 cheaters go unwarned, and about 73 expected griefers are encouraged or retained.
  - Together with the griefers we only warn, under-reaction makes up 63% of our expected cost.
  - Each miss costs 6–30 points, and griefers also spoil other riders' races.
- **Review the 500 riskiest players by hand before acting.**
  - Every type has a zero-cost action, so a player's expected cost is exactly what learning their true type would save. That ranks players for review.
  - The 500 highest (4% of players) hold 34% of all expected cost; the top 1,000 hold 49%.
  - The top 500 include 155 warnings and 52 terminations, which a person should confirm before they go out.
  - They also include 293 players we neither warn nor terminate, who hold 62 of the 286 cheaters we expect to miss.
- **If MetalMoon values fair races more than its table does:**
  - **The cheap fix is a lower warning bar.** Warning at P(cheater) ≥ 0.3 adds 0.029 points per player and catches about 71 more cheaters.
  - **The expensive fix is termination.** Even a zero-tolerance studio should terminate only when a player is more than 89% likely to be a cheater rather than a pro, because a banned pro costs 100.
  - **Erring harsh costs more than erring lenient.**
    - If the real table is the studio's, the zero-tolerance rule costs 1.01 points per player more than ours.
    - If the real table is zero-tolerance, our rule costs only 0.42 more than the zero-tolerance rule.
  - **The table itself is soft on cheaters.** MetalMoon calls cheating incompatible with its values, yet its table prices a warned cheater at zero.
- **The survey is no reason to soften.**
  - **It is weak evidence.** It is anonymous self-report, taken months before the league. Its 0.2% asked whether stealing bicycles counts; it records no admissions.
  - **The league data overrule it.** Suppose we impose the survey as a prior, making cheaters 42× rarer than our model estimates. The league data still leave 367 players more likely to be cheaters than anything else, and they justify 462 warnings.
  - **If the survey were right after all,** keeping our 826 warnings would cost 0.142 points per player more than necessary. That is the largest regret we found, and the reason we report it.
- **What would change our mind:**
  - **A "cheater" who rides like a pro:** sprints as consistent as a pro's (spread ≤ 3.7 s) and pro-level practice (≥ 16% of play time). Only 4 of 760 qualify today.
  - **A "griefer" whose early exits are mostly disconnects.** None of 513 qualify today.
  - **A cheat that raises technique as well as speed** (assumption 5). Its users would look like our pros, and nothing in the league data would expose them. That would take the studio's own cheat detection.
  - **The structure team's model drawing the pro line much lower.** *Provisional, until page 1 recomputes on the shared axes:*
    - Its current cross-check calls 1,110 of our normies pros.
    - Their mean win rate (0.18) sits between that of players both models call pro (0.33) and players both call normie (0.09).
    - If that line were right, our actions would cost 0.26 points per player more than necessary. If ours is right, its actions would cost 0.20 more.
    - Almost all of the difference is encourage versus retain for those 1,110.
  - **Skilled riders who block heavily while riders stay (36 riders).**
    - 33 are labelled pro, 2 normie and 1 cheater. We retain 34 and encourage 2, mostly at high confidence (median top probability 0.89).
    - Player 11 is the extreme case. They block 9× typical, while riders leave their races only 1.1× as often. We retain them as a probable pro (0.72).
    - If MetalMoon considers blocking deliveries illegitimate even when no one leaves, these riders deserve a warning instead. That is the studio's call, not the data's.
- **Limitation.** Every cost and count here is a model estimate, because we have no true types. Near boundaries the probabilities are not reliable to two decimals. That is why we report refit agreement and regret, not a single number.

## Offered to page 1 (structure): overlap, outliers and unassigned players

> Draft note: delete this section once page 1 reports its own numbers on the shared model.

- **Overlap.** 777 players (6%) have no type above 0.6, and 229 have no type above 0.5.
  - 504 are torn between normie and pro.
  - 165 are torn between normie and cheater.
  - 52 are torn between normie and griefer.
  - 49 are torn between pro and cheater.
  - 7 are torn between pro and griefer.
- **Unassigned.** The question requires a label for everyone, so no one is left unassigned. Instead we flag the 777 low-confidence labels and the 210 contested actions.
- **Outliers.** The 120 players with the lowest mixture density are the least typical of any component (the bottom 1%).
  - They are mostly normies (47) and griefers (43), with 18 cheaters and 12 pros.
  - **They are not low-confidence.** 55% have a top probability of at least 0.99, against 38% overall.
  - 41 of them are terminated (34%, against 4% overall).
