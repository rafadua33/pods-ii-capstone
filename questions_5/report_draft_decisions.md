# Q5 page 2 draft: Naming types and deciding actions (workstream D)

> Draft notes, to be removed before the merge:
>
> - Every number comes from `questions_5/output/q5_decisions.json` and `q5_report_tables.md`. Both are written by `questions_5/decisions_analysis.py` from our provisional posteriors (`provisional_posteriors.py`).
> - If the structure team's posteriors replace ours, rerun the script and re-copy the numbers. The two tables marked *generated* can be pasted from `q5_report_tables.md` as they are.
> - Page 1 owns the clustering description. This page states only what the decisions rely on. The last section is a paragraph offered to page 1.
> - **Length.** This holds everything worth saying, about four pages; the page needs one. The reviewer suggested these cuts:
>   - keep either the switch-point table or the cost-lines figure, not both;
>   - cut the examples table to about 6 rows and 8 columns (1, 4, 5, 8, 9, 10 carry the story);
>   - replace the outcome bullets with the small label-by-action table (`label_by_action` in the JSON).

## D: What we did

- **We made two calls per player and kept them separate, because the studio scores them separately.**
  - **Label:** the most likely type. Labels are scored by macro F1.
  - **Action:** the response with the lowest expected cost, Σ P(type) × cost(type, action), using the studio's table. Actions are scored by mean cost. The label and the action may disagree, and the spec allows this.
- **Probabilities came from a Gaussian mixture on seven interpretable axes built from league measures:**
  - **Technique:** the mean z-score of slalom, navigation, braking accuracy and clean laps.
  - **Speed residual:** sprint speed beyond what technique predicts.
  - **Contact, blocking and voluntary early exits:** smoothed rates, square-rooted.
  - **Commendations.**
  - **Sprint consistency.**
- **Fitting.** BIC, a fit score that penalises extra components, chose 8 components. We refitted the mixture on 20 bootstrap resamples (players drawn with replacement) and averaged the probabilities, so that each player's probability also reflects doubt about the fit itself.
- **Mapping components to types.** Each component's median profile in league measures decided its type. The rules were checked in this order:
  - **Griefer:** riders leave the player's races early by choice at least 3× as often as typical, *and* contact or blocking is at least 3× typical.
  - **Cheater:** sprints at least 2 SD faster than the player's technique predicts.
  - **Pro:** median technique in the top 10% of all players.
  - **Normie:** everything else.
  - Several components may share a type. We found four normie groups and two griefer styles: blockers and rammers.
- **Practice time is held out.** It is neither a mixture axis nor part of the pro rule, so it can serve as independent evidence (see Y).
- **How we checked:**
  - We derived the action switch points exactly from the cost table.
  - We scored every policy under other models: an independent bootstrap replicate, 7 and 9 components, practice as an axis, all 20 refits kept, and a deliberately less confident version ("temperature": probabilities flattened toward even, as if the model were overconfident). For each we report regret: how much more our actions cost than the best rule for that model.
  - We halved and doubled the prior odds of pros, cheaters and griefers, and imposed the survey figure.
  - We compared the labels on league measures the mixture never saw.
- **Assumptions these choices depend on:**
  1. **The probabilities are right on average.** The expected-cost rule needs them to be calibrated. We flattened them (temperature 1.5–3) to see what breaks.
  2. **The cost table is complete.** It has no deterrence effect, repeat offences or spill-over beyond what it prices.
  3. **Each player has one type for the whole 28-day league.**
  4. **Players we saw little of are pulled toward typical behaviour** (smoothed rates). This is a deliberate lean toward innocence.
  5. **Cheating shows up as speed, not as technique.** A cheat that also improved slalom or braking would make its user look like a pro to us.
  6. **Each mixture component is one type.** Its members all inherit that type, so a component that mixes types mislabels some of them. The mixture also assumes Gaussian shapes. It splits a non-Gaussian group into several components, which is harmless here because several components may share a type, but it means that 8 components does not mean 8 kinds of player.

## Y: Why we did it this way

- **Pros are defined by skill and legitimacy, not by practice.** Management describes pros as "exceptionally skilled, entirely legitimate riders". Skill is technique. Legitimacy is the absence of cheating or griefing signs. Practice time is neither, so we kept it out of the definition and held it out of the model.
  - **Practice cannot help catch cheaters.** It is unrelated to how much faster a player rides than their technique predicts (rank correlation 0.003). Fast-for-their-technique players practise neither more nor less than anyone else.
  - **What practice does track is technique** (rank correlation 0.52), which the model already has. Pros practise 18% of their play time and cheaters and normies 7–8%. Once technique is removed, though, practice barely separates pros from cheaters (AUC 0.58) or from normies (0.53). AUC is the chance that a random member of the first group scores higher than one of the second; 0.5 means no separation. So practice is consistent with our pros, not proof of them.
  - **Practice alone does not make a pro.** Player 1 practises as much as a pro (19% of play time) but rides like a normie.
  - **Adding practice as an axis would change 560 actions, mostly between encourage and retain.** If that model were right, our actions would cost 0.041 points per player more than its own best rule. On the one held-out measure that is not mostly speed or technique, our version looks slightly better: the 225 pros only we find are invited back 0.118 times per encounter, against 0.102 for the 162 pros only that model finds.
- **Cheating is speed that technique cannot explain.**
  - **As fast as pros, with normie technique.** Cheaters sprint as fast as pros (median 69 s against 71 s; normies 91 s). Their technique is normie-level: slalom 62 (normies 61, pros 89), and braking that misses by 32 cm (pros 12 cm).
  - **Their speed is erratic.** Sprint spread is 7.7 s, against 3.4 s for pros.
  - **Speed beyond almost every pro.** 35% of cheaters have a best sprint faster than all but the fastest 1% of pros (54.7 s). Only 0.1% of normies do.
- **Complaints cannot tell a pro from a cheater.** Complaints separate griefers from normies well (AUC 0.96) but cheaters from pros barely (0.59), because gifted players attract allegations too. We used complaints as a check, never as an input. A policy built on complaints alone would cost 3.3 times as much as ours.
- **Network drop-outs are not griefing.**
  - **Drop-outs rise with latency.** Across latency deciles, the share of early exits that are disconnects rises from 4% to 37%.
  - **Our griefer labels do not.** The share labelled griefer stays at 3–5% in every decile, because only exits that riders chose count.
  - Mean P(cheater) is flat across latency too (0.06–0.07).
- **Bakery visits carry no signal.** They run 0.28–0.31 per hour in every type. The hill-climb allegation is no evidence about anyone in the league.
- **Labels stay as the most likely type (argmax).** Reweighting the types to maximise the expected macro F1 would change 212 labels and raise the model-implied macro F1 only from 0.848 to 0.851. That gain is not worth a less transparent rule.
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
  - **The label and the action can differ.** Player 9 is 53% cheater and 30% pro. They are labelled cheater but encouraged: a warned pro costs 18, while an encouraged cheater costs 6. In all, 602 players get an action other than the zero-cost action for their label.
- **There are two levers against cheaters, and only one of them catches more.**
  - **Terminating instead of warning catches none.** It only punishes the same players harder. Turning our 653 cheating warnings into terminations misses exactly the same 224 expected cheaters, but terminates about 5 pros and 78 normies, and costs 1.55 points per player instead of 0.42.
  - **A lower warning bar does catch more, at a price.** Warning everyone with P(cheater) ≥ 0.3 issues 143 more warnings and catches about 56 more cheaters. It also warns 15 more pros and 72 more normies, adding 0.020 points per player.
  - **Some cheaters are out of reach.** 90 of the 224 cheaters we miss are spread over 10,251 players, each under 10% likely to be a cheater.

## F: What we found

- **Outcome:**
  - **726 warnings.** 653 are for likely cheating and 73 for possible griefing.
  - **441 terminations.** All are labelled griefers.
  - **1,660 retention perks.** 1,186 go to labelled pros and 474 to labelled normies with at least a 20% chance of being a pro.
  - **9,173 players encouraged.**
  - **Labels:** 9,670 normies, 1,191 pros, 669 cheaters and 470 griefers.

**How each component became a type** (full-data fit; *generated*). Technique and speed residual are in standard deviations; rates are medians.

| Component | Players | Type | Technique | Speed beyond technique | Slalom | Median sprint (s) | Practice share | Contact / encounter | Blocked / lobby | Voluntary exits / encounter | Rule that decided it |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 4 | 4,154 | normie | 0.24 | −0.32 | 67 | 88.3 | 0.088 | 0.126 | 0.167 | 0.085 | no misconduct or elite-skill signature |
| 6 | 2,810 | normie | −0.87 | 0.17 | 47 | 97.1 | 0.059 | 0.175 | 0.148 | 0.083 | no misconduct or elite-skill signature |
| 5 | 1,471 | normie | 0.03 | 0.15 | 64 | 88.2 | 0.085 | 0.133 | 0.200 | 0.075 | no misconduct or elite-skill signature |
| 1 | 1,120 | normie | −0.18 | 0.01 | 59 | 90.9 | 0.075 | 0.192 | 0.588 | 0.121 | contact or blocking 3.1× typical, but voluntary exits only 1.4×: riders stay |
| 3 | 1,219 | pro | 1.46 | 0.33 | 89 | 70.9 | 0.180 | 0.108 | 0.174 | 0.080 | technique 1.46, in the top 10% (cutoff 1.21), no misconduct signature |
| 0 | 764 | cheater | 0.06 | 3.48 | 64 | 69.9 | 0.075 | 0.145 | 0.167 | 0.089 | 3.5 SD faster than technique predicts |
| 2 | 258 | griefer | −0.12 | −0.09 | 61 | 90.9 | 0.071 | 0.229 | 2.423 | 0.394 | voluntary exits 4.5×, contact or blocking 12.7× typical |
| 7 | 204 | griefer | −0.37 | −0.16 | 57 | 93.6 | 0.071 | 1.463 | 0.628 | 0.497 | voluntary exits 5.6×, contact or blocking 10.2× typical |

**Expected cost per player, with each policy scored under each model.** Regret is how much more our actions cost than the best rule for that model.

| Scored under | Best possible | **Ours** | Act on label | Complaints only* | Encourage everyone | Regret of ours |
|---|---:|---:|---:|---:|---:|---:|
| Our model | 0.416 | **0.416** | 0.463 | 1.367 | 1.819 | 0 |
| Independent replicate | 0.425 | **0.430** | 0.482 | 1.396 | 1.850 | 0.005 |
| 9 components | 0.398 | **0.407** | 0.458 | 1.309 | 1.749 | 0.010 |
| Practice share as an axis | 0.424 | **0.465** | 0.517 | 1.422 | 1.888 | 0.041 |
| All 20 refits (pro group forced in 4) | 0.469 | **0.473** | 0.526 | 1.428 | 1.880 | 0.004 |
| Less confident (temperature 2) | 1.240 | **1.256** | 1.314 | 2.003 | 2.457 | 0.016 |

\*Illustrative: warn the top 5% by complaints per encounter and terminate the top 1%.

- **Our actions are not sensitive to our own modelling choices.** Under every alternative fit, our actions cost at most 0.041 points per player more than that fit's own best rule.
  - **What this does and does not show.** The alternatives share our axes and mapping rules, and all but the replicate reuse our bootstrap draws. So this measures sensitivity to our choices, not closeness to the truth.
  - **The simpler policies lose everywhere.** Acting on the label always costs about 0.05 more than ours. Acting on complaints costs 1.6–3.3 times as much as ours, and encouraging everyone 2.0–4.4 times.
- **The 7-component model could not be scored.** In 8 of its 20 bootstrap fits it found no pro group at all.
- **Where our expected 0.416 points come from:**
  - **Under-reaction: 0.235 (56%).** Cheaters encouraged or retained cost 0.129. Griefers encouraged or retained cost 0.076. Griefers warned rather than terminated cost 0.030.
  - **Perks in the wrong place: 0.109 (26%).** Pros encouraged cost 0.060. Normies given the perk cost 0.048.
  - **False accusation: 0.072 (17%).** Normies warned cost 0.045, normies terminated 0.021 and pros warned 0.007.

**The labels on measures the model never saw** (medians).

| Measure | Normie | Pro | Cheater | Griefer |
|---|---:|---:|---:|---:|
| Win rate | 0.09 | 0.35 | **0.36** | 0.08 |
| km per moving hour | 18.2 | 22.2 | **22.4** | 18.1 |
| Complaints per encounter | 0.004 | 0.010 | 0.014 | **0.117** |
| Repeat invitations per encounter | 0.082 | **0.124** | 0.078 | 0.022 |
| Share of play time practising | 0.077 | **0.179** | 0.073 | 0.071 |

- **The types are consistent with this evidence.**
  - **Win rate and km per hour** follow from sprint speed. They show that the cheaters' speed is real in races, not that it is fair.
  - **Invitations and practice are held out, but partly redundant.** Riders invite pros back (0.124 per encounter) far more than cheaters (0.078; AUC 0.72) or griefers (0.022). But invitations correlate with commendations (rank correlation 0.35), which the model uses, and practice tracks technique (see Y).
  - **Complaints are the cleanest independent check for griefers.** The median griefer draws 29 times the normie rate (AUC 0.96).
- **Confidence.** All agreement figures use the 16 refits that found a pro group.
  - **Labels.** 8,963 players (75%) have a top probability of at least 0.9, and 698 (6%) are below 0.6. 10,079 (84%) get the same label in all 16 usable refits.
  - **Actions.** 9,432 (79%) get the same action in all 16 refits. 10,154 get it in at least 90% of them ("settled"), and 382 in under 60% ("contested"). Retain is the least stable action: 279 of the 382 contested players are retained.
  - **Griefer and cheater labels are stable.** Their per-type agreement with any single refit (the F1 score of the refit's labels against ours) is at least 0.94 and 0.91.
  - **Pro labels are not stable.**
    - The pro count ranges from 1,008 to 1,621 across refits.
    - Per-type agreement falls to 0.73.
    - The model itself expects a pro F1 of only 0.72 (normie 0.95, griefer 0.92, cheater 0.80; all optimistic, because they assume the probabilities are right).
  - **Pros are cheap for cost but weakest for labels.**
    - 504 of the 698 low-confidence players are torn between normie and pro.
    - For cost this hardly matters. Player 4 is a coin flip between the two labels (refits agree on the label only half the time), yet gets retain in 94% of refits.
    - For macro F1 it matters most, because pros are a quarter of the score.
  - **The pro cutoff is the one threshold that binds.**
    - **The cheater and griefer rules sit in wide empty gaps.** In every refit, the cheater component is at least 3.4 SD fast, while no other component exceeds 0.4, around a cutoff of 2. Griefer components are at least 3.9× typical on exits, while no other exceeds 1.5×, around a cutoff of 3×.
    - **The pro rule does not.** The weakest pro component sits only 0.05 above its cutoff.
    - **In 4 of 20 refits it failed.** The most skilled component merged pros with strong normies (technique 1.10–1.17, cutoff 1.21) and was not called pro.
    - **We dropped those 4 refits.** Management takes pros as given, and a fit that cannot find them cannot answer the question. Our probabilities are therefore conditional on a pro group existing.
    - **Dropping them barely matters for cost.** Keeping all 20, and calling the most skilled group pro in the 4, raises expected pros from 1,215 to 1,349 (up to 1,745 in one refit). It changes 263 actions, mostly to retain. Our actions would still cost only 0.004 more than that model's best rule.
  - **The exit requirement does real work.** In the full fit and in 7 of 16 refits, a normie group like component 1 above blocks or rams at least 3× typical, but riders leave its races early only 1.4× as often as typical. Requiring both signals keeps rough but tolerated players from being called griefers.
- **Sensitivity.** Halving or doubling the prior odds of pros, cheaters or griefers changes 53–448 actions. Keeping ours would cost at most 0.014 points per player more than adapting. A much less confident model (temperature 3) changes 776 actions, with a regret of 0.043. The survey scenario is the only large one (regret 0.107; see A).

**Stricter alternatives for cheaters** (expected players under our model).

| Policy | Cheaters missed | Pros warned / terminated | Normies warned / terminated | Cost, studio table | Cost, zero-tolerance table* |
|---|---:|---:|---:|---:|---:|
| **Ours** | 224 | 5 / 0 | 107 / 8 | **0.416** | 1.242 |
| Also warn if P(cheater) ≥ 0.3 | 168 | 20 / 0 | 179 / 8 | 0.436 | 1.225 |
| Also warn if P(cheater) ≥ 0.1 | 90 | 88 / 0 | 471 / 8 | 0.603 | 1.338 |
| Terminate instead of warning (cheating) | 224 | 0 / 5 | 38 / 78 | 1.554 | 0.935 |
| Best rule under zero tolerance | 167 | 14 / 1 | 167 / 33 | 1.332 | **0.860** |

\*A what-if, not the studio's table: cheaters cost what griefers cost (terminate 0, warn 10, encourage 24, retain 30).

**Example players** (*generated*). Agreement is the share of the 16 refits that give the same label or action. Cost gap is the expected points our action saves over the next-best one; near 0 means the choice barely matters. The numbers match the figure.

| # | Case | P(normie / pro / cheater / griefer) | Label | Action | Label agreement | Action agreement | Cost gap | Slalom | Clean laps | Median sprint (s) | Practice share | Contact / enc. | Blocked / lobby | Voluntary exits / enc. | Disconnect share of exits | Complaints / enc. | Win rate | Latency (ms) |
|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | clear normie | 1.00 / 0.00 / 0.00 / 0.00 | normie | encourage | 1.00 | 1.00 | 1.00 | 59.8 | 81 | 94.3 | 0.187 | 0.137 | 0.14 | 0.088 | 0.10 | 0.020 | 0.15 | 46 |
| 2 | ambiguous normie | 0.50 / 0.39 / 0.11 / 0.00 | normie | retain | 0.62 | 0.81 | 0.65 | 93.9 | 84 | 68.5 | 0.129 | 0.213 | 0.25 | 0.066 | 0.20 | 0.000 | 0.23 | 50 |
| 3 | clear pro | 0.03 / 0.97 / 0.00 / 0.00 | pro | retain | 1.00 | 1.00 | 3.82 | 90.3 | 95 | 64.2 | 0.154 | 0.080 | 0.19 | 0.080 | 0.20 | 0.000 | 0.54 | 57 |
| 4 | ambiguous pro | 0.49 / 0.50 / 0.01 / 0.00 | pro | retain | 0.50 | 0.94 | 1.47 | 82.8 | 89 | 83.0 | 0.145 | 0.076 | 0.15 | 0.067 | 0.46 | 0.010 | 0.24 | 91 |
| 5 | clear cheater | 0.00 / 0.00 / 1.00 / 0.00 | cheater | warn | 1.00 | 1.00 | 5.99 | 49.0 | 66 | 72.2 | 0.025 | 0.137 | 0.08 | 0.088 | 0.18 | 0.000 | 0.18 | 76 |
| 6 | ambiguous cheater | 0.49 / 0.01 / 0.50 / 0.00 | cheater | warn | 0.56 | 0.62 | 0.40 | 72.7 | 70 | 75.8 | 0.157 | 0.142 | 0.04 | 0.025 | 0.00 | 0.000 | 0.14 | 37 |
| 7 | clear griefer | 0.00 / 0.00 / 0.00 / 1.00 | griefer | terminate | 1.00 | 1.00 | 10.00 | 65.3 | 57 | 92.2 | 0.067 | 0.425 | 1.94 | 0.354 | 0.04 | 0.087 | 0.13 | 53 |
| 8 | ambiguous griefer | 0.49 / 0.00 / 0.00 / 0.51 | griefer | warn | 0.62 | 0.94 | 4.65 | 38.2 | 63 | 96.0 | 0.088 | 0.197 | 0.00 | 0.250 | 0.05 | 0.000 | 0.04 | 29 |
| 9 | pro or cheater? | 0.17 / 0.30 / 0.53 / 0.00 | cheater | encourage | 0.88 | 0.75 | 1.08 | 81.7 | 71 | 66.5 | 0.112 | 0.160 | 0.06 | 0.088 | 0.59 | 0.005 | 0.48 | 154 |
| 10 | gifted pro with complaints | 0.05 / 0.94 / 0.01 / 0.00 | pro | retain | 1.00 | 1.00 | 3.69 | 85.6 | 93 | 64.9 | 0.217 | 0.167 | 0.00 | 0.076 | 0.17 | 0.076 | 0.86 | 75 |
| 11 | skilled rider who blocks | 0.93 / 0.00 / 0.00 / 0.07 | normie | encourage | 1.00 | 1.00 | 1.33 | 88.4 | 92 | 74.3 | 0.158 | 0.059 | 1.73 | 0.098 | 0.29 | 0.049 | 0.33 | 76 |
| 12 | laggy normie, many exits | 1.00 / 0.00 / 0.00 / 0.00 | normie | encourage | 1.00 | 1.00 | 1.01 | 44.3 | 57 | 99.2 | 0.048 | 0.292 | 0.19 | 0.138 | 0.69 | 0.015 | 0.00 | 220 |

Typical player (medians): slalom 63, clean laps 77, median sprint 88.9 s, practice share 0.082, contact 0.143, blocked 0.19, voluntary exits 0.088, complaints 0.006, win rate 0.11.

- **What the examples show:**
  - **Clear cases are far from every boundary.** Player 5 sprints like a pro (72 s) with technique below a typical normie's (slalom 49, clean laps 66) and almost no practice. Player 7 blocks 10× typical, and riders leave 4× as often.
  - **Ambiguous cases mostly sit on cheap boundaries.**
    - Players 2 and 4 are normie/pro coin flips. Both are retained, and the action agreement (0.81 and 0.94) is higher than the label agreement (0.62 and 0.50).
    - Player 6 is a normie/cheater coin flip that is warned. The cost gap is only 0.40 points, so the choice barely matters.
  - **Player 12 shows why we count only voluntary exits.** Riders leave their races early 4× as often as typical. But 69% of those exits are disconnects on a 220 ms connection, so the player is a normie with certainty.
- *Figure (q5_decisions_type_map.png):*
  - *Left: technique against sprint time, coloured by label. Right: contact against blocking.*
  - *Numbers are rows of the examples table. On the right panel only the griefing cases (7, 8, 11, 12) are numbered; the others sit in the grey corner.*
  - *What to look for: the purple cloud of cheaters above the diagonal, fast for their technique; and the two brown griefer arms, rammers to the right and blockers upward.*
- *Figure (q5_decisions_cost_lines.png): expected cost of each action as doubt moves between two types. It draws two rows of the switch-point table: pro or cheater, and normie or griefer.*

## A: Our answer

**Warn 726 players: 653 whose speed their technique cannot explain, and 73 who may be griefing. Terminate the 441 with clear griefing evidence. Give the retention perk to 1,660 likely or possible pros. Encourage the other 9,173.**

- **The mistake we fear most is banning a gifted pro (100 points), the televised-final case.**
  - **Our rule expects to terminate no pros and to warn about 5.** No labelled pro is warned or terminated.
  - **Winning and drawing complaints is not enough to be warned.** 118 riders are in the top 5% for wins and draw at least 5× the typical rate of complaints.
    - We retain or encourage 61 of them, and terminate 7 griefers.
    - The 50 we warn are all labelled cheaters. Together they hold only 0.55 expected pros, and none is more than 20% likely to be a pro.
    - Player 10 is the most extreme of them. They win 86% of races and draw complaints at 13× the typical rate, but they ride like a pro: top-decile technique, a sprint spread of 2.1 s, and repeat invitations at the pro rate. We retain them.
  - **Of the 1,200 riders with top-10% technique, 1,192 are retained or encouraged.**
    - The 5 we terminate are griefers in every refit. Riders walk out on them at 5–7× the typical rate, and they block up to 34× or ram up to 13.5× typical.
    - The 3 we warn are 33–46% griefer.
  - **Rough play alone gets no skilled rider sanctioned.** Of 62 skilled riders who ram or block at least 3× typical, 55 are encouraged or retained. The 7 who are sanctioned also drive riders away.
- **The mistake we make most is under-reaction.**
  - About 224 of an expected 802 cheaters go unwarned, and about 38 expected griefers are encouraged or retained.
  - Together with the griefers we only warn, under-reaction makes up 56% of our expected cost.
  - Each miss costs 6–30 points, and griefers also spoil other riders' races.
- **Review the 500 riskiest players by hand before acting.**
  - Every type has a zero-cost action, so a player's expected cost is exactly what learning their true type would save. That ranks players for review.
  - The 500 highest (4% of players) hold 38% of all expected cost; the top 1,000 hold 54%.
  - The top 500 include 150 warnings and 44 terminations, which a person should confirm before they go out. They also include 306 players we neither warn nor terminate, who hold 67 of the 224 cheaters we expect to miss.
- **If MetalMoon values fair races more than its table does:**
  - **The cheap fix is a lower warning bar.** Warning at P(cheater) ≥ 0.3 adds 0.020 points per player and catches about 56 more cheaters.
  - **The expensive fix is termination.** Even a zero-tolerance studio should terminate only when a player is more than 89% likely to be a cheater rather than a pro, because a banned pro costs 100.
  - **Erring harsh costs more than erring lenient.**
    - If the real table is the studio's, the zero-tolerance rule costs 0.92 points per player more than ours.
    - If the real table is zero-tolerance, our rule costs only 0.38 more than the zero-tolerance rule.
  - **The table itself is soft on cheaters.** MetalMoon calls cheating incompatible with its values, yet its table prices a warned cheater at zero.
- **The survey is no reason to soften.**
  - **It is weak evidence.** It is anonymous self-report, taken months before the league. Its 0.2% asked whether stealing bicycles counts; it records no admissions.
  - **The league data overrule it.** Suppose we impose the survey as a prior, making cheaters 36× rarer than our model estimates. The league data still leave 314 players more likely to be cheaters than anything else, and they justify 394 warnings.
  - **If the survey were right after all,** keeping our 726 warnings would cost 0.107 points per player more than necessary. That is the largest regret we found, and the reason we report it.
- **What would change our mind:**
  - **A "cheater" who rides like a pro:** sprints as consistent as a pro's (spread ≤ 3.4 s) and pro-level practice (≥ 18% of play time). Only 2 of 669 qualify today.
  - **A "griefer" whose early exits are mostly disconnects.** None of 470 qualify today.
  - **A cheat that raises technique as well as speed** (assumption 5). Its users would look like our pros, and nothing in the league data would expose them; that would take the studio's own cheat detection.
  - **The structure team's model disagreeing,** above all on how many pros there are.
  - **Skilled riders who block heavily while riders stay (36 riders).**
    - Of these, 24 are labelled normie and 12 pro. We retain 24 and encourage 12, mostly at moderate confidence (median top probability 0.77).
    - Player 11 is the extreme case: no component describes them, so the model calls them a normie with confidence.
    - If MetalMoon considers blocking deliveries illegitimate even when no one leaves, these riders deserve a warning instead. That is the studio's call, not the data's.
- **Limitation.** Every cost and count here is a model estimate, because we have no true types. Near boundaries the probabilities are not reliable to two decimals. That is why we report refit agreement and regret, not a single number.

## Offered to page 1 (structure): overlap, outliers and unassigned players

- **Overlap.** 698 players (6%) have no type above 0.6, and 135 have no type above 0.5.
  - 504 are torn between normie and pro.
  - 139 are torn between normie and cheater.
  - 32 are torn between normie and griefer.
  - 21 are torn between pro and cheater.
- **Unassigned.** The question requires a label for everyone, so no one is left unassigned. Instead we flag the 698 low-confidence labels and the 382 contested actions.
- **Outliers.** The 120 players with the lowest mixture density (the bottom 1%: least typical of any component) are mostly griefers (53) and normies (45).
  - **They are not low-confidence.** 58% have a top probability of at least 0.99, against 49% overall.
  - 51 of them are terminated (43%, against 4% overall).
- **Low density and low confidence are different things.** Player 11 is in the lowest 3% of density, yet every refit labels them normie (averaged probability 0.93).
