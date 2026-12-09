# Q5 page 2 draft — Naming types and deciding actions (workstream D)

> Draft. Every number comes from `questions_5/output/q5_decisions.json`, made by
> `questions_5/decisions_analysis.py` on our provisional posteriors. Re-run on the structure
> team's posteriors before the final report. Merge each block under the matching Q5 heading;
> page 1 (structure) owns the clustering description.

## D — What we did
- **Two calls per player.** Each player has a probability for each type (page 1). From it we made two separate calls, because the studio scores them differently.
  - **Label:** the most likely type.
  - **Action:** the response with the lowest expected cost, Σ P(type) × cost(type, action), using the studio's table.
- **Mapping mixture components to types.** Rules stated in league measures, checked in this order:
  - **Griefer:** riders leave early by choice ≥3× as often as for a typical player, and contact or blocking is ≥3× typical.
  - **Cheater:** sprints >2 SD faster than their technique predicts.
  - **Pro:** technique in the top 10% and ≥2× the typical share of play time spent practising.
  - **Normie:** the rest.
- **How we checked:**
  - action switch points computed exactly from the cost table in code;
  - every decision re-scored under neighbouring models, 20 bootstrap refits, rare types twice or half as common, and a less confident model;
  - types compared on league measures the model never saw.

## Y — Why we did it this way
- **Cheating is speed without technique.**
  - **Pro speed:** players we call cheaters run a 69 s median sprint (pros 71 s, normies 91 s) and a 57 s best.
  - **Normie technique:** slalom 62, clean laps 76/100, braking off by 32 cm. Normies: 61, 76, 33 cm.
  - **How pros differ:** pros earn their speed with slalom 89, clean laps 92, braking within 12 cm, half the sprint spread (3.4 s vs 7.9 s) and nearly three times the share of time in practice (20% vs 7%).
- **Complaints cannot tell a pro from a cheater.** Complaints run 0.013 per encounter against pros, 0.019 against cheaters and 0.008 against normies. Gifted players attract allegations, so we used complaints only as a check.
- **Network drop-outs are not griefing.**
  - **Drop-outs rise with latency:** across latency deciles, the share of early exits that are disconnects rises from 4% to 37%.
  - **Our labels do not:** the share labelled griefer stays at 3–6%, because we count only exits riders chose.
- **Bakery visits carry no signal:** 0.29–0.31 per hour in every type.
- **Labels are not reweighted for macro F1.** Up-weighting rare types would change 108 labels and move the model-implied F1 by 0.001. Argmax is simpler and just as good here.
- **Label and action can differ, on purpose.** Player 9 is 52% cheater and 34% pro: labelled cheater, but encouraged.
  - Encouraging a cheater costs 6; warning a pro costs 18.
  - Between P(cheater) = 0.5 and 0.7, encouraging is the cheapest hedge.
- **Why not be harder on cheaters? There are two levers, and only one catches more of them.**
  - **Terminating instead of warning catches no extra cheaters.** It punishes the same players harder. Terminating every labelled cheater still misses 188 expected cheaters (ours: 198), but terminates about 8 pros and 73 normies.
  - **A lower warning bar does catch more**, at a price in innocent players. Warning everyone at P(cheater) ≥ 0.3 catches 52 more cheaters and warns 13 more pros and 70 more normies.
  - **Some cheaters cannot be caught without mass warnings.** 76 of the 198 we miss are spread over 10,204 players who are each below 10% cheater.

## F — What we found
- **Outcome.** 753 warnings, 513 terminations, 1,442 retention perks; everyone else encouraged.
- **Expected cost:** 0.37–0.50 points per player across plausible models, against 1.69–2.10 for encouraging everyone. Our rule beats "act on the label" under every model.

| Expected cost per player | Ours | Act on label | Encourage everyone |
|---|---:|---:|---:|
| Our model (k = 8) | **0.40** | 0.44 | 1.97 |
| 7 components | 0.50 | 0.55 | 2.10 |
| 9 components | 0.37 | 0.39 | 1.69 |
| Bootstrap average | 0.46 | 0.51 | 1.92 |

| Measure the model never saw (median) | Normie | Pro | Cheater | Griefer |
|---|---:|---:|---:|---:|
| Win rate | 0.09 | 0.35 | **0.36** | 0.08 |
| km per moving hour | 18.3 | 22.2 | **22.4** | 18.0 |
| Complaints per encounter | 0.004 | 0.009 | 0.014 | **0.103** |
| Repeat invites per encounter | 0.083 | 0.122 | 0.077 | **0.025** |

| Stricter alternatives (expected players, our model) | Cheaters missed | Pros warned / terminated | Normies warned / terminated | Cost, studio table | Cost, zero-tolerance table* |
|---|---:|---:|---:|---:|---:|
| Ours | 198 | 4 / 0 | 113 / 10 | **0.40** | 1.20 |
| Also warn if P(cheater) ≥ 0.3 | 146 | 17 / 0 | 183 / 10 | 0.42 | 1.19 |
| Also warn if P(cheater) ≥ 0.1 | 76 | 59 / 0 | 465 / 10 | 0.55 | 1.27 |
| Terminate every labelled cheater | 188 | 1 / 8 | 54 / 73 | 1.59 | 0.89 |
| Best rule under zero tolerance | 146 | 9 / 1 | 170 / 34 | 1.35 | **0.80** |

\*What-if, not the studio's table: cheaters cost what griefers cost (terminate 0, warn 10, encourage 24, retain 30).

- **The types are real, not artefacts of the model.** Cheaters win races and cover ground as fast as pros, which the model never saw. Riders avoid playing again with griefers.
- **Where the expected cost comes from:** mostly under-reaction, not false accusation.
  - griefers we encourage: 0.12 points per player;
  - cheaters we encourage or retain: 0.11;
  - normies we warn: 0.05.
- **Confidence.**
  - 10,727 players (89%) get the same action in all 22 refits; 355 are contested.
  - Our labels agree with refits at macro F1 0.90–0.98.
  - Doubt is concentrated at the cheap pro/normie boundary: 817 players are torn between those two, against only 60 between pro and cheater.
- *Figure: technique vs sprint time, and contact vs blocking, by label; numbered example players. What to look for: the purple cloud above the diagonal, and the two brown arms on the right.*
- *Examples table: players 1–11 with raw measures, probabilities, label, action, refit agreement.*

## A — Our answer
**Warn the 753 players whose speed their skill cannot explain. Terminate the 513 with clear griefing evidence. Give retention perks to the 1,442 likely pros. Encourage everyone else.**
- **Never terminate on suspicion of cheating.** A warning costs nothing if the player is a cheater, and doubt between pro and cheater never leads to termination.
- **A pro is terminated only if P(griefer) exceeds 0.89.** Our rule expects to terminate no pros and to warn about 4.
- **The mistake we fear most: suspending a gifted pro (100 points).** Player 10 wins 60% of races and draws complaints, yet rides like a pro, so we retain them.
- **The mistake we make most:** letting borderline griefers and cheaters off with encouragement. About 198 of an expected 796 cheaters go unwarned. Each miss costs 6–24 points, and griefers also spoil other riders' games.
- **If MetalMoon values fair races more than its own table does:**
  - **The cheap adjustment** is a lower warning bar. Warning at P(cheater) ≥ 0.3 adds 0.02 points per player and catches about 52 more cheaters.
  - **The expensive one** is termination. Even a zero-tolerance studio should terminate only when a player is at least 89% likely to be a cheater rather than a pro, because a banned pro costs 100.
  - **Erring toward harshness costs more than erring toward leniency.** The zero-tolerance rule costs 0.95 more per player under the studio's real table; our rule costs only 0.41 more under the zero-tolerance table.
  - **The table itself is soft on cheaters.** MetalMoon calls cheating incompatible with its values, yet its table prices a warned cheater at zero.
- **The survey does not change the picture.** Even if only 0.2% cheated, as the survey claims (a cheater prior 33× smaller), 448 warnings would still be warranted.
- **What would change our mind:**
  - a "cheater" whose sprints are as consistent as a pro's (spread ≤3.4 s) and who practises as much (≥20% of play time). Only 2 of 672 qualify today;
  - a "griefer" whose early exits are mostly disconnects. Only 4 of 543;
  - the structure team's model disagreeing.
- **Limitation.** Costs are model estimates; we have no true types. Near boundaries the probabilities are not reliable to two decimals, which is why we report ranges and refit agreement.
