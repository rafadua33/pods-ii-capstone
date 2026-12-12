# Question 5: Who is riding, and who gets a warning?

## D: What did we do?

From the 40 league measures, we built seven axes: technique (slalom, navigation, braking accuracy and clean laps), speed residual (SDs faster than a robust quadratic in technique predicts), sprint inconsistency, and smoothed, logged rates of collisions, blocking, voluntary exits and commendations. We fitted Gaussian mixtures and kept seven components, the fewest for which at least 15 of 20 bootstrap refits found all four types, and checked the result with PCA, t-SNE, k-means, DBSCAN, a second mixture and alternative fits.

Each component took its median player's type: griefer if other riders quit its races early and it collided or blocked at least three times the typical rate; otherwise cheater if its speed residual reached 2 SD; otherwise pro if its technique was in the top 10%; otherwise normie. Summing components and averaging the 20 refits gives each player's type probabilities; the label is the most likely type, and the action a minimizes expected cost under the cost table c:

@@EQ_EXPECTED_COST@@

## Y: Why did we do it this way?

Raw measures mostly record volume: PC1 explains 44% of their variance, and k-means on them sorts players by hours played. Rates remove that volume and logs tame the skew. We define cheating as speed that skill cannot explain, using a curve because a straight line would make gifted pros look too fast. Complaints, practice, wins and repeat invitations stay out of the model so they can test it; acting on complaints alone would triple our cost.

A mixture gives the probabilities the cost rule needs; k-means gives only hard labels. DBSCAN's outlier count swings from 1,174 to 16 as eps moves from 1.2 to 2.0, so it only flags outliers. BIC preferred four components, none skilled enough to be pros, so we read pros as the top of a skill scale. Tilting labels toward rare types, which macro F1 rewards, would change 151 labels for a 0.001 gain.

The lopsided costs set the cutoffs (Figure 1). A wasted perk costs 1 point but an unperked pro 4, so a 20% chance of being a pro earns the perk. Warning a pro costs 18 against 4 for encouraging them, while an encouraged cheater costs only 6, so a possible pro is warned only above 70% cheater. Warning beats banning for every type except griefers, so nobody is banned for cheating alone, and 766 players get an action other than their label's (Figure 1, right). Warning everyone at least 30% likely to cheat would reach about 71 more cheaters but also 77 normies and 28 pros, for 0.029 more points per player.

![q5_decisions_rule.png|3300|1200|4.83](Figure 1: Cheapest action by doubt (left) and by label (right))

## F: What did we find?

In PCA (Figure 2, left), speed beyond technique lies only on the third component, so just 14% of a cheater's 15 nearest neighbours are cheaters. In t-SNE (right), which keeps neighbourhoods rather than distances, 83% are (84% at perplexity 50); its gaps and island sizes mean nothing.

![q5_structure_projections.png|1688|1057|3.23](Figure 2: PCA (left) and t-SNE (right) of the seven axes)

In league measures, normies fill three components that differ in skill and pros one, with the best technique and steadiest sprints. The median cheater has ordinary slalom (63.7; league 63.0) yet outsprints the median pro (71.1 against 73.5 s). Griefers fill two: rammers (1.48 collisions per encounter) and blockers (1.70 blocked deliveries per lobby), against at most 0.27 elsewhere.

Labels give 8,981 normies, 1,746 pros, 760 cheaters and 513 griefers. Most are confident: 88% keep their label in all 20 refits, and the second mixture agrees on 97.6%. Doubt sits mostly between normie and pro (504 of the 777 players with no type above 0.6), where mistakes cost least, and 88% of DBSCAN's 403 outliers still have one type above 0.9. In Table 1, player 5 is a clear cheater; players 4 and 8, marked in Figure 1, are doubtful, but the share of refits choosing the same action shows that only player 8's doubt changes what we do.

<!-- widths: 400,1440,1950,760,1000,680,3130 -->
| # | Case | P(normie / pro / cheater / griefer) | Label | Action | Same action | Why |
|---|---|---|---|---|---|---|
| 4 | normie or pro | 0.47 / 0.50 / 0.03 / 0.00 | pro | retain | 100% | label splits (55%), action does not |
| 5 | clear cheater | 0.00 / 0.00 / 1.00 / 0.00 | cheater | warn | 100% | slalom 49 but a 72 s sprint |
| 8 | normie or griefer | 0.49 / 0.00 / 0.00 / 0.51 | griefer | warn | 70% | a ban needs 71% griefer |

*Table 1: Example players*

Measures the model never saw agree with these labels. Cheaters win as often as pros (median 0.35 against 0.32), but other riders invite them back less often (0.080 against 0.121 per encounter) and they practise like normies (7%, against 16% for pros). Complaints barely separate cheaters from pros (AUC 0.58, where 0.5 is chance), as gifted riders draw them too, but they do pick out griefers from normies (0.96).

## A: How do we answer the question?

**All four types are present, but not as four separate clusters: griefers form their own groups, cheaters a band of unexplained speed and pros the top of a skill scale.** **We recommend warning 826 players (722 for unexplained speed, 104 for possible griefing), terminating the 459 clear griefers, giving the perk to 2,331 likely or possible pros and encouraging the other 8,384.** Under each alternative fit we tried, even one with only 1,443 pros, our plan costs at most 0.046 points more per player than that fit's best rule. We expect to ban no pros, the costliest mistake, not even a gifted rider with 16 times the usual complaints.

Under-reaction worries us most, at 63% of our expected 0.58 points per player: about 286 of an expected 930 cheaters go unwarned. The true count may be higher, since a cheat that also raised technique would pass as skill. We would change our minds if many "cheaters" rode like pros, with steady sprints (a spread of at most 3.7 s) and pro-level practice (at least 16%); only 4 of 760 do.
