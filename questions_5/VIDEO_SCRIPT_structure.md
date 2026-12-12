# Video script: Q5 structure (workstream C), 5 minutes

**Audience:** the MetalMoon CEO: busy, smart, not a data scientist.
**Grading:** understanding only, so **don't read this word for word.** Read it twice, then record from the cue card at the bottom.
**Story in one line:** *the raw data and the obvious clues mislead; behaviour rates reveal four types; cheaters and griefers are clear-cut, and pros are where we draw a line.*

---

### 0:00–0:30 · The problem in my own words
*(On screen: nothing, or the Q5 heading.)*

> Twelve thousand riders played the reunion league, and management suspects four kinds: ordinary players, pros, cheaters and griefers. Nobody is labelled, so my job was to find those groups from behaviour alone, and to say how sure we are about each player — because my partner turns those probabilities into warnings, perks and bans, and banning a real pro is the most expensive mistake on the table.

### 0:30–1:10 · What failed first
*(On screen: `figures/q5_structure_raw_pca_failed.png`.)*

> My first try was the textbook one: run PCA and k-means on all forty measures. The first component explained 44% of everything — and it was just volume: kilometres, hours, races. k-means sorted people into "plays 12 hours" up to "plays 58 hours". The reason is simple: a big pile of collisions can mean you're a menace, or just that you ride a lot. Counts measure *how much*. We needed *what kind*.

### 1:10–2:00 · The fix: seven behaviour axes
*(On screen: the two example players, PV600194 and PV300568.)*

> So we turned everything into rates and skill scores — collisions per encounter, blocked deliveries per lobby, how often other riders walk out on you, and a technique score from slalom, navigation, braking and clean laps. The key one is *speed residual*: how much faster you sprint than riders with your technique usually do.
>
> Look at these two players. Both sprint in about 70 seconds. One has a slalom score of 94 and stops nine centimetres from the line — that speed is earned; he's a pro. The other has a slalom of 45 and stops 37 centimetres off. Same speed, no skill to explain it: that's the cheater signature.
>
> We also kept out the clues that mislead: disconnects make up 37% of early exits for the laggiest players, so we only count exits people chose.

### 2:00–3:00 · My most consequential decision: how many groups
*(On screen: the k explanation; the BIC numbers if you have a slide.)*

> We fitted a Gaussian mixture, which gives every player a probability for each group. The standard score for choosing the number of groups, BIC, said four. But those four were griefers, cheaters, and the ordinary players cut into a better and a worse half — no pros at all. With six groups, the pro group vanished in eight of twenty resamples. Seven is the first number where it's always there.
>
> So the honest finding is: pros are real, but they're the top of a skill slope, not a separate island. Cheaters and griefers are the opposite — in every resample, the cheater group is at least 3.3 standard deviations too fast, while nobody else gets past a third of one.

### 3:00–4:00 · Seeing it, and how sure we are
*(On screen: `figures/q5_structure_projections.png`.)*

> On the left is PCA. The cheaters are buried among ordinary players — only 14% of a cheater's neighbours are cheaters — because their signal lives on the third component, which a 2-D PCA can't show. On the right, t-SNE keeps neighbourhoods: cheaters form a tail, griefers islands, pros a lobe. 83%.
>
> The ringed points are DBSCAN outliers — 403 of them. And here's what surprised me: outliers aren't the doubtful players. 88% of them are more than 90% one type. They're the extreme cases — like a rider with a 57-second sprint and below-average technique. The genuinely doubtful ones are 777 players with no type above 60%, mostly torn between ordinary and pro.

### 4:00–4:50 · Least sure, and why we still trust it
*(On screen: back to the figure, or your face.)*

> What am I least sure about? The number of pros. It's a line drawn on a continuum: we say 1,746 most likely, but another reasonable model draws it a bit differently. What reassures me is that I built a second mixture independently — different smoothing, different rules — and it agrees on 97.6% of labels and 96.6% of actions. The cheaters and griefers barely move.
>
> So: don't hunt cheaters by volume or complaints. Look for speed that skill can't explain — and be careful at the top of the skill range, because that's where your best riders live.

---

## Cue card (record from this)

1. **Problem:** 12,000 riders, 4 suspected types, no labels → probabilities for page 2. Worst mistake: banning a pro.
2. **Failed:** raw PCA, PC1 = 44% volume; k-means by hours (12 h to 58 h). Counts = how much, not what kind.
3. **Fix:** 7 rate axes; **speed residual** = faster than your technique predicts. PV600194 vs PV300568: both 70 s; slalom 94 vs 45.
4. **Lag ≠ griefing:** disconnects 4% → 37% of exits across latency deciles → voluntary exits only.
5. **Decision:** BIC = 4 groups, but no pros; k = 6 loses pros in 8 of 20 resamples; **7** is stable. Pros = top of a slope; cheaters ≥ 3.3 SD apart in every resample.
6. **Picture:** PCA hides cheaters (14%); t-SNE shows them (83%).
7. **Surprise:** 403 outliers, but 88% are confident. The doubt is the 777 below 0.6, mostly normie/pro.
8. **Least sure:** the pro count (1,746). The independent mixture agrees on 97.6% of labels and 96.6% of actions.

## Likely follow-up questions

- *"Why not just use BIC's answer?"* BIC finds the cheapest description, and at 4 groups that description has no pros. Management asked about four types, so we took the smallest number of groups that finds pros reliably (7 groups; at 6, the pro group disappears in 8 of 20 resamples).
- *"Why did k-means fail?"* It gives yes/no labels, but the cost rule needs probabilities. Its "cheater" cluster was also only 52% cheaters.
- *"Why not DBSCAN?"* It needs empty space between groups. Pros and good ordinary players blend, so it finds one body plus one small group of 61 rammer griefers. Its outlier count runs from 1,174 to 16 depending on one setting.
- *"How do you know it isn't just your model?"* An independently built mixture agrees on 97.6% of labels. Doubled or almost no smoothing still agrees on 93–96%.
- *"Did complaints or the bakery story help?"* We kept them out on purpose. Complaints hit pros almost as often as cheaters, which my partner shows on page 2.
