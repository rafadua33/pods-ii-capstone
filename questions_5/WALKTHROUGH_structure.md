# Q5 page 1, step by step (workstream C)

The story of the structure work in the order it happened, written so you can explain it without notes. Every number comes from `output/q5_structure.json` (C's file) or D's output files. The reasons behind each choice are in `DECISIONS_structure.md`.

## How to run it (from the repo root, about 3 minutes)

```bash
python questions_5/structure_workflow.py      # page-1 numbers, outliers, cross-check
python questions_5/structure_figures.py       # page-1 figure
python questions_5/structure_examples.py      # example players for the video
python -m unittest discover -s questions_5 -p "test_*.py"   # 21 tests (D's 9 + C's 12)
```

D's shared model must exist first (`python questions_5/provisional_posteriors.py`). C's code only reads its output.

## 1. The question

Management thinks four kinds of riders played the reunion league: normies, pros, cheaters and griefers.
- **There are no labels.** We have only 40 behaviour measures for 12,000 players.
- **Page 1 (us):** find what structure is really there, and how sure we are.
- **Page 2 (D):** turn that into labels and actions under the studio's cost table.
- **Shared model.** Both pages use one model, so their numbers agree.

## 2. What failed first: clustering the raw measures

- PCA on all 40 measures puts 44% of the variance on PC1, and PC1 is just volume: km, hours, points, lobbies.
- k-means on the same data sorts players by hours played (12 h to 58 h) and agrees with the final types barely better than chance (ARI 0.08).
- **Lesson:** a count is large if you are toxic *or* if you play a lot. We need rates.

## 3. Turn behaviour into seven axes

| Axis | Plain English |
|---|---|
| technique | slalom, navigation, braking accuracy, clean laps |
| speed residual | how much faster you sprint than riders with your technique |
| contact, blocking | collisions per encounter; deliveries spoiled per lobby |
| voluntary exits | riders leaving your races early, **not** counting lost connections |
| commendations | praise from other riders per encounter |
| inconsistency | spread of your own sprint times |

- **Smoothing.** Rates get 31 "average" encounters (or 6 lobbies) added, so a player seen 3 times isn't judged like one seen 300 times.
- **Log.** Rates are logged, because they have long tails: blocking skewness falls from 14.5 to 0.9. Log fits far better than square root (by 1,195 BIC points) or no transform (by 4,078).
- **Held out of the model,** so they can serve as checks: practice, reports, repeat invites, wins, latency and bakery visits.

## 4. How many groups? (the most consequential decision)

- **BIC** (fit minus a complexity penalty) prefers **4** groups. Those four are griefers, cheaters and the main population cut by skill. **No pro group.**
- **At 5,** still none. **At 6,** 8 of 20 bootstrap refits lose the pro group. **At 7,** all 20 keep it. Rule: the smallest stable k, so 7.
- **Meaning:** pros are real, but they are the **top of a skill continuum**, not a separate island. How many there are is a cut-off choice: 1,746 most likely, 1,824 expected.

## 5. Name each group by its median player

- **Rules, in order:**
  - griefer if riders walk out ≥ 3× as often *and* contact or blocking ≥ 3×;
  - cheater if ≥ 2 SD faster than technique predicts;
  - pro if in the top 10% on technique;
  - otherwise normie.
- **The misconduct gaps are huge.** In every refit:
  - the cheater group is ≥ 3.3 SD fast, while no other group exceeds 0.34;
  - griefer groups are ≥ 3.6× typical on exits, while no other group exceeds 1.5×.
- **Expected players:** 8,673 normies, 1,824 pros, 930 cheaters, 573 griefers.

## 6. Compare methods (spec: "compare … justify your choices")

- **k-means vs mixture.** k-means gives hard labels, but page 2 needs probabilities. Its clusters are also impure: its "cheater" cluster is only 52% cheaters (730 cheaters with 676 normies).
- **DBSCAN.**
  - It finds one big dense body plus one small dense group: 61 griefers, all rammers.
  - There is no empty space between pros and normies, so it can't separate them.
  - Its outlier count swings from 1,174 to 16 with its setting, so we use it only as an **outlier flag**.
- **PCA vs t-SNE.**
  - The cheater signal sits on PCA's third component, so a 2-D PCA picture hides cheaters among normies: only 14% of a cheater's neighbours are cheaters.
  - t-SNE keeps neighbourhoods: 83%.
  - (Read t-SNE for who sits next to whom, not for distances.)

## 7. How sure are we?

- **Confidence.** 71% of players have a type above 0.9. 777 have none above 0.6, and 504 of those are torn between normie and pro.
- **Outliers.**
  - DBSCAN flags 403: 249 griefers, 82 cheaters, 48 normies, 24 pros.
  - 88% of outliers have a type above 0.9, so **an outlier is not a doubtful player**. It is an extreme one.
- **Smoothing.** Doubled or almost no smoothing still finds all four types, with labels 95.5% and 93.3% the same.
- **Independent cross-check.** C's own separately built mixture agrees on 97.6% of labels and 96.6% of actions.

## Players to talk about (`output/structure_examples.csv`; page 2's numbered examples are separate)

| Player | P(normie / pro / cheater / griefer) | What you see |
|---|---|---|
| PV600194, clear pro | 0.01 / 0.99 / 0.00 / 0.00 | sprint 70.2 s, slalom 93.7, stops 9.5 cm from the line, 580 practice minutes |
| PV300568, clear cheater | 0.00 / 0.00 / 1.00 / 0.00 | sprint 70.1 s (as fast as the pro), but slalom 45.1 and stops 36.9 cm off |
| PV753572, pro or cheater? | 0.20 / 0.43 / 0.37 / 0.00 | sprint 72.4 s, slalom 73.6: good, not elite |
| PV516223, laggy normie | 0.99 / 0.01 / 0.00 / 0.00 | 13 of 39 opponents left early, but 10 of those were disconnects at 258 ms latency |
| PV561990, outlier (page 2's example 13) | cheater 1.00 | median sprint 57 s with technique −1.46: extreme, not doubtful |

## Practice questions (answer out loud first)

1. **Why did clustering the raw data fail?** PC1 (44%) is volume; counts mix "how toxic" with "how much".
2. **What is speed residual?** How much faster you sprint than riders with your technique usually do.
3. **Why 7 groups when BIC said 4?** With fewer, there is no pro group or it isn't stable; pros are a shoulder at the top of the skill range.
4. **Why not k-means? Why not DBSCAN?** k-means: hard labels, impure (52% cheaters). DBSCAN: no density gap between pros and normies, and its outlier count depends on its setting.
5. **Is an outlier someone we're unsure about?** No: 88% of outliers are over 90% one type. They are extreme cases.
6. **How do you know it isn't just your model?** An independently built mixture agrees on 97.6% of labels, and doubled or token smoothing still agrees at 93–96%.
7. **Least sure about?** The number of pros. It's a cut on a continuum, and on page 2 D shows the cut barely changes the cost.
