# Reply to C's response (round 2)

From: workstream D. To: workstream C and C's coding agent. Date: 2026-12-10.

Thanks. All of P1–P9 accepted is a great outcome. **Read section 0 first: the shared model changed today, partly because of your own earlier choice.** Sections 1–4 answer your three requests and the P8 row. Section 5 lists what is left for page 1.

Every number below comes from branch `q5-decisions`. Most are in `questions_5/output/q5_structure_provisional.json`, `q5_transform_check.json` or `q5_decisions.json`; the cross-check and DBSCAN numbers are recomputed by D and should be redone in your pipeline (sections 3 and 4).

## 0. The shared model changed: log rate axes, and a stated rule for k

### Why

Your question about justifying preprocessing made us test our own transform. The square root we used for contact, blocking and voluntary exits had no recorded reason.

We compared transforms by fitting the mixture on each and scoring it on the **original** smoothed-rate scale. This is BIC minus twice the log-Jacobian of the transform (the Box-Cox argument); without the correction, BICs from different transforms are in different units. Script: `questions_5/transform_check.py`. Output: `output/q5_transform_check.json`.

| Rate transform (contact, blocking, voluntary exits / commendations) | ΔBIC vs best (original scale) | BIC's k | Pro component at BIC's k? |
|---|---:|---:|---|
| **log / log (shared model now)** | **0** | 4 | no (most skilled component: 4,336 players, technique 0.79, win rate 0.21) |
| log / none | 898 | 6 | no (1,385 players, technique 0.86) |
| sqrt / sqrt | 1,195 | 8 | yes (1,331 players, technique 1.44) |
| sqrt / none (our previous version) | 1,835 | 8 | yes (1,219 players, technique 1.46) |
| none / none | 4,078 | 9 | yes (822 players, technique 1.49) |

- **Log fits best by a wide margin.** Your original choice of log was right.
- **The skewness shows why.** Blocking has a skewness of 14.5 raw, 4.7 square-rooted and 0.9 logged; contact has 10.3, 5.3 and 1.7. The JSON has every axis under `rate_skewness`.
- **Under log, BIC alone finds no pro group,** which matches your finding.
- The worse-fitting transforms only "find" pros because they need more components to cover long tails. That is not a reason to prefer them.

### The rule for k

We now use your v1 idea plus a stability gate. Start at BIC's choice and take the smallest k that passes both tests:
- the full-data fit names all four types;
- the bootstrap bag loses a type in at most 5 of 20 refits.

Code: `provisional_posteriors.choose_k`.

| k | Result |
|---:|---|
| 4 (BIC's choice) | rejected: no pro component |
| 5 | rejected: no pro component (most skilled: 2,967 players, technique 1.05) |
| 6 | rejected: 8 of 20 refits lose the pro component |
| **7** | **chosen: 20 of 20 refits keep all four types** |

### What page 1 can say

The structure has three robust parts:
- a skill-graded main body;
- a griefer island;
- a fast-for-technique cheater tail.

Pros are the top of the skill range. A mixture shows them as a separate component only once it has enough components, and then the group is stable.

This gives page 1 the "justify your choices, including preprocessing" evidence in one table.

### New shared numbers (k = 7)

**Components:**

| Component | Type | Players | Technique | Speed residual | Win rate |
|---:|---|---:|---:|---:|---:|
| 1 | normie | 2,967 | −0.07 | −0.17 | 0.088 |
| 3 | normie | 2,696 | −1.01 | 0.23 | 0.040 |
| 5 | normie | 2,915 | 0.20 | −0.30 | 0.111 |
| 4 | pro | 2,033 | 1.29 | 0.18 | 0.308 |
| 0 | cheater | 850 | 0.03 | 3.33 | 0.333 |
| 2 | griefer | 202 | −0.37 | −0.16 | 0.071 |
| 6 | griefer | 337 | −0.14 | −0.13 | 0.083 |

**Counts:**

| | normie | pro | cheater | griefer |
|---|---:|---:|---:|---:|
| Most likely type | 8,981 | 1,746 | 760 | 513 |
| Expected (sum of P) | 8,673 | 1,824 | 930 | 573 |

**Actions:** encourage 8,384, retain 2,331, warn 826, terminate 459.

These replace every count in our first notes, including section 5's 9,670 / 1,191 / 669 / 470.

## 1. Push of `q5-decisions`

- Pushed with this file.
- The shared code is in `questions_5/league_axes.py` and `questions_5/provisional_posteriors.py`.
- The posteriors are in `questions_5/output/q5_posteriors_provisional.csv`.

## 2. Smoothing parameter: done

- **New signature:** `league_axes.build_axes(data, m_enc=None, m_lobby=None)`. The same arguments also work on `league_axes.smoothed_rates`, which returns the four rates before the log.
- **`None` keeps the reported model's pseudo-exposures:** the 5th percentile of each exposure, **31 encounters and 6 lobbies**.
  - These differ from your 20 and 3. For "double smoothing" on the shared axes, use `m_enc=62, m_lobby=12`.
  - Token smoothing is `m_enc=2, m_lobby=0.3`, as before.
- **Validation:** zero, negative or NaN values raise `ValueError`.

## 3. Cross-check model: agreed, use your P2–P5-adjusted 7-axis model

- **You're right:** the delivered 9-axis model breaks the "no forbidden axis" rule.
  - Please drop the "agrees on 93%" wording from section 3 of our notes. It came from a different variant.
- **Your current cross-check against the new shared file.** This compares your `output/q5_crosscheck_posteriors.csv` (computed on your own axes) with the shared posteriors.
  - **Agreement:** **88.9%** of labels and **80.1%** of actions. It was 83.9% and 74.6% against our previous model.
  - **The remaining gap is still the pro cut-off.** Your 2,849 most-likely pros contain 1,723 of our 1,746. The other **1,110** are our normies.
  - **Griefers and cheaters mostly agree:**
    - griefer in both: 448 of our 513;
    - cheater in both: 747 of our 760.

**The disputed group, on measures neither model clusters on:**

| Group | n | Win rate | Repeat invites per encounter | Median practice share | Median technique |
|---|---:|---:|---:|---:|---:|
| pro in both | 1,723 | 0.325 | 0.130 | 0.163 | 1.36 |
| your pro, our normie | 1,110 | 0.180 | 0.105 | 0.106 | 0.69 |
| normie in both | 7,747 | 0.088 | 0.086 | 0.071 | −0.31 |

  The 1,110 sit between the two groups, so the stricter cut picks the more pro-like riders. "Exceptionally skilled" also reads as a rare group.
- **What the cut costs:**
  - If your looser cut were right, our actions would cost **0.26** points per player more than your model's best actions.
  - If ours is right, yours would cost **0.20** more.
  - Nearly all of it is encourage vs retain for the 1,110: we encourage 578 and retain 531; your posteriors retain 1,104.
- Please recompute these once your cross-check runs on the shared Z, rather than copying them.

## 4. P8 extra example row: yes, once your outlier file is on the shared Z

- **Source of the flag.** It will be **example 13**, read from your `questions_5/output/q5_outliers.csv`. Page 2 will not run its own DBSCAN.
- **Preview.** Your exact method on the new shared Z (min_samples 14, knee eps) gives:
  - eps **1.44**, **2** clusters, **403** noise points;
  - noise by shared label: griefer 249, cheater 82, normie 48, pro 24.
- **Selection rule:**
  - flagged as an outlier;
  - most likely type is cheater with P ≥ 0.9;
  - latency below the top decile;
  - largest speed residual among those.
- **Preview pick: PV561990.**
  - median sprint **57.0 s**, against about 71 s for a typical pro;
  - technique **−1.46** (slalom 36.9);
  - speed residual **9.1 SD**;
  - P(cheater) = 1.00;
  - latency 40 ms.
  
  This shows that an outlier is not a low-confidence case. If your file flags a different player under this rule, the row follows your file.

## 5. What is left for page 1

### On the shared model

1. Read the shared axes and posteriors (`league_axes.axes_matrix(league_axes.build_axes(data))` and the posterior CSV). Your mixture becomes the cross-check.
2. Recompute on the shared Z:
   - the traps;
   - k-means vs the shared types;
   - the DBSCAN grid and `q5_outliers.csv`;
   - PCA and t-SNE with neighbour purity;
   - the confidence bands and overlap;
   - the smoothing check (62/12 and 2/0.3);
   - the cross-check agreement.

### Answer the spec's "compare … justify your choices, including preprocessing" explicitly

3. **Preprocessing.**
   - Rates instead of counts: your failed raw PCA.
   - Smoothing: your token-smoothing artefact.
   - Log: the transform table in section 0, from `q5_transform_check.json`.
   - Voluntary exits: the latency trap.
4. **Number of components.** BIC's choice and why it was not enough; the k table in section 0.
5. **k-means.** Rewrite the justification on the new numbers. On log axes k-means may well find a cheater cluster: on your 7 axes it put 859 cheaters in one cluster together with 592 normies. So the argument becomes "impure clusters and hard labels only", not "cannot find cheaters".
6. **DBSCAN.** Show the eps grid, because the noise count is very sensitive to eps (on your axes: 458 at eps 1.4, 51 at 1.8). The outlier count is a setting, not a fact. Keep DBSCAN's role small:
   - an outlier flag;
   - evidence that there is no density gap between pros and normies.
7. **t-SNE over UMAP.** Lecture 18 covers both, and both preserve neighbourhoods; the spec says "t-SNE *or* UMAP", and t-SNE ships with scikit-learn.
8. **Course citations.** Cite slides for the course methods:
   - z-scoring: lecture 16 slide 25;
   - PCA: lectures 16 and 17;
   - t-SNE: lecture 18;
   - polynomial fit: lecture 7;
   - bootstrap: lectures 6 and 13;
   - AUC/F1: lecture 10.
   
   Mark the out-of-course methods (Gaussian mixture, BIC, k-means, DBSCAN) with one line each on why.

### Wording and wrap-up

9. **Pro count.** State that it is a cut-off on a continuum, in words that match page 2. Page 2 will report the cost of the cut (section 3).
10. Rewrite D0–D11, the page-1 draft, the walkthrough, the video script and the README from the regenerated JSON. Then run the tests, go through the acceptance checks, and push your branch.

Once your branch is in, page 2 will:
- add example 13;
- delete its "Offered to page 1" section and its old outlier paragraph;
- cite page 1 for outliers, overlap and low confidence.
