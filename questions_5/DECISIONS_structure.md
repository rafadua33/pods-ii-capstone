# Q5 page 1 (workstream C): design decision log

Current version: v3 (2026-12-10), on the **shared model** (D's `league_axes.py` and `provisional_posteriors.py`).

Each decision lists what we chose, the alternative, why, and the evidence. Evidence is given as a file and key; `q5_structure.json` is C's, the others are D's. The history at the end says how we got here. That history is the honest "what failed" story for the video.

## Roles

- **The shared model is the one both pages report.** D wrote it; C reviewed it, reproduced it and runs page 1's analyses on it.
- **C's own mixture is an independent cross-check.** It has its own axes (`league_features.py`), its own k rule and its own mapping rule.

## C1. League data only; rates, not counts

- **Choice:** seven axes built from the 40 League measures:
  - technique;
  - speed residual;
  - contact, blocking, voluntary exits and commendations, as smoothed, logged rates;
  - inconsistency.
- **Alternative:** cluster the 40 raw measures.
- **Why:** raw counts measure *how much*, not *what kind*.
  - PC1 of the raw measures is 44% of the variance and is volume (`raw_pc1_var`, `raw_pc1_top_loadings`).
  - Raw k-means sorts players by hours played: medians of 12.4 to 58.0 h (`raw_kmeans_cluster_median_hours`).
  - Raw k-means agrees with the shared types at an ARI of only 0.076 (`raw_kmeans_ari_vs_shared`).
- **Data rule:** a test (`test_league_only`) fails if any C file names another data file.

## C2. Smoothing, log and voluntary exits

- **Smoothing.** Every rate gets a pseudo-exposure at the league's average rate: 31 encounters or 6 lobbies, the 5th percentile of each (`shared_smoothing_pseudo_exposure`).
  - A player seen 3 times is not judged like one seen 300 times.
  - Smoothing also keeps every rate above zero, so the log is defined.
- **Log, not square root or nothing.** Rates have long tails: blocking skewness is 14.5 raw, 4.7 square-rooted and 0.9 logged.
  - Scored on the original rate scale (a Box-Cox-style Jacobian correction), square root is 1,195 BIC worse and no transform 4,078 worse (D's `q5_transform_check.json`).
  - C checked that the correction includes the z-scoring term.
- **Voluntary exits** = early exits − disconnects. Disconnects rise from 4% to 37% of exits across latency deciles (D's `checks.latency_deciles`).
- **Robustness:** rebuilding the shared axes with doubled smoothing (62/12) or token smoothing (2/0.3) keeps all four types. Labels agree with the shared ones at 95.5% and 93.3% (`smoothing_check`).

## C3. Speed residual: a robust quadratic, not a straight line

- **Choice:** sprint speed minus a quadratic in technique, refitted without points more than 2.5 SD away.
- **Why:** a straight line gives the top technique decile +0.18 SD of unearned speed and pushes gifted pros toward the cheater pattern.
- **History:** C reproduced D's decile evidence independently in round 2.
- **Where it shows:** speed residual sits almost alone on PC3 of the shared axes (loading 0.93; `shared_pca_loadings_pc1_pc3`, `speed_residual_main_pc`).

## C4. Model and number of components

- **Choice:** a full-covariance Gaussian mixture, with probabilities averaged over 20 bootstrap refits.
- **The k rule:** start at BIC's choice and take the smallest k whose fit names all four types and whose bag loses a type in at most 5 of 20 refits.
- **Why not BIC alone:** BIC prefers k = 4.
  - At 4 and 5, no component reaches pro-level technique.
  - At 6, 8 of 20 refits lose the pro group.
  - So k = 7 (D's `q5_structure_provisional.json`: `bic_best_k`, `k_rejected`, `chosen_k`).
- **Reading:** pros are the top of a skill continuum, a shoulder rather than an island.

## C5. Naming components

- Each component's median player decides its type, in this order: griefer, then cheater, then pro, else normie.
  - **Griefer:** voluntary exits ≥ 3× typical *and* contact or blocking ≥ 3× typical.
  - **Cheater:** speed residual ≥ 2 SD.
  - **Pro:** technique at least the top-10% cutoff.
- **The gaps are wide for the misconduct types** (D's `stability.mapping_margins_over_refits`). In every refit:
  - the cheater component is ≥ 3.3 SD fast, while no other component exceeds 0.34;
  - griefer components are ≥ 3.6× typical on exits, while no other exceeds 1.5×.
- **The pro rule is the one that binds.** The weakest pro component in any refit sits only 0.04 above its cutoff.

## C6. Why a mixture, not k-means; DBSCAN only for outliers

- **k-means:** it gives hard labels only, but the expected-cost rule needs probabilities. Its clusters are also impure:
  - at k = 4, the cheater cluster is 730 cheaters with 676 normies (52%);
  - at k = 7, 72%;
  - ARI with the shared labels is 0.28 at k = 4 (`kmeans4_*`, `kmeans7_*`, `kmeans_vs_shared.csv`).
- **DBSCAN:** min_samples = 14 (2 × 7 axes), eps = 1.44 at the knee of the 14th-neighbour distances (`dbscan`).
  - It finds the main body plus **one** dense cluster of 61 griefers, all rammers (contact +4.6 SD).
  - Nowhere else is there a density gap, so it cannot separate pros from normies.
  - Its outlier count swings from 1,174 to 16 as eps goes from 1.2 to 2.0 (`dbscan_grid.csv`). So the count is a setting, and DBSCAN's only job is the outlier flag.
  - Out-of-course methods: Gaussian mixture, BIC, k-means and DBSCAN. Each is justified in one clause on page 1.

## C7. Projection: t-SNE over PCA

- **PCA on the shared axes:** PC1 34%, PC2 22% of variance.
  - The cheater signal is on PC3, so in the 2-D PCA picture only 14% of a cheater's 15 nearest neighbours are cheaters.
- **t-SNE (perplexity 30):** 83%; perplexity 50 gives the same picture (`neighbour_purity_*`).
- **Caveat we state:** t-SNE distances and blob sizes mean nothing; only "who sits next to whom" does.
- **Figure:** `figures/q5_structure_projections.png`.

## C8. Overlap, confidence and outliers

- **Overlap:** 777 players have no type above 0.6; 504 of them are torn between normie and pro (D's `label_confidence`, `overlap_pairs`).
- **We do not say "unassigned".** Every player gets a label on page 2; low confidence is flagged instead.
- **Outliers:** 403 DBSCAN noise points: 249 griefers, 82 cheaters, 48 normies, 24 pros.
  - **An outlier is not a doubtful player:** 88% of outliers have a type above 0.9, against 71% of all players.
- **The file:** `output/q5_outliers.csv` (`player_id, dbscan_cluster, is_outlier`). Page 2 takes its example 13 from it: PV561990, with a 57-second median sprint and below-average technique.

## C9. The independent cross-check

- **What it is:** C's own mixture (`league_features.py`).
  - Its own smoothing (20/3) and median-only speed.
  - Mapping on component *means* at +1 SD.
  - Its own k rule: the smallest k from BIC's 4 up whose fits under seeds 112, 113 and 114 all name four types.
- **Its k is a knife edge.** At k = 5, the most skilled component sits at technique 0.90–1.28 across the three seeds, straddling the +1 SD cutoff. So k = 6 (`crosscheck.k_rule_trace`).
- **Agreement with the shared model:** 97.6% of labels, 96.6% of actions.
  - It calls 105 shared normies pros.
  - Regret is 0.058 if the cross-check is right, 0.049 if the shared model is (`q5_crosscheck_summary.json`).

## History: what changed and why (v1 → v3)

1. **v1 (C alone, 9 axes).** The axes included practice share, reports and invites. BIC said 4 with no pros; C used k = 5, giving about 16% pros.
   - Smoothing found a real artefact: with almost no smoothing, zero-report players split off.
2. **v2 (after D's notes).** Practice, reports, invites, wins, latency and bakery visits were taken out of the axes, so they could serve as outside checks. That avoids assuming the Racing head's answer, and avoids letting allegations define cheaters.
   - The speed fit became a robust quadratic.
   - C's k = 5 pro group became 26%: the knife edge.
3. **v3 (shared model).** One model for both pages; C's mixture became the cross-check, with a stability gate.
   - D found that log rates fit much better than square root.
   - Under log, BIC still finds no pros, so the "smallest stable k" rule gives 7.
