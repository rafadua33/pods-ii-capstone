# Q5 page 1: Who is riding in Port Vélo?

> Notes for the merge (delete before submission):
>
> - This is page 1's one-page text: four blocks, each the structure half of the shared Q5 heading, to sit **before** page 2's "(decisions)" block under one D/Y/F/A set (layout 3a, agreed).
> - Figure: `figures/q5_structure_projections.png` (two panels). No table.
> - Word counts (headings excluded; whitespace-separated words): D 130, Y 167, F 134 + caption 35, A 66. Caps: 130, 170, 150 + 40, 80.
> - Every number is listed in "Numbers used" at the end, with its file and key. Delete that table at merge.
> - Two course citations are unverified against the slides: t-SNE (lecture 18) and bootstrap (lectures 6 and 13). Please confirm before submission.

## D: What we did (structure)

- **Seven axes from the 40 League measures:**
  - technique: mean z-score of slalom, navigation, braking accuracy and clean laps (z-scoring: lecture 16, slide 25);
  - speed residual: sprint speed beyond a robust quadratic in technique (polynomial fit: lecture 7);
  - contact, blocking, voluntary exits (early exits minus disconnects) and commendations, as rates smoothed with 31 encounters or 6 lobbies at the league rate, then logged;
  - inconsistency: log sprint spread.
- **Model.** A full-covariance Gaussian mixture, averaged over 20 bootstrap refits (lectures 6 and 13). Components: the fewest, from BIC's choice up, whose fit and at least 15 refits name all four types.
- **Naming.** Each component's median player decides its type: griefer, then cheater, then pro (top-10% technique), else normie.
- **How we checked.** PCA vs t-SNE, k-means vs DBSCAN, two smoothing strengths, an independent mixture.

## Y: Why we did it this way (structure)

- **Rates, not counts.** On the 40 raw measures, the first principal component is volume (44% of variance), and k-means sorts players by hours played (12 to 58).
- **Log rates.** Blocking skewness is 14.5 raw, 4.7 square-rooted, 0.9 logged. On the original scale, square root fits worse by 1,195 BIC points and no transform by 4,078.
- **Voluntary exits only.** Disconnects rise from 4% to 37% of early exits across latency deciles.
- **Seven components.** BIC (a fit score penalising size) prefers 4. With 4 or 5, no group reaches pro-level technique; with 6, 8 of 20 refits lose it.
- **A mixture, not k-means.** The cost rule needs probabilities; k-means gives hard labels, and its cheater cluster is only 52% cheaters.
- **DBSCAN only flags outliers.** Its outlier count swings from 1,174 to 16 as eps goes from 1.2 to 2.0.
- **t-SNE over PCA.** Speed residual sits on the third principal component (lectures 16–17), so in 2-D PCA only 14% of a cheater's neighbours are cheaters; in t-SNE, 83% (lecture 18).

## F: What we found (structure)

- **Cheaters and griefers are separate groups.** In every refit, the cheater component is at least 3.3 SD faster than its technique predicts; no other exceeds 0.34. Griefer components drive riders away at least 3.6× as often as typical; no other exceeds 1.5×. DBSCAN's only dense group besides the main body is 61 griefers.
- **Expected players:** 8,673 normies, 1,824 pros, 930 cheaters, 573 griefers.
- **Overlap.** 777 players have no type above 0.6; 504 of them are torn between normie and pro.
- **Outliers are not doubtful players.** DBSCAN flags 403 (eps 1.44): 249 griefers, 82 cheaters, 48 normies, 24 pros. 88% of them have a type above 0.9, against 71% of all players.
- **Independent checks agree.** A separately built mixture matches 97.6% of labels and 96.6% of actions. Doubled or token smoothing matches 95.5% and 93.3%.

*Figure: the seven axes in two dimensions, coloured by most likely type. What to look for: t-SNE separates the cheater tail and griefer islands that PCA piles onto normies; ringed outliers sit at their extremes.*

## A: Our answer (structure)

**All four types are in the league. Cheaters and griefers are distinct groups, set apart by wide empty gaps. Pros are the top of a skill continuum, not a separate cluster: the mixture shows a pro group only from 7 components on, and the count (1,746 most likely, 1,824 expected) is a cut on that continuum.** Most players are clear-cut: 71% have a type above 0.9.

## Numbers used

| Number as written | Block | File | Key or column |
|---|---|---|---|
| 40 (measures) | D | spec p.5; `q5_structure.json` | `raw_pc1_top_loadings` note; `n_players` context |
| seven (axes) | D | `q5_structure.json` | `shared_axes` (length 7) |
| 31 encounters, 6 lobbies | D | `q5_structure.json` | `shared_smoothing_pseudo_exposure` |
| 20 bootstrap refits; at least 15 refits | D | `q5_structure_provisional.json` | `bag.refits` = 20; `k_rule` ("at most 5 of 20" lose a type) |
| top-10% technique | D | `q5_structure_provisional.json` | `components[].reason` ("in the top 10%") |
| 44% | Y | `q5_structure.json` | `raw_pc1_var` = 0.444 |
| 12 to 58 (hours) | Y | `q5_structure.json` | `raw_kmeans_cluster_median_hours` = [12.4, …, 58.0] |
| 14.5, 4.7, 0.9 (blocking skewness) | Y | `q5_transform_check.json` | `variants[].rate_skewness.blocked` (no transform / square root / log) |
| 1,195; 4,078 | Y | `q5_transform_check.json` | `variants[].delta_bic_vs_best_variant` (square root, all four; no transform) |
| 4% to 37% | Y | `q5_decisions.json` | `checks.latency_deciles[0 / 9].disconnect_share_of_exits` = 0.044 / 0.369 |
| 4 (BIC prefers) | Y | `q5_structure_provisional.json` | `bic_best_k` |
| 4 or 5 no pro; 6: 8 of 20 refits | Y | `q5_structure_provisional.json` | `k_rejected["4"]`, `["5"]`, `["6"]` ("8/20 refits lost a type") |
| 52% | Y | `q5_structure.json` | `kmeans4_cheater_cluster.cheater_share_of_cluster` = 0.516 |
| 1,174 to 16; 1.2 to 2.0 | Y | `q5_structure.json` | `dbscan.noise_range_over_grid`, `dbscan.eps_range_over_grid` |
| third principal component | Y | `q5_structure.json` | `speed_residual_main_pc` = 3 |
| 14%; 83% | Y | `q5_structure.json` | `neighbour_purity_pca.cheater` = 0.137; `neighbour_purity_tsne30.cheater` = 0.83 |
| 3.3 SD; 0.34 | F | `q5_decisions.json` | `stability.mapping_margins_over_refits.cheater_speed_residual_inside_min` = 3.27, `…_outside_max` = 0.34 |
| 3.6×; 1.5× | F | `q5_decisions.json` | `…griefer_exit_ratio_inside_min` = 3.61, `…griefer_exit_ratio_outside_max` = 1.49 |
| 61 griefers | F | `q5_structure.json` | `dbscan.smaller_clusters["1"]` (61 players, all griefer) |
| 8,673 / 1,824 / 930 / 573 | F | `q5_decisions.json` | `expected_type_counts` |
| 777; 504 | F | `q5_decisions.json` | `label_confidence.top_p_below_0.6`; `overlap_and_outliers.overlap_pairs["normie / pro"]` |
| 403; eps 1.44 | F | `q5_structure.json` | `dbscan.n_noise`, `dbscan.eps` |
| 249, 82, 48, 24 | F | `q5_structure.json` | `dbscan.noise_by_shared_label` |
| 88%; 71% | F, A | `q5_structure.json` | `dbscan.outliers_top_p_at_least_0_9` = 0.878; `dbscan.all_players_top_p_at_least_0_9` = 0.709 |
| 97.6%; 96.6% | F | `q5_crosscheck_summary.json` | `label_agreement` = 0.9757; `action_agreement` = 0.9656 |
| 95.5%; 93.3% | F | `q5_structure.json` | `smoothing_check.doubled.agree_shared_bagged` = 0.955; `.token.…` = 0.933 |
| 7 (components) | A | `q5_structure_provisional.json` | `chosen_k` |
| 1,746; 1,824 | A | `q5_decisions.json` | `label_counts.pro`; `expected_type_counts.pro` |
