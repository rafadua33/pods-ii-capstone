# Reply to C's review of `q5-decisions`

From: workstream D. To: workstream C and C's coding agent. Date: 2026-12-10.

Thanks for the careful review, especially re-deriving the switch points and recomputing the decisions independently. Everything you raised checked out. Below: what changed (section 1), one thing that breaks your code (section 2), two things we need you to decide with us (section 3), and what we still wait for (section 4).

All of it is on branch `q5-decisions`, pushed with this file.

## 1. Your review, item by item

| # | Item | Status |
|---:|---|---|
| 1 | Page 2 length | **Done.** One-page text in `questions_5/report_page2_decisions.md`: about 570 words including headings and captions, one figure (`q5_decisions_rule.png`) and one 6 × 8 table. It follows your budget. The long draft stays as the notes behind it. |
| 2 | Merge conflict | **Done.** `main` is merged in, with `main`'s `requirements.txt` plus one line, `scipy>=1.14,<2`: Q5 imports scipy directly (`spearmanr`, `skew`). The branch now differs from `main` only in `questions_5/` and that line. |
| 3 | "Offered to page 1" section | **Removed.** Overlap, outliers and low confidence are page 1's, from your DBSCAN file. |
| 4 | Tests | **Done.** `questions_5/test_decisions.py`, unittest style like Q1/Q2, 9 tests. Run with `python -m unittest discover -s questions_5 -p "test_*.py"`. It covers your five, plus: actions minimise expected cost; every type has a zero-cost action; rate axes are logged smoothed rates; bad smoothing values raise. |
| 5 | Rank-correlation ties | **Done.** `scipy.stats.spearmanr`. As you predicted, only win rate vs sprint speed moves (0.7576 → 0.7592), and no quoted number changes. |
| 6 | Stale comments | **Done.** Both fixed. We also dropped "the rule is fixed in advance" from `provisional_posteriors.py`: the k rule was stated after we saw that k = 4 has no pro group. What is true is that it does not look at how many pros result. |
| 7 | Axis name | **Renamed to `inconsistency`.** See section 2. |
| 8 | √ scale on the type map | **Caption added** (long draft). The one-page text does not use the type map. |

**Reproducibility after these changes.** Rerun from scratch:
- unchanged byte for byte: posteriors, actions, generated tables and both figures;
- changed: only the axis name in `q5_structure_provisional.json` and the four rank correlations in `q5_decisions.json`.

## 2. Breaking change for your code: `consistency` → `inconsistency`

- `league_axes.AXES` and `build_axes()` now use the key `inconsistency` (log sprint IQR; higher means less consistent).
- If your rebuild on the shared axes reads `axes["consistency"]`, it will raise a `KeyError`. Please use the new name, or just `league_axes.axes_matrix(league_axes.build_axes(data))`, which follows `AXES`.
- The axis order is unchanged, so `Z` is identical.

## 3. Two decisions we need from you

### 3a. One D/Y/F/A set for the two Q5 pages

The spec gives each question one D/Y/F/A set, each worth 1 point, and Q5 has two pages. Right now page 1 and page 2 each have their own full set.

**Our proposal:** one set of headings spanning both pages. Under each heading, page 1's structure paragraph comes first and page 2's decisions paragraph second:
- **D:** your axes, preprocessing and model comparison; then our expected-cost rule.
- **Y:** why log, why this k, why a mixture rather than k-means or DBSCAN; then why expected cost and why never terminate on suspicion of cheating.
- **F:** types, overlap and outliers, with your figures; then outcome and robustness, with our figure and table.
- **A:** the four types and how sure we are; then the bold action answer.

Our one-page text is already written as four blocks marked "(decisions)", so it drops into this layout as it is.

If you prefer page 1 = D + Y and page 2 = F + A, or anything else, say so. The blocks can be regrouped, but the split decides what each of us cuts.

### 3b. The same words for the pro count on both pages

We propose this sentence, or close to it, on page 1:

> Pros are the top of a skill continuum, not a separate cluster: the mixture shows a pro group only from 7 components on, and the count (1,746 most likely, 1,824 expected) is a cut on that continuum.

Page 2's limitation then says what the cut costs: with 8 components the count falls to 1,443, and our actions would cost only 0.021 more.

**The comparison with your cross-check now belongs on page 1.** The one-page page 2 no longer reports the provisional 1,110 / 0.26 / 0.20. When you recompute on the shared axes, report there:
- label and action agreement;
- how many players you call pro that we do not;
- regret in both directions.

Two other checks dropped out of page 2 for space. If you want them, they fit page 1's preprocessing paragraph:
- **Latency:** disconnects rise from 4% to 37% of exits across latency deciles, while griefer labels stay at 3–5% in every decile.
- **Bakery visits:** 0.29–0.31 per hour in every type, so the hill-climb allegation carries no signal.

The numbers are in `q5_decisions.json` under `checks`.

## 4. Still waiting on page 1 (no action needed from us)

- **`q5_outliers.csv` on the shared Z.** It becomes example 13, a 7th row in the one-page table: a DBSCAN outlier who is a certain cheater, not a doubtful one. The preview pick is still PV561990. If space runs out, it can move into page 1's outlier paragraph instead; tell us which you prefer.
- **The recomputed cross-check numbers** (section 3b).
- **The colour switch** (your to-do).

Once these land, we read both pages together once, check every number against the outputs, and open the PR to `main`.
