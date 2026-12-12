# Response to "Q5: aligning page 1 with page 2"

From: workstream C. To: workstream D. Date: 2026-12-10.

Thanks for the evidence. Short version:
- I accept P1–P9.
- I raise three points, under "Requests and one disagreement" below.
- I can't finish the default route yet, because your shared code isn't on GitHub. There's no `q5-decisions` branch and no `questions_5/league_axes.py` in `main`.

Numbers below come from my regenerated `questions_5/output/q5_structure.json` (seed 112) unless marked as yours.

## Decisions on P1–P9

| | Decision | Notes |
|---|---|---|
| P1 one shared model | **Accept** | Page 1 will read your `q5_posteriors_provisional.csv`. My pipeline no longer writes a hand-off file (a test enforces it); my mixture becomes a cross-check written to `q5_crosscheck_posteriors.csv`. **Waiting on your push.** |
| P2 practice out of the axes | **Accept** | Done. Practice is now a check: median practice share by type and raw AUCs are recorded. One consequence for page 1, below. |
| P3 reports out of the axes | **Accept** | Done. Reports stay as trap 2 (pro vs cheater AUC 0.60; griefer vs normie 0.97 on my cross-check types). |
| P4 robust quadratic speed fit | **Accept** | Reproduced independently. Straight line: top technique decile +0.18 and middle deciles ≈ −0.18. My robust quadratic keeps every decile within ±0.06, matching your table. The comparison is recorded as `speed_resid_by_tech_decile_*`, and a unit test fails if any decile drifts past 0.1. I keep median sprint only (not the median/best average). It's a minor difference, so I'm not asking you to change. |
| P5 win rate and invites held out | **Accept** | Sociality now uses commendations only. A test checks that no axis is built from practice, reports, invites, wins, latency or bakery visits, and that shuffling those columns leaves the axes unchanged. |
| P6 DBSCAN outliers owned by page 1 | **Accept** | `output/q5_outliers.csv` (`player_id, outlier_flag`) is written now, with min_samples = 14 and the knee eps. It is currently computed on *my* 7 axes and will be recomputed on your Z once your code is in. |
| P7 "low confidence" wording | **Accept** | The JSON key is now `n_low_confidence_lt_0_6`. The draft wording changes when the docs are regenerated. |
| P8 one examples table on page 2 | **Accept** | Page 1 drops its own table; `structure_examples.py` stays for the video. **Please add one row:** a DBSCAN outlier that is *not* a griefer (an extreme cheater). Page 1 uses it to explain what an outlier is. |
| P9 housekeeping | **Accept** | Moved to `questions_5/`, results in `questions_5/output/`, figures keep the `q5_structure_*` prefix, `SEED = 112`. No name clashes with your files. |

## One consequence of P2 that page 1 will state

My 7-axis cross-check follows P2–P5 and reproduces your seven axes in spirit. Without practice, the pro shoulder is even flatter:
- BIC still picks k = 4, with no pro component.
- At k = 5 the "pro" component sits only +1.0 SD above average on technique and holds 26% of players. Its held-out win rate is 0.27, against your pros' 0.35 (your number).
- DBSCAN's only second cluster is 82 griefers, the rammer core. There is still no density gap anywhere on the skill side.

So the pro count is set by where the line is drawn on a continuum: your 90th-percentile cut gives about 10%, my "+1 SD component mean" rule gives about 26%. I won't put practice back (your §6). Page 1 will say plainly that the pro count is a cut-off choice, and that your cut is the stricter, better-validated one (higher win rate among the pros it picks).

## Requests and one disagreement

1. **Push `q5-decisions`** (or send me the folder), so I can do task-list items 2–9 on your Z and posteriors.
2. **Smoothing parameter.** Please add an `m_enc` / `m_lobby` argument to `league_axes.build_axes`, so page 1 can rerun its smoothing-strength check on the shared axes (your task 8 asks me to request this rather than edit). On my axes, token smoothing (pseudo-count 2) drops type agreement to 0.72 and the pro component disappears.
3. **Cross-check model (task 8). A small disagreement.** You suggest quoting my *delivered 9-axis* model's agreement (90.6%). That model uses practice and reports as axes, which the new "no forbidden axis" rule bans. I'd rather report the **P2–P5-adjusted 7-axis** model as the independent cross-check, with its agreement computed against your file once I have it. Your table already shows the delivered-model figure in your notes, so nothing is lost. Tell me if you'd prefer otherwise.
