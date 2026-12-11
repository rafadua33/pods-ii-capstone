r"""Export Q3/Q4 report tables, plots, and handoff from saved results; no fits.

Run from the repository root: .venv\Scripts\python.exe questions_3_4\export_report_figures.py
"""
import hashlib
import json
from html import escape
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, precision_recall_curve

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'questions_3_4/results'
OUT = ROOT / 'docs/report_figures/q3_q4'
NAMES = {'logistic': 'Logistic regression', 'svm': 'SVM', 'random_forest': 'Random forest', 'boosting': 'Boosting'}


def read_json(name):
    return json.loads((RESULTS / name).read_text(encoding='utf-8'))


def save_figure(fig, name):
    fig.savefig(OUT / f'{name}.png', dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(OUT / f'{name}.svg', bbox_inches='tight', facecolor='white')
    plt.close(fig)


def table_figure(frame, name, title):
    display = frame.copy()
    rows = [[f'{value:.4f}' if isinstance(value, (float, np.floating)) else str(value)
             for value in row] for row in display.to_numpy()]
    fig, ax = plt.subplots(figsize=(8, .7 + .36 * (len(rows) + 1)))
    ax.axis('off')
    ax.set_title(title, loc='left', fontsize=11, fontweight='bold', pad=12)
    widths = ([.38, .155, .155, .155, .155] if display.columns[0] == 'model'
              else [.30, .23, .235, .235] if display.columns[0] == 'Model' else None)
    table = ax.table(cellText=rows, colLabels=display.columns, colWidths=widths,
                     loc='center', cellLoc='left', colLoc='left')
    table.auto_set_font_size(False)
    table.set_fontsize(8.7)
    table.scale(1, 1.7)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor('#d5dce3')
        cell.set_linewidth(.5)
        if r == 0:
            cell.set_facecolor('#e9eef4')
            cell.set_text_props(weight='bold')
        elif r % 2 == 0:
            cell.set_facecolor('#f7f9fb')
    fig.tight_layout(pad=.7)
    save_figure(fig, name)
    frame.to_csv(OUT / f'{name}.csv', index=False)


def markdown_table(frame):
    columns = list(frame.columns)
    def value(v):
        return f'{v:.4f}' if isinstance(v, (float, np.floating)) else str(v)
    return ('| ' + ' | '.join(columns) + ' |\n| ' + ' | '.join(['---'] * len(columns)) + ' |\n'
            + '\n'.join('| ' + ' | '.join(value(v) for v in row) + ' |' for row in frame.to_numpy()))


def write_handoff(summaries, comparisons, tuning):
    text = ['''# Day-146 player forecasts | Q3 and Q4 report handoff

Use this as source material for the combined report. The specification requires **exactly two pages per question**, including figures/tables, with D/Y/F/A headings. Requirements: [specifications](PTB_VI_Capstone_Specs.pdf), pp. 4, 7, 10, 13–14. All numbers below are generated from saved CSV/JSON results by `questions_3_4/export_report_figures.py`.

**Status.** The original four-family comparisons, final refits, private-player rankings, and 40-setting Q4 follow-up are complete. Private outcomes are hidden, so private-test accuracy is unknown. Validation players were already examined; the follow-up is not a new independent test. The layout change preserves the models and results.

## Files and workflow

- [01 EDA](../questions_3_4/01_eda.ipynb): sources, features, splits, training-only exploration.
- [02 Classification](../questions_3_4/02_classification.ipynb): original four-family, equal-budget comparison.
- [03 Q4 tuning](../questions_3_4/03_q4_tuning.ipynb): already-completed 40-setting follow-up, including regressions.
- [04 Evaluation](../questions_3_4/04_final_evaluation.ipynb): saved uncertainty, contact policies, final rankings, presentation examples.
- [Decision log](../questions_3_4/decision_log.md) and [frozen choices](../questions_3_4/analysis_decisions.json).
- [Figure/table gallery](report_figures/q3_q4/index.html): PNG/SVG figures and source CSV tables, isolated from the Q1/Q2 figure manifest.

The Q3/Q4 split remains seed 42, stratified 80/20, with five development folds. Do not copy Q1/Q2's seed-112 split or regression feature reductions. Each player's weeks remain together. Only launch measures, eight weekly records, and eligibility through day 146 enter predictors; IDs, Grand Départ, future labels, and League never enter them.
''']
    for q in ['q3', 'q4']:
        s = summaries[q]
        row = next(r for r in s['validation_metrics'] if r['selected_by_cv'])
        c = s['recommended_validation_contact']
        p = s['private_contact_projection']
        title = 'Q3 · Going Straight (churn)' if q == 'q3' else 'Q4 · First real-money purchase'
        primary = 'ROC AUC' if q == 'q3' else 'AP'
        score = row['validation_auc'] if q == 'q3' else row['validation_ap']
        lo, hi = s['bootstrap']['model_intervals'][s['selected_model']][s['primary_metric']]
        text.append(f'''## {title}

### D — What did you do?

Use {s['feature_count']} predictors summarizing launch measures, eight-week totals, recent activity, trends, and final balances. {'Use all players for churn.' if q == 'q3' else 'Use eligible players throughout; remove eligibility and historical dollar fields because they are constant.'} Reserve {s['validation_players']:,} validation players and tune on {s['train_players']:,} development players. Every original family gets 12 settings on the same five folds. Learn imputation/constant removal within folds; linear/SVM models also receive predetermined logs and standardization. Select by development {primary}. How we checked: source hashes, ID/week assertions, fold isolation, frozen eligibility, metric reproduction, and complete finite-score coverage.

### Y — Why did you do it?

Recent activity and trends preserve changes old totals miss. Final wallet/bike/lifetime-dollar states are not summed. {'Lifetime dollars retain event purchases omitted from other spending fields. Penalized logistic regression can pool correlated activity summaries.' if q == 'q3' else 'First purchase is defined only for never-payers, and buying requires being in the game. Future churn is an outcome, never a predictor. Full shop visits miss quick purchases, so use multiple intent measures.'} Accuracy is less useful than ranking metrics for these imbalanced outcomes. The {s['recommended_contact_fraction']:.0%} contact budget was declared before validation {'to favor reach' if q == 'q3' else 'to favor precision'}; it is a capacity assumption because campaign costs/capacity were not provided.

### F — What did you find?

The original CV-selected {NAMES[s['selected_model']]} achieved validation {primary} **{score:.4f}**, conditional 95% interval **{lo:.4f}–{hi:.4f}**. Compare AUC with **0.5000** and AP with validation prevalence **{s['validation_prevalence']:.4f}**.

{markdown_table(comparisons[q])}

What to look for: the asterisk identifies the family selected by development CV, before validation. [Table PNG](report_figures/q3_q4/{q}_model_comparison.png) · [ROC/PR PNG](report_figures/q3_q4/{q}_validation_curves.png) · [ROC/PR SVG](report_figures/q3_q4/{q}_validation_curves.svg).

At the proposed budget, contact **{int(c['contacted'])} validation players**: {int(c['tp'])} positives reached, {int(c['fp'])} negatives contacted, and {int(c['fn'])} positives missed. Precision **{c['precision']:.4f}**, recall **{c['recall']:.4f}**. The full cutoff table shows the additional positives/nonpositives reached as capacity rises. [Contact table](report_figures/q3_q4/{q}_contact_tradeoffs.csv).

The same fraction proposes **{p['contacts']} of {p['private_test_players']:,} private-player contacts**. Transporting validation performance projects about {p['expected_positives_contacted']:.0f} positives reached and {p['expected_positives_missed']:.0f} missed. These are projections, not observed private outcomes or prevented churns/caused purchases.

### A — How do you answer the question?

**Use {NAMES[s['selected_model']]} to rank {'churn risk and start a retention trial with the top quarter' if q == 'q3' else 'eligible players and start a first-purchase messaging trial with the top tenth'}.** The original results describe this synthetic validation population. Bootstrap intervals omit training/selection uncertainty, and good outcome prediction does not establish intervention benefit. Run a randomized campaign to estimate that benefit.
''')
    original, expanded = tuning['original'], tuning['expanded']
    ci = tuning['paired_validation_ap_change_interval']
    old_contacts = tuning['contact_comparison']['Original']
    new_contacts = tuning['contact_comparison']['Expanded']
    text.append(f'''## Q4 follow-up: keep the comparison and tradeoffs visible

The user requested an expanded **40-setting**, five-fold boosting search on the same development players. Its best setting uses {tuning['best_parameters']['model__max_iter']} rounds, learning rate {tuning['best_parameters']['model__learning_rate']}, at most {tuning['best_parameters']['model__max_leaf_nodes']} leaves, minimum leaf size {tuning['best_parameters']['model__min_samples_leaf']}, and L2 penalty {tuning['best_parameters']['model__l2_regularization']}.

CV AP changes **{original['CV AP']:.4f} → {expanded['CV AP']:.4f}**; validation AP **{original['Validation AP']:.4f} → {expanded['Validation AP']:.4f}**. The AP-change interval is **[{ci[0]:+.4f}, {ci[1]:+.4f}]**, which includes zero. Validation AUC falls **{original['Validation AUC']:.4f} → {expanded['Validation AUC']:.4f}**. At the same {old_contacts['contacted']} contacts, buyers reached fall **{old_contacts['tp']} → {new_contacts['tp']}** and nonbuyers contacted rise **{old_contacts['fp']} → {new_contacts['fp']}**. Do not present this as a clear improvement on all measures.

The development-CV rule prefers the expanded candidate within this follow-up. Preserve the original 12-setting table as the fair four-family comparison; label the expanded result exploratory. Both rankings are saved so the history and tradeoff remain reviewable. [Follow-up table](report_figures/q3_q4/q4_tuning_comparison.csv).

## Final score files and presentation

- Original churn: `questions_3_4/results/q3_scores.csv` — 2,400 rows, `player_id,score`.
- Original first purchase: `questions_3_4/results/q4_scores.csv` — 1,889 eligible rows.
- Expanded Q4: `questions_3_4/results/q4_tuned_scores.csv` — the same 1,889 eligible players.
- All original families: `q3_all_model_scores.csv` and `q4_all_model_scores.csv`.
- Every final fitted pipeline has a JSON manifest under `results/models/`; binaries stay local.

For the individual video, choose one finding and one held-out validation player from notebook 04. Explain the day-146 boundary, why weeks stay together, the metric baseline, and who a contact cutoff misses. Distinguish prediction from the effect of an offer. A retention offer requires expected retained value to exceed cost; a purchase message requires incremental purchase margin to exceed cost. Those effects need an experiment.
''')
    (ROOT / 'docs/q3_q4_report_handoff.md').write_text('\n'.join(text), encoding='utf-8')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summaries = {q: read_json(f'{q}.json') for q in ['q3','q4']}
    comparisons = {}
    captions = {}
    for q in ['q3','q4']:
        s = summaries[q]
        frame = pd.read_csv(RESULTS / f'{q}_model_comparison.csv')
        frame['Model'] = frame.model.map(NAMES) + np.where(frame.selected_by_cv, ' *', '')
        cv_name = 'CV AUC' if q == 'q3' else 'CV AP'
        display = frame[['Model','cv_primary','validation_auc','validation_ap']].rename(
            columns={'cv_primary':cv_name,'validation_auc':'Validation AUC','validation_ap':'Validation AP'})
        comparisons[q] = display
        name = f'{q}_model_comparison'
        table_figure(display, name, f'{q.upper()}: original equal-budget classifier comparison')
        captions[name] = f"What to look for: * selected by development CV; AUC baseline 0.5, AP baseline {s['validation_prevalence']:.4f}."
        val = pd.read_csv(RESULTS / f'{q}_validation_scores.csv')
        fig, axes = plt.subplots(1,2,figsize=(8,3.1),layout='constrained')
        for model in NAMES:
            fpr,tpr,_ = roc_curve(val.label,val[model])
            precision,recall,_ = precision_recall_curve(val.label,val[model])
            axes[0].plot(fpr,tpr,label=NAMES[model])
            axes[1].step(recall,precision,where='post')
        axes[0].plot([0,1],[0,1],'--',color='gray')
        axes[1].axhline(val.label.mean(),ls='--',color='gray')
        axes[0].set(title=f'{q.upper()} validation ROC',xlabel='False-positive rate',ylabel='Recall')
        axes[1].set(title=f'{q.upper()} validation PR',xlabel='Recall',ylabel='Precision')
        axes[0].legend(fontsize=7,loc='lower right')
        for ax in axes:
            ax.spines[['top','right']].set_visible(False)
        name = f'{q}_validation_curves'
        save_figure(fig,name)
        captions[name] = 'What to look for: gains above random ROC and prevalence PR baselines on identical validation players.'
        contacts = pd.read_csv(RESULTS / f'{q}_contact_tradeoffs.csv')
        display = contacts[['fraction','contacted','tp','fp','fn','precision','recall']].copy()
        display.fraction = display.fraction.map(lambda f:f'{f:.0%}')
        display.columns = ['Contact share','Players','True +','False +','Missed +','Precision','Recall']
        name = f'{q}_contact_tradeoffs'
        table_figure(display,name,f'{q.upper()}: validation contact tradeoffs')
        captions[name] = 'What to look for: additional positives reached versus additional nonpositives contacted as capacity increases.'
    tuning = read_json('q4_tuning_summary.json')
    tuning_table = pd.read_csv(RESULTS / 'q4_tuning_comparison.csv')
    table_figure(tuning_table, 'q4_tuning_comparison', 'Q4: original versus expanded boosting')
    captions['q4_tuning_comparison'] = 'What to look for: small CV/AP gains, lower AUC, and a paired AP-change interval that includes zero.'
    source_files = [p for p in RESULTS.glob('*') if p.is_file() and p.suffix in ['.json','.csv']]
    manifest = {'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files},
                'exporter':'questions_3_4/export_report_figures.py','model_fits_performed':False,
                'figures':list(captions)}
    (OUT / 'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    (OUT / 'captions.json').write_text(json.dumps(captions,indent=2)+'\n',encoding='utf-8')
    cards = []
    for name,caption in captions.items():
        csv_link = f'<a href="{name}.csv">CSV</a>' if (OUT / f'{name}.csv').exists() else ''
        cards.append(f'<section><h2>{escape(name)}</h2><p>{escape(caption)}</p>'
            f'<p><a href="{name}.png">PNG</a> · <a href="{name}.svg">SVG</a> {csv_link}</p>'
            f'<img src="{name}.png" alt="{escape(caption)}"></section>')
    html = '<!doctype html><meta charset="utf-8"><title>Q3/Q4 report evidence</title><style>body{font:16px system-ui;max-width:1000px;margin:40px auto;color:#243240}img{max-width:100%}section{margin-bottom:48px}a{color:#176b87}</style><h1>Q3/Q4 report evidence</h1><p>Generated from saved results; no models fitted.</p>'+''.join(cards)
    (OUT / 'index.html').write_text(html,encoding='utf-8')
    write_handoff(summaries, comparisons, tuning)
    print('Exported',len(captions),'figures/tables and docs/q3_q4_report_handoff.md')


if __name__ == '__main__':
    main()
