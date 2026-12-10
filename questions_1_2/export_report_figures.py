"""Export report-ready Q1/Q2 graphics and tables from saved results; no model fits.

Run from repo root: MPLCONFIGDIR=/tmp/capstone-matplotlib .venv/bin/python questions_1_2/export_report_figures.py
"""
import csv
import hashlib
import json
from html import escape
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/'questions_1_2/results'
OUT=ROOT/'docs/report_figures'
SOURCES={}


def source(relative):
    path=RESULTS/relative
    SOURCES[relative]=hashlib.sha256(path.read_bytes()).hexdigest()
    return path


def read_csv(relative):
    with source(relative).open(newline='') as f:return list(csv.DictReader(f))


def read_json(relative):return json.loads(source(relative).read_text())


def write_csv(name,rows):
    with (OUT/(name+'.csv')).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def save(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=300,bbox_inches='tight',facecolor='white')
    fig.savefig(OUT/(name+'.svg'),bbox_inches='tight',facecolor='white')
    plt.close(fig)


def render_table(name,title,headers,rows,widths,highlight=None):
    fig,ax=plt.subplots(figsize=(7.4,.58+.36*(len(rows)+1)))
    ax.axis('off');ax.set_title(title,loc='left',fontsize=11,pad=12,fontweight='bold')
    table=ax.table(cellText=rows,colLabels=headers,cellLoc='left',colLoc='left',
                   colWidths=widths,loc='center')
    table.auto_set_font_size(False);table.set_fontsize(9);table.scale(1,1.8)
    for (r,c),cell in table.get_celld().items():
        cell.set_edgecolor('#d5dce3');cell.set_linewidth(.5)
        if r==0:cell.set_facecolor('#e9eef4');cell.set_text_props(weight='bold')
        elif highlight is not None and r-1 in highlight:cell.set_facecolor('#e5f2f0');cell.set_text_props(weight='bold')
        elif r%2==0:cell.set_facecolor('#f7f9fb')
    fig.tight_layout(pad=.7);save(fig,name)
    return '<table><thead><tr>'+''.join('<th>'+escape(h).replace('\n','<br>')+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join(
        '<tr'+(' class="selected"' if highlight is not None and i in highlight else '')+'>'+''.join('<td>'+escape(str(v))+'</td>' for v in row)+'</tr>' for i,row in enumerate(rows))+'</tbody></table>'


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,
        'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':9,
        'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    test=read_json('final_test_summary.json');lock=read_json('final_model_lock.json')
    predictions=read_csv('final_test_predictions.csv')
    assert len(predictions)==960 and test['lock_sha256']==SOURCES['final_model_lock.json']
    assert test['predictions_sha256']==SOURCES['final_test_predictions.csv']
    actual=np.array([float(r['actual']) for r in predictions]);pred=np.array([float(r['lasso_prediction']) for r in predictions])
    residual=actual-pred
    np.testing.assert_allclose(np.sqrt(np.mean(residual**2)),test['lasso']['rmse'])
    fig,axes=plt.subplots(1,2,figsize=(7.4,3.0))
    axes[0].scatter(actual,pred,s=8,color='#356b93',alpha=.45,edgecolors='none')
    axes[0].plot([0,1000],[0,1000],ls='--',color='#bb6b25',lw=1)
    axes[0].set(xlim=(0,1000),ylim=(0,1000),xlabel='Actual Grand Départ score',ylabel='Predicted score',title='A  Actual versus predicted')
    axes[0].text(.04,.96,f"Test RMSE = {test['lasso']['rmse']:.2f}\nTest R² = {test['lasso']['r2']:.3f}",transform=axes[0].transAxes,va='top',fontsize=8)
    axes[1].scatter(pred,residual,s=8,color='#356b93',alpha=.45,edgecolors='none')
    axes[1].axhline(0,color='#bb6b25',ls='--',lw=1)
    axes[1].set(xlim=(0,1000),xlabel='Predicted Grand Départ score',ylabel='Actual − predicted (points)',title='B  Held-out residuals')
    fig.tight_layout(w_pad=2);save(fig,'q1_test_predictions')
    baseline=read_json('screen_summary.json')['baseline']
    dev=[dict(model='Training mean',inputs='No predictors',cv_rmse=baseline['pooled_rmse'],fold_rmse_sd=baseline['sd_fold_rmse'])]
    for r in read_csv('ols_B_comparison.csv'):
        dev.append(dict(model='OLS',inputs='Original logs' if r['variant']=='original_7_logs' else 'Expanded logs',
                        cv_rmse=float(r['pooled_rmse']),fold_rmse_sd=float(r['sd_fold_rmse'])))
    for r in read_csv('regularized_comparison.csv'):
        dev.append(dict(model=r['model'],inputs='Original logs' if r['variant']=='original_7_logs' else 'Expanded logs',
                        cv_rmse=float(r['pooled_rmse']),fold_rmse_sd=float(r['sd_fold_rmse'])))
    xgb=read_csv('xgboost_comparison.csv');assert len(xgb)==2
    np.testing.assert_allclose(float(xgb[0]['pooled_rmse']),float(xgb[1]['pooled_rmse']),atol=1e-10)
    dev.append(dict(model='XGBoost',inputs='Raw / expanded logs',cv_rmse=float(xgb[0]['pooled_rmse']),fold_rmse_sd=float(xgb[0]['sd_fold_rmse'])))
    selected=[i for i,r in enumerate(dev) if r['model']=='LASSO' and r['inputs']=='Expanded logs']
    write_csv('q1_development_comparison',dev)
    dev_html=render_table('q1_development_comparison','Q1 · Development model comparison',
        ['Model','Input configuration','CV RMSE','Fold RMSE SD'],
        [[r['model'],r['inputs'],f"{r['cv_rmse']:.3f}",f"{r['fold_rmse_sd']:.3f}"] for r in dev],
        [.20,.40,.20,.20],selected)
    test_rows=[dict(model='Locked LASSO',players=960,**test['lasso']),dict(model='Development-mean baseline',players=960,**test['mean_baseline'])]
    write_csv('q1_final_test_performance',test_rows)
    test_html=render_table('q1_final_test_performance','Q1 · Final reserved test performance',
        ['Model','Test RMSE','Test R²','Test MAE'],
        [[r['model'],f"{r['rmse']:.2f}",f"{r['r2']:.3f}" if abs(r['r2'])>.0005 else '≈ 0',f"{r['mae']:.2f}"] for r in test_rows],
        [.43,.20,.18,.19],highlight=[0])
    ranking={r['feature']:r for r in read_csv('q2/all_omission_ranking.csv')}
    coefs={r['feature']:r for r in read_csv('q2/locked_lasso_coefficients.csv')}
    names=['tutorial_score','practice_drills','activity_types','competitive_hours','usd_spent']
    labels={'tutorial_score':'Tutorial score','practice_drills':'Practice drills','activity_types':'Challenge breadth',
            'competitive_hours':'Competitive hours','usd_spent':'Real-money spending'}
    q2=[]
    for i,name in enumerate(names):
        r=ranking[name];c=coefs[name];changes=[float(r[f'fold_{k}_rmse_increase']) for k in range(5)]
        q2.append(dict(rank=i+1 if name!='usd_spent' else 'Comparison',feature=name,label=labels[name],
            rmse_increase=float(r['rmse_increase']),standardized_coefficient=float(c['standardized_coefficient']),
            logged=c['logged']=='True',selected_folds=int(c['selected_folds']),
            positive_folds=int(c['positive_folds']),negative_folds=int(c['negative_folds']),
            folds_worse_by_more_than_0_01_points=sum(v>.01 for v in changes),
            **{f'fold_{k}_rmse_increase':v for k,v in enumerate(changes)}))
    write_csv('q2_predictor_shortlist',q2)
    q2_html=render_table('q2_predictor_shortlist','Q2 · Ranked shortlist and spending comparison',
        ['Predictor','ΔRMSE\nomitted','Signed std.\ncoefficient','Selected\nfolds','Folds worse\nby >0.01'],
        [[r['label'],f"{r['rmse_increase']:+.3f}",f"{r['standardized_coefficient']:+.2f}" if r['standardized_coefficient']!=0 else '0.00',
          f"{r['selected_folds']}/5",f"{r['folds_worse_by_more_than_0_01_points']}/5"] for r in q2],
        [.30,.15,.22,.15,.18])
    fig,axes=plt.subplots(1,2,figsize=(7.4,3.15))
    for ax,rows,title in zip(axes,[q2,q2[1:]],['A  Four leading inputs and spending','B  Zoom: tutorial score excluded']):
        pos=np.arange(len(rows));vals=[r['rmse_increase'] for r in rows]
        ax.barh(pos,vals,color=['#bd7836' if r['feature']=='usd_spent' else '#467d9c' for r in rows],alpha=.7,height=.56)
        for i,r in enumerate(rows):
            changes=[r[f'fold_{k}_rmse_increase'] for k in range(5)]
            ax.scatter(changes,np.full(5,i),s=13,color='#252a30',alpha=.75,zorder=3,label='Five fold changes' if i==0 else None)
        ax.axvline(0,color='#777777',ls='--',lw=.8)
        ax.set(yticks=pos,yticklabels=[r['label'] for r in rows],xlabel='RMSE increase after omission',title=title)
        ax.invert_yaxis()
    axes[0].set_xlim(-.18,10);axes[1].set_xlim(-.07,1.15)
    axes[0].legend(loc='lower right',fontsize=7,frameon=False)
    fig.tight_layout(w_pad=1.5);save(fig,'q2_predictor_omissions')
    captions={
      'q1_test_predictions':'What to look for: predictions broadly follow the identity line, while residuals show remaining individual uncertainty. Each point is one of 960 reserved test players. The expanded-log B LASSO was fitted on 8,640 development players before test outcomes were read (lambda 0.307029; 39 inputs, 22 nonzero coefficients). Test RMSE is 78.45 points and R² is 0.703. These plots describe the locked model; they were not used for tuning.',
      'q1_development_comparison':'What to look for: linear methods perform similarly; expanded-log LASSO has the lowest development CV RMSE. All candidates use the same five development folds (seed 112; 8,640 players); preprocessing is fitted within training folds. B retains 39 inputs, excluding odometer_miles and riding_hours. Original logs transform seven retained inputs; expanded logs transform 35. XGBoost raw/log versions had identical results in the paired 30-configuration randomized search. SD describes fold RMSE variability, not a confidence interval. These folds also guided tuning and selection, so scores are development estimates.',
      'q1_final_test_performance':'What to look for: the locked LASSO reduces RMSE by 45.5% versus predicting the development mean. Both rows use the same 960 reserved test players. Test outcomes were evaluated only after model choices were fixed. MAE and RMSE are in Grand Départ score points. Baseline R² is −0.0000044, displayed as approximately zero.',
      'q2_predictor_omissions':'What to look for: tutorial score supplies substantially more distinct predictive information; practice, challenge breadth and competitive time add smaller consistent contributions, while USD spending adds essentially none conditional on the other inputs. Bars show pooled development RMSE increases after omitting one input and refitting the remaining 38 at fixed lambda; dots show five paired fold changes, not confidence intervals. Panel B uses a different horizontal scale and excludes tutorial score. Challenge breadth is activity_types, the number of distinct challenge categories attempted (out of 12). Contributions are conditional on correlated/engineered inputs that remain, not causal effects or additive shares of variance.',
      'q2_predictor_shortlist':'What to look for: the first four are the leading individual-omission predictors that worsen prediction in every fold; USD spending is included as a comparison, not ranked fifth. Rank is based on pooled RMSE increase after omission. Signed coefficients come from the frozen 8,640-player fit; for logged inputs a one-SD change refers to log1p(input), not raw units. Selection counts use the five development fits at the selected lambda. The final column counts paired increases exceeding 0.01 score points to avoid emphasizing negligible/roundoff changes; this is a descriptive threshold, not a significance test. Correlated inputs may substitute for one another. These associations do not establish that practice or spending causes improvement.'}
    (OUT/'captions.json').write_text(json.dumps(captions,indent=2,ensure_ascii=False)+'\n')
    html='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Q1 and Q2 report figures</title><style>
body{font:16px/1.5 system-ui;color:#202b36;max-width:1000px;margin:40px auto;padding:0 24px}h1,h2{line-height:1.2}section{margin:42px 0}img{width:100%;height:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:left;padding:9px 12px;border-bottom:1px solid #d5dce3}th{background:#e9eef4}.selected{background:#e5f2f0;font-weight:600}.caption{font-size:14px;color:#43515f}a{color:#215f83}.notice{padding:14px;background:#eef5f7}@media print{section{break-inside:avoid}body{margin:0}a{color:inherit}}</style>
<h1>Q1 and Q2 · Report figures and tables</h1><p class="notice">Exports use saved results only. No models were trained or test predictions recomputed. PNG files are 300 dpi; SVG files are editable vectors. CSV tables preserve unrounded values. Keep development comparisons separate from final test performance.</p>'''
    for name,title,table in [('q1_test_predictions','Q1 · Final test prediction diagnostics',None),
                             ('q1_development_comparison','Q1 · Development comparison',dev_html),
                             ('q1_final_test_performance','Q1 · Reserved test performance',test_html),
                             ('q2_predictor_omissions','Q2 · Predictive-contribution figure',None),
                             ('q2_predictor_shortlist','Q2 · Shortlist table',q2_html)]:
        html+='<section><h2>'+escape(title)+'</h2>'+(table if table else '<img src="'+name+'.png" alt="'+escape(title)+'">')
        html+='<p class="caption">'+escape(captions[name])+'</p><p><a href="'+name+'.png">PNG</a> · <a href="'+name+'.svg">SVG</a>'
        if table:html+=' · <a href="'+name+'.csv">CSV</a>'
        html+='</p></section>'
    html+='</html>';(OUT/'index.html').write_text(html)
    manifest=dict(generator='questions_1_2/export_report_figures.py',source_directory='questions_1_2/results',
        source_sha256=SOURCES,model_refitted=False,test_predictions_recomputed=False,
        source_note='Q1 final test statistics and Q2 development omission results remain separate.',
        output_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.iterdir()) if p.name!='manifest.json' and p.is_file()})
    for relative,expected in SOURCES.items():assert hashlib.sha256((RESULTS/relative).read_bytes()).hexdigest()==expected
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(f'Exported {len(manifest["output_sha256"])} files plus provenance manifest to {OUT}')

if __name__=='__main__':main()
