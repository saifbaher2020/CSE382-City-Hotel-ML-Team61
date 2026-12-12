"""Generate validation-only regression figures from verified saved results."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from regression_evaluation import OUT, DEST, collect, METRICS

FIG = OUT/'figures'
COLORS={'Dummy':'#94a3b8','Linear Regression':'#64748b','Random Forest':'#0f766e','XGBoost':'#2563eb','Ridge':'#a16207'}
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','figure.facecolor':'white','axes.grid':True,'grid.alpha':.18,'axes.axisbelow':True})

def save(fig,group,name):
    folder=FIG/group; folder.mkdir(parents=True,exist_ok=True)
    fig.tight_layout(); fig.savefig(folder/(name+'.png'),dpi=180,bbox_inches='tight'); plt.close(fig)

def bars(table,metric,group,name):
    t=table.sort_values(metric,ascending=metric!='R2')
    fig,ax=plt.subplots(figsize=(10,6)); b=ax.barh(t.ID,t[metric],color=[COLORS.get(a,'#64748b') for a in t.Algorithm]); ax.invert_yaxis(); ax.bar_label(b,fmt='%.4f',padding=4,fontsize=9); ax.margins(x=.18); ax.set(title=f'Validation {metric} across configurations',xlabel=metric); save(fig,group,name)

def main():
    m,preds=collect()
    if not (DEST/'all_models_metrics.csv').is_file(): raise FileNotFoundError('Run regression_evaluation.py first')
    for metric in METRICS: bars(m,metric,'model_comparison',metric.lower())
    linear=m[m.Algorithm.eq('Linear Regression')]
    for metric in METRICS: bars(linear,metric,'milestone_comparison',metric.lower())
    comp=pd.read_csv(DEST/'baseline_vs_tuned.csv')
    for metric in METRICS:
        fig,ax=plt.subplots(figsize=(8,4.8)); x=np.arange(len(comp)); ax.bar(x-.19,comp[metric+'_baseline'],.38,label='Best baseline by MAE',color='#94a3b8'); ax.bar(x+.19,comp[metric+'_tuned'],.38,label='Optuna',color='#2563eb'); ax.set_xticks(x,comp.Algorithm); ax.set(ylabel=metric,title=f'Baseline vs tuned: {metric}'); ax.legend(); save(fig,'model_comparison','baseline_vs_tuned_'+metric.lower())
    # Every non-dummy configuration; no clipping or dropping observations.
    for r in m[m.Algorithm.ne('Dummy')].itertuples():
        p=preds[r.ID]; y=p.ActualADR.to_numpy(); pred=p.PredictedADR.to_numpy(); e=pred-y; color=COLORS[r.Algorithm]
        low=min(y.min(),pred.min()); high=max(y.max(),pred.max())
        fig,ax=plt.subplots(figsize=(6.5,6)); ax.scatter(y,pred,s=5,alpha=.2,color=color); ax.plot([low,high],[low,high],'--',color='#334155'); ax.set(xlabel='Actual ADR',ylabel='Predicted ADR',title=f'{r.ID} | MAE {r.MAE:.3f}'); ax.set_aspect('equal',adjustable='box'); save(fig,'prediction_analysis',r.ID)
        fig,ax=plt.subplots(figsize=(8,4.8)); ax.hist(e,bins=80,color=color); ax.axvline(0,color='#334155',ls='--'); ax.set(xlabel='Prediction minus actual ADR',ylabel='Bookings',title=f'{r.ID} | residual distribution'); save(fig,'residual_analysis',r.ID+'_hist')
        fig,ax=plt.subplots(figsize=(8,4.8)); ax.scatter(pred,e,s=5,alpha=.2,color=color); ax.axhline(0,color='#334155',ls='--'); ax.set(xlabel='Predicted ADR',ylabel='Prediction minus actual ADR',title=f'{r.ID} | residual scatter'); save(fig,'residual_analysis',r.ID+'_scatter')
    bands=pd.read_csv(DEST/'error_by_adr_range.csv'); selected=m[(m.Stage.eq('tuned'))|((m.Milestone.eq('M2'))&m.Algorithm.eq('Linear Regression'))]
    fig,ax=plt.subplots(figsize=(10,5)); order=list(bands[bands.ID.eq(selected.iloc[0].ID)].PriceBand)
    for r in selected.itertuples():
        g=bands[bands.ID.eq(r.ID)].set_index('PriceBand').reindex(order); ax.plot(order,g.MAE,marker='o',label=r.ID,color=COLORS[r.Algorithm])
    ax.set(title='Validation MAE by actual ADR band',ylabel='MAE',xlabel='Actual ADR interval'); ax.tick_params(axis='x',rotation=20); ax.legend(); save(fig,'residual_analysis','error_by_price_band')
    history=pd.read_csv(DEST/'optuna_history.csv'); imp=pd.read_csv(DEST/'parameter_importance.csv'); folds=pd.read_csv(DEST/'best_cv_folds.csv'); cv=pd.read_csv(DEST/'cross_validation_summary.csv')
    for algo,g in history.groupby('Algorithm'):
        name=algo.lower().replace(' ','_'); g=g.sort_values('number')
        fig,ax=plt.subplots(figsize=(8,4.8)); ax.scatter(g.number+1,g.value,s=18,alpha=.45,label='Completed trial'); ax.step(g.number+1,g.BestSoFarMAE,where='post',color='#0f766e',label='Best so far'); ax.set(title=f'{algo} | Optuna history',xlabel='Trial (1-based)',ylabel='Mean grouped CV MAE'); ax.legend(); save(fig,'optuna_analysis',name+'_history')
        h=imp[imp.Algorithm.eq(algo)].dropna(subset=['Importance']).sort_values('Importance')
        if not h.empty:
            fig,ax=plt.subplots(figsize=(8,max(3,len(h)*.45))); ax.barh(h.Parameter,h.Importance,color='#2563eb'); ax.set(title=f'{algo} | estimated fANOVA importance',xlabel='Relative importance'); save(fig,'optuna_analysis',name+'_importance')
        for c in [c for c in g if c.startswith('params_') and g[c].notna().any()]:
            fig,ax=plt.subplots(figsize=(7,4.5)); v=g[c]; numeric=pd.to_numeric(v,errors='coerce')
            if numeric.notna().sum()==v.notna().sum() and c not in ('params_log_target','params_max_depth'):
                ax.scatter(numeric,g.value,alpha=.6,s=20); 
                if c=='params_alpha': ax.set_xscale('log')
            else: ax.scatter(v.astype('string').fillna('None').astype(str),g.value,alpha=.6,s=20)
            ax.set(title=f'{algo} | {c[7:]}',xlabel=c[7:],ylabel='Grouped CV MAE'); save(fig,'optuna_analysis',name+'_'+c)
    for metric in METRICS:
        fig,ax=plt.subplots(figsize=(8,4.8)); ax.bar(cv.Algorithm,cv[metric+'_mean'],yerr=cv[metric+'_std'],capsize=5,color=[COLORS[a] for a in cv.Algorithm]); ax.set(title=f'Best tuned grouped CV {metric} (mean ± sample SD)',ylabel=metric); save(fig,'cross_validation',metric.lower()+'_summary')
        fig,ax=plt.subplots(figsize=(8,4.8));
        for algo,g in folds.groupby('Algorithm'): g=g.sort_values('Fold'); ax.plot(g.Fold,g[metric],marker='o',label=algo,color=COLORS[algo])
        ax.set(title=f'Best configuration: grouped CV fold {metric}',xlabel='Fold',ylabel=metric,xticks=range(1,6)); ax.legend(); save(fig,'cross_validation',metric.lower()+'_folds')
    for hardware,g in m.groupby('Hardware'):
        g=g.sort_values('TrainingSeconds'); fig,ax=plt.subplots(figsize=(9,4.8)); ax.barh(g.ID,g.TrainingSeconds,color=[COLORS[a] for a in g.Algorithm]); ax.set(title=f'Final fit times | {hardware}',xlabel='Seconds (excludes tuning search)'); save(fig,'computational_performance',hardware.split(' (')[0].lower().replace(' ','_'))
    composition=pd.read_csv(DEST/'cv_fold_composition.csv')
    fig,ax=plt.subplots(figsize=(8,4.8)); ax.bar(composition.Fold,composition.MaxADR,color='#64748b'); ax.set(title='Largest held-out training ADR by reconstructed CV fold',xlabel='Fold',ylabel='Maximum ADR',xticks=range(1,6)); save(fig,'cross_validation','fold_max_adr')
    groups=pd.read_csv(DEST/'xgb_error_groups.csv').head(10)
    fig,ax=plt.subplots(figsize=(9,5)); ax.barh([f'Group {g} (n={n})' for g,n in zip(groups.Group,groups.Rows)],groups.XGB_delta_MSE,color='#2563eb'); ax.invert_yaxis(); ax.set(title='Largest predictor-group contributions to XGBoost MSE change',xlabel='Contribution to validation MSE (tuned minus raw)'); save(fig,'residual_analysis','xgb_error_group_contributions')
    print('FIGURES GENERATED:',len(list(FIG.rglob('*.png')))); print('Saved:',FIG); print('No training or test evaluation.')

if __name__=='__main__': main()
