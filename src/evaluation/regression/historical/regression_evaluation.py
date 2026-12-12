"""Read-only analysis of saved development results. No training or test access."""
from pathlib import Path
import json
import ast
import shutil
import tempfile
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / 'outputs/milestone2/regression'
DEST = OUT / 'comparison'
ALGOS = {'random_forest': ('Random Forest','rf',20), 'xgboost': ('XGBoost','xgb',100), 'ridge': ('Ridge','ridge',50)}
METRICS = ['MAE','RMSE','R2']

def collect():
    specs = []
    for milestone, folder in [('M1',ROOT/'outputs/baselines_final/regression'),('M2',ROOT/'outputs/baselines_optimized/regression')]:
        for model in ['dummy','linear_regression']:
            specs.append((milestone,model,'Dummy' if model=='dummy' else 'Linear Regression','baseline',folder,'metrics.csv',model+'_predictions.csv','Local CPU'))
    for key,(label,prefix,_) in ALGOS.items():
        hardware = 'Colab CPU' if key=='ridge' else 'Local GPU (CUDA)' if key=='xgboost' else 'Local CPU'
        for variant in ['raw','log']:
            model = prefix+'_'+variant
            specs.append(('M2',model,label,'baseline',OUT/'baselines'/key,'metrics.csv',model+'_predictions.csv',hardware))
        specs.append(('M2',prefix+'_optuna',label,'tuned',OUT/'tuning'/key,'validation_metrics.csv','validation_predictions.csv',hardware))
    rows, predictions = [], {}
    reference = None
    for milestone,model,algorithm,stage,folder,metrics_file,pred_file,hardware in specs:
        table = pd.read_csv(folder/metrics_file)
        match = table.loc[table.Model.eq(model)]
        if len(match)!=1: raise ValueError(f'Unexpected metrics rows: {folder}/{model}')
        r = match.iloc[0]
        p = pd.read_csv(folder/pred_file).sort_values('OriginalRowIndex').reset_index(drop=True)
        assert len(p)==11284 and p.OriginalRowIndex.is_unique
        assert np.isfinite(p[['ActualADR','PredictedADR']]).all().all()
        if reference is None: reference = p[['OriginalRowIndex','ActualADR']].copy()
        else: pd.testing.assert_frame_equal(reference,p[['OriginalRowIndex','ActualADR']],check_dtype=False)
        y = p.ActualADR.to_numpy(); e = p.PredictedADR.to_numpy()-y
        scores = dict(MAE=np.abs(e).mean(), RMSE=np.sqrt(np.mean(e**2)), R2=1-np.sum(e**2)/np.sum((y-y.mean())**2))
        np.testing.assert_allclose([scores[m] for m in METRICS],[r[m] for m in METRICS],rtol=1e-5,atol=1e-5)
        ident = milestone+'_'+model
        log = r.get('LogTarget', milestone=='M2' and model=='linear_regression')
        rows.append(dict(ID=ident,Milestone=milestone,Model=model,Algorithm=algorithm,Stage=stage,LogTarget=log,TrainingRows=r.get('TrainingRows'),ValidationRows=len(p),Features=r.get('Features'),PreparedFeatures=r.get('PreparedFeatures'),Hardware=hardware,TrainingSeconds=r.get('TrainingSeconds'),**scores))
        predictions[ident]=p
    return pd.DataFrame(rows).sort_values('MAE'),predictions

def study_tables():
    summaries,params,folds,history,importance=[],[],[],[],[]
    for key,(label,prefix,budget) in ALGOS.items():
        folder=OUT/'tuning'/key
        cfg=json.loads((folder/'best_config.json').read_text(encoding='utf-8'))
        t=pd.read_csv(folder/'optuna_trials.csv'); t=t[t.state.eq('COMPLETE')].sort_values('number').copy()
        assert len(t)==budget, (key,len(t))
        best=t.loc[t.value.idxmin()]; number=int(best.number)
        expected=cfg.get('cv_mae',cfg.get('best_cv_mae',cfg.get('best_value')))
        if expected is not None: np.testing.assert_allclose(best.value,expected)
        for name,value in cfg.get('params',cfg.get('best_params',{})).items(): params.append(dict(Algorithm=label,Trial=number,Parameter=name,Value=json.dumps(value),Type='Tuned'))
        for name,value in cfg.get('fixed_params',{}).items(): params.append(dict(Algorithm=label,Trial=number,Parameter=name,Value=json.dumps(value),Type='Fixed'))
        records=[]
        if key=='ridge':
            for i in range(5): records.append(dict(Fold=i+1,**{m:ast.literal_eval(best['user_attrs_'+a])[i] for m,a in [('MAE','fold_mae'),('RMSE','fold_rmse'),('R2','fold_r2'),('TrainingSeconds','fold_times')]}))
        elif key=='random_forest':
            cache=json.loads((folder/'fold_checkpoint.json').read_text()); par=cfg['params']; cached=cache[json.dumps(par,sort_keys=True)]
            records=[dict(Fold=int(i)+1,**v) for i,v in cached.items()]
        else:
            records=pd.read_csv(folder/'best_cv_folds.csv').to_dict('records')
        f=pd.DataFrame(records); assert len(f)==5
        # Normalize column names, while refusing unknown metric schemas.
        f=f.rename(columns={c:m for c in f for m in ['Fold','MAE','RMSE','R2','TrainingSeconds'] if c.lower().replace('_','')==m.lower()})
        if 'Fold' not in f: f['Fold']=range(1,6)
        s=dict(Algorithm=label,CompletedTrials=len(t),BestTrial=number,BestCVMAE=float(best.value))
        for m in METRICS+['TrainingSeconds']:
            if m in f: s[m+'_mean']=f[m].mean(); s[m+'_std']=f[m].std(ddof=1)
        np.testing.assert_allclose(s['MAE_mean'],best.value)
        summaries.append(s); f.insert(0,'Algorithm',label); folds.extend(f.to_dict('records'))
        t.insert(0,'Algorithm',label); t['BestSoFarMAE']=t.value.cummin(); history.append(t)
        try:
            import optuna
            import sqlite3
            from contextlib import closing
            with tempfile.TemporaryDirectory() as tmp:
                db=Path(tmp)/'study.db'
                with closing(sqlite3.connect((folder/'study.db').resolve().as_uri()+'?mode=ro',uri=True)) as source:
                    with closing(sqlite3.connect(db)) as target:
                        source.backup(target)
                storage=optuna.storages.RDBStorage('sqlite:///'+db.resolve().as_posix())
                try:
                    names=optuna.get_all_study_summaries(storage=storage)
                    assert len(names)==1
                    study=optuna.load_study(study_name=names[0].study_name,storage=storage)
                    memory=optuna.create_study(direction=study.direction)
                    memory.add_trials(study.get_trials(deepcopy=True,states=(optuna.trial.TrialState.COMPLETE,)))
                    assert len(memory.trials)==budget
                finally:
                    storage.remove_session()
                    storage.engine.dispose()
            values=optuna.importance.get_param_importances(memory,evaluator=optuna.importance.FanovaImportanceEvaluator(seed=42))
            for name,value in values.items(): importance.append(dict(Algorithm=label,Parameter=name,Importance=value,Status='Estimated fANOVA'))
        except Exception as exc:
            importance.append(dict(Algorithm=label,Parameter='',Importance=np.nan,Status=f'Unavailable: {exc}'))
    return pd.DataFrame(summaries),pd.DataFrame(params),pd.DataFrame(folds),pd.concat(history,ignore_index=True),pd.DataFrame(importance)

def investigate(preds, folds):
    """Reconstruct grouped CV and analyze existing predictions, never fit models."""
    import sys
    sys.path.insert(0,str(ROOT/'src/preprocessing'))
    from optimized_pipeline import load_optimized_development, make_cv
    X,y,V,vy,groups=load_optimized_development('regression')
    groups=np.asarray(groups)
    fold_rows=[]; extremes=[]
    for i,(tr,va) in enumerate(make_cv('regression').split(X,y,groups),1):
        assert set(groups[tr]).isdisjoint(groups[va])
        target=y.iloc[va]
        fold_rows.append(dict(Fold=i,Rows=len(va),TrainRows=len(tr),MinADR=target.min(),MaxADR=target.max(),CountADR5400=int(target.eq(5400).sum()),CountADR300Plus=int(target.ge(300).sum()),ADRStd=target.std(ddof=0)))
        for ix,val in target.nlargest(5).items():
            extremes.append(dict(Fold=i,OriginalRowIndex=ix,ActualADR=val))
    composition=pd.DataFrame(fold_rows)
    # Attribute the increase in validation squared errors by identical model inputs.
    ref=preds['M2_xgb_raw'].set_index('OriginalRowIndex')
    V=V.loc[ref.index]
    np.testing.assert_allclose(vy.loc[ref.index],ref.ActualADR)
    # Exact grouping, including missing values, rather than a probabilistic hash.
    both=pd.concat([X,V],axis=0)
    bg=both.groupby(list(both.columns),dropna=False,sort=False,observed=True).ngroup()
    tg=bg.loc[X.index]; vg=bg.loc[V.index]
    train_stats=pd.DataFrame({'Group':tg,'ADR':y}).groupby('Group').ADR.agg(['size','min','max','mean','nunique']).add_prefix('TrainADR_')
    detail=pd.DataFrame({'Group':vg,'ActualADR':ref.ActualADR})
    for key in ['M2_rf_raw','M2_rf_optuna','M2_xgb_raw','M2_xgb_optuna']:
        pred=preds[key].set_index('OriginalRowIndex').loc[detail.index,'PredictedADR']
        detail[key+'_prediction']=pred
        detail[key+'_SE']=(pred-detail.ActualADR)**2
    detail['XGB_delta_SE']=detail.M2_xgb_optuna_SE-detail.M2_xgb_raw_SE
    detail['RF_delta_SE']=detail.M2_rf_optuna_SE-detail.M2_rf_raw_SE
    agg=detail.groupby('Group').agg(Rows=('ActualADR','size'),ActualMin=('ActualADR','min'),ActualMax=('ActualADR','max'),XGB_delta_SE=('XGB_delta_SE','sum'),RF_delta_SE=('RF_delta_SE','sum'))
    agg=agg.join(train_stats).sort_values('XGB_delta_SE',ascending=False)
    agg['XGB_delta_MSE']=agg.XGB_delta_SE/len(detail)
    top=agg.head(20).reset_index()
    focus=detail.loc[detail.Group.isin(top.Group)].join(train_stats,on='Group').join(V.add_prefix('Input_')).reset_index()
    summary=pd.DataFrame([dict(ValidationRows=len(detail),XGB_total_delta_SE=detail.XGB_delta_SE.sum(),XGB_total_delta_MSE=detail.XGB_delta_SE.mean(),TopGroup=top.Group.iloc[0],TopGroupRows=top.Rows.iloc[0],TopGroupDeltaSE=top.XGB_delta_SE.iloc[0],TopGroupShareOfNetIncrease=top.XGB_delta_SE.iloc[0]/detail.XGB_delta_SE.sum() if detail.XGB_delta_SE.sum()!=0 else np.nan,TrainADR5400=int(y.eq(5400).sum()))])
    print('\nCV FOLD COMPOSITION (reconstructed):'); print(composition.to_string(index=False))
    print('\nTOP XGBOOST ERROR GROUPS:'); print(top.head(5).round(4).to_string(index=False))
    print('\nERROR ATTRIBUTION:'); print(summary.round(4).to_string(index=False))
    return {'cv_fold_composition':composition,'cv_extreme_targets':pd.DataFrame(extremes),'xgb_error_groups':top,'xgb_error_group_records':focus,'xgb_error_attribution':summary}

def main():
    metrics,preds=collect(); cv,params,folds,history,importance=study_tables()
    comparison=[]
    for label in ['Random Forest','XGBoost','Ridge']:
        subset=metrics[metrics.Algorithm.eq(label)]; a=subset[subset.Stage.eq('baseline')].iloc[0]; b=subset[subset.Stage.eq('tuned')].iloc[0]
        comparison.append(dict(Algorithm=label,Baseline=a.ID,Tuned=b.ID,**{f'{m}_{k}':v for m in METRICS for k,v in [('baseline',a[m]),('tuned',b[m]),('change',b[m]-a[m])]},MAE_reduction_pct=100*(a.MAE-b.MAE)/a.MAE))
    errors=[]; bands=[]; worst=[]
    for ident,p in preds.items():
        e=p.PredictedADR-p.ActualADR; a=e.abs()
        errors.append(dict(ID=ident,Bias_pred_minus_actual=e.mean(),MedianAE=a.median(),P90AE=a.quantile(.9),P95AE=a.quantile(.95),MaxAE=a.max(),PctRowsWithin10ADR=100*(a<=10).mean(),NegativePredictions=int((p.PredictedADR<0).sum())))
        q=p.assign(Error=e,AbsError=a,PriceBand=pd.cut(p.ActualADR,[-np.inf,50,100,150,200,300,np.inf],right=False))
        for band,g in q.groupby('PriceBand',observed=True): bands.append(dict(ID=ident,PriceBand=str(band),Rows=len(g),MAE=g.AbsError.mean(),RMSE=np.sqrt((g.Error**2).mean()),Bias=g.Error.mean()))
        worst.append(q.nlargest(20,'AbsError').assign(ID=ident))
    linear=metrics[metrics.Algorithm.eq('Linear Regression')].sort_values('Milestone')
    tables={'all_models_metrics':metrics,'milestone_comparison':linear,'baseline_vs_tuned':pd.DataFrame(comparison),'cross_validation_summary':cv,'best_cv_folds':folds,'best_hyperparameters':params,'optuna_history':history,'parameter_importance':importance,'training_time_comparison':metrics[['ID','Hardware','TrainingSeconds']],'error_analysis':pd.DataFrame(errors),'error_by_adr_range':pd.DataFrame(bands),'largest_errors':pd.concat(worst,ignore_index=True)}
    tables.update(investigate(preds,folds))
    DEST.mkdir(parents=True,exist_ok=True)
    for name,t in tables.items(): t.to_csv(DEST/(name+'.csv'),index=False)
    print(metrics[['ID',*METRICS]].round(4).to_string(index=False)); print('\n',cv.round(4).to_string(index=False))
    print(f'VERIFIED {len(metrics)} configurations; exported {len(tables)} tables. No training or test evaluation.')

if __name__=='__main__': main()
