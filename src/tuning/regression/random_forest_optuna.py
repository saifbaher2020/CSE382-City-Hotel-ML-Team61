"""Optuna RF search on training-only grouped folds; no final test evaluation."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import optuna
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'preprocessing'))
from optimized_pipeline import ROOT, load_optimized_development, make_optimized_pipeline, make_cv


def save_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def metrics(y, pred):
    if not np.isfinite(pred).all():
        raise ValueError('Non-finite predictions')
    return dict(MAE=float(mean_absolute_error(y, pred)),
                RMSE=float(np.sqrt(mean_squared_error(y, pred))),
                R2=float(r2_score(y, pred)))


def main(args):
    X, y, V, vy, groups = load_optimized_development('regression')
    if (y < 0).any():
        raise ValueError('Negative training ADR requires review')
    if args.smoke:
        X,y,groups = X.iloc[:1000],y.iloc[:1000],groups[:1000]
        V,vy = V.iloc[:200],vy.iloc[:200]
    nfold = 3 if args.smoke else 5
    budget = args.trials if args.trials is not None else (3 if args.smoke else 20)
    space = dict(n_estimators=[3,5,7] if args.smoke else [100,200,300],
                 max_depth=[15,25,40,None], min_samples_split=[2,5,10],
                 min_samples_leaf=[1,2,4], max_features=[0.3,0.6,1.0],
                 log_target=[False,True])
    folds = list(make_cv('regression', nfold).split(X,y,groups))
    for tr,va in folds:
        assert set(groups[tr]).isdisjoint(groups[va])
    folder = ROOT/'outputs'/'milestone2'/'regression'/('diagnostics/random_forest_optuna_smoke' if args.smoke else 'tuning/random_forest')
    folder.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    for frame in (X,y,V,vy):
        h.update(pd.util.hash_pandas_object(frame,index=True).to_numpy().tobytes())
    h.update(groups.tobytes())
    for tr,va in folds:
        h.update(tr.tobytes()); h.update(va.tobytes())
    prep = Path(__file__).resolve().parents[2]/'preprocessing'
    sources = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),prep/'optimized_pipeline.py',prep/'modeling_pipeline.py',prep/'preprocessor.py']}
    manifest = dict(data_hash=h.hexdigest(), sources=sources, sklearn=sklearn.__version__, optuna=optuna.__version__, numpy=np.__version__, pandas=pd.__version__, jobs=args.jobs, folds=nfold, seed=42, space=space, smoke=args.smoke, startup_trials=5, metric='mean fold MAE in original ADR units')
    mp=folder/'manifest.json'
    if mp.exists() and json.loads(mp.read_text(encoding='utf-8')) != manifest:
        raise ValueError(f'Run settings changed; archive {folder} before restarting')
    save_json(mp,manifest)
    cache_path=folder/'fold_checkpoint.json'
    cache=json.loads(cache_path.read_text(encoding='utf-8')) if cache_path.exists() else {}
    def make(params):
        params=dict(params); log=params.pop('log_target')
        return make_optimized_pipeline('regression',RandomForestRegressor(**params,random_state=42,n_jobs=args.jobs),log_target=log)
    study=optuna.create_study(study_name='rf_adr',direction='minimize',storage='sqlite:///'+(folder/'study.db').resolve().as_posix(),load_if_exists=True,sampler=optuna.samplers.TPESampler(seed=42,n_startup_trials=5),pruner=optuna.pruners.NopPruner())
    if not study.trials:
        base=dict(n_estimators=space['n_estimators'][0],max_depth=None,min_samples_split=2,min_samples_leaf=1,max_features=1.0)
        for log in (True,False):
            study.enqueue_trial(dict(base,log_target=log))
    # Requeue interrupted trials, retaining their completed folds in the separate cache.
    for t in study.get_trials(deepcopy=False,states=(optuna.trial.TrialState.RUNNING,optuna.trial.TrialState.FAIL)):
        if set(t.params)==set(space):
            key=json.dumps(t.params,sort_keys=True)
            if key in cache and not any(s.params==t.params for s in study.get_trials(deepcopy=False,states=(optuna.trial.TrialState.COMPLETE,))):
                study.enqueue_trial(t.params,skip_if_exists=False) if not any(s.state==optuna.trial.TrialState.WAITING and s.system_attrs.get('fixed_params')==t.params for s in study.trials) else None
        if t.state==optuna.trial.TrialState.RUNNING:
            study.tell(t.number,state=optuna.trial.TrialState.FAIL)
    def objective(trial):
        params={name:trial.suggest_categorical(name,values) for name,values in space.items()}
        key=json.dumps(params,sort_keys=True)
        done=cache.setdefault(key,{})
        print(f'Trial {trial.number+1} | {params}',flush=True)
        for i,(tr,va) in enumerate(folds):
            if str(i) in done:
                print(f'  Fold {i+1}/{nfold}: checkpoint reused',flush=True); continue
            print(f'  Fold {i+1}/{nfold}: training...',flush=True)
            p=make(params); start=perf_counter(); p.fit(X.iloc[tr],y.iloc[tr]); elapsed=perf_counter()-start
            row=metrics(y.iloc[va],p.predict(X.iloc[va])); row['TrainingSeconds']=elapsed
            done[str(i)]=row; save_json(cache_path,cache)
            print(f'  MAE={row["MAE"]:.4f} RMSE={row["RMSE"]:.4f} seconds={elapsed:.1f}',flush=True)
            del p
        vals=pd.DataFrame(list(done.values()))
        for m in ('MAE','RMSE','R2','TrainingSeconds'):
            trial.set_user_attr(m+'_mean',float(vals[m].mean())); trial.set_user_attr(m+'_std',float(vals[m].std(ddof=1)))
        return float(vals.MAE.mean())
    def export(s,t):
        s.trials_dataframe().to_csv(folder/'optuna_trials.csv',index=False)
    complete=len(study.get_trials(deepcopy=False,states=(optuna.trial.TrialState.COMPLETE,)))
    print(f'RF Optuna | {len(X)} training rows | {nfold} grouped folds | jobs={args.jobs} | completed={complete}/{budget}',flush=True)
    if complete<budget:
        study.optimize(objective,n_trials=budget-complete,n_jobs=1,callbacks=[export])
    best=study.best_trial
    export(study,best)
    save_json(folder/'best_config.json',dict(params=best.params,cv_mae=best.value,cv_metrics=best.user_attrs,trial=best.number))
    print(f'Best CV MAE={best.value:.4f} | {best.params}',flush=True)
    if args.benchmark:
        print('Benchmark finished; no full validation fit.',flush=True); return
    p=make(best.params); start=perf_counter(); p.fit(X,y); elapsed=perf_counter()-start
    pred=p.predict(V)
    row=dict(Model='rf_optuna',LogTarget=best.params['log_target'],TrainingRows=len(X),Rows=len(V),TrainingSeconds=elapsed,**metrics(vy,pred))
    pd.DataFrame([row]).to_csv(folder/'validation_metrics.csv',index=False)
    pd.DataFrame(dict(OriginalRowIndex=V.index,ActualADR=vy.to_numpy(),PredictedADR=pred)).to_csv(folder/'validation_predictions.csv',index=False)
    joblib.dump(p,folder/'rf_optuna_pipeline.joblib',compress=3)
    np.testing.assert_allclose(pred[:10],joblib.load(folder/'rf_optuna_pipeline.joblib').predict(V.iloc[:10]))
    print(pd.DataFrame([row]).round(4).to_string(index=False),flush=True)
    print(f'Results: {folder}\nNo final test evaluation.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--jobs',type=int,default=8)
    parser.add_argument('--trials',type=int,help='Total completed trial budget, including previous trials')
    parser.add_argument('--benchmark',action='store_true',help='Skip final refit; use --trials 1 for baseline timing')
    args=parser.parse_args()
    if args.jobs<1 or (args.trials is not None and args.trials<1): parser.error('jobs and trials must be positive')
    with threadpool_limits(limits=1): main(args)
