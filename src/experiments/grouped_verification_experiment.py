"""Training-only grouped verification; run from src/experiments."""
from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, adjusted_rand_score)
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits
from combined_feature_experiment import ROOT, load_development, agent_ids, presence, CATEGORICAL, create_preprocessor, model_for
from company_feature_experiment import model_for as cluster_model, scores


def prep(X):
    cat = [c for c in X if c in CATEGORICAL | {'AgentCategory'}]
    return create_preprocessor([c for c in X if c not in cat], cat)


def classifier_metrics(y, p, threshold):
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
    return dict(Accuracy=accuracy_score(y,pred), Precision=precision_score(y,pred,zero_division=0), Recall=recall_score(y,pred,zero_division=0), F1=f1_score(y,pred,zero_division=0), ROC_AUC=roc_auc_score(y,p), FPR=fp/(fp+tn), TN=tn,FP=fp,FN=fn,TP=tp)


def fit_classifier(a, y, b, weight):
    pipe = Pipeline([('preprocessor',prep(a)),('model',model_for('classification').set_params(class_weight=weight))])
    pipe.fit(a,y)
    return pipe.predict_proba(b)[:,1]


def tune_threshold(a, y, g):
    # Inner grouped out-of-fold probabilities only; never tune on outer fold.
    p = np.zeros(len(a))
    for i,j in StratifiedGroupKFold(3,shuffle=True,random_state=43).split(a,y,g):
        assert not set(g[i]) & set(g[j])
        p[j] = fit_classifier(a.iloc[i],y.iloc[i],a.iloc[j],None)
    candidates = np.arange(.25,.651,.025)
    # Maximize F1 subject to provisional FPR ceiling of 25%.
    results = [(float(t),classifier_metrics(y,p,t)) for t in candidates]
    feasible = [(t,m) for t,m in results if m['FPR'] <= .25]
    return max(feasible,key=lambda q:(q[1]['F1'],q[0]))[0] if feasible else .5


def main():
    dest = ROOT/'outputs'/'experiments'/('grouped_cv_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    dest.mkdir(parents=True,exist_ok=False)
    for task in ('regression','classification','clustering'):
        X,y,_,_,g = load_development(task)
        g = np.asarray(g)
        base = list(X.columns)
        if task != 'clustering':
            X['HasCompany'] = presence(X.index)
            X['AgentCategory'] = agent_ids(X.index)
        splitter = StratifiedGroupKFold(5,shuffle=True,random_state=42) if task=='classification' else GroupKFold(5,shuffle=True,random_state=42)
        rows = []
        for fold,(i,j) in enumerate(splitter.split(X,y,g),1):
            assert not set(g[i]) & set(g[j]), 'Group leakage'
            a,b = X.iloc[i],X.iloc[j]
            print(f'{task} fold {fold}: train={len(i)} evaluation={len(j)} group overlap=0',flush=True)
            if task=='regression':
                for name,cols,log in [('A_original',base,False),('B_agent',base+['AgentCategory'],False),('C_combined',list(X),False),('D_agent_log',base+['AgentCategory'],True),('E_combined_log',list(X),True)]:
                    target = y.iloc[i]; shift = max(0.,-float(target.min())) if log else 0.
                    pipe = Pipeline([('preprocessor',prep(a[cols])),('model',model_for(task))])
                    pipe.fit(a[cols],np.log1p(target+shift) if log else target)
                    p=pipe.predict(b[cols]); p=np.expm1(p)-shift if log else p
                    rows.append(dict(Fold=fold,Approach=name,MAE=mean_absolute_error(y.iloc[j],p),RMSE=np.sqrt(mean_squared_error(y.iloc[j],p)),R2=r2_score(y.iloc[j],p)))
            elif task=='classification':
                for name,cols,weight,tune in [('A_original',base,None,False),('B_agent',base+['AgentCategory'],None,False),('C_combined',list(X),None,False),('D_agent_weighted',base+['AgentCategory'],'balanced',False),('E_combined_weighted',list(X),'balanced',False),('F_combined_threshold',list(X),None,True)]:
                    t=tune_threshold(a[cols],y.iloc[i],g[i]) if tune else .5
                    p=fit_classifier(a[cols],y.iloc[i],b[cols],weight)
                    rows.append(dict(Fold=fold,Approach=name,Threshold=t,**classifier_metrics(y.iloc[j],p,t)))
            else:
                common=prep(a).fit(a); sample=np.random.default_rng(42).choice(len(b),min(2000,len(b)),replace=False)
                z=common.transform(b.iloc[sample]); unique=~pd.Series(g[i]).duplicated().to_numpy()
                for name,mask in [('A_retain',np.ones(len(a),dtype=bool)),('B_deduplicate',unique)]:
                    predictions=[]
                    for seed in (42,43,44):
                        model=cluster_model(task).set_params(random_state=seed)
                        pipe=Pipeline([('preprocessor',prep(a)),('model',model)])
                        pipe.fit(a.iloc[mask]); predictions.append(pipe.predict(b.iloc[sample]))
                    metrics=np.array([scores(z,p) for p in predictions]); ari=np.mean([adjusted_rand_score(predictions[k],predictions[l]) for k,l in [(0,1),(0,2),(1,2)]])
                    rows.append(dict(Fold=fold,Approach=name,Silhouette=metrics[:,0].mean(),DaviesBouldin=metrics[:,1].mean(),SeedARI=ari))
            pd.DataFrame(rows).to_csv(dest/f'{task}_folds.csv',index=False)
        table=pd.DataFrame(rows); summary=table.drop(columns='Fold').groupby('Approach').agg(['mean','std']); summary.to_csv(dest/f'{task}_summary.csv'); print(summary.round(4).to_string(),flush=True)
    print(f'Saved: {dest}\nNo final test evaluation; no existing files overwritten.',flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=4): main()
