"""Training-only duplicate sensitivity; preserve existing partitions."""
from datetime import datetime
from time import perf_counter
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, adjusted_rand_score)
from threadpoolctl import threadpool_limits
from combined_feature_experiment import ROOT, load_development, agent_ids, presence, CATEGORICAL, create_preprocessor, model_for
from company_feature_experiment import model_for as cluster_model, scores


def main():
    dest = ROOT/'outputs'/'experiments'/('duplicates_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    dest.mkdir(parents=True, exist_ok=False)
    for task in ('regression','classification','clustering'):
        X,y,V,vy,groups = load_development(task)
        if task != 'clustering':
            for frame in (X,V):
                frame['HasCompany'] = presence(frame.index)
                frame['AgentCategory'] = agent_ids(frame.index)
        cat = [c for c in X if c in CATEGORICAL | {'AgentCategory'}]
        num = [c for c in X if c not in cat]
        g = pd.Series(groups,index=X.index)
        counts = g.map(g.value_counts()).to_numpy()
        unique = ~g.duplicated().to_numpy()
        print(f'\n{task.upper()} | train={len(X)} validation={len(V)} unique={unique.sum()} repeated={(~unique).sum()}',flush=True)
        sample = np.random.default_rng(42).choice(len(X),min(2000,len(X)),replace=False)
        vsample = np.random.default_rng(42).choice(len(V),min(2000,len(V)),replace=False)
        rows, predictions = [], {}
        for name in ('A_retain','B_deduplicate','C_sqrt_weight'):
            mask = unique if name=='B_deduplicate' else np.ones(len(X),dtype=bool)
            a = X.iloc[mask]; target = None if y is None else y.iloc[mask].copy()
            weights = np.ones(len(a)) if name!='C_sqrt_weight' else 1/np.sqrt(counts.astype(float))
            weights = weights / weights.mean()
            prep = create_preprocessor(num,cat)
            model = cluster_model(task) if task=='clustering' else model_for(task)
            if task=='classification':
                # Balance effective class mass after duplicate weighting.
                if name=='C_sqrt_weight':
                    labels = target.to_numpy()
                    for label in (0,1):
                        m = labels==label
                        weights[m] *= len(weights)/(2*weights[m].sum())
                else:
                    model.set_params(class_weight='balanced')
            shift = 0.
            if task=='regression':
                shift = max(0.,-float(target.min()))
                target = np.log1p(target+shift)
            pipe = Pipeline([('preprocessor',prep),('model',model)])
            start=perf_counter()
            kwargs = {'model__sample_weight':weights} if name=='C_sqrt_weight' else {}
            pipe.fit(a,target,**kwargs)
            pred=pipe.predict(V)
            row=dict(Approach=name,TrainingRows=len(a),Removed=len(X)-len(a),ValidationRows=len(V),Seconds=perf_counter()-start,PreparedFeatures=prep.transform(a.iloc[:1]).shape[1])
            if task=='regression':
                pred=np.expm1(pred)-shift
                row.update(MAE=mean_absolute_error(vy,pred),RMSE=np.sqrt(mean_squared_error(vy,pred)),R2=r2_score(vy,pred))
            elif task=='classification':
                prob=pipe.predict_proba(V)[:,1]
                tn,fp,fn,tp=confusion_matrix(vy,pred,labels=[0,1]).ravel()
                row.update(Accuracy=accuracy_score(vy,pred),Precision=precision_score(vy,pred,zero_division=0),Recall=recall_score(vy,pred,zero_division=0),F1=f1_score(vy,pred,zero_division=0),ROC_AUC=roc_auc_score(vy,prob),TN=tn,FP=fp,FN=fn,TP=tp)
                predictions[name+'_probability']=prob
            else:
                z=prep.transform(X.iloc[sample]); zv=prep.transform(V.iloc[vsample])
                if name=='A_retain': common,common_val=z,zv
                ls=pipe.predict(X.iloc[sample]); lv=pred[vsample]
                s,db=scores(z,ls); cs,cdb=scores(common,ls); vs,vdb=scores(common_val,lv)
                row.update(Silhouette=s,DaviesBouldin=db,CommonTrainSilhouette=cs,CommonTrainDB=cdb,CommonValidationSilhouette=vs,CommonValidationDB=vdb,ValidationARI=1. if name=='A_retain' else adjusted_rand_score(predictions['A_retain'],pred))
            predictions[name]=pred
            rows.append(row)
            print(pd.DataFrame([row]).round(4).to_string(index=False),flush=True)
        table=pd.DataFrame(rows)
        table.to_csv(dest/f'{task}_metrics.csv',index=False)
        out={'OriginalRowIndex':V.index,**predictions}
        if vy is not None: out['Actual']=vy.to_numpy()
        pd.DataFrame(out).to_csv(dest/f'{task}_validation_predictions.csv',index=False)
        print('\n'+table.round(4).to_string(index=False),flush=True)
    print(f'\nSaved: {dest}\nNo final test evaluation. No existing baseline files or models overwritten.',flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=4): main()
