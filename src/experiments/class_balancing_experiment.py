"""Five balancing strategies; original development partitions only."""
from datetime import datetime
from time import perf_counter
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from threadpoolctl import threadpool_limits
from combined_feature_experiment import ROOT, load_development, agent_ids, presence, CATEGORICAL, create_preprocessor, model_for
from imblearn.over_sampling import RandomOverSampler, SMOTENC
from imblearn.under_sampling import RandomUnderSampler


def smote_prepared(X, y, prep, numerical, categorical):
    num = prep.named_transformers_['numerical']
    cat = prep.named_transformers_['categorical'].named_steps['imputer']
    z = pd.DataFrame(num.transform(X[numerical]), columns=numerical)
    cats = pd.DataFrame(cat.transform(X[categorical]), columns=categorical).astype(str)
    mixed = pd.concat([z, cats], axis=1)
    discrete = [c for c in numerical if c == 'HasCompany' or c.startswith('ArrivalDate')]
    for c in discrete:
        mixed[c] = mixed[c].astype(str)
    sampler = SMOTENC(categorical_features=[mixed.columns.get_loc(c) for c in categorical + discrete], sampling_strategy=1.0, random_state=42, k_neighbors=5)
    r, ry = sampler.fit_resample(mixed, y.reset_index(drop=True))
    raw = pd.DataFrame(num.named_steps['scaler'].inverse_transform(r[numerical].astype(float)), columns=numerical)
    for c in numerical:
        if pd.api.types.is_integer_dtype(X[c]) or c in ['Children', 'HasCompany']:
            raw[c] = raw[c].round()
    for c in categorical:
        raw[c] = r[c].astype(str).to_numpy()
    # Keep original prepared rows exactly unchanged.
    from scipy.sparse import vstack
    original = prep.transform(X)
    synthetic = prep.transform(raw.iloc[len(X):][X.columns])
    return vstack([original, synthetic], format='csr'), ry


def main():
    X, y, V, vy, groups = load_development('classification')
    X, V = X.copy(), V.copy()
    X['HasCompany'], V['HasCompany'] = presence(X.index), presence(V.index)
    X['AgentCategory'], V['AgentCategory'] = agent_ids(X.index), agent_ids(V.index)
    categorical = [c for c in X if c in CATEGORICAL | {'AgentCategory'}]
    numerical = [c for c in X if c not in categorical]
    prep = create_preprocessor(numerical, categorical)
    Z = prep.fit_transform(X, y)
    W = prep.transform(V)
    print(f'Train={len(X)} validation={len(V)} raw features={X.shape[1]} prepared={Z.shape[1]}', flush=True)
    print(f'Original train counts: {y.value_counts().sort_index().to_dict()}', flush=True)
    rows, predictions = [], {}
    for name in ['A_none','B_weighted','C_oversample','D_undersample','E_smotenc']:
        start = perf_counter()
        model = model_for('classification')
        a, b = Z, y
        if name == 'B_weighted':
            model.set_params(class_weight='balanced')
        elif name == 'C_oversample':
            a,b = RandomOverSampler(sampling_strategy=1.0,random_state=42).fit_resample(Z,y)
        elif name == 'D_undersample':
            a,b = RandomUnderSampler(sampling_strategy=1.0,random_state=42).fit_resample(Z,y)
        elif name == 'E_smotenc':
            a,b = smote_prepared(X,y,prep,numerical,categorical)
        model.fit(a,b)
        pred, prob = model.predict(W), model.predict_proba(W)[:,1]
        tn,fp,fn,tp = confusion_matrix(vy,pred,labels=[0,1]).ravel()
        counts = pd.Series(b).value_counts()
        row = dict(Approach=name, Train0=int(counts[0]), Train1=int(counts[1]), ValidationRows=len(V), Seconds=perf_counter()-start, Accuracy=accuracy_score(vy,pred), Precision=precision_score(vy,pred,zero_division=0), Recall=recall_score(vy,pred,zero_division=0), F1=f1_score(vy,pred,zero_division=0), ROC_AUC=roc_auc_score(vy,prob), TN=tn,FP=fp,FN=fn,TP=tp)
        rows.append(row)
        predictions[name], predictions[name+'_probability'] = pred,prob
        print(pd.DataFrame([row]).round(4).to_string(index=False),flush=True)
    dest = ROOT/'outputs'/'experiments'/('balancing_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    dest.mkdir(parents=True,exist_ok=False)
    pd.DataFrame(rows).to_csv(dest/'classification_metrics.csv',index=False)
    pd.DataFrame({'OriginalRowIndex':V.index,'Actual':vy.to_numpy(),**predictions}).to_csv(dest/'classification_validation_predictions.csv',index=False)
    print('\n'+pd.DataFrame(rows).round(4).to_string(index=False),flush=True)
    print(f'\nSaved: {dest}\nNo final test evaluation. No existing baseline files or models overwritten.',flush=True)

if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()
