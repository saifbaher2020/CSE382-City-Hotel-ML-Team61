"""Compare Company and Agent jointly; development records only."""
from pathlib import Path
import sys
from datetime import datetime
from time import perf_counter
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix)
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src' / 'preprocessing'))
from modeling_pipeline import load_development, make_pipeline, CATEGORICAL
from preprocessor import create_preprocessor


def model_for(task):
    if task == 'regression':
        return LinearRegression()
    if task == 'classification':
        return LogisticRegression(max_iter=1000, solver='lbfgs', random_state=42)
    raise ValueError(task)


def agent_ids(indices):
    raw = pd.read_csv(ROOT / 'data' / 'H2.csv', usecols=['Agent'], dtype=str, keep_default_na=False, na_filter=False)
    tokens = raw.loc[indices, 'Agent'].str.strip()
    missing = tokens.str.upper().isin(['', 'NULL', 'NA', 'NAN', 'NONE'])
    if not tokens[~missing].str.fullmatch(r'\d+(?:\.0+)?').all():
        raise ValueError('Unexpected Agent ID format')
    return tokens.str.replace(r'\.0+$', '', regex=True).mask(missing, 'NoAgent')


def presence(indices):
    # Read only Company, preserve source strings including padded NULL markers.
    raw = pd.read_csv(ROOT / 'data' / 'H2.csv', usecols=['Company'],
                      dtype=str, keep_default_na=False, na_filter=False)
    tokens = raw.loc[indices, 'Company'].str.strip().str.upper()
    known = ~tokens.isin(['', 'NULL', 'NA', 'NAN', 'NONE'])
    if not tokens[known].str.fullmatch(r'\d+(?:\.0+)?').all():
        raise ValueError('Unexpected Company ID format; inspect before proceeding.')
    return known.astype('int64').rename('HasCompany')


def main():
    dest = ROOT / 'outputs' / 'experiments' / ('combined_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    dest.mkdir(parents=True, exist_ok=False)
    for task in ('regression', 'classification'):
        X, y, V, vy, groups = load_development(task)
        ids, vids = agent_ids(X.index), agent_ids(V.index)
        h, hv = ids.ne('NoAgent').astype(int), vids.ne('NoAgent').astype(int)
        company, company_val = presence(X.index), presence(V.index)
        frequencies = ids.value_counts(normalize=True)
        print(f'Unique recorded training agencies: {ids[h.eq(1)].nunique()} | unseen validation records: {(~vids.isin(frequencies.index)).sum()}', flush=True)
        print(f'\n{task.upper()} | train={len(X)} validation={len(V)} | HasAgent=1: train={h.sum()}, validation={hv.sum()} | HasCompany=1: train={company.sum()}, validation={company_val.sum()}', flush=True)
        rows, predictions = [], {}
        for name in ('A_exclude', 'B_company', 'C_agent', 'D_combined'):
            a, b = X.copy(), V.copy()
            if name in ('B_company', 'D_combined'):
                a['HasCompany'], b['HasCompany'] = company, company_val
            if name in ('C_agent', 'D_combined'):
                a['AgentCategory'], b['AgentCategory'] = ids, vids
            if name == 'A_exclude':
                pipe = make_pipeline(task, model_for(task))
            else:
                categorical = CATEGORICAL | {'AgentCategory'}
                prep = create_preprocessor([c for c in a if c not in categorical],
                                           [c for c in a if c in categorical])
                pipe = Pipeline([('preprocessor', prep), ('model', model_for(task))])
            start = perf_counter()
            pipe.fit(a, y) if y is not None else pipe.fit(a)
            row = dict(Approach=name, Features=a.shape[1], TrainingRows=len(a), ValidationRows=len(b), TrainingSeconds=perf_counter()-start)
            row['PreparedFeatures'] = pipe.named_steps['preprocessor'].transform(a.iloc[:1]).shape[1]
            pred = pipe.predict(b)
            if task == 'regression':
                row.update(MAE=mean_absolute_error(vy,pred), RMSE=np.sqrt(mean_squared_error(vy,pred)), R2=r2_score(vy,pred))
                predictions[name] = pred
            elif task == 'classification':
                prob = pipe.predict_proba(b)[:,1]
                tn,fp,fn,tp = confusion_matrix(vy,pred,labels=[0,1]).ravel()
                row.update(Accuracy=accuracy_score(vy,pred), Precision=precision_score(vy,pred,zero_division=0), Recall=recall_score(vy,pred,zero_division=0), F1=f1_score(vy,pred,zero_division=0), ROC_AUC=roc_auc_score(vy,prob), TN=tn,FP=fp,FN=fn,TP=tp)
                predictions[name] = pred
                predictions[name+'_probability'] = prob
            rows.append(row)
        table = pd.DataFrame(rows)
        table.to_csv(dest/f'{task}_metrics.csv',index=False)
        print(table.round(4).to_string(index=False),flush=True)
        if predictions:
            pd.DataFrame({'OriginalRowIndex':V.index,'Actual':vy.to_numpy(),**predictions}).to_csv(dest/f'{task}_validation_predictions.csv',index=False)
    print(f'\nSaved: {dest}\nNo final test evaluation. No existing baseline files or models overwritten.',flush=True)

if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()
