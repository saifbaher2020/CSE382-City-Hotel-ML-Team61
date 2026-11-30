"""Original or optimized classification baseline; development data only."""
import sys
from pathlib import Path
import argparse
import json
from time import perf_counter
import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from threadpoolctl import threadpool_limits
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'preprocessing'))
from modeling_pipeline import ROOT, load_development, make_pipeline
from optimized_pipeline import OPTIMIZED_OUT, load_optimized_development, make_optimized_pipeline, write_optimized_policy


def main(original=False):
    task = 'classification'
    models = {'dummy': DummyClassifier(strategy='most_frequent'), 'logistic_regression': LogisticRegression(max_iter=1000, solver='lbfgs', random_state=42, class_weight=None if original else 'balanced')}
    X,y,V,vy,groups = (load_development if original else load_optimized_development)(task)
    if not original:
        write_optimized_policy()
    folder = (ROOT/'outputs'/'baselines_final' if original else OPTIMIZED_OUT)/task
    folder.mkdir(parents=True, exist_ok=True)
    rows=[]
    print(f'\n{task.upper()} | train={X.shape} | validation={V.shape}', flush=True)
    for name, model in models.items():
        pipe=(make_pipeline if original else make_optimized_pipeline)(task,model)
        start=perf_counter()
        pipe.fit(X,y)
        seconds=perf_counter()-start
        prep=pipe.named_steps['preprocessor']
        row={'Model':name,'TrainingRows':len(X),'Features':X.shape[1], 'PreparedFeatures':len(prep.get_feature_names_out()),'TrainingSeconds':seconds}
        p=pipe.predict(V); prob=pipe.predict_proba(V)[:,1]
        assert np.isfinite(prob).all()
        row.update(Rows=len(V),Accuracy=accuracy_score(vy,p),Precision=precision_score(vy,p,zero_division=0),Recall=recall_score(vy,p,zero_division=0),F1=f1_score(vy,p,zero_division=0),ROC_AUC=roc_auc_score(vy,prob))
        pd.DataFrame({'OriginalRowIndex':V.index,'ActualIsCanceled':vy.to_numpy(),'Prediction':p,'Probability':prob}).to_csv(folder/f'{name}_predictions.csv',index=False)
        pd.DataFrame(confusion_matrix(vy,p,labels=[0,1]),index=['Actual_0','Actual_1'],columns=['Predicted_0','Predicted_1']).to_csv(folder/f'{name}_confusion_matrix.csv')
        joblib.dump(pipe,folder/f'{name}_pipeline.joblib')
        reloaded=joblib.load(folder/f'{name}_pipeline.joblib')
        np.testing.assert_allclose(pipe.predict(X.iloc[:10]),reloaded.predict(X.iloc[:10]))
        np.testing.assert_allclose(pipe.predict_proba(X.iloc[:10]),reloaded.predict_proba(X.iloc[:10]))
        rows.append(row)
    pd.DataFrame(rows).to_csv(folder/'metrics.csv',index=False)
    (folder/'features.json').write_text(json.dumps(list(X.columns),indent=2),encoding='utf-8')
    print(pd.DataFrame(rows).round(4).to_string(index=False),flush=True)

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--original',action='store_true')
    args=parser.parse_args()
    with threadpool_limits(limits=4):
        main(args.original)
