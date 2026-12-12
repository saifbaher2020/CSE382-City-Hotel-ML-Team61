"""Original or optimized regression baseline; development data only."""
import sys
from pathlib import Path
import argparse
import json
from time import perf_counter
import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from threadpoolctl import threadpool_limits
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'preprocessing'))
from modeling_pipeline import ROOT, load_development, make_pipeline
from optimized_pipeline import OPTIMIZED_OUT, load_optimized_development, make_optimized_pipeline, write_optimized_policy


def main(original=False):
    task = 'regression'
    models = {'dummy': DummyRegressor(strategy='mean'), 'linear_regression': LinearRegression()}
    X,y,V,vy,groups = (load_development if original else load_optimized_development)(task)
    if not original:
        if (y < 0).any():
            raise ValueError('Negative training ADR: log policy requires review')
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
        p=pipe.predict(V)
        assert np.isfinite(p).all()
        row.update(Rows=len(V),MAE=mean_absolute_error(vy,p),RMSE=np.sqrt(mean_squared_error(vy,p)),R2=r2_score(vy,p))
        pd.DataFrame({'OriginalRowIndex':V.index,'ActualADR':vy.to_numpy(),'PredictedADR':p}).to_csv(folder/f'{name}_predictions.csv',index=False)
        joblib.dump(pipe,folder/f'{name}_pipeline.joblib')
        reloaded=joblib.load(folder/f'{name}_pipeline.joblib')
        np.testing.assert_allclose(pipe.predict(X.iloc[:10]),reloaded.predict(X.iloc[:10]))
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
