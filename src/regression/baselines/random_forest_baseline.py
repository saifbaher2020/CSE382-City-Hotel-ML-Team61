"""Random Forest baseline comparison on development data only."""
import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'preprocessing'))
from optimized_pipeline import ROOT, load_optimized_development, make_optimized_pipeline


def main(smoke=False):
    X, y, V, vy, groups = load_optimized_development('regression')
    if (y < 0).any():
        raise ValueError('Negative training ADR requires review before log transform')
    folder = ROOT / 'outputs' / 'milestone2' / 'regression' / ('diagnostics/random_forest_smoke' if smoke else 'baselines/random_forest')
    folder.mkdir(parents=True, exist_ok=True)
    if smoke:
        X = X.iloc[:1000]
        y = y.iloc[:1000]
        V = V.iloc[:200]
        vy = vy.iloc[:200]
    rows = []
    print(f'RANDOM FOREST | train={X.shape} | validation={V.shape} | smoke={smoke}', flush=True)
    for name, log_target in [('rf_raw', False), ('rf_log', True)]:
        model = RandomForestRegressor(n_estimators=3 if smoke else 100, random_state=42, n_jobs=2)
        pipe = make_optimized_pipeline('regression', model, log_target=log_target)
        print(f'Training {name}...', flush=True)
        start = perf_counter()
        pipe.fit(X, y)
        elapsed = perf_counter() - start
        pred = pipe.predict(V)
        if not np.isfinite(pred).all():
            raise ValueError(f'Non-finite predictions: {name}')
        row = dict(Model=name, LogTarget=log_target, TrainingRows=len(X), Features=X.shape[1],
                   PreparedFeatures=len(pipe.named_steps['preprocessor'].get_feature_names_out()),
                   TrainingSeconds=elapsed, Rows=len(V), MAE=mean_absolute_error(vy, pred),
                   RMSE=np.sqrt(mean_squared_error(vy, pred)), R2=r2_score(vy, pred))
        pd.DataFrame({'OriginalRowIndex': V.index, 'ActualADR': vy.to_numpy(), 'PredictedADR': pred}).to_csv(folder / f'{name}_predictions.csv', index=False)
        path = folder / f'{name}_pipeline.joblib'
        joblib.dump(pipe, path, compress=3)
        reloaded = joblib.load(path)
        np.testing.assert_allclose(pred[:10], reloaded.predict(V.iloc[:10]))
        del reloaded, pipe
        (folder / f'{name}_config.json').write_text(json.dumps({'log_target': log_target, 'model_params': model.get_params(), 'features': list(X.columns), 'smoke': smoke}, indent=2), encoding='utf-8')
        rows.append(row)
        pd.DataFrame(rows).to_csv(folder / 'metrics.csv', index=False)
        print(pd.DataFrame([row]).round(4).to_string(index=False), flush=True)
    print(f'Results: {folder}\nNo final test evaluation.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true', help='Small wiring test only; not a baseline result')
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        main(args.smoke)
