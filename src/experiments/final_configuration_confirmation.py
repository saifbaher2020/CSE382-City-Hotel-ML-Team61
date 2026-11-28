"""Confirm selected regression configuration on unchanged development holdout."""
from datetime import datetime
from time import perf_counter
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from threadpoolctl import threadpool_limits
from combined_feature_experiment import (ROOT, load_development, agent_ids, presence,
    CATEGORICAL, create_preprocessor, model_for)


def main():
    X, y, V, vy, _ = load_development('regression')
    assert len(X) == 56354 and len(V) == 11284, 'Unexpected development partition sizes'
    shift = max(0., -float(y.min()))
    rows, predictions = [], {}
    for name, company in [('A_agent_log', False), ('B_combined_log', True)]:
        a, b = X.copy(), V.copy()
        if company:
            a['HasCompany'], b['HasCompany'] = presence(a.index), presence(b.index)
        a['AgentCategory'], b['AgentCategory'] = agent_ids(a.index), agent_ids(b.index)
        categorical = CATEGORICAL | {'AgentCategory'}
        prep = create_preprocessor([c for c in a if c not in categorical],
                                   [c for c in a if c in categorical])
        pipe = Pipeline([('preprocessor', prep), ('model', model_for('regression'))])
        start = perf_counter()
        pipe.fit(a, np.log1p(y + shift))
        pred = np.expm1(pipe.predict(b)) - shift
        if not np.isfinite(pred).all():
            raise ValueError('Nonfinite predictions')
        rows.append(dict(Approach=name, RawFeatures=a.shape[1],
            PreparedFeatures=prep.transform(a.iloc[:1]).shape[1], TrainingRows=len(a),
            ValidationRows=len(b), Seconds=perf_counter()-start,
            MAE=mean_absolute_error(vy,pred), RMSE=np.sqrt(mean_squared_error(vy,pred)),
            R2=r2_score(vy,pred), MeanError=float(np.mean(pred-vy.to_numpy()))))
        predictions[name] = pred
    dest = ROOT / 'outputs' / 'experiments' / ('confirmation_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    dest.mkdir(parents=True, exist_ok=False)
    table = pd.DataFrame(rows)
    table.to_csv(dest/'regression_metrics.csv', index=False)
    pd.DataFrame({'OriginalRowIndex':V.index,'Actual':vy.to_numpy(), **predictions}).to_csv(dest/'validation_predictions.csv', index=False)
    print(table.round(4).to_string(index=False))
    print(f'\nSaved: {dest}\nNo final test evaluation. No existing files overwritten.')

if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()
