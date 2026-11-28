"""Training-only ADR sensitivity; original-scale validation; no baseline overwrites."""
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
    for frame in (X, V):
        frame['HasCompany'] = presence(frame.index)
        frame['AgentCategory'] = agent_ids(frame.index)
    cutoff = float(y.quantile(.999))
    # Shift only if negative training ADR exists; no validation information used.
    shift = max(0., -float(y.min()))
    print(f'Train={len(X)} validation={len(V)} | training ADR min={y.min()} max={y.max()} | ADR=5400 count={y.eq(5400).sum()} | p99.9={cutoff:.4f} | log shift={shift}', flush=True)
    dest = ROOT / 'outputs' / 'experiments' / ('adr_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    dest.mkdir(parents=True, exist_ok=False)
    categorical = CATEGORICAL | {'AgentCategory'}
    rows = []
    predictions = {}
    for name in ('A_reference', 'B_remove_5400', 'C_remove_p999', 'D_cap_p999', 'E_log_target'):
        keep = pd.Series(True, index=y.index)
        if name == 'B_remove_5400':
            keep = ~y.eq(5400)
        elif name == 'C_remove_p999':
            keep = y.le(cutoff)
        target = y.loc[keep].copy()
        capped = 0
        if name == 'D_cap_p999':
            capped = int(target.gt(cutoff).sum())
            target = target.clip(upper=cutoff)
        elif name == 'E_log_target':
            target = np.log1p(target + shift)
        prep = create_preprocessor([c for c in X if c not in categorical],
                                   [c for c in X if c in categorical])
        pipe = Pipeline([('preprocessor', prep), ('model', model_for('regression'))])
        start = perf_counter()
        pipe.fit(X.loc[keep], target)
        pred = pipe.predict(V)
        if name == 'E_log_target':
            pred = np.expm1(pred) - shift
        if not np.isfinite(pred).all():
            raise ValueError(f'Nonfinite predictions: {name}')
        rows.append(dict(Approach=name, TrainingRows=int(keep.sum()), Removed=int((~keep).sum()),
                         Capped=capped, ValidationRows=len(V), Seconds=perf_counter()-start,
                         MAE=mean_absolute_error(vy,pred), RMSE=np.sqrt(mean_squared_error(vy,pred)),
                         R2=r2_score(vy,pred)))
        predictions[name] = pred
        print(pd.DataFrame(rows[-1:]).round(4).to_string(index=False), flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(dest/'regression_metrics.csv', index=False)
    pd.DataFrame({'OriginalRowIndex': V.index, 'Actual': vy.to_numpy(), **predictions}).to_csv(dest/'validation_predictions.csv', index=False)
    pd.DataFrame([dict(TrainingMin=y.min(),TrainingMax=y.max(),P999=cutoff,LogShift=shift,TrainingCount5400=int(y.eq(5400).sum()))]).to_csv(dest/'training_adr_audit.csv',index=False)
    print('\n'+table.round(4).to_string(index=False), flush=True)
    print(f'\nSaved: {dest}\nNo final test evaluation. No existing baseline files or models overwritten.', flush=True)

if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()
