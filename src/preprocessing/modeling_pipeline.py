"""Reusable development-data and model pipeline helpers. Run directly to validate."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedGroupKFold, GroupKFold
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import mean_absolute_error, roc_auc_score
from threadpoolctl import threadpool_limits
from preprocessor import create_preprocessor, finite

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs'
POLICY = OUT / 'audit' / 'final_feature_policy'
TARGETS = {'regression': 'ADR', 'classification': 'IsCanceled', 'clustering': None}
SUPERVISED = ('LeadTime','ArrivalDateYear','ArrivalDateMonth','ArrivalDateWeekNumber',
    'ArrivalDateDayOfMonth','StaysInWeekendNights','StaysInWeekNights','Adults',
    'Children','Babies','Meal','Country','MarketSegment','DistributionChannel',
    'ReservedRoomType','CustomerType')
CLUSTERING = ('LeadTime','StaysInWeekendNights','StaysInWeekNights','Adults',
    'Children','Babies','Meal','ReservedRoomType')
EXPECTED = {'regression': SUPERVISED, 'classification': SUPERVISED, 'clustering': CLUSTERING}
CATEGORICAL = {'ArrivalDateMonth','Meal','Country','MarketSegment','DistributionChannel','ReservedRoomType','CustomerType'}


def load_development(task):
    """Return raw X_train, y_train, X_val, y_val, training duplicate-group IDs."""
    features = (POLICY / f'{task}_features.txt').read_text(encoding='utf-8').splitlines()
    features = tuple(s.strip() for s in features if s.strip())
    if features != EXPECTED[task]:
        raise ValueError(f'Feature policy differs from approved configuration: {task}')
    df = pd.read_csv(ROOT / 'data' / 'H2.csv')
    splits = pd.read_csv(OUT / 'splits' / 'split_assignments.csv')
    eligibility = pd.read_csv(OUT / 'audit' / 'modeling_eligibility.csv')
    keys = ['OriginalRowIndex','Partition']
    if len(df) != len(splits) or splits.OriginalRowIndex.tolist() != list(range(len(df))) or not splits[keys].equals(eligibility[keys]):
        raise ValueError('Dataset, split and eligibility alignment failed')
    if set(splits.Partition) != {'Train','Validation','Test'} or not pd.api.types.is_bool_dtype(eligibility.Eligible) or eligibility.Eligible.isna().any():
        raise ValueError('Invalid split or eligibility flags')
    dev = splits.Partition.isin(['Train','Validation'])
    d = df.loc[dev]
    expected = ~(d[['Adults','Children','Babies']].sum(axis=1,min_count=3).eq(0) |
                 d[['StaysInWeekendNights','StaysInWeekNights']].sum(axis=1,min_count=2).eq(0))
    if not eligibility.loc[dev,'Eligible'].equals(expected):
        raise ValueError('Eligibility flags differ from agreed rules')
    tr = df.loc[splits.Partition.eq('Train') & eligibility.Eligible]
    va = df.loc[splits.Partition.eq('Validation') & eligibility.Eligible]
    if (len(tr),len(va)) != (56354,11284):
        raise ValueError('Unexpected development row counts')
    groups = pd.util.hash_pandas_object(tr,index=False).to_numpy()  # El hash 3ala el full original row, abl ma ne5tar el features; index mesh da5el.
    vg = pd.util.hash_pandas_object(va,index=False).to_numpy()  # Nafs el hashing lel validation 3ashan ne2aren el groups.
    if not set(groups).isdisjoint(vg):  # Law fe nafs full-row group fel etneen, nwa2af 3ashan el leakage risk.
        raise ValueError('Identical full records cross train/validation')
    target = TARGETS[task]
    yt = tr[target].copy() if target else None
    yv = va[target].copy() if target else None
    if target and (not np.isfinite(yt).all() or not np.isfinite(yv).all()):
        raise ValueError('Invalid supervised target')
    if task == 'classification' and (set(yt.unique()) != {0,1} or set(yv.unique()) != {0,1}):
        raise ValueError('Invalid classification labels')
    return tr[list(features)].copy(), yt, va[list(features)].copy(), yv, groups  # Bnraga3 el selected features w el group IDs separately; el hash mesh model input.


def make_pipeline(task, model, reducer=None, dense=False):
    """Return an UNFITTED pipeline; pass raw features to fit/search/predict."""
    features = EXPECTED[task]
    numerical = [c for c in features if c not in CATEGORICAL]
    categorical = [c for c in features if c in CATEGORICAL]
    prep = create_preprocessor(numerical, categorical)
    if isinstance(reducer, LinearDiscriminantAnalysis) and task != 'classification':
        raise ValueError('LDA reduction is restricted to classification')
    if dense or isinstance(reducer, (PCA, LinearDiscriminantAnalysis)):
        prep.set_params(sparse_threshold=0.0)
    steps = [('preprocessor', prep)]
    if reducer is not None:
        steps.append(('reducer', clone(reducer)))
    steps.append(('model', clone(model)))
    return Pipeline(steps)


# Fel cross-validation kaman, kol duplicate group lazem yefdal fe nafs el fold.
def make_cv(task, n_splits=5):
    if task == 'classification':
        return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)  # Classification: groups separated w class balance approximate.
    if task == 'regression':
        return GroupKFold(n_splits=n_splits, shuffle=True, random_state=42)  # Regression: group separation men 8eir stratification 3ala el target.
    raise ValueError('Use an unsupervised evaluation protocol for clustering')


def smoke_check():
    """Check actual full training folds; no model or output files written."""
    for task, model in [('regression', LinearRegression()),
                        ('classification', LogisticRegression(max_iter=1000, solver='lbfgs', random_state=42)),
                        ('clustering', MiniBatchKMeans(n_clusters=3, random_state=42,batch_size=1024,n_init=10,max_iter=100))]:
        X,y,V,vy,groups = load_development(task)
        print(f'\n{task.upper()}: raw training={X.shape}, validation={V.shape}', flush=True)
        if task != 'clustering':
            coverage = np.zeros(len(X), dtype=int)  # Bn3ed kam marra kol training row et7at fel held-out folds.
            for i,(a,b) in enumerate(make_cv(task, n_splits=3).split(X,y,groups),1):  # 3 folds lel architecture check bas; groups betetb3at lel splitter.
                if not set(groups[a]).isdisjoint(groups[b]):  # Check en el fold training w held-out mafeehomsh nafs group.
                    raise ValueError('Duplicate group crosses CV fold')
                coverage[b] += 1  # Kol held-out row yet7seb marra fel fold da.
                pipe = make_pipeline(task,model)
                pipe.fit(X.iloc[a],y.iloc[a])  # El preprocessing w model yetfit 3ala training part beta3 el fold bas.
                pred = pipe.predict(X.iloc[b])
                if not np.isfinite(pred).all():
                    raise ValueError('Nonfinite predictions')
                prep = pipe.named_steps['preprocessor']
                if not finite(prep.transform(X.iloc[b])):
                    raise ValueError('Nonfinite transformed values')
                score = (mean_absolute_error(y.iloc[b],pred) if task == 'regression' else
                         roc_auc_score(y.iloc[b],pipe.predict_proba(X.iloc[b])[:,1]))
                print(f'  Fold {i}: train={len(a)}, held-out={len(b)}, group overlap=0, {"MAE" if task=="regression" else "ROC-AUC"}={score:.4f}', flush=True)
            if not np.all(coverage == 1):  # Lazem kol row teb2a held-out marra wa7da bas.
                raise ValueError('Invalid fold coverage')
        else:
            pipe = make_pipeline(task,model).fit(X)
            labels = pipe.predict(X)
            if len(np.unique(labels)) != 3 or not finite(pipe.named_steps['preprocessor'].transform(X)):
                raise ValueError('Invalid clustering smoke check')
            print('  Full training pipeline: 3 clusters | PASSED', flush=True)
    # Check reducer wiring on a deterministic training-only subset, not a model comparison.
    X,y,_,_,_ = load_development('classification')
    sample = np.random.default_rng(42).choice(len(X),size=2000,replace=False)
    for reducer in [PCA(n_components=5,random_state=42),LinearDiscriminantAnalysis(n_components=1)]:
        pipe = make_pipeline('classification',LogisticRegression(max_iter=1000),reducer=reducer)
        pipe.fit(X.iloc[sample],y.iloc[sample])
        if not np.isfinite(pipe.predict_proba(X.iloc[sample[:10]])).all():
            raise ValueError('Reducer pipeline smoke check failed')
        print(f'  {type(reducer).__name__} wiring: PASSED',flush=True)
    print('\nALL ARCHITECTURE CHECKS PASSED')
    print('No final test evaluation; no existing files or saved models changed.')
    print('CV scores above are smoke-check results, not final model selection.')


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        smoke_check()
