from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    silhouette_score, davies_bouldin_score, adjusted_rand_score)
from sklearn.exceptions import ConvergenceWarning
import warnings
from threadpoolctl import threadpool_limits
from preprocessor import create_preprocessor, finite

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs'
DEST = OUT / 'audit' / 'feature_sensitivity'
HISTORY = {'IsRepeatedGuest', 'PreviousCancellations', 'PreviousBookingsNotCanceled'}
CATEGORIES = {'MarketSegment', 'DistributionChannel', 'CustomerType'}
CONFIGS = {'A_reference': set(), 'B_no_history': HISTORY,
           'C_no_categories': CATEGORIES, 'D_conservative': HISTORY | CATEGORIES}
FORBIDDEN = {'ADR', 'IsCanceled', 'ReservationStatus', 'ReservationStatusDate',
             'AssignedRoomType', 'BookingChanges', 'DaysInWaitingList', 'DepositType',
             'RequiredCarParkingSpaces', 'TotalOfSpecialRequests', 'Agent', 'Company'}


def load_features(task, df):
    features = [s.strip() for s in (OUT / f'{task}_features.txt').read_text(encoding='utf-8').splitlines() if s.strip()]
    if not features or len(features) != len(set(features)) or not set(features).issubset(df.columns):
        raise ValueError(f'Invalid feature list: {task}')
    if FORBIDDEN.intersection(features):
        raise ValueError(f'Forbidden feature in {task}: {FORBIDDEN.intersection(features)}')
    return features


def prepare(train, val, features):
    X = train[features]
    numerical = X.select_dtypes(include=np.number).columns.tolist()
    categorical = [f for f in features if f not in numerical]
    prep = create_preprocessor(numerical, categorical)
    a = prep.fit_transform(X)
    b = prep.transform(val[features])
    if not finite(a) or not finite(b) or a.shape[1] != b.shape[1]:
        raise ValueError('Invalid prepared matrices')
    return a, b


def cluster_scores(X, labels):
    if not 2 <= len(np.unique(labels)) < len(labels):
        return np.nan, np.nan
    return (silhouette_score(X, labels),
            davies_bouldin_score(X.toarray() if sparse.issparse(X) else X, labels))


def main():
    df = pd.read_csv(ROOT / 'data' / 'H2.csv')
    splits = pd.read_csv(OUT / 'splits' / 'split_assignments.csv')
    eligible = pd.read_csv(OUT / 'audit' / 'modeling_eligibility.csv')
    keys = ['OriginalRowIndex', 'Partition']
    if len(df) != len(splits) or splits.OriginalRowIndex.tolist() != list(range(len(df))) or not splits[keys].equals(eligible[keys]):
        raise ValueError('Dataset, split and eligibility alignment failed')
    if not pd.api.types.is_bool_dtype(eligible.Eligible) or eligible.Eligible.isna().any():
        raise ValueError('Invalid eligibility flags')
    train = df.loc[splits.Partition.eq('Train') & eligible.Eligible].copy()
    val = df.loc[splits.Partition.eq('Validation') & eligible.Eligible].copy()
    if len(train) != 56354 or len(val) != 11284:
        raise ValueError('Unexpected cleaned row counts; check active project version')
    print(f'Training: {len(train)} | Validation: {len(val)}', flush=True)
    reg, clf, cluster, manifest = [], [], [], {}
    for task in ('regression', 'classification'):
        base = load_features(task, df)
        if len(base) != 19 or not (HISTORY | CATEGORIES).issubset(base):
            raise ValueError(f'Unexpected active features for {task}')
        for name, removed in CONFIGS.items():
            features = [f for f in base if f not in removed]
            a, b = prepare(train, val, features)
            row = {'Experiment': name, 'Features': len(features), 'PreparedFeatures': a.shape[1]}
            manifest[f'{task}/{name}'] = features
            if task == 'regression':
                model = LinearRegression().fit(a, train.ADR)
                y = val.ADR
                pred = model.predict(b)
                row.update(MAE=mean_absolute_error(y,pred), RMSE=np.sqrt(mean_squared_error(y,pred)), R2=r2_score(y,pred))
                reg.append(row)
            else:
                model = LogisticRegression(max_iter=1000, solver='lbfgs', random_state=42)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always', ConvergenceWarning)
                    model.fit(a, train.IsCanceled)
                y = val.IsCanceled
                pred, prob = model.predict(b), model.predict_proba(b)[:,1]
                row.update(Accuracy=accuracy_score(y,pred), Precision=precision_score(y,pred,zero_division=0),
                           Recall=recall_score(y,pred,zero_division=0), F1=f1_score(y,pred,zero_division=0),
                           ROC_AUC=roc_auc_score(y,prob), Converged=not any(issubclass(w.category, ConvergenceWarning) for w in caught))
                clf.append(row)
            print(task, name, 'complete', flush=True)
    base = load_features('clustering', df)
    if len(base) != 10 or not {'MarketSegment','CustomerType'}.issubset(base):
        raise ValueError('Unexpected clustering features')
    sample = np.random.default_rng(42).choice(len(train), size=2000, replace=False)
    for name, removed in [('A_reference', set()), ('C_no_categories', CATEGORIES)]:
        features = [f for f in base if f not in removed]
        a, _ = prepare(train, val, features)
        labels = MiniBatchKMeans(n_clusters=3, random_state=42, batch_size=1024, n_init=10, max_iter=100).fit_predict(a)
        if name == 'A_reference':
            reference_X, reference_labels = a[sample], labels
        own_s, own_d = cluster_scores(a[sample], labels[sample])
        common_s, common_d = cluster_scores(reference_X, labels[sample])
        cluster.append({'Experiment': name, 'Features': len(features), 'PreparedFeatures': a.shape[1],
                        'SilhouetteOwn': own_s, 'DBOwn': own_d, 'SilhouetteCommon': common_s,
                        'DBCommon': common_d, 'ARIvsReference': adjusted_rand_score(reference_labels, labels)})
        manifest[f'clustering/{name}'] = features
        print('clustering', name, 'complete', flush=True)
    DEST.mkdir(parents=True, exist_ok=True)
    for name, rows in [('regression', reg), ('classification', clf), ('clustering', cluster)]:
        table = pd.DataFrame(rows)
        print('\n' + name.upper() + '\n' + table.round(4).to_string(index=False))
        table.to_csv(DEST / f'{name}_sensitivity.csv', index=False)
    (DEST / 'feature_configurations.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('\nSaved:', DEST)
    print('No test predictions evaluated. Original feature lists, models and pipelines unchanged.')


if __name__ == '__main__':
    # Bound native parallelism to avoid oversubscription during the audit.
    with threadpool_limits(limits=4):
        main()
