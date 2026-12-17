"""Reusable optimized policy; original modeling_pipeline remains reproducible."""
import json
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyRegressor
from modeling_pipeline import ROOT, OUT, EXPECTED, CATEGORICAL, load_development, make_cv, make_pipeline
from preprocessor import create_preprocessor

OPTIMIZED = {
    'regression': EXPECTED['regression'] + ('AgentCategory',),
    'classification': EXPECTED['classification'] + ('HasCompany', 'AgentCategory'),
    'clustering': EXPECTED['clustering'],
}
OPTIMIZED_OUT = OUT / 'baselines_optimized'


def normalize_id(values, name):
    # El ID category mesh numeric quantity; missing markers lazim yet3amlo nafs el tari2a.
    tokens = values.astype('string').fillna('').str.strip()
    missing = tokens.str.upper().isin(['', 'NULL', 'NA', 'NAN', 'NONE'])
    if not tokens[~missing].str.fullmatch(r'\d+(?:\.0+)?').all():
        raise ValueError(f'Unexpected {name} ID format')
    return tokens.str.replace(r'\.0+$', '', regex=True), missing


def prepare_features(task, frame):
    """Convert raw booking inputs to the selected model input schema; no fitting."""
    x = frame[list(EXPECTED[task])].copy()
    if task == 'classification':
        _, missing = normalize_id(frame['Company'], 'Company')
        x['HasCompany'] = (~missing).astype('int64')
    if task != 'clustering':
        ids, missing = normalize_id(frame['Agent'], 'Agent')
        x['AgentCategory'] = ids.mask(missing, 'NoAgent').astype(object)
    return x[list(OPTIMIZED[task])]


def load_optimized_development(task):
    # El original loader by7afez 3ala nafs split, eligibility w duplicate group IDs.
    X,y,V,vy,groups = load_development(task)
    if task != 'clustering':
        cols = ['Agent'] if task == 'regression' else ['Agent','Company']
        raw = pd.read_csv(ROOT/'data'/'H2.csv', usecols=cols, dtype=str,
                          keep_default_na=False, na_filter=False)
        X = prepare_features(task, X.join(raw.loc[X.index]))
        V = prepare_features(task, V.join(raw.loc[V.index]))
    return X,y,V,vy,groups


def make_optimized_pipeline(task, model, reducer=None, dense=False, log_target=True):
    """Unfitted estimator. For log regression, grid keys use model__regressor__*."""
    if task == 'clustering':
        return make_pipeline(task, model, reducer=reducer, dense=dense)
    features = OPTIMIZED[task]
    cat = [c for c in features if c in CATEGORICAL | {'AgentCategory'}]
    prep = create_preprocessor([c for c in features if c not in cat], cat)
    if isinstance(reducer, LinearDiscriminantAnalysis) and task != 'classification':
        raise ValueError('LDA restricted to classification')
    if dense or isinstance(reducer, (PCA, LinearDiscriminantAnalysis)):
        prep.set_params(sparse_threshold=0.0)
    steps = [('preprocessor', prep)]
    if reducer is not None:
        steps.append(('reducer', clone(reducer)))
    estimator = clone(model)
    if task == 'regression' and log_target and not isinstance(model, DummyRegressor):
        # El inverse transformation automatic; el metrics 3ala original ADR scale.
        estimator = TransformedTargetRegressor(regressor=estimator, func=np.log1p, inverse_func=np.expm1)
    steps.append(('model', estimator))
    return Pipeline(steps)


def write_optimized_policy():
    dest = OUT/'audit'/'optimized_feature_policy'
    dest.mkdir(parents=True, exist_ok=True)
    for task, features in OPTIMIZED.items():
        (dest/f'{task}_features.txt').write_text('\n'.join(features)+'\n', encoding='utf-8')
    (dest/'policy.json').write_text(json.dumps({
        'features': OPTIMIZED, 'regression_target': 'log1p ADR; inverse expm1',
        'classification_class_weight': 'balanced', 'classification_threshold': 0.5,
        'retain_duplicates': True, 'booking_time_assumption': 'Agent and Company presence must be available at inference; source snapshot timing not independently verified',
        'dummy_regression_target': 'original ADR arithmetic mean',
    }, indent=2), encoding='utf-8')
