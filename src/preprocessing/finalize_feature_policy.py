from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs'
DEST = OUT / 'audit' / 'final_feature_policy'
HISTORY = {'IsRepeatedGuest', 'PreviousCancellations', 'PreviousBookingsNotCanceled'}
REMOVE = {'regression': HISTORY, 'classification': HISTORY,
          'clustering': {'MarketSegment', 'CustomerType'}}
EXPECTED = {'regression': 19, 'classification': 19, 'clustering': 10}


def main():
    df = pd.read_csv(ROOT / 'data' / 'H2.csv')
    splits = pd.read_csv(OUT / 'splits' / 'split_assignments.csv')
    eligibility = pd.read_csv(OUT / 'audit' / 'modeling_eligibility.csv')
    keys = ['OriginalRowIndex', 'Partition']
    if len(df) != len(splits) or splits.OriginalRowIndex.tolist() != list(range(len(df))) or not splits[keys].equals(eligibility[keys]):
        raise ValueError('Dataset, splits and eligibility are not aligned')
    if not pd.api.types.is_bool_dtype(eligibility.Eligible) or eligibility.Eligible.isna().any():
        raise ValueError('Invalid eligibility flags')
    mask = eligibility.Eligible & splits.Partition.isin(['Train', 'Validation'])
    dev = df.loc[mask].copy()
    partition = splits.loc[mask, 'Partition']
    if (int(partition.eq('Train').sum()), int(partition.eq('Validation').sum())) != (56354, 11284):
        raise ValueError('Unexpected development counts')
    DEST.mkdir(parents=True, exist_ok=True)
    summary = []
    for task, removed in REMOVE.items():
        base = [x.strip() for x in (OUT / f'{task}_features.txt').read_text(encoding='utf-8').splitlines() if x.strip()]
        if len(base) != EXPECTED[task] or len(set(base)) != len(base) or not removed.issubset(base) or not set(base).issubset(df.columns):
            raise ValueError(f'Unexpected original feature list: {task}')
        final = [f for f in base if f not in removed]
        (DEST / f'{task}_features.txt').write_text('\n'.join(final) + '\n', encoding='utf-8')
        for version, features in [('Original', base), ('Proposed', final)]:
            # Exact raw predictor equality, with missing values grouped consistently.
            groups = dev.groupby(features, dropna=False, sort=False, observed=True).ngroup()
            counts = pd.crosstab(groups, partition).reindex(columns=['Train', 'Validation'], fill_value=0)
            shared = counts.loc[(counts.Train > 0) & (counts.Validation > 0)]
            summary.append({'Task':task, 'Version':version, 'Features':len(features),
                            'DistinctGroups':len(counts), 'SharedGroups':len(shared),
                            'TrainRowsInSharedGroups':int(shared.Train.sum()),
                            'ValidationRowsInSharedGroups':int(shared.Validation.sum()),
                            'ValidationOverlapPct':100*shared.Validation.sum()/partition.eq('Validation').sum()})
    result = pd.DataFrame(summary)
    result.to_csv(DEST / 'predictor_overlap_summary.csv', index=False)
    print(result.round(4).to_string(index=False))
    print('Saved proposed feature lists and overlap summary:', DEST)
    print('Original feature lists, splits, pipelines and models unchanged.')
    print('Only eligible training and validation predictors were compared; no test outcomes inspected.')

if __name__ == '__main__':
    main()
