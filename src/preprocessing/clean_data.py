from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data' / 'H2.csv'
SPLITS = ROOT / 'outputs' / 'splits' / 'split_assignments.csv'
OUT = ROOT / 'outputs' / 'audit'


def main():
    df = pd.read_csv(DATA)
    assignments = pd.read_csv(SPLITS)
    if len(df) != len(assignments) or assignments['OriginalRowIndex'].tolist() != list(range(len(df))):
        raise ValueError('Dataset and original split assignments do not align.')
    if set(assignments['Partition']) != {'Train', 'Validation', 'Test'}:
        raise ValueError('Unexpected partition labels.')

    # Require all guest counts to be known before declaring zero guests.
    zero_guests = df[['Adults', 'Children', 'Babies']].sum(axis=1, min_count=3).eq(0)
    zero_nights = df[['StaysInWeekendNights', 'StaysInWeekNights']].sum(axis=1, min_count=2).eq(0)
    eligibility = assignments.copy()
    eligibility['ZeroGuests'] = zero_guests
    eligibility['ZeroNights'] = zero_nights
    eligibility['Eligible'] = ~(zero_guests | zero_nights)
    OUT.mkdir(parents=True, exist_ok=True)
    eligibility.to_csv(OUT / 'modeling_eligibility.csv', index=False)

    # Report training counts only; do not inspect test outcomes.
    train = eligibility.loc[eligibility['Partition'].eq('Train')]
    summary = pd.DataFrame([{
        'OriginalTrainingRows': len(train),
        'ZeroGuests': int(train['ZeroGuests'].sum()),
        'ZeroNights': int(train['ZeroNights'].sum()),
        'Both': int((train['ZeroGuests'] & train['ZeroNights']).sum()),
        'Excluded': int((~train['Eligible']).sum()),
        'Remaining': int(train['Eligible'].sum()),
    }])
    summary.to_csv(OUT / 'cleaning_train_summary.csv', index=False)
    print(summary.to_string(index=False))
    print('Saved:', OUT / 'modeling_eligibility.csv')
    print('Original dataset and partition assignments unchanged.')
    print('The integrated modeling pipeline uses this eligibility file.')


if __name__ == '__main__':
    main()
