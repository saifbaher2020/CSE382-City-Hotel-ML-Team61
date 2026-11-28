from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[2]

def main():
    folder = ROOT / 'outputs' / 'baselines_final' / 'regression'
    dest = folder / 'figures'
    dest.mkdir(parents=True,exist_ok=True)
    p = pd.read_csv(folder / 'linear_regression_predictions.csv')
    fig, ax = plt.subplots(); ax.scatter(p.ActualADR, p.PredictedADR, s=5, alpha=.25)
    ax.set(xlabel='Actual ADR', ylabel='Predicted ADR', title='Validation: actual vs predicted ADR')
    fig.tight_layout(); fig.savefig(dest / 'actual_vs_predicted.png', dpi=160); plt.close(fig)
    fig, ax = plt.subplots(); ax.hist(p.ActualADR-p.PredictedADR, bins=60); ax.set(xlabel='Residual', title='Validation residuals'); fig.tight_layout(); fig.savefig(dest/'residuals.png',dpi=160); plt.close(fig)

if __name__ == '__main__':
    main()
