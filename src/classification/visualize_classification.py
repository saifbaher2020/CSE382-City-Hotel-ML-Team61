from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[2]

def main():
    folder = ROOT / 'outputs' / 'baselines_final' / 'classification'
    dest = folder / 'figures'
    dest.mkdir(parents=True,exist_ok=True)
    from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay
    p = pd.read_csv(folder / 'logistic_regression_predictions.csv')
    for name, display in [('confusion_matrix', ConfusionMatrixDisplay.from_predictions(p.ActualIsCanceled,p.Prediction)), ('roc_curve', RocCurveDisplay.from_predictions(p.ActualIsCanceled,p.Probability)), ('precision_recall', PrecisionRecallDisplay.from_predictions(p.ActualIsCanceled,p.Probability))]:
        display.figure_.tight_layout(); display.figure_.savefig(dest / (name+'.png'),dpi=160); plt.close(display.figure_)

if __name__ == '__main__':
    main()
