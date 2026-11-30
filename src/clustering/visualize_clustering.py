from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[2]

def main():
    folder = ROOT / 'outputs' / 'baselines_final' / 'clustering'
    dest = folder / 'figures'
    dest.mkdir(parents=True,exist_ok=True)
    p = pd.read_csv(folder / 'cluster_profiles.csv',index_col=0)
    fig, ax = plt.subplots(); p.Count.plot.bar(ax=ax); ax.set(xlabel='Cluster',ylabel='Bookings',title='Training cluster sizes'); fig.tight_layout(); fig.savefig(dest/'cluster_sizes.png',dpi=160); plt.close(fig)
    values=p.drop(columns='Count'); values=(values-values.mean())/values.std().replace(0,1)
    fig, ax = plt.subplots(figsize=(9,4)); im=ax.imshow(values,aspect='auto',cmap='coolwarm'); ax.set_xticks(range(len(values.columns)),values.columns,rotation=40,ha='right'); ax.set_yticks(range(len(values)),values.index); fig.colorbar(im,ax=ax); fig.tight_layout(); fig.savefig(dest/'cluster_profiles.png',dpi=160); plt.close(fig)

if __name__ == '__main__':
    main()
