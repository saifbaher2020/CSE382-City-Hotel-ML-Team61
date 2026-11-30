"""Final clustering baseline: approved features and training-only fitting."""
import sys
from pathlib import Path
import json
from time import perf_counter
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
from threadpoolctl import threadpool_limits
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'preprocessing'))
from modeling_pipeline import ROOT, load_development, make_pipeline
OUT = ROOT / 'outputs' / 'baselines_final'

def main():
    task = 'clustering'
    models = {'minibatch_kmeans': MiniBatchKMeans(n_clusters=3, random_state=42, batch_size=1024, n_init=10, max_iter=100)}
    X,y,V,vy,groups = load_development(task)
    folder = OUT / task
    folder.mkdir(parents=True, exist_ok=True)
    rows=[]
    print(f'\n{task.upper()} | train={X.shape} | validation={V.shape}', flush=True)
    for name, model in models.items():
        pipe=make_pipeline(task,model)
        start=perf_counter()
        pipe.fit(X,y) if y is not None else pipe.fit(X)
        seconds=perf_counter()-start
        prep=pipe.named_steps['preprocessor']
        row={'Model':name,'TrainingRows':len(X),'Features':X.shape[1], 'PreparedFeatures':len(prep.get_feature_names_out()),'TrainingSeconds':seconds}
        labels=pipe.predict(X)
        sample=np.random.default_rng(42).choice(len(X),size=min(2000,len(X)),replace=False)
        Z=prep.transform(X.iloc[sample]); ls=labels[sample]
        assert 1<len(np.unique(ls))<len(ls)
        row.update(Rows=len(sample),K=3,SilhouetteScore=silhouette_score(Z,ls),DaviesBouldinIndex=davies_bouldin_score(Z.toarray() if hasattr(Z,'toarray') else Z,ls),Inertia=pipe.named_steps['model'].inertia_)
        pd.DataFrame({'OriginalRowIndex':X.index,'Cluster':labels}).to_csv(folder/'cluster_assignments.csv',index=False)
        profiles=X.assign(Cluster=labels).groupby('Cluster').agg({c:'mean' for c in X.select_dtypes(include='number').columns})
        profiles.insert(0,'Count',pd.Series(labels).value_counts())
        profiles.to_csv(folder/'cluster_profiles.csv')
        for col in X.select_dtypes(exclude='number').columns:
            pd.crosstab(labels,X[col],normalize='index').to_csv(folder/f'cluster_profile_{col}.csv')
        joblib.dump(pipe,folder/f'{name}_pipeline.joblib')
        reloaded=joblib.load(folder/f'{name}_pipeline.joblib')
        sample_x=X.iloc[:10]
        np.testing.assert_allclose(pipe.predict(sample_x),reloaded.predict(sample_x))
        rows.append(row)
    pd.DataFrame(rows).to_csv(folder/'metrics.csv',index=False)
    (folder/'features.json').write_text(json.dumps(list(X.columns),indent=2),encoding='utf-8')
    print(pd.DataFrame(rows).round(4).to_string(index=False),flush=True)

if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()
