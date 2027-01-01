"""Run original notebook and report label-free clustering metrics."""
import argparse, json, os
from pathlib import Path
import numpy as np
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import euclidean_distances
def run(data_dir):
    notebook=Path(__file__).with_name("image_clustering.ipynb").resolve()
    env={};prev=os.getcwd()
    try:
        os.chdir(data_dir)
        for cell in json.loads(notebook.read_text())["cells"]:
            if cell["cell_type"]=="code":exec(compile("".join(cell["source"]),str(notebook),"exec"),env)
    finally:os.chdir(prev)
    X=env["data"];T=env["test_data"]
    configs=[("k10 random pixels","centroids_i_k1"),("k10 random rows","centroids_ii_k1"),("k10 block means","centroids_iii_k1"),("k10 selected rows","centroides_iv_k1"),("k20 random pixels","centroids_i_k2"),("k20 random rows","centroids_ii_k2"),("k20 block means","centroids_iii_k2")]
    out={}
    for name,key in configs:
        c=env[key];d=euclidean_distances(X,c,squared=True);labels=d.argmin(1)
        sil=float(silhouette_score(X,labels,sample_size=min(1000,len(X)),random_state=42)) if len(np.unique(labels))>1 else None
        out[name]={"mean_squared_distance":float(d.min(1).mean()),"silhouette_sample_1000":sil,"cluster_sizes":np.bincount(labels,minlength=len(c)).tolist(),"test_mean_squared_distance":float(euclidean_distances(T,c,squared=True).min(1).mean())}
    return {"training_shape":list(X.shape),"test_shape":list(T.shape),"seed":42,"metrics":out}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("data");p.add_argument("--output",default="results/metrics.json");args=p.parse_args()
    r=run(args.data);out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(r,indent=2)+"\n");print(json.dumps(r["metrics"],indent=2))
