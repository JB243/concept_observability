"""Pilot 3 step 1: load all 28 samples (stored per-sample RNA PCA U, H&E PCA V, spot coords), standardize per sample, 6-NN graph."""
import os, anndata as ad, glob, numpy as np, pandas as pd, pickle, warnings
from sklearn.neighbors import NearestNeighbors
warnings.filterwarnings("ignore")
D=os.environ["PILOT_ANNOT_DIR"].rstrip("/")+"/"   # contains metadata-Visium.csv and data_/*_annot.h5ad
meta=pd.read_csv(D+"metadata-Visium.csv").set_index("hca_sample_id")
out={}
for f in sorted(glob.glob(D+"data_/*_annot.h5ad")):
    s=f.split("/")[-1].replace("_annot.h5ad",""); a=ad.read_h5ad(f,backed="r")
    U=np.array(a.obsm["X_gex_pca"],float); V=np.array(a.obsm["X_he_pca"],float); xy=np.array(a.obsm["spatial"],float)
    st=lambda x:(x-x.mean(0))/(x.std(0)+1e-8)
    nn=NearestNeighbors(n_neighbors=7).fit(xy); dist,idx=nn.kneighbors(xy)
    out[s]=dict(U=st(U),V=st(V),xy=xy,idx=idx[:,1:],d0=float(np.median(dist[:,1])),N=len(U),
                cond=str(meta.loc[s,"major_labl"]),batch=str(meta.loc[s,"batch"]),patient=str(meta.loc[s,"patient"]))
    print(s,len(U),out[s]["cond"],out[s]["batch"],out[s]["patient"],flush=True)
pickle.dump(out,open("data3/all28.pkl","wb"))
