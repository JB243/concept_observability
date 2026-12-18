"""Pilot 3 (multi-sample): condition groups, per-group joint RNA/H&E embeddings + Harmony (key=sample), shared-coordinate standardization,
mixing metrics, thinning in pooled PCA space, global sample-affinity diagnostic."""
import os, zlib, pickle, warnings, numpy as np, scanpy as sc, anndata as ad, scipy.sparse as sp, pandas as pd, torch, harmonypy
warnings.filterwarnings("ignore")
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from lib3 import DATA, SAMPLES
D=os.environ["PILOT_ANNOT_DIR"].rstrip("/")+"/data_/"
dev="cuda:0"; groups={}
for s in SAMPLES: groups.setdefault(DATA[s]["cond"],[]).append(s)
print({g:len(v) for g,v in groups.items()},flush=True)
dense=lambda M: M.toarray() if sp.issparse(M) else np.asarray(M)
def std(x): return (x-x.mean(0))/(x.std(0)+1e-8)
def harm(X,lab):
    ho=harmonypy.run_harmony(X,pd.DataFrame({"sample":lab}),"sample",max_iter_harmony=20,verbose=False); Z=np.asarray(ho.Z_corr); return Z.T if Z.shape[0]==X.shape[1] else Z
def mixing(X,lab,k=30):
    """fraction of k-NN from other samples / expected under perfect mixing (1 = perfect)"""
    Xt=torch.tensor(X,dtype=torch.float32,device=dev); lab=np.asarray(lab); u,inv=np.unique(lab,return_inverse=True); L=torch.tensor(inv,device=dev); out=np.zeros(len(X))
    cnt=np.bincount(inv); exp=1-(cnt/len(X))[inv]
    for i in range(0,len(X),4000):
        d=torch.cdist(Xt[i:i+4000],Xt); d[torch.arange(d.shape[0]),torch.arange(i,i+d.shape[0])]=1e9; nn=d.topk(k,largest=False).indices
        out[i:i+4000]=(L[nn]!=L[i:i+4000,None]).float().mean(1).cpu().numpy()
    return float(np.mean(out/exp))
def build(samples,tag,thin=True):
    ads=[]
    for s in samples:
        a=ad.read_h5ad(D+f"{s}_annot.h5ad"); a.var_names_make_unique(); ads.append(a)
    lab=np.concatenate([[s]*a.n_obs for s,a in zip(samples,ads)])
    pool=ad.concat([a[:,ads[0].var_names].copy() for a in ads],label="sample",keys=samples,index_unique="-"); pool.X=sp.csr_matrix(pool.X).astype(np.float32)
    C=pool.X.copy(); sc.pp.normalize_total(pool,target_sum=1e4); sc.pp.log1p(pool); sc.pp.highly_variable_genes(pool,n_top_genes=2000,flavor="seurat",batch_key="sample"); hv=pool.var["highly_variable"].values
    M=dense(pool.X[:,hv]); scl=StandardScaler().fit(M); pca=PCA(40,svd_solver="randomized",random_state=0).fit(scl.transform(M)); E=pca.transform(scl.transform(M)); mu,sd=E.mean(0),E.std(0)+1e-8
    U_pre=(E-mu)/sd
    feat=[]
    for a in ads:
        deep=StandardScaler().fit_transform(a.obsm["X_he_deep"])*0.7/np.sqrt(a.obsm["X_he_deep"].shape[1]); hand=StandardScaler().fit_transform(a.obsm["X_he_hand"])*0.3/np.sqrt(a.obsm["X_he_hand"].shape[1]); feat.append(np.hstack([deep,hand]))
    V_pre=std(PCA(40,random_state=0).fit_transform(np.vstack(feat)))
    U_h=harm(U_pre,lab); V_h=harm(V_pre,lab); Ug=std(U_h); Vg=std(V_h)      # group-level standardization (shared coordinates)
    mets={"mix_pre":mixing(np.hstack([U_pre,V_pre]),lab),"mix_harmony":mixing(np.hstack([Ug,Vg]),lab)}
    bat=np.array([DATA[s]["batch"] for s in lab]); mets["batchmix_pre"]=mixing(np.hstack([U_pre,V_pre]),bat); mets["batchmix_harmony"]=mixing(np.hstack([Ug,Vg]),bat) if len(set(bat))>1 else np.nan
    thinres={}
    if thin:
        rng=np.random.RandomState(zlib.crc32(tag.encode())); off=0
        for s,a in zip(samples,ads):
            n=a.n_obs; sl=slice(off,off+n); off+=n; r={}
            for e in (0.01,0.1):
                v=[]
                for b in range(2):
                    Cd=C[sl].copy(); Cd.data=rng.binomial(Cd.data.astype(np.int64),1-e).astype(np.float32); Cd.eliminate_zeros()
                    g=sc.AnnData(X=Cd); sc.pp.normalize_total(g,target_sum=1e4); sc.pp.log1p(g); M2=dense(g.X[:,hv]); Dm=(pca.transform(scl.transform(M2))-mu)/sd-U_pre[sl]; Dm=Dm-Dm.mean(0); v.append(np.linalg.norm(Dm,2))
                r[e]=float(np.mean(v))
            thinres[s]=r
    print(tag,len(samples),len(lab),mets,flush=True)
    return dict(U=Ug,V=Vg,lab=lab,mets=mets,thin=thinres,U_pre=U_pre,V_pre=V_pre)
out={"groups":groups,"res":{}}
for g,sm in groups.items(): out["res"][g]=build(sm,g)
# ---- global diagnostic: which sample pairs overlap (all 28, one joint Harmony)
G=build(SAMPLES,"ALL",thin=False); out["global"]=dict(U=G["U"],V=G["V"],lab=G["lab"],mets=G["mets"])
X=torch.tensor(np.hstack([G["U"],G["V"]]),dtype=torch.float32,device=dev); lab=G["lab"]; idx={s:i for i,s in enumerate(SAMPLES)}; L=torch.tensor([idx[s] for s in lab],device=dev); n=len(lab)
cnt=np.bincount(L.cpu().numpy(),minlength=28); P=np.zeros((28,28)); 
for i in range(0,n,3000):
    d=torch.cdist(X[i:i+3000],X); d[torch.arange(d.shape[0]),torch.arange(i,i+d.shape[0])]=1e9
    d[L[i:i+3000,None]==L[None,:]]=1e9                      # neighbours from OTHER samples only
    nn=d.topk(30,largest=False).indices; src=L[i:i+3000].cpu().numpy(); tgt=L[nn].cpu().numpy()
    for a_,t_ in zip(src,tgt):
        np.add.at(P[a_],t_,1)
Pn=P/P.sum(1,keepdims=True); tot=cnt[None,:]*np.ones((28,1)); tot=tot*(1-np.eye(28)); tot=tot/tot.sum(1,keepdims=True); Enr=Pn/np.maximum(tot,1e-12); np.fill_diagonal(Enr,np.nan)
out["enrichment"]=Enr
# split integrated embeddings back to samples
S2={}
for g,r in out["res"].items():
    for s in out["groups"][g]:
        m=r["lab"]==s; d=dict(DATA[s]); d["U"]=r["U"][m]; d["V"]=r["V"][m]; d["group"]=g; S2[s]=d
pickle.dump(S2,open("data4/all28_int.pkl","wb")); pickle.dump(out,open("data4/int_meta.pkl","wb")); print("saved",flush=True)
