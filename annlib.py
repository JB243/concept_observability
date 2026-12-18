"""Annotation helpers: RNA top-20 genes (pooled mean log-normalized expression of the concept's spots, each patient equal total weight, divided among its sections)
and H&E category composition (Myocardium / Myocardium_vascular / Fibrotic_inflamed / Low_quality) of the concept vs. the background of the same sections."""
import numpy as np, scanpy as sc, anndata as ad, scipy.sparse as sp, warnings
warnings.filterwarnings("ignore")
import os; D = os.environ["PILOT_ANNOT_DIR"].rstrip("/") + "/data_/"; _C = {}
CATS = ["Myocardium", "Myocardium_vascular", "Fibrotic_inflamed", "Low_quality"]
def load(s):
    if s not in _C:
        a = ad.read_h5ad(D + f"{s}_annot.h5ad"); a.var_names_make_unique(); X = sp.csr_matrix(a.X).astype(np.float32); g = ad.AnnData(X=X); sc.pp.normalize_total(g, target_sum=1e4); sc.pp.log1p(g)
        _C[s] = (np.array(a.var_names), g.X.tocsr(), np.array(a.obs["annot"].astype(str)), a.obsm["spatial"])
    return _C[s]
def regions(col):
    """a concept column (any scale/sign) -> (plus weights, minus weights); minus only if it is a real second arm (signed contrast)"""
    col = np.asarray(col, float); mx, mn = col.max(), col.min(); lo = 0.5 * mx
    plus = np.where(col > lo, 1.0, 0.0)
    minus = np.where(col < 0.5 * mn, 1.0, 0.0) if (mn < 0 and abs(mn) > 0.5 * mx) else None
    return plus, minus
def annotate(samples, patients, weights_per_section, topn=20):
    """weights_per_section: list of (n_s,) nonnegative spot weights (zeros outside the concept). returns dict"""
    genes = None; pat_secs = {}
    for i, p in enumerate(patients):
        if weights_per_section[i].sum() > 0: pat_secs.setdefault(p, []).append(i)
    if not pat_secs: return None
    npat = len(pat_secs); acc = None; lab = np.zeros(len(CATS)); bg = np.zeros(len(CATS)); nsp = {}
    accbg = None
    for p, ii in pat_secs.items():
        for i in ii:
            g, X, an, _ = load(samples[i]); genes = g; w = weights_per_section[i]; ws = w / w.sum() * (1.0 / npat / len(ii))
            m = np.asarray(X.T @ ws).ravel(); acc = m if acc is None else acc + m
            wb = np.ones(len(w)) / len(w) / npat / len(ii); mb = np.asarray(X.T @ wb).ravel(); accbg = mb if accbg is None else accbg + mb
            for k, c in enumerate(CATS): lab[k] += ws[an == c].sum(); bg[k] += wb[an == c].sum()
            nsp[samples[i]] = int((w > 0).sum())
    top = np.argsort(-acc)[:topn]; enr = np.argsort(-(acc - accbg))[:10]
    return dict(top=[genes[j] for j in top], enriched=[genes[j] for j in enr], label=dict(zip(CATS, lab)), bg=dict(zip(CATS, bg)), n=nsp, npat=npat)
