"""Pilot 4: concepts that are SHARED BY CONSTRUCTION. One graph per condition group: nodes = all spots of all its sections; edges = spatial kNN within a section
(spot geometry) + k=3 nearest neighbours in the paired space [u,v] among spots of OTHER PATIENTS' sections (cross-section correspondence).  The exhaustive random
spatial family (balls, Eden blobs, graph-Gaussian bumps, random Voronoi domains, union/contrast pairs) is sampled once on this group graph; the realization of
concept c in section s is its restriction to s.  usage: 44_jointgraph.py GROUP"""
import os, sys, zlib, pickle, numpy as np, torch, scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
os.environ.setdefault("PILOT_DATA", "data4/all28_int.pkl")
import lib3 as L, lib4
g = sys.argv[1]; dev = "cuda:0"; S = L.DATA; REG = pickle.load(open(os.environ.get("REGFILE","data6/reg.pkl"), "rb"))[g]; sm = REG["samples"]
patients = [S[s]["patient"] for s in sm]; LAMS = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]; AL = L.ALPHAS; K = len(AL); KC = 3
Ns = [S[s]["N"] for s in sm]; off = np.concatenate([[0], np.cumsum(Ns)]); N = off[-1]; sec = np.concatenate([[i] * n for i, n in enumerate(Ns)]); pat = np.array([patients[i] for i in sec])
X = torch.tensor(np.vstack([np.hstack([S[s]["U"], S[s]["V"]]) for s in sm]), dtype=torch.float32, device=dev)
rows, cols = [], []
for i, s in enumerate(sm):                                                           # spatial edges within section
    idx = S[s]["idx"]; rows.append(np.repeat(np.arange(Ns[i]), idx.shape[1]) + off[i]); cols.append(idx.ravel() + off[i])
pt = torch.tensor([hash(p) % 100003 for p in pat], device=dev); crow, ccol = [], []
for a0 in range(0, N, 3000):                                                         # cross-patient feature edges
    d = torch.cdist(X[a0:a0 + 3000], X); d[pt[a0:a0 + 3000, None] == pt[None, :]] = 1e9; nn = d.topk(KC, largest=False).indices.cpu().numpy()
    crow.append(np.repeat(np.arange(a0, a0 + nn.shape[0]), KC)); ccol.append(nn.ravel())
r_ = np.concatenate(rows + crow); c_ = np.concatenate(cols + ccol); A = sp.csr_matrix((np.ones(len(r_)), (r_, c_)), shape=(N, N)); A = ((A + A.T) > 0).astype(float).tocsr()
print(g, "nodes", N, "edges", A.nnz // 2, flush=True)
rng = np.random.RandomState(zlib.crc32(("jg" + g).encode())); parts = {}
def hop(seeds, noise=True):
    H = dijkstra(A, directed=False, unweighted=True, indices=seeds); H = np.where(np.isinf(H), 1e6, H)
    return H + (rng.rand(*H.shape) if noise else 0)
def seeds(n): return rng.randint(N, size=n)
CAP = 150
for f in L.FR_BALL:
    n = min(CAP, int(np.ceil(10 / f))); m = max(3, int(round(f * N))); H = hop(seeds(n)); sel = np.argpartition(H, m - 1, axis=1)[:, :m]; Y = np.zeros((N, n), np.float32); Y[sel, np.arange(n)[:, None]] = 1; parts[f"ball:{f}"] = Y
ind, ptr = A.indices, A.indptr
for f in L.FR_EDEN:
    n = min(100, int(np.ceil(10 / f))); m = max(3, int(round(f * N))); Y = np.zeros((N, n), np.float32)
    for c, s0 in enumerate(seeds(n)):
        inside = np.zeros(N, bool); inside[s0] = True; fr = list(ind[ptr[s0]:ptr[s0 + 1]]); infr = np.zeros(N, bool); infr[fr] = True; cnt = 1
        while cnt < m and fr:
            j = rng.randint(len(fr)); v = fr[j]; fr[j] = fr[-1]; fr.pop(); infr[v] = False
            if inside[v]: continue
            inside[v] = True; cnt += 1
            for w in ind[ptr[v]:ptr[v + 1]]:
                if not inside[w] and not infr[w]: infr[w] = True; fr.append(w)
        Y[inside, c] = 1
    parts[f"eden:{f}"] = Y
for f in L.FR_EDEN:                                                                  # graph-Gaussian bumps: exp(-h^2/2s^2), s set so the total mass = f N
    n = min(CAP, int(np.ceil(10 / f))); H = hop(seeds(n), noise=False); lo = np.full(n, 0.3); hi = np.full(n, 60.0)
    for _ in range(30):
        mid = (lo + hi) / 2; mass = np.exp(-H ** 2 / (2 * mid[:, None] ** 2)).sum(1); big = mass > f * N; hi = np.where(big, mid, hi); lo = np.where(big, lo, mid)
    parts[f"bump:{f}"] = np.exp(-H ** 2 / (2 * ((lo + hi) / 2)[:, None] ** 2)).T.astype(np.float32)
for k in L.KS_VOR:
    cols_ = []
    for _ in range(4):
        H = dijkstra(A, directed=False, unweighted=True, indices=rng.choice(N, k, replace=False)) + rng.rand(k, N) * 0.5; lab = H.argmin(0)
        for j in range(k):
            v = (lab == j).astype(np.float32)
            if 3 <= v.sum() <= N - 3: cols_.append(v)
    parts[f"vor:{k}"] = np.stack(cols_, 1)
UN, CT = [], []
for _ in range(100):
    f = L.FR_PAIR[rng.randint(len(L.FR_PAIR))]; m = max(3, int(round(f * N))); h1 = hop(rng.randint(N, size=1))[0]; a = np.zeros(N, np.float32); a[np.argsort(h1)[:m]] = 1
    far = np.where(a == 0)[0]; h2 = hop(far[rng.randint(len(far))][None])[0]; h2[a > 0] = 1e7; b = np.zeros(N, np.float32); b[np.argsort(h2)[:m]] = 1; UN.append(a + b); CT.append(a - b)
parts["pair_union:mix"] = np.stack(UN, 1); parts["pair_contrast:mix"] = np.stack(CT, 1)
tags = np.concatenate([[k] * v.shape[1] for k, v in parts.items()]); T = np.hstack(list(parts.values())).astype(np.float64); C = T.shape[1]; print(g, "concepts", C, flush=True)
R = []; Tp, Tn = np.clip(T, 0, None), np.clip(-T, 0, None)
for i, s in enumerate(sm):
    sl = slice(off[i], off[i + 1]); Xs = T[sl]; n = Ns[i]; nzp = (Tp[sl] > 0).sum(0); nzn = (Tn[sl] > 0).sum(0)
    ok = (nzp >= max(3, int(0.005 * n))) & ((nzn >= 3) | (Tn.sum(0) == 0)) & (np.linalg.norm(Xs - Xs.mean(0), axis=0) > 1e-9)
    Y = np.where(ok[None, :], L.unit(Xs), 0.0); Gs, Bs = [], []
    for a in AL:
        Z = (1 - a) * S[s]["U"] + a * S[s]["V"]; Z = (Z - Z.mean(0)) / np.sqrt(n); Gs.append(Z.T @ Z); Bs.append(Y.T @ Z)
    R.append(dict(ok=ok, G=np.stack(Gs), B=np.stack(Bs)))
a, bn, ntr = lib4.pooled(R, patients, LAMS, C, K); ok = np.stack([r["ok"] for r in R])
inr = lib4.insection(R, LAMS, C, K)
nsec_eval = ok.sum(0); print(g, "evaluable frac", ok.mean().round(3), "concepts in >=2 patients' sections", float(np.mean([len(set(np.array(patients)[ok[:, c]])) >= 2 for c in range(C)])), flush=True)
print(g, "CV a^2 by lam", np.round([np.nanmean(a[li] ** 2) for li in range(len(LAMS))], 3), flush=True)
# null: same concepts, targets permuted among spots within each section (graph structure broken)
Rn = []
for i, s in enumerate(sm):
    sl = slice(off[i], off[i + 1]); n = Ns[i]; perm = rng.permutation(n); Xs = T[sl][perm]; okn = R[i]["ok"]; Y = np.where(okn[None, :], L.unit(Xs), 0.0); Bs = []
    for a_ in AL:
        Z = (1 - a_) * S[s]["U"] + a_ * S[s]["V"]; Z = (Z - Z.mean(0)) / np.sqrt(n); Bs.append(Y.T @ Z)
    Rn.append(dict(ok=okn, G=R[i]["G"], B=np.stack(Bs)))
an, bnn, _ = lib4.pooled(Rn, patients, LAMS, C, K); print(g, "NULL (permuted) CV a^2 by lam", np.round([np.nanmean(an[li] ** 2) for li in range(len(LAMS))], 3), flush=True)
pickle.dump(dict(group=g, samples=sm, patients=patients, tags=tags, lams=LAMS, alphas=AL, a=a, bn=bn, inr=inr, ntr=ntr, ok=ok, an=an, Ns=Ns, nzfrac=np.stack([(Tp[off[i]:off[i + 1]] > 0).mean(0) for i in range(len(sm))])), open(f"data6/jg_{g}.pkl", "wb"))
