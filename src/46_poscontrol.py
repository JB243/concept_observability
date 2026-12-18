"""Pilot 4: positive + negative control calibration of rho on the SHARED concept setting (plan2 5.1.6), to be compared with the convex-hull radius.
Planted union/contrast of two disjoint graph balls A,B (6% of the group graph) on the group graph: coordinate 38 of U += gam on A, of V += gam on B, in every section.
Targets y_E ~ 1_A+1_B, y_D ~ 1_A-1_B (shared concepts). Pooled LOPO decoder on training patients, evaluated on the held-out patient's sections.
pass(s) = both events certified in section s.  rho_pos(lam) = largest grid rho with pass-rate >= 0.9 at the smallest gamma reaching nominal pass >= 0.95.
Negative control: unplanted concepts screened for nominal stability (|r(alpha)-endpoint range| <= 0.025); rho_neg = largest rho with certified-absence rate >= 0.9.
usage: 46_poscontrol.py GROUP"""
import os, sys, zlib, pickle, numpy as np, torch, scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
os.environ.setdefault("PILOT_DATA", "data4/all28_int.pkl")
import lib3 as L, lib4
g = sys.argv[1]; dev = "cuda:0"; S = L.DATA; sm = pickle.load(open(os.environ.get("REGFILE","data6/reg.pkl"), "rb"))[g]["samples"]; patients = [S[s]["patient"] for s in sm]
LAMS = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]; AL = L.ALPHAS; K = len(AL); KC = 3; GAMS = [2, 3, 4, 6, 8, 12]; B = int(os.environ.get('NREP', 20)); DELTA = 0.05; PC = L.PLANT_COORD
RHO = np.round(np.arange(0, 0.2001, 0.0005), 4)
Ns = [S[s]["N"] for s in sm]; off = np.concatenate([[0], np.cumsum(Ns)]); N = off[-1]; sec = np.concatenate([[i] * n for i, n in enumerate(Ns)]); pat = np.array([patients[i] for i in sec])
X = torch.tensor(np.vstack([np.hstack([S[s]["U"], S[s]["V"]]) for s in sm]), dtype=torch.float32, device=dev)
rows, cols = [], []
for i, s in enumerate(sm): idx = S[s]["idx"]; rows.append(np.repeat(np.arange(Ns[i]), idx.shape[1]) + off[i]); cols.append(idx.ravel() + off[i])
pt = torch.tensor([hash(p) % 100003 for p in pat], device=dev); crow, ccol = [], []
for a0 in range(0, N, 3000):
    d = torch.cdist(X[a0:a0 + 3000], X); d[pt[a0:a0 + 3000, None] == pt[None, :]] = 1e9; nn = d.topk(KC, largest=False).indices.cpu().numpy(); crow.append(np.repeat(np.arange(a0, a0 + nn.shape[0]), KC)); ccol.append(nn.ravel())
r_ = np.concatenate(rows + crow); c_ = np.concatenate(cols + ccol); A = sp.csr_matrix((np.ones(len(r_)), (r_, c_)), shape=(N, N)); A = ((A + A.T) > 0).astype(float).tocsr()
rng = np.random.RandomState(zlib.crc32(("pc" + g).encode())); m = int(0.06 * N); Uall = np.vstack([S[s]["U"] for s in sm]); Vall = np.vstack([S[s]["V"] for s in sm])
def ball(seed, forbid=None):
    h = dijkstra(A, directed=False, unweighted=True, indices=seed); h = np.where(np.isinf(h), 1e6, h) + rng.rand(N)
    if forbid is not None: h[forbid > 0] = 1e7
    v = np.zeros(N); v[np.argsort(h)[:m]] = 1; return v
masks = []
for _ in range(B):
    a = ball(rng.randint(N)); far = np.where(a == 0)[0]; b = ball(far[rng.randint(len(far))], a); masks.append((a, b))
def verd(a, bn, ok, rho):
    E = np.zeros(ok.shape, bool); D = E.copy(); Nn = E.copy()
    for i in range(a.shape[0]):
        mm = ok[i]
        if mm.any(): eta = rho * bn[i][mm]; lo = 1 - (a[i][mm] + eta) ** 2; hi = 1 - np.maximum(0, a[i][mm] - eta) ** 2; e, d, n = L.verdict(lo, hi, DELTA); E[i, mm] = e; D[i, mm] = d; Nn[i, mm] = n
    return E, D, Nn
def design(Us, Vs, Y):    # per section list of dict(ok,G,B) for targets Y (list of (n_s,C))
    R = []
    for i in range(len(sm)):
        n = Ns[i]; Gs, Bs = [], []
        for a_ in AL:
            Z = (1 - a_) * Us[i] + a_ * Vs[i]; Z = (Z - Z.mean(0)) / np.sqrt(n); Gs.append(Z.T @ Z); Bs.append(Y[i].T @ Z)
        R.append(dict(G=np.stack(Gs), B=np.stack(Bs)))
    return R
res = dict(group=g, lams=LAMS, gams=GAMS, rho=RHO); nom = {}; pas = {}
for gam in GAMS:
    P = np.full((len(LAMS), len(RHO), B, len(sm)), np.nan, np.float32)
    for bi, (a, b) in enumerate(masks):
        Up = Uall.copy(); Vp = Vall.copy(); Up[:, PC] += gam * a; Vp[:, PC] += gam * b
        Us = [Up[off[i]:off[i + 1]] for i in range(len(sm))]; Vs = [Vp[off[i]:off[i + 1]] for i in range(len(sm))]
        Yl = []; okl = []
        for i in range(len(sm)):
            sl = slice(off[i], off[i + 1]); aa, bb = a[sl], b[sl]; n = Ns[i]; ok2 = np.array([((aa + bb) > 0).sum() >= max(3, int(0.005 * n)), (aa > 0).sum() >= max(3, int(0.005 * n)) and (bb > 0).sum() >= max(3, int(0.005 * n))])
            Yl.append(np.where(ok2[None], L.unit(np.stack([aa + bb, aa - bb], 1)), 0.0)); okl.append(ok2)
        R = design(Us, Vs, Yl)
        for i in range(len(sm)): R[i]["ok"] = okl[i]
        av, bv, _ = lib4.pooled(R, patients, LAMS, 2, K)                       # (L,S,2,K)
        okm = np.stack(okl)
        for li in range(len(LAMS)):
            for ri, rho in enumerate(RHO):
                if ri > 0 and ri % 1 == 0 and rho > 0.05 and ri % 10: continue
                E, _, _ = verd(av[li][:, 0:1], bv[li][:, 0:1], okm[:, 0:1], rho); _, D, _ = verd(av[li][:, 1:2], bv[li][:, 1:2], okm[:, 1:2], rho)
                pas_ = (E[:, 0] & D[:, 0]).astype(np.float32); pas_[~(okm[:, 0] & okm[:, 1])] = np.nan; pas_[np.isnan(av[li][:, 0, 0])] = np.nan; P[li, ri, bi] = pas_
    pas[gam] = P; r0 = np.nanmean(P[:, 0], axis=(1, 2)); print(g, "gam", gam, "nominal pass by lam", np.round(r0, 2), flush=True)
res["pass"] = pas
# negative control from shared joint-graph concepts (screened nominal stability)
d = pickle.load(open(f"data6/jg_{g}.pkl", "rb")); neg = {}
for li in range(len(LAMS)):
    a = d["a"][li]; bn = d["bn"][li]; ok = d["ok"] & ~np.isnan(a[:, :, 0]); r = 1 - a ** 2
    lo_e, hi_e = np.minimum(r[:, :, 0], r[:, :, -1]), np.maximum(r[:, :, 0], r[:, :, -1]); stab = ok & ((r[:, :, 1:-1] <= hi_e[:, :, None] + 0.025) & (r[:, :, 1:-1] >= lo_e[:, :, None] - 0.025)).all(2)
    neg[li] = []
    for rho in RHO:
        if rho > 0.05 and round(rho / 0.0005) % 10: neg[li].append(np.nan); continue
        _, _, Nn = verd(a, bn, ok, rho); neg[li].append(float(Nn[stab].mean()) if stab.any() else np.nan)
    neg[li] = np.array(neg[li]); neg[li + 100] = int(stab.sum())
res["neg"] = neg
pickle.dump(res, open(f"data6/pc_{g}.pkl", "wb")); print(g, "done", flush=True)
