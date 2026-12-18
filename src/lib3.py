"""Pilot 3 library: all-28-sample data, exhaustive random spatial concept family, ridge recoverability,
sound beta (plan + Prop.2 fixed point), margin verdicts, positive control, rho_pass bisection."""
import os, numpy as np, pickle, scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra

DATA = pickle.load(open(os.environ.get("PILOT_DATA", "data3/all28.pkl"), "rb"))
SAMPLES = list(DATA.keys())
ALPHAS = np.round(np.linspace(0, 1, 11), 2)
DELTA = 0.05
PLANT_COORD = 38

# ---------------------------------------------------------------- graph
def adjacency(idx):
    N, k = idx.shape
    A = sp.csr_matrix((np.ones(N * k), (np.repeat(np.arange(N), k), idx.ravel())), shape=(N, N))
    return ((A + A.T) > 0).astype(float).tocsr()

def unit(Y):
    Y = Y - Y.mean(0, keepdims=True); n = np.linalg.norm(Y, axis=0, keepdims=True); n[n == 0] = 1
    return Y / n

# ---------------------------------------------------------------- region generators (all origin-neutral: geometry only)
def _seeds(rng, N, n):
    """stratified seeds: concatenated random permutations, so every spot is a seed equally often"""
    reps = int(np.ceil(n / N)) + 1
    return np.concatenate([rng.permutation(N) for _ in range(reps)])[:n]

def balls(A, fracs, rng, cov=10, cap=600):
    """hop-distance balls with random tie-break: spots with the m smallest (hops + U(0,1)). returns dict scale->(N,n) indicator"""
    N = A.shape[0]; out = {}
    for f in fracs:
        n = int(min(cap, np.ceil(cov / f))); m = max(3, int(round(f * N))); S = _seeds(rng, N, n)
        H = dijkstra(A, directed=False, unweighted=True, indices=S)            # (n, N) hop distance
        H = np.where(np.isinf(H), 1e6, H) + rng.rand(*H.shape)
        sel = np.argpartition(H, m - 1, axis=1)[:, :m]
        Y = np.zeros((N, n), np.float32); Y[sel, np.arange(n)[:, None]] = 1; out[f] = Y
    return out

def eden(A, fracs, rng, cov=10, cap=400):
    """Eden growth: add a uniformly random frontier spot until m spots -> irregular, non-convex blobs"""
    N = A.shape[0]; ind, ptr = A.indices, A.indptr; out = {}
    for f in fracs:
        n = int(min(cap, np.ceil(cov / f))); m = max(3, int(round(f * N))); S = _seeds(rng, N, n); Y = np.zeros((N, n), np.float32)
        for c, s in enumerate(S):
            inside = np.zeros(N, bool); inside[s] = True; fr = list(ind[ptr[s]:ptr[s + 1]]); infr = np.zeros(N, bool); infr[fr] = True; cnt = 1
            while cnt < m and fr:
                j = rng.randint(len(fr)); v = fr[j]; fr[j] = fr[-1]; fr.pop(); infr[v] = False
                if inside[v]: continue
                inside[v] = True; cnt += 1
                for w in ind[ptr[v]:ptr[v + 1]]:
                    if not inside[w] and not infr[w]: infr[w] = True; fr.append(w)
            Y[inside, c] = 1
        out[f] = Y
    return out

def bumps(xy, d0, fracs, rng, cov=10, cap=400):
    N = len(xy); out = {}
    for f in fracs:
        n = int(min(cap, np.ceil(cov / f))); S = _seeds(rng, N, n); m = f * N
        R = np.sqrt(m * (np.sqrt(3) / 2) * d0 ** 2 / np.pi); h = R / 1.5
        d2 = ((xy[S][:, None, :] - xy[None, :, :]) ** 2).sum(2)               # (n,N)
        out[f] = np.exp(-d2 / (2 * h * h)).T.astype(np.float32)
    return out

def voronoi(xy, ks, rng, ndraw=6):
    """random Voronoi partitions of the section into k domains; every cell is a concept (tissue-domain-like)"""
    N = len(xy); out = {}
    for k in ks:
        cols = []
        for _ in range(ndraw):
            c = xy[rng.choice(N, k, replace=False)]; lab = ((xy[:, None, :] - c[None]) ** 2).sum(2).argmin(1)
            for j in range(k):
                v = (lab == j).astype(np.float32)
                if 3 <= v.sum() <= N - 3: cols.append(v)
        out[k] = np.stack(cols, 1)
    return out

def pairs(A, fracs, rng, n=150):
    """signed two-region concepts of disjoint balls: union (A+B) and contrast (A-B); the template of an emergence / disappearance"""
    N = A.shape[0]; U_, C_ = [], []
    for _ in range(n):
        f = fracs[rng.randint(len(fracs))]; m = max(3, int(round(f * N))); s1 = rng.randint(N)
        h1 = dijkstra(A, directed=False, unweighted=True, indices=s1); h1 = np.where(np.isinf(h1), 1e6, h1) + rng.rand(N)
        a = np.zeros(N, np.float32); a[np.argsort(h1)[:m]] = 1
        far = np.where(a == 0)[0]; s2 = far[rng.randint(len(far))]
        h2 = dijkstra(A, directed=False, unweighted=True, indices=s2); h2 = np.where(np.isinf(h2), 1e6, h2) + rng.rand(N); h2[a > 0] = 1e7
        b = np.zeros(N, np.float32); b[np.argsort(h2)[:m]] = 1
        U_.append(a + b); C_.append(a - b)
    return {"pair_union": np.stack(U_, 1), "pair_contrast": np.stack(C_, 1)}

FR_BALL = [0.01, 0.02, 0.04, 0.08, 0.16, 0.32]
FR_EDEN = [0.02, 0.05, 0.10, 0.20]
KS_VOR = [2, 3, 4, 6, 8, 12, 16, 24]
FR_PAIR = [0.02, 0.05, 0.10]

def family(s, seed):
    """exhaustive random spatial concept family for sample s. returns Y (N,C) unit-centered, tags (C,) 'type:scale'"""
    d = DATA[s]; A = adjacency(d["idx"]); rng = np.random.RandomState(seed)
    parts = {}
    for f, Y in balls(A, FR_BALL, rng).items(): parts[f"ball:{f}"] = Y
    for f, Y in eden(A, FR_EDEN, rng).items(): parts[f"eden:{f}"] = Y
    for f, Y in bumps(d["xy"], d["d0"], FR_EDEN, rng).items(): parts[f"bump:{f}"] = Y
    for k, Y in voronoi(d["xy"], KS_VOR, rng).items(): parts[f"vor:{k}"] = Y
    for t, Y in pairs(A, FR_PAIR, rng).items(): parts[f"{t}:mix"] = Y
    tags = np.concatenate([[k] * v.shape[1] for k, v in parts.items()])
    Y = unit(np.hstack(list(parts.values())).astype(np.float64))
    return Y, tags

# ---------------------------------------------------------------- recoverability
def mixZ(U, V, a): return (1 - a) * U + a * V

def gram_pack(Zs):
    """per alpha: centred Z, eigen-decomposition of Z^T Z (d x d): gives spectral norm and smax(lam) cheaply"""
    out = []
    for Z in Zs:
        Zc = Z - Z.mean(0, keepdims=True); w, Vv = np.linalg.eigh(Zc.T @ Zc); out.append((Zc, np.maximum(w, 0), Vv))
    return out

def resid_a(pack, Y, lam):
    """a[c,k] = ||e_c(alpha_k)||_2 for ridge decoder in d-space"""
    res = np.empty((Y.shape[1], len(pack)))
    for k, (Zc, w, Vv) in enumerate(pack):
        B = Vv @ ((Vv.T @ (Zc.T @ Y)) / (w[:, None] + lam)); R = Y - Zc @ B; res[:, k] = np.linalg.norm(R, axis=0)
    return res

def znorm(pack): return np.array([np.sqrt(w.max()) for _, w, _ in pack])
def smax_vec(pack, lam): return np.array([np.max(np.sqrt(w) / (w + lam)) for _, w, _ in pack])

def beta_plan(zn, rho, lam): return np.minimum(1.0, np.minimum(rho / np.sqrt(lam), (2 * zn * rho + rho ** 2) / lam))

def beta_tight(a, rho, lam, smax, iters=3000):
    """Prop. 2 (pilot 2): least fixed point of F(x) = rho*smax*m + rho*sqrt(rt/lam) + 2 rho^2 m/lam. a:(C,K), smax:(K,)"""
    x = np.zeros_like(a)
    for _ in range(iters):
        m = np.minimum(1, a + x); rt = 1 - np.maximum(0, a - x) ** 2
        xn = np.minimum(1.0, rho * smax * m + rho * np.sqrt(np.maximum(rt, 0) / lam) + 2 * rho ** 2 * m / lam)
        if np.max(np.abs(xn - x)) < 1e-10: return xn
        x = xn
        if x.min() >= 1: return np.ones_like(a)
    return np.ones_like(a)

def beta_sound(a, zn, smax, rho, lam):
    if rho <= 0: return np.zeros_like(a)
    return np.minimum(beta_plan(zn, rho, lam)[None, :], beta_tight(a, rho, lam, smax))

def intervals(a, b):
    return 1 - np.minimum(1, a + b) ** 2, 1 - np.maximum(0, a - b) ** 2

def verdict(lo, hi, delta=DELTA):
    """E: certified emergence >= delta, D: certified disappearance >= delta, N: certified absence of both (>= delta)"""
    Lc = np.minimum(lo[:, 0], lo[:, -1]); Uc = np.maximum(hi[:, 0], hi[:, -1])
    E = (lo[:, 1:-1] > Uc[:, None] + delta).any(1); Dn = (hi[:, 1:-1] < Lc[:, None] - delta).any(1)
    mxl = np.maximum(lo[:, 0], lo[:, -1]); mnh = np.minimum(hi[:, 0], hi[:, -1])
    N_ = ((hi[:, 1:-1] <= mxl[:, None] + delta) & (lo[:, 1:-1] >= mnh[:, None] - delta)).all(1)
    return E, Dn, N_ & ~E & ~Dn

# ---------------------------------------------------------------- positive control (planted emergence + disappearance)
def plant(U, V, A, rng, gam, frac=0.06):
    """The planted modification: coordinate 38 of RNA embedding U += gam on region A; coordinate 38 of IMAGE embedding V += gam on region B
    (A, B disjoint compact regions of `frac` of the spots).  Nothing else in U or V is changed."""
    N = A.shape[0]; m = int(frac * N)
    def ball(seed, forbid=None):
        h = dijkstra(A, directed=False, unweighted=True, indices=seed); h = np.where(np.isinf(h), 1e6, h) + rng.rand(N)
        if forbid is not None: h[forbid > 0] = 1e7
        v = np.zeros(N); v[np.argsort(h)[:m]] = 1; return v
    a = ball(rng.randint(N)); far = np.where(a == 0)[0]; b = ball(far[rng.randint(len(far))], a)
    U = U.copy(); V = V.copy(); U[:, PLANT_COORD] += gam * a; V[:, PLANT_COORD] += gam * b
    return U, V, unit(np.stack([a + b, a - b], 1)), a, b

def pc_certified(pack, Y, lam, rho, delta=DELTA):
    a = resid_a(pack, Y, lam); b = beta_sound(a, znorm(pack), smax_vec(pack, lam), rho, lam)
    lo, hi = intervals(a, b); E, Dn, _ = verdict(lo, hi, delta); return bool(E[0] and Dn[1]), bool(E[0]), bool(Dn[1])

def rho_pass(pack, Y, lam, delta=DELTA, rho_max=256.0, iters=16):
    """largest rho at which both planted events are certified (monotone in rho); 0 if not certified even at rho=0"""
    if not pc_certified(pack, Y, lam, 0.0, delta)[0]: return 0.0
    if pc_certified(pack, Y, lam, rho_max, delta)[0]: return rho_max
    lo_, hi_ = 0.0, rho_max
    for _ in range(iters):
        mid = 0.5 * (lo_ + hi_)
        if pc_certified(pack, Y, lam, mid, delta)[0]: lo_ = mid
        else: hi_ = mid
    return lo_

# ---------------------------------------------------------------- spatial Loewner radius of the shift hull (t=1)
def hull_rhoQ(X, idx):
    dl = X[idx] - X[:, None, :]; Q = np.einsum("njd,nje->de", dl, dl); return float(np.sqrt(np.linalg.eigvalsh(Q)[-1]))
