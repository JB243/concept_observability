import numpy as np, torch
dev = "cuda:0"
def tt(x): return torch.tensor(np.ascontiguousarray(x), dtype=torch.float64, device=dev)
def pooled(R, patients, LAMS, C, K):
    """R: list per section of dict(ok (C,), G (K,d,d), B (K,C,d)). Leave-one-patient-out pooled ridge, patient-equal weights summing to 1.
    returns a (L,S,C,K) held-out residual norm, bn (L,S,C,K) decoder norm, ntr (S,C) number of training patients"""
    pats = sorted(set(patients)); S_ = len(R); OK = np.stack([r["ok"] for r in R], 1)
    G = tt(np.stack([r["G"] for r in R])); Bm = tt(np.stack([r["B"] for r in R])); d_ = G.shape[-1]; I = torch.eye(d_, dtype=torch.float64, device=dev)
    a = np.full((len(LAMS), S_, C, K), np.nan, np.float32); bn = np.full_like(a, np.nan); ntr = np.zeros((S_, C), int)
    for p in pats:
        te = [i for i in range(S_) if patients[i] == p]; trn = [i for i in range(S_) if patients[i] != p]
        W = np.zeros((C, S_)); tp = {q_: [i for i in trn if patients[i] == q_] for q_ in set(patients[i] for i in trn)}; npat = np.zeros(C)
        for q_, ii in tp.items():
            ne = OK[:, ii].sum(1); npat += (ne > 0)
            for i in ii: W[:, i] = np.where(OK[:, i], 1.0 / np.maximum(ne, 1), 0.0)
        valid = npat >= 2; W = W / np.maximum(npat, 1)[:, None]; W[~valid] = 0
        for i in te: ntr[i] = npat
        Wt = tt(W); Ac = torch.einsum("cs,skde->kcde", Wt, G); bc = torch.einsum("cs,skcd->kcd", Wt, Bm)
        for li, lam in enumerate(LAMS):
            b = torch.linalg.solve(Ac + lam * I, bc.unsqueeze(-1)).squeeze(-1)
            for i in te:
                a2 = 1 - 2 * torch.einsum("kcd,kcd->kc", Bm[i], b) + torch.einsum("kcd,kde,kce->kc", b, G[i], b)
                av = torch.sqrt(torch.clamp(a2, min=0)).T.cpu().numpy(); bv = torch.linalg.norm(b, dim=-1).T.cpu().numpy(); m = OK[:, i] & valid; av[~m] = np.nan; bv[~m] = np.nan; a[li, i] = av; bn[li, i] = bv
    return a, bn, ntr

def insection(R, LAMS, C, K):
    """in-section (section-specific) ridge: fit and evaluate on the same section. returns r=1-||e||^2 (L,S,C,K)"""
    out = np.full((len(LAMS), len(R), C, K), np.nan, np.float32); I = None
    for i, r in enumerate(R):
        G = tt(r["G"]); B = tt(r["B"]); I = torch.eye(G.shape[-1], dtype=torch.float64, device=dev)
        for li, lam in enumerate(LAMS):
            b = torch.linalg.solve((G + lam * I)[:, None], B.unsqueeze(-1)).squeeze(-1) if False else torch.linalg.solve((G + lam * I)[:, None].expand(-1, C, -1, -1), B.unsqueeze(-1)).squeeze(-1)
            a2 = 1 - 2 * (B * b).sum(-1) + torch.einsum("kcd,kde,kce->kc", b, G, b); v = (1 - a2).T.cpu().numpy(); v[~r["ok"]] = np.nan; out[li, i] = v
    return out
