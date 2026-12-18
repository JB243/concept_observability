"""Pilot 4: original convex-hull radius (plan.pdf 5.1.6) with the sections of a condition group.  Neighbourhood of spot i (section s) = itself + spots of
OTHER PATIENTS' sections of the same group within distance r in the paired space [u,v]; r = q-quantile of cross-patient 1-NN distances (set before any
sweep). Admissible perturbation = convex combination of the neighbours; rho(s) = max over {U,V} of min(Frobenius bound, Loewner bound) / sqrt(n_s)
(rows = the registered rows used by the decoder).  rho_bar = max over sections (smallest common radius)."""
import pickle, numpy as np, torch
dev = "cuda:0"; import os; TAG = os.environ.get("TAG", ""); S = pickle.load(open(os.environ.get("PILOT_DATA", "data4/all28_int.pkl"), "rb")); REG = pickle.load(open(os.environ.get("REGFILE", "data6/reg.pkl"), "rb")); QS = [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9]
def tt(x): return torch.tensor(np.ascontiguousarray(x), dtype=torch.float32, device=dev)
out = {}
for g, R in REG.items():
    sm = R["samples"]; pat = {s: S[s]["patient"] for s in sm}; X = {s: tt(np.hstack([S[s]["U"], S[s]["V"]])) for s in sm}; dd = S[sm[0]]["U"].shape[1]
    nn1 = {}
    for s in sm:
        oth = [t for t in sm if pat[t] != pat[s]]; Xo = torch.cat([X[t] for t in oth]); nn1[s] = torch.cdist(X[s], Xo).min(1).values.cpu().numpy()
    allnn = np.concatenate(list(nn1.values())); res = {"nn1_q": np.quantile(allnn, QS)}
    for q in QS:
        r = float(np.quantile(allnn, q)); per = {}
        for s in sm:
            v = torch.ones(S[s]["N"], dtype=torch.bool, device=dev); n = int(v.sum()); oth = [t for t in sm if pat[t] != pat[s]]; Xo = torch.cat([X[t] for t in oth]); Xs = X[s][v]
            Mk = torch.cdist(Xs, Xo) <= r; cnt = Mk.sum(1); rho = 0.0; rF_ = rQ_ = 0.0
            for sl in (slice(0, dd), slice(dd, None)):
                Zs, Zo = Xs[:, sl], Xo[:, sl]; Dd = torch.cdist(Zs, Zo); rm = torch.where(Mk, Dd, torch.zeros_like(Dd)).max(1).values; rF = torch.sqrt((rm ** 2).sum()).item()
                Mf = Mk.float(); Q = Zo.T @ (Mf.sum(0)[:, None] * Zo) + Zs.T @ (Mf.sum(1)[:, None] * Zs) - Zo.T @ (Mf.T @ Zs) - Zs.T @ (Mf @ Zo)
                rQ = torch.sqrt(torch.linalg.eigvalsh(Q.double())[-1]).item(); rho = max(rho, min(rF, rQ)); rF_ = max(rF_, rF); rQ_ = max(rQ_, rQ)
            per[s] = dict(rho=rho / np.sqrt(n), rF=rF_ / np.sqrt(n), rQ=rQ_ / np.sqrt(n), cov=float((cnt > 0).float().mean()), nbr=float(cnt.float().mean()))
            del Mk
        res[q] = dict(r=r, per=per, rho_bar=max(p["rho"] for p in per.values()), rho_med=float(np.median([p["rho"] for p in per.values()])), cov_min=min(p["cov"] for p in per.values()))
        print(g, q, "r=%.2f rho_bar=%.3f med=%.3f cov_min=%.2f" % (r, res[q]["rho_bar"], res[q]["rho_med"], res[q]["cov_min"]), flush=True)
    out[g] = res
pickle.dump(out, open(f"data6/hull{TAG}.pkl", "wb"))
