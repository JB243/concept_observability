import os, pickle, numpy as np
os.environ.setdefault("PILOT_DATA", "data4/all28_int.pkl"); TAG = os.environ.get("TAG", ""); GROUPS = os.environ.get("GRPS", "CTRL,RZ,BZ,IZ,FZ").split(",")
import lib3 as L
CE = pickle.load(open(f"data6/certify{TAG}.pkl", "rb")); HULL = pickle.load(open(f"data6/hull{TAG}.pkl", "rb")); out = {}; DELTA = 0.05
def verd(a, bn, ok, rho):
    E = np.zeros(ok.shape, bool); D = E.copy(); Nn = E.copy()
    for i in range(a.shape[0]):
        mm = ok[i]
        if mm.any(): eta = rho * bn[i][mm]; lo = 1 - (a[i][mm] + eta) ** 2; hi = 1 - np.maximum(0, a[i][mm] - eta) ** 2; e, d, n = L.verdict(lo, hi, DELTA); E[i, mm] = e; D[i, mm] = d; Nn[i, mm] = n
    return E, D, Nn
for g in GROUPS:
    pc = pickle.load(open(f"data6/pc_{g}.pkl", "rb")); lams = pc["lams"]; gams = pc["gams"]; rho = pc["rho"]; lam = CE[g]["lam"]; li = lams.index(lam)
    nom = {gm: np.nanmean(pc["pass"][gm][li, 0]) for gm in gams}; gs = next((gm for gm in gams if nom[gm] >= 0.95), None)
    def rpos(gm, l):
        P = pc["pass"][gm][l]; rate = np.array([np.nanmean(P[ri]) if not np.all(np.isnan(P[ri])) else np.nan for ri in range(len(rho))]); okr = np.where(rate >= 0.9)[0]
        return (float(rho[okr.max()]) if len(okr) else 0.0), rate
    rp, rate = rpos(gs, li) if gs else (0.0, None)
    rp_lam = {l: (rpos(gs, i)[0] if gs else 0.0) for i, l in enumerate(lams)}
    negr = np.array(pc["neg"][li]); okn = np.where(negr >= 0.9)[0]; rn = float(rho[okn.max()]) if len(okn) else 0.0
    d = pickle.load(open(f"data6/jg_{g}.pkl", "rb")); a = d["a"][li]; bn = d["bn"][li]; ok = d["ok"] & ~np.isnan(a[:, :, 0]); pats = np.array(d["patients"]); C = ok.shape[1]
    def tally(r_):
        E, D, N_ = verd(a, bn, ok, r_); U = ok & ~E & ~D & ~N_
        def pl(X): return int(sum(X[pats == p].any(0) for p in set(pats)).__ge__(2).sum())
        return dict(rho=r_, n=int(ok.sum()), E=int((E & ok).sum()), D=int((D & ok).sum()), N=int((N_ & ok).sum()), U=int(U.sum()), E2=pl(E & ok), D2=pl(D & ok))
    rhat = min(rp, rn)
    out[g] = dict(lam=lam, gam_star=gs, nom=nom, rho_pos=rp, rho_neg=rn, rho_hat=rhat, rho_pos_by_lam=rp_lam, rate=rate, neg_rate=negr, nneg=pc["neg"][li + 100], rho_grid=rho, tally=tally(rhat), tally0=tally(0.0), pass_lam_gam={gm: [np.nanmean(pc["pass"][gm][l, 0]) for l in range(len(lams))] for gm in gams})
    print(g, "lam", lam, "gamma*", gs, "nominal pass", {k: round(v, 2) for k, v in nom.items()}, "rho_pos %.4f rho_neg %.4f rho_hat %.4f (n screened %d)" % (rp, rn, rhat, out[g]["nneg"]))
    print("   rho_pos by lam", {k: round(v, 4) for k, v in rp_lam.items()}); print("   tally rho_hat", out[g]["tally"], "hull q=.01 rho", HULL[g][0.01]["rho_bar"])
rc = min(v["rho_hat"] for v in out.values()); out["common"] = rc; print("common rho (min over groups)", rc)
pickle.dump(out, open(f"data6/summary{TAG}.pkl", "wb"))
