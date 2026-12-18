"""Pilot 4: lambda by leave-one-patient-out CV, certification of the held-out intervals at rho = 0, at the convex-hull radii, and over a rho sweep (no control used)."""
import os, pickle, numpy as np
os.environ.setdefault("PILOT_DATA", "data4/all28_int.pkl"); TAG = os.environ.get("TAG", ""); GROUPS = os.environ.get("GRPS", "CTRL,RZ,BZ,IZ,FZ").split(",")
import lib3 as L
DELTA = 0.05; HULL = pickle.load(open(f"data6/hull{TAG}.pkl", "rb")); QS = [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9]
RG = np.concatenate([[0.0], np.geomspace(1e-4, 12, 70)]); out = {}
def verd(a, bn, ok, rho):
    """a,bn: (S,C,K), ok (S,C) -> E,D,N bool (S,C)"""
    S_, C, K = a.shape; E = np.zeros((S_, C), bool); D = E.copy(); N_ = E.copy()
    for i in range(S_):
        m = ok[i]
        if not m.any(): continue
        eta = rho * bn[i][m]; lo = 1 - (a[i][m] + eta) ** 2; hi = 1 - np.maximum(0, a[i][m] - eta) ** 2; e, d, n = L.verdict(lo, hi, DELTA); E[i, m] = e; D[i, m] = d; N_[i, m] = n
    return E, D, N_
for g in GROUPS:
    d = pickle.load(open(f"data6/jg_{g}.pkl", "rb")); lams = d["lams"]; a_all = d["a"]; ok = d["ok"]; tags = d["tags"]; pats = np.array(d["patients"]); S_, C = ok.shape
    cv = np.array([np.nanmean(a_all[li] ** 2) for li in range(len(lams))]); li = int(cv.argmin()); a = a_all[li]; bn = d["bn"][li]; an = d["an"][li]
    valid = ok & ~np.isnan(a[:, :, 0])
    r = 1 - a ** 2; rin = d["inr"][li]; res = dict(lams=lams, cv=cv, lam=lams[li], ok=int(valid.sum()), nconc=C, tags=tags, bn_med=float(np.nanmedian(bn)))
    # descriptive transferability
    rmax = np.nanmax(r, axis=2); res["frac_r05_heldout"] = float(np.nanmean(rmax[valid] > 0.05)); res["frac_r05_insec"] = float(np.nanmean(np.nanmax(rin, axis=2)[valid] > 0.05))
    fam = np.array([t.split(":")[0] if not t.startswith(("ball", "eden", "bump")) else t for t in tags]); res["fam"] = {}
    for f in dict.fromkeys(fam):
        m = fam == f; v = valid[:, m]; res["fam"][f] = dict(held=float(np.nanmean(np.nanmax(r[:, m], 2)[v] > 0.05)), insec=float(np.nanmean(np.nanmax(rin[:, m], 2)[v] > 0.05)), med_held=float(np.nanmedian(r[:, m, 5][v])), med_in=float(np.nanmedian(rin[:, m, 5][v])))
    res["sweep"] = []
    for rho in RG:
        E, D, N_ = verd(a, bn, ok, rho); res["sweep"].append((rho, int((E & valid).sum()), int((D & valid).sum()), int((N_ & valid).sum())))
    def at(rho):
        E, D, N_ = verd(a, bn, ok, rho); En, Dn, Nn = verd(an, bn, ok, rho); U = valid & ~E & ~D & ~N_
        # patient-level: concept certified in >=1 / >=2 patients
        def pl(X):
            cnt = np.zeros(C, int)
            for p in set(pats): cnt += X[pats == p].any(0)
            return int((cnt >= 1).sum()), int((cnt >= 2).sum())
        return dict(rho=rho, n=int(valid.sum()), E=int((E & valid).sum()), D=int((D & valid).sum()), N=int((N_ & valid).sum()), U=int(U.sum()), En=int((En & valid).sum()), Dn=int((Dn & valid).sum()), E_pat=pl(E & valid), D_pat=pl(D & valid))
    res["rho0"] = at(0.0); res["hull"] = {q: at(HULL[g][q]["rho_bar"]) for q in QS}
    # critical radius of each nominal event
    E0, D0, _ = verd(a, bn, ok, 0.0); ev = (E0 | D0) & valid; rc = np.zeros(ev.sum())
    for rho in RG:
        E, D, _ = verd(a, bn, ok, rho); rc = np.where((E | D)[ev], rho, rc)
    res["rho_crit"] = rc; res["n_events0"] = int(ev.sum()); res["ev_tags"] = fam[np.where(ev)[1]]
    out[g] = res
    print(g, "lam", res["lam"], "cv", np.round(cv, 3), "eval", res["ok"], "P(rmax>.05) held %.3f in-sec %.3f" % (res["frac_r05_heldout"], res["frac_r05_insec"]), "bn_med %.3f" % res["bn_med"], flush=True)
    print("  rho0", res["rho0"]); print("  rho_crit median", np.median(rc) if len(rc) else None, "events", res["n_events0"])
    for q in QS: h = res["hull"][q]; print("  hull q=%.2f rho=%.3f E=%d D=%d N=%d U=%d (null E/D %d/%d)" % (q, h["rho"], h["E"], h["D"], h["N"], h["U"], h["En"], h["Dn"]))
pickle.dump(out, open(f"data6/certify{TAG}.pkl", "wb"))
