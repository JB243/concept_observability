import os, pickle, numpy as np
os.environ.setdefault("PILOT_DATA", "data4/all28_int.pkl")
import lib3 as L
def tally(m, n):
    return dict(n=n, gt0=int((m > 0).sum()), gt_half=int((m > 0.025).sum()), gt_delta=int((m > 0.05).sum()))
out = {}
P = pickle.load(open("data5/protocol.pkl", "rb")); grp = {s: L.DATA[s]["cond"] for s in L.SAMPLES}
for lam in (3.0, 0.3):
    ms = {g: [] for g in ["CTRL", "RZ", "BZ", "IZ", "FZ"]}
    for s in L.SAMPLES:
        r = 1 - P[s]["app_a"][lam].astype(float) ** 2; ms[grp[s]].append(r[:, 1:-1].max(1) - np.maximum(r[:, 0], r[:, -1]))
    allm = np.concatenate([np.concatenate(v) for v in ms.values()]); out[f"persection lam={lam}"] = tally(allm, len(allm))
    for g, v in ms.items(): out[f"persection lam={lam} {g}"] = tally(np.concatenate(v), sum(len(x) for x in v))
for g, tag in [("CTRL", ""), ("RZ", ""), ("BZ", ""), ("IZ", ""), ("FZ", ""), ("ALL", "_ALL")]:
    J = pickle.load(open(f"data6/jg_{g}.pkl", "rb")); SMY = pickle.load(open(f"data6/summary{tag}.pkl", "rb"))[g]; li = J["lams"].index(SMY["lam"]); a = J["a"][li]; ok = J["ok"] & ~np.isnan(a[:, :, 0]); r = 1 - a ** 2
    m = (r[:, :, 1:-1].max(2) - np.maximum(r[:, :, 0], r[:, :, -1]))[ok]; t = tally(m, int(ok.sum()))
    eta = SMY["rho_hat"] * J["bn"][li]; lo = 1 - (a + eta) ** 2; hi = 1 - np.maximum(0, a - eta) ** 2; t["certified"] = int((((lo[:, :, 1:-1].max(2) - np.maximum(hi[:, :, 0], hi[:, :, -1])) > 0.05) & ok).sum()); out[f"shared {g}"] = t
for k, v in out.items(): print(k, v)
