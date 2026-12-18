"""Part B/C: group-wise (or all-sample, TAG=_ALL) observability, Section 5.1.6. Regenerates the shared concept family of 44_jointgraph.py (same seed), lists certified events
at the calibrated radius and at rho=0, annotates examples. usage: 52_group.py GROUP"""
import os, sys, pickle, numpy as np
os.environ.setdefault("PILOT_DATA", "data4/all28_int.pkl"); TAG = os.environ.get("TAG", "")
g = sys.argv[1]; sys.argv = ["44", g]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "44_jointgraph.py")).read().split("R = []; Tp, Tn")[0]; exec(src)         # defines S, sm, patients, T, tags, off, Ns, N, C
import annlib
J = pickle.load(open(f"data6/jg_{g}.pkl", "rb")); SMY = pickle.load(open(f"data6/summary{TAG}.pkl", "rb"))[g]; lams = J["lams"]; li = lams.index(SMY["lam"]); rho_hat = SMY["rho_hat"]
a = J["a"][li]; bn = J["bn"][li]; ok = J["ok"] & ~np.isnan(a[:, :, 0]); r = 1 - a ** 2; pats = np.array(patients)
def lohi(rho): eta = rho * bn; return 1 - (a + eta) ** 2, 1 - np.maximum(0, a - eta) ** 2
def events(rho):
    lo, hi = lohi(rho); Lc = np.minimum(lo[:, :, 0], lo[:, :, -1]); Uc = np.maximum(hi[:, :, 0], hi[:, :, -1])
    mE = lo[:, :, 1:-1].max(2) - Uc; mD = Lc - hi[:, :, 1:-1].min(2); return (mE > 0.05) & ok, (mD > 0.05) & ok, mE, mD
E1, D1, mE, mD = events(rho_hat); E0, D0, mE0, mD0 = events(0.0)
print(g, "lam", SMY["lam"], "rho_hat", rho_hat, "E at rho_hat", E1.sum(), "D", D1.sum(), "| E at rho=0", E0.sum(), "D", D0.sum(), flush=True)
cand = []
def pick(X, M, kind, rho, k=3):
    cnt = {c: len(set(pats[np.where(X[:, c])[0]])) for c in np.where(X.any(0))[0]}
    rep = [c for c, n in cnt.items() if n >= 2]; best = sorted(cnt, key=lambda c: -M[:, c][X[:, c]].max())[:k]
    return [(c, kind, rho) for c in dict.fromkeys(rep + best)]
cand += pick(E1, mE, "E", rho_hat, 6); cand += pick(D1, mD, "D", rho_hat, 3)
if not E1.any(): cand += pick(E0, mE0, "E", 0.0, 4)                            # nominal only
if not D1.any(): cand += pick(D0, mD0, "D", 0.0, 3)
out = dict(group=g, lam=SMY["lam"], rho_hat=rho_hat, nE1=int(E1.sum()), nD1=int(D1.sum()), nE0=int(E0.sum()), nD0=int(D0.sum()), examples=[], samples=sm, patients=patients)
Xall = {}
for c, kind, rho in cand[:14]:
    col = T[:, c]; wp = []; wm = []; has_minus = (col.min() < 0)
    for i in range(len(sm)):
        w = np.clip(col[off[i]:off[i + 1]], 0, None) if ok[i, c] else np.zeros(Ns[i]); wp.append(w)
        wm.append(np.clip(-col[off[i]:off[i + 1]], 0, None) if (has_minus and ok[i, c]) else np.zeros(Ns[i]))
    ap = annlib.annotate(sm, patients, wp); am = annlib.annotate(sm, patients, wm) if has_minus else None
    X_, D_, M_ = (E1, mE, mE0) if kind == "E" else (D1, mD, mD0); ev_secs = [(sm[i], patients[i], float((mE if kind == "E" else mD)[i, c] if rho > 0 or True else 0)) for i in np.where((E1 if rho > 0 else E0)[:, c] if kind == "E" else (D1 if rho > 0 else D0)[:, c])[0]]
    ex = dict(c=int(c), kind=kind, rho=rho, tag=tags[c], ev=ev_secs, ann=ap, ann_minus=am, nsec=int(ok[:, c].sum()), npat=len(set(pats[ok[:, c]])), r={sm[i]: r[i, c] for i in np.where(ok[:, c])[0]},
              lo={sm[i]: lohi(rho)[0][i, c] for i in np.where(ok[:, c])[0]}, hi={sm[i]: lohi(rho)[1][i, c] for i in np.where(ok[:, c])[0]}, col={sm[i]: col[off[i]:off[i + 1]].astype(np.float32) for i, _ in enumerate(sm) if ev_secs and sm[i] in [e[0] for e in ev_secs]},
              xy={sm[i]: S[sm[i]]["xy"] for i in range(len(sm)) if ev_secs and sm[i] in [e[0] for e in ev_secs]})
    out["examples"].append(ex)
    print(f"{g} {kind} c{c} {tags[c]} rho={rho} sections certified {[(e[0],e[1]) for e in ev_secs]} evaluable sections {ex['nsec']} patients {ex['npat']}"); print("   top20(+):", ",".join(ap["top"]), "| enriched:", ",".join(ap["enriched"])); print("   H&E(+):", {k: round(v, 2) for k, v in ap["label"].items()}, "bg", {k: round(v, 2) for k, v in ap["bg"].items()})
    if am: print("   top20(-):", ",".join(am["top"]), "H&E(-):", {k: round(v, 2) for k, v in am["label"].items()})
pickle.dump(out, open(f"data6/events_{g}.pkl", "wb"))
