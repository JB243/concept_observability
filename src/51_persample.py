"""Part A: per-section observability (Sections 5.1.4-5.1.5) at the Pilot 3.1 settings (lambda=3, rho_g). Lists certified D (and E at lambda=0.3) and annotates examples."""
import os, sys, pickle, importlib, numpy as np
os.environ.setdefault("PILOT_DATA", "data4/all28_int.pkl")
import lib3 as L, annlib; P31 = importlib.import_module("31_protocol")
P = pickle.load(open("data5/protocol.pkl", "rb")); SEL = pickle.load(open("data5/select.pkl", "rb")); lam = SEL["lam"]; rhog = SEL["rhog"]; SM = L.SAMPLES
grp = {s: L.DATA[s]["cond"] for s in SM} if "cond" in L.DATA[SM[0]] else None
LAMS = [3.0, 0.3]; res = {"lam": lam, "rhog": rhog, "events": []}
for s in SM:
    d = P[s]; g = grp[s]; zn = d["zn"]; tags = d["app_tags"]
    for lm in LAMS:
        a = d["app_a"][lm].astype(float); b = P31.beta_p(zn, rhog[g], lm)[None, :]; lo = 1 - np.minimum(1, a + b) ** 2; hi = 1 - np.maximum(0, a - b) ** 2; LE, HE, LD, HD = P31.contr(lo, hi)
        r = 1 - a ** 2; r0 = 1 - a ** 2
        for c in np.where(LE.max(1) > P31.DELTA)[0]: res["events"].append(dict(s=s, g=g, lam=lm, c=int(c), kind="E", tag=tags[c], margin=float(LE[c].max()), k=int(LE[c].argmax() + 1), r=r[c]))
        if lm == 0.3:
            b0 = 0 * b; lo0 = 1 - np.minimum(1, a + b0) ** 2; hi0 = 1 - np.maximum(0, a - b0) ** 2; LE0, _, LD0, _ = P31.contr(lo0, hi0)
            for c in np.where(LE0.max(1) > P31.DELTA)[0]: res["events"].append(dict(s=s, g=g, lam=lm, c=int(c), kind="E0", tag=tags[c], margin=float(LE0[c].max()), k=int(LE0[c].argmax() + 1), r=r[c]))
        for c in np.where(LD.max(1) > P31.DELTA)[0]: res["events"].append(dict(s=s, g=g, lam=lm, c=int(c), kind="D", tag=tags[c], margin=float(LD[c].max()), k=int(LD[c].argmax() + 1), r=r[c]))
import collections
print(collections.Counter((e["lam"], e["g"], e["kind"]) for e in res["events"]))
# example selection: D at lam=3: top 2 per group by margin; E at lam=0.3: top 6 overall
ex = []
for g in ["CTRL", "RZ", "BZ", "IZ", "FZ"]:
    dd = sorted([e for e in res["events"] if e["lam"] == 3.0 and e["g"] == g and e["kind"] == "D"], key=lambda e: -e["margin"]); seen = set()
    for e in dd:
        if e["s"] in seen: continue
        ex.append(e); seen.add(e["s"])
        if len(seen) == 2: break
ee = sorted([e for e in res["events"] if e["lam"] == 0.3 and e["kind"] == "E0"], key=lambda e: -e["margin"]); seen = set()
for e in ee:
    if e["s"] in seen: continue
    ex.append(e); seen.add(e["s"])
    if len(seen) == 6: break
need = sorted(set(e["s"] for e in ex)); fam = {}
for s in need: fam[s] = L.family(s, P31.SEEDS["app"])[0]
for e in ex:
    Y = fam[e["s"]][:, e["c"]]; plus, minus = annlib.regions(Y); n = L.DATA[e["s"]]["N"]
    e["ann_plus"] = annlib.annotate([e["s"]], [L.DATA[e["s"]]["patient"]], [plus]); e["ann_minus"] = annlib.annotate([e["s"]], [L.DATA[e["s"]]["patient"]], [minus]) if minus is not None else None
    e["Y"] = Y.astype(np.float32); e["xy"] = L.DATA[e["s"]]["xy"]; e["patient"] = L.DATA[e["s"]]["patient"]; e["frac_plus"] = float(plus.mean())
    print(e["g"], e["s"], e["patient"], "lam", e["lam"], e["kind"], e["tag"], "c", e["c"], "margin %.3f at k=%d" % (e["margin"], e["k"]), "r", np.round(e["r"], 3)); print("   top20:", ",".join(e["ann_plus"]["top"]), "| enriched:", ",".join(e["ann_plus"]["enriched"])); print("   H&E:", {k: round(v, 2) for k, v in e["ann_plus"]["label"].items()}, "bg", {k: round(v, 2) for k, v in e["ann_plus"]["bg"].items()}, "frac", round(e["frac_plus"], 3))
res["examples"] = ex; res["counts"] = collections.Counter((e["lam"], e["g"], e["kind"]) for e in res["events"])
for e in res["events"]: e.pop("r", None) if e not in ex else None
pickle.dump(res, open("data6/persample_events.pkl", "wb"))
