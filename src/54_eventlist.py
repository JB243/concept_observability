import pickle, numpy as np, csv, os
rows = []
PS = pickle.load(open("data6/persample_events.pkl", "rb"))
for e in PS["events"]: rows.append(["per-section 5.1.4-5.1.5", e["g"], e["s"], "", e["c"], e["tag"], "E" if e["kind"] == "E0" else e["kind"], "certified" if e["kind"] == "D" else "nominal", "lambda=%g" % e["lam"], round(e["margin"], 4)])
for g, tag in [("CTRL", ""), ("RZ", ""), ("BZ", ""), ("IZ", ""), ("FZ", ""), ("ALL", "_ALL")]:
    J = pickle.load(open(f"data6/jg_{g}.pkl", "rb")); SMY = pickle.load(open(f"data6/summary{tag}.pkl", "rb"))[g]; li = J["lams"].index(SMY["lam"]); a = J["a"][li]; bn = J["bn"][li]; ok = J["ok"] & ~np.isnan(a[:, :, 0])
    for rho, lab in [(0.0, "nominal"), (SMY["rho_hat"], "certified")]:
        eta = rho * bn; lo = 1 - (a + eta) ** 2; hi = 1 - np.maximum(0, a - eta) ** 2; Lc = np.minimum(lo[:, :, 0], lo[:, :, -1]); Uc = np.maximum(hi[:, :, 0], hi[:, :, -1]); mE = lo[:, :, 1:-1].max(2) - Uc; mD = Lc - hi[:, :, 1:-1].min(2)
        for kind, M in (("E", mE), ("D", mD)):
            for i, c in zip(*np.where((M > 0.05) & ok)): rows.append(["shared 5.1.6", g, J["samples"][i], J["patients"][i], c, J["tags"][c], kind, lab, "lambda=%g rho=%g" % (SMY["lam"], rho), round(float(M[i, c]), 4)])
OUT = os.environ.get("EVENTS_CSV", "pilot4_observability_events.csv")
with open(OUT, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["analysis", "group", "section", "patient", "concept_index", "family:scale", "kind", "status", "settings", "margin"]); w.writerows(rows)
print(len(rows))
