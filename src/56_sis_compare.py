"""SIS-style analogue (cell_synergy's relative gain over the best unimodal endpoint) applied to concept probes with sum mixing, versus our certified verdicts. Held-out r at lambda_hat.
SIS_c = (max_k r(alpha_k) - max(r(0), r(1))) / max(r(0), r(1)), computed where max(r(0), r(1)) >= 0.05 (the ratio is unstable when the unimodal score is near 0)."""
import pickle, numpy as np
out = {}
for g, tag in [("CTRL", ""), ("RZ", ""), ("BZ", ""), ("IZ", ""), ("FZ", ""), ("ALL", "_ALL")]:
    J = pickle.load(open(f"data6/jg_{g}.pkl", "rb")); SMY = pickle.load(open(f"data6/summary{tag}.pkl", "rb"))[g]; li = J["lams"].index(SMY["lam"]); a = J["a"][li]; ok = J["ok"] & ~np.isnan(a[:, :, 0]); r = 1 - a ** 2
    ep = np.maximum(r[:, :, 0], r[:, :, -1]); mx = r[:, :, 1:-1].max(2); use = ok & (ep >= 0.05); sis = (mx - ep) / np.where(use, ep, 1)
    n = int(ok.sum()); nu = int(use.sum()); hi = int((use & (sis > 0.1)).sum()); mo = int((use & (sis > 0)).sum()); lo_ = int((use & (sis < -0.1)).sum())
    eta = SMY["rho_hat"] * J["bn"][li]; lo = 1 - (a + eta) ** 2; hiv = 1 - np.maximum(0, a - eta) ** 2; Uc = np.maximum(hiv[:, :, 0], hiv[:, :, -1])
    cert = int((((lo[:, :, 1:-1].max(2) - Uc) > 0.05) & ok).sum()); both = int(((((lo[:, :, 1:-1].max(2) - Uc) > 0.05) & ok) & use & (sis > 0.1)).sum())
    out[g] = dict(n=n, n_use=nu, sis_high=hi, sis_pos=mo, sis_neg=lo_, cert_E=cert, cert_E_in_sis_high=both, med_sis=float(np.median(sis[use])) if nu else np.nan)
    print(g, out[g])
pickle.dump(out, open("data6/sis_compare.pkl", "wb"))
