"""Compare a finished run (cwd = work dir) with the numbers of the released report (reference/headline.json). Exit code 1 on mismatch.
usage (from the work dir):  python /path/to/release_code/src/verify.py [--tol 0]"""
import json, os, pickle, sys
REF = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "reference", "headline.json")))
bad = 0
for g, tag in [("CTRL", ""), ("RZ", ""), ("BZ", ""), ("IZ", ""), ("FZ", ""), ("ALL", "_ALL")]:
    f = f"data6/summary{tag}.pkl"
    if not os.path.exists(f): print(g, "MISSING", f); bad += 1; continue
    s = pickle.load(open(f, "rb"))[g]; r = REF[g]
    got = dict(lam=s["lam"], rho_hat=round(float(s["rho_hat"]), 4), E_cert=s["tally"]["E"], D_cert=s["tally"]["D"], E_nom=s["tally0"]["E"], D_nom=s["tally0"]["D"])
    ok = all(abs(got[k] - r[k]) < 1e-9 for k in r); bad += (not ok)
    print(g, "OK " if ok else "DIFF", "got", got, "" if ok else f"expected {r}")
sys.exit(1 if bad else 0)
