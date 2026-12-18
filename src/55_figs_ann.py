"""Annotation maps for every example of the report: H&E category map and top-20-gene score map (mean over the 20 genes of the per-section z-scored log-normalized expression) in the event section."""
import pickle, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import annlib
plt.rcParams.update({"font.size": 7})
GS = ["CTRL", "RZ", "BZ", "IZ", "FZ"]; PS = pickle.load(open("data6/persample_events.pkl", "rb")); EV = {g: pickle.load(open(f"data6/events_{g}.pkl", "rb")) for g in GS + ["ALL"]}
COL = {"Myocardium": "#c0504d", "Myocardium_vascular": "#4f81bd", "Fibrotic_inflamed": "#9bbb59", "Low_quality": "#bfbfbf"}
def score(s, genes):
    names, X, an, xy = annlib.load(s); idx = [i for i, g in enumerate(names) if g in set(genes)]; M = np.asarray(X[:, idx].todense()); M = (M - M.mean(0)) / (M.std(0) + 1e-8); return M.mean(1), an, xy
def draw(items, fn):
    n = len(items); rows = (n + 2) // 3; fig, ax = plt.subplots(rows, 6, figsize=(13, 2.2 * rows)); ax = np.atleast_2d(ax)
    for i in range(rows * 3):
        a1, a2 = ax[i // 3, 2 * (i % 3)], ax[i // 3, 2 * (i % 3) + 1]
        if i >= n: a1.axis("off"); a2.axis("off"); continue
        title, s, genes = items[i]; sc_, an, xy = score(s, genes)
        a1.scatter(xy[:, 0], -xy[:, 1], c=[COL[a] for a in an], s=1.2, rasterized=True); a1.set_aspect("equal"); a1.axis("off"); a1.set_title("H&E: " + title, fontsize=6.3)
        v = np.clip(sc_, np.percentile(sc_, 2), np.percentile(sc_, 98)); h = a2.scatter(xy[:, 0], -xy[:, 1], c=v, s=1.2, cmap="magma", rasterized=True); a2.set_aspect("equal"); a2.axis("off"); a2.set_title("top-20 gene score", fontsize=6.3); plt.colorbar(h, ax=a2, fraction=.04, pad=.01)
    fig.legend(handles=[Patch(color=c, label=k.replace("_", " ")) for k, c in COL.items()], loc="lower center", ncol=4, fontsize=7, frameon=False); plt.tight_layout(rect=(0, 0.03, 1, 1)); plt.savefig(fn); plt.close()
pick_ps = [("ACH0028", 1544), ("ACH0011", 1431), ("ACH0012", 3150), ("10X0026", 3104), ("ACH008", 3132), ("ACH0010", 3064), ("ACH0015", 3441), ("ACH006", 3368), ("10X0017", 3520)]
it = []
for k in pick_ps:
    e = next(e for e in PS["examples"] if (e["s"], e["c"]) == k); it.append((f"{e['s']} {e['tag']} #{e['c']}", e["s"], e["ann_plus"]["top"]))
draw(it, "figs7/d_ann_persample.pdf")
pick_g = [("FZ", 1734, "E"), ("FZ", 1359, "E"), ("FZ", 1328, "D"), ("RZ", 1162, "D"), ("RZ", 1402, "D"), ("RZ", 1080, "E"), ("IZ", 1208, "D"), ("IZ", 1464, "E"), ("CTRL", 1392, "D"), ("BZ", 1454, "D"), ("FZ", 1400, "D"), ("IZ", 1371, "E")]
it = []
for g, c, k in pick_g:
    e = next(e for e in EV[g]["examples"] if e["c"] == c and e["kind"] == k); it.append((f"{g} {e['ev'][0][0]} {e['tag']} #{c}", e["ev"][0][0], e["ann"]["top"]))
draw(it, "figs7/e_ann_group.pdf")
pick_a = [(1233, "E"), (1228, "E"), (1404, "E"), (1174, "D"), (1210, "D"), (1048, "D")]
it = []
for c, k in pick_a:
    e = next(e for e in EV["ALL"]["examples"] if e["c"] == c and e["kind"] == k); it.append((f"ALL {e['ev'][0][0]} {e['tag']} #{c}", e["ev"][0][0], e["ann"]["top"]))
draw(it, "figs7/f_ann_all.pdf"); print("ok")
