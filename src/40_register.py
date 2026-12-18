"""Pilot 4: geometry-only registration of the sections of each condition group to a common reference (no embeddings used).
Rigid (rotation 10-deg grid + translation by FFT cross-correlation of tissue masks), physical scale (spot spacing = 1), no reflection.
Reference = section with highest mean best-IoU to the others. Spots map to the nearest reference spot within RAD; others are outside the overlap.
Also builds K random-rotation null registrations (same pipeline, anatomical correspondence destroyed)."""
import pickle, numpy as np
from scipy.signal import fftconvolve
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree
S = pickle.load(open("data4/all28_int.pkl", "rb")); G = 80; RAD = 0.75; ANG = np.deg2rad(np.arange(0, 360, 10)); KNULL = 3
def pos_of(s): d = S[s]; p = d["xy"] / d["d0"]; return p - p.mean(0)
def rot(p, th): c, s_ = np.cos(th), np.sin(th); return p @ np.array([[c, s_], [-s_, c]])
def raster(p):
    m = np.zeros((2 * G, 2 * G), np.float32); ij = np.floor(p).astype(int) + G; ok = (ij >= 0).all(1) & (ij < 2 * G).all(1); m[ij[ok, 0], ij[ok, 1]] = 1
    return maximum_filter(m, size=3)
def best(ref_m, p):
    out = (-1, 0, None)
    for th in ANG:
        m = raster(rot(p, th)); cc = fftconvolve(ref_m, m[::-1, ::-1], mode="full"); i, j = np.unravel_index(np.argmax(cc), cc.shape); ov = cc[i, j]
        iou = ov / (ref_m.sum() + m.sum() - ov)
        if iou > out[0]: out = (iou, th, np.array([i - (m.shape[0] - 1), j - (m.shape[1] - 1)], float))
    return out
def assign(p_ref_frame, ref_tree):
    d, q = ref_tree.query(p_ref_frame); q = np.where(d <= RAD, q, -1); return q
res = {}; rng = np.random.RandomState(7)
groups = {}
for s, d in S.items(): groups.setdefault(d["group"], []).append(s)
for g, sm in groups.items():
    P = {s: pos_of(s) for s in sm}; R = {s: raster(P[s]) for s in sm}
    iou = np.eye(len(sm))
    for a, sa in enumerate(sm):
        for b, sb in enumerate(sm):
            if a != b: iou[a, b] = best(R[sa], P[sb])[0]
    ref = sm[int(np.argmax((iou.sum(1) - 1) / max(len(sm) - 1, 1)))] if len(sm) > 1 else sm[0]
    tree = cKDTree(P[ref]); maps = {}; nullmaps = {k: {} for k in range(KNULL)}; info = {}
    for s in sm:
        if s == ref: maps[s] = np.arange(S[s]["N"]); info[s] = dict(iou=1.0, th=0.0)
        else:
            i_, th, t = best(R[ref], P[s]); maps[s] = assign(rot(P[s], th) + t, tree); info[s] = dict(iou=float(i_), th=float(np.rad2deg(th)))
        for k in range(KNULL):
            if s == ref: nullmaps[k][s] = np.arange(S[s]["N"]); continue
            th = rng.uniform(0, 2 * np.pi); nullmaps[k][s] = assign(rot(P[s], th), tree)       # centroid-aligned, random rotation
        info[s]["cov"] = float((maps[s] >= 0).mean()); info[s]["cov_null"] = float(np.mean([(nullmaps[k][s] >= 0).mean() for k in range(KNULL)]))
    res[g] = dict(samples=sm, ref=ref, ref_pos=P[ref], maps=maps, nullmaps=nullmaps, info=info, iou=iou)
    print(g, "ref", ref, {s: (round(v["iou"], 2), round(v["cov"], 2), round(v["cov_null"], 2)) for s, v in info.items()}, flush=True)
pickle.dump(res, open("data6/reg.pkl", "wb"))
