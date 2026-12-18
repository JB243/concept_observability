"""Builds the observability report (per-section 5.1.4-5.1.5, group-wise 5.1.6, all-sample 5.1.6) + comparison table; figures -> figs7/, LaTeX -> report/obs/."""
import pickle, numpy as np, matplotlib, subprocess, os, shutil; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False})
GS = ["CTRL", "RZ", "BZ", "IZ", "FZ"]; PS = pickle.load(open("data6/persample_events.pkl", "rb")); SM = pickle.load(open("data6/summary.pkl", "rb")); SMA = pickle.load(open("data6/summary_ALL.pkl", "rb"))["ALL"]
HU = pickle.load(open("data6/hull.pkl", "rb")); HUA = pickle.load(open("data6/hull_ALL.pkl", "rb"))["ALL"]; CE = pickle.load(open("data6/certify.pkl", "rb")); CEA = pickle.load(open("data6/certify_ALL.pkl", "rb"))["ALL"]
EV = {g: pickle.load(open(f"data6/events_{g}.pkl", "rb")) for g in GS + ["ALL"]}; S31 = pickle.load(open("data5/select.pkl", "rb"))
def esc(t): return str(t).replace("&", "\\&").replace("_", "\\_").replace("%", "\\%").replace("#", "\\#")
# ------------------------------------------------------------------ hypotheses (hypothetical, from the annotation)
HYP_PS = {
 ("ACH0028", 1544): "A large (32\\%) region rich in fibrillar collagen and matricellular genes (COL3A1, COL1A1, POSTN, FN1, CCN2) but labelled mostly Myocardium by H\\&E: an interstitial / perivascular matrix domain inside preserved myocardium. Each modality alone decodes it ($r\\approx0.36$--0.39) but the equal-weight sum does not ($r=0.19$ at $\\alpha=0.5$--0.6): the RNA and the image carry it along different coordinates, so adding them superposes two directions that one linear decoder cannot read.",
 ("ACH0011", 1431): "Hemoglobin genes (HBA1/2, HBB) with iron-handling macrophage genes (HMOX1, CTSB, APOE, SPP1, FTL) and a Myocardium-vascular excess in H\\&E: a hemorrhagic / erythrocyte-rich infarct pocket with iron-recycling macrophages. Red cells are strong in the image and hemoglobin strong in the RNA, so both endpoints decode it and the mixture interferes (disappearance).",
 ("ACH0012", 3150): "A scar domain: COL1A1/COL3A1/POSTN/COMP/COL5A1 with 79\\% Fibrotic\\_inflamed. Dense fibrosis is separable in both modalities (different coordinates), hence a disappearance under summation.",
 ("10X0026", 3104): "A preserved cardiomyocyte territory (FHL2, MYBPC3, CKMT2, LDB3, MYH7; 93\\% Myocardium) versus the fibrotic rest of the border-zone section; contractile-gene PCs and tissue texture each decode it, the sum does not.",
 ("ACH008", 3132): "C1Q+/APOE+/GPNMB+/HLA-DR+ macrophage niche inside morphologically unremarkable myocardium (84\\%). RNA reads the cell state; the image decodes mainly the smooth spatial layout of the domain, again along different coordinates.",
 ("ACH0010", 3064): "A 10\\%-scale domain where 64\\% of spots are H\\&E Low\\_quality (low UMI) with immunoglobulin transcripts (IGKC, IGHA1, IGHG3) and cardiomyocyte genes at the edge: a low-capture, plasma-cell-containing region. Neither low-capture RNA PCs nor the image alone decode it; their sum does ($r$ peaks at $\\alpha=0.6$).",
 ("ACH0015", 3441): "Inflammatory remodeling niche: SPP1, CCL2, CCL21, HMOX1, SERPINE1, S100A9, CTSL; H\\&E excess of Myocardium-vascular (24\\%). RNA gives the inflammatory state, the image the vessel context; a joint (AND-type) region, so an emergence candidate.",
 ("ACH006", 3368): "Adventitial / perivascular stromal fibroblasts (FBLN1, C3, CFD, PI16, DCN, ELN) with Myocardium-vascular 27\\% and Fibrotic\\_inflamed 43\\%: the vessel wall plus fibroblasts is defined jointly by vascular morphology and fibroblast transcripts.",
 ("10X0017", 3520): "A union of two blobs rich in neutrophil/myeloid genes (CXCL8, S100A9, SERPINA1, CSF3R, FPR1) over fibrotic H\\&E (68\\%): neutrophil-rich acute infarct foci, readable from RNA and image only jointly.",
}
HYP_G = {
 ("FZ", 1734): "Complement/immunoglobulin genes (C3, C7, CFD, SERPING1, IGKC, IGHG1/3) over a Myocardium-vascular excess in H\\&E (59\\% vs 8\\%): a perivascular plasma-cell / complement-rich infiltrate. RNA gives the immune content, the image the vessel; the pair is only decodable jointly (emergence, 24 seeds, 1.5\\% of the section).",
 ("FZ", 1359): "Broad Gaussian domain (10\\% scale) whose enriched genes are mitochondrial and MALAT1: most likely a capture-depth / mitochondrial-content gradient rather than a cell-type domain; weak ($r\\le0.17$).",
 ("FZ", 1328): "Contractile cardiomyocyte genes (TNNI3, TNNT2, TTN, MYL3, FABP3, ACTC1): a cardiomyocyte-dense territory decodable from RNA contractile PCs and from tissue texture separately; the mixture loses it.",
 ("FZ", 1400): "C1QA/B, GPNMB, APOE, CD74, HLA-DRA, CTSD: a macrophage niche (cf. the per-section ACH008 example).",
 ("RZ", 1162): "Adventitial fibroblast / plasma-cell genes (IGKC, PLA2G2A, EFEMP1, CFD, LUM, COL3A1) with 30\\% Fibrotic\\_inflamed vs 19\\%: perivascular stroma in the remote zone; certified in two patients (P3, P2).",
 ("RZ", 1402): "C1QA/C1QB, FTL, MGP, COL3A1, RNASE1: resident macrophage + vessel-wall stroma; certified in two patients (P11, P2).",
 ("RZ", 1080): "Cardiomyocyte structural/energy genes (RYR2, FHL2, PDK4, SORBS2, NEBL, LMOD2): a cardiomyocyte-state domain that appears in the mixture; nominal only (not certified at $\\hat\\rho$), single section.",
 ("RZ", 190): "CKMT2, IRX3, LPL, TNNT2, PDE3A (92\\% Myocardium): a small oxidative-metabolism cardiomyocyte spot; nominal only.",
 ("IZ", 1208): "Scar with plasma cells: COL3A1, COL1A1, SPARC, IGHG1/3, IGKC, IGLC2 (Fibrotic\\_inflamed 36\\%): fibrotic matrix plus antibody-secreting infiltrate; certified D in P3 and P13.",
 ("IZ", 1105): "Contractile genes (MYL2, MYH7, MB) with Myocardium-vascular 9\\%: surviving cardiomyocyte islands in the ischemic zone.",
 ("IZ", 1464): "COL3A1/COL1A1/COL1A2, CTSB, C1QB, IFI30, SPP1, LAPTM5: fibrotic remodeling with reparative macrophages; nominal emergence in P13 and P9 (not certified at $\\hat\\rho$).",
 ("IZ", 1371): "COL1A1, COL3A1, POSTN, FN1, SPP1, IFI30 with 41\\% Fibrotic\\_inflamed: myofibroblast / SPP1+ macrophage scar border; nominal.",
 ("CTRL", 1392): "TAGLN, ACTA2, MYH11, MGP, FN1, C1QA/B: vascular smooth muscle and perivascular macrophages (arterioles) in control tissue; the only certified D in CTRL (P7), with $\\hat\\rho=0.009$.",
 ("BZ", 1454): "ANKRD1, MYOZ2, NEXN, SMPX, HOPX, ACTC1: stressed cardiomyocytes; nominal D at $\\rho=0$ in P3 and P12, not certified at $\\hat\\rho$.",
}
HYP_A = {
 1233: "Immunoglobulin / J-chain genes (IGKC, IGHG1/3/4, IGHA1, JCHAIN, IGLC1-3): a plasma-cell-rich infiltrate (ACH0010). RNA marks it sharply; the image does not, so it is decodable only through the mixture or a joint pattern: emergence candidate.",
 1228: "C1QA/B, CD74, HLA-DRA, C7, APOE, SELENOP: antigen-presenting C1Q+ macrophages / perivascular immune niche (ACH0010).",
 1404: "Mitochondrial and MTRNR2L12 genes only: a technical/metabolic gradient, not a cell-type domain (10X0017).",
 1048: "MTRNR2L12, MYL2, TTN, TNNI3, ACTA1: cardiomyocyte-dense region (Myocardium-vascular 12\\%); certified in P13 and P19.",
 1174: "C1QA/B, FTL, CD163, CD74, APOE, COL3A1, CTSB: reparative macrophage--matrix niche; certified in three patients (P15, P9, P19).",
 1210: "COL1A1, VIM, COL3A1, FN1, SPP1, COL6A1: fibrotic remodeling front; certified in three patients (P3, P15, P19).",
 1243: "MYL2, TNNI3, TTN, MYH7, MTRNR2L12 (Myocardium-vascular 14\\%): cardiomyocyte territory; certified in P9 and P19.",
}
# ------------------------------------------------------------------ figures
def curve(ax, r, lo=None, hi=None, kind="D", col="C3"):
    al = np.linspace(0, 1, 11); ax.plot(al, r, "o-", ms=2.5, c=col, lw=1)
    if lo is not None: ax.fill_between(al, lo, hi, color=col, alpha=.2, lw=0)
    ref_lo, ref_hi = min(r[0], r[-1]), max(r[0], r[-1]); ax.axhspan(ref_lo, ref_hi, color="gray", alpha=.15); ax.set_xlabel("$\\alpha$"); ax.set_ylabel("$r(\\alpha)$")
def mapax(ax, xy, w, title):
    ax.scatter(xy[:, 0], -xy[:, 1], c=w, s=1.2, cmap="coolwarm" if w.min() < 0 else "viridis", rasterized=True); ax.set_aspect("equal"); ax.axis("off"); ax.set_title(title, fontsize=6.5)
def fig_persample(exs, fn):
    n = len(exs); rows = (n + 2) // 3; fig, ax = plt.subplots(rows, 6, figsize=(13, 2.1 * rows), gridspec_kw=dict(width_ratios=[1, 1.1] * 3))
    ax = np.atleast_2d(ax)
    for i in range(rows * 3):
        a1, a2 = ax[i // 3, 2 * (i % 3)], ax[i // 3, 2 * (i % 3) + 1]
        if i >= n: a1.axis("off"); a2.axis("off"); continue
        e = exs[i]; mapax(a1, e["xy"], e["Y"], f"{e['s']} ({e['patient']}) {e['tag']} c{e['c']}"); curve(a2, e["r"], kind=e["kind"], col="C3" if e["kind"] == "D" else "C0")
        a2.set_title(("D" if e["kind"] == "D" else "E (nominal)") + f", $\\lambda$={e['lam']}, margin {e['margin']:.2f}", fontsize=6.5)
    plt.tight_layout(); plt.savefig(fn); plt.close()
def fig_group(exs, fn):
    n = len(exs); rows = (n + 2) // 3; fig, ax = plt.subplots(rows, 6, figsize=(13, 2.1 * rows), gridspec_kw=dict(width_ratios=[1, 1.1] * 3)); ax = np.atleast_2d(ax)
    for i in range(rows * 3):
        a1, a2 = ax[i // 3, 2 * (i % 3)], ax[i // 3, 2 * (i % 3) + 1]
        if i >= n: a1.axis("off"); a2.axis("off"); continue
        g, e = exs[i]; s = e["ev"][0][0]; mapax(a1, e["xy"][s], e["col"][s], f"{g} {s} ({e['ev'][0][1]}) {e['tag']} c{e['c']}")
        curve(a2, e["r"][s], e["lo"][s], e["hi"][s], kind=e["kind"], col="C3" if e["kind"] == "D" else "C0"); a2.set_title(("D" if e["kind"] == "D" else "E") + (" (certified)" if e["rho"] > 0 else " (nominal)") + f", $\\rho$={e['rho']:.3f}", fontsize=6.5)
    plt.tight_layout(); plt.savefig(fn); plt.close()
pick_ps = [("ACH0028", 1544), ("ACH0011", 1431), ("ACH0012", 3150), ("10X0026", 3104), ("ACH008", 3132), ("ACH0010", 3064), ("ACH0015", 3441), ("ACH006", 3368), ("10X0017", 3520)]
exps = [next(e for e in PS["examples"] if (e["s"], e["c"]) == k) for k in pick_ps]; fig_persample(exps, "figs7/a_persample.pdf")
pick_g = [("FZ", 1734, "E"), ("FZ", 1359, "E"), ("FZ", 1328, "D"), ("RZ", 1162, "D"), ("RZ", 1402, "D"), ("RZ", 1080, "E"), ("IZ", 1208, "D"), ("IZ", 1464, "E"), ("CTRL", 1392, "D"), ("BZ", 1454, "D"), ("FZ", 1400, "D"), ("IZ", 1371, "E")]
exg = [(g, next(e for e in EV[g]["examples"] if e["c"] == c and e["kind"] == k)) for g, c, k in pick_g]; fig_group(exg, "figs7/b_group.pdf")
pick_a = [(1233, "E"), (1228, "E"), (1404, "E"), (1174, "D"), (1210, "D"), (1048, "D")]
exa = [("ALL", next(e for e in EV["ALL"]["examples"] if e["c"] == c and e["kind"] == k)) for c, k in pick_a]; fig_group(exa, "figs7/c_all.pdf")
# ------------------------------------------------------------------ text blocks
def block(title, ann, ann_m, hyp, extra):
    lab = ann["label"]; bg = ann["bg"]; hn = "".join(f"{k.replace('_',' ').split()[0][:4] if False else k.replace('_',' ')}: {lab[k]:.2f} (bg {bg[k]:.2f}); " for k in ["Myocardium", "Myocardium_vascular", "Fibrotic_inflamed"])
    s = f"\\medskip\\noindent\\textbf{{{esc(title)}}} {extra}\\\\\n\\textit{{RNA top 20:}} {esc(', '.join(ann['top']))}.\\\\\n\\textit{{Most enriched vs.\\ section mean:}} {esc(', '.join(ann['enriched']))}.\\\\\n\\textit{{H\\&E:}} {esc(hn)}\\\\\n\\textit{{Hypothesis:}} {hyp}\n"
    return s
def rtxt(r): r = np.asarray(r); return "$r(0)$=%.2f, $r(0.5)$=%.2f, $r(1)$=%.2f" % (r[0], r[5], r[-1])
parts = []
for e in exps:
    kd = "Disappearing" if e["kind"] == "D" else "Emergent (nominal, $\\rho=0$, $\\lambda=0.3$)"
    extra = kd + " concept; section " + e["s"] + " (" + e["patient"] + ", " + e["g"] + "), concept index " + str(e["c"]) + ", " + esc(e["tag"]) + ", %.0f\\%% of spots; margin %.3f at $\\alpha=%.1f$; " % (e["frac_plus"] * 100, e["margin"], e["k"] / 10) + rtxt(e["r"]) + "."
    parts.append(block(f"[{e['s']}] {e['tag']} #{e['c']}", e["ann_plus"], None, HYP_PS[(e["s"], e["c"])], extra))
A_blocks = "\n".join(parts)
def gblocks(items, HYP, key):
    out = []
    for g, e in items:
        if key == "ALL": hyp = HYP[e["c"]]
        else: hyp = HYP[(g, e["c"])]
        evs = ", ".join(f"{s} ({p})" for s, p, _ in e["ev"]); s0 = e["ev"][0][0]
        kd = "Disappearing" if e["kind"] == "D" else "Emergent"; cert = " (certified at $\\hat\\rho$)" if e["rho"] > 0 else " (nominal at $\\rho=0$; not certified at $\\hat\\rho$)"
        extra = kd + " concept" + cert + "; " + esc(e["tag"]) + ", concept index " + str(e["c"]) + "; event in " + evs + "; evaluable in " + str(e["nsec"]) + " sections of " + str(e["npat"]) + " patients; " + rtxt(e["r"][s0]) + " in " + s0 + "."
        out.append(block(f"[{g}] {e['tag']} #{e['c']}", e["ann"], None, hyp, extra))
    return "\n".join(out)
B_blocks = gblocks(exg, HYP_G, "G"); C_blocks = gblocks(exa, HYP_A, "ALL")
# ------------------------------------------------------------------ tables
cnt = PS["counts"]; rows = []
for g in GS: rows.append(f"{g} & {sum(1 for s in [0])*0 + S31['rhog'][g]:.4f} & {cnt.get((3.0,g,'D'),0)} & {sum(v for k,v in cnt.items() if k[1]==g and k[2]=='E0' and k[0]==0.3)} \\\\")
tabA = "\n".join(rows)
def cmp_rows():
    L = []
    for g in GS + ["ALL"]:
        s = SM[g] if g != "ALL" else SMA; h = HU[g] if g != "ALL" else HUA; c0 = CE[g] if g != "ALL" else CEA; t = s["tally"]
        L.append(f"{g} & {s['lam']} & {s['gam_star']} & {s['rho_pos']:.4f} & {s['rho_neg']:.4f} & \\textbf{{{s['rho_hat']:.4f}}} & {t['E']} / {t['D']} ({t['D2']}) & {h[0.01]['rho_bar']:.2f} / {h[0.1]['rho_bar']:.2f} / {h[0.5]['rho_bar']:.2f} & 0 / 0 & {c0['rho0']['E']} / {c0['rho0']['D']} ({c0['rho0']['D_pat'][1]}) \\\\")
    return "\n".join(L)
tabC = cmp_rows()
SIS = pickle.load(open("data6/sis_compare.pkl", "rb")); tabS = "\n".join(
    f"{g} & {SIS[g]['n']} & {SIS[g]['n_use']} & {SIS[g]['sis_high']} ({100*SIS[g]['sis_high']/max(SIS[g]['n_use'],1):.1f}\\%) & {SIS[g]['sis_neg']} & {SIS[g]['cert_E']} & 0 \\\\" for g in GS + ["ALL"])

tex = r"""\documentclass[10pt]{article}
\usepackage[margin=2cm]{geometry}
\usepackage{amsmath,amssymb,booktabs,graphicx,xcolor,float,enumitem,hyperref,array,tcolorbox}
\hypersetup{colorlinks=true,linkcolor=blue!50!black,urlcolor=blue!50!black}
\setlist{nosep,leftmargin=1.2em}\setlength{\parskip}{4pt}\setlength{\parindent}{0pt}
\title{Concept observability on the Visium MI cohort: per section, per condition group and all samples}
\author{scratch analysis in \texttt{Jiwoo/temp}; reproduction notes in \texttt{pilot4\_observability\_REPRODUCE.md}}
\date{November 27, 2026}
\begin{document}\maketitle
\begin{tcolorbox}[colback=gray!8,colframe=gray!50,title=Summary]
\begin{enumerate}
\item \textbf{Per section (Sections 5.1.4--5.1.5, as in Pilot 3.1: $\hat\lambda=3$, $\hat\rho_g$ 0.0135--0.017).} 344 certified disappearances (D) and no certified emergence (E). Emergent examples exist only nominally at weaker regularization ($\lambda=0.3$, $\rho=0$; 70 section-concepts in IZ and FZ). Representative D: collagen-rich or scar domains (RZ ACH0028, IZ ACH0012), a hemorrhagic pocket with iron-handling macrophages (IZ ACH0011), macrophage niches (FZ ACH008). Representative nominal E: a plasma-cell-containing low-capture region (IZ ACH0010), an SPP1/CCL2 inflammatory niche (IZ ACH0015), perivascular fibroblasts (FZ ACH006).
\item \textbf{Group-wise (Section 5.1.6, shared concepts, held-out patients).} At $\hat\rho$: FZ has 2 certified E (a perivascular complement/immunoglobulin-rich domain in ACH008, 24 Voronoi seeds, and a weak mitochondrial-gradient bump in ACH006) and 20 D; RZ 20 D, IZ 20 D, CTRL 2 D, BZ none. Disappearances replicated in two patients: 4 (RZ 2, IZ 1, FZ 1). Many more events are nominal ($\rho=0$): E 0/3/0/10/6 and D 3/62/7/157/51 (CTRL/RZ/BZ/IZ/FZ).
\item \textbf{All 28 samples pooled (5.1.6, one integration over all samples).} It does have events: at $\hat\lambda=0.03$, $\hat\rho=0.037$ there are 3 certified E and 235 certified D (30 D concepts certified in $\ge2$ of 20 patients); nominal 42 E and 698 D. E: plasma-cell and C1Q+/HLA-DR macrophage niches in ACH0010; D: cardiomyocyte, reparative macrophage--matrix and fibrotic-front concepts.
\item \textbf{Convex hull vs.\ control calibration.} The hull radius is 0.2--0.56 at its smallest neighbourhood and about 5 at the median, versus $\hat\rho$ 0.009--0.048: \textbf{no (section, concept) pair is certified at any hull radius, in any group or in the all-sample analysis} (Table~\ref{tab:cmp}).
\item The ``hypotheses'' below are mine, from top-20 expressed genes, enriched genes and H\&E composition; they were not tested. Gene lists of Gaussian-bump concepts are dominated by mitochondrial/cardiomyocyte genes because a bump covers the whole section; the enriched list is the informative one.
\end{enumerate}\end{tcolorbox}

\section{Notation and what was run}
\textbf{Concept} $c$: a column $y_{sc}$ (centered, unit norm) of a random spatial family (balls 1--32\%, Eden blobs, Gaussian bumps, random Voronoi domains, union/contrast pairs). It is named as \texttt{[scope] family:scale \#index}, e.g.\ \texttt{[FZ] vor:24 \#1734}. $r(\alpha)=1-\|e\|^2$ is its recoverability at mixing weight $\alpha=0,0.1,\dots,1$, $r(0)$ RNA only, $r(1)$ H\&E only. The endpoint reference interval is $[L_c,U_c]$ (gray band in the figures). \textbf{Emergence (E)}: at some interior $\alpha$ the lower end of the interval exceeds $U_c+\delta$; \textbf{disappearance (D)}: the upper end is below $L_c-\delta$, $\delta=0.05$. The \emph{margin} is the excess beyond $\pm\delta$ at the best $\alpha$. ``Certified'' means at the calibrated radius $\hat\rho$; ``nominal'' means $\rho=0$.
\begin{itemize}
\item \textbf{A. Per section} (5.1.4--5.1.5): each section has its own concepts (3,820 draws per section, application seed), a ridge refit on that section, plan bound $\beta$; $\hat\lambda=3$ and $\hat\rho_g$ from Pilot 3.1 (both calibrated on controls). Concepts are section-specific; the notation includes the section.
\item \textbf{B. Group-wise} (5.1.6, Pilot 4): shared concepts on a group graph, pooled leave-one-patient-out decoder, $\hat\lambda$ by CV, $\hat\rho=\min(\rho_+,\rho_-)$ from positive/negative controls.
\item \textbf{C. All samples}: the same as B with all 28 sections as one group (one Harmony integration over all samples, one graph of 97,358 spots, 20 patients), 1,970 concepts.
\end{itemize}
\textbf{Annotation:} RNA = top-20 genes by mean log-normalized expression of the concept's spots (each patient equal weight, divided among its sections), plus the 10 genes most enriched against the section mean; H\&E = proportions of the four categories of the H\&E annotation (Myocardium, Myocardium vascular, Fibrotic inflamed, Low quality) among the concept's spots versus the background of the same sections. Hypotheses are labelled as such.

\section{A. Per-section observability (5.1.4--5.1.5)}
\begin{table}[H]\centering\small\begin{tabular}{lrrr}\toprule group & $\hat\rho_g$ & certified D & nominal E ($\lambda=0.3$, $\rho=0$)\\\midrule
""" + tabA + r"""
\\\bottomrule\end{tabular}\caption{Per-section events at $\hat\lambda=3$ (D) and, for E, at $\lambda=0.3$ because no emergence exists at $\hat\lambda=3$ even at $\rho=0$. CTRL has no certified D (43 nominal).}\end{table}
\begin{figure}[H]\centering\includegraphics[width=\linewidth]{../../figs7/a_persample.pdf}\caption{Examples. Left of each pair: concept weight map in the event section; right: $r(\alpha)$ with the endpoint band (gray). First five panels: D at $\lambda=3$; last four: nominal E at $\lambda=0.3$.}\end{figure}
""" + A_blocks + r"""
\section{B. Group-wise observability (5.1.6)}
\begin{figure}[H]\centering\includegraphics[width=\linewidth]{../../figs7/b_group.pdf}\caption{Shared concepts in the event section of each group. Band: interval at the plotted radius.}\end{figure}
""" + B_blocks + r"""
\section{C. All samples (5.1.6, 28 sections, 20 patients)}
The pooled analysis does contain events, contrary to what I expected from the group results: with 28 sections and a fixed all-sample integration the decoder is trained on 19 patients, $\hat\lambda=0.03$, and the control radius is 0.037.
\begin{figure}[H]\centering\includegraphics[width=\linewidth]{../../figs7/c_all.pdf}\caption{All-sample concepts in their event sections.}\end{figure}
""" + C_blocks + r"""
\section{Convex hull versus the control-calibrated approach}
\begin{table}[H]\centering\scriptsize\setlength{\tabcolsep}{3pt}
\begin{tabular}{lrrrrrrrrr}\toprule
 & $\hat\lambda$ & $\gamma^\ast$ & $\rho_+$ & $\rho_-$ & $\hat\rho$ (control) & E / D at $\hat\rho$ (D in $\ge2$ pat.) & hull $\bar\rho$ at $q=0.01/0.1/0.5$ & E / D at hull & E / D at $\rho=0$ (D in $\ge2$ pat.)\\\midrule
""" + tabC + r"""
\\\bottomrule\end{tabular}\caption{Multi-sample (condition groups) and all-sample rows, both approaches. Radii are in the scaled design units; the hull radius is the plan.pdf convex-hull radius computed within the group (neighbours from other patients' sections within distance $r_q$, $q$ = quantile of cross-patient nearest-neighbour distances). The same $\hat\lambda$ is used for both.}\label{tab:cmp}\end{table}
For reference, the per-section analysis (A) uses $\hat\lambda=3$, $\gamma=8$, $\hat\rho_g=0.017/0.0155/0.016/0.014/0.0135$ and gives 0 E and 344 D (no hull radius was computed for single sections here). The hull radius exceeds $\hat\rho$ by 4--29$\times$ even at its smallest neighbourhood, and the critical radius of nominal events (median 0.008--0.04 in the groups, 0.019 for all samples) lies far below it; the hull certificate is therefore empty everywhere.

\section{Caveats}
\begin{itemize}
\item Hypotheses are interpretations of enriched genes and H\&E composition; none was tested (for instance with an independent marker panel or a cell-type deconvolution).
\item The recoverability of most concepts is low ($r\approx0.02$--0.04 held out); events are the exceptional tail. Most are certified in one patient only; replication in $\ge2$ patients is rare (4 in groups, 30 in all samples).
\item $\hat\rho$ for CTRL (0.009) and the choice $\gamma^\ast$ rest on 4 patients; the fresh-draw audit of Pilot 3.1 was not repeated for groups and the all-sample run.
\item In B and C the concept graph uses cross-patient edges in the paired embedding, so concepts are joint-state regions. Per-section concepts (A) are not shared across sections: the same index in two sections is unrelated.
\item Per-section $\lambda=3$ is much larger than the pooled $\hat\lambda$ (0.03--0.3); these are on different scales (fit and test on the same section vs.\ a held-out patient) and not directly comparable.
\end{itemize}

\section{Appendix: H\&E and top-20 gene score for each figure}
Each panel pair shows, in the same event section as the earlier figures, the H\&E annotation categories of the spots (left) and the top-20 gene score (right): the mean over the 20 listed genes of the per-section z-scored log-normalized expression, clipped at the 2nd and 98th percentiles. Compare with the concept weight maps of Figures 1, 3 and 4.
\begin{figure}[H]\centering\includegraphics[width=\linewidth]{../../figs7/d_ann_persample.pdf}\caption{Per-section examples (same order as Figure 1).}\end{figure}
\begin{figure}[H]\centering\includegraphics[width=\linewidth]{../../figs7/e_ann_group.pdf}\caption{Group-wise examples (same order as Figure 3).}\end{figure}
\begin{figure}[H]\centering\includegraphics[width=\linewidth]{../../figs7/f_ann_all.pdf}\caption{All-sample examples (same order as Figure 4).}\end{figure}

\section{Comparison: ours vs.\ convex hull vs.\ cell\_synergy}
\textbf{Source and limits.} \texttt{microsoft/cell\_synergy} was read from its README, \texttt{src/cell\_synergy/sis.py} and \texttt{models/comm.py}. The accompanying bioRxiv paper (``Beyond alignment: synergistic integration is required for multimodal cell foundation models'') could not be retrieved (HTTP 429 on three attempts), so its theory (the ``spectral ceiling'', the link of SIS to partial information decomposition), any controls, statistics and numerical results are \emph{not} compared. Entries below marked ``not found'' mean not found in those three files.
\begin{table}[H]\centering\scriptsize\setlength{\tabcolsep}{3pt}\renewcommand{\arraystretch}{1.15}
\begin{tabular}{p{2.3cm}p{4.5cm}p{3.7cm}p{5.0cm}}\toprule
 & \textbf{Ours (control-calibrated, 5.1.6)} & \textbf{Convex hull (plan.pdf)} & \textbf{cell\_synergy (SIS)}\\\midrule
Question & Which spatial concepts become more or less linearly decodable when RNA and H\&E are mixed, beyond what the endpoints give? & Same, with a data-implied robustness radius & Do alignment methods give multimodal embeddings that beat the best unimodal one on downstream tasks, beyond redundancy?\\
Unit & concept (random spatial region) $\times$ held-out section/patient & same & model $\times$ downstream task (cell-type F1 macro, R$^2$ regression, spatial tasks)\\
Fusion & fixed linear sum $(1-\alpha)U+\alpha V$ of frozen embeddings, sweep $\alpha$ & same & trained alignment interface on frozen UNI2 (image) and Nicheformer (GEX): spectral CCA, DCCA, CoMM, SimCLR, BYOL, VICReg, Concat, others\\
Score & held-out $r=1-\|e\|^2$ of a ridge decoder at each $\alpha$ & same & $\mathrm{SIS}=(P_{\rm multi}-\max P_{\rm uni})/\max P_{\rm uni}$ with $P$ = mean F1 / R$^2$ (a performance proxy for mutual information)\\
Synergy notion & emergence (interior $>$ both endpoints), also disappearance & same & positive SIS (code labels $>0.1$ ``High'', $>0$ ``Moderate''); negative SIS exists but has no concept-level reading\\
Uncertainty & interval from a perturbation radius $\rho$, margin $\delta=0.05$ & $\bar\rho$ from the convex hull of other patients' spots & none found in the files read (means over runs)\\
Controls & positive (planted E, D) and negative (screened stable) controls set $\hat\rho$ & none & none found; a ``Random'' model is excluded from the ranking\\
Data & Visium MI, 28 sections, 20 patients & same & lung (about 71k samples, 7 test donors), breast, thymus\\
Output on our data & E 0--3, D 0--235 certified per scope; nominal counts larger & 0 certified everywhere & see Table~\ref{tab:sis} for an analogue\\\bottomrule\end{tabular}\caption{Three-way comparison of design.}\end{table}
\paragraph{An SIS-style analogue on our data.} cell\_synergy's SIS cannot be computed on our setting as such (no trained fusion or downstream task), but its relative gain over the best unimodal score can be applied to each concept's held-out probe: $\mathrm{SIS}_c=(\max_k r(\alpha_k)-\max\{r(0),r(1)\})/\max\{r(0),r(1)\}$, restricted to pairs with $\max\{r(0),r(1)\}\ge0.05$ because the ratio is unstable near zero.
\begin{table}[H]\centering\small
\begin{tabular}{lrrrrrr}\toprule
 & (section, concept) & with $r_{\rm end}\ge0.05$ & SIS$>0.1$ & SIS$<-0.1$ & certified E (ours) & certified E (hull)\\\midrule
""" + tabS + r"""
\\\bottomrule\end{tabular}\caption{SIS analogue vs.\ our certification at $\hat\lambda$ and $\hat\rho$. $\max_k$ runs over the nine interior mixing weights, which favors a positive SIS.}\label{tab:sis}\end{table}
\paragraph{Reading.}
\begin{itemize}
\item \textbf{Same direction, different strictness.} An uncertified SIS-style gain flags 1\% (BZ) to 11\% (IZ) of the evaluable concept probes as ``High'' (1,432 of 16,783 in the all-sample analysis), whereas the certified emergences are 0--3 per scope; of the 3 in the all-sample analysis, all 3 are also SIS $>0.1$, and 1 of the 2 in FZ is. Most apparent gains are within the uncertainty of the held-out probe.
\item \textbf{Convex hull is the most conservative.} It certifies nothing because its radius is 4--29$\times$ the calibrated one; it answers ``does an event survive a patient-to-patient shift?'' and the answer here is no for all.
\item \textbf{Different notion of synergy.} cell\_synergy asks whether a \emph{trained} fusion captures nonlinear interactions beyond redundancy on downstream tasks. Our emergence is for a fixed linear sum, and it can arise simply because the two modalities place a concept on different coordinates, so that the sum makes both readable by one decoder; this is not evidence of a nonlinear interaction. Our disappearances are the opposite effect (interference) and have no counterpart in an SIS defined on the best unimodal score.
\item \textbf{What each can add to the other.} cell\_synergy has no controls or uncertainty in the files read; our calibrated radius and margin could be applied to its performance gains. Conversely a trained fusion could be evaluated with our concept set to see whether any ``disappearing'' concept is recovered. Neither was done here.
\end{itemize}
\end{document}
"""
os.makedirs("report/obs", exist_ok=True); open("report/obs/pilot4_observability_report.tex", "w").write(tex)
