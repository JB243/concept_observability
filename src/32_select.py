import os; os.environ.setdefault("PILOT_DATA","data4/all28_int.pkl"); os.environ["OMP_NUM_THREADS"]="8"
import numpy as np, pickle, collections
from scipy.spatial.distance import cdist
from lib3 import *
import importlib.util
spec=importlib.util.spec_from_file_location("p31",os.path.join(os.path.dirname(os.path.abspath(__file__)),"31_protocol.py")); 
# reuse constants/functions without running main
src=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"31_protocol.py")).read().split('if __name__')[0]; exec(src)
P=pickle.load(open("data5/protocol.pkl","rb")); META=pickle.load(open("data4/int_meta.pkl","rb")); groups=META["groups"]; GN=["CTRL","RZ","BZ","IZ","FZ"]; out={}
PMIN=200; PPLUS=PMINUS=0.90
# ---- 1. freeze gamma from the design panel
des=np.array([P[s]["design"] for s in SAMPLES])            # (S,G,B,2)
ok=(des[...,0]>=TARGET)&(des[...,1]>=TARGET); freq=ok.mean(2)  # (S,G)
print("design panel: per gamma: pooled freq, min section freq, mean nominal contrasts (E,D)")
for gi,g in enumerate(GAMG): print(g,round(freq[:,gi].mean(),3),round(freq[:,gi].min(),2),np.round(des[:,gi].mean((0,1)),3))
gi_star=next((gi for gi in range(len(GAMG)) if freq[:,gi].min()>=0.95),None); print("frozen gamma (smallest with every section >=0.95):",None if gi_star is None else GAMG[gi_star])
out["design"]=dict(freq=freq,gamg=GAMG,gi=gi_star,mean=des.mean((0,2)))
if gi_star is None: pickle.dump(out,open("data5/select.pkl","wb")); raise SystemExit
gam=GAMG[gi_star]
# ---- 2. calibration
mcal={s:P[s]["pos_cal"][gi_star] for s in SAMPLES}       # (B,L,R)
def Pplus(g,li):
    return np.mean([(np.min([mcal[s][j,li] for s in groups[g]],0)>DELTA) for j in range(BREP)],0)    # (R,)
def Pminus(g,li,key="neg_cal"):
    v=[]
    for s in groups[g]:
        nc=P[s][key]; v.append(nc["Nf"][li] if nc["n_keep"]>=PMIN else np.zeros(len(RHO)))
    return np.min(v,0)
Rg=np.zeros((len(GN),len(LAM))); feas=np.zeros((len(GN),len(LAM)),bool); PP={};PM={}
for gk,g in enumerate(GN):
    for li,lam in enumerate(LAM):
        pp,pm=Pplus(g,li),Pminus(g,li); PP[(g,li)]=pp; PM[(g,li)]=pm; F=np.where((pp>=PPLUS)&(pm>=PMINUS))[0]
        if len(F): feas[gk,li]=True; Rg[gk,li]=RHO[F.max()]
print("R_g(lambda) (rows groups):"); 
for gk,g in enumerate(GN): print(g,[ (LAM[li],Rg[gk,li] if feas[gk,li] else None) for li in range(len(LAM))])
score=[ (Rg[:,li].min() if feas[:,li].all() else -1) for li in range(len(LAM))]; print("min_g R_g:",dict(zip(LAM,score)))
best=max(score); li_star=min(li for li in range(len(LAM)) if score[li]==best) if best>0 else None
print("lambda_hat",None if li_star is None else LAM[li_star],"rho_hat_g",None if li_star is None else dict(zip(GN,Rg[:,li_star])))
negcounts={s:(P[s]["neg_cal"]["n_keep"],P[s]["neg_cal"]["n_total"]) for s in SAMPLES}; print("negative panel retained: min/median/max",min(v[0] for v in negcounts.values()),np.median([v[0] for v in negcounts.values()]),max(v[0] for v in negcounts.values()),"of",negcounts[SAMPLES[0]][1],"| unevaluable sections:",[s for s,v in negcounts.items() if v[0]<PMIN])
out.update(Rg=Rg,feas=feas,PP=PP,PM=PM,score=score,li_star=li_star,gam=gam,negcounts=negcounts)
if li_star is None: pickle.dump(out,open("data5/select.pkl","wb")); raise SystemExit
lam=LAM[li_star]; rhog={g:Rg[gk,li_star] for gk,g in enumerate(GN)}; rho_c=min(rhog.values()); out.update(lam=lam,rhog=rhog,rho_common=rho_c)
# ---- 3. audit (fresh placements + fresh negative panel), frozen parameters
ri=lambda r:int(np.argmin(abs(RHO-r))); aud={}
for g in GN:
    ma={s:P[s]["pos_audit"][gi_star][:,li_star,ri(rhog[g])] for s in groups[g]}
    rep_ok=np.array([min(ma[s][j] for s in groups[g])>DELTA for j in range(BREP)]); secfail={s:int((ma[s]<=DELTA).sum()) for s in groups[g]}
    nf={s:(P[s]["neg_audit"]["Nf"][li_star,ri(rhog[g])],P[s]["neg_audit"]["n_keep"]) for s in groups[g]}
    aud[g]=dict(pos_pass=int(rep_ok.sum()),B=BREP,secfail=secfail,neg=nf,neg_min=min(v[0] for v in nf.values()),valid=bool(rep_ok.mean()>=PPLUS and min(v[0] for v in nf.values())>=PMINUS and min(v[1] for v in nf.values())>=PMIN))
    print("AUDIT",g,"rho_hat=%.4f"%rhog[g],"pos replicates passing %d/%d"%(aud[g]["pos_pass"],BREP),"| limiting sections (failed placements):",{s:v for s,v in secfail.items() if v>0},"| neg pass min over sections %.3f"%aud[g]["neg_min"],"(retained min %d)"%min(v[1] for v in nf.values()),"=> validated" if aud[g]["valid"] else "=> NOT validated")
out["audit"]=aud
# ---- 4. application on unmodified embeddings
def tally(rho_of,key="app"):
    T={}
    for g in GN:
        tt=collections.defaultdict(lambda:dict(E=0,D=0,N=0,n=0)); 
        for s in groups[g]:
            a=P[s]["app_a"][lam].astype(float); E,Dd,Nn=verdict_cl(a,P[s]["zn"],rho_of(g),lam); tg=np.array([t.split(":")[0] for t in P[s]["app_tags"]])
            for t in list(np.unique(tg))+["ALL"]:
                m=np.ones(len(tg),bool) if t=="ALL" else tg==t; d=tt[t]; d["E"]+=int((E&m).sum()); d["D"]+=int((Dd&m).sum()); d["N"]+=int((Nn&m).sum()); d["n"]+=int(m.sum())
        T[g]=dict(tt)
    return T
app={"rho0":tally(lambda g:0.0),"group":tally(lambda g:rhog[g]),"common":tally(lambda g:rho_c)}
for k,T in app.items(): print("APP",k,{g:{a:b for a,b in T[g]["ALL"].items()} for g in GN})
out["app"]=app
ev=[]
for g in GN:
    for s in groups[g]:
        a=P[s]["app_a"][lam].astype(float); E0,D0_,_=verdict_cl(a,P[s]["zn"],0.0,lam); E1,D1,_=verdict_cl(a,P[s]["zn"],rhog[g],lam)
        for c in np.where(E0|D0_)[0]: ev.append((g,s,P[s]["app_tags"][c],"E" if E0[c] else "D",bool(E1[c]|D1[c])))
out["ev"]=ev; print("point events",len(ev),collections.Counter([(e[0],e[3]) for e in ev]),"certified at group rho",sum(e[4] for e in ev)); print("per sample",collections.Counter([(e[1],e[3]) for e in ev]).most_common(10))
# ---- 5. pooled-integration sensitivity (global joint Harmony of all 28) at the frozen settings
G=META["global"]; Tg=dict(E=0,D=0,N=0,n=0); Tg0=dict(E=0,D=0,N=0,n=0)
for s in SAMPLES:
    m=G["lab"]==s; d=DATA[s]; pk=spack(G["U"][m],G["V"][m],d["N"]); Y,_=family(s,SEEDS["app"]); a=resid_a(pk,Y,lam); zn=znorm(pk)
    for T,r in ((Tg,rho_c),(Tg0,0.0)):
        E,Dd,Nn=verdict_cl(a,zn,r,lam); T["E"]+=int(E.sum()); T["D"]+=int(Dd.sum()); T["N"]+=int(Nn.sum()); T["n"]+=len(E)
print("POOLED sensitivity at rho_common:",Tg,"| at rho=0:",Tg0); out["pooled"]=(Tg,Tg0)
# ---- 6. exhaustiveness: application draw vs independent calibration-panel draw (raw, unscreened), at lambda_hat
ng=[25,50,100,200,400,800,1600,3820]; cov=np.zeros((len(ng),28)); rng=np.random.RandomState(0); covt={}
for k,s in enumerate(SAMPLES):
    d=DATA[s]; pk=spack(d["U"],d["V"],d["N"]); Y,tg=family(s,SEEDS["neg"]); r1=1-resid_a(pk,Y,lam)**2; r2=1-P[s]["app_a"][lam].astype(float)**2; perm=rng.permutation(len(r1)); Dm=cdist(r2,r1[perm],"chebyshev")
    for j,n in enumerate(ng): cov[j,k]=(Dm[:,:n].min(1)<=0.025).mean()
    tt=np.array([t.split(":")[0] for t in P[s]["app_tags"]]); mn=Dm.min(1)<=0.025
    for t in np.unique(tt): covt.setdefault(t,[]).append(mn[tt==t].mean())
out.update(ng=ng,cov=cov,covt={k:float(np.mean(v)) for k,v in covt.items()}); print("coverage",dict(zip(ng,np.round(np.median(cov,1),3))),"min full",cov[-1].min(),{k:round(v,3) for k,v in out["covt"].items()})
# ---- 7. measured perturbations on the normalized scale
PH={}
for g in GN:
    th={e:max(META["res"][g]["thin"][s][e]/np.sqrt(DATA[s]["N"]) for s in groups[g]) for e in (0.01,0.1)}; thmin={e:min(META["res"][g]["thin"][s][e]/np.sqrt(DATA[s]["N"]) for s in groups[g]) for e in (0.01,0.1)}
    sh=[]
    for s in groups[g]:
        d=DATA[s]
        for X in (d["U"],d["V"]):
            dl=X[d["idx"]]-X[:,None,:]; Q=np.einsum("njd,nje->de",dl,dl); sh.append(np.sqrt(np.linalg.eigvalsh(Q)[-1])/np.sqrt(d["N"]))
    PH[g]=dict(thin_max=th,thin_min=thmin,shift1=(min(sh),max(sh)),t_star=rhog[g]/max(sh)); print("PHYS",g,"rho_hat=%.4f"%rhog[g],"thin1%% %.3f-%.3f thin10%% %.3f-%.3f shift(t=1) %.2f-%.2f  t*=%.2f%%"%(thmin[0.01],th[0.01],thmin[0.1],th[0.1],min(sh),max(sh),100*rhog[g]/max(sh)))
out["PH"]=PH
pickle.dump(out,open("data5/select.pkl","wb")); print("saved")
