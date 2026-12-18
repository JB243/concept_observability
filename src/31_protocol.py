"""Pilot 3.1: Section 5.1.6 (revised) protocol. Scaled design X_s(a)=((1-a)U+aV)/sqrt(N_s) (columns centred), shared lambda on that scale,
plan beta (5.1.4), contrast intervals (5.1.6-3), design panel for gamma, calibration positives, screened negative panel, audit, application draws."""
import os
os.environ["OMP_NUM_THREADS"]="1"; os.environ["OPENBLAS_NUM_THREADS"]="1"; os.environ["MKL_NUM_THREADS"]="1"; os.environ.setdefault("PILOT_DATA","data4/all28_int.pkl")
import numpy as np, pickle, time
from multiprocessing import Pool
from lib3 import *
LAM=[0.03,0.05,0.1,0.2,0.3,0.5,1.0,2.0,3.0,5.0,10.0,20.0]; RHO=np.round(np.arange(0,0.1501,0.0005),4); GAMG=[3,4,5,6,8,10,12,16]
DELTA=0.05; D0=0.025; LREF=0.3; TARGET=2*DELTA; BREP=20; KS=5
SEEDS=dict(design=100000,cal=200000,neg=300,audit=400000,negaudit=401,app=500)

def spack(U,V,N): return gram_pack([mixZ(U,V,a)/np.sqrt(N) for a in ALPHAS])
def beta_p(zn,rho,lam): return np.minimum(1.0,np.minimum(rho/np.sqrt(lam),(2*zn*rho+rho**2)/lam))
def contr(lo,hi):
    LE=lo[:,1:-1]-np.maximum(hi[:,0],hi[:,-1])[:,None]; HE=hi[:,1:-1]-np.maximum(lo[:,0],lo[:,-1])[:,None]
    LD=np.minimum(lo[:,0],lo[:,-1])[:,None]-hi[:,1:-1]; HD=np.minimum(hi[:,0],hi[:,-1])[:,None]-lo[:,1:-1]; return LE,HE,LD,HD
def verdict_cl(a,zn,rho,lam,delta=DELTA):
    b=beta_p(zn,rho,lam)[None,:]; lo=1-np.minimum(1,a+b)**2; hi=1-np.maximum(0,a-b)**2; LE,HE,LD,HD=contr(lo,hi)
    E=LE.max(1)>delta; Dd=LD.max(1)>delta; N=np.maximum(HE,HD).max(1)<=delta; return E,Dd,N
def pos_m(a2,zn,lam):
    """a2: (2,11) residual norms for (y_E,y_D). returns m[rho]=min(L_E,k*(y_E), L_D,k*(y_D)) over the rho grid"""
    b=beta_p(zn[None,:],RHO[:,None],lam)                      # (R,11)
    lo=1-np.minimum(1,a2[None]+b[:,None,:])**2; hi=1-np.maximum(0,a2[None]-b[:,None,:])**2   # (R,2,11)
    LE=lo[:,0,KS]-np.maximum(hi[:,0,0],hi[:,0,-1]); LD=np.minimum(lo[:,1,0],lo[:,1,-1])-hi[:,1,KS]; return np.minimum(LE,LD)
def nominal_contrasts(a2):
    r=1-a2**2; return r[0,KS]-max(r[0,0],r[0,-1]), min(r[1,0],r[1,-1])-r[1,KS]
def negpanel(s,seed,pack,N):
    Y,tags=family(s,seed); A_={lam:resid_a(pack,Y,lam) for lam in LAM}; zn=znorm(pack)
    keep=np.ones(Y.shape[1],bool)
    for lam,a in A_.items():
        r=1-a**2; dE=r[:,1:-1]-np.maximum(r[:,0],r[:,-1])[:,None]; dD=np.minimum(r[:,0],r[:,-1])[:,None]-r[:,1:-1]; keep&=np.maximum(dE,dD).max(1)<=D0
    Nf=np.zeros((len(LAM),len(RHO)))
    for i,lam in enumerate(LAM):
        for j,rho in enumerate(RHO):
            if keep.sum(): Nf[i,j]=verdict_cl(A_[lam][keep],zn,rho,lam)[2].mean()
    return dict(n_total=int(len(keep)),n_keep=int(keep.sum()),Nf=Nf,tags=tags)
def work(si):
    s=SAMPLES[si]; d=DATA[s]; U,V,N=d["U"],d["V"],d["N"]; A=adjacency(d["idx"]); t=time.time(); out={}
    pk0=spack(U,V,N)
    # design panel: nominal contrasts at alpha=1/2 for gamma grid at lam_ref (independent seeds)
    des=np.zeros((len(GAMG),BREP,2))
    for gi,g in enumerate(GAMG):
        for j in range(BREP):
            rng=np.random.RandomState(SEEDS["design"]+1000*j+si); Up,Vp,Yp,_,_=plant(U,V,A,rng,g); a2=resid_a(spack(Up,Vp,N),Yp,LREF); des[gi,j]=nominal_contrasts(a2)
    out["design"]=des
    # positives: calibration and audit (gamma is frozen later -> store for all gamma in grid at all lam)
    for nm in ("cal","audit"):
        m=np.zeros((len(GAMG),BREP,len(LAM),len(RHO)),np.float32)
        for gi,g in enumerate(GAMG):
            for j in range(BREP):
                rng=np.random.RandomState(SEEDS[nm]+1000*j+si); Up,Vp,Yp,_,_=plant(U,V,A,rng,g); pk=spack(Up,Vp,N); zn=znorm(pk)
                for li,lam in enumerate(LAM): m[gi,j,li]=pos_m(resid_a(pk,Yp,lam),zn,lam)
        out["pos_"+nm]=m
    out["neg_cal"]=negpanel(s,SEEDS["neg"],pk0,N); out["neg_audit"]=negpanel(s,SEEDS["negaudit"],pk0,N)
    # application draw (fresh spatial draws; unmodified embedding)
    Y,tags=family(s,SEEDS["app"]); out["app_a"]={lam:resid_a(pk0,Y,lam).astype(np.float32) for lam in LAM}; out["app_tags"]=tags; out["zn"]=znorm(pk0)
    out["N"]=N; print(s,round(time.time()-t),"s",out["neg_cal"]["n_keep"],"/",out["neg_cal"]["n_total"],flush=True); return s,out
if __name__=="__main__":
    with Pool(int(os.environ.get("N_PROC",28))) as p: res=dict(p.map(work,range(28)))
    pickle.dump(res,open("data5/protocol.pkl","wb")); print("saved")
