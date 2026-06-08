"""
geometry_lab.py — settle, with real numbers, whether orthogonalized-momentum optimizers are
non-degenerate (cannot be reproduced by AdamW(lr*c)) and whether they help at matched best-lr.

Decisive test: a positive gain (scalar OR per-coordinate) can NEVER flip the sign of an update
coordinate. So  sign_diff = mean(sign(update_cand) != sign(update_adam))  > 0  is a proof of
non-degeneracy. Gain-based methods (AgreeAdam, SNRGate, ConstGain) must show ~0%.
"""
import numpy as np, time
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from lab import TransformerTask
from optimizer_search import Base, AdamW, Lion, EPS
from analysis import AgreeAdamFull, ConstGainAdamW, SNRGate

OUT="/home/claude/outputs"

# ---------------------------------------------------------------- geometric optimizers
class OrthoAdam(Base):
    """Your mechanism: remove the gradient-aligned part of momentum -> momentum adds novel dirs.
       m_perp = m - alpha * (<m,g>/<g,g>) g ; then Adam-normalize. 2 buffers (m,v)."""
    name="OrthoAdam"; n_state=2
    def __init__(self, lr, b1=0.9,b2=0.999, alpha=0.5, eps=1e-8, wd=0.01):
        super().__init__(lr,wd); self.b1=b1;self.b2=b2;self.alpha=alpha;self.eps=eps
    def reset(self,p): super().reset(p); self.m=[np.zeros_like(x) for x in p]; self.v=[np.zeros_like(x) for x in p]
    def step(self,p,g):
        self.t+=1; out=[]
        for i,(pi,gi) in enumerate(zip(p,g)):
            self.m[i]=self.b1*self.m[i]+(1-self.b1)*gi
            self.v[i]=self.b2*self.v[i]+(1-self.b2)*gi*gi
            dmg=float(np.sum(self.m[i]*gi)); dgg=float(np.sum(gi*gi))
            m_perp=self.m[i]-self.alpha*(dmg/(dgg+self.eps))*gi
            mh=m_perp/(1-self.b1**self.t); vh=self.v[i]/(1-self.b2**self.t)
            d=mh/(np.sqrt(vh)+self.eps)
            out.append(pi-self.lr*d-self.lr*self.wd*pi)
        return out

class OrthoTrust(Base):
    """Opposite philosophy: shrink the GRADIENT component orthogonal to momentum (suppress noise
       transverse to the persistent direction). g' = g_par + rho*g_perp ; Adam on g'. 2 buffers."""
    name="OrthoTrust"; n_state=2
    def __init__(self, lr, b1=0.9,b2=0.999, rho=0.5, eps=1e-8, wd=0.01):
        super().__init__(lr,wd); self.b1=b1;self.b2=b2;self.rho=rho;self.eps=eps
    def reset(self,p): super().reset(p); self.m=[np.zeros_like(x) for x in p]; self.v=[np.zeros_like(x) for x in p]
    def step(self,p,g):
        self.t+=1; out=[]
        for i,(pi,gi) in enumerate(zip(p,g)):
            mn=float(np.linalg.norm(self.m[i]))
            if mn<self.eps:
                gp=gi
            else:
                u=self.m[i]/mn; gpar=float(np.sum(gi*u))*u; gperp=gi-gpar
                gp=gpar+self.rho*gperp
            self.m[i]=self.b1*self.m[i]+(1-self.b1)*gp
            self.v[i]=self.b2*self.v[i]+(1-self.b2)*gp*gp
            mh=self.m[i]/(1-self.b1**self.t); vh=self.v[i]/(1-self.b2**self.t)
            out.append(pi-self.lr*mh/(np.sqrt(vh)+self.eps)-self.lr*self.wd*pi)
        return out

class TwoTimescaleAgree(Base):
    """Direction switches: trust fast-momentum dir where fast & slow agree, else slow. 3 buffers."""
    name="TwoTimescale"; n_state=3
    def __init__(self, lr, bf=0.9, bs=0.99, b2=0.999, eps=1e-8, wd=0.01):
        super().__init__(lr,wd); self.bf=bf;self.bs=bs;self.b2=b2;self.eps=eps
    def reset(self,p): super().reset(p); self.mf=[np.zeros_like(x) for x in p]; self.ms=[np.zeros_like(x) for x in p]; self.v=[np.zeros_like(x) for x in p]
    def step(self,p,g):
        self.t+=1; out=[]
        for i,(pi,gi) in enumerate(zip(p,g)):
            self.mf[i]=self.bf*self.mf[i]+(1-self.bf)*gi
            self.ms[i]=self.bs*self.ms[i]+(1-self.bs)*gi
            self.v[i]=self.b2*self.v[i]+(1-self.b2)*gi*gi
            mfh=self.mf[i]/(1-self.bf**self.t); msh=self.ms[i]/(1-self.bs**self.t); vh=self.v[i]/(1-self.b2**self.t)
            direction=np.where(np.sign(mfh)==np.sign(msh), mfh, msh)
            out.append(pi-self.lr*direction/(np.sqrt(vh)+self.eps)-self.lr*self.wd*pi)
        return out

class HysteresisSign(Base):
    """Committed per-coord sign with Schmitt-trigger hysteresis; Adam magnitude. 3-4 buffers."""
    name="Hysteresis"; n_state=3
    def __init__(self, lr, b1=0.9,b2=0.999, ba=0.8, tau=0.3, eps=1e-8, wd=0.01):
        super().__init__(lr,wd); self.b1=b1;self.b2=b2;self.ba=ba;self.tau=tau;self.eps=eps
    def reset(self,p): super().reset(p); self.m=[np.zeros_like(x) for x in p]; self.v=[np.zeros_like(x) for x in p]; self.a=[np.zeros_like(x) for x in p]; self.s=[None]*len(p)
    def step(self,p,g):
        self.t+=1; out=[]
        for i,(pi,gi) in enumerate(zip(p,g)):
            self.m[i]=self.b1*self.m[i]+(1-self.b1)*gi; self.v[i]=self.b2*self.v[i]+(1-self.b2)*gi*gi
            mh=self.m[i]/(1-self.b1**self.t); vh=self.v[i]/(1-self.b2**self.t)
            self.a[i]=self.ba*self.a[i]+(1-self.ba)*np.sign(mh)
            if self.s[i] is None: self.s[i]=np.sign(mh)
            self.s[i]=np.where(self.a[i]>self.tau,1.0,np.where(self.a[i]<-self.tau,-1.0,self.s[i]))
            mag=np.abs(mh)/(np.sqrt(vh)+self.eps)
            out.append(pi-self.lr*mag*self.s[i]-self.lr*self.wd*pi)
        return out

# ---------------------------------------------------------------- helpers
def snap(task): return [x.copy() for x in task.init()]
def flat(arrs): return np.concatenate([a.ravel() for a in arrs])

def train(task,p0,fac,lr,steps):
    p=[x.copy() for x in p0]; o=fac(lr); o.reset(p); losses=[]
    with np.errstate(over='ignore',invalid='ignore'):
        for _ in range(steps):
            L,g=task.grad_and_loss(p)
            if not np.isfinite(L): return None
            losses.append(L); p=o.step(p,g)
        Lf=task._forward(p)[0].data.item()
        if not np.isfinite(Lf): return None
        losses.append(Lf)
    return losses

def best_lr_loss(task,p0,fac,steps,lrs):
    best=(np.inf,None)
    for lr in lrs:
        ls=train(task,p0,fac,lr,steps)
        if ls and ls[-1]<best[0]: best=(ls[-1],lr)
    return best

# ---------------------------------------------------------------- PHASE 1: non-degeneracy probe
def signflip_probe(task,p0,fac,lr,steps=150,warm=20):
    """Run candidate (wd=0); maintain a shadow Adam fed the SAME gradients; compare update sign & cosine."""
    p=[x.copy() for x in p0]; o=fac(lr); o.reset(p)
    ma=[np.zeros_like(x) for x in p0]; va=[np.zeros_like(x) for x in p0]; b1,b2=0.9,0.999
    sflips=[]; coss=[]; t=0
    with np.errstate(over='ignore',invalid='ignore'):
        for k in range(steps):
            L,g=task.grad_and_loss(p)
            t+=1; adam_upd=[]
            for i in range(len(p)):
                ma[i]=b1*ma[i]+(1-b1)*g[i]; va[i]=b2*va[i]+(1-b2)*g[i]*g[i]
                mh=ma[i]/(1-b1**t); vh=va[i]/(1-b2**t)
                adam_upd.append(-lr*mh/(np.sqrt(vh)+EPS))
            pnew=o.step(p,g); cand_upd=[pnew[i]-p[i] for i in range(len(p))]
            if k>=warm:
                uc=flat(cand_upd); ua=flat(adam_upd)
                nz=(uc!=0)|(ua!=0)
                sflips.append(float(np.mean((np.sign(uc)!=np.sign(ua))[nz])))
                coss.append(float(np.dot(uc,ua)/(np.linalg.norm(uc)*np.linalg.norm(ua)+1e-12)))
            p=pnew
    return float(np.mean(sflips))*100, float(np.mean(coss))

# ---------------------------------------------------------------- MAIN
def main():
    t0=time.time()
    task=TransformerTask("markov_noisy",seed=0); p0=snap(task)

    print("===== PHASE 1: NON-DEGENERACY (sign-flip % vs Adam, cosine vs Adam) =====")
    print("  (>0% sign-flip == provably NOT reproducible by AdamW(lr*c). Gain methods must be ~0%.)")
    probes=[("ConstGain1.5(gain)",lambda l:ConstGainAdamW(l,c=1.5,wd=0)),
            ("AgreeAdam(gain)",   lambda l:AgreeAdamFull(l,wd=0)),
            ("SNRGate(gain)",     lambda l:SNRGate(l,wd=0)),
            ("OrthoAdam",         lambda l:OrthoAdam(l,wd=0)),
            ("OrthoTrust",        lambda l:OrthoTrust(l,wd=0)),
            ("TwoTimescale",      lambda l:TwoTimescaleAgree(l,wd=0)),
            ("Hysteresis",        lambda l:HysteresisSign(l,wd=0))]
    sd={}
    print(f"  {'optimizer':20s}{'sign-flip%':>12s}{'cosine':>10s}")
    for n,f in probes:
        s,c=signflip_probe(task,p0,f,3e-3); sd[n]=(s,c)
        print(f"  {n:20s}{s:>11.1f}%{c:>10.3f}")

    print("\n===== OrthoAdam alpha sweep (best-lr, markov-noisy seed0) =====")
    asw={}
    for a in [0.0,0.25,0.5,0.75,1.0]:
        bl,lr=best_lr_loss(task,p0,lambda l,a=a:OrthoAdam(l,alpha=a),200,[1e-3,3e-3,1e-2,3e-2])
        asw[a]=bl; print(f"  alpha={a:<5} best final={bl:.4f} (lr={lr:g})  {'(alpha=0 == AdamW)' if a==0 else ''}")
    best_alpha=min(asw,key=asw.get)

    print(f"\n===== FAIR best-lr-per-optimizer, 3 seeds, markov-noisy (alpha*={best_alpha}) =====")
    opts=[("AdamW",lambda l:AdamW(l)),
          ("Lion",lambda l:Lion(l)),
          ("ConstGain1.5",lambda l:ConstGainAdamW(l,c=1.5)),
          ("AgreeAdam",lambda l:AgreeAdamFull(l)),
          ("OrthoAdam*",lambda l:OrthoAdam(l,alpha=best_alpha)),
          ("OrthoTrust",lambda l:OrthoTrust(l)),
          ("TwoTimescale",lambda l:TwoTimescaleAgree(l)),
          ("Hysteresis",lambda l:HysteresisSign(l))]
    lrs=[1e-3,3e-3,1e-2,3e-2]; seeds=[0,1,2]
    # fix best lr on seed0, reuse (fixed budget) then 3 seeds
    blr={}
    for n,f in opts: blr[n]=best_lr_loss(task,p0,f,200,lrs)[1]
    res={n:[] for n,_ in opts}
    for s in seeds:
        ts=TransformerTask("markov_noisy",seed=s); ps=snap(ts)
        for n,f in opts:
            ls=train(ts,ps,f,blr[n],200); res[n].append(ls[-1] if ls else np.nan)
    aw=np.nanmean(res["AdamW"])
    print(f"  {'optimizer':14s}{'best_lr':>8s}{'final(mean±std)':>20s}{'vs AdamW':>10s}{'signflip%':>11s}")
    for n,_ in opts:
        a=np.array(res[n]); sf=sd.get(n.replace('*',''),(sd.get(n,(np.nan,))[0],))[0] if n not in sd else sd[n][0]
        sf=sd[n][0] if n in sd else (sd.get('OrthoAdam',(np.nan,))[0] if n=="OrthoAdam*" else np.nan)
        print(f"  {n:14s}{blr[n]:>8.0e}{a.mean():>11.4f}±{a.std():<7.4f}{100*(aw-a.mean())/aw:>+8.1f}%{sf:>10.1f}%")

    print("\n===== ABLATIONS (OrthoAdam, markov-noisy seed0, best-lr) =====")
    class RandProj(OrthoAdam):  # random projection direction instead of g
        def step(self,p,g):
            self.t+=1; out=[]
            for i,(pi,gi) in enumerate(zip(p,g)):
                self.m[i]=self.b1*self.m[i]+(1-self.b1)*gi; self.v[i]=self.b2*self.v[i]+(1-self.b2)*gi*gi
                r=np.random.default_rng(self.t*1000+i).standard_normal(gi.shape)
                dmg=float(np.sum(self.m[i]*r)); drr=float(np.sum(r*r))
                m_perp=self.m[i]-self.alpha*(dmg/(drr+self.eps))*r
                mh=m_perp/(1-self.b1**self.t); vh=self.v[i]/(1-self.b2**self.t)
                out.append(pi-self.lr*mh/(np.sqrt(vh)+self.eps)-self.lr*self.wd*pi)
            return out
    class OrthoGradNotMom(Base):  # orthogonalize the GRADIENT against momentum instead
        name="ortho-grad"; n_state=2
        def __init__(self,lr,b1=0.9,b2=0.999,alpha=0.5,eps=1e-8,wd=0.01):
            super().__init__(lr,wd); self.b1=b1;self.b2=b2;self.alpha=alpha;self.eps=eps
        def reset(self,p): super().reset(p); self.m=[np.zeros_like(x) for x in p]; self.v=[np.zeros_like(x) for x in p]
        def step(self,p,g):
            self.t+=1; out=[]
            for i,(pi,gi) in enumerate(zip(p,g)):
                dmg=float(np.sum(self.m[i]*gi)); dmm=float(np.sum(self.m[i]*self.m[i]))
                g2=gi-self.alpha*(dmg/(dmm+self.eps))*self.m[i]
                self.m[i]=self.b1*self.m[i]+(1-self.b1)*g2; self.v[i]=self.b2*self.v[i]+(1-self.b2)*g2*g2
                mh=self.m[i]/(1-self.b1**self.t); vh=self.v[i]/(1-self.b2**self.t)
                out.append(pi-self.lr*mh/(np.sqrt(vh)+self.eps)-self.lr*self.wd*pi)
            return out
    for n,f in [("remove projection (alpha=0 == AdamW)",lambda l:OrthoAdam(l,alpha=0.0)),
                ("OrthoAdam (alpha*)",lambda l:OrthoAdam(l,alpha=best_alpha)),
                ("random projection dir",lambda l:RandProj(l,alpha=best_alpha)),
                ("orthogonalize grad (not mom)",lambda l:OrthoGradNotMom(l,alpha=best_alpha))]:
        bl,lr=best_lr_loss(task,p0,f,200,lrs); print(f"  {n:38s} final={bl:.4f}")

    # projection-magnitude over training (diagnostic plot)
    o=OrthoAdam(3e-3,alpha=best_alpha); p=[x.copy() for x in p0]; o.reset(p); ratios=[]
    for _ in range(200):
        L,g=task.grad_and_loss(p)
        idx=2; m=o.m[idx]
        if _>0:
            dmg=float(np.sum(m*g[idx])); dgg=float(np.sum(g[idx]*g[idx]))
            proj=(dmg/(dgg+1e-8))*g[idx]; ratios.append(float(np.linalg.norm(proj)/(np.linalg.norm(m)+1e-12)))
        p=o.step(p,g)
    plt.figure(figsize=(6,4)); plt.plot(ratios); plt.xlabel("step"); plt.ylabel("||proj_g(m)|| / ||m||")
    plt.title("OrthoAdam: relative projected (removed) momentum (Wq)"); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(f"{OUT}/fig_ortho_projection.png",dpi=110); plt.close()
    print(f"  mean ||proj||/||m|| over training = {np.mean(ratios):.3f}  (saved fig_ortho_projection.png)")
    print(f"\n[total {time.time()-t0:.0f}s]")

if __name__=="__main__":
    main()
