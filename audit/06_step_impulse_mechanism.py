"""Why step->impulse inverts. For a unit step at t0 the closed area reduces to A ~ mean(Y) - Y(at the step)."""
from common import *
T=100;t=np.arange(T)
def run(kind,d,s,sm,n=270,sgn=1):
    r=np.random.default_rng(5);R=[]
    for _ in range(n):
        t0=r.integers(25,50);x=(t>=t0).astype(float);u=t-t0-d
        y=np.where(u>=0,np.exp(-np.maximum(u,0)/3.),0.) if kind=="decay" else (u==0).astype(float) if kind=="spike" else np.exp(-.5*(u/1.5)**2)
        x,y=noisy(r,x,sgn*y,s)
        if sm:x,y=smooth(x),smooth(y)
        c=v2.robust_causal_direction("A",x,"B",y);R.append((l1(x,y),v2.hysteresis_area(x,y)>0,is_ab(c),c[2]=="deriv"))
    return 100*np.mean(R,0)
print("accuracy %: L1 only / L2 only / current engine (share decided by Layer 1)")
for s in(.01,.05):
  for kind in("decay","spike","gauss"):
    for sm in(0,1):
      print(f"noise {s} {kind:5s} SavGol={sm} "+" | ".join("lag%d %3.0f/%3.0f/%3.0f (%2.0f)"%(d,*run(kind,d,s,sm)) for d in(0,1,3,5,8,12)))
print("negative impulse, noise .05, SavGol: "+" | ".join("lag%d L2 %3.0f"%(d,run("gauss",d,.05,1,sgn=-1)[1]) for d in(0,1,3,5,8,12)))
