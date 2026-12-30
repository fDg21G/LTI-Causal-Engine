"""Properties of the current engine that do not depend on the paper's missing generators."""
from common import *
r=np.random.default_rng(2)
m=max(abs(v2.hysteresis_area(x,y)+v2.hysteresis_area(x,-y)) for x,y in (r.normal(size=(2,60)) for _ in range(500)))
print("1. max |A(X,Y)+A(X,-Y)| over 500 random pairs: %.1e -> flipping the effect's sign always flips Layer 2"%m)
m=max(abs(v2.causal_score(x,y)[0]-v2.causal_score(x,-y)[0]) for x,y in (r.normal(size=(2,60)) for _ in range(500)))
print("   Layer 1 change under the same flip: %.1e (sign-blind)"%m)
print("2. False positives of the Fisher-Z step at alpha=.05, X and Y INDEPENDENT (2000 draws)")
def white(T):return r.normal(size=T)
def ar(T):
    x=np.zeros(T);e=r.normal(size=T)
    for i in range(1,T):x[i]=.9*x[i-1]+e[i]
    return x
for nm,g in(("white",white),("white+SavGol",lambda T:smooth(white(T))),("AR(.9)",ar),("AR(.9)+SavGol",lambda T:smooth(ar(T))),("random walk+SavGol",lambda T:smooth(np.cumsum(white(T))))):
    o=[]
    for T in(50,200):
        o.append(np.mean([v2.fisher_z_pvalue(*v2.causal_score(a,b),*v2.causal_score(b,a))<.05 for a,b in((g(T),g(T)) for _ in range(2000))]))
    print("   %-20s T=50 %5.1f%%   T=200 %5.1f%%"%(nm,*(100*np.array(o))))
print("3. Closing edge: share of draws where it flips the sign, and accuracy open/closed (2000 draws, T=50, noise .1)")
def areas(x,y):
    n=lambda v:(v-v.min())/np.ptp(v)-np.mean((v-v.min())/np.ptp(v)); X,Y=n(x),n(y); o=.5*np.sum(X[:-1]*Y[1:]-X[1:]*Y[:-1]); return o,o+.5*(X[-1]*Y[0]-X[0]*Y[-1])
for g in(osc,integ,step_relax,step_ramp):
    A=np.array([areas(*noisy(r,*g(r,50),.1)) for _ in range(2000)]); print("   %-11s flips %4.1f%% | open %5.1f%% closed %5.1f%%"%(g.__name__,100*np.mean((A[:,0]>0)!=(A[:,1]>0)),*(100*np.mean(A>0,0))))
print("4. Role of a clean/noisy smooth signal without the SavGol step of Algorithm 1 (engine itself never filters)")
for s in(0,.05,.2):
    c={k:0 for k in"EFQ"};cs=dict(c)
    for _ in range(1000):
        x,_y=noisy(r,*osc(r,100),s); c[v2.classify_role(x)]+=.1; cs[v2.classify_role(smooth(x))]+=.1
    print("   sine, noise %.2f raw %s | smoothed %s"%(s,{k:round(v) for k,v in c.items()},{k:round(v) for k,v in cs.items()}))
try: v2.robust_causal_direction("a",np.ones(50),"b",np.eye(50)[20]); print("5. ok")
except Exception as e: print("5. Constant input with an E/F input raises",type(e).__name__)
