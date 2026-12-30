"""Step->impulse: which mechanism makes accuracy collapse? 270 draws per cell (9 configs x 30), like the paper."""
from common import *
eng={"May30":lambda a,b:may30.robust_causal_direction("A",a,"B",b),"Jun11":lambda a,b:jun11.robust_causal_direction("A",a,"B",b),"current":lambda a,b:v2.robust_causal_direction("A",a,"B",b)}
print("%-22s %-7s %-6s | %6s %6s %7s | L1 only  L2 only | current: %%deriv acc(deriv) acc(hyst)"%("generator","sign","SavGol",*eng))
for g in (step_decay,step_gauss,step_relax,step_ramp):
  for sgn in (1,-1):
    for sm in (0,1):
      r=np.random.default_rng(0); R=[]
      for T in(50,100,200):
        for s in(.05,.2,.5):
          for _ in range(30):
            x,y=g(r,T); x,y=noisy(r,x,sgn*y,s)
            if sm:x,y=smooth(x),smooth(y)
            c=eng["current"](x,y)
            R.append([is_ab(e(x,y)) for e in eng.values()]+[l1(x,y),v2.hysteresis_area(x,y)>0,c[2]=="deriv"])
      R=np.array(R,float); d=R[:,5]==1; m=100*R.mean(0)
      print("%-22s %-7s %-6s | %6.1f %6.1f %7.1f | %6.1f  %6.1f | %5.1f %6.1f %6.1f"%(g.__name__,"excit" if sgn>0 else "inhib",bool(sm),*m[:6],100*R[d,2].mean() if d.any() else np.nan,100*R[~d,2].mean() if (~d).any() else np.nan))
