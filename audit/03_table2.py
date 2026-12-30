"""Table 2 pattern: does the pre-v2 engine (Layer 1 first, fixed 0.05 margin) produce 'Full' far below 'Layer 2 only' on smooth pairs?"""
from common import *
for s in(0.,.05):
  print("noise",s,"(1000 draws, T=100, smoothed as in Algorithm 1)")
  for g in (integ,osc,rw):
    r=np.random.default_rng(1); R=[]
    for _ in range(1000):
      x,y=noisy(r,*g(r,100),s); x,y=smooth(x),smooth(y)
      R.append([l1(x,y),is_ab(jun11.robust_causal_direction("A",x,"B",y)),is_ab(v2.robust_causal_direction("A",x,"B",y)),v2.hysteresis_area(x,y)>0,v2.classify_role(x)==v2.classify_role(y)=="Q"])
    print("  %-6s L1 only %5.1f | full Jun11 %5.1f | full current %5.1f | L2 only %5.1f | Q/Q share %5.1f"%(g.__name__,*(100*np.mean(R,0))))
