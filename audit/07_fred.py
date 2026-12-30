"""Rerun Tables 4 and 5 on FRED data. Exact start/end months are not stated in the paper, so candidates matching its month counts are tried."""
from common import *
import pandas as pd
from statsmodels.tsa.stattools import grangercausalitytests as gc
D=os.path.join(H,"data"); d=pd.concat([pd.read_csv(f"{D}/{s}.csv",index_col=0,parse_dates=True) for s in("FEDFUNDS","UNRATE")],axis=1)
W={"2004-07 (48) Q/Q Deriv FED->UN":[("2004-01","2007-12")],
"2007-09 (24) Q/Q Hyst FED->UN":[("2007-01","2008-12"),("2007-07","2009-06"),("2007-12","2009-11"),("2008-01","2009-12")],
"2015-18 (36) Q/F Hyst UN->FED":[("2015-01","2017-12"),("2015-12","2018-11"),("2016-01","2018-12")],
"2022-23 (12) Q/Q Hyst FED->UN":[("2022-01","2022-12"),("2022-02","2023-01")],
"2000-23 (276) F/F Deriv FED->UN":[("2000-01","2022-12"),("2000-01","2023-01")]}
def g(a,b,L):
    try: r=gc(np.c_[b,a],L,verbose=False); return min(v[0]["ssr_ftest"][1] for v in r.values())
    except TypeError: r=gc(np.c_[b,a],L); return min(v[0]["ssr_ftest"][1] for v in r.values())
    except Exception as e: return float("nan")
sh=lambda q:("%s %s %.3f"%(q[0].replace("A","FED").replace("B","UN"),q[2][:5],q[1]))
for k,ws in W.items():
  print("PAPER",k)
  for a,b in ws:
    s=d[a:b]; f,u=s.FEDFUNDS.values,s.UNRATE.values
    full=d["2000-01":"2023-01"]; F=pd.Series(smooth(full.FEDFUNDS.values),full.index)[a:b].values; U=pd.Series(smooth(full.UNRATE.values),full.index)[a:b].values
    for nm,x,y in(("raw",f,u),("smoothed in window",smooth(f),smooth(u)),("smoothed on full series",F,U)):
      e=[m.robust_causal_direction("A",x,"B",y) for m in(may30,jun11,v2)]
      ra,rb=v2.causal_score(x,y),v2.causal_score(y,x)
      print(f"  {a}..{b} n={len(x)} {nm:23s} {v2.classify_role(x)}/{v2.classify_role(y)} C(F>U)={ra[0]:.3f} C(U>F)={rb[0]:.3f} p={v2.fisher_z_pvalue(*ra,*rb):.3f} | May30 {sh(e[0])} | Jun11 {sh(e[1])} | current {sh(e[2])}")
    L=max(1,min(12,len(f)//8)); print(f"     Granger raw levels, min p over lags 1..{L}: FED->UN {g(f,u,L):.3f}  UN->FED {g(u,f,L):.3f}")
