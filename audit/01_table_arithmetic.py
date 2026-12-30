"""Consistency checks on the numbers printed in the paper. Uses no engine code."""
import math
from scipy.stats import norm
print("== Table 2: smallest n per family for which every printed % is k/n")
t2={"Lagged":(20,25,90),"Oscillator":(0,20,100),"RandomWalk":(70,75,100),"Step":(100,100)}
for fam,v in t2.items():
    n=next(n for n in range(1,201) if all(abs(p*n/100-round(p*n/100))<1e-9 for p in v)); print(f"  {fam:11s} {v} -> n is a multiple of {n}")
L1,F,L2=zip((20,25,90),(0,20,100),(70,75,100),(100,100,None))
print("  mean Layer1",sum(L1)/4,"| mean Full",sum(F)/4)
print("  mean Layer2 excluding the '-' row: %.2f | counting '-' as 100: %.2f (printed 97.5)"%(sum(L2[:3])/3,(sum(L2[:3])+100)/4))
print("  text: Layer1 2/20=10%; but Table 2 Step row alone gives Layer1 >= 5/20 = 25% at n=5")
print("  text full engine 12/20: L2 10/14 right -> L1 2/6 right")
print("== Table 3: counts out of 270")
t3={"Mixed":(99.6,18.9,4.1),"ARMA":(99.3,51.5,31.9),"ExpDecay":(94.4,75.2,100),"Lagged":(91.9,53.3,100),"Osc":(91.5,52.6,47.4),"RW":(71.9,54.4,10.4),"Poly":(57,91.9,33.7),"Trend":(50.7,75.2,0),"Conf":(48.9,54.1,0),"Step":(1.1,61.5,100)}
tot=[0]*3
for f,v in t3.items():
    k=[round(p*2.7) for p in v]; ok=all(abs(round(100*a/270,1)-p)<.051 for a,p in zip(k,v)); tot=[a+b for a,b in zip(tot,k)]; print(f"  {f:9s}{k} rounds back: {ok}")
print("  totals",tot,["%.1f%%"%(t/27) for t in tot],"(printed 1907; 70.6/58.9/42.7)")
print("  Layer split: 626*.538+2074*.757 = %.0f"%(626*.538+2074*.757))
for nm,k in(("ANM",tot[1]),("IGCI",tot[2])):
    p=(tot[0]+k)/5400; z=(tot[0]-k)/2700/math.sqrt(2*p*(1-p)/2700); print(f"  two-proportion z LTI vs {nm}: z={z:.1f}, two-sided p={2*norm.sf(z):.1e}")
print("== Theorem 3 bound T >= c s^2/tau^2 log(1/delta), c=200, tau=.5, delta=.05")
for s in(.05,.1,.2,.5): b=200*s*s/.25; print(f"  sigma={s}: with log term {b*math.log(20):.0f}; without {b:.0f}")
print("== Table 6: probit(acc)/sqrt(T) (roughly constant within a column if sign is a Gaussian mean test)")
t6={.10:(96.8,99.1,99.8,100),.20:(93.4,97.2,99.2,99.9),.50:(71.2,78.6,83.2,88.1)}
for s,a in t6.items(): print("  sigma",s,["%.3f"%(norm.ppf(p/100)/math.sqrt(T)) if p<100 else "-" for p,T in zip(a,(20,30,50,100))])
print("== FRED window: Jan 2000..Jan 2023 inclusive =",23*12+1,"months (paper: 276)")
