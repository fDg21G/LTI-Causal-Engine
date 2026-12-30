import sys,os,warnings; warnings.simplefilter("ignore")
H=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[os.path.dirname(H),H]
import numpy as np
from scipy.signal import savgol_filter
from src import lti_engine as v2
import _engine_v5_may30 as may30, _engine_v5_jun11 as jun11
def smooth(x): return savgol_filter(x,min(11,len(x)-(1-len(x)%2)),2)
# NOTE: these generators are RECONSTRUCTIONS. The paper's own generators are not in the repo.
def noisy(r,x,y,s): return x+s*np.ptp(x)*r.normal(size=len(x)), y+s*np.ptp(y)*r.normal(size=len(y))
def ema(u,a):
    y=np.zeros_like(u)
    for i in range(1,len(u)): y[i]=y[i-1]+a*(u[i-1]-y[i-1])
    return y
def step(r,T): t0=r.integers(T//4,T//2); return (np.arange(T)>=t0).astype(float),t0
def step_decay(r,T):
    x,t0=step(r,T); d=r.integers(1,5); k=r.uniform(2,8); t=np.arange(T)-t0-d; return x,np.where(t>=0,np.exp(-np.maximum(t,0)/k),0.)
def step_gauss(r,T):
    x,t0=step(r,T); d=r.integers(1,5); return x,np.exp(-.5*((np.arange(T)-t0-d)/1.5)**2)
def step_ramp(r,T): x,_=step(r,T); return x,np.cumsum(x)
def step_relax(r,T): x,_=step(r,T); return x,ema(x,.15)
def osc(r,T):
    f=r.uniform(2,5); p=r.uniform(.3,1.2); t=np.linspace(0,1,T)*2*np.pi*f; q=r.uniform(0,6.28); return np.sin(t+q),np.sin(t+q-p)
def integ(r,T):
    x=smooth(np.cumsum(r.normal(size=T))); return x,ema(x,.2)
def rw(r,T):
    x=smooth(np.cumsum(r.normal(size=T+5))); return x[5:],x[:-5][:T]
def is_ab(res): return res[0]=="A -> B"
def l1(a,b):
    f=lambda z:z[0] if isinstance(z,tuple) else z
    return f(v2.causal_score(a,b))>f(v2.causal_score(b,a))
