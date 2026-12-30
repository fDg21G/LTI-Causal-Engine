"""Table 6 attempt: first-order lag, tau=.5, 5000 runs per cell. Input and time step are not stated in the paper, so several are tried."""
from common import *
P={.05:(100,100,100,100),.1:(96.8,99.1,99.8,100),.2:(93.4,97.2,99.2,99.9),.5:(71.2,78.6,83.2,88.1)}
def A(X,Y):
    n=lambda v:(v-v.min(1,keepdims=True))/np.ptp(v,axis=1)[:,None]; X,Y=n(X),n(Y); X-=X.mean(1,keepdims=True);Y-=Y.mean(1,keepdims=True)
    return .5*(np.sum(X[:,:-1]*Y[:,1:]-X[:,1:]*Y[:,:-1],1)+X[:,-1]*Y[:,0]-X[:,0]*Y[:,-1])
def lag(X,dt,tau=.5):
    Y=np.zeros_like(X);a=1-np.exp(-dt/tau)
    for i in range(1,X.shape[1]):Y[:,i]=Y[:,i-1]+a*(X[:,i]-Y[:,i-1])
    return Y
r=np.random.default_rng(3);N=5000
def sine(T,span):
    dt=span/T;t=np.arange(T)*dt;return np.sin(2*np.pi*t/5+r.uniform(0,6.28,(N,1))),dt
def stepi(T,span):
    dt=span/T;return np.tile((np.arange(T)>=T//4).astype(float),(N,1)),dt
S={"sine, span 10 fixed":lambda T:sine(T,10),"sine, dt .1":lambda T:sine(T,.1*T),"sine, dt .5":lambda T:sine(T,.5*T),"step, span 10 fixed":lambda T:stepi(T,10),"step, dt .1":lambda T:stepi(T,.1*T)}
print("paper".ljust(22),{s:P[s] for s in P})
for nm,g in S.items():
    o={}
    for s in P:
        o[s]=[]
        for T in(20,30,50,100):
            X,dt=g(T);Y=lag(X,dt);o[s].append(round(100*np.mean(A(X+s*r.normal(size=X.shape),Y+s*r.normal(size=X.shape))>0),1))
    print(nm.ljust(22),o)
