# Toy: 1D upwind transport of two hemispheres (mu<0 and mu>0) with outflow at both ends,
# integrated with the code's two-register SSPRK(10,4) (incl. stage-6 delta) and the
# escaped recurrence of transport.cpp Update. Checks Q + escaped with and without sign(mu).
import numpy as np
gam0=[1]*10; gam1=[0]*10; beta=[1/6]*10; delta=[0]*10
gam0[4]=0.4; gam1[4]=0.6; beta[4]=1/15; delta[5]=-1.8; gam0[9]=0.6; gam1[9]=-0.5; beta[9]=0.1
N=64; dx=1/N; rng=np.random.default_rng(1)
u=rng.random((2,N))  # bins: 0 -> mu<0 (retrograde), 1 -> mu>0
sgn=np.array([-1.,1.]); v=np.array([0.7,-0.4])
def flux(u):
    F=np.zeros((2,N+1))
    for n in range(2):
        if v[n]>0: F[n,1:]=v[n]*u[n]; F[n,0]=0  # inflow vacuum
        else: F[n,:-1]=v[n]*u[n]; F[n,-1]=0
    return F
def outflow(F, signed):
    w=sgn if signed else np.ones(2)
    return sum(w[n]*(F[n,-1]-F[n,0]) for n in range(2))
for signed in (True, False):
    x=u.copy(); E=0.0; Q0=(sgn[:,None]*x).sum()*dx
    dt=0.5*dx
    for step in range(200):
        old=x.copy(); Eold=E
        for s in range(1,11):
            if s==6: old=old+delta[5]*x; Eold=Eold+delta[5]*E
            F=flux(x); h=dt*beta[s-1]
            E=gam0[s-1]*E+gam1[s-1]*Eold+h*outflow(F,signed)
            x=gam0[s-1]*x+gam1[s-1]*old-h*(F[:,1:]-F[:,:-1])/dx
    Q=(sgn[:,None]*x).sum()*dx
    print("signed" if signed else "unsigned", "Q0",Q0,"Q",Q,"E",E,"(Q+E-Q0)/Q0",(Q+E-Q0)/Q0)
