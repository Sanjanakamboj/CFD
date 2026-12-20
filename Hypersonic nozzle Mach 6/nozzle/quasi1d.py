"""Isentropic perfect-gas reference, SI."""
import numpy as np
from .moc import area,nu
from scipy.optimize import brentq
R=287.05
G=1.4
RT=.01
ASTAR=np.pi*RT**2
T0=600.
def invert(a,sup):
    return brentq(lambda m:area(m)-a,*((1.,30.) if sup else (1.e-8,1.)))
def mdot(p0):
    return p0*ASTAR/np.sqrt(T0)*np.sqrt(G/R)*(2/(G+1))**3
def refs():
    m=6.
    t=1/(1+.2*m*m)
    p=t**3.5
    mom=G*m*m*p*area(m)
    lam=(1+np.cos(np.pi/12))/2
    return dict(area=area(m),radius=np.sqrt(area(m)),temperature=t,pressure=p,density=t**2.5,nu_deg=np.degrees(nu(m)),mdot=mdot(1e6),momentum=mom,cf=mom+p*area(m),divergence_factor=lam,cone_cf=lam*mom+p*area(m),exit_T=t*T0)
