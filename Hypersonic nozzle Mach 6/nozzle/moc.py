"""Inverse steady axisymmetric characteristic net. Lengths in throat radii."""
import numpy as np
from scipy.interpolate import PchipInterpolator

def area(m):
    return ((5+m*m)/6)**3/m

def nu(m):
    u=np.sqrt(m*m-1)
    return np.sqrt(6)*np.arctan(u/np.sqrt(6))-np.arctan(u)

ma=np.linspace(1.00000001,12.,70000)
inv=PchipInterpolator(nu(ma),ma,extrapolate=False)

def wall(L=45.,N=900,order=2.35,record=None):
    # Prescribe centreline Mach. March C+ from the upstream foot and
    # C- backwards from the downstream foot. a,b denote dr/dx.
    dx=L/N
    x=np.arange(1,int((L+100)/dx))*dx
    m=6-5*np.maximum(0,1-x/L)**order
    v=nu(m)
    t=x*0
    r=x*0
    f=x*0
    net=[]
    for k in range(int(96/dx)):
        mu=np.arcsin(1/m)
        a,b=np.tan(t+mu),np.tan(t-mu)
        if k==0:
            s=0.5*np.gradient(v,dx)/np.tan(mu)
        else:
            s=np.sin(mu)*np.sin(t)/r
        pa=s/np.cos(t+mu)
        pb=s/np.cos(t-mu)
        A,B=a[:-1],b[1:]
        P,Q=pa[:-1],pb[1:]
        for it in range(5):
            X=(r[1:]-r[:-1]+A*x[:-1]-B*x[1:])/(A-B)
            Y=r[:-1]+A*(X-x[:-1])
            w1=t[:-1]-v[:-1]-P*(X-x[:-1])
            w2=t[1:]+v[1:]+Q*(X-x[1:])
            T=(w1+w2)*.5
            V=(w2-w1)*.5
            M=inv(V)
            U=np.arcsin(1/M)
            a1,b1=np.tan(T+U),np.tan(T-U)
            A,B=.5*(a[:-1]+a1),.5*(b[1:]+b1)
            g=np.sin(U)*np.sin(T)/Y
            P,Q=.5*(pa[:-1]+g/np.cos(T+U)),.5*(pb[1:]+g/np.cos(T-U))
        # Integrate the streamfunction along the outgoing family.
        dr=Y-r[:-1]
        ds=X-x[:-1]
        F=f[:-1]+r[:-1]/area(m[:-1])*(np.cos(t[:-1])*dr-np.sin(t[:-1])*ds)+Y/area(M)*(np.cos(T)*dr-np.sin(T)*ds)
        ix=np.where((F>=1)&(f[:-1]<1))[0]
        if len(ix):
            h=(1-f[ix])/(F[ix]-f[ix])
            net.extend(np.array([o[ix]+h*(p[ix]-o[ix]) for o,p in [(x,X),(r,Y),(t,T),(m,M)]]).T)
        if record is not None:
            # outgoing characteristics sampled every 1.2 throat radii
            jj=np.where((F<=1.001)&(np.arange(len(X))%max(1,round(1.2/dx))==0))[0]
            record[0].extend(zip(jj,X[jj],Y[jj]))
            ix=N-1
            if ix<len(X) and F[ix]<=1.001:
                record[1].append([X[ix],Y[ix],M[ix],T[ix]])
        if not len(F) or np.nanmin(F)>1.02:break
        x,r,t,v,m,f=X,Y,T,V,M,F
    return np.array(sorted(net,key=lambda row:row[0]))
def planar(n):
    """Planar centred fan with n rays, reflected characteristics and turning wall."""
    b=nu(2.4)/2
    def point(p,q,a,c):
        x=(q[1]-p[1]+a*p[0]-c*q[0])/(a-c)
        return x,p[1]+a*(x-p[0])
    rays=np.linspace(b/n,b,n)
    throat=(0.,1.)
    prev=[]
    for j,beta in enumerate(rays):
        L=throat
        mu0=np.arcsin(1/inv(beta))
        slope=np.tan(beta-mu0)
        row=[]
        for i,alpha in enumerate(rays[:j+1]):
            theta=beta-alpha
            mu=np.arcsin(1/inv(beta+alpha))
            next_s=np.tan(theta-mu)
            up=np.tan(theta+mu)
            if i==j:
                P=point(L,(0,0),.5*(slope+next_s),0)
            else:
                P=point(L,prev[i],.5*(slope+next_s),.5*(up+prev[i][2]))
            row.append((*P,up,theta))
            L=P
            slope=next_s
        prev=row
    s=np.tan(b)
    W=throat
    for p in prev:
        t=np.tan(p[3])
        W=point(p,W,p[2],.5*(s+t))
        s=t
    return W[1]
