"""Build 2-D Fluent face meshes (SI) for a meridional half-section."""
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicHermiteSpline
from .contours import root, RT, inlet
import json
def make(family,nx,ny,lam=False):
    (root/'meshes').mkdir(exist_ok=True)
    contour=np.loadtxt(root/f'contours/{family}.csv',skiprows=1,delimiter=',')/RT
    end=contour[-1,0]
    nc=nx//5
    t=np.linspace(0,1,nc+1)
    s=np.linspace(0,1,nx-nc+1)
    x=np.r_[-6*(.42*t+.58*t**2)[:0:-1],end*(.16*s+.84*s**2)]
    from .contours import conical
    r=np.interp(x,contour[:,0],contour[:,1])
    r[:nc]=inlet(x[:nc])
    r[nc:]=conical()[1](x[nc:]) if family=='cone' else np.round(r[nc:],7)
    y=np.linspace(0,1,ny+1)
    if lam:
        h=4.8
        Y=r[:,None]*(1-np.expm1(h*(1-y))/np.expm1(h))
        Y[:,0]=0
    else:Y=r[:,None]*y
    x*=RT
    Y*=RT
    assert np.diff(Y,axis=1).min()>0 and np.diff(x).min()>0
    pts=np.stack(np.broadcast_arrays(x[:,None],Y),axis=-1).reshape(-1,2)
    def node(i,j):return 1+i*(ny+1)+j
    def cell(i,j):return 1+i*ny+j
    # Reverse the working edge order when writing to put Fluent c0 on the left.
    faces=[(2,'interior','inside',[(node(i,j),node(i+1,j),cell(i,j-1),cell(i,j)) for i in range(nx) for j in range(1,ny)]+[(node(i,j),node(i,j+1),cell(i,j),cell(i-1,j)) for i in range(1,nx) for j in range(ny)]),
           (4,'pressure-inlet','inlet',[(node(0,j),node(0,j+1),cell(0,j),0) for j in range(ny)]),
           (5,'pressure-outlet','outlet',[(node(nx,j+1),node(nx,j),cell(nx-1,j),0) for j in range(ny)]),
           (3,'wall','nozzle',[(node(i,ny),node(i+1,ny),cell(i,ny-1),0) for i in range(nx)]),
           (37,'axis','centerline',[(node(i+1,0),node(i,0),cell(i,0),0) for i in range(nx)])]
    label='lam' if lam else family+str(ny)
    with (root/'meshes'/(label+'.msh')).open('w') as f:
        def p(a):print(a,file=f)
        p('(0 "Mach 6 nozzle in metres")\n(2 2)')
        p(f'(10 (0 1 {len(pts):x} 0 2))\n(12 (0 1 {nx*ny:x} 0))\n(13 (0 1 {2*nx*ny+nx+ny:x} 0))')
        p(f'(10 (1 1 {len(pts):x} 1 2)(')
        np.savetxt(f,pts,fmt='%.14g')
        p('))')
        p(f'(12 (1 1 {nx*ny:x} 1 3))')
        a=1
        for z,(typ,name,n,fc) in enumerate(faces,2):
            p(f'(13 ({z:x} {a:x} {a+len(fc)-1:x} {typ:x} 2)(')
            for row in fc:p('%x %x %x %x'%(row[1],row[0],row[2],row[3]))
            p('))')
            a+=len(fc)
        p('(45 (1 fluid airzone)())')
        for z,(typ,name,n,fc) in enumerate(faces,2):p(f'(45 ({z} {name} {n})())')
    X=np.repeat(.5*(x[:-1]+x[1:]),ny)
    Z=.25*(Y[:-1,:-1]+Y[1:,:-1]+Y[1:,1:]+Y[:-1,1:]).ravel()
    W=np.repeat(.5*(r[:-1]+r[1:]),ny)
    M=np.linspace(.02,6.5,40001)
    A=((5+M*M)/6)**3/M
    Ma=np.where(X<0,np.interp(W**2,A[M<1][::-1],M[M<1][::-1]),np.interp(W**2,A[M>1],M[M>1]))
    T=600/(1+.2*Ma*Ma)
    P=(1e5 if lam else 1e6)*(T/600)**3.5
    B=np.repeat(np.diff(r)*RT/np.diff(x),ny)*Z/(W*RT)
    U=Ma*np.sqrt(1.4*287.05*T/(1+B*B))
    with (root/'meshes'/(label+'.ip')).open('w') as file:
        for j in [3,2,len(X),4,'temperature','y-velocity','x-velocity','pressure']:print(j,file=file)
        for t in [X,Z,T,U*B,U,P]:
            print('(',end='',file=file)
            np.savetxt(file,t,fmt='%.16e')
            print(')',file=file)
    dx=np.diff(x)[:,None]
    dy=np.diff(Y,axis=1)
    slope=np.diff(Y,axis=0)/dx
    angle=np.arctan(abs(slope)).max()
    aspect=max(np.max(dx/np.minimum(dy[1:],dy[:-1])),np.max(np.maximum(dy[1:],dy[:-1])/dx))
    return label,dict(nx=nx,ny=ny,cells=nx*ny,max_nonorth_deg=np.degrees(angle),max_equiangle_skew=angle*2/np.pi,aspect_bound=aspect,min_dy=dy.min(),min_dx=dx.min())
def grid_path(label):
    path=root/'meshes'/(label+'.msh')
    if not path.exists():
        meta=json.loads((root/'results/meshes.json').read_text())[label]
        make('cone' if label.startswith('cone') else 'moc',meta['nx'],meta['ny'],label=='lam')
    return path

if __name__=='__main__':
    meta=dict(make(family,120*n,24*n) for family in ['moc','cone'] for n in (1,2,4))
    meta.update([make('moc',240,96,True)])
    (root/'results/meshes.json').write_text(json.dumps(meta,indent=2))
    print(meta)
