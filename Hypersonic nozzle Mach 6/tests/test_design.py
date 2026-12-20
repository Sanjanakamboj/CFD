from nozzle.mesh import grid_path
import json
import numpy as np
import pytest
from nozzle.quasi1d import *
from nozzle.gci import gci
from nozzle.contours import root
from nozzle.moc import planar

def test_reference():
    assert area(1)==1 and abs(area(6)-53.1798)<.00005
    d=refs()
    for k,v in [('nu_deg',84.9555),('cf',1.73126),('pressure',6.33361e-4),('temperature',.121951),('density',.00519356)]:
        assert np.isclose(d[k],v,rtol=1e-5)
    for m in [.05,.8,1.,1.15,6.,8.]:assert np.isclose(invert(area(m),m>=1),m)
    T=T0/1.2; rho=1e6/(R*T*1.2**3.5)
    assert np.isclose(mdot(1e6),rho*np.sqrt(G*R*T)*ASTAR)

def test_net():
    v=[abs(planar(n)-area(2.4)) for n in (7,20,50,100)]
    assert np.all(np.diff(v)<0) and v[-1]<.01*area(2.4)
    d=json.loads((root/'results/design.json').read_text())
    a=np.load(root/'contours/net.npz')['last']
    assert np.max(abs(a[:,2]-6))<.03 and np.max(abs(np.degrees(a[:,3])))<.1
    assert d['area_error']<.005 and d['trials']['12']['change']<.001
    assert a[-1,1]>.99*np.sqrt(area(6))

@pytest.mark.parametrize('p',[.8,1,1.7,2.,2.5])
def test_gci(p):
    a=gci(*[3+.04*h**p for h in [4,2,1]])
    assert np.isclose(a['order'],p) and np.isclose(a['extrapolated'],3)
    assert 'gci_pct' not in gci(19,10,12)
    assert 'gci_pct' not in gci(32,2,1)

@pytest.mark.parametrize('lab',['moc24','moc48','moc96','cone24','cone48','cone96','lam'])
def test_grid(lab):
    d=json.loads((root/'results/meshes.json').read_text())[lab]
    nx,ny=d['nx'],d['ny']
    with grid_path(lab).open() as f:
        while not next(f).startswith('(10 (1 '):pass
        points=np.loadtxt(f,max_rows=(nx+1)*(ny+1)).reshape(nx+1,ny+1,2)
        while not next(f).startswith('(13 (2 '):pass
        a,b,i,j=[int(s,16) for s in next(f).split()]
    assert (a,b,i,j)==(ny+3,2,1,2)
    assert np.diff(points[:,:,0],axis=0).min()>0
    assert np.diff(points[:,:,1],axis=1).min()>0
    assert np.allclose(points[:,0,1],0)
    assert np.isclose(points[:,-1,1].min(),.01)
    assert np.isclose(points[-1,-1,1],RT*np.sqrt(area(6)))
