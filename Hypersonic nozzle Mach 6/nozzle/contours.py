from .moc import *
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import brentq
from pathlib import Path
import json
root=Path(__file__).resolve().parents[1]
RT=.01
L=24.
R=np.sqrt(area(6.))
def arc(x):
    return 3-np.sqrt(4-np.minimum(abs(x),2)**2)
def inlet(x):
    return np.where(x<-1,np.minimum(3,arc(1)-(x+1)/np.sqrt(3)),arc(x))
def conical(angle=15):
    t=np.radians(angle)
    a=2*np.sin(t)
    end=a+(R-arc(a))/np.tan(t)
    return end,lambda x:np.where(x<=a,arc(x),arc(a)+(x-a)*np.tan(t))

def contour(net,angle):
    """Fit a tangent from the 2R* throat arc to the MOC streamline, by translation."""
    peak=np.argmax(net[:,2])
    q=net[:peak+1]
    t=np.radians(angle)
    a=2*np.sin(t)
    x,y=PchipInterpolator(q[:,2],q[:,:2],axis=0)(t)
    join=a+(y-arc(a))/np.tan(t)
    shift=join-x
    end=L+np.sqrt(35)*R+shift
    k=net[(net[:,0]>x+.006)&(net[:,0]<end-shift-.05)]
    fun=CubicHermiteSpline(np.r_[join,k[:,0]+shift,end],np.r_[y,k[:,1],R],np.r_[np.tan(t),np.tan(k[:,2]),0])
    def curve(z):
        return np.where(z<=a,arc(z),np.where(z<join,arc(a)+(z-a)*np.tan(t),fun(z)))
    return end,curve,shift,join

def design():
    plan={n:planar(n) for n in (7,20,50,100)}
    print(plan,flush=True)
    data={'planar':plan,'planar_target':area(2.4),'trials':{}}
    rec=([],[])
    a,b=wall(L,900),wall(L,1800,record=rec)
    for ang in (12,15,17):
        e0,f0,_,_=contour(a,ang)
        end,fn,shift,join=contour(b,ang)
        x=np.linspace(0,min(end,e0),10000)
        data['trials'][ang]=dict(length=end,shift=shift,join=join,change=max(abs(fn(x)-f0(x))))
    angle=12
    end,fn,shift,join=contour(b,angle)
    last=np.array(rec[1])
    data.update(arc_angle=angle,axis_intervals=1800,L=L,exit_mach_error=max(abs(last[:,2]-6)),exit_angle_deg=max(abs(np.degrees(last[:,3]))),last_points=len(last),raw_exit_radius=b[-1,1],area_error=abs(b[-1,1]**2/area(6.)-1),cone_length=conical()[0],design_radius=R,peak_deg=np.degrees(max(b[:,2])))
    print(data)
    assert np.all(np.diff([abs(z-area(2.4)) for z in plan.values()])<0) and abs(plan[100]/area(2.4)-1)<.01
    assert data['area_error']<.005 and data['exit_mach_error']<.03 and data['exit_angle_deg']<.1 and last[-1,1]>.99*R
    assert data['trials'][angle]['change']<.001
    (root/'results/design.json').write_text(json.dumps(data,indent=2))
    for name,(e,f) in [('cone',conical()),('moc',(end,fn))]:
        x=np.r_[np.linspace(-6,0,601)[:-1],np.linspace(0,e,12001)]
        r=np.where(x<0,inlet(x),f(x))
        np.savetxt(root/f'contours/{name}.csv',np.c_[x,r]*RT,delimiter=',',header='x_m,r_m',comments='')
    z=np.array(rec[0]);np.savez_compressed(root/'contours/net.npz',lines=z[z[:,1]<end-shift],last=last)
if __name__=='__main__':design()
