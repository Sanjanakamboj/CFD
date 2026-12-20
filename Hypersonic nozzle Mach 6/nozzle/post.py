"""Reduce Fluent checkpoint files. All coordinates and primitive quantities in SI."""
from .quasi1d import *
from .contours import root
from .gci import gci
from .journals import RUNS
import re,json
raw=root/'runs'
res=root/'results'
def js(name,d):
    (res/(name+'.json')).write_text(json.dumps(d,indent=2,allow_nan=False,default=lambda z:z.item())+'\n')
def loadj(name):
    return json.loads((res/(name+'.json')).read_text())
def field(key,nx,ny):
    # Read Fluent version 3 ASCII interpolation data, using the saved field order.
    with (raw/(key+'.ip')).open() as f:
        v,dim,n,nf=[int(f.readline()) for _ in range(4)]
        assert (v,dim,n,nf)==(3,2,nx*ny,4)
        labels=['x','y']+[f.readline().strip() for _ in range(nf)]
        a=np.fromstring(f.read().replace('(',' ').replace(')',' '),sep=' ').reshape(6,n)
    j=np.argsort(a[0]).reshape(nx,ny)
    j=np.take_along_axis(j,np.argsort(a[1,j]),axis=1)
    b=dict(zip(labels,a[:,j]))
    x,r,t,u,v,p=[b[k] for k in ('x','y','temperature','x-velocity','y-velocity','pressure')]
    assert np.diff(r,axis=1).min()>0 and t.min()>0 and p.min()>0 and np.isfinite(a).all()
    return dict(x=x,r=r,T=t,u=u,v=v,p=p,rho=p/(R*t),M=np.hypot(u,v)/np.sqrt(G*R*t))
def surface(key,ny,lam):
    a=np.loadtxt(raw/(key+'_exit.csv'),delimiter=',',skiprows=1)
    assert a.shape==(ny,10) and np.isfinite(a).all()
    _,x,r,p,t,u,v,rho,m,pt=a[a[:,2].argsort()].T
    re=RT*refs()['radius']
    b=np.linspace(0,1,ny+1)
    if lam:b=1-np.expm1(4.8*(1-b))/np.expm1(4.8)
    b*=re
    assert np.max(abs(.5*(b[1:]+b[:-1])-r))<2.e-7
    da=np.pi*np.diff(b*b)
    wt=rho*u*da
    p0=1e5 if lam else 1e6
    angle=np.degrees(np.arctan2(v,u))
    i=r<.9*re
    q=dict(exit_M=np.average(m,weights=wt),exit_area_M=np.average(m,weights=da),exit_min_M=min(m),exit_min_axial_M=min(u/np.sqrt(G*R*t)),core_min=min(m[i]),core_max=max(m[i]),core_span=np.ptp(m[i]),core_max_angle=max(abs(angle[i])),angle=max(abs(angle)),axis_M=m[0],cf=np.sum((p+rho*u*u)*da)/(p0*ASTAR),pt_ratio=np.average(pt,weights=wt)/p0,face_mdot=sum(wt),core_mean=np.average(m[i],weights=wt[i]),pressure_ratio=np.average(p,weights=wt)/p0,temperature_ratio=np.average(t,weights=wt)/T0)
    q.update(profile_cf=q["cf"],exit_speed_axial=np.average(u,weights=wt),area_p=np.average(p,weights=da))
    if lam:
        # Local edge reference from the last outer maximum in axial speed.
        # Count cells from wall to first u >= 0.99 u_edge, with edge in outer 25%.
        edge=np.where(r>.75*re)[0][np.argmax(u[r>.75*re])]
        j=np.where((np.arange(ny)>=edge)&(u>=.99*u[edge]))[0][-1]
        deficit=1-rho[j:]*u[j:]/(rho[edge]*u[edge])
        eff=re**2-sum(deficit*da[j:])/np.pi
        q.update(edge_r_ratio=r[edge]/re,edge_u=u[edge],bl_cells=ny-j-1,thickness99_mm=1000*(re-r[j]),displacement_mm=(re-np.sqrt(eff))*1000,eff_area_ratio=eff/RT**2)
    return q,dict(r=r/re,M=m,angle=angle,pt=pt/p0,u=u,p=p/p0,T=t/T0,rho=rho)
def stations(b,lab):
    lam=lab=='lam'
    n=b['r'].shape[1]
    edges=np.linspace(0,1,n+1)
    if lam:edges=1-np.expm1(4.8*(1-edges))/np.expm1(4.8)
    da=np.diff(edges**2)
    x=b['x'].mean(axis=1)
    wall=np.loadtxt(root/('contours/'+('cone' if 'cone' in lab else 'moc')+'.csv'),delimiter=',',skiprows=1)
    ar=(np.interp(x,*wall.T)/RT)**2
    m=np.array([invert(a,xx>0) for a,xx in zip(ar,x)])
    t=1/(1+.2*m*m)
    p=t**3.5
    out={'x':x/RT,'ref_M':m,'ref_T':t,'ref_p':p,'axis_M':b['M'][:,0]}
    dev={}
    for avg,weight in [('area',np.broadcast_to(da,b['M'].shape)),('mass',da*b['rho']*b['u'])]:
        for k,v in [('M',1.),('T',600.),('p',1.e5 if lam else 1.e6)]:
            val=np.average(b[k]/v,axis=1,weights=weight)
            out[avg+'_'+k]=val
            err=abs(val-out['ref_'+k])
            dev[avg+'_'+k]={h:err[i].max() for h,i in [('upstream',x<-RT),('throat',abs(x)<=RT),('downstream',x>RT)]}
    lines=list(out)
    np.savetxt(res/(lab+'_stations.csv'),np.array([out[k] for k in lines]).T,delimiter=',',header=','.join(lines),comments='')
    return out,dev
def records(txt):
    sci=r'([-+0-9][-.+0-9Ee]*)'
    it=np.array(re.findall(r'(?m)^\s*(\d+)\s+'+(sci+r'\s+')*4+r'\d+:\d+:\d+',txt),float)
    flux=np.array(re.findall(r'(?m)^\s*inlet\s+'+sci+r'\s+outlet\s+'+sci+r'\s+[- ]+\s+Net\s+'+sci,txt),float)
    mach=np.array(re.findall(r'Mass-Weighted Average\s+Mach Number\s+[- ]+\s+outlet\s+'+sci,txt),float)
    return it,flux,mach
def reduce(lab,txt,letters='abc'):
    meta=loadj('meshes')[lab]
    nx,ny=meta['nx'],meta['ny']
    lam=lab=='lam'
    it,flux,ma=records(txt)
    print(lab,it.shape,flux.shape,ma.shape,flush=True)
    assert len(it)>10 and len(flux)>=len(letters) and len(ma)>=len(letters)
    np.savetxt(res/(lab+'_history.csv'),it,header='iteration,continuity,axial,radial,energy',comments='',delimiter=',')
    vals=[]
    diffs=[]
    for k,(mi,mo,net),mach in zip(letters,flux[-len(letters):],ma[-len(letters):]):
        key=lab+'_'+k
        q,s=surface(key,ny,lam)
        b=field(key,nx,ny)
        q.update(inlet=mi,outlet=abs(mo),net=net,solver_M=mach,imbalance_pct=100*abs(net)/mi,cd=mi/mdot(1e5 if lam else 1e6))
        p0=1e5 if lam else 1e6
        # The exit cells carry primitive states. Use Fluent's conservative
        # boundary flux for the momentum scale and monitor the mismatch.
        q.update(cf=(abs(mo)*q['exit_speed_axial']+ASTAR*refs()['area']*q['area_p'])/(p0*ASTAR),
                 flux_difference_pct=100*(q['face_mdot']/abs(mo)-1))
        if vals:diffs.append(np.sqrt(np.mean(((b['rho']-old)/b['rho'])**2)))
        old=b['rho']
        vals.append(q)
    change={k:np.ptp([q[k] for q in vals])/abs(q[k]) for k in ['inlet','outlet','solver_M','cf']}
    final_res=max(it[-1,1:])
    ok=bool((diffs[-1]<diffs[0] or max(diffs)<1e-11) and max(change.values())<1e-4 and diffs[-1]<1e-5 and q['imbalance_pct']<.1 and q['exit_min_axial_M']>1 and final_res<1e-5)
    conv=dict(iteration=int(it[-1,0]),residuals=it[-1,1:].tolist(),largest=final_res,relative_range=change,rms_density_change=diffs,falling=bool(diffs[-1]<diffs[0]),checkpoints=vals,accepted=ok)
    if lab in ('moc96','cone96'):
        np.savez_compressed(res/(lab+'_mach.npz'),x=b['x'],M=b['M'])
    st,dev=stations(b,lab)
    np.savetxt(res/(lab+'_exit.csv'),np.array(list(s.values())).T,delimiter=',',header=','.join(s.keys()),comments='')
    q=dict(q,iteration=conv['iteration'],accepted=ok,peak_residual=final_res,exit_err_pct=100*(q['solver_M']/6-1),cf_err_pct=100*(q['cf']/refs()['cf' if 'cone' not in lab else 'cone_cf']-1),deviation=dev)
    return q,conv
