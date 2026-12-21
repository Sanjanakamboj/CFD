from .post import *
from .journals import RUNS

def read(path):
    s=path.read_bytes()
    return s.decode('utf-16' if s.startswith(b'\xff\xfe') else 'utf-8',errors='replace').replace('\r','')
def split():
    logs={}
    for batch in ['pilot','grids','viscous']:
        path=raw/(batch+'.trn')
        if not path.exists():continue
        t=read(path)
        if batch=='pilot':
            logs['moc24']=t[t.rfind('/file/read-case moc24.msh'):].split('Opening input/output transcript')[0]
            continue
        match=list(re.finditer(r'(?m)^Reading "(moc\d+|cone\d+|lam)\.msh',t))
        for j,x in enumerate(match):
            logs[x[1]]=t[x.start():match[j+1].start() if j<len(match)-1 else None]
    for lab in list(RUNS)+['lam']:
        if (raw/(lab+'.trn')).exists():logs[lab]=read(raw/(lab+'.trn'))
    return logs
def summary():
    log=split()
    print('Transcripts',list(log))
    s={};cv={};mesh=loadj('meshes')
    for lab in list(RUNS)+['lam']:
        if lab not in log:continue
        txt=log[lab]
        it,flux,mach=records(txt)
        print(lab,'sizes',it.shape,flux.shape,mach.shape)
        if not len(it):continue
        assert len(flux)==3 or lab in ("moc24","lam")
        for field,pat in [('orthogonal_quality','Minimum Orthogonal Quality'),('fluent_aspect','Maximum Aspect Ratio')]:
            v=re.findall(pat+r'\s*=\s*([-+0-9.eE]+)',txt)
            if v:mesh[lab][field]=float(v[-1])
        if len(flux)<3 or len(mach)<3:continue
        s[lab],cv[lab]=reduce(lab,txt,'def' if lab=='lam' else 'abc')
        print(lab,[s[lab][k] for k in ['solver_M','exit_M','angle','cf','cd','pt_ratio','imbalance_pct','accepted']],cv[lab]['rms_density_change'])
    if (raw/'means.trn').exists():
        t=read(raw/'means.trn')
        # The native checks were run sequentially, in the recorded order.
        chunks=re.split(r'(?m)^/report/surface-integrals/mass-weighted-avg Available surfaces:',t)
        print(len(chunks))
        assert len(chunks)==19
        assert t.count('Reading results')==6
        for i,lab in enumerate(['moc24','moc48','moc96','cone24','cone48','cone96']):
            part=chunks[3*i+1:3*i+4]
            def numbers(chunk):
                return [float(k) for k in re.findall(r'(?m)^\s*outlet\s+([0-9.+-Ee]+)\s*$',chunk)]
            print(lab,[numbers(x) for x in part])
            mach=numbers(part[0])[0]
            u,pressure=numbers(part[1])[:2]
            pt=numbers(part[2])[0]
            b=s[lab]
            assert abs(mach-b['solver_M'])<1e-6
            _,checkflux,_=records(part[0])
            b['refresh_flux']=abs(checkflux[-1,1])
            assert np.isclose(b['refresh_flux'],b['outlet'],rtol=1e-6,atol=0)
            cf=(u*b['outlet']+pressure*ASTAR*refs()['area'])/(1e6*ASTAR)
            b.update(native_axial=u,native_p=pressure,native_mach=mach,native_pt_ratio=pt/1e6,
                     cf_checkpoint=b['cf'],cf=cf,cf_err_pct=100*(cf/refs()['cf' if 'cone' not in lab else 'cone_cf']-1))
    g={}
    for f in ['moc','cone']:
        ks=[f+str(n) for n in (24,48,96)]
        if all(l in s and s[l]['accepted'] for l in ks):
            g[f]={k:gci(*(s[l][k] for l in ks)) for k in ['cd','solver_M','cf','angle','axis_M']}
    js('meshes',mesh)
    js('convergence',cv)
    js('gci',g)
    design=loadj('design')
    results=dict(study='Mach 6 axisymmetric nozzle study, December 2026',reference=refs(),mesh=mesh,design=design,runs=s,convergence=cv,gci=g)
    if 'moc96' in s and 'cone96' in s:
        m=s['moc96'];c=s['cone96']
        d=np.genfromtxt(res/'moc96_stations.csv',delimiter=',',names=True)
        x=d['x']-design['trials']['12']['shift'];i=x>=0
        er=d['axis_M'][i]-(6-5*np.maximum(0,1-x[i]/24)**2.35)
        results['contrast']=dict(length_ratio=design['trials']['12']['length']/design['cone_length'],cf_pct=(m['cf']/c['cf']-1)*100,delta_cf=m['cf']-c['cf'],span_ratio=c['core_span']/m['core_span'],axis_max_err=max(abs(er)),axis_rms=np.mean(er**2)**.5)
        results['contrast']['axis_max_err_x']=d['x'][i][np.argmax(abs(er))]
        if 'lam' in s and s['lam']['accepted']:results['contrast']['core_drop']=s['moc48']['core_mean']-s['lam']['core_mean']
    js('summary',results)
if __name__=='__main__':summary()
