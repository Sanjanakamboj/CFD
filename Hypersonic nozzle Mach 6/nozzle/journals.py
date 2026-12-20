"""Rebuild Fluent 2027 R1 console commands in a fresh 2ddp solver.
Use separate working directories or unused case names to avoid overwriting results.
"""
from .contours import root
from pathlib import Path
import zipfile
RUNS={'moc24':(240,90),'cone24':(360,100),'moc48':(610,140),'cone48':(700,150),'moc96':(1300,220),'cone96':(1500,240)}
def setup(label):
    return f""" /file/read-case {label}.msh
/define/models/axisymmetric yes
/mesh/check
/mesh/quality
/define/models/solver/density-based-implicit yes
/define/models/viscous/inviscid yes
/define/models/energy yes
/define/operating-conditions/operating-pressure 0
/define/materials/change-create air air yes ideal-gas yes constant 1004.675 yes 28.9652068
/define/boundary-conditions/set/pressure-inlet inlet () p0 no 1000000 t0 no 600 quit
/define/boundary-conditions/set/pressure-outlet outlet () gauge-pressure no 633.36 quit
/solve/initialize/set-defaults/pressure 997100
/solve/initialize/set-defaults/temperature 599.5
/solve/initialize/set-defaults/x-velocity 31.63
/solve/initialize/list-defaults
/solve/initialize/initialize-flow
/file/interpolate/read-data ok {label}.ip
/report/surface-integrals/area-weighted-avg outlet () mach-number no
/solve/monitors/residual/convergence-criteria 1e-14 1e-14 1e-14 1e-14
/solve/set/courant-number 2
/solve/iterate 12
/solve/set/courant-number 6
/report/summary yes {label}.txt
""".lstrip()
def checkpoint(key,n):
    return f"""/solve/iterate {n}
/report/surface-integrals/mass-weighted-avg outlet () mach-number no
/report/fluxes/mass-flow no inlet outlet () no
/file/interpolate/write-data {key}.ip no pressure x-velocity y-velocity temperature () no
/file/export/ascii {key}_exit.csv (outlet) yes pressure temperature axial-velocity radial-velocity density mach-number total-pressure q yes
"""
def compile_journals():
    for lab,(a,b) in RUNS.items():
        steps=setup(lab)
        steps+=''.join(checkpoint(lab+'_'+k,n) for k,n in zip('abc',[a,b,b]))
        steps+=f'/file/write-case-data {lab}.cas.h5\n'
        (root/'journals'/f'{lab}.jou').write_text(steps)
    import numpy as np
    t=np.linspace(50,650,1001)
    conductivity=1004.675/.72*1.458e-6*t**1.5/(t+110.4)
    poly=np.polynomial.polynomial.polyfit(t,conductivity,7)
    coef=' '.join('%.12g'%q for q in poly)
    air='yes polynomial 8 '+coef+' yes sutherland three-coefficient-method 1.716079266e-5 273.15 110.4 yes 28.9652068'
    lam=setup('lam').replace('viscous/inviscid','viscous/laminar').replace('yes 28.9652068',air).replace('1000000','100000').replace('633.36 quit','63.336 quit\n/define/boundary-conditions/set/wall nozzle () thermal-bc yes temperature temperature no 300 quit').replace('997100','99710').replace('courant-number 2','courant-number 1').replace('iterate 12','iterate 20').replace('courant-number 6','courant-number 5')
    lam+=''.join(checkpoint('lam_'+j,k) for j,k in zip('abc',[1600,400,400]))+'/file/write-case-data lam.cas.h5\n'
    lam+='/solve/set/courant-number 0.5\n'+''.join(checkpoint('lam_'+j,k) for j,k in zip('def',[550,250,250]))+'/file/write-case-data lamStable.cas.h5\n'
    (root/'journals/lam.jou').write_text(lam)
    lines=[]
    for label in ['moc24','moc48','moc96','cone24','cone48','cone96']:
        lines+=['/file/read-case-data '+label+'.cas.h5 yes','/solve/iterate 1',
                '/report/surface-integrals/mass-weighted-avg outlet () mach-number no',
                '/report/fluxes/mass-flow no inlet outlet () no',
                '/report/surface-integrals/mass-weighted-avg outlet () axial-velocity no',
                '/report/surface-integrals/area-weighted-avg outlet () pressure no',
                '/report/surface-integrals/mass-weighted-avg outlet () total-pressure no']
    (root/'journals/means.jou').write_text(chr(10).join(lines)+chr(10))
    with zipfile.ZipFile(root/'M6Nozzle.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for d in ['meshes','journals']:
            for f in sorted((root/d).iterdir()):
                if f.is_file() and f.stem!='start':z.write(f,f.name)
if __name__=='__main__':compile_journals()
