"""Generate report tables and figures from summary.json."""
from .plots import *
def fmt(n):
    if n==0:return '0'
    x,e=f'{n:.2e}'.split('e')
    return r'$%s\times10^{%d}$'%(x,int(e))
def tbl(spec,h,body):
    return r'\tab{'+spec+'}{'+' & '.join(h)+r'\\\midrule'+'\n'+'\n'.join(' & '.join(row)+r'\\' for row in body)+'}\n'
def tag(l):
    return ('MOC ' if 'moc' in l else 'Cone ')+{'24':'C','48':'M','96':'F'}[l[-2:]] if l!='lam' else 'Laminar'
def make():
    a=loadj('summary');s=a['runs'];v=a['convergence'];q=a['mesh'];g=a['gci'];ref=a['reference'];d=a['design'];z=a['contrast']
    m=s['moc96'];c=s['cone96'];w=s['lam'];p=s['moc48']
    ids=['moc24','moc48','moc96','cone24','cone48','cone96','lam']
    text={}
    text['headline']=r'The contoured nozzle reduced the maximum core flow angle from %.2f to %.2f degrees. Its fine-grid vacuum thrust coefficient was %.2f\%% higher. Its diverging section was %.2f times as long.'%(c['core_max_angle'],m['core_max_angle'],z['cf_pct'],z['length_ratio'])
    text['summarytable']=tbl('lrrrr',['Fine Euler grid',r'$L/\rt$',r'$\Mo$',r'Core $\max|\theta|$',r'$\Cf$'],[[n,'%.2f'%ll,'%.4f'%b['solver_M'],r'$%.3f^\circ$'%b['core_max_angle'],'%.5f'%b['cf']] for n,ll,b in [('MOC',d['trials']['12']['length'],m),('Cone',d['cone_length'],c)]])
    text['reftable']=tbl('lr',['Mach 6 design quantity','Reference'],[[name,fmt(val) if val<.01 else f'{val:.6f}'] for name,val in zip([r'$A_e/A_*$',r'$r_e/\rt$',r'$p_e/p_0$',r'$T_e/T_0$',r'$\rho_e/\rho_0$',r'$\nu(6)$ in degrees',r'Ideal mass flow at 1 MPa (kg/s)',r'Uniform $\Cf$',r'Source-flow $\Cf$ for $15^\circ$'],[ref[k] for k in ['area','radius','pressure','temperature','density','nu_deg','mdot','cf','cone_cf']])])
    text['designtext']=r'Trial arc departure angles of $12^\circ$, $15^\circ$ and $17^\circ$ gave diverging lengths of %.3f, %.3f and %.3f throat radii. We selected $12^\circ$ because it keeps the straight tangent shortest and retains more of the computed streamline. The wall then turns through a maximum inclination of $%.2f^\circ$.'%tuple([d['trials'][x]['length'] for x in ['12','15','17']]+[d['peak_deg']])
    text['designchecks']=tbl('lr',['Design check','Value'],[
        ['Planar half-height ratios, 7 / 20 / 50 / 100 rays',' / '.join('%.4f'%v for v in d['planar'].values())],
        ['Planar target','%.6f'%d['planar_target']],
        ['Unadjusted exit area ratio, relative error',fmt(d['area_error'])],
        [r'Maximum wall shift, 900 to 1,800 intervals ($\rt$)',fmt(d['trials']['12']['change'])],
        ['Terminal ray, maximum Mach error',fmt(d['exit_mach_error'])],
        ['Terminal ray, maximum angle in degrees',fmt(d['exit_angle_deg'])]])
    text['bctable']=tbl('lrr',['Parameter','Euler','Laminar'],[['Reservoir pressure (Pa)','1,000,000','100,000'],['Reservoir temperature (K)','600','600'],['Outlet reference (Pa)','633.36','63.336'],['Wall','Slip','No slip, 300 K']])
    text['convtable']=tbl('lrrrrr',['Case','Iter.',r'Max. residual',r'$\epsilon_m$ (\%)','Max. range',r'Final $D_k$'],[[tag(l),str(v[l]['iteration']),fmt(v[l]['largest']),fmt(s[l]['imbalance_pct']),fmt(max(v[l]['relative_range'].values())),fmt(v[l]['rms_density_change'][-1])] for l in ids])
    text['convtext']=r'The six Euler cases met the residual, stability, flux and supersonic-exit checks. The largest final Euler mass imbalance was %s\%%. The laminar outlet requires a separate assessment in Section~\ref{visc}.'%fmt(max(s[l]['imbalance_pct'] for l in ids[:-1]))
    text['qualitytable']=tbl('lrrrrr',['Case','Cells','Min. orthog.','Max. aspect',r'Skew$^\dagger$',r'Min. $u_x/a$'],[[tag(l),f"{q[l]['cells']:,}",'%.4f'%q[l]['orthogonal_quality'],'%.2f'%q[l]['fluent_aspect'],'%.3f'%q[l]['max_equiangle_skew'],'%.3f'%s[l]['exit_min_axial_M']] for l in ids])+r'{\small $^\dagger$Maximum angular skew from the generated grid. Orthogonal quality and aspect ratio come from Fluent. C, M and F denote coarse, medium and fine.}'
    rows=[]
    for fam in ['moc','cone']:
        for key,label in zip(['cd','solver_M','cf','angle','axis_M'],[r'$C_d$',r'$\Mo$',r'$\Cf$',r'$\max|\theta|$ (deg)',r'$M_{\rm axis}$']):
            e=g[fam][key]
            flag={'oscillatory':'osc.','zero difference':'flat','order outside range':'order','estimated':'--'}[e['status']]
            rows.append([names[fam].replace('15° cone','Cone')+' '+label,'%.6f'%e['fine'],'%+.5g'%e['delta'],'%.2f'%e['order'] if 'order'in e else flag,'%.6f'%e['extrapolated'] if 'extrapolated'in e else '--','%.4g'%e['gci_pct'] if 'gci_pct'in e else flag])
    text['gcitable']=tbl('lrrrrr',['Quantity','Fine',r'$\Delta_{1-2}$','$p$','Extrapolated',r'GCI (\%)'],rows)
    text['gcitext']=r'Here \emph{osc.} denotes alternating differences and \emph{order} denotes an order outside the accepted range. Axis Mach uses the innermost exit face. The angle metric covers the entire exit.'
    text['gridtext']=r'The fine-grid difference in $\Cf$ between designs is %.5f. The corresponding changes from medium to fine are %.5f for the MOC wall and %.5f for the cone. Refinement also moves the innermost sample closer to the axis, so its trend contains a sampling effect.'%(z['delta_cf'],abs(g['moc']['cf']['delta']),abs(g['cone']['cf']['delta']))
    text['flowtext']=r'The MOC nozzle turns the gas over a longer distance. Its exit axis Mach is %.4f, compared with %.4f for the cone. Over the prescribed axis interval, the MOC solution differs from the design by %.3f RMS and %.3f at most.'%(m['axis_M'],c['axis_M'],z['axis_rms'],z['axis_max_err'])
    text['theorytext']=tbl('lrrr',['Maximum absolute error, mass mean','$M$',r'$p/p_0$',r'$T/T_0$'],[[n+' / '+region]+['%.5f'%b['deviation']['mass_'+k][region] for k in 'MpT'] for n,b in [('MOC',m),('Cone',c)] for region in ['upstream','throat','downstream']])+r'The throat region spans $|x|\le\rt$. Larger departures near the curved throat reflect radial gradients that the one-dimensional reference cannot represent.'
    text['exittable']=tbl('lrr',['Fine-grid quantity','MOC','Cone'],[[label]+[f'{b[k]:.6g}' for b in (m,c)] for k,label in [('solver_M','Mass-weighted exit Mach'),('core_min','Core minimum Mach'),('core_max','Core maximum Mach'),('core_max_angle','Largest core angle (deg)'),('pressure_ratio',r'Mass mean $p_e/p_0$'),('temperature_ratio',r'Mass mean $T_e/T_0$'),('native_pt_ratio',r'Mass mean $p_{0,e}/p_0$'),('cf',r'$\Cf$'),('cf_err_pct',r'Departure from respective estimate (\%)')]])
    text['exittext']=r'The mean Mach differs from 6 by %+.3f\%% for the MOC wall and %+.3f\%% for the cone. The conical core spans %.2f times the Mach interval of the contoured core. The MOC wall aligns the flow more closely with the axis, but its core Mach number varies more. The pressure contribution is retained in both thrust estimates.'%(m['exit_err_pct'],c['exit_err_pct'],z['span_ratio'])
    text['flowtext']+=r' The largest departure is a dip near $x/\rt=%.1f$, where the design already prescribes Mach 6. The terminal characteristic alone cannot establish uniformity downstream of the throat join.'%z['axis_max_err_x']
    text['exittext']+=r' The small excess above unity in the conical total-pressure ratio decreases with refinement. We interpret it as numerical error.'
    text['gridtext']+=r'\par\textbf{Exit flux check.} On the cone, integrating the exported $\rho u_x$ gave %.3f\%%, %.3f\%% and %.3f\%% more mass flow than the solver flux from coarse to fine. A reconstructed cell value need not reproduce a numerical face flux. We use the converged outlet flux times the Fluent mass-weighted axial velocity, plus $A_e$ times the Fluent area-mean pressure. We reloaded the saved data and advanced one iteration to refresh these face reports.'%tuple(s['cone'+str(i)]['flux_difference_pct'] for i in (24,48,96))
    return text,a

def publish():
    text,a=make()
    s=a['runs'];z=a['contrast'];v=a['convergence']
    m=s['moc96'];c=s['cone96'];w=s['lam'];p=s['moc48']
    text['visctext']=r'The single laminar calculation uses the medium axial grid, 96 radially clustered cells and a 300~K no-slip wall. The inlet total pressure is one tenth of the Euler value. Sutherland viscosity uses $\mu=1.458\times10^{-6}T^{3/2}/(T+110.4)$ in SI units. A polynomial fit to $k=c_p\mu/0.72$ over 50--650~K approximates a constant Prandtl number. Continuity oscillated at Courant number 5. After saving iteration 2,420 we continued at 0.5 for 1,050 iterations.'
    text['visctable']=tbl('lr',['Diagnostic','Value'],[
        ['Final residual maximum',fmt(w['peak_residual'])],['Final mass imbalance (percent)',fmt(w['imbalance_pct'])],
        [r'Lowest sampled exit $u_x/a$','%.4f'%w['exit_min_axial_M']],
        ['Final RMS fractional density change',fmt(v['lam']['rms_density_change'][-1])],
        ['Cells below the 99 percent threshold at the wall',str(w['bl_cells'])]])
    text['visccomment']=r'\note{\textbf{Diagnostic only.} The residual and mass imbalance both exceed the limits. The near-wall exit flow is locally subsonic. We exclude this run from the performance comparison. No viscous grid study was performed.}'
    text['conclusions']=r'\note{\textbf{The choice depends on the exit requirement.} On the fine grids the MOC design held the largest core flow angle to $%.2f^\circ$, compared with $%.2f^\circ$ for the cone. The cone gave the smaller core Mach range, %.3f compared with %.3f.}\par The MOC result is closer to the design mean Mach and has the higher axial thrust coefficient. That advantage comes with a much longer diverging wall. The wider Mach range of the MOC case deserves attention before the contour is used as a uniform-flow test section. A useful next design step is to vary the throat transition while retaining the target exit area.'%(m['core_max_angle'],c['core_max_angle'],c['core_span'],m['core_span'])
    text['runtimetext']=r'The production transcript for the coarse cone and the four refined grids spans 12~min 8~s including setup, output and interactive delays. It excludes the pilot and laminar runs. Elapsed time depends on the machine and reporting frequency.'
    (root/'report/numbers.tex').write_text('\n'.join('\\newcommand{\\'+k+'}{'+value+'}\n' for k,value in text.items()))
if __name__=='__main__':
    geom();meshplot();fieldfig();history(loadj('summary')['runs']);compare();visc();publish()
