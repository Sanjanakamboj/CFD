"""Cross-check every exported surface value independently of the volume reader."""
import numpy as np
import pytest
from nozzle.post import res,loadj,refs,ASTAR
labels=['moc24','moc48','moc96','cone24','cone48','cone96','lam']
@pytest.mark.parametrize('label',labels)
def test_profiles(label):
    q=loadj('summary')['runs'][label]
    r=np.genfromtxt(res/(label+'_exit.csv'),delimiter=',',names=True)
    assert np.all(np.diff(r['r'])>0)
    assert np.ptp(r['M'][r['r']<.9])==pytest.approx(q['core_span'])
    assert abs(q['exit_M']-q['solver_M'])<.005
    assert np.all(np.isfinite(np.loadtxt(res/(label+'_stations.csv'),delimiter=',',skiprows=1)))
    assert q['flux_difference_pct']==pytest.approx(100*(q['face_mdot']/q['outlet']-1))
    if label=='lam':
        assert not q['accepted']
        assert q['peak_residual']>1.e-5 and q['imbalance_pct']>.1
        assert q['exit_min_axial_M']<1
        return
    assert q['imbalance_pct']<.1 and q['accepted']
    assert q['native_mach']==pytest.approx(q['solver_M'],abs=1.e-6)
    assert q['refresh_flux']==pytest.approx(q['outlet'],rel=1.e-6)
    thrust=q['native_axial']*q['refresh_flux']+q['native_p']*ASTAR*refs()['area']
    assert q['cf']==pytest.approx(thrust/(1.e6*ASTAR),rel=1.e-6)
    assert q['cf']==pytest.approx(q['cf_checkpoint'],rel=1.e-5)
    assert q['cf_checkpoint']==pytest.approx(loadj('convergence')[label]['checkpoints'][-1]['cf'])

def test_cone_profile_bias():
    # An integral of the exported primitives differs from Fluent's face flux.
    runs=loadj('summary')['runs']
    coarse,medium,fine=[runs['cone'+str(n)]['flux_difference_pct'] for n in (24,48,96)]
    assert coarse>medium>fine>0
    assert fine>.2  # even the fine grid misses the 0.2 percent diagnostic

def test_grid_results():
    d=loadj('summary')
    for f in ('cone','moc'):
        for key,delta in d['gci'][f].items():
            assert delta['delta']==pytest.approx(d['runs'][f+'96'][key]-d['runs'][f+'48'][key])
            assert ('gci_pct'in delta)==(delta['status']=='estimated')
