"""One-off: flow visualization for the AoA=20 post-stall unsteady case,
showing the vortex-shedding wake (much wider domain than the attached-flow
AoA=4 case since the separated wake is far larger and vortices convect well
downstream of the airfoil).
"""
import sys
sys.path.insert(0, ".")
from flow_visualization import export_internal_field, plot_flow_field

case_dir = "../cases/NACA0012_Re1e6_AoA20_unsteady"
vtu_path = export_internal_field(case_dir, time="latestTime")
plot_flow_field(vtu_path, xlim=(-1.5, 8), ylim=(-4, 4), save_prefix="NACA0012_AoA20_shedding")
