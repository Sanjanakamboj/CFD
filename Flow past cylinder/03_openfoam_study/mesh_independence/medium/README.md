# Medium resolution

This folder is intentionally not a separate case. The "medium" resolution in
the mesh-independence study (see `../run_study.py` and
`../../../04_research_toolkit/report/report.pdf`) is exactly the mesh/case
every other Reynolds-number case in this project uses:

`../../cases/Re100_icoFoam`

Re-running it here would just duplicate that case for no benefit, so the
mesh-independence comparison reads its results directly from there instead.
