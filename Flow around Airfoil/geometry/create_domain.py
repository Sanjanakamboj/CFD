"""Compute the far-field computational domain around an airfoil.

Airfoil sits at zero geometric incidence: leading edge at x=0, trailing edge
at x=chord. Angle of attack is applied via inlet velocity direction (see
cases/case_templates.py), not by rotating the geometry -- so the same domain
and mesh are reusable across an angle-of-attack sweep.
"""


def compute_domain(chord=1.0, upstream=5.0, downstream=20.0, top=10.0, bottom=10.0):
    """Returns the domain corners as multiples of chord upstream/downstream/
    top/bottom from the airfoil's leading/trailing edge.

    Defaults match the user's spec: 5c upstream, 20c downstream (top of
    their stated 15-20c range, for generous wake capture), 10c top/bottom.
    """
    return dict(
        xmin=-upstream * chord,
        xmax=chord + downstream * chord,
        ymin=-bottom * chord,
        ymax=top * chord,
    )
