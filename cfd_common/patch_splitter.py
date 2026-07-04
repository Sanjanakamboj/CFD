"""Generate topoSetDict / createPatchDict to split a merged `allBoundary`
physical group (see below) back into named OpenFOAM patches.

Background: gmshToFoam in the opencfd/openfoam-default:latest image crashes
with a nullptr dereference whenever the mesh has more than one named
physical surface group (confirmed by isolated testing -- reproducible even
on a trivial box mesh, independent of a separate bind-mount-related crash
also worked around in docker_runner.py). The fix used everywhere in this
project: export the mesh with every boundary face in a single merged
`allBoundary` physical group, convert with gmshToFoam, then recover the real
patch names here via topoSet (geometric face selectors) + createPatch.

Each patch selector must derive from `patchToFace allBoundary` (restricting
to boundary faces only, never touching interior faces), and any patch near
a curved/thin body must exclude z-normal faces -- otherwise front/back cap
faces that happen to be geometrically close (e.g. near a cylinder or airfoil
surface) get double-counted (confirmed and fixed in both the cylinder and
airfoil projects).
"""


def box_patch(name, xmin, ymin, zmin, xmax, ymax, zmax, exclude_normal=False):
    return dict(name=name, kind="box", box=(xmin, ymin, zmin, xmax, ymax, zmax),
                exclude_normal=exclude_normal)


def normal_patch(name):
    """A patch identified purely by having a z-component to its face normal
    (e.g. the pseudo-2D front/back caps) -- unambiguous, independent of
    position, since no other patch in these single-cell-thick meshes has any
    z-normal component.
    """
    return dict(name=name, kind="normal")


def build_toposet_dict(patches, cos_tol=0.9):
    """`patches`: list of dicts from box_patch()/normal_patch(). Returns the
    topoSetDict file contents (a faceSet named f_<name> per patch).
    """
    actions = []
    for p in patches:
        set_name = f"f_{p['name']}"
        if p["kind"] == "normal":
            actions.append(
                f"    {{ name {set_name}; type faceSet; action new; "
                f"source normalToFace; normal (0 0 1); cos {cos_tol}; }}"
            )
            actions.append(
                f"    {{ name {set_name}; type faceSet; action add; "
                f"source normalToFace; normal (0 0 -1); cos {cos_tol}; }}"
            )
        elif p["kind"] == "box":
            xmin, ymin, zmin, xmax, ymax, zmax = p["box"]
            actions.append(
                f"    {{ name {set_name}; type faceSet; action new; "
                f"source patchToFace; patch allBoundary; }}"
            )
            actions.append(
                f"    {{ name {set_name}; type faceSet; action subset; "
                f"source boxToFace; box ({xmin} {ymin} {zmin}) ({xmax} {ymax} {zmax}); }}"
            )
            if p.get("exclude_normal"):
                actions.append(
                    f"    {{ name {set_name}; type faceSet; action delete; "
                    f"source normalToFace; normal (0 0 1); cos {cos_tol}; }}"
                )
                actions.append(
                    f"    {{ name {set_name}; type faceSet; action delete; "
                    f"source normalToFace; normal (0 0 -1); cos {cos_tol}; }}"
                )
        else:
            raise ValueError(f"unknown selector kind: {p['kind']}")
        actions.append("")

    actions_text = "\n".join(actions).rstrip()
    return f"""FoamFile {{ version 2.0; format ascii; class dictionary; object topoSetDict; }}

actions
(
{actions_text}
);
"""


def build_create_patch_dict(patches):
    """`patches`: list of dicts from box_patch()/normal_patch(), plus a
    `patch_type` key ("patch", "wall", or "empty") for each.
    """
    entries = []
    for p in patches:
        entries.append(
            f"    {{ name {p['name']}; patchInfo {{ type {p['patch_type']}; }} "
            f"constructFrom set; set f_{p['name']}; }}"
        )
    entries_text = "\n".join(entries)
    return f"""FoamFile {{ version 2.0; format ascii; class dictionary; object createPatchDict; }}
pointSync false;
patches
(
{entries_text}
);
"""
