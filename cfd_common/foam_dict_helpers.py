"""Small helpers shared by every project's case_templates.py for writing
OpenFOAM ASCII dictionary files.
"""
import os


def write_dict(path, content):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(content.strip() + "\n")


def foam_header(cls, obj):
    return (
        "FoamFile\n{\n    version 2.0;\n    format ascii;\n"
        f"    class {cls};\n    object {obj};\n}}\n"
    )
