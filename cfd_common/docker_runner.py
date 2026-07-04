"""Run OpenFOAM commands in the opencfd/openfoam-default Docker image.

IMPORTANT: gmshToFoam (and possibly other utilities) crash with a nullptr
dereference when operating directly on a macOS Docker Desktop bind-mounted
volume (confirmed by isolated testing -- reproducible even on a trivial box
mesh, and the exact same file converts fine from the container's own local
filesystem). The workaround used throughout this project: copy the case into
the container's local disk (/work), run all commands there, then copy results
back to the host-mounted directory.
"""
import subprocess

IMAGE = "opencfd/openfoam-default:latest"


def run_in_container(case_dir, script, image=IMAGE, timeout=None):
    """Run a shell script against a case directory via the container-local-disk
    workaround. `case_dir` is a host path; inside the container it is copied to
    /work, `script` runs with cwd=/work, then /work is copied back to /data
    (bind-mounted from case_dir).
    """
    # set -e only around the copy-in/copy-out steps -- the user script runs with
    # set +e so a failing solver still leaves its logs to be copied back out,
    # instead of aborting the whole container before results reach the host.
    full_script = (
        "set -e\n"
        "mkdir -p /work\n"
        "cp -r /data/. /work/\n"
        "cd /work\n"
        "set +e\n"
        f"{script}\n"
        "set -e\n"
        "cp -r /work/. /data/\n"
    )
    cmd = [
        "docker", "run", "--rm",
        "-v", f"{case_dir}:/data",
        image, "bash", "-lc", full_script,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return result


def print_result(result, tail=60):
    out = result.stdout.strip().split("\n")
    if len(out) > tail:
        print(f"... ({len(out) - tail} lines omitted) ...")
        out = out[-tail:]
    print("\n".join(out))
    if result.returncode != 0:
        print("--- STDERR ---")
        print(result.stderr[-3000:])
        print(f"--- returncode: {result.returncode} ---")
