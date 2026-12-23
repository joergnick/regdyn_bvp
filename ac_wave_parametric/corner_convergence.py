import fcntl
import hashlib
import json
import os
import subprocess
import sys
import traceback

from corner_network import DEFAULTS, run_and_store
from experiment import CACHE, HERE, memory_guard

# Convergence study for the pulse that runs into a 270 degree corner, L2(Gamma) and H1(Gamma): error over the time step
# and over eps, with 3363 parameters. The fast runs come first; after every run the solution is drawn (plots/corner_runs)
# and the convergence plot is updated. Finished runs are skipped and an interrupted run is continued, so the study can be
# restarted at any time. Studies: "usual", the solver of the paper (Jacobian frozen at theta_n), and "full", full
# Gauss-Newton (Jacobian renewed after every accepted update, up to 40 iterations and 40 rejected updates per step),
# only for the smallest eps, 1e-5 and 1e-4; stopped after three runs, too expensive), and "gn5", the same with at most 5
# iterations and, as usual, 20 rejected updates per step. Several processes may work on a study at once: a run is claimed by a file with the process id.
# usage: python corner_convergence.py [usual|full|gn5] [list]

RESULTS = os.path.join(HERE, "results", "corner_convergence.jsonl")
FULL_RESULTS = os.path.join(HERE, "results", "corner_convergence_full.jsonl")
GN5_RESULTS = os.path.join(HERE, "results", "corner_convergence_gn5.jsonl")
EARLIER = os.path.join(HERE, "results", "corner_graded.jsonl")
BIG = dict(omega=270, width=32, graded=True, n_interior=7000, n_boundary=3500)
FULL = dict(refresh=40, gauss_steps=40, max_rejections=40)
GN5 = dict(refresh=5, gauss_steps=5, max_rejections=20)
GN10 = dict(refresh=10, gauss_steps=10, max_refresh=10, max_rejections=20)  # on the GPU, gpu/corner_gn10.py


def jobs(study="usual"):
    # the steps with H1 take about three times as long
    if study == "usual":
        out = [dict(BIG, alpha=a, N=N) for N in (30, 60, 120, 480) for a in (0, 1)]
        out += [dict(BIG, alpha=a, N=N, eps=e) for e in (1e-3, 1e-2) for N in (30, 60, 120, 240) for a in (0, 1)]
    else:
        # eps = 1e-3 and 1e-2 are left out for now (three of these runs, L2(Gamma) with N = 30 and 60, are in the results)
        solver = FULL if study == "full" else GN5
        out = [dict(BIG, alpha=a, N=N, eps=e, **solver) for e in (1e-5, 1e-4) for N in (30, 60, 120, 240, 480) for a in (0, 1)]
    return sorted(out, key=lambda c: c["N"] * (3 if c["alpha"] else 1))


def complete(config, files):
    full = lambda c: {**DEFAULTS, **c}
    return any(full(json.loads(line)["config"]) == full(config) for f in files if os.path.exists(f) for line in open(f))


def plot(*args):
    # in a process of its own: an error in a figure does not stop the study, and plots.py can be changed meanwhile;
    # one process at a time
    with open(os.path.join(CACHE, "plot.lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        subprocess.run([sys.executable, os.path.join(HERE, "plots.py"), *args], cwd=HERE)


if __name__ == "__main__":
    from corner_plateau import take
    study = sys.argv[1] if sys.argv[1:2] in (["usual"], ["full"], ["gn5"]) else "usual"
    results = {"usual": RESULTS, "full": FULL_RESULTS, "gn5": GN5_RESULTS}[study]
    files = (RESULTS, EARLIER) if study == "usual" else (results,)
    figure = (["corner_convergence", RESULTS, "corner_convergence", EARLIER] if study == "usual" else
              ["corner_convergence", results, f"corner_convergence_{study}", RESULTS, EARLIER, f"main={study}"])
    todo = [c for c in jobs(study) if not complete(c, files)]
    print(f"{len(todo)} of {len(jobs(study))} runs to do", flush=True)
    if "list" in sys.argv[1:]:
        print("\n".join(json.dumps(c) for c in todo))
        sys.exit()
    memory_guard()
    for k, config in enumerate(todo):
        claim = os.path.join(CACHE, "claim_convergence_" + hashlib.md5(json.dumps(config, sort_keys=True).encode()).hexdigest()[:10])
        if complete(config, files) or not take(claim):
            continue
        print(f"[{k + 1}/{len(todo)}] {json.dumps(config)}", flush=True)
        try:
            run_and_store(config, results)
        except Exception:
            traceback.print_exc()
            continue
        finally:
            os.remove(claim)
        plot("corner_runs", results)
        plot(*figure)
    print("study finished", flush=True)
