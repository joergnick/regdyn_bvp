import hashlib
import json
import os
import sys

from corner_network import run_and_store
from experiment import CACHE, HERE, done, memory_guard

# What limits the error with H1(Gamma) at the corner (3363 parameters, eps = 1e-4)? Almost all of it is created while
# the pulse hits the corner, so the runs stop at t = 0.6, with the time step of N = 480 (tau = 0.0025): the baseline is
# then the beginning of that run of corner_convergence.py, step by step. Each variant changes one thing.
# Several processes may run at once (each uses only one or two cores): a variant is claimed by a file with the process id.
# usage: python corner_plateau.py name ...   (all variants if none is given); figure: plots.py corner_plateau

RESULTS = os.path.join(HERE, "results", "corner_plateau.jsonl")
BASE = dict(omega=270, width=32, graded=True, n_interior=7000, n_boundary=3500, alpha=1, T=0.6, N=240, frames=3)
VARIANTS = {
    "baseline": {},
    "other nodes": dict(node_seed=1),  # how much do the results vary with the random nodes?
    "eps = 1e-5": dict(eps=1e-5),  # regularization
    "eps = 1e-6": dict(eps=1e-6),  # diverges at t = 0.29
    "full Gauss-Newton": dict(refresh=40, gauss_steps=40, max_rejections=40),  # Jacobian after every update
    "twice the nodes": dict(n_interior=14000, n_boundary=7000),  # quadrature
    "width 40": dict(width=40, n_interior=10750, n_boundary=5375),  # 5163 parameters, as many nodes per parameter
    "eps = 1e-5, full Gauss-Newton": dict(eps=1e-5, refresh=40, gauss_steps=40, max_rejections=40),
}

def take(claim):
    # True if this process may run the variant: nobody claimed it, or the process that did has ended
    try:
        fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            os.kill(int(open(claim).read()), 0)
            return False
        except (ProcessLookupError, ValueError):
            os.remove(claim)
            return take(claim)
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    return True


if __name__ == "__main__":
    memory_guard()
    for name in sys.argv[1:] or VARIANTS:
        config = {**BASE, **VARIANTS[name]}
        claim = os.path.join(CACHE, "claim_plateau_" + hashlib.md5(json.dumps(config, sort_keys=True).encode()).hexdigest()[:10])
        if done(RESULTS, config) or not take(claim):
            continue
        print(name, flush=True)
        run_and_store(config, RESULTS)
        os.remove(claim)
