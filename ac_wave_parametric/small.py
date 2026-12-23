import json
import os
import sys
import traceback

from corner_network import run_and_store

from experiment import done, memory_guard

# Networks with fewer than 1000 parameters without pretraining, the test case of corner_convergence_gn5 (H1(Gamma), tau = 0.005)
FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "small.jsonl")


def config(width, depth, features=12, kind="fourier", activation="tanh", eps=1e-4, alpha=1, N=240, n=1000, **options):
    c = dict(kind=kind, width=width, depth=depth, activation=activation, eps=eps, alpha=alpha, N=N, graded=True, n_interior=4 * n, n_boundary=2 * n,
             refresh=5, max_refresh=5, gauss_steps=5, **options)
    return {**c, "features": features, "period": 3.0} if kind == "fourier" else c


JOBS = [config(16, 3), config(20, 2), config(14, 4), config(16, 4, kind="mlp", activation="sin"), config(24, 2, features=4), config(12, 3)]

if __name__ == "__main__":
    memory_guard()
    for c in JOBS[int(sys.argv[1])::int(sys.argv[2])]:
        try:
            if not done(FILE, c):
                run_and_store(c, FILE)
        except Exception:
            traceback.print_exc()
