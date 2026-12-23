import os
import pickle
import sys

import jax
from jax import jit, vmap, numpy as jnp
import numpy as np

import problem
import gauss_packets as g

# packets that are not really used in a run (python prune.py EPS N [THRESHOLD]; setup from the environment, with
# problem.INIT): the L2(R^2) norm of every packet (closed form) at every frame; packets whose norm stays below THRESHOLD
# (default 1e-3, ||u_0|| = 1) over the whole run are removed from the initial fit -> the fit CACHE/<INIT>_pruned.pickle
# (the kept packets of its last iterate); prints the norms
eps, N = float(sys.argv[1]), int(sys.argv[2])
threshold = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-3
assert problem.INIT, "prune.py needs MINI_INIT"
run = pickle.load(open(os.path.join(problem.run_folder(g.DEG), f"N{N}_eps{eps:g}.pickle"), "rb"))
frames = [f for f in run["frames"] if np.all(np.isfinite(f))]


@jit
def packet_norms(w):
    U, _, qx, qy = vmap(g.values)(w.reshape(g.K_MAX, g.P_PACKET), g.RHOS)
    Hx = g.hankel_r2(*g.pair_form(qx, qx))  # (K, K, D, D); the diagonal pairs are the norms
    Hy = g.hankel_r2(*g.pair_form(qy, qy))
    F = U[:, None]
    return jnp.sqrt(jnp.maximum(jnp.diag(g.re_separable(F, F, Hx, Hy)[:, 0, :, 0]), 0))


norms = np.array([np.asarray(packet_norms(jnp.array(np.asarray(f)[:g.N_PARAMS]))) for f in frames])  # (frames, K)
peak = norms.max(axis=0)
keep = peak >= threshold
print(f"{len(frames)} frames (t0 = {problem.T0:g}); packet norms max over time: "
      f"{np.sort(peak)[::-1][:5].round(3)} ... {np.sort(peak)[:5]}; {keep.sum()} of {g.K_MAX} >= {threshold:g}")
init = pickle.load(open(os.path.join(problem.CACHE, problem.INIT + ".pickle"), "rb"))
W = np.asarray(init["iterates"][-1]).reshape(g.K_MAX, g.P_PACKET)[keep]
name = problem.INIT + "_pruned"
with open(os.path.join(problem.CACHE, name + ".pickle"), "wb") as f:
    pickle.dump({"iterates": [W.ravel()], "errors": init["errors"][-1:], "kept": np.flatnonzero(keep),
                 "peak_norms": peak, "from_run": f"N{N}_eps{eps:g}", "threshold": threshold}, f)
print(name)
