import os
import pickle
import sys

# Boundary error of the slit runs: ||u||_L2(Gamma) and ||d_tan u||_L2(Gamma) at the frames (t = 0, 0.05, ..., 0.4),
# on the Gamma point rules of the scheme (wall faces |y| <= 6 and the wall ends), for BN_ALPHA = 0 (this folder)
# and alpha = 1 (the QR runs of qr_integrator, frames in the cache).
# usage: python slit_boundary.py [eps N ...]   (default: all runs of this folder)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import json  # noqa: E402

import numpy as np  # noqa: E402

import run_slit as R  # noqa: E402

Q, G, M, jnp = R.Q, R.G, R.M, R.Q.jnp
CACHE = os.path.expanduser("~/.cache/regdyn_bvp")
QR_SETUP = "grid92_rect_exterior_tot1_GN2_rec1_svd_qr_p10_cg4_ck8_tail12"


def frames_of(alpha, eps, N):
    setup = QR_SETUP if alpha == 1 else f"{QR_SETUP}_fast_galpha{alpha:g}"
    f = os.path.join(CACHE, f"slit_gauss_grid_frames_{setup}_rho{M.RHO}_T0.4_N{N}_eps{eps}.pickle")
    return pickle.load(open(f, "rb")) if os.path.exists(f) else None


def boundary_norms(frame):
    if not np.all(np.isfinite(frame)):
        return float("nan"), float("nan")
    w, active = np.asarray(frame[:M.N_PARAMS]), np.asarray(frame[M.N_PARAMS:])
    g = jnp.array(Q.GAMMA)
    F = (Q._fields_all(jnp.array(w).reshape(M.K_MAX, M.P_PACKET), jnp.array(M.RHOS), g[0], g[1])
         * jnp.array(active)[None, :, None]).sum(1)
    u, ut = F[:, 0], g[2] * F[:, 2] + g[3] * F[:, 3]
    return (float(jnp.sqrt(jnp.sum(g[4] * jnp.abs(u) ** 2))), float(jnp.sqrt(jnp.sum(g[4] * jnp.abs(ut) ** 2))))


if __name__ == "__main__":
    args = sys.argv[1:]
    if args:
        runs = [(float(args[i]), int(args[i + 1])) for i in range(0, len(args), 2)]
    else:
        f = os.path.join(HERE, "results", "results_slit_galpha0_rho0.05_T0.4.jsonl")
        runs = sorted({(r["eps"], r["N"]) for r in map(json.loads, open(f))}, key=lambda v: (-v[0], v[1]))
    out = {}
    for eps, N in runs:
        print(f"eps {eps:g}, N {N}: t = 0.1, 0.2, 0.3, 0.4")
        for alpha in (0, 1):
            fr = frames_of(alpha, eps, N)
            if fr is None:
                continue
            v = [boundary_norms(fr[i]) for i in range(len(fr))]
            out[f"{alpha}_{eps}_{N}"] = v
            print(f"  alpha {alpha}: ||u||_Gamma " + " ".join(f"{v[i][0]:8.2e}" for i in (2, 4, 6, 8))
                  + " | ||d_tan u||_Gamma " + " ".join(f"{v[i][1]:8.2e}" for i in (2, 4, 6, 8)), flush=True)
    json.dump(out, open(os.path.join(HERE, "results", "slit_boundary.json"), "w"))


def variants(eps=2.0 ** -10, N=80):
    # all trace-norm variants of one (eps, N): error and boundary norms at T -> results/slit_variants.json
    import glob
    import re
    out = {}
    base = f"{QR_SETUP}_rho{M.RHO}_T0.4_N{N}_eps{eps}.pickle"
    files = {"galpha1": os.path.join(CACHE, f"slit_gauss_grid_frames_{base}")}
    for f in glob.glob(os.path.join(CACHE, f"slit_gauss_grid_frames_{QR_SETUP}_fast_galpha*_rho{M.RHO}_T0.4_N{N}_eps{eps}"
                                           ".pickle")):
        files[re.search(r"_fast_(galpha[^_]*(?:_g[a-z]+[0-9.e-]+)*)_rho", f).group(1)] = f
    for tag, f in sorted(files.items()):
        fr = pickle.load(open(f, "rb"))
        out[tag] = boundary_norms(fr[-1])
        print(f"  {tag:<22s} ||u||_Gamma {out[tag][0]:.3e}  ||d_tan u||_Gamma {out[tag][1]:.3e}", flush=True)
    json.dump(out, open(os.path.join(HERE, "results", f"slit_variants_eps{eps:g}_N{N}.json"), "w"))
    return out
