import os
import sys
import time

# One run of the slit grid study (schroedinger_2d_slit_gauss_grid.run: 92 packets, linear, rho 0.05, GN 2, T = 0.4,
# same initial fit, freezing and error evaluation) with the QR step of qr_scheme instead of the closed-form normal
# equations. Results: qr_integrator/results/results_<QR_TAG>.jsonl, frames in ~/.cache/regdyn_bvp (setup name with
# the QR tag), solution and parameter plots in qr_integrator/results.
# Differences to G.run besides the step: the mass outside the FD box (part of the error) by the tree quadrature
# (the closed form cancels for narrow packets: negative masses -> false NaN errors), and a run stops after
# GRID_MAX_STALL = 3 steps without a finite update (quadrature beyond QR_MAX_NODES: blowing up).
# usage: python run_qr.py eps N
import numpy as np  # noqa: E402

os.environ.setdefault("GRID_MAX_STALL", "3")
import qr_scheme as Q  # noqa: E402

G, M = Q.G, Q.M
HERE = os.path.dirname(os.path.abspath(__file__))
G.FOLDER = os.path.join(HERE, "results")
os.makedirs(G.FOLDER, exist_ok=True)
G.SETUP = G.SETUP.replace(M.QUAD_TAG, "") + Q.QR_TAG
G.RESULTS = os.path.join(G.FOLDER, f"results{Q.QR_TAG}_rho{G.RHO_GRID:g}_T{G.T_RUN:g}.jsonl")
_make_step = Q.make_step


def make_step(with_rejected=True, **kw):
    # Q.make_step with a line per 10 steps: quadrature nodes and time per step
    step, _ = _make_step(with_rejected, **kw)
    state = {"n": 0, "t": time.time()}

    def logged(*args):
        out = step(*args)
        state["n"] += 1
        if state["n"] % 10 == 0:
            print(f"  [qr] step {state['n']}: {step.info['nodes']} nodes, {step.info['cells']} cells, "
                  f"{(time.time() - state['t']) / 10:.1f} s per step", flush=True)
            state["t"] = time.time()
        return out

    return logged, None


M.make_step = make_step


def outside_masses(frames):
    # ||u||^2 outside the FD box by the tree quadrature (nan for non-finite frames or a tree beyond the node cap)
    import outside_mass_check as O
    out = []
    for fr in frames:
        try:
            out.append(float(O.masses(fr)[1]) if np.all(np.isfinite(fr)) else float("nan"))
        except (Q.QuadratureOverflow, ValueError):
            out.append(float("nan"))
    return out


G.outside_masses = outside_masses

if __name__ == "__main__":
    print(f"QR step: {Q.QR_TAG}, results {G.RESULTS}", flush=True)
    G.run(float(sys.argv[1]), int(sys.argv[2]))
