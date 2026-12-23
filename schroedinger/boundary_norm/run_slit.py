import os
import sys

# Slit grid study (92 packets x linear polynomials, rho 0.05, GN 2, T = 0.4, the "diff" boundary term
# ||(u - u_n)/tau||_Gamma^2) with the fast step of ../fast, but the trace norm on Gamma weighted as
#     ||v||_L2(Gamma)^2 + BN_ALPHA ||d_tan v||_L2(Gamma)^2        (paper / qr_integrator / fast: BN_ALPHA = 1)
# BN_ALPHA = 0: L2 trace only. Nothing in ../fast or ../qr_integrator is changed: their gamma_rows is wrapped here,
# in this process only. Results: boundary_norm/results/results_slit_galpha<a>.jsonl, frames in ~/.cache/regdyn_bvp
# (setup name with _galpha<a>, so the frames of the other studies are not overwritten).
# usage: BN_ALPHA=0 python run_slit.py eps N
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "fast"))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "qr_integrator"))
import run_fast  # noqa: E402  (fast step, run_qr's outside masses, folders set below)

F, Q, G, M = run_fast.F, run_fast.Q, run_fast.G, run_fast.M
ALPHA = float(os.environ.get("BN_ALPHA", 1.0))
# BN_BETA: weight of the L2 part, ||v||^2 = BN_BETA ||v||_L2^2 + BN_ALPHA ||d_tan v||_L2^2 (default 1)
BETA = float(os.environ.get("BN_BETA", 1.0))
_gamma_rows = Q.gamma_rows


def gamma_rows(w, w0, active, tau, alpha=1.0, lam=1.0):
    if BETA == 1.0:
        return _gamma_rows(w, w0, active, tau, alpha=ALPHA, lam=lam)
    # value rows (tangential rows 0) scaled by sqrt(BETA), plus the tangential rows alone (value rows 0)
    B0, r0 = _gamma_rows(w, w0, active, tau, alpha=0.0, lam=lam)
    Bt, rt = _gamma_rows(w, w0, active, tau, alpha=ALPHA, lam=lam)
    s = BETA ** 0.5
    return Q.jnp.concatenate([s * B0, Bt - B0]), Q.jnp.concatenate([s * r0, rt - r0])


# BN_ALPHA_ENDS: H1 weight on the wall ends (the segments y = +-A between the faces, 80 of the 880 Gamma nodes,
# meeting the faces at the corners) instead of BN_ALPHA; the faces keep BN_ALPHA (default: BN_ALPHA everywhere)
ALPHA_ENDS = float(os.environ.get("BN_ALPHA_ENDS", ALPHA))
_N_FACES = 2 * len(M.FACE_ETA)
_ALPHA_NODES = Q.np.concatenate([Q.np.full(_N_FACES, ALPHA), Q.np.full(Q.GAMMA.shape[1] - _N_FACES, ALPHA_ENDS)])


@Q.jax.jit
def _gamma_rows_nodes(w, w0, active, tau, lam=1.0):
    # Q.gamma_rows with the H1 weight per Gamma node (_ALPHA_NODES), BETA on the values
    jnp = Q.jnp
    Wk, W0 = w.reshape(M.K_MAX, M.P_PACKET), w0.reshape(M.K_MAX, M.P_PACKET)
    rhos = jnp.array(M.RHOS)
    g = jnp.array(Q.GAMMA)
    act = active[None, :]
    F = (Q._fields_all(Wk, rhos, g[0], g[1]) * act[..., None]).sum(1)
    F0 = (Q._fields_all(W0, rhos, g[0], g[1]) * act[..., None]).sum(1)
    dF = Q._jac(Wk, rhos, g[0], g[1]) * act[..., None, None]
    m = g.shape[1]
    Jv = dF[:, :, 0].reshape(m, -1)[:, Q.FREE_IDX] / tau
    Jt = (g[2][:, None, None] * dF[:, :, 2] + g[3][:, None, None] * dF[:, :, 3]).reshape(m, -1)[:, Q.FREE_IDX] / tau
    rv = (F[:, 0] - lam * F0[:, 0]) / tau
    rt = (g[2] * (F[:, 2] - lam * F0[:, 2]) + g[3] * (F[:, 3] - lam * F0[:, 3])) / tau
    s, st = jnp.sqrt(BETA * g[4]), jnp.sqrt(jnp.array(_ALPHA_NODES) * g[4])
    return Q._rows_real(jnp.concatenate([Jv * s[:, None], Jt * st[:, None]]), jnp.concatenate([rv * s, rt * st]))


if ALPHA_ENDS != ALPHA:
    def gamma_rows(w, w0, active, tau, alpha=1.0, lam=1.0):  # noqa: F811
        return _gamma_rows_nodes(w, w0, active, tau, lam)

Q.gamma_rows = gamma_rows  # looked up at call time by fast_scheme.normal_equations
TAG = (f"_galpha{ALPHA:g}" + ("" if BETA == 1.0 else f"_gbeta{BETA:g}")
       + ("" if ALPHA_ENDS == ALPHA else f"_gends{ALPHA_ENDS:g}"))
G.FOLDER = os.path.join(HERE, "results")
G.SETUP = G.SETUP + TAG
G.RESULTS = os.path.join(G.FOLDER, f"results_slit{TAG}_rho{G.RHO_GRID:g}_T{G.T_RUN:g}.jsonl")

if __name__ == "__main__":
    assert Q.QR_GAMMA == "diff"
    print(f"slit, fast step, Gamma: {BETA:g} L2 + {ALPHA:g} H1 seminorm (wall ends: {ALPHA_ENDS:g}); "
          f"results {G.RESULTS}", flush=True)
    G.run(float(sys.argv[1]), int(sys.argv[2]))
