import json
import os
import pickle
import sys
import time

import numpy as np

# Slit with square wall ends (walls |x| <= 0.5, |y| >= 1) and a FIXED grid of Gaussian wave packets times linear
# polynomials (total degree 1) focused on the slit: no adaptivity (no adding / removing / merging, no step-size
# control). Scheme and closed-form integrals of schroedinger_2d_smooth_slit_gauss_adaptive (theta 1/2, damping 1,
# L2 + H1 seminorm of (u - u_n)/tau on Gamma, 3/2 and 1/2 eps^2/tau^2 regularization), GN 10 iterations with the
# Jacobian recomputed every iteration (GRID_GN iterations, default 10); volume integrals over R^2 minus the walls (GRID_VOLUME=exterior, default) or
# over R^2 (GRID_VOLUME=r2).
# Layout (wave number k = K_MOMENTUM = 4 of the pulse):
# - 9 packets (width alpha = 1) on a 3 x 3 grid of spacing 1 around the start of the pulse (-5, 0), momentum +k:
#   these represent u_0 (Levenberg-Marquardt fit of all their parameters to u_0 in L2(R^2), started at the grid)
# - in front of the walls, x = -3, -2.5, ..., -1, |y| <= 2.5 (spacing 0.5), and at the entrance x = -0.5, |y| < 1:
#   two packets per point, momenta +k (incoming) and -k (reflected)
# - in the opening x = 0, 0.5 (|y| < 1) and behind the walls x = 1, ..., 2.5, |y| <= 2.5: momentum +k
# - all grid packets near the slit: width alpha = 2, polynomial 0 (u_0 unchanged; excited through the coefficients)
# - all packets: Re alpha = a^2 + GRID_RHO >= GRID_RHO (default 0.5; the free pulse needs Re alpha < 0.5 after
#   t = 0.217: GRID_RHO = 0.1 allows it up to t ~ 0.54)
# usage: python schroedinger_2d_slit_gauss_grid.py run eps N | time eps N (seconds per step from a few steps)
#        | from t0 eps N [start_run_N] (start at t0 from the FD reference, fitted by LM)

K_PULSE, X_PULSE = 4.0, -5.0
CHECKER = int(os.environ.get("GRID_CHECKER", 0))  # 1: checkerboard thinning of the grid packets (175 -> 92)
ALPHA_FINE, ALPHA_COARSE = float(os.environ.get("GRID_ALPHA", 2.0)), 1.0  # widths of the grid / u_0 packets
DEG = int(os.environ.get("GRID_DEG", 1))  # total degree of the polynomials
# GRID_FAN = 1: in front of the walls also momenta reflected at +-30 degrees, behind the walls also +-30 degrees
FAN = int(os.environ.get("GRID_FAN", 0))
A_GRID = float(os.environ.get("GRID_A", 1.0))  # half width of the opening (walls |x| <= 0.5, |y| >= A_GRID)
FAMILY = os.environ.get("GRID_FAMILY", "")
POLY_NAME = {1: "linear", 2: "quadratic", 3: "cubic"}.get(DEG, f"degree-{DEG}")
RHO_GRID = float(os.environ.get("GRID_RHO", 0.5))  # all packets: Re alpha = a^2 + RHO_GRID >= RHO_GRID  # non-empty: results to results_<FAMILY>.jsonl


def layout():
    # (x, y, kx, alpha) of all packets; the first 9 fit u_0
    pts = [(x, y, K_PULSE, ALPHA_COARSE) for x in (-6.0, -5.0, -4.0) for y in (-1.0, 0.0, 1.0)]
    ys = np.arange(-2.5, 2.51, 0.5)
    for x in (-3.0, -2.5, -2.0, -1.5, -1.0):
        pts += [(x, y, s * K_PULSE, ALPHA_FINE) for y in ys for s in (1, -1)]
    pts += [(-0.5, y, s * K_PULSE, ALPHA_FINE) for y in (-0.5, 0.0, 0.5) for s in (1, -1)]
    pts += [(x, y, K_PULSE, ALPHA_FINE) for x in (0.0, 0.5) for y in (-0.5, 0.0, 0.5)]
    pts += [(x, y, K_PULSE, ALPHA_FINE) for x in (1.0, 1.5, 2.0, 2.5) for y in ys]
    if A_GRID != 1.0:  # no packets inside the walls |x| <= 0.5, |y| >= A_GRID; the opening rows extended
        pts = [p for p in pts if not (abs(p[0]) <= 0.5 + 1e-9 and abs(p[1]) >= A_GRID - 1e-9)]
        extra = [y for y in ys if 0.5 < abs(y) < A_GRID - 1e-9]
        pts += [(-0.5, y, s * K_PULSE, ALPHA_FINE) for y in extra for s in (1, -1)]
        pts += [(x, y, K_PULSE, ALPHA_FINE) for x in (0.0, 0.5) for y in extra]
    if FAN:  # +-30 degree momenta: reflected in front (x <= -1), transmitted / diffracted behind (x >= 1)
        c, sn = K_PULSE * np.cos(np.pi / 6), K_PULSE * np.sin(np.pi / 6)
        for x in (-2.0, -1.0):
            pts += [(x, y, -c, ALPHA_FINE, sy * sn) for y in np.arange(-2.0, 2.01, 1.0) for sy in (1, -1)]
        for x in (1.0, 2.0):
            pts += [(x, y, c, ALPHA_FINE, sy * sn) for y in np.arange(-2.0, 2.01, 1.0) for sy in (1, -1)]
    if CHECKER:  # every other point of the 0.5 lattice (rotated grid, spacing 0.5 sqrt 2): about half the packets
        pts = pts[:9] + [p for p in pts[9:] if (round(p[0] / 0.5) + round(p[1] / 0.5)) % 2 == 0]
    return pts


LAYOUT = layout()
N_FIT = 9
VOLUME = os.environ.get("GRID_VOLUME", "exterior")
GN = int(os.environ.get("GRID_GN", 10))  # Gauss-Newton iterations per step (Jacobian recomputed in every one)
SOLVER = os.environ.get("GRID_SOLVER", "chol")  # "svd": pseudo-inverse by the SVD (ADAPT_SVD_RCOND, default 1e-12)
# a Gauss-Newton update with non-finite parameters is discarded and the run goes on; it stops only after MAX_STALL
# consecutive steps in which all updates were discarded
MAX_STALL = int(os.environ.get("GRID_MAX_STALL", 40))
T_RUN = float(os.environ.get("GRID_T", 0.5))  # end time (a multiple of 0.05: frames every 0.05, compared with the
# frames of the FD reference up to T = 0.5)
# the ansatz, scheme and integrals of the adaptive module, configured before its import
os.environ.update(ADAPT_SHAPE="rect", ADAPT_VOLUME=VOLUME, ADAPT_GROUPS=f"{len(LAYOUT)}:{RHO_GRID:g}:total:{DEG}", ADAPT_RHO=str(RHO_GRID), ADAPT_GN=str(GN), ADAPT_SOLVER=SOLVER, ADAPT_GUARD="1",
                  ADAPT_RECOMPUTE="1", ADAPT_FIT_REG=os.environ.get("ADAPT_FIT_REG", "1e-6"))
import schroedinger_2d_smooth_slit as slit  # noqa: E402

slit.A, slit.YC = A_GRID, A_GRID + slit.R  # the opening, before the scheme modules read the geometry
import schroedinger_2d_smooth_slit_gauss_adaptive as M  # noqa: E402
from schroedinger_1d import FOLDER_2D  # noqa: E402

jnp = M.jnp
FOLDER = os.path.join(FOLDER_2D, "grid")
RESULTS = os.path.join(FOLDER, ("results_slit_gauss_grid" + ("" if T_RUN == 0.5 else f"_T{T_RUN:g}")
                                + ("" if RHO_GRID == 0.5 else f"_rho{RHO_GRID:g}") + M.QUAD_TAG + ".jsonl"))
SETUP = (f"grid{len(LAYOUT)}_rect_{VOLUME}_tot{DEG}_GN{GN}_rec1" + ("" if SOLVER == "chol" else f"_{SOLVER}")
         + ("" if ALPHA_FINE == 2.0 else f"_al{ALPHA_FINE:g}") + ("_fan" if FAN else "")
         + ("" if A_GRID == 1.0 else f"_A{A_GRID:g}") + M.QUAD_TAG)
if FAMILY:
    RESULTS = os.path.join(FOLDER, f"results_{FAMILY}.jsonl")


def initial_value():
    # all packets at their grid points; the first N_FIT fitted to u_0 (all their parameters, from the start: width
    # ALPHA_COARSE, momentum +k, polynomial 0.1), the others fixed with polynomial 0
    W = np.tile(M.INACTIVE, (M.K_MAX, 1))
    for j, (x, y, kx, alpha, *ky) in enumerate(LAYOUT):
        c = np.eye(M.NB)[0] * (0.1 if j < N_FIT else 0.0)
        W[j] = M.pack_packet([np.sqrt(alpha - M.RHOS[j])] * 2, [x - M.CX, y], [0.0, 0.0], [1j * kx, 1j * (ky[0] if ky else 0.0)],
                               0.0, c)
    alpha0 = 1 / (2 * M.SIGMA ** 2)
    log_amp = np.log(1 / (np.sqrt(np.pi) * M.SIGMA)) + 1j * M.K_MOMENTUM * M.PULSE_X
    target = jnp.array(M.pack_packet(np.full(2, np.sqrt(alpha0)), [M.PULSE_X - M.CX, 0.0], [0.0, 0.0],
                                     [1j * M.K_MOMENTUM, 0.0], log_amp, np.eye(M.NB)[0]))
    free = np.zeros((M.K_MAX, M.P_PACKET), bool)
    free[:N_FIT] = True
    w, err = M._fit_all(jnp.array(W.ravel()), target, 0.0, jnp.array((free & M.FREE).ravel(), float), iterations=400)
    print(f"u_0 fitted by {N_FIT} packets (Levenberg-Marquardt, 400 iterations): L2 error {float(err):.2e}", flush=True)
    return np.asarray(w), np.ones(M.K_MAX), float(err)


@M.jit
def _outside_mass(w, active, box):
    # ||u||^2 over (R^2 minus the walls) minus the box [x0, x1] x [y0, y1] of the error grid, closed form: the error
    # against the FD reference (zero outside its box) on the grid misses this part (e.g. packets thrown far away)
    from jax import vmap
    U, _, qx, qy = vmap(M.values)(w.reshape(M.K_MAX, M.P_PACKET), M.RHOS)
    U = (U * active[:, None, None])[:, None]
    px, py = M.pair_form(qx, qx), M.pair_form(qy, qy)
    ex, ey_lo, ey_hi, ey = box
    hx_r2, hy_r2 = M.hankel_r2(*px), M.hankel_r2(*py)
    hx_box, hy_box = M.hankel_interval(*px, ex), M.hankel_interval(*py, ey)
    hx_wall = M.hankel_interval(*px, M.EDGES_WALL)
    hy_wall_box = M.hankel_interval(*py, ey_lo) + M.hankel_interval(*py, ey_hi)  # |y| >= A inside the box
    M_ext = M.moments((qx, qy), (qx, qy), "exterior")
    r2 = M.re_separable(U, U, hx_r2, hy_r2).sum() - M.re_separable(U, U, M_ext["x_wall"], M_ext["y_wall"]).sum()
    in_box = M.re_separable(U, U, hx_box, hy_box).sum() - M.re_separable(U, U, hx_wall, hy_wall_box).sum()
    return r2 - in_box


FREEZE_TOL = float(os.environ.get("GRID_FREEZE_TOL", 1e-6))  # 0: never freeze


@M.jit
def _packet_box_norms(w, active, ex, ey):
    # ||u_j||_L2 of every packet over the box [ex[0], ex[-1]] x [ey[0], ey[-1]] (shifted x edges), closed form
    from jax import vmap
    U, _, qx, qy = vmap(M.values)(w.reshape(M.K_MAX, M.P_PACKET), M.RHOS)
    U = (U * active[:, None, None])[:, None]
    hx = M.hankel_interval(*M.pair_form(qx, qx), ex)
    hy = M.hankel_interval(*M.pair_form(qy, qy), ey)
    return jnp.sqrt(jnp.maximum(jnp.diagonal(M.re_separable(U, U, hx, hy)[:, 0, :, 0]), 0.0))


def error_box():
    # the box of the FD reference grid: (x0, x1, y0, y1) and its edges for the closed-form integrals
    gx, gy, _, _ = slit.fd_extrapolated(slit.T_END, 10)
    return (gx[0], gx[-1], gy[0], gy[-1]), jnp.array(M._edges(gx[0] - M.CX, gx[-1] - M.CX)), jnp.array(
        M._edges(gy[0], gy[-1]))


def freeze_outside(w, active, box):
    # packets with the center outside the box of the FD grid and ||u_j||_L2(box) < FREEZE_TOL: thrown away (active
    # 0: no contribution to u, parameters frozen); returns the new active mask and the indices thrown away
    (x0, x1, y0, y1), ex, ey = box
    W = w.reshape(M.K_MAX, M.P_PACKET)
    bx, by = W[:, 2] + M.CX, W[:, 3]
    outside = ~((bx >= x0) & (bx <= x1) & (by >= y0) & (by <= y1))
    if FREEZE_TOL <= 0 or not np.any(outside & (active > 0)):
        return active, []
    norms = np.asarray(_packet_box_norms(jnp.array(w), jnp.array(active), ex, ey))
    drop = np.nonzero(outside & (active > 0) & np.isfinite(norms) & (norms < FREEZE_TOL))[0]
    if len(drop):
        active = active.copy()
        active[drop] = 0.0
    return active, [int(j) for j in drop]


def outside_masses(frames):
    # _outside_mass at the frames (nan for non-finite frames) on the box of the FD reference grid
    gx, gy, _, _ = slit.fd_extrapolated(slit.T_END, 10)
    box = (jnp.array(M._edges(gx[0] - M.CX, gx[-1] - M.CX)), jnp.array(M._edges(gy[0], -M.A_OPEN)),
           jnp.array(M._edges(M.A_OPEN, gy[-1])), jnp.array(M._edges(gy[0], gy[-1])))
    out = []
    for fr in frames:
        if not np.all(np.isfinite(fr)):
            out.append(float("nan"))
            continue
        out.append(float(_outside_mass(jnp.array(fr[:M.N_PARAMS]), jnp.array(fr[M.N_PARAMS:]), box)))
    return out


def full_errors(box_errors, outside):
    # L2 error over R^2 minus the walls: the grid error in the box and ||u_n|| outside it (reference 0 there); an
    # outside mass < -1e-3 is cancellation of huge packet contributions (exploded parameters): nan
    return [float(np.sqrt(e ** 2 + max(o, 0.0))) if np.isfinite(o) and o >= -1e-3 else float("nan")
            for e, o in zip(box_errors, outside)]


def finite_solution(frame):
    # parameters finite and u finite on a coarse grid of the box (finite parameters can still overflow u)
    if not np.all(np.isfinite(frame)):
        return False
    X, Y = np.meshgrid(np.linspace(-9, 6, 61), np.linspace(-6, 6, 49), indexing="ij")
    return bool(np.all(np.isfinite(np.asarray(M.evaluate(frame, np.stack([X.ravel(), Y.ravel()]))))))


def tag(eps, N):
    return f"{SETUP}_rho{M.RHO}_T{T_RUN}_N{N}_eps{eps}"


def frames_file(eps, N):
    return os.path.join(slit.CACHE, f"slit_gauss_grid_frames_{tag(eps, N)}.pickle")


def partial_file(eps, N):
    # errors of a run in progress (frames so far), read by convergence_slit_grid.plot_results; removed when done
    return os.path.join(FOLDER, "partial", f"{os.path.basename(RESULTS)[:-6]}_{tag(eps, N)}.json")


def write_partial(eps, N, frames, steps, runtime):
    # errors of the frames so far (frames every 0.05, reference frames every 0.05); only the newest frame is new
    f = partial_file(eps, N)
    error = json.load(open(f))["error"] if os.path.exists(f) else []
    for i in range(len(error), len(frames)):
        padded = [np.full_like(frames[0], np.nan)] * i + [frames[i]]
        error += full_errors([slit.errors(padded, M.evaluate, slit.T_END, 10)[i][0]], outside_masses([frames[i]]))
    os.makedirs(os.path.dirname(f), exist_ok=True)
    with open(f + ".tmp", "w") as out:
        json.dump({"tag": tag(eps, N), "eps": eps, "N": N, "error": error, "steps": steps, "runtime": runtime,
                   "partial": True}, out)
    os.replace(f + ".tmp", f)


def run(eps, N, n_frames=None, T=T_RUN, max_steps=None):
    n_frames = n_frames or int(round(T / 0.05))
    assert N % n_frames == 0, f"N = {N} must be a multiple of {n_frames} (frames every 0.05)"
    if max_steps is None and os.path.exists(partial_file(eps, N)):
        os.remove(partial_file(eps, N))  # from an earlier, interrupted run
    w, active, fit_error = initial_value()
    step, _ = M.make_step(with_rejected=True)
    tau = T / N
    act = jnp.array(active)
    frames, ratios, rejected = [np.concatenate([w, active])], [], []
    # frozen: (step, packet) thrown away (outside the FD box, no contribution there); their parameters are replaced
    # by the inactive packet (zero polynomial: no overflow of exploded parameters, u_j = 0 exactly) and kept in
    # frozen_params
    box, frozen, frozen_params = error_box(), [], {}
    stall = 0
    start = time.time()
    for n in range(N if max_steps is None else max_steps):
        w_new, ratio, rej = step(jnp.array(w), act, tau, eps, jnp.array(w))
        w = np.array(w_new)
        if np.all(np.isfinite(w)):
            active, drop = freeze_outside(w, np.asarray(active, float), box)
            if drop:
                W = w.reshape(M.K_MAX, M.P_PACKET)
                for j in drop:
                    frozen_params[j] = W[j].tolist()
                    W[j] = M.INACTIVE
                act = jnp.array(active)
                frozen += [(n + 1, j) for j in drop]
                print(f"step {n + 1}, t = {(n + 1) * tau:.4f}: packets {drop} thrown away (outside the FD box, "
                      f"||u_j|| < {FREEZE_TOL:g} on it), {int(np.sum(active))} active", flush=True)
        ratios.append(float(ratio))
        rejected.append(int(rej))
        stall = stall + 1 if int(rej) == GN else 0
        if n == 0:
            first = time.time() - start  # with compilation
        if (n + 1) % 10 == 0 or int(rej):
            print(f"step {n + 1}, t = {(n + 1) * tau:.4f}, GN ratio {float(ratio):.1e}, discarded updates {int(rej)}"
                  f"/{GN} (total {sum(rejected)}), {(time.time() - start - first) / max(n, 1):.2f} s per step", flush=True)
        if stall >= MAX_STALL:
            print(f"stopped at step {n + 1}, t = {(n + 1) * tau:.4f}: {MAX_STALL} steps without a finite update",
                  flush=True)
            frames += [np.full(M.N_PARAMS + M.K_MAX, np.nan)] * (n_frames + 1 - len(frames))
            break
        if (n + 1) % (N // n_frames) == 0:
            frames.append(np.concatenate([w, active]))
            if max_steps is None:
                write_partial(eps, N, frames, n + 1, time.time() - start)
    runtime = time.time() - start
    if max_steps is not None:
        print(f"{max_steps} steps: first (with compilation) {first:.1f} s, then "
              f"{(runtime - first) / (max_steps - 1):.2f} s per step -> {N} steps ~ "
              f"{(first + (runtime - first) / (max_steps - 1) * (N - 1)) / 60:.0f} min", flush=True)
        return
    with open(frames_file(eps, N), "wb") as f:
        pickle.dump(frames, f)
    ts = [T * i / n_frames for i in range(n_frames + 1)]
    error = slit.errors(frames, M.evaluate, slit.T_END, 10)  # reference frames every 0.05 (zip: up to T)
    wall = [float(M.wall_mass(*M.split(fr))) if np.all(np.isfinite(fr)) else float("nan") for fr in frames]
    print(" t    | error     | FD reference error (estimate) | mass in walls", flush=True)
    for t, (e, r), m in zip(ts, error, wall):
        print(f"{t:.2f} | {e:.3e} | {r:.1e}                       | {m:.2e}", flush=True)
    print(f"integration: {runtime:.1f} s", flush=True)
    outside = outside_masses(frames)
    print("mass outside the error grid: " + " ".join(f"{v:.1e}" for v in outside), flush=True)
    metrics = {"tag": tag(eps, N), "eps": eps, "N": N, "T": T, "t": ts, "packets": len(LAYOUT), "volume": VOLUME,
               "fit_error": fit_error, "error": full_errors([e for e, _ in error], outside),
               "error_box": [e for e, _ in error], "outside_mass": outside, "fd_error": [r for _, r in error],
               "freeze_tol": FREEZE_TOL, "frozen": frozen, "frozen_params": frozen_params,
               "wall_mass": wall, "runtime": runtime, "gn_ratios": ratios, "gn": GN, "solver": SOLVER,
               "discarded_updates": rejected}
    os.makedirs(FOLDER, exist_ok=True)
    with open(RESULTS, "a") as f:
        f.write(json.dumps(metrics) + "\n")
    if os.path.exists(partial_file(eps, N)):
        os.remove(partial_file(eps, N))
    plots(eps, N, frames)
    return metrics


def plots(eps, N, frames=None):
    # the solution (with the FD reference and the error) at the frames up to the last finite one, and all parameters
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if frames is None:
        with open(frames_file(eps, N), "rb") as f:
            frames = pickle.load(f)
    last = max(i for i, fr in enumerate(frames) if finite_solution(fr))
    shown = tuple(sorted({int(round(last * k / 5)) for k in range(6)}))
    vol = r"$\mathbb{R}^2$ minus the walls" if VOLUME == "exterior" else r"$\mathbb{R}^2$"
    slit.solution_plot(frames, M.evaluate, f"solution_{tag(eps, N)}", shown=shown, overlay=M.overlay, folder=FOLDER,
                       title=rf"{len(LAYOUT)} Gaussians $\times$ {POLY_NAME} polynomials on a fixed grid, square walls, "
                             rf"volume integrals over {vol}, $N = {N}$, $\varepsilon = {eps:g}$ (red: packet centers)")
    plt.rcParams.update({"text.usetex": False})
    F = np.array(frames)
    t = 0.05 * np.arange(len(F))  # frames every 0.05
    W = F[:, :M.N_PARAMS].reshape(len(F), M.K_MAX, M.P_PACKET)
    z = W[..., M.N_REAL:M.N_REAL + M.NZ] + 1j * W[..., M.N_REAL + M.NZ:]
    panels = [(W[..., 0], "a1"), (W[..., 1], "a2"), (W[..., 2] + M.CX, "b1 (x center)"), (W[..., 3], "b2 (y center)"),
              (W[..., 4], "g1 (chirp)"), (W[..., 5], "g2 (chirp)"), (z[..., 0].real, "Re p1"), (z[..., 0].imag, "Im p1"),
              (z[..., 1].real, "Re p2"), (z[..., 1].imag, "Im p2"), (z[..., 2].real, "Re zeta"),
              (z[..., 2].imag, "Im zeta")]
    for k in range(M.NB):
        panels += [(z[..., 3 + k].real, f"Re c{M.INDICES[k]}"), (z[..., 3 + k].imag, f"Im c{M.INDICES[k]}")]
    cols = 6
    fig, axes = plt.subplots(-(-len(panels) // cols), cols, figsize=(3.4 * cols, 2.6 * -(-len(panels) // cols)))
    for ax, (y, name) in zip(axes.ravel(), panels):
        ax.plot(t, y, lw=0.6, marker=".", ms=2)
        ax.set_title(name, fontsize=9)
    for ax in axes.ravel()[len(panels):]:
        ax.axis("off")
    fig.suptitle(f"all parameters of the {len(LAYOUT)} packets, volume {VOLUME}, eps {eps}, N {N}")
    fig.tight_layout()
    fig.savefig(os.path.join(FOLDER, f"parameters_{tag(eps, N)}.png"), dpi=70)
    plt.close(fig)


def fit_to_reference(w_start, t0, h=0.05, iterations=150, window=(-7.0, 3.0, -5.0, 5.0), chunk=2048):
    # Levenberg-Marquardt fit of all packets to the extrapolated FD reference at t0 (a frame time T k / 10) in the
    # discrete L2 norm on the points of Omega in window (grid h, subsampled from the reference grid), started at
    # w_start; normal equations accumulated over chunks of points; returns the parameters and the L2 error (window)
    import jax
    gx, gy, refs, _ = slit.fd_extrapolated(slit.T_END, 10, 0.0125)
    k = int(round(t0 / slit.T_END * 10))
    step_ = int(round(h / (gx[1] - gx[0])))
    X, Y = np.meshgrid(gx[::step_], gy[::step_], indexing="ij")
    ref = refs[k][::step_, ::step_]
    sel = slit.inside(X, Y) & (X >= window[0]) & (X <= window[1]) & (Y >= window[2]) & (Y <= window[3])
    pts, target = np.stack([X[sel], Y[sel]]), ref[sel]
    n = pts.shape[1]
    pad = -n % chunk
    pts = jnp.array(np.pad(pts, ((0, 0), (0, pad)))); target = jnp.array(np.pad(target, (0, pad)))
    mask = jnp.array(np.pad(np.ones(n), (0, pad)))
    active = jnp.ones(M.K_MAX)
    u = lambda w, x: M._u(w, active, x)
    free = jnp.array(M.FREE.ravel(), float)

    def packet_u(wj, rho, x):
        # one packet at the points x (every parameter acts on its own packet only: Jacobian packet by packet)
        U, _, qx, qy = M.values(wj, rho)
        return M.point_values(U[None, None], (qx[None], qy[None]), (x[0] - M.CX) / M.S, x[1] / M.S)[0, 0]

    def jacobian(w, x):
        Jp = jax.vmap(jax.jacfwd(packet_u), (0, 0, None))(w.reshape(M.K_MAX, M.P_PACKET), M.RHOS, x)  # (K, m, P)
        return jnp.moveaxis(Jp, 1, 0).reshape(x.shape[1], M.N_PARAMS)

    @jax.jit
    def normal(w):
        G, g, e2 = 0.0, 0.0, 0.0
        for i in range(0, pts.shape[1], chunk):
            x, t, m = pts[:, i:i + chunk], target[i:i + chunk], mask[i:i + chunk]
            r = (u(w, x) - t) * m * h
            J = jacobian(w, x) * (m * h)[:, None]
            G = G + jnp.real(J.conj().T @ J)
            g = g + jnp.real(J.conj().T @ r)
            e2 = e2 + jnp.sum(jnp.abs(r) ** 2)
        return G, g, e2

    @jax.jit
    def error2(w):
        return sum(jnp.sum(jnp.abs((u(w, pts[:, i:i + chunk]) - target[i:i + chunk]) * mask[i:i + chunk] * h) ** 2)
                   for i in range(0, pts.shape[1], chunk))

    w, mu = jnp.array(w_start), 1e-3
    G, g, e2 = normal(w)
    print(f"fit to the reference at t = {t0}: {n} points, start error {float(jnp.sqrt(e2)):.3e}", flush=True)
    for it in range(iterations):
        d = jnp.diag(G)
        A = G * jnp.outer(free, free) + jnp.diag(1.0 - free)
        dw = -jnp.linalg.lstsq(A + mu * jnp.diag(d + 1e-12 * jnp.max(d)), g * free)[0]
        e_new = error2(w + dw)
        if bool(jnp.isfinite(e_new)) and float(e_new) < float(e2):
            w, mu = w + dw, mu / 3
            G, g, e2 = normal(w)
        else:
            mu = mu * 4
        if it % 25 == 0:
            print(f"  LM {it}: error {float(jnp.sqrt(e2)):.3e}, mu {mu:.1e}", flush=True)
    print(f"fit to the reference at t = {t0}: error {float(jnp.sqrt(e2)):.3e} ({iterations} LM iterations)", flush=True)
    return np.asarray(w), float(jnp.sqrt(e2))


def run_from(t0, eps, N, start_run_N=400, T=slit.T_END):
    # from t0 (u(t0) = the FD reference, fitted by fit_to_reference, started at the frame t0 of the run with
    # start_run_N steps) to T in N steps; errors at the reference frames t0, t0 + 0.05, ..., T
    with open(frames_file(eps, start_run_N), "rb") as f:
        frames0 = pickle.load(f)
    k0 = int(round(t0 / T * 10))
    w, fit_err = fit_to_reference(frames0[k0][:M.N_PARAMS], t0)
    active = np.ones(M.K_MAX)
    act = jnp.array(active)
    step, _ = M.make_step(with_rejected=True)
    tau = (T - t0) / N
    n_frames = 10 - k0
    frames, rejected, stall = [np.concatenate([w, active])], [], 0
    start = time.time()
    for n in range(N):
        w_new, ratio, rej = step(jnp.array(w), act, tau, eps, jnp.array(w))
        w = np.asarray(w_new)
        rejected.append(int(rej))
        stall = stall + 1 if int(rej) == GN else 0
        if (n + 1) % 10 == 0 or int(rej):
            print(f"step {n + 1}, t = {t0 + (n + 1) * tau:.4f}, GN ratio {float(ratio):.1e}, discarded {int(rej)}/{GN}"
                  f" (total {sum(rejected)}), {(time.time() - start) / (n + 1):.2f} s per step", flush=True)
        if stall >= MAX_STALL:
            print(f"stopped at step {n + 1}: {MAX_STALL} steps without a finite update", flush=True)
            frames += [np.full(M.N_PARAMS + M.K_MAX, np.nan)] * (n_frames + 1 - len(frames))
            break
        if (n + 1) % (N // n_frames) == 0:
            frames.append(np.concatenate([w, active]))
    runtime = time.time() - start
    full = [np.full(M.N_PARAMS + M.K_MAX, np.nan)] * k0 + frames  # aligned with the reference frames 0..10
    error = slit.errors(full, M.evaluate, T, 10)[k0:]
    wall = [float(M.wall_mass(*M.split(fr))) if np.all(np.isfinite(fr)) else float("nan") for fr in frames]
    ts = [t0 + (T - t0) * i / n_frames for i in range(n_frames + 1)]
    print(" t    | error     | FD reference error (estimate) | mass in walls", flush=True)
    for t, (e, r), m in zip(ts, error, wall):
        print(f"{t:.2f} | {e:.3e} | {r:.1e}                       | {m:.2e}", flush=True)
    print(f"integration: {runtime:.1f} s", flush=True)
    tg = f"{tag(eps, N)}_from{t0:g}"
    with open(os.path.join(slit.CACHE, f"slit_gauss_grid_frames_{tg}.pickle"), "wb") as f:
        pickle.dump(full, f)
    with open(RESULTS, "a") as f:
        f.write(json.dumps({"tag": tg, "t0": t0, "eps": eps, "N": N, "packets": len(LAYOUT), "gn": GN,
                            "solver": SOLVER, "fit_error": fit_err, "t": ts, "error": [e for e, _ in error],
                            "fd_error": [r for _, r in error], "wall_mass": wall, "runtime": runtime,
                            "discarded_updates": rejected}) + "\n")
    import matplotlib
    matplotlib.use("Agg")
    vol = r"$\mathbb{R}^2$ minus the walls" if VOLUME == "exterior" else r"$\mathbb{R}^2$"
    shown = tuple(i for i in range(k0, 11) if finite_solution(full[i]))
    slit.solution_plot(full, M.evaluate, f"solution_{tg}", shown=shown, overlay=M.overlay, folder=FOLDER,
                       title=rf"{len(LAYOUT)} Gaussians $\times$ {POLY_NAME} polynomials, fixed grid, square walls, volume "
                             rf"over {vol}, started at $t = {t0:g}$ from the FD reference, $N = {N}$, "
                             rf"$\varepsilon = {eps:g}$, GN {GN}, {SOLVER}")


if __name__ == "__main__":
    os.makedirs(FOLDER, exist_ok=True)
    if sys.argv[1] == "run":
        run(float(sys.argv[2]), int(sys.argv[3]))
    elif sys.argv[1] == "full_errors":  # add the mass outside the error grid to the errors of RESULTS (stored frames)
        rs = [json.loads(l) for l in open(RESULTS)]
        for r in rs:
            if "error_box" in r:  # already computed: only reapply full_errors
                r["error"] = full_errors(r["error_box"], r["outside_mass"])
                continue
            with open(frames_file(r["eps"], r["N"]), "rb") as f:
                outside = outside_masses(pickle.load(f))
            r["error_box"], r["outside_mass"] = r["error"], outside
            r["error"] = full_errors(r["error_box"], outside)
            print(f"eps {r['eps']:g} N {r['N']}: outside " + " ".join(f"{v:.1e}" for v in outside), flush=True)
        with open(RESULTS + ".tmp", "w") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rs))
        os.replace(RESULTS + ".tmp", RESULTS)
    elif sys.argv[1] == "time":
        run(float(sys.argv[2]), int(sys.argv[3]), max_steps=6)
    elif sys.argv[1] == "from":  # from t0 eps N [start_run_N]
        run_from(float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), *[int(v) for v in sys.argv[5:6]])
    elif sys.argv[1] == "plot":
        plots(float(sys.argv[2]), int(sys.argv[3]))
