import json
import os
import pickle
import sys
import time
import types

import numpy as np

# Exploration of simplified slit experiments (fast closed-form scheme): i u_t = -Delta u outside two walls with square
# ends, |x| <= R_WALL, |y| >= A_OPEN, homogeneous Dirichlet on the walls; u_0 a normalized Gaussian of width SIG at
# (X0, 0) with wave number K (+x). Scheme, norms and closed-form integrals of
# schroedinger_2d_smooth_slit_gauss_adaptive (theta 1/2, GN 10 iterations, Jacobian every iteration, damping 1,
# 3/2 and 1/2 eps^2/tau^2 regularization, L2 + H1 seminorm of (u - u_n)/tau on Gamma, volume integrals over R^2
# minus the walls), a fixed set of Gaussian packets times polynomials of total degree DEG (no adaptivity).
# Layout (env): N_FIT x N_FIT packets of width ALPHA_FIT around the pulse (spacing FIT_H), fitted to u_0 by
# Levenberg-Marquardt (all their parameters); grid packets (polynomial 0, width ALPHA_GRID, spacing GRID_H, |y| <=
# GRID_Y): in front of the walls (x in [GRID_X0, -R_WALL]) with momenta +-K (FRONT_PM=1) or +K, in the opening and
# behind the walls (x in [-R_WALL, GRID_X1]) with +K; GRID_H = 0: no grid packets.
# Reference: Crank-Nicolson FD (schroedinger_2d_smooth_slit.fd_reference with a problem), Richardson extrapolated.
# usage: python slit_explore.py run eps N [label]

E = os.environ
K = float(E.get("K", 2.0))
SIG = float(E.get("SIG", 0.7))
X0 = float(E.get("X0", -3.0))
T = float(E.get("T", 1.0))
R_WALL = float(E.get("R_WALL", 0.5))
A_OPEN = float(E.get("A_OPEN", 1.0))
DEG = int(E.get("DEG", 1))
RHO = float(E.get("RHO", 0.25))
N_FIT, FIT_H, ALPHA_FIT = int(E.get("N_FIT", 3)), float(E.get("FIT_H", 0.5)), float(E.get("ALPHA_FIT", 1.0))
GRID_H, GRID_Y = float(E.get("GRID_H", 0.0)), float(E.get("GRID_Y", 2.0))
GRID_X0, GRID_X1 = float(E.get("GRID_X0", -2.0)), float(E.get("GRID_X1", 2.0))
ALPHA_GRID = float(E.get("ALPHA_GRID", 2.0))
FRONT_PM = int(E.get("FRONT_PM", 1))
FD_H = float(E.get("FD_H", 0.025))  # finest FD grid (Richardson with 2 FD_H, 4 FD_H)
N_FRAMES = 10


def layout():
    # (x, y, kx, alpha, fitted)
    pts = []
    offs = (np.arange(N_FIT) - (N_FIT - 1) / 2) * FIT_H
    pts += [(X0 + dx, dy, K, ALPHA_FIT, True) for dx in offs for dy in offs]
    if GRID_H > 0:
        ys = np.arange(-GRID_Y, GRID_Y + 1e-9, GRID_H)
        for x in np.arange(GRID_X0, GRID_X1 + 1e-9, GRID_H):
            for y in ys:
                if abs(x) <= R_WALL + 1e-9 and abs(y) >= A_OPEN - 1e-9:
                    continue  # in a wall
                front = x < -R_WALL + 1e-9
                pts.append((x, y, K, ALPHA_GRID, False))
                if front and FRONT_PM:
                    pts.append((x, y, -K, ALPHA_GRID, False))
    return pts


LAYOUT = layout()
E.update(ADAPT_SHAPE="rect", ADAPT_VOLUME="exterior", ADAPT_GROUPS=f"{len(LAYOUT)}:{RHO}:total:{DEG}", ADAPT_GN="10",
         ADAPT_RECOMPUTE="1")
import schroedinger_2d_smooth_slit as slit  # noqa: E402

slit.R, slit.A, slit.YC = R_WALL, A_OPEN, A_OPEN + R_WALL  # before the scheme modules read the geometry
slit.set_shape("rect")
import schroedinger_2d_smooth_slit_gauss_adaptive as M  # noqa: E402

jnp = M.jnp
assert M.R == R_WALL and M.A_OPEN == A_OPEN
FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "2d_plots", "explore")
RESULTS = os.path.join(FOLDER, "results.jsonl")


def initial_condition(x):
    r2 = (x[0] - X0) ** 2 + x[1] ** 2
    return np.exp(-r2 / (2 * SIG ** 2) + 1j * K * (x[0] - X0)) / (np.sqrt(np.pi) * SIG)


PROBLEM = types.SimpleNamespace(
    NAME=f"_explore_k{K:g}_s{SIG:g}_x{X0:g}_A{A_OPEN:g}_box8", DIFFUSION=1.0, DT=5e-4, BOX=(-9.0, 6.0, -8.0, 8.0),
    T_END=T, initial_condition=initial_condition, scaled_potential=lambda X, Y: np.zeros(np.shape(X)))


def initial_value():
    W = np.tile(M.INACTIVE, (M.K_MAX, 1))
    for j, (x, y, kx, alpha, fitted) in enumerate(LAYOUT):
        c = np.eye(M.NB)[0] * (0.1 if fitted else 0.0)
        W[j] = M.pack_packet([np.sqrt(alpha - M.RHOS[j])] * 2, [x - M.CX, y], [0.0, 0.0], [1j * kx, 0.0], 0.0, c)
    a0 = 1 / (2 * SIG ** 2)
    target = jnp.array(M.pack_packet(np.full(2, np.sqrt(a0)), [X0 - M.CX, 0.0], [0.0, 0.0], [1j * K, 0.0],
                                     np.log(1 / (np.sqrt(np.pi) * SIG)), np.eye(M.NB)[0]))
    free = np.zeros((M.K_MAX, M.P_PACKET), bool)
    free[[j for j, p in enumerate(LAYOUT) if p[4]]] = True
    w, err = M._fit_all(jnp.array(W.ravel()), target, 0.0, jnp.array((free & M.FREE).ravel(), float), iterations=400)
    return np.asarray(w), float(err)


def run(eps, N, label=""):
    t0 = time.time()
    w, fit_err = initial_value()
    step, _ = M.make_step()
    tau = T / N
    act = jnp.array(np.ones(M.K_MAX))
    frames = [np.concatenate([w, np.ones(M.K_MAX)])]
    start = time.time()
    ok = True
    for n in range(N):
        w = np.asarray(step(jnp.array(w), act, tau, eps, jnp.array(w))[0])
        if not np.all(np.isfinite(w)):
            ok = False
            frames += [np.full(M.N_PARAMS + M.K_MAX, np.nan)] * (N_FRAMES + 1 - len(frames))
            print(f"diverged at step {n + 1} (t = {(n + 1) * tau:.3f})", flush=True)
            break
        if (n + 1) % (N // N_FRAMES) == 0:
            frames.append(np.concatenate([w, np.ones(M.K_MAX)]))
    runtime = time.time() - start
    error = slit.errors(frames, M.evaluate, T, N_FRAMES, FD_H, 0.0, PROBLEM)
    wall = [float(M.wall_mass(*M.split(fr))) if np.all(np.isfinite(fr)) else np.nan for fr in frames]
    tag = (f"{label}_k{K:g}_s{SIG:g}_x{X0:g}_T{T:g}_R{R_WALL:g}_A{A_OPEN:g}_P{len(LAYOUT)}_deg{DEG}_eps{eps:g}_N{N}")
    os.makedirs(FOLDER, exist_ok=True)
    with open(os.path.join(FOLDER, f"frames_{tag}.pickle"), "wb") as f:
        pickle.dump(frames, f)
    r = {"label": label, "tag": tag, "K": K, "SIG": SIG, "X0": X0, "T": T, "R": R_WALL, "A": A_OPEN, "DEG": DEG,
         "RHO": RHO, "packets": len(LAYOUT), "layout_env": {k: E.get(k) for k in (
             "N_FIT", "FIT_H", "ALPHA_FIT", "GRID_H", "GRID_Y", "GRID_X0", "GRID_X1", "ALPHA_GRID", "FRONT_PM")},
         "eps": eps, "N": N, "ok": ok, "fit_error": fit_err, "t": [T * i / N_FRAMES for i in range(N_FRAMES + 1)],
         "error": [e for e, _ in error], "fd_error": [s for _, s in error], "wall_mass": wall, "runtime": runtime,
         "total_time": time.time() - t0}
    with open(RESULTS, "a") as f:
        f.write(json.dumps(r) + "\n")
    e = r["error"]
    print(f"{tag}: fit {fit_err:.1e} | err " + " ".join(f"{v:.1e}" for v in e[::2]) +
          f" | FD est {r['fd_error'][-1]:.1e} | wall mass T {wall[-1]:.1e} | {runtime:.0f} s "
          f"({runtime / N:.2f} s/step)", flush=True)
    return r


def plot(tag, shown=(0, 2, 4, 6, 8, 10)):
    with open(os.path.join(FOLDER, f"frames_{tag}.pickle"), "rb") as f:
        frames = pickle.load(f)
    slit.solution_plot(frames, M.evaluate, f"solution_{tag}", T, N_FRAMES, shown=shown, overlay=M.overlay,
                       folder=FOLDER, h=FD_H, problem=PROBLEM, title=tag.replace("_", " "))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(float(sys.argv[2]), int(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else "")
    elif sys.argv[1] == "plot":
        plot(sys.argv[2])
