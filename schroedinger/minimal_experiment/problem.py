import os
import pickle

import numpy as np

# Semiclassical Schroedinger equation on the smooth slit
#     i DELTA u_t = -DELTA^2 / 2 Delta u + V u,  V(x, y) = OMEGA^2 / 2 x^2,  u = 0 on the walls,
# i.e. u_t = i DIFFUSION Delta u - i scaled_potential u, DIFFUSION = DELTA / 2, scaled_potential = V / DELTA.
# Walls: |x| <= R for |y| >= YC, ending in semicircles of radius R around (0, +-YC); opening |y| < YC - R = 1.
# u_0 = (pi SIGMA_X SIGMA_Y)^(-1/2) exp(-(x - Q0_x)^2 / (2 SIGMA_X^2) - (y - Q0_y)^2 / (2 SIGMA_Y^2)), at rest at
# Q0 = (-4, 0), coherent in x (SIGMA_X^2 = DELTA / OMEGA), wide in y (SIGMA_Y = 1.5): the center moves as
# x(t) = -4 cos(OMEGA t), reaches the slit at t = pi / 2 with wave number 4 / DELTA = 40; a large part of the packet
# hits the walls. Without walls the solution is known (exact_free); it is accurate in the box until t ~ 1.2, so the
# runs can also start at T0 (env MINI_T0, e.g. 1.2: wall contact imminent) from exact_free(T0).
# The FD reference: Crank-Nicolson (time step DT) for the 5-point Laplacian with the Shortley-Weller stencil next to
# the walls on FD_BOX (homogeneous Dirichlet bc there: the potential confines the particle to |x| <= 4.1; in y the
# packet stays inside), Jacobi iteration per step (or sparse LU); cached in CACHE (outside the repository:
# the fine grids are large).

DELTA = float(os.environ.get("MINI_DELTA", 0.1))
# GEOMETRY "slit" (the smooth slit) or "wall": the complete wall x >= 0 (u = 0 on x = 0 for all y); the potential is
# even in x, so the solution in x < 0 is exact_free - exact_free(-x) (a ghost packet of opposite sign on the other side)
GEOMETRY = os.environ.get("MINI_GEOMETRY", "slit")
PLOTS = "plots" if GEOMETRY == "slit" else os.path.join("wall", "plots")
OMEGA = 1.0
Q0 = (-4.0, 0.0)
SIGMA_X, SIGMA_Y = np.sqrt(DELTA / OMEGA), 1.5
T_END = 2.0
T0 = float(os.environ.get("MINI_T0", 0.0))  # > 0: the runs start from exact_free(T0) (no wall contact before ~1.25)
LAYOUT = os.environ.get("MINI_LAYOUT", "grid")  # the 99 packets of amplitude 0: "grid" (original) or "slit"
GN_STEPS = int(os.environ.get("MINI_GN", 5))  # Gauss-Newton iterations per time step
RECOMPUTE = int(os.environ.get("MINI_RECOMPUTE", 2))  # Gauss-Newton: the Jacobian every RECOMPUTE-th iteration (5: frozen)
INIT = os.environ.get("MINI_INIT", "")  # name of a fit of fit_initial.py in CACHE: its last iterate as u_0 (no packet 0)
DIFFUSION = DELTA / 2
R, YC = 0.5, 1.5
DT = 2.5e-4  # Crank-Nicolson phase error ~ (E / DELTA)^3 DT^2 T / 12 ~ 6e-3 (E = 8)
FD_BOX = (-5.5, 5.5, -6.0, 6.0) if DELTA < 0.3 else (-8.0, 8.0, -6.0, 6.0)  # the wider packet for larger DELTA
CACHE = os.environ.get("MINI_CACHE", os.path.expanduser("~/.cache/regdyn_bvp/minimal_experiment"))


def scaled_potential(x, y):
    # V / DELTA
    return OMEGA ** 2 / 2 * x ** 2 / DELTA + 0 * y


def initial_condition(x):
    # x (2, M) -> (M,) complex (numpy or jax arrays)
    return (np.exp(-(x[0] - Q0[0]) ** 2 / (2 * SIGMA_X ** 2) - (x[1] - Q0[1]) ** 2 / (2 * SIGMA_Y ** 2))
            / np.sqrt(np.pi * SIGMA_X * SIGMA_Y)) + 0j


def exact_free(x, y, t):
    # the solution without walls: coherent state of the oscillator in x (q = -4 cos t, p = 4 sin t), free Gaussian in y
    q, p = Q0[0] * np.cos(OMEGA * t), -Q0[0] * OMEGA * np.sin(OMEGA * t)
    X = ((np.pi * DELTA) ** -0.25 * np.exp(-(x - q) ** 2 / (2 * DELTA) + 1j * p * (x - q) / DELTA
                                          + 1j * p * q / (2 * DELTA) - 0.5j * OMEGA * t))
    s2 = SIGMA_Y ** 2 * (1 + 1j * DELTA * t / SIGMA_Y ** 2)
    return X * (np.pi * SIGMA_Y ** 2) ** -0.25 * np.sqrt(SIGMA_Y ** 2 / s2) * np.exp(-(y - Q0[1]) ** 2 / (2 * s2))


def run_folder(deg):
    # the folder of the runs with the polynomial degree deg, the start time T0 and LAYOUT
    return os.path.join(CACHE, "runs", ("" if GEOMETRY == "slit" else f"{GEOMETRY}_") + ("" if DELTA == 0.1 else f"d{DELTA:g}_")
                        + f"deg{deg}" + (f"_t0{T0:g}" if T0 else "") + ("" if LAYOUT == "grid" else f"_{LAYOUT}")
                        + (f"_init_{INIT}" if INIT else "") + ("" if RECOMPUTE == 2 else f"_rec{RECOMPUTE}")
                        + ("" if GN_STEPS == 5 else f"_gn{GN_STEPS}"))


def exact_wall(x, y, t):
    # the solution for the complete wall in x < 0: the free solution minus its mirror image (ghost) in x
    return exact_free(x, y, t) - exact_free(-x, y, t)


def reference(X, Y, t):
    # the reference solution on the grid (X, Y) at a frame time t: exact_wall for the wall, else the FD reference frame
    if GEOMETRY == "wall":
        return np.where(inside(X, Y), exact_wall(X, Y, t), 0)
    raise ValueError("the slit reference is fd_solution")


def inside(X, Y):
    # Omega (without the box test)
    if GEOMETRY == "wall":
        return X < 0
    wall = (np.abs(X) <= R) & ((np.abs(Y) >= YC) | (X ** 2 + (np.abs(Y) - YC) ** 2 <= R ** 2))
    return ~wall


def wall_distance(X, Y, axis, sign, h, bounds):
    # distance (<= h) from the points (X, Y) of Omega to the boundary along the axis in direction sign
    x0, x1, y0, y1 = bounds
    d = np.full(X.shape, h)
    if axis == 0:
        d = np.minimum(d, x1 - X if sign > 0 else X - x0)
        half = np.where(np.abs(Y) >= YC, R, np.sqrt(np.maximum(R ** 2 - (np.abs(Y) - YC) ** 2, 0)))
        has_wall = (np.abs(Y) >= YC) | (np.abs(np.abs(Y) - YC) < R)
        face = -half if sign > 0 else half
        hit = has_wall & ((X < -half) if sign > 0 else (X > half))
        d = np.where(hit, np.minimum(d, np.abs(face - X)), d)
    else:
        d = np.minimum(d, y1 - Y if sign > 0 else Y - y0)
        start = YC - np.sqrt(np.maximum(R ** 2 - X ** 2, 0))
        target = start if sign > 0 else -start
        hit = (np.abs(X) <= R) & ((Y < target) if sign > 0 else (Y > target))
        d = np.where(hit, np.minimum(d, np.abs(target - Y)), d)
    return d


def fd_reference(h, n_frames=20, T=T_END, store=1, order=2, solver="jacobi"):
    # grid (gx, gy) and the frames at t = T i / n_frames (0 outside Omega), every store-th grid point; cached.
    # order 4: the 4th-order 5-point stencil per direction (-1, 16, -30, 16, -1) / (12 h^2) where the points i +- 1,
    # i +- 2 are in Omega and the segment between them meets no boundary; else (next to the walls and the box) the
    # Shortley-Weller stencil (dispersion error ~ (kh)^4 / 90 instead of (kh)^2 / 12)
    import scipy.sparse
    import scipy.sparse.linalg
    file = os.path.join(CACHE, f"fd_d{DELTA:g}" + ("" if FD_BOX == (-5.5, 5.5, -6.0, 6.0) else f"_box{FD_BOX[1]:g}")
                               + f"_h{h:g}_dt{DT:g}_T{T:g}_f{n_frames}_s{store}"
                               f"{'' if order == 2 else f'_o{order}'}.pickle")
    if os.path.exists(file):
        with open(file, "rb") as f:
            return pickle.load(f)
    x0, x1, y0, y1 = FD_BOX
    gx = np.linspace(x0, x1, int(round((x1 - x0) / h)) + 1)
    gy = np.linspace(y0, y1, int(round((y1 - y0) / h)) + 1)
    X, Y = np.meshgrid(gx, gy, indexing="ij")
    interior = inside(X, Y) & (X > x0) & (X < x1) & (Y > y0) & (Y < y1)
    interior &= ~((np.abs(np.abs(X) - R) < 1e-12) & (np.abs(Y) >= YC))  # points on the faces count as wall
    index = -np.ones(X.shape, dtype=int)
    index[interior] = np.arange(interior.sum())
    Xi, Yi = X[interior], Y[interior]
    rows, cols, vals = [], [], []
    ii = index[interior]
    diag = np.zeros(len(ii))
    I, J = np.nonzero(interior)
    for axis in (0, 1):
        dm, dp = wall_distance(Xi, Yi, axis, -1, h, FD_BOX), wall_distance(Xi, Yi, axis, 1, h, FD_BOX)
        e = (h, 0.0) if axis == 0 else (0.0, h)

        def nb_at(k):  # index of the grid point i + k in the direction of axis (-1 outside Omega or the grid)
            Ik, Jk = I + (k if axis == 0 else 0), J + (k if axis == 1 else 0)
            ok = (Ik >= 0) & (Ik < X.shape[0]) & (Jk >= 0) & (Jk < X.shape[1])
            out = -np.ones(len(I), dtype=int)
            out[ok] = index[Ik[ok], Jk[ok]]
            return out
        high = np.zeros(len(ii), bool)
        if order == 4:
            n1m, n1p, n2m, n2p = nb_at(-1), nb_at(1), nb_at(-2), nb_at(2)
            high = ((dm >= h - 1e-12) & (dp >= h - 1e-12) & (n1m >= 0) & (n1p >= 0) & (n2m >= 0) & (n2p >= 0)
                    & (wall_distance(Xi - e[0], Yi - e[1], axis, -1, h, FD_BOX) >= h - 1e-12)
                    & (wall_distance(Xi + e[0], Yi + e[1], axis, 1, h, FD_BOX) >= h - 1e-12))
            for nb, c in ((n1m, 16.0), (n1p, 16.0), (n2m, -1.0), (n2p, -1.0)):
                rows.append(ii[high]), cols.append(nb[high]), vals.append(np.full(high.sum(), c / (12 * h ** 2)))
        diag -= np.where(high, 30 / (12 * h ** 2), 2 / (dm * dp))
        low = ~high
        for sign, d, other in ((-1, dm, dp), (1, dp, dm)):
            nb = index[I + (sign if axis == 0 else 0), J + (sign if axis == 1 else 0)]
            neighbour = low & (d >= h - 1e-12) & (nb >= 0)  # else the boundary (value 0) at the distance d
            rows.append(ii[neighbour]), cols.append(nb[neighbour]), vals.append((2 / (d * (d + other)))[neighbour])
    rows.append(ii), cols.append(ii), vals.append(diag)
    L = scipy.sparse.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                                shape=(len(ii), len(ii)))
    steps = int(round(T / DT))
    dt = T / steps
    eye = scipy.sparse.identity(len(ii), format="csc")
    M = 1j * DIFFUSION * L - scipy.sparse.diags(1j * scaled_potential(Xi, Yi))
    implicit, explicit = (eye - 0.5 * dt * M).tocsr(), (eye + 0.5 * dt * M).tocsr()
    if solver == "lu":
        solve = scipy.sparse.linalg.splu(implicit.tocsc()).solve
    else:  # Jacobi iteration: the matrix is strongly diagonally dominant (contraction ~0.1-0.3 per iteration)
        d = implicit.diagonal()
        off = (implicit - scipy.sparse.diags(d)).tocsr()

        def solve(b):
            x = b / d
            for _ in range(500):
                x_new = (b - off @ x) / d
                if np.linalg.norm(x_new - x) <= 1e-13 * np.linalg.norm(x_new):
                    return x_new
                x = x_new
            raise RuntimeError("Jacobi iteration did not converge")
    u = initial_condition(np.stack([Xi, Yi]))

    def full(v):
        out = np.zeros(X.shape, dtype=complex)
        out[interior] = v
        return out[::store, ::store]

    frames = [full(u)]
    for k in range(steps):
        u = solve(explicit @ u)
        if (k + 1) % (steps // n_frames) == 0:
            frames.append(full(u))
            print(f"FD h = {h:g}: t = {(k + 1) * dt:.2f}", flush=True)
    gx, gy = gx[::store], gy[::store]
    os.makedirs(CACHE, exist_ok=True)
    with open(file, "wb") as f:
        pickle.dump((gx, gy, frames), f)
    return gx, gy, frames


FD_H, FD_ORDER = (0.0125 if DELTA < 0.3 else 0.025), 4  # the reference: 4th-order FD on FD_H, the error estimated with the grid 2 FD_H


def fd_files():
    return [os.path.join(CACHE, f"fd_d{DELTA:g}" + ("" if FD_BOX == (-5.5, 5.5, -6.0, 6.0) else f"_box{FD_BOX[1]:g}")
                         + f"_h{h:g}_dt{DT:g}_T{T_END:g}_f20_s{s}_o{FD_ORDER}.pickle")
            for h, s in ((FD_H, 1), (2 * FD_H, 1))]


def fd_solution():
    # the reference (4th-order FD on FD_H) at t = 0, 0.1, ..., T, and the estimates of its errors per frame:
    # |u_FD_H - u_2FD_H| / 3 on the grid 2 FD_H (as if only second order, i.e. pessimistic)
    gx, gy, fine = fd_reference(FD_H, order=FD_ORDER)
    coarse = fd_reference(2 * FD_H, order=FD_ORDER)[2]
    estimates = [float(np.sqrt(np.sum(np.abs(f[::2, ::2] - c) ** 2)) * 2 * FD_H) / 3 for f, c in zip(fine, coarse)]
    return gx, gy, fine, estimates


def fd_extrapolated(h, n_frames=20):
    # Richardson extrapolation (4 u_{h/2} - u_h) / 3 on the grid h, and the estimates |extrapolation - u_{h/2}| of
    # its error (pessimistic) per frame
    gx, gy, coarse = fd_reference(h, n_frames)
    fine = fd_reference(h / 2, n_frames, store=2)[2]  # on the grid h
    refs = [(4 * f - c) / 3 for f, c in zip(fine, coarse)]
    estimates = [float(np.sqrt(np.sum(np.abs(r - f) ** 2)) * h) for r, f in zip(refs, fine)]
    return gx, gy, refs, estimates
