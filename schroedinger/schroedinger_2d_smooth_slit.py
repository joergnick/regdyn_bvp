import json
import os.path
import pickle
import sys
import time

from NN_complex import make_forward_re_im, make_laplacian_jacobian_re_im
from schroedinger_1d import FOLDER_2D
from schroedinger_2d_slit import SLIT
from schroedinger_2d_slit_nn import (BOX, ThetaSchroedingerNN2D, fit_initial_condition_2d, gauss_legendre_panels,
                                    initial_params)
import schroedinger_2d_box as box
import jax
from jax import numpy as jnp
import numpy as np
import matplotlib.pyplot as plt

jax.config.update("jax_enable_x64", True)

# Smooth single slit: the slit experiment of schroedinger_2d_slit_nn (same packet, box, network 4 x 20, initial fit,
# integrator: theta 1/2, GN 10, damping 1, Jacobian recomputed every iteration, L2 + H1 seminorm on Gamma), but the
# two walls are wider, |x| <= R (R = 0.5 instead of 0.2), and end in semicircles of radius R (curvature 1/R = 2)
# instead of sharp corners; the opening is still |y| < SLIT/2 at x = 0. All integrals by composite Gauss-Legendre
# rules on the exact geometry: between the caps (|x| <= R) the substitution x = R sin(theta), y = c(theta) s with
# c(theta) = SLIT/2 + R - R cos(theta) makes the integrand smooth.
# usage: python schroedinger_2d_smooth_slit.py run eps N [n_nodes] | solution eps N [n_nodes] | plot [n_nodes]
#        | long eps N n_nodes (up to T = 2)

R = 0.5
A = SLIT / 2
YC = A + R  # centers (0, +-YC) of the caps
# SHAPE "rect" (set_shape): the same walls |x| <= R with square ends at |y| = A (no caps; the opening |y| < A); used by
# inside, wall_distance and fd_reference (and thus errors and the plots); quadrature (networks) is for "round" only
SHAPE = "round"


def set_shape(shape):
    global SHAPE
    assert shape in ("round", "rect")
    SHAPE = shape


def shape_tag():
    # the default opening A = SLIT / 2 = 1 keeps the earlier cache names
    return "" if SHAPE == "round" else f"_{SHAPE}" + ("" if A == 1.0 else f"_A{A:g}")
T_END = 0.5
CAP_STRENGTH = 30.0  # absorbing layer of the whole-space FD reference (fd_reference with pad > 0)
HIDDEN, DEPTH = 20, 4
FOLDER = os.path.join(FOLDER_2D, "smooth_slit")
RESULTS = os.path.join(FOLDER, "results_smooth_slit.jsonl")
RESULTS_LONG = os.path.join(FOLDER, "results_smooth_slit_long.jsonl")
CACHE = os.path.expanduser("~/.cache/regdyn_bvp")


def quadrature(n_nodes=10, panel=0.5):
    # (nodes (2, M), weights (M, 1)) of Omega and (nodes, weights, unit tangents (M, 2)) of Gamma
    x0, x1, y0, y1 = BOX
    full_y = gauss_legendre_panels([y0, -A, A, y1], n_nodes, panel)
    xs, ws = [], []
    for gx, wx in [gauss_legendre_panels([x0, -R], n_nodes, panel), gauss_legendre_panels([R, x1], n_nodes, panel)]:
        X, Y = np.meshgrid(gx, full_y[0], indexing="ij")
        xs.append(np.stack([X.ravel(), Y.ravel()]))
        ws.append(np.outer(wx, full_y[1]).ravel())
    # between the caps: x = R sin(theta), |y| < c(theta)
    theta, w_theta = gauss_legendre_panels([-np.pi / 2, np.pi / 2], n_nodes, panel / R)
    s, w_s = gauss_legendre_panels([-1.0, 1.0], n_nodes, panel / YC)
    c = YC - R * np.cos(theta)
    xs.append(np.stack([np.repeat(R * np.sin(theta), len(s)), np.outer(c, s).ravel()]))
    ws.append(np.outer(R * np.cos(theta) * w_theta * c, w_s).ravel())
    # Gamma: straight faces x = +-R, the caps, the box edges
    nodes, weights, tangents = [], [], []

    def line(fixed_axis, value, breaks):
        g, w = gauss_legendre_panels(breaks, n_nodes, panel)
        p = np.full((2, len(g)), value)
        p[1 - fixed_axis] = g
        t = np.zeros((len(g), 2))
        t[:, 1 - fixed_axis] = 1.0
        nodes.append(p), weights.append(w), tangents.append(t)

    for value in (-R, R):
        line(0, value, [YC, y1])
        line(0, value, [y0, -YC])
    phi, w_phi = gauss_legendre_panels([-np.pi / 2, np.pi / 2], n_nodes, panel / R)
    for sign in (1, -1):  # cap of the upper (sign 1) and lower wall
        nodes.append(np.stack([R * np.sin(phi), sign * (YC - R * np.cos(phi))]))
        weights.append(R * w_phi)
        tangents.append(np.stack([np.cos(phi), sign * np.sin(phi)], axis=1))
    line(0, x0, [y0, y1])
    line(0, x1, [y0, y1])
    for value in (y0, y1):
        line(1, value, [x0, -R])
        line(1, value, [R, x1])
    return (jnp.array(np.concatenate(xs, axis=1)), jnp.array(np.concatenate(ws)).reshape(-1, 1),
            jnp.array(np.concatenate(nodes, axis=1)), jnp.array(np.concatenate(weights)).reshape(-1, 1),
            np.concatenate(tangents))


def inside(X, Y):
    # Omega (without the box test); the walls are closed (points on Gamma count as wall)
    if SHAPE == "rect":
        return ~((np.abs(X) <= R + 1e-12) & (np.abs(Y) >= A - 1e-12))
    wall = (np.abs(X) <= R) & ((np.abs(Y) >= YC) | (X ** 2 + (np.abs(Y) - YC) ** 2 <= R ** 2))
    return ~wall


def tag(eps, N, n_nodes, T=T_END):
    return f"hs{HIDDEN}_d{DEPTH}_q{n_nodes}_R{R}_T{T}_N{N}_eps{eps}_GN10_damp1.0_recompute_alpha1.0"


def frames_file(eps, N, n_nodes, T=T_END, problem=None):
    return os.path.join(CACHE, f"nn_smooth_slit{'' if problem is None else problem.NAME}_frames_"
                               f"{tag(eps, N, n_nodes, T)}.pickle")


def network():
    # u(p, x) of the network 4 x 20 for the parameter vectors of the frames
    forward = make_forward_re_im(2, HIDDEN, jnp.tanh, DEPTH)[0]
    return lambda p, x: forward(jnp.array(p).ravel(), x)[0]


def run(eps, N, n_nodes=10, n_frames=10, T=T_END):
    # runs with T != T_END (e.g. T = 2, frames every 0.05) go to RESULTS_LONG
    forward, param_count = make_forward_re_im(2, HIDDEN, jnp.tanh, DEPTH)
    batched = make_laplacian_jacobian_re_im(2, HIDDEN, DEPTH)
    # the u_0 fit of the slit (cached): u_0 ~ exp(-40) at the walls, so the same fit serves here
    params = initial_params(forward, param_count, HIDDEN, 200, name="tanh_re_im", batched=batched)
    xx, w, xb, wb, tangent = quadrature(n_nodes)
    integrator = ThetaSchroedingerNN2D(params, forward, eps, 10, alpha=1.0, damping=1.0, recompute_jacobian=True,
                                       batched=batched, quadrature=(xx, w, xb, wb, tangent))
    print(f"smooth slit: network {DEPTH} x {HIDDEN}, {param_count} parameters; {integrator.xx.shape[1]} nodes in "
          f"Omega (padded), {xb.shape[1]} on Gamma; eps = {eps}, N = {N}, T = {T}", flush=True)
    start = time.time()
    saved = integrator.integrate(N, T, save_frames=n_frames)
    runtime = time.time() - start
    frames = [np.asarray(params)] + [np.asarray(p) for p in saved]
    with open(frames_file(eps, N, n_nodes, T), "wb") as f:
        pickle.dump(frames, f)
    ts = [T * i / n_frames for i in range(n_frames + 1)]
    norms, boundary = [], []
    for p in frames:
        q = jnp.array(p).ravel()
        finite = bool(np.all(np.isfinite(p)))
        norms.append(float(jnp.sqrt(jnp.sum(w[:, 0] * jnp.abs(forward(q, xx)[0]) ** 2))) if finite else np.nan)
        boundary.append(float(jnp.sqrt(jnp.sum(wb[:, 0] * jnp.abs(forward(q, xb)[0]) ** 2))) if finite else np.nan)
    print(f"integration: {runtime:.1f} s", flush=True)
    error = errors(frames, network(), T, n_frames)
    print(" t    | norm   | ||u||_Gamma | error     | FD reference error (estimate)", flush=True)
    for t, n, b, (e, r) in zip(ts, norms, boundary, error):
        print(f"{t:.2f} | {n:.4f} | {b:.2e}    | {e:.3e} | {r:.1e}", flush=True)
    metrics = {"tag": tag(eps, N, n_nodes, T), "eps": eps, "N": N, "n_nodes": n_nodes, "T": T, "t": ts,
               "norm": norms, "boundary_norm": boundary, "error": [e for e, _ in error],
               "fd_error": [r for _, r in error], "runtime": runtime, "gn_ratios": integrator.gn_ratios,
               "recomputed": integrator.recomputed}
    os.makedirs(FOLDER, exist_ok=True)
    with open(RESULTS if T == T_END else RESULTS_LONG, "a") as f:
        f.write(json.dumps(metrics) + "\n")
    return metrics


def run_problem(eps, N, problem, n_nodes=10, fit_steps=400, seed=0):
    # the network run for another problem (e.g. schroedinger_2d_smooth_slit_semiclassical): u_t = i (DIFFUSION Delta u
    # - scaled_potential u) up to problem.T_END, problem.N_FRAMES frames; u_0 fitted on the quadrature nodes by
    # Levenberg-Marquardt (cached); the frames to frames_file (tag with problem.NAME), no errors here
    forward, param_count = make_forward_re_im(2, HIDDEN, jnp.tanh, DEPTH)
    batched = make_laplacian_jacobian_re_im(2, HIDDEN, DEPTH)
    xx, w, xb, wb, tangent = quadrature(n_nodes)
    fit_file = os.path.join(CACHE, f"nn_smooth_slit{problem.NAME}_u0_hs{HIDDEN}_d{DEPTH}_q{n_nodes}_it{fit_steps}"
                                   f"_seed{seed}.pickle")
    if os.path.exists(fit_file):
        with open(fit_file, "rb") as f:
            params = pickle.load(f)
    else:  # the initialization of initial_params, then the fit
        h = HIDDEN
        scales = np.concatenate([np.ones(3 * h)] + [np.r_[np.full(h * h, 1 / np.sqrt(h)), np.ones(h)]
                                                     for _ in range(DEPTH - 1)]
                                + [np.full(2 * h, 1 / np.sqrt(h)), [1.0, 1.0]]).reshape(-1, 1)
        params = scales * jax.random.normal(jax.random.PRNGKey(seed), (param_count, 1), dtype=jnp.float64)
        params = fit_initial_condition_2d(forward, params, xx, w, problem.initial_condition, fit_steps, batched=batched)
        with open(fit_file, "wb") as f:
            pickle.dump(params, f)
    operator = (problem.DIFFUSION, lambda x: problem.scaled_potential(x[0], x[1]))
    integrator = ThetaSchroedingerNN2D(params, forward, eps, 10, alpha=1.0, damping=1.0, recompute_jacobian=True,
                                       batched=batched, quadrature=(xx, w, xb, wb, tangent), operator=operator)
    T, n_frames = problem.T_END, problem.N_FRAMES
    print(f"{problem.NAME}: network {DEPTH} x {HIDDEN}, {param_count} parameters; {integrator.xx.shape[1]} nodes in "
          f"Omega (padded), {xb.shape[1]} on Gamma; eps = {eps}, N = {N}, T = {T}", flush=True)
    start = time.time()
    saved = integrator.integrate(N, T, save_frames=n_frames)
    runtime = time.time() - start
    frames = [np.asarray(params)] + [np.asarray(p) for p in saved]
    with open(frames_file(eps, N, n_nodes, T, problem), "wb") as f:
        pickle.dump(frames, f)
    print(f"integration: {runtime:.1f} s", flush=True)
    return frames, runtime


def wall_distance(X, Y, axis, sign, h, bounds=BOX):
    # distance (<= h) from the points (X, Y) of Omega to Gamma along the axis in direction sign
    x0, x1, y0, y1 = bounds
    d = np.full(X.shape, h)
    if SHAPE == "rect":  # walls |x| <= R, |y| >= A
        if axis == 0:
            d = np.minimum(d, x1 - X if sign > 0 else X - x0)
            hit = (np.abs(Y) >= A) & ((X < -R) if sign > 0 else (X > R))
            return np.where(hit, np.minimum(d, np.abs((-R if sign > 0 else R) - X)), d)
        d = np.minimum(d, y1 - Y if sign > 0 else Y - y0)
        hit = (np.abs(X) <= R) & (np.abs(Y) < A)
        return np.where(hit, np.minimum(d, np.abs((A if sign > 0 else -A) - Y)), d)
    if axis == 0:
        d = np.minimum(d, x1 - X if sign > 0 else X - x0)
        # walls: |x| <= w(y) with w = R for |y| >= YC and the caps below
        half = np.where(np.abs(Y) >= YC, R, np.sqrt(np.maximum(R ** 2 - (np.abs(Y) - YC) ** 2, 0)))
        has_wall = (np.abs(Y) >= YC) | (np.abs(np.abs(Y) - YC) < R)
        face = -half if sign > 0 else half  # the face the ray hits first (x < -w going right, x > w going left)
        hit = has_wall & ((X < -half) if sign > 0 else (X > half))
        d = np.where(hit, np.minimum(d, np.abs(face - X)), d)
    else:
        d = np.minimum(d, y1 - Y if sign > 0 else Y - y0)
        # walls in |x| <= R start at |y| = YC - sqrt(R^2 - x^2)
        start = YC - np.sqrt(np.maximum(R ** 2 - X ** 2, 0))
        target = start if sign > 0 else -start
        hit = (np.abs(X) <= R) & ((Y < target) if sign > 0 else (Y > target))
        d = np.where(hit, np.minimum(d, np.abs(target - Y)), d)
    return d


def fd_reference(h, T=T_END, n_frames=10, pad=0.0, problem=None):
    # Crank-Nicolson (time step 1/1000) for i u_t = -Delta u on Omega with homogeneous Dirichlet bc; 5-point
    # Laplacian with the Shortley-Weller stencil next to Gamma (second order at the curved walls). Returns the
    # grid and the frames at T i / n_frames (0 outside Omega); cached. pad > 0: the whole-space problem (no box, the
    # walls unbounded in y) instead: the box padded by pad on every side, an absorbing layer i u_t = -Delta u - i V u
    # with V = CAP_STRENGTH (distance to the box / pad)^2 outside the box, the frames cropped to the box.
    # problem (e.g. schroedinger_2d_smooth_slit_semiclassical): u_t = i problem.DIFFUSION Delta u
    # - i problem.scaled_potential(x, y) u with u_0 = problem.initial_condition and the time step problem.DT instead,
    # on problem.BOX; Crank-Nicolson solved by sparse LU, or by BiCGSTAB for >= 1.5e6 unknowns (close to the
    # identity for small DIFFUSION)
    import scipy.sparse
    import scipy.sparse.linalg
    from schroedinger_2d_slit_nn import initial_condition
    if problem is not None:
        initial_condition = problem.initial_condition
    file = os.path.join(CACHE, f"fd_smooth_slit{'' if problem is None else problem.NAME}{shape_tag()}_R{R}_h{h}_T{T}"
                               f"{'' if n_frames == 10 else f'_f{n_frames}'}"
                               f"{f'_pad{pad:g}_cap{CAP_STRENGTH:g}' if pad else ''}.pickle")
    if os.path.exists(file):
        with open(file, "rb") as f:
            return pickle.load(f)
    box_ = BOX if problem is None else problem.BOX
    x0, x1, y0, y1 = bounds = (box_[0] - pad, box_[1] + pad, box_[2] - pad, box_[3] + pad)
    gx = np.linspace(x0, x1, int(round((x1 - x0) / h)) + 1)
    gy = np.linspace(y0, y1, int(round((y1 - y0) / h)) + 1)
    X, Y = np.meshgrid(gx, gy, indexing="ij")
    interior = inside(X, Y) & (X > x0) & (X < x1) & (Y > y0) & (Y < y1)
    # strictly inside: points on the faces (|x| = R) count as wall
    interior &= ~((np.abs(np.abs(X) - R) < 1e-12) & (np.abs(Y) >= YC))
    index = -np.ones(X.shape, dtype=int)
    index[interior] = np.arange(interior.sum())
    Xi, Yi = X[interior], Y[interior]
    rows, cols, vals = [], [], []
    ii = index[interior]
    diag = np.zeros(len(ii))
    for axis in (0, 1):
        dm, dp = (wall_distance(Xi, Yi, axis, -1, h, bounds), wall_distance(Xi, Yi, axis, 1, h, bounds))
        diag -= 2 / (dm * dp)
        for sign, d, other in ((-1, dm, dp), (1, dp, dm)):
            I, J = np.nonzero(interior)
            nb = index[I + (sign if axis == 0 else 0), J + (sign if axis == 1 else 0)]
            # the grid neighbour if it is in Omega, else Gamma (boundary value 0) at the distance d
            neighbour = (d >= h - 1e-12) & (nb >= 0)
            rows.append(ii[neighbour]), cols.append(nb[neighbour]), vals.append((2 / (d * (d + other)))[neighbour])
    rows.append(ii), cols.append(ii), vals.append(diag)
    L = scipy.sparse.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                                shape=(len(ii), len(ii)))
    steps = int(round(1000 * T)) if problem is None else int(round(T / problem.DT))
    dt = T / steps
    eye = scipy.sparse.identity(len(ii), format="csc")
    outside = np.hypot(np.maximum(np.maximum(box_[0] - Xi, Xi - box_[1]), 0),
                       np.maximum(np.maximum(box_[2] - Yi, Yi - box_[3]), 0))
    M = 1j * L - scipy.sparse.diags(CAP_STRENGTH * (outside / pad) ** 2 if pad else np.zeros(len(ii)))
    if problem is not None:
        M = 1j * problem.DIFFUSION * L - scipy.sparse.diags(1j * problem.scaled_potential(Xi, Yi)
                                                            + (CAP_STRENGTH * (outside / pad) ** 2 if pad else 0))
    implicit, explicit = (eye - 0.5 * dt * M).tocsr(), (eye + 0.5 * dt * M).tocsr()
    if problem is None or len(ii) < 1.5e6:
        lu = scipy.sparse.linalg.splu(implicit.tocsc())
        solve = lu.solve
    else:
        def solve(b):
            x, info = scipy.sparse.linalg.bicgstab(implicit, b, x0=b, rtol=1e-12, atol=0.0)
            assert info == 0
            return x
    u = np.asarray(initial_condition(np.stack([Xi, Yi])))
    frames = []

    crop = (slice(int(round(pad / h)), len(gx) - int(round(pad / h))),
            slice(int(round(pad / h)), len(gy) - int(round(pad / h))))

    def full(v):
        out = np.zeros(X.shape, dtype=complex)
        out[interior] = v
        return out[crop]

    frames.append(full(u))
    for k in range(steps):
        u = solve(explicit @ u)
        if (k + 1) % (steps // n_frames) == 0:
            frames.append(full(u))
    gx, gy = gx[crop[0]], gy[crop[1]]
    with open(file, "wb") as f:
        pickle.dump((gx, gy, frames), f)
    return gx, gy, frames


def fd_extrapolated(T=T_END, n_frames=10, h=0.0125, pad=0.0, problem=None):
    # the Richardson extrapolations (4 u_h - u_2h)/3 on the grid 2h and the estimates of their errors (difference
    # to the extrapolation from 2h and 4h) at the frames
    fine, (gx, gy, mid), coarse = (fd_reference(h, T, n_frames, pad, problem)[2],
                                   fd_reference(2 * h, T, n_frames, pad, problem),
                                   fd_reference(4 * h, T, n_frames, pad, problem)[2])
    references = [(4 * a[::2, ::2] - b) / 3 for a, b in zip(fine, mid)]
    estimates = [float(np.sqrt(np.sum(np.abs(r[::2, ::2] - (4 * b[::2, ::2] - c) / 3) ** 2)) * 4 * h)
                 for r, b, c in zip(references, mid, coarse)]
    return gx, gy, references, estimates


def errors(frames, evaluate, T=T_END, n_frames=10, h=0.0125, pad=0.0, problem=None):
    # L2 errors of u = evaluate(p, x) at the frames against the extrapolated FD reference (grid sums over the grid
    # 2h), and the estimates of the reference errors
    gx, gy, references, estimates = fd_extrapolated(T, n_frames, h, pad, problem)
    X, Y = np.meshgrid(gx, gy, indexing="ij")
    mask = inside(X, Y)
    pts = jnp.array(np.stack([X.ravel(), Y.ravel()]))
    out = []
    for p, reference, estimate in zip(frames, references, estimates):
        if np.all(np.isfinite(p)):
            u = np.where(mask, np.asarray(evaluate(p, pts)).reshape(X.shape), 0)
            out.append((float(np.sqrt(np.sum(np.abs(u - reference) ** 2)) * 2 * h), estimate))
        else:
            out.append((float("nan"), estimate))
    return out


def solution_plot(frames, evaluate, name, T=T_END, n_frames=10, shown=(0, 5, 10), title=None, overlay=None,
                  folder=FOLDER, h=0.0125, pad=0.0, problem=None):
    # |u_n|^2, the extrapolated FD reference |u_FD|^2 (same scale) and |u_n - u_FD|^2 (log scale) at the frames
    # shown, walls in gray; the L2 error against the FD reference in the titles; overlay(ax, frame) draws on the
    # |u_n|^2 panels (e.g. the centers of wave packets); h, pad, problem: the FD reference (fd_extrapolated)
    plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.size": 12,
                         "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}"})
    gx, gy, references, estimates = fd_extrapolated(T, n_frames, h, pad, problem)
    X, Y = np.meshgrid(gx, gy, indexing="ij")
    mask = inside(X, Y)
    pts = jnp.array(np.stack([X.ravel(), Y.ravel()]))
    h = gx[1] - gx[0]
    u = [np.where(mask, np.asarray(evaluate(frames[f], pts)).reshape(X.shape), 0) for f in shown]
    density = [np.where(mask, np.abs(v) ** 2, np.nan) for v in u]
    fd = [np.where(mask, np.abs(references[f]) ** 2, np.nan) for f in shown]
    error = [np.where(mask, np.abs(v - references[f]) ** 2, np.nan) for v, f in zip(u, shown)]
    # fixed color scales for all times (and all runs): from the reference only, max |u_FD|^2 over all its frames;
    # larger values of the approximation saturate (colorbar arrows)
    vmax = max(np.nanmax(np.where(mask, np.abs(r) ** 2, np.nan)) for r in references)
    emax = vmax
    fig, axes = plt.subplots(3, len(shown), figsize=(5.2 * len(shown), 12.5), sharex=True, sharey=True)
    for j, f in enumerate(shown):
        t = T * f / n_frames
        l2 = np.sqrt(np.nansum(error[j])) * h
        for i, (values, label, style) in enumerate([
                (np.minimum(density[j], vmax), r"$|u_n|^2$", dict(cmap="viridis", vmin=0, vmax=vmax)),
                (fd[j], r"$|u_{\mathrm{FD}}|^2$", dict(cmap="viridis", vmin=0, vmax=vmax)),
                (np.clip(error[j], emax * 1e-6, emax), rf"$|u_n - u_{{\mathrm{{FD}}}}|^2$, $L^2$ error {l2:.1e}",
                 dict(cmap="magma", norm=plt.matplotlib.colors.LogNorm(emax * 1e-6, emax)))]):
            ax = axes[i, j]
            ax.set_facecolor("0.55")  # the walls (masked values)
            im = ax.pcolormesh(gx, gy, values.T, shading="auto", rasterized=True, **style)
            ax.set_aspect("equal")
            ax.set_title(rf"{label}, $t = {t:g}$")
            if j == len(shown) - 1:
                fig.colorbar(im, ax=axes[i, :], shrink=0.85, pad=0.02, extend="max" if i < 2 else "both")
        if overlay is not None:
            overlay(axes[0, j], frames[f])
            axes[0, j].set_xlim(gx[0], gx[-1]), axes[0, j].set_ylim(gy[0], gy[-1])
        axes[-1, j].set_xlabel("$x$")
    for i in range(3):
        axes[i, 0].set_ylabel("$y$")
    if title:
        fig.suptitle(title)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(folder, f"{name}.{ext}"), dpi=110, bbox_inches="tight")
    plt.close(fig)


def best_solution_plot(results_file, evaluate, frames_of, name, label, overlay=None, folder=FOLDER, T=T_END,
                       n_frames=10, shown=(0, 5, 10), problem=None):
    # solution_plot of the run with the smallest error at T so far (overwritten after every run)
    runs = [json.loads(line) for line in open(results_file)] if os.path.exists(results_file) else []
    runs = [r for r in runs if "error" in r and np.isfinite(r["error"][-1])]
    if not runs:
        return
    best = min(runs, key=lambda r: r["error"][-1])
    with open(frames_of(best), "rb") as f:
        frames = pickle.load(f)
    solution_plot(frames, evaluate, name, title=rf"{label}, best run so far: $N = {best['N']}$, "
                                                rf"$\varepsilon = {best['eps']:g}$, error at $T$: {best['error'][-1]:.2e}",
                  overlay=overlay, folder=folder, T=T, n_frames=n_frames, shown=shown, problem=problem)


def plots(n_nodes=5):
    label = rf"network ${DEPTH} \times {HIDDEN}$, ${n_nodes} \times {n_nodes}$ nodes per panel"
    box.plots(n_nodes, RESULTS, f"convergence_smooth_slit_q{n_nodes}", label, folder=FOLDER,
              title=rf"2D Schr\"odinger, smooth slit (walls $|x| \le {R:g}$, round ends), Gaussian pulse")
    runs = os.path.join(FOLDER, f"results_smooth_slit_q{n_nodes}.jsonl")
    with open(runs, "w") as f:  # the runs of this quadrature (for best_solution_plot)
        f.writelines(line for line in open(RESULTS) if json.loads(line)["n_nodes"] == n_nodes)
    best_solution_plot(runs, network(), lambda r: frames_file(r["eps"], r["N"], n_nodes),
                       f"solution_smooth_slit_best_q{n_nodes}", label)


def long_plot(eps, N, n_nodes=5, T=2.0, n_frames=40):
    # the run up to T = 2: solution and FD error at t = 0, 0.5, ..., 2
    with open(frames_file(eps, N, n_nodes, T), "rb") as f:
        frames = pickle.load(f)
    solution_plot(frames, network(), f"solution_smooth_slit_{tag(eps, N, n_nodes, T)}", T, n_frames,
                  shown=tuple(range(0, n_frames + 1, n_frames // 4)))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(float(sys.argv[2]), int(sys.argv[3]), *[int(a) for a in sys.argv[4:5]])
    elif sys.argv[1] == "long":  # run eps N n_nodes up to T = 2, frames every 0.05, and plot
        eps, N, n_nodes = float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
        run(eps, N, n_nodes, n_frames=40, T=2.0)
        long_plot(eps, N, n_nodes)
    elif sys.argv[1] == "plot":
        plots(*[int(a) for a in sys.argv[2:3]])
    else:  # solution eps N [n_nodes]
        eps, N, n_nodes = float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 10
        with open(frames_file(eps, N, n_nodes), "rb") as f:
            frames = pickle.load(f)
        solution_plot(frames, network(), f"solution_smooth_slit_{tag(eps, N, n_nodes)}")
