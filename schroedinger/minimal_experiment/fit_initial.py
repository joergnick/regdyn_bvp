import os
import pickle
import sys

import jax
from jax import jit, vmap, numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

import problem
import gauss_packets as g

# Gauss-Newton fit of the 99 packets of amplitude 0 (problem.LAYOUT, without packet 0) and CENTER more around the
# center of u_0 (x = q(T0), y = 0, +-0.8, +-1.6, ..., wave vector of u_0, amplitude 0) to u_0 = exact_free(T0) in
# L2(R^2) (closed-form integrals; u_0 is itself one Gaussian packet): python fit_initial.py [ITERATIONS [CENTER
# [DAMPED]]]; all parameters free. DAMPED 0: the step (J^H J + mu I) dw = -J^H r with mu = 1e-10 mean(diag) (J^H J is
# singular for packets of amplitude 0: only their coefficients have derivatives); DAMPED 1 (default):
# Levenberg-Marquardt (J^H J + mu diag(J^H J)) dw = -J^H r, a step only if the error decreases (then mu / 3, else
# mu * 3 and again). Plots |u_k|^2 with the centers and |u_k - u_0|^2 of the start and the iterates ->
# plots/fit_initial_<LAYOUT>_t0<T0>_deg<DEG>[_c<CENTER>][_lm].png; the iterates to CACHE.
ITERATIONS = int(sys.argv[1]) if len(sys.argv) > 1 else 10
CENTER = int(sys.argv[2]) if len(sys.argv) > 2 else 0
DAMPED = int(sys.argv[3]) if len(sys.argv) > 3 else 1
W_all = np.asarray(g.initial_value()[0]).reshape(g.K_MAX, g.P_PACKET)
target = jnp.array(W_all[0])  # packet 0 = u_0 (exact)
q = problem.Q0[0] * np.cos(problem.OMEGA * problem.T0)
k0 = -problem.Q0[0] * problem.OMEGA * np.sin(problem.OMEGA * problem.T0) / problem.DELTA
ys = [0.8 * ((j + 1) // 2) * (-1) ** j for j in range(CENTER)]  # 0, 0.8, -0.8, 1.6, -1.6, ...
extra = [g.pack_packet([np.sqrt(g.ALPHA_EXTRA - g.RHO)] * 2, [q - g.CX, y], [0.0, 0.0], [1j * k0, 0j], 0,
                       np.zeros(g.NB)) for y in ys]
start = jnp.array(np.vstack([W_all[1:]] + ([np.array(extra)] if extra else [])))
K = start.shape[0]
RHOS = np.full(K, g.RHO)
n = K * g.P_PACKET


@jit
def parts(v):
    # ||u_v - u_0||^2, Re(J^H J), Re(J^H r)
    U, _, dU, _, qx, qy = vmap(g.tangents)(v.reshape(K, g.P_PACKET), RHOS)
    qxt, qyt = g.exponents(target, g.RHO)
    e = (jnp.concatenate([qx, qxt[None]]), jnp.concatenate([qy, qyt[None]]))
    Hx, Hy = g.hankel_r2(*g.pair_form(e[0], e[0])), g.hankel_r2(*g.pair_form(e[1], e[1]))
    F = jnp.concatenate([U[:, None], -g.polynomial(target)[None, None]])
    err2 = g.re_separable(F, F, Hx, Hy).sum()
    G = g.re_separable(dU, dU, Hx[:K, :K], Hy[:K, :K]).reshape(n, n)
    rhs = g.re_separable(dU, F, Hx[:K], Hy[:K]).sum(axis=(2, 3)).ravel()
    return err2, G, rhs


name = (("" if problem.GEOMETRY == "slit" else f"{problem.GEOMETRY}_") + ("" if problem.DELTA == 0.1 else f"d{problem.DELTA:g}_") + f"fit_initial_{problem.LAYOUT}_t0{problem.T0:g}_deg{g.DEG}" + (f"_c{CENTER}" if CENTER else "")
        + ("_lm" if DAMPED else "") + ("" if ITERATIONS == 10 else f"_it{ITERATIONS}"))
CLIP = float(os.environ.get("FIT_CLIP", 0))  # > 0: after each step, parameters with |.| > CLIP scaled back to CLIP
CLIP_WHAT = os.environ.get("FIT_CLIP_WHAT", "coef")  # coef: the complex coefficients c; all: every parameter (real a, b,
# g clipped, complex p, zeta, c by their modulus)
ZETA_MAX = float(os.environ.get("FIT_ZETA_MAX", "inf"))  # after each step the log amplitude at the peak of each
# Gaussian, Re zeta + sum_k (Re p_k)^2 / (4 Re alpha_k), <= ZETA_MAX (by lowering Re zeta)
DECAY_MIN = float(os.environ.get("FIT_DECAY_MIN", 0))  # after each step the decays a^2 + RHO >= DECAY_MIN
K_BAND = float(os.environ.get("FIT_K_BAND", 0))  # > 0: all packets start with the wave vector (k0, 0) of u_0, and
# after each step Im p_x in [k0 - K_BAND, k0 + K_BAND], Im p_y in [-K_BAND, K_BAND]
if CLIP or K_BAND:
    name += f"_clip{CLIP:g}{CLIP_WHAT}" + ("" if ZETA_MAX == np.inf else f"_zeta{ZETA_MAX:g}") + (
        f"_decay{DECAY_MIN:g}" if DECAY_MIN else "") + (f"_kband{K_BAND:g}" if K_BAND else "")
if K_BAND:  # the start: the wave vector of u_0 for all packets
    W0 = np.asarray(start).reshape(K, g.P_PACKET).copy()
    W0[:, g.N_REAL + g.NZ:g.N_REAL + g.NZ + 2] = [k0, 0.0]
    start = jnp.array(W0)


def clip(v):
    W = np.asarray(v).reshape(K, g.P_PACKET).copy()
    r, i = slice(g.N_REAL, g.N_REAL + g.NZ), slice(g.N_REAL + g.NZ, g.P_PACKET)
    z = W[:, r] + 1j * W[:, i]
    cols = np.arange(g.NZ) >= (3 if CLIP_WHAT == "coef" else 0)
    big = (np.abs(z) > CLIP) & cols
    z[big] *= CLIP / np.abs(z[big])
    W[:, r], W[:, i] = z.real, z.imag
    if CLIP_WHAT == "all":
        W[:, :g.N_REAL] = np.clip(W[:, :g.N_REAL], -CLIP, CLIP)
    n = int(big.sum())
    if DECAY_MIN:
        a = W[:, 0:2]
        low = a ** 2 + g.RHO < DECAY_MIN
        n += int(low.sum())
        W[:, 0:2] = np.where(low, np.where(a < 0, -1.0, 1.0) * np.sqrt(DECAY_MIN - g.RHO), a)
    if K_BAND:
        n += int((np.abs(W[:, g.N_REAL + g.NZ] - k0) > K_BAND).sum() + (np.abs(W[:, g.N_REAL + g.NZ + 1]) > K_BAND).sum())
        W[:, g.N_REAL + g.NZ] = np.clip(W[:, g.N_REAL + g.NZ], k0 - K_BAND, k0 + K_BAND)
        W[:, g.N_REAL + g.NZ + 1] = np.clip(W[:, g.N_REAL + g.NZ + 1], -K_BAND, K_BAND)
    # the log amplitude at the peak of the Gaussian: Re zeta + sum_k (Re p_k)^2 / (4 Re alpha_k) <= ZETA_MAX
    peak = W[:, g.N_REAL + 2] + np.sum(W[:, g.N_REAL:g.N_REAL + 2] ** 2 / (4 * (W[:, 0:2] ** 2 + g.RHO)), axis=1)
    over = peak > ZETA_MAX
    n += int(over.sum())
    W[over, g.N_REAL + 2] -= peak[over] - ZETA_MAX
    return jnp.array(W.ravel()), n


SHOW_EVERY = int(os.environ.get("FIT_SHOW_EVERY", 0))  # > 0: plot the start and every SHOW_EVERY-th iterate
cached = os.path.join(problem.CACHE, name + ".pickle")
if os.environ.get("FIT_PLOT_ONLY") and os.path.exists(cached):  # the iterates of an earlier fit
    with open(cached, "rb") as f:
        data = pickle.load(f)
    iterates, errors = [jnp.array(v) for v in data["iterates"]], data["errors"]
    ITERATIONS = 0
else:
    iterates = None
iterates = iterates or [start.ravel()]
err2, G, rhs = parts(iterates[-1])
if len(iterates) == 1:
    errors = [float(jnp.sqrt(jnp.maximum(err2, 0)))]
    print(f"start: L2(R^2) error {errors[-1]:.3e}", flush=True)
mu = 1e-3
for k in range(1, ITERATIONS + 1):
    def project(v):  # the bounds (CLIP, ZETA_MAX, DECAY_MIN, K_BAND) after a step
        return clip(v) if CLIP or K_BAND else (v, 0)
    if not DAMPED:
        dv = jnp.linalg.solve(G + 1e-10 * jnp.mean(jnp.diag(G)) * jnp.eye(n), -rhs)
        v_new, clipped = project(iterates[-1] + dv)
        new = parts(v_new)
    else:
        d = jnp.diag(G)
        for _ in range(30):  # mu up until the error (after the projection) decreases
            dv = jnp.linalg.solve(G + mu * jnp.diag(d + 1e-12 * jnp.max(d)), -rhs)
            v_new, clipped = project(iterates[-1] + dv)
            new = parts(v_new)
            if new[0] < err2:
                mu = max(mu / 3, 1e-12)
                break
            mu *= 3
    iterates.append(v_new)
    err2, G, rhs = new
    errors.append(float(jnp.sqrt(jnp.maximum(err2, 0))))
    print(f"iteration {k}: L2(R^2) error {errors[-1]:.3e}" + (f" (mu {mu:.1e})" if DAMPED else "")
          + (f", {clipped} parameters scaled back" if CLIP or K_BAND else ""), flush=True)
os.makedirs(problem.CACHE, exist_ok=True)
with open(os.path.join(problem.CACHE, name + ".pickle"), "wb") as f:
    pickle.dump({"iterates": [np.asarray(v) for v in iterates], "errors": errors}, f)

# ---------------------------------------------------------------- plot
h = 0.02
gx, gy = np.arange(-3.0, 2.5 + h / 2, h), np.arange(-3.0, 3.0 + h / 2, h)
X, Y = np.meshgrid(gx, gy, indexing="ij")
mask = problem.inside(X, Y)
pts = np.stack([X.ravel(), Y.ravel()])
u0 = problem.exact_free(X, Y, problem.T0)
zero = np.asarray(g.pack_packet([1.0, 1.0], [0.0, 0.0], [0.0, 0.0], [0j, 0j], 0, np.zeros(g.NB)))


def field(v):
    # g.evaluate takes K_MAX packets: in chunks of K_MAX (padded with packets of amplitude 0)
    W = np.asarray(v).reshape(K, g.P_PACKET)
    W = np.vstack([W, np.tile(zero, (-K % g.K_MAX, 1))])
    return sum(g.evaluate(np.concatenate([W[i:i + g.K_MAX].ravel(), np.ones(g.K_MAX)]), pts)
               for i in range(0, len(W), g.K_MAX)).reshape(X.shape)


def centers(v):
    W = np.asarray(v).reshape(K, g.P_PACKET)
    a, b, re_p = W[:, 0:2], W[:, 2:4], W[:, g.N_REAL:g.N_REAL + 2]
    return b + re_p / (2 * (a ** 2 + g.RHO)) + np.array([g.CX, 0.0])


shown = list(range(0, len(iterates), SHOW_EVERY)) if SHOW_EVERY else list(range(len(iterates))) if len(iterates) <= 11 else sorted({int(round(i)) for i in np.linspace(0, len(iterates) - 1, 11)})
panels = [("target Re $u_0$", u0, None)] + [(f"start" if k == 0 else f"iteration {k}", field(iterates[k]), iterates[k])
                                              for k in shown]
vmax = np.max(np.abs(u0))
cols = 4
rows = -(-len(panels) // cols)
fig, axes = plt.subplots(2 * rows, cols, figsize=(3.6 * cols, 3.3 * 2 * rows), sharex=True, sharey=True)
for i, (label, u, v) in enumerate(panels):
    r, c = divmod(i, cols)
    for j, (vals, style, title) in enumerate([
            (u.real, dict(cmap="RdBu_r", vmin=-vmax, vmax=vmax), label + ("" if v is None else
                                                                               f", error {errors[shown[i - 1]]:.2e}")),
            (np.maximum(np.abs(u - u0) ** 2, 1e-8), dict(cmap="magma", norm=plt.matplotlib.colors.LogNorm(1e-6, 1)),
             r"$|u_k - u_0|^2$")]):
        ax = axes[2 * r + j, c]
        ax.set_facecolor("0.55")
        ax.pcolormesh(gx, gy, np.where(mask, vals, np.nan).T, shading="auto", rasterized=True, **style)
        if v is not None and j == 0:
            cc = centers(v)
            ax.scatter(cc[:, 0], cc[:, 1], s=8, facecolors="none", edgecolors="r", linewidths=0.6)
        ax.set_xlim(gx[0], gx[-1]), ax.set_ylim(gy[0], gy[-1])
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=9)
for i in range(len(panels), rows * cols):
    r, c = divmod(i, cols)
    axes[2 * r, c].axis("off"), axes[2 * r + 1, c].axis("off")
fig.suptitle(("damped (Levenberg-Marquardt) " if DAMPED else "") + rf"Gauss-Newton fit of the {K} packets "
             + rf"({problem.LAYOUT} layout" + (f" + {CENTER} at the center of $u_0$" if CENTER else "")
             + rf", degree {g.DEG}, amplitude 0 at the start) "
             rf"to $u_0 = u(t = {problem.T0:g})$ in $L^2(\mathbb{{R}}^2)$; red: packet centers; $\|u_0\| = 1$"
             + (f"\nafter each step: |.| > {CLIP:g} scaled back to {CLIP:g} "
                f"({'the coefficients c' if CLIP_WHAT == 'coef' else 'all parameters'})" if CLIP < np.inf else "\nafter each step: "
                + ("" if ZETA_MAX == np.inf else rf", log peak amplitude Re $\zeta + \sum (\mathrm{{Re}}\, p)^2 / (4 \mathrm{{Re}}\, \alpha) \leq {ZETA_MAX:g}$")
                + (rf", decay $\geq {DECAY_MIN:g}$" if DECAY_MIN else "")
                + (rf", wave numbers $(k_0 \pm {K_BAND:.2g}, \pm {K_BAND:.2g})$, $k_0 = {k0:.1f}$" if K_BAND else "") if CLIP or K_BAND else ""))
fig.tight_layout()
os.makedirs(problem.PLOTS, exist_ok=True)
out = os.path.join(problem.PLOTS, name) + (f"_every{SHOW_EVERY}" if SHOW_EVERY else "") + ".png"
fig.savefig(out, dpi=85, bbox_inches="tight")
print(out)
