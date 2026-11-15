import json
import os.path
import pickle
import sys
import time

from gaussians import _moments_interval_series
from schroedinger_1d import FOLDER_2D
from schroedinger_2d_slit import X0 as PULSE_X, K_MOMENTUM, SIGMA
from schroedinger_2d_slit_nn import BOX, gauss_legendre_panels
from schroedinger_2d_smooth_slit_gauss import CX, S, WX, R, YC, Y_LO, Y_HI, phi
import schroedinger_2d_box as box
import schroedinger_2d_smooth_slit as slit
import schroedinger_2d_smooth_slit_semiclassical as semiclassical
import jax
from jax import jit, vmap, jacfwd, numpy as jnp
import numpy as np
from numpy.polynomial import chebyshev
from scipy.ndimage import gaussian_filter

jax.config.update("jax_enable_x64", True)

# Smooth slit with an adaptive number (<= K_MAX) of Gaussian wave packets times tensor Chebyshev polynomials of
# degree DEG = 3 (or of total degree DEG, POLY = "total") in xi = (x - CX)/S, eta = y/S:
#     u = sum_j sum_{m,n <= DEG} c_jmn T_m(xi) T_n(eta) exp(-alpha1 (x - b1)^2 + p1 (x - b1) + zeta)
#                                                  * exp(-alpha2 (y - b2)^2 + p2 (y - b2)),
# alpha = a^2 + RHO + i g (a, g real): every packet decays at least like exp(-RHO (x - b)^2), RHO = 1/2 (the first
# K_WIDE slots: RHO_WIDE, wide packets; the initial and new packets take the lowest free slots), and the complex
# width carries the spreading of a free Gaussian (chirp). Scheme of schroedinger_2d_smooth_slit_gauss (theta 1/2,
# damping 1, L2 + alpha H1 seminorm of (u - u_n)/tau on Gamma, 3/2 and 1/2 eps^2/tau^2 regularization) with GN_STEPS
# Gauss-Newton iterations, the Jacobian (and the factorization) recomputed every RECOMPUTE-th iteration (the residual
# every iteration), in its fast form: volume integrals over R^2 (closed-form Gaussian moments), the box
# is ignored and Gamma = the walls; the 1D moments on the straight faces by Gauss-Legendre (panels 0.25, 10 nodes),
# u and its tangential derivative at Gauss-Legendre nodes on the arcs. All K_MAX packets are always in the system
# (fixed shapes, one compilation); inactive packets are masked out (their parameters stay fixed).
# Adaptivity every ~N/50 steps, from the residual r = (u_n+1 - u_n)/tau - i (Delta u_n+1 + Delta u_n)/2 of the last
# step on a grid (h = 0.1) of Omega:
# - remove: a packet (active for >= 2 checks) with L2(R^2) norm < AMP_TOL; a packet whose L2(R^2) projection onto
#   the polynomials of its overlapping neighbours (with their Gaussians) has an error < MERGE_TOL is absorbed into
#   them (u changes by < MERGE_TOL)
# - merge: two close packets (overlap of their Gaussians >= OV_CLOSE) of low amplitude (both <= A_LOW times the
#   largest) are replaced by one packet fitted to their sum by Levenberg-Marquardt (closed-form L2(R^2) integrals),
#   if the L2 error is <= FIT_TOL
# - new packets get the momentum (refined around the FFT peak) and chirp (CHIRPS) that capture most of r locally
# - add: if ||r|| > R_TOL, a new packet (polynomial 0, i.e. u unchanged; width 1/2) at the maxima of the smoothed
#   points of the exterior of the walls drawn with probability proportional to the smoothed |r|^2 (up to
#   ADD_PER_CHECK), momentum = the peak of the windowed Fourier transform of r there, unless a packet with a similar
#   center and momentum exists; then the step is repeated (Gauss-Newton on all parameters, started at its result)
# ADAPT_PROBLEM=semi: the semiclassical problem of schroedinger_2d_smooth_slit_semiclassical instead (u_t = i A u with
# A = DIFFUSION Delta - V / DELTA, V quadratic, in place of A = Delta: A u of a packet is again a polynomial times its
# Gaussian, so all volume integrals stay closed-form over R^2), up to its T_END
# Geometry and volume integrals (the slit; the semiclassical problem keeps round / r2):
# - ADAPT_SHAPE = rect (default): walls |x| <= R, |y| >= A = SLIT/2 with square ends (Gamma: the faces x = -+R,
#   |y| >= A, and the ends y = +-A, |x| <= R); round: the smooth slit (semicircular caps of radius R)
# - ADAPT_VOLUME = exterior (default, rect only): volume integrals over the exterior domain R^2 minus the walls (the
#   equation is not imposed inside the walls), in closed form: int_R^2 - int_{|x| <= R} int_{|y| >= A}, with
#   int_{|y| >= A} = int_R - int_{-A}^{A}; the 1D moments over the intervals by the power series of the integrand on
#   sub-intervals of length <= SUB (as schroedinger_2d_smooth_slit_gauss.hankel); r2: over R^2 (the earlier runs)
# The adaptivity (prune, merge, fits) keeps L2(R^2) norms. Diagnostic: the mass of u inside the (infinite) walls.
# usage: python schroedinger_2d_smooth_slit_gauss_adaptive.py run eps N | long eps N (up to T = 2, N steps) | plot

PROBLEM = semiclassical if os.environ.get("ADAPT_PROBLEM", "") == "semi" else None  # None: the slit
SHAPE = os.environ.get("ADAPT_SHAPE", "rect" if PROBLEM is None else "round")
VOLUME = os.environ.get("ADAPT_VOLUME", "exterior" if PROBLEM is None else "r2")
assert SHAPE in ("round", "rect") and VOLUME in ("r2", "exterior")
assert not (VOLUME == "exterior" and SHAPE == "round"), "exterior integrals in closed form need ADAPT_SHAPE=rect"
slit.set_shape(SHAPE)
A_OPEN = slit.A  # the walls end at |y| = A_OPEN (rect)
GEOMETRY = "" if (SHAPE, VOLUME) == ("round", "r2") else f"_{SHAPE}_{VOLUME}"  # tags of the earlier runs unchanged
T_DEFAULT = slit.T_END if PROBLEM is None else PROBLEM.T_END
N_FRAMES = 10 if PROBLEM is None else PROBLEM.N_FRAMES
RHO = float(os.environ.get("ADAPT_RHO", 0.5))  # <= 2: the initial packet (width 2) must be exact
K_WIDE = int(os.environ.get("ADAPT_WIDE", 0))
RHO_WIDE = float(os.environ.get("ADAPT_RHO_WIDE", 0.1))
WIDE_DEG = int(os.environ.get("ADAPT_WIDE_DEG", -1))  # tensor degree of the wide slots (-1: the polynomials of all)
# setups for parameter studies via environment variables (defaults: the quick setup)
K_MAX = int(os.environ.get("ADAPT_K", 20))
GN_STEPS, RECOMPUTE = int(os.environ.get("ADAPT_GN", 5)), int(os.environ.get("ADAPT_RECOMPUTE", 2))
# linear solver of the Gauss-Newton systems: "chol" (Cholesky) or "svd" (SVD of the symmetric matrix, pseudo-inverse
# with the singular values below SVD_RCOND times the largest dropped)
SOLVER = os.environ.get("ADAPT_SOLVER", "chol")
SVD_RCOND = float(os.environ.get("ADAPT_SVD_RCOND", 1e-12))
# ADAPT_GUARD=1: a Gauss-Newton update that makes the parameters non-finite is discarded (the iterate is kept)
GUARD = int(os.environ.get("ADAPT_GUARD", 0))
DEG = int(os.environ.get("ADAPT_DEG", 3))
POLY = os.environ.get("ADAPT_POLY", "tensor")  # tensor: T_m(xi) T_n(eta), m, n <= DEG; total: m + n <= DEG
# groups of slots (count, decay, polynomials "tensor" | "total", degree), e.g. ADAPT_GROUPS = "5:0.1:tensor:3,
# 100:2:total:1"; default: K_WIDE slots (RHO_WIDE, tensor WIDE_DEG) and the others (RHO, POLY DEG)
GROUPS_SPEC = os.environ.get("ADAPT_GROUPS", "")
if GROUPS_SPEC:
    GROUPS = [(int(c), float(r), p, int(d)) for c, r, p, d in (g.split(":") for g in GROUPS_SPEC.split(","))]
    K_MAX = sum(g[0] for g in GROUPS)
else:
    GROUPS = [g for g in [(K_WIDE, RHO_WIDE, "tensor", WIDE_DEG) if WIDE_DEG >= 0 else (K_WIDE, RHO_WIDE, POLY, DEG),
                          (K_MAX - K_WIDE, RHO, POLY, DEG)] if g[0] > 0]
SLOT_GROUP = np.repeat(np.arange(len(GROUPS)), [g[0] for g in GROUPS])
ADD_START = sum(g[0] for g in GROUPS[:int(os.environ.get("ADAPT_ADD_GROUP", 0))])  # new packets: slots >= ADD_START
NC = max(g[3] for g in GROUPS) + 1
D = NC + 4  # monomial coefficients per variable: degree <= NC + 3 (parameter derivatives of the Laplacian)


def allowed(m, n, group):
    # T_m(xi) T_n(eta) in the polynomials of the group
    _, _, poly, deg = GROUPS[group]
    return m <= deg and n <= deg and (poly == "tensor" or m + n <= deg)


INDICES = [(m, n) for m in range(NC) for n in range(NC) if any(allowed(m, n, g) for g in range(len(GROUPS)))]
NB = len(INDICES)  # polynomial coefficients per packet (the union over the groups; the others stay 0)
N_REAL = 6  # a1, a2, b1, b2, g1, g2
NZ = 3 + NB  # complex: p1, p2, zeta, c
P_PACKET = N_REAL + 2 * NZ
N_PARAMS = K_MAX * P_PACKET
RHOS = np.array([GROUPS[g][1] for g in SLOT_GROUP])  # decay per slot
COEF_MASK = np.array([[allowed(m, n, g) for m, n in INDICES] for g in SLOT_GROUP])  # (K, NB)
FREE = np.concatenate([np.ones((K_MAX, N_REAL + 3), bool), COEF_MASK, np.ones((K_MAX, 3), bool), COEF_MASK], axis=1)
FREE_IDX = np.flatnonzero(FREE)  # the parameters Gauss-Newton solves for
REDUCED = not FREE.all()
HANKEL = np.add.outer(np.arange(D), np.arange(D))
CHEB = np.zeros((NC, D))  # CHEB[m, k]: coefficient of xi^k in T_m(xi)
for _m in range(NC):
    CHEB[_m, :_m + 1] = chebyshev.cheb2poly(np.eye(NC)[_m])
BASIS = np.stack([np.outer(CHEB[m], CHEB[n]) for m, n in INDICES])  # T_m(xi) T_n(eta), (m, n) in INDICES
if PROBLEM is not None:  # V / DELTA = VX(xi) + VY(eta) (quadratic, ascending coefficients)
    _s = np.array([-1.0, 0.0, 1.0])
    VX = jnp.array(np.polyfit(_s, PROBLEM.scaled_potential(CX + S * _s, 0.0), 2)[::-1])
    VY = jnp.array(np.polyfit(_s, PROBLEM.scaled_potential(CX, S * _s) - PROBLEM.scaled_potential(CX, 0.0), 2)[::-1])

# Gamma: the faces x = WX -+ R (Y_FACE <= |y| <= Y_HI) and the two arcs (round) or the two ends y = +-A (rect),
# the latter as point rules (xi, eta, tangent, weights) in ARCS
Y_FACE = YC if SHAPE == "round" else A_OPEN
# quadrature on Gamma (defaults: the runs so far): Gauss-Legendre with GAMMA_NODES nodes on panels of length
# <= GAMMA_PANEL; the faces up to |y| = GAMMA_YMAX (default Y_HI, the box); ADAPT_GAMMA_YMAX=inf (rect): the faces
# over all |y| >= A in closed form (the moments over R minus the opening, as for the wall volume)
GAMMA_NODES = int(os.environ.get("ADAPT_GAMMA_NODES", 10))
GAMMA_PANEL = float(os.environ.get("ADAPT_GAMMA_PANEL", 0.25))
GAMMA_YMAX = float(os.environ.get("ADAPT_GAMMA_YMAX", Y_HI))
FACES_CLOSED = bool(np.isinf(GAMMA_YMAX))
assert not (FACES_CLOSED and SHAPE == "round")
_faces = [gauss_legendre_panels([lo, hi], GAMMA_NODES, GAMMA_PANEL)
          for lo, hi in ((Y_FACE, min(GAMMA_YMAX, 1e3)), (-min(GAMMA_YMAX, 1e3), -Y_FACE))]
FACE_ETA, FACE_W = np.concatenate([g for g, _ in _faces]) / S, np.concatenate([w for _, w in _faces])
if SHAPE == "round":
    _phi, _w_phi = gauss_legendre_panels([-np.pi / 2, np.pi / 2], GAMMA_NODES, GAMMA_PANEL / R)
    ARCS = [((WX + R * np.sin(_phi)) / S, sign * (YC - R * np.cos(_phi)) / S, np.cos(_phi), sign * np.sin(_phi),
             R * _w_phi) for sign in (1.0, -1.0)]
else:
    _x, _w_x = gauss_legendre_panels([WX - R, WX + R], GAMMA_NODES, GAMMA_PANEL)
    ARCS = [(_x / S, np.full_like(_x, sign * A_OPEN / S), np.ones_like(_x), np.zeros_like(_x), _w_x)
            for sign in (1.0, -1.0)]
# sub-intervals of the closed-form interval moments: the walls in x, the opening in y
SUB, TERMS = float(os.environ.get("ADAPT_SUB", 0.25)), int(os.environ.get("ADAPT_TERMS", 60))


def _edges(lo, hi):
    return np.linspace(lo, hi, int(np.ceil((hi - lo) / SUB - 1e-9)) + 1)


EDGES_WALL, EDGES_OPEN = _edges(WX - R, WX + R), _edges(-A_OPEN, A_OPEN)
# tag of a non-default quadrature or SVD cutoff (appended to the setup names of the drivers)
QUAD_TAG = (("" if GAMMA_NODES == 10 else f"_gn{GAMMA_NODES}") + ("" if GAMMA_PANEL == 0.25 else f"_gp{GAMMA_PANEL:g}")
            + ("" if GAMMA_YMAX == Y_HI else f"_gy{GAMMA_YMAX:g}") + ("" if SUB == 0.25 else f"_sub{SUB:g}")
            + ("" if TERMS == 60 else f"_terms{TERMS}") + ("" if SVD_RCOND == 1e-12 else f"_rc{SVD_RCOND:g}"))

# adaptivity
GRID_H = float(os.environ.get("ADAPT_GRID_H", 0.1))  # residual grid (wave numbers up to pi / GRID_H)
GX = np.linspace(BOX[0], BOX[1], int(round((BOX[1] - BOX[0]) / GRID_H)) + 1)
GY = np.linspace(BOX[2], BOX[3], int(round((BOX[3] - BOX[2]) / GRID_H)) + 1)
_GXX, _GYY = np.meshgrid(GX, GY, indexing="ij")
GRID_MASK = slit.inside(_GXX, _GYY)
GRID_PTS = jnp.array(np.stack([_GXX.ravel(), _GYY.ravel()]))
CHECKS = 50  # adaptivity checks per run
RETRY = int(os.environ.get("ADAPT_RETRY", 0))  # step-size halvings allowed (see run)
RATIO_MAX = float(os.environ.get("ADAPT_RATIO_MAX", 0.9))  # failure: GN ratio above this (inf: only non-finite)
ADD_DROP = int(os.environ.get("ADAPT_ADD_DROP", 0))  # 1: a failed step after adding drops the new packets
FIXED = int(os.environ.get("ADAPT_FIXED", 0))  # 1: no adaptivity, all K_MAX packets from the start (see initial_value)
ALPHA_EXTRA = float(os.environ.get("ADAPT_ALPHA_EXTRA", 2.5))  # width of the extra initial packets (FIXED)
FIT_INIT = int(os.environ.get("ADAPT_FIT_INIT", 0))  # 1 (with FIXED): all K_MAX packets fitted to u_0 (fit_initial)
FIT_N = int(os.environ.get("ADAPT_FIT_N", 0))  # n > 0 (with FIXED): u_0 fitted by the first n packets (fit_in_phase),
# the others at PROBLEM.extra_packets with the amplitude EXTRA_AMP
EXTRA_AMP = float(os.environ.get("ADAPT_EXTRA_AMP", 1e-3))  # 0: polynomial 0 (excited only through c)
FIT_SPREAD = float(os.environ.get("ADAPT_FIT_SPREAD", 0.1))  # start of fit_in_phase: y offsets within +-FIT_SPREAD SIGMA_Y
INIT_FILE = os.environ.get("ADAPT_INIT_FILE", "")  # u_0 parameters (K_MAX, P_PACKET) from this pickle (FIXED)
FIT_REG = float(os.environ.get("ADAPT_FIT_REG", 1e-6))  # Tikhonov weight on the polynomial coefficients in fit_initial
REGROW = int(os.environ.get("ADAPT_REGROW", 0))  # > 0: tau doubled again after this many good intervals (to T / N)
R_TOL = float(os.environ.get("ADAPT_RTOL", 0.02))
MERGE_TOL = 1e-4
AMP_TOL = 1e-3
OVERLAP_MIN = 0.01  # neighbours: |<g_i, g_j>| / (|g_i| |g_j|) of the Gaussians
ADD_PER_CHECK = int(os.environ.get("ADAPT_ADD", 2))
SMOOTH = 0.25
ALPHA_NEW = float(os.environ.get("ADAPT_ALPHA", 2.0))
D_SIM, K_SIM = 0.5, 2.0  # a packet is similar if its center and momentum are this close
CHIRPS = (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0)  # candidate chirps of new packets
OV_CLOSE, A_LOW, FIT_TOL, MAX_FITS = 0.5, 0.2, 5e-4, 3  # merging two packets into one (collect)

FOLDER = os.path.join(FOLDER_2D, "adaptive") if PROBLEM is None else PROBLEM.FOLDER
SETUP = (("G" + "_".join(f"{c}r{r:g}{p[:3]}{d}" for c, r, p, d in GROUPS) if GROUPS_SPEC else
          f"K{K_MAX}_deg{DEG}" + ("" if POLY == "tensor" else "total")) + f"_GN{GN_STEPS}_rec{RECOMPUTE}"
         + ("" if ADD_PER_CHECK == 2 else f"_add{ADD_PER_CHECK}") + ("" if R_TOL == 0.02 else f"_rtol{R_TOL:g}")
         + ("" if ALPHA_NEW == 2.0 else f"_anew{ALPHA_NEW:g}") + ("" if RHO == 0.5 else f"_rho{RHO:g}")
         + (f"_retry{RETRY}" if RETRY else "") + (f"_addfrom{ADD_START}" if ADD_START else "")
         + ("_init" if INIT_FILE else "") + ("" if GRID_H == 0.1 else f"_gh{GRID_H:g}")
         + ("_fixed" + ("" if PROBLEM is None or PROBLEM.LAYOUT == "grid" else "_" + PROBLEM.LAYOUT) if FIXED else "")
         + (f"_fitn{FIT_N}_amp{EXTRA_AMP:g}" + ("" if FIT_SPREAD == 0.1 else f"_spread{FIT_SPREAD:g}") if FIT_N else "")
         + (f"_fit{FIT_REG:g}" if FIT_INIT else (f"_aex{ALPHA_EXTRA:g}" if FIXED else "")) + ("_drop" if ADD_DROP else "") + (f"_regrow{REGROW}" if REGROW else "") + ("" if RATIO_MAX == 0.9 else f"_rmax{RATIO_MAX:g}")
         + ("" if GROUPS_SPEC else (f"_wide{K_WIDE}rho{RHO_WIDE:g}" if K_WIDE else "")
            + (f"deg{WIDE_DEG}" if K_WIDE and WIDE_DEG >= 0 else "")) + GEOMETRY)
RESULTS = os.path.join(FOLDER, f"results_smooth_slit_gauss_adaptive_{SETUP}.jsonl")
RESULTS_LONG = os.path.join(FOLDER, f"results_long_smooth_slit_gauss_adaptive_{SETUP}.jsonl")  # T != T_DEFAULT
LABEL = (r"adaptive Gaussians $\times$ polynomials, " + ", ".join(
    rf"$\le {c}$ with decay $\ge {r:g}$, {p} degree ${d}$" for c, r, p, d in GROUPS)
    + (r", analytic integrals over $\mathbb{R}^2$" if VOLUME == "r2" else
       r", analytic integrals over $\mathbb{R}^2$ minus the walls")
    + ("" if SHAPE == "round" else r", square wall ends")
    + ("" if PROBLEM is None else rf", semiclassical $\delta = {PROBLEM.DELTA:g}$, harmonic potential"))


# ---------------------------------------------------------------- the ansatz

def pack_packet(a, b, g, p, zeta, c):
    # parameter vector of one packet: a, b, g (2,) real (b in shifted coordinates), p (2,) complex, c (NB,)
    z = np.concatenate([np.asarray(p, complex), [zeta], np.asarray(c, complex).ravel()])
    return np.concatenate([a, b, g, z.real, z.imag])


INACTIVE = pack_packet([1.0, 1.0], [0.0, 0.0], [0.0, 0.0], [0, 0], 0, np.zeros(NB))


def unpack(w):
    z = w[N_REAL:N_REAL + NZ] + 1j * w[N_REAL + NZ:]
    return w[0:2], w[2:4], w[4:6], z[0:2], z[2], z[3:]


def exponents(w, rho):
    # xi- and eta-coefficients (ascending, (3,)) of the exponent of one packet with the decay rho
    a, b, g, p, zeta, _ = unpack(w)
    al = a ** 2 + rho + 1j * g
    qx = jnp.stack([-al[0] * b[0] ** 2 - p[0] * b[0] + zeta, (2 * al[0] * b[0] + p[0]) * S, -al[0] * S ** 2])
    qy = jnp.stack([-al[1] * b[1] ** 2 - p[1] * b[1] + 0j, (2 * al[1] * b[1] + p[1]) * S, -al[1] * S ** 2])
    return qx, qy


def polynomial(w):
    return jnp.tensordot(unpack(w)[5], BASIS, 1)  # (D, D)


def shift(T, k, axis):
    if k == 0:
        return T
    pad = [(0, 0)] * T.ndim
    pad[axis] = (k, 0)
    return jax.lax.slice_in_dim(jnp.pad(T, pad), 0, D, axis=axis)


def mul(T, q, axis):
    # T times the polynomial q (..., n) in the variable of axis (-2: xi, -1: eta), truncated at degree D - 1
    return sum(q[..., k, None, None] * shift(T, k, axis) for k in range(q.shape[-1]))


def der(T, axis):
    n = jnp.arange(1, D).reshape((-1, 1) if axis == -2 else (1, -1))
    pad = [(0, 0)] * T.ndim
    pad[axis] = (0, 1)
    return jnp.pad(n * jax.lax.slice_in_dim(T, 1, D, axis=axis), pad)


def grad_factor(T, q, axis):
    # exp(-phi) d/dx (T exp(phi)) (axis -2) or d/dy (axis -1), q: xi- (eta-) coefficients of phi
    return (der(T, axis) + mul(T, jnp.stack([q[..., 1], 2 * q[..., 2]], axis=-1), axis)) / S


def laplace_factor(T, qx, qy):
    return grad_factor(grad_factor(T, qx, -2), qx, -2) + grad_factor(grad_factor(T, qy, -1), qy, -1)


def operator(T, qx, qy):
    # polynomial factor of A (T exp(phi)): A = Delta (the slit) or DIFFUSION Delta - V / DELTA (semiclassical)
    if PROBLEM is None:
        return laplace_factor(T, qx, qy)
    return PROBLEM.DIFFUSION * laplace_factor(T, qx, qy) - mul(T, VX, -2) - mul(T, VY, -1)


def values(w, rho):
    U = polynomial(w)
    qx, qy = exponents(w, rho)
    return U, operator(U, qx, qy), qx, qy


def tangents(w, rho):
    # polynomial factors of du/dw and d(A u)/dw of one packet (P_PACKET, D, D)
    U, L, qx, qy = values(w, rho)
    dU = jnp.moveaxis(jacfwd(polynomial)(w), -1, 0)
    dqx, dqy = jacfwd(lambda v: exponents(v, rho)[0])(w).T, jacfwd(lambda v: exponents(v, rho)[1])(w).T
    dU = dU + mul(U, dqx, -2) + mul(U, dqy, -1)
    return U, L, dU, operator(dU, qx, qy), qx, qy


def point_values(T, e, xi, eta):
    # T(xi, eta) exp(phi) at the points (xi, eta): T (n, p, D, D) -> (n, p, m)
    v = jnp.einsum("kpab,am,bm->kpm", T, xi[None, :] ** np.arange(D)[:, None], eta[None, :] ** np.arange(D)[:, None])
    return v * jnp.exp(phi(e[0], xi) + phi(e[1], eta))[:, None, :]


# ---------------------------------------------------------------- moments and inner products

def hankel_r2(A, B, C):
    # H[..., k, l] = int_R xi^(k + l) exp(-A x^2 + B x + C) dx (Re A > 0) in closed form: sqrt(pi / A)
    # exp(C + B^2 / (4 A)) times the moments of the normal distribution with mean B / (2 A), variance 1 / (2 A)
    mean, var = B / (2 * A), 1 / (2 * A)
    E = [jnp.ones_like(mean), mean]
    for n in range(1, 2 * D - 2):
        E.append(mean * E[n] + n * var * E[n - 1])
    M = jnp.stack(E, axis=-1) * (jnp.sqrt(jnp.pi / A) * jnp.exp(C + B ** 2 / (4 * A)))[..., None]
    return (M / S ** np.arange(2 * D - 1))[..., HANKEL]


def hankel_interval(A, B, C, e):
    # the same over [e[0], e[-1]] (x shifted): sum over the sub-intervals [e[i], e[i + 1]] of the power series of the
    # integrand (gaussians._moments_interval_series, TERMS terms; exact up to rounding for |B - 2 A m| h + |A| h^2
    # well below TERMS / e); sub-intervals with |integrand| < e^-650 contribute 0
    lo, hi = e[:-1], e[1:]
    m, h = 0.5 * (lo + hi), 0.5 * (hi - lo)
    A, B, C = (v[..., None] for v in (A, B, C))
    negligible = jnp.real(C - A * m ** 2 + B * m) + jnp.abs(jnp.real(B - 2 * A * m)) * h < -650
    M = _moments_interval_series(jnp.where(negligible, 1.0 + 0j, A), jnp.where(negligible, 0j, B),
                                 jnp.where(negligible, 0j, C), 2 * D - 2, lo, hi, terms=TERMS)
    M = jnp.where(negligible[..., None], 0, M).sum(axis=-2) / S ** np.arange(2 * D - 1)
    return M[..., HANKEL]


def hankel_nodes(A, B, C, eta, w):
    # the same over a 1D quadrature rule (nodes eta = y / S, weights w)
    y = eta * S
    E = jnp.exp(-A[..., None] * y ** 2 + B[..., None] * y + C[..., None]) * w
    return (E @ eta[:, None] ** np.arange(2 * D - 1))[..., HANKEL]


def x_form(q):
    return -q[..., 2] / S ** 2, q[..., 1] / S, q[..., 0]


def pair_form(qf, qg):
    # exponent of conj(exp(phi_f)) exp(phi_g) for all pairs (qf (nf, 3), qg (ng, 3))
    (af, bf, cf), (ag, bg, cg) = x_form(qf), x_form(qg)
    return (jnp.conj(af)[:, None] + ag[None, :], jnp.conj(bf)[:, None] + bg[None, :],
            jnp.conj(cf)[:, None] + cg[None, :])


def moments(ef, eg, volume=VOLUME):
    px, py = pair_form(ef[0], eg[0]), pair_form(ef[1], eg[1])
    M = {"x": hankel_r2(*px), "y": hankel_r2(*py)}
    if volume == "exterior" or FACES_CLOSED:  # the walls: x in [WX - R, WX + R], |y| >= A (R minus the opening)
        M["x_wall"] = hankel_interval(*px, EDGES_WALL)
        M["y_wall"] = M["y"] - hankel_interval(*py, EDGES_OPEN)
    M["faces"] = M["y_wall"] if FACES_CLOSED else hankel_nodes(*py, FACE_ETA, FACE_W)
    if volume != "exterior":
        M.pop("x_wall", None), M.pop("y_wall", None)
    return M


def re_dot(f, g, spec):
    # Re of the contraction spec of conj(f) and g
    return jnp.einsum(spec, f.real, g.real) + jnp.einsum(spec, f.imag, g.imag)


def separable(F, G, Hx, Hy):
    # sum_abcd conj(F_jpab) Hx_jiac Hy_jibd G_iqcd (complex)
    Z = jnp.einsum("jiac,iqcd->jiqad", Hx, G)
    Z = jnp.einsum("jibd,jiqad->jiqab", Hy, Z)
    return jnp.einsum("jpab,jiqab->jpiq", jnp.conj(F), Z)


def re_separable(F, G, Hx, Hy):
    # Re sum_abcd conj(F_jpab) Hx_jiac Hy_jibd G_iqcd
    Z = jnp.einsum("jiac,iqcd->jiqad", Hx, G)
    Z = jnp.einsum("jibd,jiqad->jiqab", Hy, Z)
    return re_dot(F, Z, "jpab,jiqab->jpiq")


def volume_inner(F, G, M):
    # Re <sum F_jp exp(phi_j), sum G_iq exp(psi_i)> over R^2 (or R^2 minus the walls if M has the wall moments) per
    # packet pair: F (Kf, p, D, D), G (Kg, q, D, D)
    total = re_separable(F, G, M["x"], M["y"])
    if "x_wall" in M:
        total = total - re_separable(F, G, M["x_wall"], M["y_wall"])
    return total


@jit
def wall_mass(w, active):
    # ||u||^2 over the walls |x - WX| <= R, |y| >= A_OPEN (rect; unbounded in y), closed form
    U, _, qx, qy = vmap(values)(w.reshape(K_MAX, P_PACKET), RHOS)
    U = (U * active[:, None, None])[:, None]
    M = moments((qx, qy), (qx, qy), "exterior")
    return re_separable(U, U, M["x_wall"], M["y_wall"]).sum()


def boundary_inner(F, ef, G, eg, M, alpha):
    # Re (<f, g>_Gamma + alpha <d_tan f, d_tan g>_Gamma), Gamma = the walls
    total = 0
    for s in ((WX - R) / S, (WX + R) / S):  # faces x = const: the x-part at the point, the y-part by moments
        powers = s ** np.arange(D)
        f_val = jnp.exp(jnp.sum(ef[0] * s ** np.arange(3), axis=-1))[:, None, None]
        g_val = jnp.exp(jnp.sum(eg[0] * s ** np.arange(3), axis=-1))[:, None, None]
        for Tf, Tg, weight in [(F, G, 1.0), (grad_factor(F, ef[1][:, None], -1), grad_factor(G, eg[1][:, None], -1),
                                             alpha)]:
            f = jnp.einsum("...ab,a->...b", Tf, powers) * f_val
            g = jnp.einsum("...ab,a->...b", Tg, powers) * g_val
            total = total + weight * re_dot(f, jnp.einsum("jibd,iqd->jiqb", M["faces"], g), "jpb,jiqb->jpiq")
    for xi, eta, tx, ty, w in ARCS:
        def on_arc(T, e):
            value = point_values(T, e, xi, eta)
            tangential = (tx * point_values(grad_factor(T, e[0][:, None], -2), e, xi, eta)
                          + ty * point_values(grad_factor(T, e[1][:, None], -1), e, xi, eta))
            return value, tangential
        (f, ft), (g, gt) = on_arc(F, ef), on_arc(G, eg)
        total = total + re_dot(f, g * w, "jpm,iqm->jpiq") + alpha * re_dot(ft, gt * w, "jpm,iqm->jpiq")
    return total


# ---------------------------------------------------------------- scheme

def make_step(theta=0.5, alpha=1.0, lam=1.0, gauss_steps=GN_STEPS, recompute=RECOMPUTE, with_rejected=False):
    # with_rejected: step also returns the number of discarded (non-finite) updates (GUARD)
    eye = jnp.eye(len(FREE_IDX))

    def system(wj, w, w0, active, tau, gram=True):
        # the Jacobian at wj and the residual at w: Re(J^H J) (if gram) and Re(J^H r)
        m = active[:, None, None]
        _, _, dU, dL, qx, qy = vmap(tangents)(wj.reshape(K_MAX, P_PACKET), RHOS)
        U, L, qxw, qyw = vmap(values)(w.reshape(K_MAX, P_PACKET), RHOS)
        U0, L0, qx0, qy0 = vmap(values)(w0.reshape(K_MAX, P_PACKET), RHOS)
        U, L, U0, L0, dU, dL = U * m, L * m, U0 * m, L0 * m, dU * m[..., None], dL * m[..., None]
        ef, eg = (qx, qy), (jnp.concatenate([qxw, qx0]), jnp.concatenate([qyw, qy0]))
        M = moments(ef, eg)
        J = dU / tau - 1j * theta * dL
        R_vol = jnp.concatenate([U / tau - 1j * theta * L, -U0 / tau - 1j * (1 - theta) * L0])[:, None]
        Jb = dU / tau
        Rb = jnp.concatenate([U / tau, -lam * U0 / tau])[:, None]
        rhs = (volume_inner(J, R_vol, M) + boundary_inner(Jb, ef, Rb, eg, M, alpha)).sum(axis=(2, 3)).ravel()
        if not gram:
            return rhs
        M_j = moments(ef, ef)
        G = volume_inner(J, J, M_j) + boundary_inner(Jb, ef, Jb, ef, M_j, alpha)
        return G.reshape(N_PARAMS, N_PARAMS), rhs

    @jit
    def step(w0, active, tau, reg_eps, w_init):
        # one time step from w0, Gauss-Newton started at w_init
        reg = reg_eps ** 2 / tau ** 2
        w = w_init
        rejected = 0

        def solve(factor, b):
            if SOLVER == "svd":
                U, sv, Vh = factor
                inv = jnp.where(sv > SVD_RCOND * sv[0], 1 / sv, 0.0)
                return Vh.T @ (inv * (U.T @ b))
            return jax.scipy.linalg.cho_solve(factor, b)

        for k in range(gauss_steps):
            if k % recompute == 0:
                wj = w
                G, rhs = system(wj, w, w0, active, tau)
                if REDUCED:  # only the free parameters (the polynomial coefficients outside a slot's set stay 0)
                    G = G[FREE_IDX][:, FREE_IDX]
                A_ = G + 1.5 * reg * eye
                factor = jnp.linalg.svd(A_, hermitian=True) if SOLVER == "svd" else jax.scipy.linalg.cho_factor(A_)
            else:
                rhs = system(wj, w, w0, active, tau, gram=False)
            rhs = rhs + 0.5 * reg * (w - w0)
            if REDUCED:
                du = jnp.zeros(N_PARAMS).at[FREE_IDX].set(solve(factor, -rhs[FREE_IDX]))
            else:
                du = solve(factor, -rhs)
            if GUARD:
                ok = jnp.all(jnp.isfinite(w + du))
                rejected = rejected + jnp.where(ok, 0, 1)
                du = jnp.where(ok, du, 0.0)
            w = w + du
            first = jnp.linalg.norm(du) if k == 0 else first
        ratio = jnp.linalg.norm(du) / first
        return (w, ratio, rejected) if with_rejected else (w, ratio)

    return step, system


# ---------------------------------------------------------------- evaluation

@jit
def _u_laplace(w, active, x):
    # u and A u (2, M) at the physical points x (2, M)
    U, L, qx, qy = vmap(values)(w.reshape(K_MAX, P_PACKET), RHOS)
    T = jnp.stack([U, L], axis=1) * active[:, None, None, None]
    return point_values(T, (qx, qy), (x[0] - CX) / S, x[1] / S).sum(axis=0)


@jit
def _u(w, active, x):
    U, L, qx, qy = vmap(values)(w.reshape(K_MAX, P_PACKET), RHOS)
    return point_values(U[:, None] * active[:, None, None, None], (qx, qy), (x[0] - CX) / S, x[1] / S).sum(axis=(0, 1))


def split(frame):
    frame = np.asarray(frame)
    return jnp.array(frame[:N_PARAMS]), jnp.array(frame[N_PARAMS:])


def evaluate(frame, x, chunk=16384):
    # u of a frame (parameters and active mask) at the physical points x (2, M), in chunks of fixed size
    w, active = split(frame)
    x = np.asarray(x)
    n = x.shape[1]
    padded = np.pad(x, ((0, 0), (0, -n % chunk)))
    return jnp.concatenate([_u(w, active, jnp.array(padded[:, i:i + chunk]))
                            for i in range(0, padded.shape[1], chunk)])[:n]


def centers(w):
    # centers of the moduli of the Gaussians (physical) and the wave vectors there, per packet (K, 2) each
    W = np.asarray(w).reshape(K_MAX, P_PACKET)
    a, b, g = W[:, 0:2], W[:, 2:4], W[:, 4:6]
    p = W[:, N_REAL:N_REAL + 2] + 1j * W[:, N_REAL + NZ:N_REAL + NZ + 2]
    re_al = a ** 2 + RHOS[:, None]
    shift_ = p.real / (2 * re_al)
    return b + shift_ + np.array([CX, 0.0]), p.imag - 2 * g * shift_


# ---------------------------------------------------------------- adaptivity

@jit
def basis_gram(w, active):
    # <phi_ia, phi_jb>_R^2 for phi_ia = T_m(xi) T_n(eta) exp(exponent_i), a = (m, n) (K, NB, K, NB), and
    # <phi_ia, u_j> (K, NB, K) with the packets u_j
    W = w.reshape(K_MAX, P_PACKET)
    qx, qy = vmap(exponents)(W, RHOS)
    U = vmap(polynomial)(W) * active[:, None, None]
    Hx, Hy = hankel_r2(*pair_form(qx, qx)), hankel_r2(*pair_form(qy, qy))
    F = jnp.broadcast_to(BASIS, (K_MAX,) + BASIS.shape)
    return separable(F, F, Hx, Hy), separable(F, U[:, None], Hx, Hy)[..., 0]


def coefficients(w):
    W = np.asarray(w).reshape(K_MAX, P_PACKET)
    return W[:, N_REAL + 3:N_REAL + NZ] + 1j * W[:, N_REAL + NZ + 3:]  # (K, NB)


def set_coefficients(w, j, c):
    W = np.asarray(w).reshape(K_MAX, P_PACKET).copy()
    W[j, N_REAL + 3:N_REAL + NZ], W[j, N_REAL + NZ + 3:] = c.real, c.imag
    return W.ravel()


def prune(w, active, age, min_age):
    # remove the packets (active for >= min_age steps) with L2(R^2) norm < AMP_TOL; returns (w, active, events)
    G, Gu = (np.asarray(v) for v in basis_gram(jnp.array(w), jnp.array(active)))
    idx = np.arange(K_MAX)
    norms = np.sqrt(np.maximum(np.real(np.sum(np.conj(coefficients(w)) * Gu[idx, :, idx], axis=1)), 0))
    small = idx[(active > 0) & (age >= min_age) & (norms < AMP_TOL)]
    W = np.asarray(w).reshape(K_MAX, P_PACKET).copy()
    active = active.copy()
    W[small], active[small] = INACTIVE, 0.0
    return W.ravel(), active, [{"remove": int(j), "norm": float(norms[j])} for j in small]


def merge(w, active, age, min_age):
    # absorb the most redundant packet into its neighbours if the L2 error is < MERGE_TOL; returns (w, active, event)
    G, Gu = (np.asarray(v) for v in basis_gram(jnp.array(w), jnp.array(active)))
    c = coefficients(w)
    idx = np.arange(K_MAX)
    norms2 = np.real(np.sum(np.conj(c) * Gu[idx, :, idx], axis=1))
    env = np.real(G[:, 0, :, 0].diagonal())
    overlap = np.abs(G[:, 0, :, 0]) / np.sqrt(np.outer(env, env))
    best = None
    for j in idx[(active > 0) & (age >= min_age)]:
        nb = (active > 0) & (overlap[:, j] > OVERLAP_MIN) & (idx != j)
        if nb.any():
            n = nb.sum()
            sel = COEF_MASK[nb].ravel()  # the polynomials of the neighbours
            A = G[nb][:, :, nb].reshape(n * NB, n * NB)[sel][:, sel]
            rhs = Gu[nb, :, j].ravel()[sel]
            lam, V = np.linalg.eigh(A)
            keep = lam > 1e-13 * lam[-1]
            d = np.zeros(n * NB, complex)
            d[sel] = V[:, keep] @ ((V[:, keep].conj().T @ rhs) / lam[keep])
            err2 = norms2[j] - np.real(np.vdot(rhs, d[sel]))
        else:
            d, err2 = None, norms2[j]
        err = np.sqrt(max(err2, 0.0))
        if err < MERGE_TOL and (best is None or err < best[1]):
            best = (j, err, nb, d)
    if best is None:
        return w, active, None
    j, err, nb, d = best
    if d is not None:
        for i, di in zip(idx[nb], d.reshape(-1, NB)):
            w = set_coefficients(w, i, coefficients(w)[i] + di)
    W = np.asarray(w).reshape(K_MAX, P_PACKET).copy()
    W[j] = INACTIVE
    active = active.copy()
    active[j] = 0.0
    return W.ravel(), active, {"remove": int(j), "error": float(err), "into": [int(i) for i in idx[nb]]}


def wave_vector(r, i, j, half=16, n_fft=256):
    # peak of the Fourier transform of r times a Gaussian window (width 1/2) around the grid point (i, j)
    sl = (slice(max(i - half, 0), i + half), slice(max(j - half, 0), j + half))
    window = np.exp(-((_GXX[sl] - GX[i]) ** 2 + (_GYY[sl] - GY[j]) ** 2) / (2 * 0.5 ** 2))
    F = np.abs(np.fft.fft2(r[sl] * window, s=(n_fft, n_fft)))
    k = 2 * np.pi * np.fft.fftfreq(n_fft, GRID_H)
    a, b = np.unravel_index(np.argmax(F), F.shape)
    return k[a], k[b]


def seed(r, i, j, k0, half=16):
    # momentum (k0 +- 1 per component) and chirp (CHIRPS, the same in x and y) of a new packet of width ALPHA_NEW at
    # the grid point (i, j): the candidate whose NB basis functions capture most of r on the patch (least squares)
    sl = (slice(max(i - half, 0), i + half + 1), slice(max(j - half, 0), j + half + 1))
    X, Y = (_GXX[sl] - GX[i]).ravel(), (_GYY[sl] - GY[j]).ravel()
    xi, eta = (_GXX[sl].ravel() - CX) / S, _GYY[sl].ravel() / S
    polys = np.einsum("kab,am,bm->mk", BASIS, xi[None] ** np.arange(D)[:, None], eta[None] ** np.arange(D)[:, None])
    rp = r[sl].ravel()
    best = (-1.0, k0[0], k0[1], 0.0)
    for dkx in (-1, 0, 1):
        for dky in (-1, 0, 1):
            for chirp in CHIRPS:
                kx, ky = k0[0] + dkx, k0[1] + dky
                A = polys * np.exp(-(ALPHA_NEW + 1j * chirp) * (X ** 2 + Y ** 2) + 1j * (kx * X + ky * Y))[:, None]
                coef = np.linalg.lstsq(A, rp, rcond=None)[0]
                gain = np.linalg.norm(A @ coef)
                if gain > best[0]:
                    best = (gain, kx, ky, chirp)
    return best[1:]


def light_moments(ef, eg):
    return hankel_r2(*pair_form(ef[0], eg[0])), hankel_r2(*pair_form(ef[1], eg[1]))


@jit
def fit_packet(w, rho, free, targets, rho_targets):
    # Levenberg-Marquardt fit of one packet w (decay rho, free parameters free (P_PACKET,)) to the sum of the packets
    # targets (n, P_PACKET) in L2(R^2) (closed form); returns the fitted parameters and the L2 error
    Ut = vmap(polynomial)(targets)
    qxt, qyt = vmap(exponents)(targets, rho_targets)

    def parts(v):
        U, L, dU, dL, qx, qy = tangents(v, rho)
        e = (jnp.concatenate([qx[None], qxt]), jnp.concatenate([qy[None], qyt]))
        Hx, Hy = light_moments(e, e)
        F = jnp.concatenate([U[None], -Ut])[:, None]  # u_v - sum u_targets, packet by packet
        err2 = re_separable(F, F, Hx, Hy).sum()
        G = re_separable(dU[None], dU[None], Hx[:1, :1], Hy[:1, :1])[0, :, 0]
        rhs = re_separable(dU[None], F, Hx[:1], Hy[:1])[0].sum(axis=(1, 2))
        G = G * jnp.outer(free, free) + jnp.diag(1.0 - free)  # fixed parameters: du = 0
        return err2, G, rhs * free

    def body(k, carry):
        v, mu, err2 = carry
        _, G, rhs = parts(v)
        d = jnp.diag(G)
        dv = jnp.linalg.solve(G + mu * jnp.diag(d + 1e-12 * jnp.max(d)), -rhs)
        e_new = parts(v + dv)[0]
        better = e_new < err2
        return jnp.where(better, v + dv, v), jnp.where(better, mu / 3, mu * 3), jnp.where(better, e_new, err2)

    v, _, err2 = jax.lax.fori_loop(0, 40, body, (w, 1e-3, parts(w)[0]))
    return v, jnp.sqrt(jnp.maximum(err2, 0.0))


@jit
def _fit_all(w, target, rho_target, free, iterations=200):
    # Levenberg-Marquardt fit of all K_MAX packets w (free parameters free (N_PARAMS,)) to the packet target (decay
    # rho_target) in L2(R^2) (closed form), plus FIT_REG |c|^2 (overlapping packets: no cancelling large amplitudes);
    # returns the parameters and the L2 error (without the penalty)
    coef = np.zeros((K_MAX, P_PACKET))
    coef[:, N_REAL + 3:N_REAL + NZ] = coef[:, N_REAL + NZ + 3:] = 1.0
    coef = jnp.array(coef.ravel())
    Ut = polynomial(target)[None, None]
    qxt, qyt = exponents(target, rho_target)

    def parts(v):
        U, _, dU, _, qx, qy = vmap(tangents)(v.reshape(K_MAX, P_PACKET), RHOS)
        e = (jnp.concatenate([qx, qxt[None]]), jnp.concatenate([qy, qyt[None]]))
        Hx, Hy = light_moments(e, e)
        F = jnp.concatenate([U[:, None], -Ut])  # u_v - u_target, packet by packet
        err2 = re_separable(F, F, Hx, Hy).sum()
        G = re_separable(dU, dU, Hx[:K_MAX, :K_MAX], Hy[:K_MAX, :K_MAX]).reshape(N_PARAMS, N_PARAMS)
        rhs = re_separable(dU, F, Hx[:K_MAX], Hy[:K_MAX]).sum(axis=(2, 3)).ravel()
        err2 = err2 + FIT_REG * jnp.sum(coef * v ** 2)
        G, rhs = G + FIT_REG * jnp.diag(coef), rhs + FIT_REG * coef * v
        G = G * jnp.outer(free, free) + jnp.diag(1.0 - free)  # fixed parameters: du = 0
        return err2, G, rhs * free

    def body(k, carry):
        v, mu, err2 = carry
        _, G, rhs = parts(v)
        d = jnp.diag(G)
        dv = jnp.linalg.solve(G + mu * jnp.diag(d + 1e-12 * jnp.max(d)), -rhs)
        e_new = parts(v + dv)[0]
        better = e_new < err2
        return jnp.where(better, v + dv, v), jnp.where(better, mu / 3, mu * 3), jnp.where(better, e_new, err2)

    v, _, err2 = jax.lax.fori_loop(0, iterations, body, (w, 1e-3, parts(w)[0]))
    return v, jnp.sqrt(jnp.maximum(err2 - FIT_REG * jnp.sum(coef * v ** 2), 0.0))


def fit_initial(target, alpha):
    # all K_MAX packets fitted to u_0 = the packet target (decay 0): start on a grid over the 3-sigma region of |u_0|
    # (2 columns in x, K_MAX / 2 rows in y), widths ALPHA_EXTRA (>= the decays RHOS, at least alpha in x), the
    # polynomials by a first fit with the Gaussians fixed, then Levenberg-Marquardt on all parameters
    q = PROBLEM.Q0
    sx, sy = 3 / np.sqrt(2 * alpha[0]), 3 / np.sqrt(2 * alpha[1])
    rows = K_MAX // 2
    W = np.tile(INACTIVE, (K_MAX, 1))
    for j in range(K_MAX):
        x = q[0] + (sx / 3) * (-0.5 if j < rows else 0.5)
        y = q[1] + sy * (2 * (j % rows) / (rows - 1) - 1)
        W[j] = pack_packet(np.sqrt(np.maximum([max(ALPHA_EXTRA, alpha[0]), ALPHA_EXTRA], RHOS[j]) - RHOS[j]),
                           [x - CX, y], [0.0, 0.0], [0, 0], 0, np.eye(NB)[0] * 0.1)
    coef_only = np.zeros((K_MAX, P_PACKET), bool)
    coef_only[:, N_REAL + 3:N_REAL + NZ] = coef_only[:, N_REAL + NZ + 3:] = True
    w, err = _fit_all(jnp.array(W.ravel()), target, 0.0, jnp.array((coef_only & FREE).ravel(), float))
    print(f"u_0 by {K_MAX} packets: L2 error {float(err):.2e} (polynomials only)", flush=True)
    w, err = _fit_all(w, target, 0.0, jnp.array(FREE.ravel(), float))
    print(f"u_0 by {K_MAX} packets: L2 error {float(err):.2e} (all parameters)", flush=True)
    return np.asarray(w)


def fit_in_phase(target, alpha):
    # u_0 = the packet target (decay 0) fitted by the first FIT_N packets, all with the same phase: real amplitude
    # exp(zeta) times 1 + real linear terms, no momentum, no chirp (fixed in the fit); start: at the center of u_0,
    # offsets +-FIT_SPREAD SIGMA_Y in y, widths RHOS + 0.5, amplitude u_0(center) / FIT_N; then Levenberg-Marquardt on
    # the centers, widths, log amplitudes and linear terms. The other packets: PROBLEM.extra_packets, width ALPHA_EXTRA,
    # amplitude EXTRA_AMP (> 0: non-zero derivatives from the start; 0: polynomial 0), fixed in the fit
    q, n = PROBLEM.Q0, FIT_N
    W = np.tile(INACTIVE, (K_MAX, 1))
    c = np.eye(NB)[0]
    for j in range(n):
        y = q[1] + FIT_SPREAD * PROBLEM.SIGMA_Y * (2 * j / max(n - 1, 1) - 1)
        W[j] = pack_packet(np.full(2, np.sqrt(0.5)), [q[0] - CX, y], [0.0, 0.0], [0, 0],
                           float(np.real(target[N_REAL + 2])) - np.log(n), c)
    for j, (x, y, kx, ky) in enumerate(PROBLEM.extra_packets(K_MAX - n), start=n):
        W[j] = pack_packet([np.sqrt(max(ALPHA_EXTRA - RHOS[j], 0.0))] * 2, [x - CX, y], [0.0, 0.0], [1j * kx, 1j * ky],
                           np.log(EXTRA_AMP) if EXTRA_AMP > 0 else 0.0, c if EXTRA_AMP > 0 else 0 * c)
    free = np.zeros((K_MAX, P_PACKET), bool)
    free[:n, 0:4] = True  # a, b
    free[:n, N_REAL + 2] = True  # Re zeta
    free[:n, N_REAL + 4:N_REAL + NZ] = True  # Re of the linear coefficients (c_0 = 1)
    w, err = _fit_all(jnp.array(W.ravel()), target, 0.0, jnp.array((free & FREE).ravel(), float), iterations=400)
    print(f"u_0 by {n} packets of the same phase: L2 error {float(err):.2e}", flush=True)
    return np.asarray(w)


def collect(w, active, age, min_age):
    # close pairs (overlap of the Gaussians >= OV_CLOSE) of low-amplitude packets (both <= A_LOW times the largest)
    # are replaced by one packet fitted to their sum (fit_packet, started from the larger one with its polynomial
    # projected onto the sum) if the L2 error is <= FIT_TOL; up to MAX_FITS attempts; returns (w, active, events)
    G, Gu = (np.asarray(v) for v in basis_gram(jnp.array(w), jnp.array(active)))
    c = coefficients(w)
    idx = np.arange(K_MAX)
    norms = np.sqrt(np.maximum(np.real(np.sum(np.conj(c) * Gu[idx, :, idx], axis=1)), 0))
    env = np.real(G[:, 0, :, 0].diagonal())
    overlap = np.abs(G[:, 0, :, 0]) / np.sqrt(np.outer(env, env))
    on = active > 0
    low = on & (age >= min_age) & (norms <= A_LOW * norms[on].max())
    pairs = sorted(((overlap[i, j], i, j) for i in idx[low] for j in idx[low] if i < j and overlap[i, j] >= OV_CLOSE),
                   reverse=True)
    W = np.asarray(w).reshape(K_MAX, P_PACKET).copy()
    active = active.copy()
    used, events = set(), []
    for ov, i, j in pairs[:MAX_FITS]:
        if i in used or j in used:
            continue
        used.update((i, j))
        m, o = (i, j) if norms[i] >= norms[j] else (j, i)
        sel, c_m = COEF_MASK[m], np.zeros(NB, complex)
        c_m[sel] = np.linalg.solve(G[m, :, m, :][sel][:, sel], (Gu[m, :, i] + Gu[m, :, j])[sel])
        start = set_coefficients(W.ravel(), m, c_m)
        v, err = fit_packet(jnp.array(start.reshape(K_MAX, P_PACKET)[m]), RHOS[m], jnp.array(FREE[m], float),
                            jnp.array(W[[i, j]]),
                            jnp.array(RHOS[[i, j]]))
        v, err = np.asarray(v), float(err)
        event = {"pair": [int(i), int(j)], "overlap": float(ov), "norms": [float(norms[i]), float(norms[j])],
                 "error": err, "merged": bool(err <= FIT_TOL and np.all(np.isfinite(v)))}
        if event["merged"]:
            W[m], W[o], active[o] = v, INACTIVE, 0.0
        events.append(event)
    return W.ravel(), active, events


def add(w, active, age, r, rng):
    # new packets (polynomial 0) at points of the exterior of the walls drawn with probability proportional to the
    # smoothed residual density |r|^2; returns (w, active, age, events)
    density = np.where(GRID_MASK, gaussian_filter(np.abs(r) ** 2, SMOOTH / GRID_H), 0)
    events = []
    W = np.asarray(w).reshape(K_MAX, P_PACKET).copy()
    active, age = active.copy(), age.copy()
    for _ in range(4 * ADD_PER_CHECK):
        free = np.flatnonzero((active == 0) & (np.arange(K_MAX) >= ADD_START))
        if len(events) == ADD_PER_CHECK or len(free) == 0 or density.sum() <= 0:
            break
        i, j = np.unravel_index(rng.choice(density.size, p=density.ravel() / density.sum()), density.shape)
        kx, ky, chirp = seed(r, i, j, wave_vector(r, i, j))
        c, k = centers(W.ravel())
        on = active > 0
        similar = np.any(on & (np.hypot(c[:, 0] - GX[i], c[:, 1] - GY[j]) < D_SIM)
                         & (np.hypot(k[:, 0] - kx, k[:, 1] - ky) < K_SIM))
        if not similar:
            slot = int(free[0])
            W[slot] = pack_packet([np.sqrt(max(ALPHA_NEW - RHOS[slot], 0.0))] * 2, [GX[i] - CX, GY[j]], [chirp, chirp],
                                  [1j * kx, 1j * ky], 0, np.zeros(NB))
            active[slot], age[slot] = 1.0, 0
            events.append({"add": slot, "x": float(GX[i]), "y": float(GY[j]), "k": [float(kx), float(ky)],
                           "chirp": float(chirp)})
        density[np.hypot(_GXX - GX[i], _GYY - GY[j]) < D_SIM] = 0
    return W.ravel(), active, age, events


def residual_peaks(r, n=2):
    # the n largest maxima (at least D_SIM apart) of the smoothed |r|^2 in Omega: location, density, and the momentum
    # and chirp of seed there
    density = np.where(GRID_MASK, gaussian_filter(np.abs(r) ** 2, SMOOTH / GRID_H), 0)
    peaks = []
    for _ in range(n):
        i, j = np.unravel_index(np.argmax(density), density.shape)
        if density[i, j] <= 0:
            break
        kx, ky, chirp = seed(r, i, j, wave_vector(r, i, j))
        peaks.append({"peak": [float(GX[i]), float(GY[j])], "density": float(density[i, j]), "k": [float(kx), float(ky)],
                      "chirp": float(chirp)})
        density[np.hypot(_GXX - GX[i], _GYY - GY[j]) < D_SIM] = 0
    return peaks


def residual(w1, w0, active, tau):
    v1, v0 = _u_laplace(w1, active, GRID_PTS), _u_laplace(w0, active, GRID_PTS)
    r = np.asarray((v1[0] - v0[0]) / tau - 0.5j * (v1[1] + v0[1])).reshape(_GXX.shape)
    return np.where(GRID_MASK, r, 0)


# ---------------------------------------------------------------- runs

def initial_value():
    # u_0 = exp(log_amp - alpha |x - q|^2 + i k . (x - q)) as the only active packet; the slit:
    # exp(-|x - (PULSE_X, 0)|^2 / (2 SIGMA^2) + i K x) / (sqrt(pi) SIGMA)
    if PROBLEM is None:
        alpha, q, k = 1 / (2 * SIGMA ** 2), (PULSE_X, 0.0), (K_MOMENTUM, 0)
        log_amp = np.log(1 / (np.sqrt(np.pi) * SIGMA)) + 1j * K_MOMENTUM * PULSE_X
    else:
        alpha, q, k, log_amp = PROBLEM.ALPHA, PROBLEM.Q0, PROBLEM.K0, PROBLEM.LOG_AMP
    if INIT_FILE:
        with open(INIT_FILE, "rb") as f:
            W = np.asarray(pickle.load(f))
        assert W.shape == (K_MAX, P_PACKET)
        return W.ravel(), np.ones(K_MAX)
    if FIT_N:
        alpha = np.broadcast_to(alpha, 2)
        target = jnp.array(pack_packet(np.sqrt(alpha), [q[0] - CX, q[1]], [0.0, 0.0], [1j * k[0], 1j * k[1]], log_amp,
                                       np.eye(NB)[0]))
        return fit_in_phase(target, alpha), np.ones(K_MAX)
    if FIT_INIT:
        alpha = np.broadcast_to(alpha, 2)
        target = jnp.array(pack_packet(np.sqrt(alpha), [q[0] - CX, q[1]], [0.0, 0.0], [1j * k[0], 1j * k[1]], log_amp,
                                       np.eye(NB)[0]))
        return fit_initial(target, alpha), np.ones(K_MAX)
    W = np.tile(INACTIVE, (K_MAX, 1))
    c = np.zeros(NB)
    c[0] = 1.0  # T_0 T_0
    W[0] = pack_packet(np.sqrt(np.broadcast_to(alpha, 2) - RHOS[0]), [q[0] - CX, q[1]], [0.0, 0.0],
                       [1j * k[0], 1j * k[1]], log_amp, c)  # alpha: one value or (x, y)
    active = np.zeros(K_MAX)
    active[0] = 1.0
    if FIXED:  # the other slots: packets of amplitude 0 (u_0 unchanged) at PROBLEM.extra_packets, width ALPHA_EXTRA
        for j, (x, y, kx, ky) in enumerate(PROBLEM.extra_packets(K_MAX - 1), start=1):
            W[j] = pack_packet([np.sqrt(ALPHA_EXTRA - RHOS[j])] * 2, [x - CX, y], [0.0, 0.0], [1j * kx, 1j * ky], 0,
                               np.zeros(NB))
            active[j] = 1.0
    return W.ravel(), active


def tag(eps, N, T=T_DEFAULT):
    return (f"adaptive{'' if PROBLEM is None else PROBLEM.NAME}_{SETUP}_rho{RHO}_R{R}_T{T}_N{N}_eps{eps}_damp1.0_alpha1.0"
            + ("_r2" if not GEOMETRY else ""))


def frames_file(eps, N, T=T_DEFAULT):
    return os.path.join(slit.CACHE, f"smooth_slit_gauss_frames_{tag(eps, N, T)}.pickle")


def run(eps, N, n_frames=N_FRAMES, T=T_DEFAULT):
    # time stepping in checks = CHECKS T / T_END intervals of length T / checks (N / checks steps each; the same
    # interval length for every T), the adaptivity at their ends; runs with T != T_DEFAULT go to RESULTS_LONG;
    # step-size control (RETRY > 0): if a step of an interval fails (parameters not finite, or the Gauss-Newton ratio
    # |last update| / |first update| > RATIO_MAX), the interval is discarded and redone from its start with tau / 2
    # (kept for the rest of the run, or with REGROW > 0 doubled again after REGROW good intervals), at most RETRY times;
    # with ADD_DROP, a failed step right after adding packets drops the new packets instead (no halving)
    checks = int(round(CHECKS * T / slit.T_END))
    assert N % checks == 0 and checks % n_frames == 0
    w, active = initial_value()
    age = np.zeros(K_MAX, dtype=int)  # in intervals
    rng = np.random.default_rng(0)
    step, _ = make_step()
    tau, halvings, steps, good = T / N, 0, 0, 0
    frames, ratios, log = [np.concatenate([w, active])], [], []
    start = time.time()

    def failed(v, ratio):
        return not np.all(np.isfinite(v)) or (RETRY > 0 and not float(ratio) <= RATIO_MAX)

    def interval(w, active, age, tau):
        # the steps of one interval and the adaptivity; returns the new state, or None if a step failed
        ratios_ = []
        for _ in range(int(round(T / checks / tau))):
            w_new, ratio = step(jnp.array(w), jnp.array(active), tau, eps, jnp.array(w))
            w_new = np.asarray(w_new)
            ratios_.append(float(ratio))
            if failed(w_new, ratio):
                return None
            w_prev, w = w, w_new
        age = age.copy()
        age[active > 0] += 1
        w_new = w
        r = residual(jnp.array(w_new), jnp.array(w_prev), jnp.array(active), tau)
        res = float(np.sqrt(np.sum(np.abs(r) ** 2)) * GRID_H)
        if FIXED:  # no adaptivity; the 2 largest separated maxima of the smoothed |r|^2 (with seeds) in the log
            return w_new, active, age, ratios_, res, residual_peaks(r), [], ratio
        w_new, active, pruned = prune(w_new, active, age, 2)
        events = pruned
        for _ in range(5):
            w_new, active, event = merge(w_new, active, age, 2)
            if event is None:
                break
            events.append(event)
        w_new, active, fits = collect(w_new, active, age, 2)
        events += fits
        if res > R_TOL:
            kept = w_new, active, age, list(events)
            w_new, active, age, added = add(w_new, active, age, r, rng)
            events += added
            if added:  # the new packets (polynomial 0) also in u_n; the last step again, GN on all parameters
                slots = [e["add"] for e in added]
                W0, W1 = w_prev.reshape(K_MAX, P_PACKET).copy(), w_new.reshape(K_MAX, P_PACKET)
                W0[slots] = W1[slots]
                w_new, ratio = step(jnp.array(W0.ravel()), jnp.array(active), tau, eps, jnp.array(w_new))
                w_new = np.asarray(w_new)
                if failed(w_new, ratio):
                    if not ADD_DROP:
                        return None
                    print(f"  the step after adding {len(added)} packets failed, dropped them", flush=True)
                    (w_new, active, age, events), ratio = kept, ratios_[-1]
        return w_new, active, age, ratios_, res, events, fits, ratio

    for c in range(checks):
        rng_state = rng.bit_generator.state
        while True:
            out = interval(w, active, age, tau)
            if out is not None or halvings == RETRY:
                break
            rng.bit_generator.state = rng_state
            tau, halvings, good = tau / 2, halvings + 1, 0
            print(f"t = {c * T / checks:.3f}: a step failed, the interval again with tau = {tau:.2e}", flush=True)
        if out is None:
            print(f"diverged in interval {c}", flush=True)
            frames += [np.full(N_PARAMS + K_MAX, np.nan)] * (n_frames + 1 - len(frames))
            break
        w, active, age, ratios_, res, events, fits, ratio = out
        good += 1
        if REGROW and good >= REGROW and tau < T / N * (1 - 1e-9):
            tau, good = tau * 2, 0
            print(f"t = {(c + 1) * T / checks:.3f}: tau doubled to {tau:.2e}", flush=True)
        ratios += ratios_
        steps += len(ratios_)
        t = (c + 1) * T / checks
        log.append({"step": steps, "t": t, "tau": tau, "residual": res, "packets": int(active.sum()),
                    "events": events})
        print(f"step {steps}, t = {t:.3f}: |r| = {res:.2e}, GN ratio {float(ratio):.1e}, "
              f"{int(active.sum())} packets (+{sum('add' in e for e in events)} "
              f"-{sum('remove' in e for e in events)} removed, "
              f"{sum(e.get('merged', False) for e in events)}/{len(fits)} pairs merged)", flush=True)
        if (c + 1) % (checks // n_frames) == 0:
            frames.append(np.concatenate([w, active]))
    runtime = time.time() - start
    with open(frames_file(eps, N, T), "wb") as f:
        pickle.dump(frames, f)
    ts = [T * i / n_frames for i in range(n_frames + 1)]
    error = slit.errors(frames, evaluate, T, n_frames, problem=PROBLEM)
    inner_mass = [float(wall_mass(*split(fr))) if SHAPE == "rect" and np.all(np.isfinite(fr)) else float("nan")
                  for fr in frames]  # ||u||^2 inside the walls
    print(" t    | error     | FD reference error (estimate) | packets | mass in walls", flush=True)
    for t, (e, r), fr, m in zip(ts, error, frames, inner_mass):
        print(f"{t:.2f} | {e:.3e} | {r:.1e}                       | {int(np.nansum(fr[N_PARAMS:])):7d} | {m:.2e}",
              flush=True)
    print(f"integration: {runtime:.1f} s", flush=True)
    metrics = {"tag": tag(eps, N, T), "eps": eps, "N": N, "n_nodes": "analytic", "T": T, "t": ts,
               "error": [e for e, _ in error], "fd_error": [r for _, r in error], "runtime": runtime,
               "packets": [int(np.nansum(fr[N_PARAMS:])) for fr in frames], "wall_mass": inner_mass,
               "shape": SHAPE, "volume": VOLUME, "gn_ratios": ratios, "log": log,
               "steps": steps, "halvings": halvings}
    os.makedirs(FOLDER, exist_ok=True)
    with open(RESULTS if T == T_DEFAULT else RESULTS_LONG, "a") as f:
        f.write(json.dumps(metrics) + "\n")
    return metrics


def overlay(ax, frame):
    # the centers of the active packets
    w, active = np.asarray(frame[:N_PARAMS]), np.asarray(frame[N_PARAMS:])
    c = centers(w)[0][active > 0]
    ax.scatter(c[:, 0], c[:, 1], s=14, facecolors="none", edgecolors="r", linewidths=0.8)
    ax.text(0.03, 0.96, f"{len(c)} packets", color="w", transform=ax.transAxes, va="top")


def long_plot(eps, N, T=2.0, n_frames=40, h=0.025, pad=6.0):
    # the run up to T = 2 against the whole-space FD reference (the box padded by pad with an absorbing layer, grids
    # h, 2h, 4h; the ansatz has no box either): errors at all frames, solution and error at t = 0, T/4, ..., T (or, if
    # the run diverged or blew up, at 5 frames up to the last one with an error < 1)
    with open(frames_file(eps, N, T), "rb") as f:
        frames = pickle.load(f)
    error = slit.errors(frames, evaluate, T, n_frames, h, pad)
    print(" t    | error (whole-space reference) | reference error (estimate)", flush=True)
    for i, (e, r) in enumerate(error):
        print(f"{T * i / n_frames:.2f} | {e:.3e}                     | {r:.1e}", flush=True)
    last = max(i for i, (e, _) in enumerate(error) if e < 1)
    shown = tuple(sorted({int(round(last * k / 4)) for k in range(5)}))
    slit.solution_plot(frames, evaluate, f"solution_smooth_slit_gauss_{tag(eps, N, T)}", T, n_frames, shown=shown,
                       overlay=overlay, folder=FOLDER, h=h, pad=pad,
                       title=rf"{LABEL}, $N = {N}$, $\varepsilon = {eps:g}$, whole-space FD reference")


def plots():
    # the semiclassical problem: only the best run, at t = 0, 1, 1.4, 1.7, 2 (frames every 0.1; the slit at ~1.3-1.9)
    if PROBLEM is None:
        box.plots("analytic", RESULTS, f"convergence_smooth_slit_gauss_adaptive_{SETUP}", LABEL, folder=FOLDER,
                  title=rf"2D Schr\"odinger, slit (walls $|x| \le {R:g}$, {'round' if SHAPE == 'round' else 'square'} "
                        r"ends), Gaussian pulse")
        slit.best_solution_plot(RESULTS, evaluate, lambda r: frames_file(r["eps"], r["N"]),
                                f"solution_smooth_slit_gauss_adaptive_best_{SETUP}", LABEL, overlay=overlay,
                                folder=FOLDER)
        return
    slit.best_solution_plot(RESULTS, evaluate, lambda r: frames_file(r["eps"], r["N"]),
                            f"solution_semiclassical_gauss_adaptive_best_{SETUP}", LABEL, overlay=overlay,
                            folder=FOLDER, T=T_DEFAULT, n_frames=N_FRAMES, shown=(0, 10, 14, 17, 20), problem=PROBLEM)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(float(sys.argv[2]), int(sys.argv[3]))
    elif sys.argv[1] == "long":  # run eps N up to T = 2 (N steps in total), frames every 0.05, and plot (long eps N plot: plot only)
        if len(sys.argv) < 5 or sys.argv[4] != "plot":
            run(float(sys.argv[2]), int(sys.argv[3]), n_frames=40, T=2.0)
        long_plot(float(sys.argv[2]), int(sys.argv[3]))
    else:
        plots()
