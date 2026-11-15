import os.path

from schroedinger_1d import FOLDER_2D
from jax import numpy as jnp
import numpy as np

# Semiclassical smooth slit: the walls of schroedinger_2d_smooth_slit (homogeneous Dirichlet bc), the semiclassical
# Schroedinger equation with a harmonic potential in x centered at the slit,
#     i DELTA u_t = -DELTA^2 / 2 Delta u + V u,  V(x, y) = OMEGA^2 / 2 x^2,
# i.e. u_t = i DIFFUSION Delta u - i (V / DELTA) u with DIFFUSION = DELTA / 2, and the Gaussian at rest
#     u_0 = (pi SIGMA_X SIGMA_Y)^(-1/2) exp(-(x - Q0_x)^2 / (2 SIGMA_X^2) - (y - Q0_y)^2 / (2 SIGMA_Y^2)),
# Q0 = (-4, 0): coherent in x (SIGMA_X^2 = DELTA / OMEGA), wide in y (SIGMA_Y = 1.5 > the half opening 1), so a large
# part of it hits the walls. The center moves as x(t) = -4 cos(OMEGA t), y = 0, and reaches the slit at t = pi / 2
# with the momentum 4 (wave number 4 / DELTA = 40); there is no potential in y (it would focus the packet to the
# width DELTA / SIGMA_Y at the slit). At T_END = 2 the transmitted part is near x = 1.7. The FD reference
# (schroedinger_2d_smooth_slit.fd_reference with problem = this module) uses the time step DT (Crank-Nicolson phase
# error ~ (E / DELTA)^3 DT^2 T / 12 ~ 2e-3, E = 8) on BOX: in x the energy confines the particle to |x| <= 4.1
# (Dirichlet bc at |x| = 5.5, u ~ exp(-dist^2 / DELTA) there), in y the packet stays wide (|u_0| ~ 3e-4 at |y| = 6).

DELTA = 0.1
OMEGA = 1.0
Q0 = (-4.0, 0.0)
SIGMA_X, SIGMA_Y = np.sqrt(DELTA / OMEGA), 1.5
T_END = 2.0
N_FRAMES = 20  # frames every 0.1
DIFFUSION = DELTA / 2
DT = 1.25e-4
BOX = (-5.5, 5.5, -6.0, 6.0)
NAME = (f"_semi_d{DELTA:g}_wx{OMEGA:g}_q{Q0[0]:g},{Q0[1]:g}_s{SIGMA_X:.3g},{SIGMA_Y:g}_dt{DT:g}"
        f"_box{BOX[1]:g},{BOX[3]:g}")
FOLDER = os.path.join(FOLDER_2D, "adaptive", "semiclassical")


def scaled_potential(x, y):
    # V / DELTA
    return OMEGA ** 2 / 2 * x ** 2 / DELTA + 0 * y


def initial_condition(x):
    return (jnp.exp(-(x[0] - Q0[0]) ** 2 / (2 * SIGMA_X ** 2) - (x[1] - Q0[1]) ** 2 / (2 * SIGMA_Y ** 2))
            / np.sqrt(np.pi * SIGMA_X * SIGMA_Y))


# u_0 = exp(LOG_AMP - ALPHA_x (x - Q0_x)^2 - ALPHA_y (y - Q0_y)^2 + i K0 . (x - Q0)) (for the Gaussian ansatz)
ALPHA = (1 / (2 * SIGMA_X ** 2), 1 / (2 * SIGMA_Y ** 2))
K0 = (0.0, 0.0)
LOG_AMP = -0.5 * np.log(np.pi * SIGMA_X * SIGMA_Y)


LAYOUT = os.environ.get("SEMI_LAYOUT", "grid")  # extra_packets: "grid", "few" (8), "dense" (199), "ring_slit" (10 + 30) or "slit_lr" (15)


def extra_packets(n):
    # centers and wave vectors (x, y, kx, ky) of n packets of amplitude 0 next to the initial one (fixed ansatz), the
    # first n of: 3 in the opening (x = 0, y = 0, +-0.6) with the transmitted wave number k = 4 / DELTA (+x); 20 behind
    # the slit (x = 0.75 ... 2.25, y = -1.5 ... 1.5), transmitted; 20 in front (x = -2.5 ... -1, y = -2 ... 2), incoming;
    # the same 20 reflected (-x); 16 behind (x = 1, 2; y = +-0.5, +-1.5), diffracted (+-30 degrees); 16 in front
    # (x = -2, -1; y = +-1, +-2), reflected at +-30 degrees; 4 next to the caps (x = +-0.6, y = +-0.9), transmitted
    k = 4 / DELTA
    c, s = k * np.cos(np.pi / 6), k * np.sin(np.pi / 6)
    front = [(x, y) for x in (-2.5, -2.0, -1.5, -1.0) for y in (-2.0, -1.0, 0.0, 1.0, 2.0)]
    layout = ([(0.0, y, k, 0.0) for y in (0.0, -0.6, 0.6)]
              + [(x, y, k, 0.0) for x in (0.75, 1.25, 1.75, 2.25) for y in (-1.5, -0.75, 0.0, 0.75, 1.5)]
              + [(x, y, k, 0.0) for x, y in front] + [(x, y, -k, 0.0) for x, y in front]
              + [(x, y, c, sy * s) for x in (1.0, 2.0) for y in (-1.5, -0.5, 0.5, 1.5) for sy in (1, -1)]
              + [(x, y, -c, sy * s) for x in (-2.0, -1.0) for y in (-2.0, -1.0, 1.0, 2.0) for sy in (1, -1)]
              + [(x, y, k, 0.0) for x in (-0.6, 0.6) for y in (-0.9, 0.9)])
    if LAYOUT == "few":
        # 8 around the slit: 3 in the opening (x = 0, y = 0, +-0.5) and 3 behind it (x = 1, y = 0, +-0.75), transmitted;
        # 2 in front of the wall faces (x = -1, y = +-1.5), reflected
        layout = ([(0.0, y, k, 0.0) for y in (0.0, -0.5, 0.5)] + [(1.0, y, k, 0.0) for y in (0.0, -0.75, 0.75)]
                  + [(-1.0, y, -k, 0.0) for y in (-1.5, 1.5)])
    if LAYOUT == "dense":
        # the grid layout refined (199 packets): 7 in the opening (y = -0.75 ... 0.75); 35 behind (x = 0.75 ... 2.75,
        # y = -1.5 ... 1.5), transmitted; 45 in front (x = -2.5 ... -0.6, y = -2 ... 2), incoming, and the same 45
        # reflected; 24 behind diffracted (+-30 degrees), 24 in front reflected at +-30 degrees, 8 next to the caps,
        # 8 behind diffracted at +-60 degrees, and 3 more transmitted far behind (x = 3.25)
        c6, s6 = k * np.cos(np.pi / 3), k * np.sin(np.pi / 3)
        ys = (-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0)
        front = [(x, y) for x in (-2.5, -2.0, -1.5, -1.0, -0.6) for y in ys]
        layout = ([(0.0, y, k, 0.0) for y in (0.0, -0.25, 0.25, -0.5, 0.5, -0.75, 0.75)]
                  + [(x, y, k, 0.0) for x in (0.75, 1.25, 1.75, 2.25, 2.75) for y in ys[1:-1]]
                  + [(x, y, k, 0.0) for x, y in front] + [(x, y, -k, 0.0) for x, y in front]
                  + [(x, y, c, sy * s) for x in (1.0, 1.75, 2.5) for y in (-1.5, -0.75, 0.75, 1.5) for sy in (1, -1)]
                  + [(x, y, -c, sy * s) for x in (-2.0, -1.25) for y in (-2.5, -2.0, -1.5, 1.5, 2.0, 2.5)
                     for sy in (1, -1)]
                  + [(x, y, k, 0.0) for x in (-0.6, 0.6) for y in (-1.2, -0.9, 0.9, 1.2)]
                  + [(x, y, c6, sy * s6) for x in (1.0, 2.0) for y in (-1.0, 1.0) for sy in (1, -1)]
                  + [(3.25, y, k, 0.0) for y in (-0.5, 0.0, 0.5)])
    if LAYOUT == "slit_lr":
        # 5 in the opening (x = 0, y = -0.6 ... 0.6), transmitted; 5 left of the slit (x = -1.2, y = -2 ... 2),
        # reflected; 5 right of it (x = 1.2, y = -1 ... 1), transmitted
        layout = ([(0.0, y, k, 0.0) for y in (-0.6, -0.3, 0.0, 0.3, 0.6)]
                  + [(-1.2, y, -k, 0.0) for y in (-2.0, -1.0, 0.0, 1.0, 2.0)]
                  + [(1.2, y, k, 0.0) for y in (-1.0, -0.5, 0.0, 0.5, 1.0)])
    if LAYOUT == "ring_slit":
        # 10 at rest around the initial packet (x = -4, y = +-1, +-2, +-3; x = -4.5, -3.5, y = +-1.5) and 30 around
        # the slit: 3 in the opening and 9 behind it (x = 0.75, 1.5, 2.25; y = -1, 0, 1), transmitted; 10 in front
        # (x = -1.75, -1; y = -2 ... 2), incoming; 8 in front of the wall faces (x = -1.5, -0.9; y = +-1.5, +-2),
        # reflected
        layout = ([(-4.0, y, 0.0, 0.0) for y in (-1.0, 1.0, -2.0, 2.0, -3.0, 3.0)]
                  + [(x, y, 0.0, 0.0) for x in (-4.5, -3.5) for y in (-1.5, 1.5)]
                  + [(0.0, y, k, 0.0) for y in (-0.5, 0.0, 0.5)]
                  + [(x, y, k, 0.0) for x in (0.75, 1.5, 2.25) for y in (-1.0, 0.0, 1.0)]
                  + [(x, y, k, 0.0) for x in (-1.75, -1.0) for y in (-2.0, -1.0, 0.0, 1.0, 2.0)]
                  + [(x, y, -k, 0.0) for x in (-1.5, -0.9) for y in (-2.0, -1.5, 1.5, 2.0)])
    assert n <= len(layout)
    return layout[:n]
