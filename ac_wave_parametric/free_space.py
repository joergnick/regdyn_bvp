import numpy as np
from jax import numpy as jnp

# Semilinear wave equation d_t psi = p, d_t p = Laplace psi + g(p), g(p) = -kappa p^3 / (p_s^2 + p^2), in the whole plane (periodic square
# (-SIDE / 2, SIDE / 2)^2, too large for the waves to come back into |x| < 1.2 before t = 1.2): Fourier spectral method, RK4.
# No domain and no boundary condition enter. Only used for the initial parameters (semilinear_networks.py, option `ahead`).
SIDE, GRID, MODES = 4.8, 256, 80  # g(p) needs much more than the pulse: error at t = 0.2 0.5 % with 128, 40


def solve(psi0, u0, times, kappa=2.0, p_s=0.3, tau=0.005):
    # coefficients (len(times), 2, 2 MODES + 1, 2 MODES + 1) of psi and p
    s = SIDE * (np.arange(GRID) / GRID - 0.5)
    x = np.stack(np.meshgrid(s, s, indexing="ij")).reshape(2, -1)
    k = 2 * np.pi * np.fft.fftfreq(GRID, SIDE / GRID)
    k2 = k[:, None] ** 2 + k[None] ** 2
    y = np.stack([np.asarray(psi0(x)), np.asarray(u0(x))[:, 0]]).reshape(2, GRID, GRID)

    def f(y):
        return np.stack([y[1], np.fft.ifft2(-k2 * np.fft.fft2(y[0])).real - kappa * y[1] ** 3 / (p_s ** 2 + y[1] ** 2)])
    out, keep = [], np.arange(-MODES, MODES + 1)
    for n in range(int(round(max(times) / tau)) + 1):
        if any(abs(n * tau - t) < tau / 2 for t in times):
            c = np.fft.fft2(y) / GRID ** 2
            out.append(c[:, keep][:, :, keep] * (-1.0) ** (keep[:, None] + keep))  # the grid starts at -SIDE / 2
        a = f(y); b = f(y + tau / 2 * a); c = f(y + tau / 2 * b); d = f(y + tau * c)
        y = y + tau / 6 * (a + 2 * b + 2 * c + d)
    return np.array(out)


def evaluate(coefficients, x, modes=MODES):
    # x (2, M) -> (M, 3 K): (p, -grad psi) at all times, differentiable
    k, cut = 2 * np.pi / SIDE * np.arange(-modes, modes + 1), slice(MODES - modes, MODES + modes + 1)
    c = jnp.array(coefficients)[:, :, cut, cut]
    e, f = jnp.exp(1j * x[0][:, None] * k), jnp.exp(1j * x[1][:, None] * k)
    value = lambda q: jnp.einsum("tmj,mj->mt", jnp.einsum("mi,tij->tmj", e, q), f).real
    return jnp.stack([value(c[:, 1]), -value(1j * k[:, None] * c[:, 0]), -value(1j * k * c[:, 0])], axis=2).reshape(x.shape[1], -1)
