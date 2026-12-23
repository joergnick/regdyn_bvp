import numpy as np
import jax
from jax import numpy as jnp
from network import Network

# Two variants of Network with the same interface (m = 0); both return a class, so that fit_krylov can build it with more outputs.


def frequencies(features, sigma, seed=0, period=None):
    # 2 pi b_k, (features, 2): random with entries N(0, sigma^2), or the grid b = (i, j) / period, |i|, |j| <= K, without 0 and with only
    # one of b, -b (the same pair of functions up to a sign): features = 2 K (K + 1) = 4, 12, 24, ... With the grid the network is periodic,
    # so `period` has to be larger than the diameter of the domain
    if period is None:
        return 2 * np.pi * sigma * np.random.default_rng(1000 + seed).standard_normal((features, 2))
    K = int(round((np.sqrt(1 + 2 * features) - 1) / 2))
    assert features == 2 * K * (K + 1)
    return 2 * np.pi / period * np.array([(i, j) for i in range(K + 1) for j in range(-K, K + 1) if i > 0 or j > 0], dtype=float)


def fourier(features, sigma, seed=0, period=None):
    # Tancik et al. 2020: the input x is replaced by (sin(2 pi B x), cos(2 pi B x)), B (features, 2) with entries N(0, sigma^2), frozen
    B = frequencies(features, sigma, seed, period)

    class Fourier(Network):
        def __init__(self, *args, **options):
            super().__init__(*args, **options)
            assert self.m == 0 and not self.inject and not self.modulated
            self.shapes[0] = (self.width, 2 * features)
            self.offsets = np.cumsum([0] + [int(np.prod(s)) for s in self.shapes])
            self.n_params = int(self.offsets[-1])
            self.tag += f"_fourier{features}_{sigma}"

        def init(self, seed=0, scale_x=None, scale_a=None, out_scale=1.0):
            # N(0, 1 / fan-in), the sum of the squares of the features is `features`
            blocks = [np.asarray(jax.random.normal(k, s, dtype=jnp.float64)) for k, s in
                      zip(jax.random.split(jax.random.PRNGKey(seed), len(self.shapes)), self.shapes)]
            blocks = [b / np.sqrt(features if i == 0 else self.width) if b.ndim == 2 else b for i, b in enumerate(blocks)]
            blocks[-2], blocks[-1] = out_scale * blocks[-2], 0 * blocks[-1]
            return jnp.concatenate([b.ravel() for b in blocks])

        def _input(self, z, params):
            y = z[:2].T @ B.T
            s, c = jnp.sin(y), jnp.cos(y)
            return jnp.concatenate([s, c], axis=1), jnp.concatenate([c[:, None] * B.T, -s[:, None] * B.T], axis=2)
    return Fourier


def moving_fourier(features, sigma, seed=0, common=False, period=None):
    # Fourier features in a moving frame: sin, cos(2 pi b_k . (x - s_k)), the shifts s_k (one for each k, or a common one) evolve and are
    # the last parameters. The shift can also be written as a rotation of the columns of W_1, so the set of functions is the same as
    # without it; only the motion of the parameters is simpler
    Base = fourier(features, sigma, seed, period)
    B = frequencies(features, sigma, seed, period)
    count = 1 if common else features

    class Moving(Base):
        def __init__(self, *args, **options):
            super().__init__(*args, **options)
            self.n_params += 2 * count
            self.tag += "_moving" + ("_common" if common else "")

        def _phase(self, z, params):
            shift = params[-2 * count:].reshape(count, 2)
            y = z[:2].T @ B.T - jnp.sum(B * shift, axis=1)
            return jnp.sin(y), jnp.cos(y)

        def _input(self, z, params):
            s, c = self._phase(z, params)
            return jnp.concatenate([s, c], axis=1), jnp.concatenate([c[:, None] * B.T, -s[:, None] * B.T], axis=2)

        def _input_rows(self, params, z, h_bar, G_bar):
            s, c = self._phase(z, params)
            F = features
            g = h_bar[:, :F] * c - h_bar[:, F:] * s - jnp.einsum("mdk,kd->mk", G_bar[:, :, :F], B) * s - jnp.einsum("mdk,kd->mk", G_bar[:, :, F:], B) * c
            return [-(g @ B) if common else -(g[:, :, None] * B)]
    return Moving


def siren(omega0):
    # Sitzmann et al. 2020: h -> sin(omega0 (W h + b)) in every hidden layer; W uniform in +-1/2 (first layer, two inputs) and
    # +-sqrt(6 / width) / omega0, b uniform in +-1/sqrt(fan-in). The parameters are W and b, so the factor omega0 also
    # changes the regularisation eps |theta - theta_n|
    class Siren(Network):
        def __init__(self, *args, **options):
            super().__init__(*args, **options)
            assert self.m == 0 and not self.inject and self.name == "sin"
            self.scale = jnp.array(np.concatenate([np.full(int(np.prod(s)), omega0 if i < len(self.shapes) - 2 else 1.0)
                                                   for i, s in enumerate(self.shapes)]))
            self.tag += f"_siren{omega0}"

        def init(self, seed=0, scale_x=None, scale_a=None, out_scale=1.0):
            blocks = []
            for i, (k, s) in enumerate(zip(jax.random.split(jax.random.PRNGKey(seed), len(self.shapes)), self.shapes)):
                fan = 2 if i < 2 else self.width
                bound = (0.5 if i == 0 else np.sqrt(6 / self.width) / omega0) if len(s) == 2 else 1 / np.sqrt(fan)
                blocks.append(np.asarray(jax.random.uniform(k, s, dtype=jnp.float64, minval=-bound, maxval=bound)))
            blocks[-2], blocks[-1] = out_scale * omega0 * blocks[-2], 0 * blocks[-1]
            return jnp.concatenate([b.ravel() for b in blocks])

        def _values(self, params, z):
            return super()._values(self.scale * params, z)

        def _rows(self, params, z, alpha, beta):
            return super()._rows(self.scale * params, z, alpha, beta) * self.scale
    return Siren


def with_eigenfunctions(network, size, K):
    # additional frozen neurons in the last hidden layer of a finished network: the first K Dirichlet eigenfunctions f_k of the Laplacian on the
    # square (-size, size)^2, which has to contain Omega (`eigen_neurons.Eigen`): p + sum_k b_k f_k, v + sum_k a_k grad f_k / sqrt(lambda_k).
    # (b, a) are the last 2 K parameters. Only the values and rows are extended, the hidden layers do not see the f_k
    from eigen_neurons import Eigen
    e = Eigen("square", size, K)
    k1, k2 = (jnp.array(np.pi / (2 * size) * q) for q in e.index)
    root, n0 = jnp.array(np.sqrt(e.lam)), network.n_params

    def functions(z):
        # f (M, K), grad f (M, 2, K), second derivatives (11, 12, 22)
        a, b = k1 * (z[0][:, None] + size), k2 * (z[1][:, None] + size)
        s, c, t, d = jnp.sin(a), jnp.cos(a), jnp.sin(b) / size, jnp.cos(b) / size
        return s * t, jnp.stack([k1 * c * t, k2 * s * d], axis=1), (-k1 ** 2 * s * t, k1 * k2 * c * d, -k2 ** 2 * s * t)

    class Extended:
        n_params, shapes, tag = n0 + 2 * K, network.shapes, network.tag + f"_eigen{size}_{K}"

        def _values(self, params, z):
            u, g = network._values(params[:n0], z)
            f, df, (h11, h12, h22) = functions(z)
            b, a = params[n0:n0 + K], params[n0 + K:] / root
            v = df @ a
            u = u + jnp.stack([f @ b, v[:, 0], v[:, 1]], axis=1)
            dp, h11, h12, h22 = df @ b, h11 @ a, h12 @ a, h22 @ a
            return u, g + jnp.stack([jnp.stack([dp[:, 0], h11, h12], axis=1), jnp.stack([dp[:, 1], h12, h22], axis=1)], axis=1)

        def _rows(self, params, z, alpha, beta):
            f, df, (h11, h12, h22) = functions(z)
            c = lambda q: q[:, None]
            for_b = c(alpha[:, 0]) * f + c(beta[:, 0, 0]) * df[:, 0] + c(beta[:, 1, 0]) * df[:, 1]
            for_a = (c(alpha[:, 1]) * df[:, 0] + c(alpha[:, 2]) * df[:, 1] + c(beta[:, 0, 1]) * h11
                     + c(beta[:, 1, 1] + beta[:, 0, 2]) * h12 + c(beta[:, 1, 2]) * h22) / root
            return jnp.concatenate([network._rows(params[:n0], z, alpha, beta), for_b, for_a], axis=1)

        def __init__(self):
            self.values, self.rows = jax.jit(self._values), jax.jit(self._rows)
    return Extended()
