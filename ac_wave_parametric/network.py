import jax
from jax import numpy as jnp
import numpy as np

# Fully connected networks (x, a) in R^(2 + m) -> (p, v_1, v_2), as NN_complex.make_forward_re_im: depth hidden layers
# of the given width, real weights; optionally with skip connections h_{i+1} = h_i + sigma(W_i h_i + b_i), i >= 2,
# optionally with output weights that are affine in a (modulated): out = (W_0 + sum_j a_j W_j) h + b_0, so that small
# perturbations a_j enter linearly without using up the hidden layers,
# and optionally with the input injected into every layer: h_{i+1} = sigma(W_i h_i + V_i (x, a) + b_i).
# The least squares systems of the integrator only contain functionals of the form
#     row(params) = sum_o alpha_o out_o + sum_{o, d} beta_{d, o} d out_o / d x_d      (d = 1, 2)
# per node, so everything is batched over the nodes in closed form:
#   values(params, z)            -> out (M, 3), grad out (M, 2, 3)
#   rows(params, z, alpha, beta) -> d row / d params (M, n_params), by one backward pass through the graph of
#                                   (value, x-gradient); every weight block is a sum of outer products per node

ACTIVATIONS = {  # sigma, and (sigma', sigma'') as functions of (z, sigma(z))
    "tanh": (jnp.tanh, lambda z, t: (1 - t ** 2, -2 * t * (1 - t ** 2))),
    "sin": (jnp.sin, lambda z, t: (jnp.cos(z), -t)),
}


class Network:
    def __init__(self, m, width, depth, activation="tanh", residual=False, d_out=3, inject=False, modulated=False):
        self.m, self.width, self.depth, self.residual, self.d_out = m, width, depth, residual, d_out
        self.name = activation
        # "sintanh": sine in the first layer (frequencies as in Fourier features, but evolving), tanh in the others
        self.activations = [ACTIVATIONS[a] for a in (["sin"] + ["tanh"] * (depth - 1) if activation == "sintanh" else [activation] * depth)]
        self.d_in, self.inject, self.modulated = 2 + m, inject, modulated
        inner = width + (self.d_in if inject else 0)
        shapes = [(width, self.d_in), (width,)]
        for _ in range(depth - 1):
            shapes += [(width, inner), (width,)]
        self.shapes = shapes + [(d_out, width * (1 + m if modulated else 1)), (d_out,)]
        self.offsets = np.cumsum([0] + [int(np.prod(s)) for s in self.shapes])
        self.n_params = int(self.offsets[-1])
        self.tag = f"{activation}{'_res' if residual else ''}{'_inj' if inject else ''}{'_mod' if modulated else ''}_w{width}_d{depth}_m{m}"
        # jitted once per network, so that all integrators share the compiled functions
        self.values = jax.jit(self._values)
        self.rows = jax.jit(self._rows)

    def unpack(self, params):
        return [params[self.offsets[i]:self.offsets[i + 1]].reshape(s) for i, s in enumerate(self.shapes)]

    def init(self, seed=0, scale_x=1.0, scale_a=0.3, out_scale=1.0):
        # N(0, scale_x^2) weights on x and N(0, scale_a^2) weights on a in the first layer, N(0, 1/width) otherwise
        keys = jax.random.split(jax.random.PRNGKey(seed), len(self.shapes))
        blocks = [jax.random.normal(k, s, dtype=jnp.float64) for k, s in zip(keys, self.shapes)]
        blocks[0] = blocks[0] * jnp.array([scale_x] * 2 + [scale_a] * self.m)
        for i in range(2, len(blocks), 2):
            blocks[i] = blocks[i] / np.sqrt(self.width)
            if self.inject and i < len(blocks) - 2:
                blocks[i] = blocks[i].at[:, self.width:].multiply(np.array([scale_x] * 2 + [scale_a] * self.m))
        if self.modulated:  # small weights for the parts a_j W_j
            blocks[-2] = blocks[-2].at[:, self.width:].multiply(scale_a)
        blocks[-2], blocks[-1] = out_scale * blocks[-2], 0.0 * blocks[-1]
        return jnp.concatenate([b.ravel() for b in blocks])

    def _input(self, z, params):
        # input of the first layer (M, d_in) and its x-gradient (M, 2, d_in)
        return z.T, jnp.broadcast_to(jnp.eye(2, self.d_in), (z.shape[1], 2, self.d_in))

    def _forward_pass(self, params, z):
        p = self.unpack(params)
        h, G = self._input(z, params)
        z0, G0 = h, G
        cache = []
        for i in range(self.depth):
            W, b = p[2 * i], p[2 * i + 1]
            if self.inject and i > 0:
                h, G = jnp.concatenate([h, z0], axis=1), jnp.concatenate([G, G0], axis=2)
            y, Gy = h @ W.T + b, G @ W.T
            sigma, dsigma = self.activations[i]
            t = sigma(y)
            s1, s2 = dsigma(y, t)
            cache.append((h, G, Gy, s1, s2))
            h_new, G_new = t, s1[:, None, :] * Gy
            skip = self.residual and i > 0
            h, G = (h[:, :self.width] + h_new, G[:, :, :self.width] + G_new) if skip else (h_new, G_new)
        return p, h, G, cache

    def _expand(self, h, z):
        # (h, a_1 h, ..., a_m h) for h (M, ..., width)
        if not self.modulated:
            return h
        a = z[2:].T.reshape((h.shape[0],) + (1,) * (h.ndim - 2) + (self.m, 1))
        return jnp.concatenate([h, (a * h[..., None, :]).reshape(h.shape[:-1] + (-1,))], axis=-1)

    def _contract(self, y, z):
        # the transpose of _expand: y (M, ..., width (1 + m)) -> (M, ..., width)
        if not self.modulated:
            return y
        a = z[2:].T.reshape((y.shape[0],) + (1,) * (y.ndim - 2) + (self.m, 1))
        return y[..., :self.width] + jnp.sum(a * y[..., self.width:].reshape(y.shape[:-1] + (self.m, self.width)), axis=-2)

    def _values(self, params, z):
        p, h, G, _ = self._forward_pass(params, z)
        h, G = self._expand(h, z), self._expand(G, z)
        return h @ p[-2].T + p[-1], G @ p[-2].T

    def _rows(self, params, z, alpha, beta):
        # alpha (M, d_out), beta (M, 2, d_out)
        p, h, G, cache = self._forward_pass(params, z)
        M = h.shape[0]
        h, G = self._expand(h, z), self._expand(G, z)
        grads = [alpha[:, :, None] * h[:, None, :] + jnp.einsum("mdo,mdh->moh", beta, G), alpha]
        h_bar, G_bar = self._contract(alpha @ p[-2], z), self._contract(beta @ p[-2], z)
        for i in reversed(range(self.depth)):
            W = p[2 * i]
            W_h = W[:, :self.width] if i > 0 else W  # without the weights of the injected inputs
            h_prev, G_prev, Gy, s1, s2 = cache[i]
            Gy_bar = s1[:, None, :] * G_bar
            y_bar = s1 * h_bar + s2 * jnp.sum(G_bar * Gy, axis=1)
            # W_bar = y_bar h_prev^T + sum_d Gy_bar_d G_prev_d^T, as one batched rank 3 product
            left = jnp.concatenate([y_bar[:, None, :], Gy_bar], axis=1)
            right = jnp.concatenate([h_prev[:, None, :], G_prev], axis=1)
            grads = [jnp.einsum("mko,mki->moi", left, right), y_bar] + grads
            skip = self.residual and i > 0
            h_prev_bar, G_prev_bar = y_bar @ W_h, Gy_bar @ W_h
            h_bar, G_bar = (h_bar + h_prev_bar, G_bar + G_prev_bar) if skip else (h_prev_bar, G_prev_bar)
        # parameters of the input features, if any: h_bar, G_bar are the derivatives with respect to them
        grads = grads + self._input_rows(params, z, h_bar, G_bar)
        return jnp.concatenate([g.reshape(M, -1) for g in grads], axis=1)

    def _input_rows(self, params, z, h_bar, G_bar):
        return []
