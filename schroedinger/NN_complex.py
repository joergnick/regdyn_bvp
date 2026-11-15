import jax
from jax import jit, numpy as jnp
import numpy as np


def make_forward_complex(d, hidden_size, activation=jnp.sin):
    # Same architecture as make_forward_dirichlet_bc, intended for complex parameters.
    # The activation should be entire (e.g. sin): for complex weights, tanh has poles at i*pi/2 + i*k*pi, which
    # can be moved onto the real axis by the parameters and then give singular networks between quadrature nodes.
    keys = ["W1", "b1", "W2", "b2", "W3", "b3", "W4", "b4", "W_out", "b_out"]
    shapes = [(hidden_size, d), (hidden_size, 1)]
    for _ in range(3):
        shapes += [(hidden_size, hidden_size), (hidden_size, 1)]
    shapes += [(1, hidden_size), (1, 1)]

    # Index the position of each parameter in a 1D array
    l = np.cumsum([0] + [el[0] * el[1] for el in shapes])
    indices = {keys[i]: jnp.arange(l[i], l[i + 1]) for i in range(len(keys))}

    def get(params, k):
        return params[indices[k]].reshape(shapes[keys.index(k)])

    # Input: x : (d, mesh_size), real
    # Output : (1, mesh_size), complex if params are complex
    def forward(params, x):
        h = x
        for i in range(1, 5):
            h = activation(jnp.dot(get(params, f"W{i}"), h) + get(params, f"b{i}"))
        return jnp.dot(get(params, "W_out"), h) + get(params, "b_out")

    return jit(forward), l[-1]


def make_forward_re_im(d, hidden_size, activation=jnp.tanh, depth=4):
    # The architecture of make_forward_dirichlet_bc (real weights, tanh, depth hidden layers) with two outputs, the
    # real and the imaginary part: u = out_0 + i out_1. Not holomorphic in the (real) parameters.
    keys = ["W1", "b1"]
    shapes = [(hidden_size, d), (hidden_size, 1)]
    for i in range(2, depth + 1):
        keys += [f"W{i}", f"b{i}"]
        shapes += [(hidden_size, hidden_size), (hidden_size, 1)]
    keys += ["W_out", "b_out"]
    shapes += [(2, hidden_size), (2, 1)]

    l = np.cumsum([0] + [el[0] * el[1] for el in shapes])
    indices = {keys[i]: jnp.arange(l[i], l[i + 1]) for i in range(len(keys))}

    def get(params, k):
        return params[indices[k]].reshape(shapes[keys.index(k)])

    # Input: x : (d, mesh_size), real
    # Output : (1, mesh_size), complex
    def forward(params, x):
        h = x
        for i in range(1, depth + 1):
            h = activation(jnp.dot(get(params, f"W{i}"), h) + get(params, f"b{i}"))
        out = jnp.dot(get(params, "W_out"), h) + get(params, "b_out")
        return (out[0] + 1j * out[1]).reshape(1, -1)

    return jit(forward), l[-1]


def make_laplacian_jacobian_re_im(d, hidden_size, depth=4):
    # For the network of make_forward_re_im with tanh (same parameter layout), batched over all nodes:
    # - forward_laplacian(params, x): u and Delta u at the nodes x (d, M), propagating value, gradient and Laplacian
    #   through the layers (h = tanh(z): grad h = s1 grad z, Delta h = s1 Delta z + s2 |grad z|^2, s_k = tanh^(k)(z))
    # - jacobian(params, x, a, b): the rows of Re J and Im J, J = a du/dparams + b d(Delta u)/dparams (a, b complex),
    #   shape (2, M, n_params), by one backward pass per row type through the forward Laplacian graph (a may also be
    #   one coefficient per node, shape (M,), e.g. 1 / tau + i theta V(x)); every weight
    #   block is a sum of outer products per node, so all nodes are handled by batched array operations.
    shapes = [(hidden_size, d), (hidden_size, 1)]
    for _ in range(depth - 1):
        shapes += [(hidden_size, hidden_size), (hidden_size, 1)]
    shapes += [(2, hidden_size), (2, 1)]
    l = np.cumsum([0] + [el[0] * el[1] for el in shapes])

    def unpack(params):
        return [params[l[i]:l[i + 1]].reshape(shapes[i]) for i in range(len(shapes))]

    def forward_pass(params, x):
        p = unpack(params)
        M = x.shape[1]
        h, G, lap = x.T, jnp.broadcast_to(jnp.eye(d), (M, d, d)), jnp.zeros((M, d))
        cache = []
        for i in range(depth):
            W, b = p[2 * i], p[2 * i + 1]
            z, Gz, lz = h @ W.T + b[:, 0], jnp.einsum("mid,hi->mhd", G, W), lap @ W.T
            t = jnp.tanh(z)
            s1 = 1 - t ** 2
            s2 = -2 * t * s1
            s3 = s1 * (4 * t ** 2 - 2 * s1)
            cache.append((h, G, lap, Gz, lz, s1, s2, s3))
            h, G, lap = t, s1[..., None] * Gz, s1 * lz + s2 * jnp.sum(Gz ** 2, axis=-1)
        return p, h, lap, cache

    def forward_laplacian(params, x):
        p, h, lap, _ = forward_pass(params, x)
        W, b = p[-2], p[-1]
        out, out_lap = h @ W.T + b[:, 0], lap @ W.T
        return out[:, 0] + 1j * out[:, 1], out_lap[:, 0] + 1j * out_lap[:, 1]

    def backward(p, h, lap, cache, alpha, beta):
        # gradient of sum_c alpha_c out_c + beta_c (Delta out)_c per node, in the parameter layout (alpha: (2,) or
        # per node (M, 2))
        M = h.shape[0]
        W_out = p[-2]
        alpha_ = alpha if alpha.ndim == 2 else alpha[None]
        grads = [alpha_[:, :, None] * h[:, None, :] + beta[None, :, None] * lap[:, None, :],
                 jnp.broadcast_to(alpha, (M, 2))]
        h_bar = jnp.broadcast_to(alpha @ W_out, h.shape)
        lap_bar = jnp.broadcast_to(beta @ W_out, h.shape)
        G_bar = jnp.zeros(h.shape + (d,))
        for i in reversed(range(depth)):
            W = p[2 * i]
            h_prev, G_prev, lap_prev, Gz, lz, s1, s2, s3 = cache[i]
            lz_bar = lap_bar * s1
            Gz_bar = G_bar * s1[..., None] + 2 * (lap_bar * s2)[..., None] * Gz
            z_bar = (h_bar * s1 + s2 * jnp.sum(G_bar * Gz, axis=-1)
                     + lap_bar * (s2 * lz + s3 * jnp.sum(Gz ** 2, axis=-1)))
            W_bar = (z_bar[:, :, None] * h_prev[:, None, :] + jnp.einsum("mhd,mid->mhi", Gz_bar, G_prev)
                     + lz_bar[:, :, None] * lap_prev[:, None, :])
            grads = [W_bar, z_bar] + grads
            h_bar, G_bar, lap_bar = z_bar @ W, jnp.einsum("mhd,hi->mid", Gz_bar, W), lz_bar @ W
        return jnp.concatenate([g.reshape(M, -1) for g in grads], axis=1)

    def jacobian(params, x, a, b):
        p, h, lap, cache = forward_pass(params, x)
        a, b = jnp.asarray(a, dtype=jnp.complex128), jnp.asarray(b, dtype=jnp.complex128)
        # Re J = Re(a) du_re - Im(a) du_im + Re(b) dlap_re - Im(b) dlap_im, Im J likewise
        re = backward(p, h, lap, cache, jnp.stack([a.real, -a.imag], axis=-1), jnp.stack([b.real, -b.imag]))
        im = backward(p, h, lap, cache, jnp.stack([a.imag, a.real], axis=-1), jnp.stack([b.imag, b.real]))
        return jnp.stack([re, im])

    return jit(forward_laplacian), jit(jacobian)
