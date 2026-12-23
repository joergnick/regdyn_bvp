import sys

from manifold import *

# The errors of manifold.py once more, independently: fields on the nodes of the full problem against the reference with 3840 steps (corner_network.reference),
# (p, v) in L2(Omega) as for the networks of corner_network.py. usage: python manifold_check.py '{"n": 16}' ...
if __name__ == "__main__":
    from corner_network import DEFAULTS, reference
    basis = modes(48)
    domain, a, b, A = basis
    for text in sys.argv[1:]:
        t = train(json.loads(text))
        m = t["config"]["m"]
        M, z0 = Manifold(t), start_values(basis, [TEST], m)[0]
        for N in (240, 960):
            exact, midpoint = reference(DEFAULTS, (3840, N))[1]
            qs = simulate(M, A[:m, :m], z0, N, 1e-6)[0][N // 6::N // 6]
            z = np.array([np.asarray(M.z(q)) for q in qs])
            u = np.array([domain.fields(k @ a[:m], k @ b[:m]) for k in z])
            size = lambda q: np.sqrt(np.einsum("tmo,m->t", q ** 2, domain.mass))
            pc = lambda v: " ".join("%.2f" % (100 * q) for q in v)
            print(text, N, "against the full solution: total %s | without time step %s" % (pc(size(u - exact) / size(exact[:1])), pc(size(u - midpoint) / size(exact[:1]))), flush=True)
