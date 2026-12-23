import json
import numpy as np
from jax import numpy as jnp
from architectures import Packets
from corner_network import DEFAULTS, reference

# error of the runs in results/packets_sampled.jsonl (without the time step part, relative to the norm of the solution) split into p and v, and v near the corner
if __name__ == "__main__":
    for line in open("results/packets_sampled.jsonl"):
        r = json.loads(line)
        c = r["config"]
        domain, (exact, midpoint) = reference({**DEFAULTS, "across": c.get("across")}, (3840, 120))
        net, m, near = Packets(r["n_params"] // 22, "poly", axis=True), domain.mass, np.hypot(*domain.x) < 0.1
        size, out = np.sqrt(np.sum(exact[0] ** 2, 1) @ m), []
        for j in range(6):
            e = np.asarray(net.values(jnp.array(r["params"][j + 1]), jnp.array(domain.x))[0]) - midpoint[j]
            v = np.sum(e[:, 1:] ** 2, 1)
            out.append(100 * np.sqrt([e[:, 0] ** 2 @ m, v @ m, (v * near) @ m]) / size)
        print(r["n_params"], ("L2", "H1")[c["alpha"]], "across", c.get("across"), *["| %s %s" % (n, " ".join("%.2f" % q for q in o)) for n, o in zip(("p", "v", "v near the corner"), np.array(out).T)], flush=True)
