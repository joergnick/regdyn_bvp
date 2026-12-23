import pickle, time, numpy as np
import fast_scheme as F
Q,G,M,jnp,jax=F.Q,F.G,F.M,F.jnp,F.jax
import run_qr
fr=pickle.load(open(G.frames_file(2.0**-10,640),'rb'))
w0,act=np.asarray(fr[6][:M.N_PARAMS]),np.asarray(fr[6][M.N_PARAMS:]); w=w0+(np.asarray(fr[7][:M.N_PARAMS])-w0)/80
tau=0.4/640; wj,w0j,aj=jnp.array(w),jnp.array(w0),jnp.array(act)
nodes,weights,_=Q.build_nodes(Q.packet_data(w,act),Q.packet_data(w0,act)); m=nodes.shape[1]; print(m,'nodes')

def make_sub(sub):
    @jax.jit
    def f(nd, wt):
        n = nd.shape[1] // sub
        outs = jax.lax.map(lambda a: F.volume_dirs(wj, w0j, aj, tau, a[0], a[1]),
                           (nd.reshape(2, n, sub).transpose(1, 0, 2), wt.reshape(n, sub)))
        return outs[0].reshape(-1, 920), outs[1].reshape(-1, 920), outs[2].reshape(-1)
    return f
variants = {f"plain {s}": (s, None) for s in (512, 1024, 4096)}
variants.update({f"4096 as lax.map of {s}": (4096, make_sub(s)) for s in (256, 512, 1024)})
res = {k: [] for k in variants}
for rep in range(3):
    for name, (size, fn) in variants.items():
        ch = list(F.chunks(nodes, weights, size))
        call = (lambda nd, wt: F.volume_dirs(wj, w0j, aj, tau, nd, wt)) if fn is None else fn
        jax.block_until_ready([call(nd, wt) for nd, wt in ch[:2]])
        t = time.time(); jax.block_until_ready([call(nd, wt) for nd, wt in ch]); res[name].append(time.time() - t)
for k, v in res.items():
    print(f"{k:28s} min {min(v):.2f} s  median {np.median(v):.2f} s")
