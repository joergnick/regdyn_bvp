import pickle, time, sys, numpy as np
import fast_scheme as F
Q,G,M,jnp,jax=F.Q,F.G,F.M,F.jnp,F.jax
import run_qr
eps,N,k=float(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3])
fr=pickle.load(open(G.frames_file(eps,N),'rb'))
w0,act=np.asarray(fr[k][:M.N_PARAMS]),np.asarray(fr[k][M.N_PARAMS:]); w=w0+(np.asarray(fr[k+1][:M.N_PARAMS])-w0)/(N//8)
tau=0.4/N; c=1.5*eps**2/tau**2; d=(w-w0)/3
wj,w0j,aj=jnp.array(w),jnp.array(w0),jnp.array(act)
def T(name,f,k=5):
    f(); t=time.time()
    for _ in range(k): out=f()
    print(f"{name:30s} {(time.time()-t)/k*1e3:7.1f} ms"); return out
nodes,weights,_=Q.build_nodes(Q.packet_data(w,act),Q.packet_data(w0,act)); print(nodes.shape[1],'nodes')
ch=list(F.chunks(nodes,weights))
T('dirs all chunks',lambda: jax.block_until_ready([F.volume_dirs(wj,w0j,aj,tau,nd,wt) for nd,wt in ch]))
Gm,g,rows=T('normal_equations',lambda: F.normal_equations(w,w0,act,tau,nodes,weights))
fac=T('factor',lambda: F.factor(Gm,c))
du=F.solve_with(fac,g-c*d)
T('ls_gradient (refinement)',lambda: F.ls_gradient(w,w0,act,tau,nodes,weights,du,rows))
T('full update',lambda: F.gauss_newton_update(w,w0,act,tau,eps))
