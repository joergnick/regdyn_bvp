import sys

import problem

# one FD grid of the reference: python run_fd.py h [order] (the reference: problem.FD_H and 2 FD_H, FD_ORDER)
h = float(sys.argv[1])
problem.fd_reference(h, order=int(sys.argv[2]) if len(sys.argv) > 2 else problem.FD_ORDER)
print("done", flush=True)
