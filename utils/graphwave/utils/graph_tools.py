"""Graph Laplacian utilities."""
import numpy as np
import scipy as sc


def laplacian(a):
        n_nodes, _ = a.shape
        posinv = np.vectorize(lambda x:  float(1.0)/np.sqrt(x) if x>1e-10 else 0.0)
        d = sc.sparse.diags(np.array(posinv(a.sum(0))).reshape([-1,]),0)
        lap = sc.sparse.eye(n_nodes) - d.dot(a.dot(d))
        return lap
