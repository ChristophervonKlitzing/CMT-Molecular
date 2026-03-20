import numpy as np
import ot as pot
import torch


def torus_wasserstein(x0: torch.Tensor, x1: torch.Tensor) -> float:
    x0 = np.asarray(x0)
    x1 = np.asarray(x1)

    # weights:
    a, b = pot.unif(x0.shape[0]), pot.unif(x1.shape[0])

    # wrapped (circular) distances:
    x0 = x0[:, None]
    x1 = x1[None, :]
    dists = np.minimum(np.abs(x0 - x1), 2 * np.pi - np.abs(x0 - x1)) ** 2

    # Compute Wasserstein distance using POT
    dist_squared = pot.emd2(a, b, dists.sum(-1), numItermax=int(1e9))
    return np.sqrt(dist_squared).item()
