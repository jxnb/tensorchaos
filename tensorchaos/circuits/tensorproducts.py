import numpy as np
import torch

from tensorchaos.indexgenerator import MultiIndexGenerator


def full_basis_tensor_products(expansion_order: int, n_vars: int) -> torch.Tensor:
    """Generate tensor of multi-indices for the full tensor product basis (including all polynomial
    interaction terms).

    Args:
        expansion_order (int): The maximum order of the polynomial expansion.
        n_vars (int): Number of input variables of the expansion.

    Returns:
        torch.Tensor: Tensor of multi-indices of shape (R, M, N), where R is the number of repetitions
            (circuits), M is the number of expansion terms and N is the number of variables in the
            of variables in the expansion.
    """
    idxgenerator = MultiIndexGenerator(expansion_order)
    multiindex_list = np.array(list(idxgenerator(n_vars)))
    return torch.tensor(multiindex_list, dtype=torch.long).unsqueeze(0)
