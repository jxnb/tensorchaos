import torch
from torch import Tensor
from numpy.typing import NDArray
from collections.abc import Callable
from functools import partial


class CircuitLayer(torch.nn.Module):
    def __init__(
        self,
        scopes: NDArray | Tensor,
        children_idx: NDArray | Tensor | None,
        param_init: Callable | dict | None = None,
    ):
        super().__init__()
        self.weights = None
        self.register_buffer(
            "scopes",
            torch.tensor(scopes, dtype=torch.long) if not isinstance(scopes, Tensor) else scopes,
        )
        if children_idx is None:
            self.register_buffer("children_idx", None)
        else:
            self.register_buffer(
                "children_idx",
                (
                    torch.tensor(children_idx, dtype=torch.long)
                    if not isinstance(children_idx, Tensor)
                    else children_idx
                ),
            )
        self.register_buffer("mask_dims", torch.tensor([2], dtype=torch.long))

        if param_init is None:
            param_init = torch.nn.init.normal_
        elif isinstance(param_init, dict):
            param_init = partial(torch.nn.init.normal_, **param_init)
        self.param_init = param_init

        self.register_buffer("weight_mask", None)
        self.register_buffer("weights_fixed", None)
        self.register_buffer("active_repetitions", None)

    def forward(self):
        pass

    def reset_parameters(self):
        self.param_init(self.weights)

    def w(self):
        return self.weights

    @property
    def n_inputs(self):
        if self.children_idx is not None:
            return self.children_idx[0].shape[1]
        else:
            return torch.count_nonzero(self.scopes[0] != -1).item()

    @property
    def n_outputs(self):
        return self.scopes.shape[1]

    @property
    def n_repetitions(self):
        return self.scopes.shape[0]

    @property
    def n_sums(self):
        return self.weights.shape[-2]
