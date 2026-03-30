import torch
from numpy import ndarray
from collections.abc import Callable

from tensorchaos.circuits.layers.base import CircuitLayer


class PolynomialExpansionLayer(torch.nn.Module):
    def __init__(self, poly_coeffs: ndarray, dtype=torch.float32):
        super().__init__()

        self.n_terms = poly_coeffs.shape[0]
        self.register_buffer("coeffs", torch.tensor(poly_coeffs, dtype=dtype))
        self.register_buffer("exponents", torch.arange(self.n_terms))

    def expand(self, x):
        num_axis = len(x.shape)
        return (
            torch.tile(x.unsqueeze(-1), (1,) * num_axis + (len(self.exponents),)) ** self.exponents
        )

    def forward(self, x):
        # Input shape: (B x N), (B x C x N)
        # Output shape: B x N x D

        x_powers = self.expand(x)
        outputs = x_powers @ torch.t(self.coeffs).unsqueeze(0)
        return outputs


class TrainablePolynomialExpansionLayer(PolynomialExpansionLayer, CircuitLayer):
    def __init__(
        self,
        poly_coeffs: ndarray,
        n_circuits: int = 1,
        param_init: Callable | None = None,
        dtype=torch.float32,
    ):
        super().__init__(poly_coeffs, param_init, dtype=dtype)

        self.weights = torch.nn.Parameter(torch.zeros(n_circuits, self.n_terms, dtype=dtype))
        self.reset_parameters()

    def forward(self, x):
        out = super().forward(x)
        weights = self.w()
        return out * weights.unsqueeze(0)
