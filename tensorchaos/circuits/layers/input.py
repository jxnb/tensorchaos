import torch
import torch.nn.functional as F
from torch import Tensor
from numpy.typing import NDArray
from collections.abc import Callable

from tensorchaos.circuits.layers.base import CircuitLayer
from tensorchaos.circuits.layers.polynomial import PolynomialExpansionLayer
from tensorchaos.polynomials import hermite_polynomials, legendre_polynomials


class InputLayer(CircuitLayer):
    def __init__(self, scopes: NDArray | Tensor, param_init: Callable | None = None):
        super().__init__(scopes, children_idx=None, param_init=param_init)


class TensorProductLayer(InputLayer):
    def __init__(
        self,
        expansion_layer: PolynomialExpansionLayer,
        scopes: Tensor,
        tensor_product_multiindex: Tensor,
        n_sums: int,
        param_init: Callable | None = None,
        dtype=torch.float32,
    ):
        super().__init__(scopes, param_init)

        self.polynomial_expansion_layer = expansion_layer
        n_tensor_products = tensor_product_multiindex.shape[1]
        self.register_buffer("tensor_product_idx", tensor_product_multiindex)  # R x P x C

        self.weights = torch.nn.Parameter(
            torch.zeros(self.n_repetitions, self.n_outputs, n_sums, n_tensor_products, dtype=dtype)
        )  # R x M x S x P
        self.reset_parameters()

    def forward(self, x):
        # Input shape: B x N
        # Output shape: B x R x S x M

        x = self.polynomial_expansion_layer(x)  # B x N x D
        tensor_prods = self._tensor_products(x)  # B x R x M x P
        weights = self.w()
        return torch.einsum("brnp, rnsp -> brsn", tensor_prods, weights)  # B x R x S x M

    def _tensor_products(self, x):
        # pad dummy indices at input and expansion dimensions in case of different scope sizes
        x = F.pad(x, (0, 1, 0, 1), value=1)
        return torch.prod(
            x[:, self.scopes.unsqueeze(2), self.tensor_product_idx.unsqueeze(1)], -1
        )  # B x R x M x P

    def reset_parameters(self):
        if hasattr(self.polynomial_expansion_layer, "reset_parameters"):
            self.polynomial_expansion_layer.reset_parameters()
        self.param_init(self.weights)

    @property
    def n_outputs(self):
        return self.scopes.shape[1]


class PCEInputLayer(TensorProductLayer):
    def __init__(
        self,
        n_sums: int,
        scopes: Tensor,
        tensor_product_multiindex: Tensor,
        expansion: str = "hermite",
        param_init: Callable | None = None,
        dtype=torch.float32,
    ):

        max_order = torch.max(tensor_product_multiindex)
        if expansion == "hermite":
            polynomial_coeffs = hermite_polynomials(max_order)
        elif expansion == "legendre":
            polynomial_coeffs = legendre_polynomials(max_order)
        else:
            raise AssertionError(f"Unknown orthogonal polynomial expansion: {expansion}")

        expansion_layer = PolynomialExpansionLayer(polynomial_coeffs)

        super().__init__(
            expansion_layer,
            scopes,
            tensor_product_multiindex,
            n_sums,
            param_init=param_init,
            dtype=dtype,
        )

    def forward_E(self):
        """Compute E[Y] for every polynomial chaos leaf x in {f_1, f_2, ... f_n}. From the orthogonality
        condition of Polynomial Chaos expansions follows that E[Y] = w_x_0.
        """

        with torch.no_grad():
            weights = torch.clone(self.w())
            weights[1:, ...] *= 0
            return weights[..., 0].transpose(dim0=1, dim1=2).unsqueeze(0)  # R N S P -> B R S N

    def forward_E_cond(self, fix_inputs, fix_values):
        with torch.no_grad():
            fix_values = self.polynomial_expansion_layer(fix_values)

            n_batches = fix_inputs.shape[0]
            degrees = self.polynomial_expansion_layer.coeffs.shape[0]
            x = torch.zeros((n_batches, self.n_inputs, degrees), dtype=self.weights.dtype).to(
                self.weights.device
            )
            x[..., 0] = 1
            x[:, fix_inputs, :] = fix_values
            tensor_product_E = self._tensor_products(x)
            weights = torch.clone(self.w())
            return torch.einsum("brnp, rnsp -> brsn", tensor_product_E, weights)

    def forward_cov(self):
        """Compute the covariance matrix of all leaf polynomial chaoses f_1 to f_n.

        | cov(f_1, f_1) . . . cov(f_1, f_n) |
        |       .       .           .       |
        |       .         .         .       |
        |       .           .       .       |
        | cov(f_n, f_1) . . . cov(f_n, f_n) |

        """

        with torch.no_grad():
            weights = torch.clone(self.w())
            weights[0, ..., 0] = 0
            return torch.einsum("rnip, rnjp -> rijn", weights, weights).unsqueeze(0)

    def forward_cov_cond(self, fix_inputs, fix_values):
        """Compute the conditional covariance matrix of all leaf polynomial chaoses f_1 to f_n.

        | cov(f_1 | X_c = x, f_1 | X_c = x) . . . cov(f_n | X_c = x, f_1 | X_c = x)  |
        |                  .                .                      .                 |
        |                  .                  .                    .                 |
        |                  .                    .                  .                 |
        | cov(f_n | X_c = x, f_1 | X_c = x) . . . cov(f_n | X_c = x, f_n | X_c = x)  |

        """
        with torch.no_grad():
            fix_values = self.polynomial_expansion_layer(fix_values)

            n_batches = fix_inputs.shape[0]
            degrees = self.polynomial_expansion_layer.coeffs.shape[0]
            x = torch.ones((n_batches, self.n_inputs, degrees), dtype=self.weights.dtype).to(
                self.weights.device
            )
            x[:, fix_inputs, :] = fix_values
            conditionals_tensor_prods = self._tensor_products(x)

            mask = self._cov_cond_mask(fix_inputs)
            weights = torch.clone(self.w())
            return torch.einsum(
                "rnik, rnjl, brnk, brnl, rnkl -> brijn",
                weights,
                weights,
                conditionals_tensor_prods,
                conditionals_tensor_prods,
                mask,
            )

    def forward_Exy(self):
        """Compute expected values of outer product of all leaf polynomial chaoses f_1 to f_n.

        | E[f_1 f_1] . . . E[f_1 f_n] |
        |      .     .          .     |
        |      .       .        .     |
        |      .         .      .     |
        | E[f_n f_1] . . . E[f_n f_n] |

        """

        with torch.no_grad():
            weights = torch.clone(self.w())
            return torch.einsum("rnip, rnjp -> rijn", weights, weights).unsqueeze(0)

    def forward_Exy_cond(self, fix_inputs, fix_values):
        """Compute conditional expected values of outer product of all leaf polynomial chaoses f_1 to f_n.

        | E[f_1(X | X_c = x) f_1(X | X_c = x)] . . . E[f_1(X | X_c = x) f_n(X | X_c = x)] |
        |                   .                  .                       .                  |
        |                   .                    .                     .                  |
        |                   .                      .                   .                  |
        | E[f_n(X | X_c = x) f_1(X | X_c = x)] . . . E[f_n(X | X_c = x) f_n(X | X_c = x)] |

        """

        with torch.no_grad():
            fix_values = self.polynomial_expansion_layer(fix_values)

            n_batches = fix_inputs.shape[0]
            degrees = self.polynomial_expansion_layer.coeffs.shape[0]
            x = torch.ones((n_batches, self.n_inputs, degrees), dtype=self.weights.dtype).to(
                self.weights.device
            )
            x[:, fix_inputs, :] = fix_values
            conditionals_tensor_prods = self._tensor_products(x)

            mask = self._Exy_cond_mask(fix_inputs)
            weights = torch.clone(self.w())
            return torch.einsum(
                "rnik, rnjl, brnk, brnl, rnkl -> brijn",
                weights,
                weights,
                conditionals_tensor_prods,
                conditionals_tensor_prods,
                mask,
            )

    def forward_cov_E_cond(self, fix_inputs):
        """Compute the covariance matrix of conditional expectations of all leaf polynomial chaoses f_1 to f_n.

        | cov(E[f_1 | X_c], E[f_1 | X_c]) . . . cov(E[f_1 | X_c], E[f_n | X_c]) |
        |                 .               .                     .               |
        |                 .                 .                   .               |
        |                 .                   .                 .               |
        | cov(E[f_n | X_c], E[f_1 | X_c]) . . . cov(E[f_n | X_c], E[f_n | X_c]) |

        """

        with torch.no_grad():
            mask = self._Exy_E_cond_mask(fix_inputs)
            weights = torch.clone(self.w())
            weights[0, ..., 0] = 0
            return torch.einsum("rnik, rnjl, brnkl -> brijn", weights, weights, mask)

    def forward_Exy_E_cond(self, fix_inputs):
        """Compute the matrix of expectations of outer products of conditional expectations of all
        leaf polynomial chaoses f_1 to f_n.

        | E[E[f_1 | X_c] E[f_1 | X_c]] . . . E[E[f_1 | X_c] E[f_n | X_c]] |
        |              .               .                  .               |
        |              .                 .                .               |
        |              .                   .              .               |
        | E[E[f_n | X_c] E[f_1 | X_c]] . . . E[E[f_n | X_c] E[f_n | X_c]] |

        """

        with torch.no_grad():
            mask = self._Exy_E_cond_mask(fix_inputs)
            weights = torch.clone(self.w())
            return torch.einsum("rnik, rnjl, brnkl -> brijn", weights, weights, mask)

    def _Exy_cond_mask(self, fix_inputs):
        """Create an outer product mask a^T a M_(r, n, p, p) with

        1 if V_m != {} and a = b for all X_d in V_m
        1 id V_m = {}
        0 otherwise

        where V_m \\subseteq V is the set of marginal variables in scope V \\subseteq X.

        The mask has shape shape R, N, P, P with:
            R: number of circuits
            N: number of scopes
            P: number of tensor products/multiindices in a
        """

        with torch.no_grad():
            mask = torch.zeros(
                (*self.weights.shape[:2], self.weights.shape[3], self.weights.shape[3]),
                device=self.weights.device,
                dtype=self.weights.dtype,
            )

            conditionals_mask = torch.isin(self.scopes, fix_inputs)
            conditionals_mask_with_pad = torch.clone(conditionals_mask)
            conditionals_mask_with_pad[self.scopes == -1] = True

            marginals_mask = ~torch.isin(self.scopes, fix_inputs)
            marginals_mask_with_pad = torch.clone(marginals_mask)
            marginals_mask_with_pad[self.scopes == -1] = True

            #  V_m = {}
            mask.masked_fill_(torch.all(conditionals_mask_with_pad, dim=-1)[..., None, None], 1)

            #  V_c = {}
            mask.diagonal(dim1=-2, dim2=-1).copy_(
                torch.masked_fill(
                    mask.diagonal(dim1=-2, dim2=-1),
                    torch.all(marginals_mask_with_pad, dim=-1)[..., None],
                    1,
                )
            )

            #  V_m != {} and V_c != {}
            mixed_scopes = torch.any(marginals_mask, dim=-1) & ~torch.all(
                marginals_mask_with_pad, dim=-1
            )
            marginals_midx = marginals_mask.unsqueeze(-1) * torch.transpose(
                self.tensor_product_idx, 1, 2
            ).unsqueeze(1)
            marginals_same_midx = torch.all(
                marginals_midx.unsqueeze(-1) == marginals_midx.unsqueeze(-2), dim=-3
            )
            mask.masked_fill_(mixed_scopes[..., None, None] & marginals_same_midx, 1)

            return mask

    def _cov_cond_mask(self, fix_inputs):
        """Create an outer product mask a^T a M_(r, n, p, p) with

        1 if V_m != {} and a = b != 0 for all X_d in V_m
        1 id V_m = {}
        0 otherwise

        where V_m \\subseteq V is the set of marginal variables in scope V \\subseteq X.

        The mask has shape shape R, N, P, P with:
            R: number of circuits
            N: number of scopes
            P: number of tensor products/multiindices in a
        """

        with torch.no_grad():
            mask = self._Exy_cond_mask(fix_inputs)

            conditionals_mask = torch.isin(self.scopes, fix_inputs)
            conditionals_mask_with_pad = torch.clone(conditionals_mask)
            conditionals_mask_with_pad[self.scopes == -1] = True

            marginals_mask = ~torch.isin(self.scopes, fix_inputs)
            marginals_mask_with_pad = torch.clone(marginals_mask)
            marginals_mask_with_pad[self.scopes == -1] = True
            all_zero_midx = torch.all(self.tensor_product_idx == 0, dim=-1)
            all_zero_outer_mask = all_zero_midx.unsqueeze(-1) * all_zero_midx.unsqueeze(-2)

            # V_m = {}
            conditionals_only_scopes = torch.all(conditionals_mask_with_pad, dim=-1)
            mask.masked_fill_(conditionals_only_scopes[..., None, None], 0)

            # V_c = {}
            marginals_only_scopes = torch.all(marginals_mask_with_pad, dim=-1)
            mask.masked_fill_(
                marginals_only_scopes[..., None, None] & all_zero_outer_mask[:, None, ...], 0
            )

            # V_m != {} and V_c != {}
            mixed_scopes = torch.any(marginals_mask, dim=-1) & ~torch.all(
                marginals_mask_with_pad, dim=-1
            )
            marginals_midx = marginals_mask.unsqueeze(-1) * torch.transpose(
                self.tensor_product_idx, 1, 2
            ).unsqueeze(1)
            allzero_mixed_idx = torch.all(marginals_midx == 0, dim=-2)
            allzero_outer_mixed_idx = allzero_mixed_idx.unsqueeze(-1) * allzero_mixed_idx.unsqueeze(
                -2
            )
            mask.masked_fill_(mixed_scopes[..., None, None] & allzero_outer_mixed_idx, 0)
            return mask

    def _Exy_E_cond_mask(self, fix_inputs):
        """
        1 if X_c = {} and a, b = 0
        1 if X_m = {} and a = b
        1 if X_c != {} and X_m != {} and a, b = 0 for all X_d in X_m and a = b for all X_d in X_c
        0 otherwise
        """
        with torch.no_grad():
            mask = torch.zeros(
                (
                    fix_inputs.shape[0],
                    *self.weights.shape[:2],
                    self.weights.shape[3],
                    self.weights.shape[3],
                ),
                device=self.weights.device,
                dtype=self.weights.dtype,
            )

            conditionals_mask = torch.isin(self.scopes, fix_inputs)
            conditionals_mask_with_pad = torch.clone(conditionals_mask)
            conditionals_mask_with_pad[self.scopes == -1] = True

            marginals_mask = ~torch.isin(self.scopes, fix_inputs)
            marginals_mask_with_pad = torch.clone(marginals_mask)
            marginals_mask_with_pad[self.scopes == -1] = True

            #  V_m = {}
            mask.diagonal(dim1=-2, dim2=-1).copy_(
                torch.masked_fill(
                    mask.diagonal(dim1=-2, dim2=-1),
                    torch.all(conditionals_mask_with_pad, dim=-1)[..., None],
                    1,
                )
            )

            #  V_c = {}
            marginals_only_scopes = torch.all(marginals_mask_with_pad, dim=-1)
            all_zero_midx = torch.all(self.tensor_product_idx == 0, dim=-1)
            all_zero_outer_mask = all_zero_midx.unsqueeze(-1) * all_zero_midx.unsqueeze(-2)

            mask.masked_fill_(
                marginals_only_scopes[..., None, None] & all_zero_outer_mask[:, None, ...], 1
            )

            #  V_m != {} and V_c != {}
            mixed_scopes = torch.any(marginals_mask, dim=-1) & ~torch.all(
                marginals_mask_with_pad, dim=-1
            )
            marginals_midx = marginals_mask.unsqueeze(-1) * torch.transpose(
                self.tensor_product_idx, 1, 2
            ).unsqueeze(1)
            allzero_mixed_idx = torch.all(marginals_midx == 0, dim=-2)
            allzero_outer_mixed_idx = allzero_mixed_idx.unsqueeze(-1) * allzero_mixed_idx.unsqueeze(
                -2
            )

            mask.masked_fill_(
                mixed_scopes[..., None, None]
                & allzero_outer_mixed_idx
                & torch.eye(mask.shape[-1], device=mask.device, dtype=torch.bool)[None, None, ...],
                1,
            )

            return mask

    def _cov_E_cond_mask(self, fix_inputs):
        """
        1 if X_c = {} and a, b = 0
        1 if X_m = {} and a = b
        1 if X_c != {} and X_m != {} and a, b = 0 for all X_d in X_m and a = b for all X_d in X_c
        0 otherwise
        """
        with torch.no_grad():
            dtype = self.weights.dtype
            device = self.weights.device
            mask = torch.zeros(
                (
                    fix_inputs.shape[0],
                    *self.weights.shape[:2],
                    self.weights.shape[3],
                    self.weights.shape[3],
                ),
                device=device,
                dtype=dtype,
            )
            conditionals_mask = torch.isin(self.scopes, fix_inputs)
            conditionals_mask_with_pad = torch.clone(conditionals_mask)
            conditionals_mask_with_pad[self.scopes == -1] = True

            marginals_mask = ~torch.isin(self.scopes, fix_inputs)
            marginals_mask_with_pad = torch.clone(marginals_mask)
            marginals_mask_with_pad[self.scopes == -1] = True

            conditionals_only_scopes_idx = torch.argwhere(
                torch.all(conditionals_mask_with_pad, dim=-1)
            )
            if conditionals_only_scopes_idx.numel() > 0:
                i, j = conditionals_only_scopes_idx[:, 0], conditionals_only_scopes_idx[:, 1]
                mask[:, i, j, ...] = torch.eye(mask.shape[-1]).to(device)

            marginals_only_scopes_idx = torch.argwhere(torch.all(marginals_mask_with_pad, dim=-1))
            if marginals_only_scopes_idx.numel() > 0:
                first_rep_idx = marginals_only_scopes_idx[marginals_only_scopes_idx[:, 0] == 0]
                mask[:, first_rep_idx[:, 0], first_rep_idx[:, 1], 0, 0] = 1

            mixed_scopes_idx = torch.argwhere(
                torch.any(marginals_mask, dim=-1) & ~torch.all(marginals_mask_with_pad, dim=-1)
            )
            if mixed_scopes_idx.numel() > 0:
                marginals_midx_degrees = marginals_mask.unsqueeze(-1) * torch.transpose(
                    self.tensor_product_idx, 1, 2
                ).unsqueeze(1)
                marginals_all_zeros_mask = torch.zeros(
                    *marginals_midx_degrees.shape[:2],
                    marginals_midx_degrees.shape[-1],
                    device=device,
                    dtype=torch.long,
                )
                marginals_all_zeros_mask[mixed_scopes_idx[:, 0], mixed_scopes_idx[:, 1], ...] = 1
                marginals_all_zeros_mask *= torch.all(marginals_midx_degrees == 0, dim=-2)
                marginals_all_zeros_mask = marginals_all_zeros_mask.unsqueeze(
                    -1
                ) & marginals_all_zeros_mask.unsqueeze(-2)
                i, j = mixed_scopes_idx[:, 0], mixed_scopes_idx[:, 1]
                mask[:, i, j, ...] = marginals_all_zeros_mask[i, j, ...] * torch.eye(
                    mask.shape[-1], dtype=dtype
                ).to(device)
            return mask
