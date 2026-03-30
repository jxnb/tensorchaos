import torch
from torch import Tensor
import torch.nn.functional as F
from numpy.typing import NDArray
from collections.abc import Callable

from tensorchaos.circuits.layers.base import CircuitLayer


class SumProductLayer(CircuitLayer):
    def __init__(
        self,
        scopes: NDArray | Tensor,
        children_idx: NDArray | Tensor,
        param_init: Callable | None = None,
    ):
        super().__init__(scopes, children_idx, param_init)
        self.pad = True if torch.any(self.children_idx == -1) else False

    def _get_left_right_children(self, x):
        if x.ndim == 4:
            return (
                torch.take_along_dim(x, self.children_idx[:, :, 0][None, :, None, :], dim=-1),
                torch.take_along_dim(x, self.children_idx[:, :, 1][None, :, None, :], dim=-1),
            )
        # for forward_cov and forward_Exy
        elif x.ndim == 5:
            return (
                torch.take_along_dim(x, self.children_idx[:, :, 0][None, :, None, None, :], dim=-1),
                torch.take_along_dim(x, self.children_idx[:, :, 1][None, :, None, None, :], dim=-1),
            )

    def forward(self, x):
        # Input shape: B x R x S x N
        # Output shape: B x R x O x M (inner layers) or B x O (output layer)

        if self.pad:
            x = F.pad(x, (0, 1), value=1)

        left_child, right_child = self._get_left_right_children(x)
        return self._einsum_op(left_child, right_child, self.w())

    @staticmethod
    def _einsum_op(left_child, right_child, weights):
        raise NotImplementedError

    @staticmethod
    def _einsum_cov(left_child, right_child, weights):
        raise NotImplementedError

    @staticmethod
    def _einsum_ExEy(Ex, Ey):
        raise NotImplementedError

    def forward_E(self, x):
        with torch.no_grad():
            return self(x)

    def forward_cov(self, x_cov, x_E):
        """
        ExEy:

        Hadamard layer:
        E[s_o]E[s_u] = \\Sum_i \\Sum_j w_i,o w_j,u * E[f_i g_i] E[f_j g_j]
                     = \\Sum_i \\Sum_j w_i,o w_j,u * E[f_i]E[g_i] E[f_j]E[g_j]

        Kronecker layer:
        E[s_o]E[s_u] = \\Sum_i \\Sum_k \\Sum_j \\Sum_l w_i,o w_k,o w_j,u w_l,u * E[f_i g_k] E[f_j g_l]
                     = \\Sum_i \\Sum_k \\Sum_j \\Sum_l w_i,o w_k,o w_j,u w_l,u * E[f_i]E[f_j] E[g_k]E[g_l]

        Exy:

        Hadamard layer:
        E[s_o s_u] = \\Sum_i \\Sum_j w_i,o w_j,u * E[f_i g_i f_j g_j]
                   = \\Sum_i \\Sum_j w_i,o w_j,u * E[f_i f_j] E[g_i g_j]

        Kronecker layer:
        E[s_o s_u] = \\Sum_i \\Sum_k \\Sum_j \\Sum_l w_i,o w_k,o w_j,u w_l,u * E[f_i g_k f_j g_l]
                   = \\Sum_i \\Sum_k \\Sum_j \\Sum_l w_i,o w_k,o w_j,u w_l,u * E[f_i f_j] E[g_k g_l]
        """
        with torch.no_grad():
            if self.pad:
                x_cov = torch.cat(
                    [x_cov, torch.ones(*x_cov.shape[:4], 1, device=x_cov.device)], dim=-1
                )

            # cov(f_i, f_j), cov(g_k, g_l)
            left_child_cov, right_child_cov = self._get_left_right_children(x_cov)

            x_ExEy = self._einsum_ExEy(x_E, x_E)
            if self.pad:
                x_ExEy = torch.cat(
                    [x_ExEy, torch.ones(*x_ExEy.shape[:4], 1, device=x_cov.device)], dim=-1
                )

            # IxJ matrices with entries E[f_i]E[f_j], E[g_i]E[g_j]
            left_child_ExEy, right_child_ExEy = self._get_left_right_children(x_ExEy)

            # IxJ matrices with entries E[f_i f_j] and E[g_i g_j]
            left_child_Exy = left_child_cov + left_child_ExEy
            right_child_Exy = right_child_cov + right_child_ExEy

            weights = self.w()
            ExEy = self._einsum_cov(left_child_ExEy, right_child_ExEy, weights)
            Exy = self._einsum_cov(left_child_Exy, right_child_Exy, weights)
            return Exy - ExEy

    def forward_Exy(self, x_Exy):
        with torch.no_grad():
            if self.pad:
                x_Exy = torch.cat(
                    [x_Exy, torch.ones(*x_Exy.shape[:4], 1, device=x_Exy.device)], dim=-1
                )

            left_child, right_child = self._get_left_right_children(x_Exy)

            weights = self.w()
            return self._einsum_cov(left_child, right_child, weights)


class HadamardSumProductLayer(SumProductLayer):
    def __init__(
        self,
        n_sums_in: int,
        n_sums: int,
        scopes: NDArray | Tensor,
        children_idx: NDArray | Tensor,
        param_init: Callable | None = None,
        dtype=torch.float32,
    ):
        super().__init__(scopes, children_idx, param_init)

        self.weights = torch.nn.Parameter(
            torch.zeros(self.n_repetitions, n_sums_in, n_sums, self.n_outputs, dtype=dtype)
        )
        self.mask_dims = torch.tensor([1, 2], dtype=torch.long)

        self.reset_parameters()

    @staticmethod
    def _einsum_op(left_child, right_child, weights):
        return torch.einsum("brip, brip, riop -> brop", left_child, right_child, weights)

    @staticmethod
    def _einsum_cov(left_child, right_child, weights):
        return torch.einsum(
            "brijp, brijp, riop, rjup -> broup", left_child, right_child, weights, weights
        )

    @staticmethod
    def _einsum_ExEy(Ex, Ey):
        return torch.einsum("brin, brjn -> brijn", Ex, Ey)

    @staticmethod
    def _einsum_outer(left_child, right_child, weights):
        return torch.einsum(
            "brijp, brijp, riop, rjup -> broup", left_child, right_child, weights, weights
        )

    @staticmethod
    def _products(left_child, right_child):
        return left_child * right_child


class KroneckerSumProductLayer(SumProductLayer):
    def __init__(
        self,
        n_sums_in: int,
        n_sums: int,
        scopes: NDArray | Tensor,
        children_idx: NDArray | Tensor,
        param_init: Callable | None = None,
        dtype=torch.float32,
    ):
        super().__init__(scopes, children_idx, param_init)

        self.weights = torch.nn.Parameter(
            torch.zeros(
                self.n_repetitions, n_sums_in, n_sums_in, n_sums, self.n_outputs, dtype=dtype
            )
        )
        self.mask_dims = torch.tensor([1, 2, 3], dtype=torch.long)

        self.reset_parameters()

    @staticmethod
    def _einsum_op(left_child, right_child, weights):
        return torch.einsum("brip, brjp, rijop -> brop", left_child, right_child, weights)

    @staticmethod
    def _einsum_cov(left_child, right_child, weights):
        return torch.einsum(
            "brijp, brklp, rikop, rjlup -> broup", left_child, right_child, weights, weights
        )

    @staticmethod
    def _einsum_ExEy(Ex, Ey):
        return torch.einsum("brin, brjn -> brijn", Ex, Ey)

    @staticmethod
    def _einsum_outer(left_child, right_child, weights):
        return torch.einsum(
            "brijp, brklp, rikop, rjlup -> broup", left_child, right_child, weights, weights
        )

    @staticmethod
    def products(left_child, right_child):
        return left_child.unsqueeze(3) * right_child.unsqueeze(2)


class HadamardOutputLayer(SumProductLayer):
    def __init__(
        self,
        n_outputs: int,
        n_sums_in: int,
        scopes: NDArray | Tensor,
        children_idx: NDArray | Tensor,
        param_init: Callable | None = None,
        dtype=torch.float32,
    ):
        super().__init__(scopes, children_idx, param_init)

        self.weights = torch.nn.Parameter(
            torch.zeros(self.n_repetitions, n_sums_in, n_outputs, 1, dtype=dtype)
        )
        self.mask_dims = torch.tensor([1], dtype=torch.long)

        self.reset_parameters()

    @staticmethod
    def _einsum_op(left_child, right_child, weights):
        return torch.einsum("brip, brip, riop -> bo", left_child, right_child, weights)

    @staticmethod
    def _einsum_cov(left_child, right_child, weights):
        return torch.einsum(
            "brijp, brijp, riop, rjup -> bou", left_child, right_child, weights, weights
        )

    @staticmethod
    def _einsum_ExEy(Ex, Ey):
        return torch.einsum("brin, brjn -> brijn", Ex, Ey)

    @staticmethod
    def einsum_outer(left_child, right_child, weights):
        return torch.einsum(
            "brijp, brijp, riop, rjup -> broup", left_child, right_child, weights, weights
        )


class KroneckerOutputLayer(SumProductLayer):
    def __init__(
        self,
        n_outputs: int,
        n_sums_in: int,
        scopes: NDArray | Tensor,
        children_idx: NDArray | Tensor,
        param_init: Callable | None = None,
        dtype=torch.float32,
    ):
        super().__init__(scopes, children_idx, param_init)

        self.weights = torch.nn.Parameter(
            torch.zeros(self.n_repetitions, n_sums_in, n_sums_in, n_outputs, 1, dtype=dtype)
        )
        self.mask_dims = torch.tensor([1, 2], dtype=torch.long)

        self.reset_parameters()

    @staticmethod
    def _einsum_op(left_child, right_child, weights):
        return torch.einsum("brip, brjp, rijop -> bo", left_child, right_child, weights)

    @staticmethod
    def _einsum_cov(left_child, right_child, weights):
        return torch.einsum(
            "brijp, brklp, rikop, rjlup -> bou", left_child, right_child, weights, weights
        )

    @staticmethod
    def _einsum_ExEy(Ex, Ey):
        return torch.einsum("brin, brjn -> brijn", Ex, Ey)

    @staticmethod
    def _einsum_outer(left_child, right_child, weights):
        return torch.einsum(
            "brijp, brklp, rikop, rjlup -> broup", left_child, right_child, weights, weights
        )
