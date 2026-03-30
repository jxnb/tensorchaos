import torch
from torch.nn.modules.batchnorm import BatchNorm2d


class CircuitBatchNorm2d(BatchNorm2d):
    """Extension to the standard torch BatchNorm layer to support forward passes for tractable
    inference in DeepPCE."""

    def get_batch_norm_coeffs(self):
        w = self._parameters["weight"] / torch.sqrt(self._buffers["running_var"] + self.eps)
        b = self._parameters["bias"] - (
            (self._parameters["weight"] * self._buffers["running_mean"])
            / torch.sqrt(self._buffers["running_var"] + self.eps)
        )
        return w[None, :, None, None], b[None, :, None, None]

    def forward_E(self, x_E):
        w, b = self.get_batch_norm_coeffs()
        return w * x_E + b

    def forward_E_cond(self, x_E):
        return self.forward_E(x_E)

    def forward_cov(self, x_cov):
        w, _ = self.get_batch_norm_coeffs()
        cov_norm = w[..., None] ** 2 * x_cov
        return cov_norm

    def forward_cov_cond(self, x_cov):
        return self.forward_cov(x_cov)

    def forward_Exy(self, x_Exy, x_E):
        w, b = self.get_batch_norm_coeffs()
        return (
            w[..., None] ** 2 * x_Exy
            + w[..., None] * b[..., None] * (x_E.unsqueeze(3) + x_E.unsqueeze(2))
            + b[..., None] ** 2
        )
