import torch


def polynomial_chaos_normal_(weights, multi_indices=None, rank="sum", std=1.0, decay=(1 / torch.e)):
    with torch.no_grad():
        val = torch.randn_like(weights)
        if multi_indices is None:
            n = torch.arange(weights.shape[-1], device=weights.device)
        else:
            if rank == "sum":
                n = torch.sum(multi_indices, dim=-1).to(weights.device)
            elif rank == "max":
                n = torch.amax(multi_indices, dim=-1).to(weights.device)
        if n.ndim != 2:
            n = n.unsqueeze(0)
        val *= (std * decay**n).reshape((n.shape[0],) + (1,) * len(weights.shape[1:-1]) + (-1,))
        return weights.copy_(val)


def polynomial_chaos_uniform_(weights, multi_indices=None, rank="sum", a=-1, b=1, decay=0.25):
    with torch.no_grad():
        if multi_indices is None:
            n = torch.arange(weights.shape[-1], device=weights.device)
        else:
            if rank == "sum":
                n = torch.sum(multi_indices, dim=-1).to(weights.device)
            elif rank == "max":
                n = torch.amax(multi_indices, dim=-1).to(weights.device)
        if n.ndim != 2:
            n = n.unsqueeze(0)
        a = (a * decay**n).reshape((n.shape[0],) + (1,) * len(weights.shape[1:-1]) + (-1,))
        b = (b * decay**n).reshape((n.shape[0],) + (1,) * len(weights.shape[1:-1]) + (-1,))
        val = (b - a) * torch.rand_like(weights) + a
        return weights.copy_(val)


class Parameterization:
    def __init__(self, f, **fkwargs):
        self.init_f = f
        self.fkwargs = fkwargs

    def __call__(self, weights):
        self.init_f(weights, **self.fkwargs)


class PCEParameterization(Parameterization):
    def __init__(self, parameterization: Parameterization, decay, multi_indices, rank=None):
        if parameterization.init_f is torch.nn.init.normal_:
            self.init_f = polynomial_chaos_normal_
        elif parameterization.init_f is torch.nn.init.uniform_:
            self.init_f = polynomial_chaos_uniform_
        else:
            raise ValueError(f"Unknown base distribution: {parameterization.init_f}")

        self.fkwargs = parameterization.fkwargs
        self.decay = decay
        self.multi_indices = multi_indices
        self.rank = "sum" if rank is None else rank

    def __call__(self, weights):
        self.init_f(
            weights,
            **self.fkwargs,
            decay=self.decay,
            rank=self.rank,
            multi_indices=self.multi_indices,
        )
