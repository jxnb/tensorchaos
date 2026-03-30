import torch
from torch import Tensor

from tensorchaos.circuits import TensorCircuit
from tensorchaos.circuits.layers.batchnorm import CircuitBatchNorm2d


def expectation(
    circuit: TensorCircuit, fix_inputs: Tensor | None = None, fix_values: Tensor | None = None
) -> Tensor:
    """Compute expected value E[Y]. If conditionals are given, computes the conditional expectation
    E[Y | X_c = x_c] with X = X_m U X_c, where X is the input vector, X_m are the marginal variables
    and X_c are the conditional variables.

    Args:
        circuit (TensorCircuit): _description_
        fix_inputs (Tensor | None, optional): _description_. Defaults to None.
        fix_values (Tensor | None, optional): _description_. Defaults to None.

    Raises:
        AssertionError: _description_
        AssertionError: _description_

    Returns:
        Tensor: Tensor with expected values of shape (1, N).
    """

    if fix_inputs is None:
        with torch.no_grad():
            E = circuit.input_layer.forward_E()
            for layer in circuit.layers:
                E = layer.forward_E(E)
            return E

    else:
        if fix_inputs.shape != fix_values.shape:
            raise AssertionError("fix_inputs and fix_values must have same shape!")
        if fix_inputs.ndim < 1:
            raise AssertionError("fix_inputs and fix_values must be at least one dimensional!")

        if fix_inputs.ndim < 2:
            fix_inputs = fix_inputs.reshape(1, -1)
            fix_values = fix_values.reshape(1, -1)

        with torch.no_grad():
            E_cond = circuit.input_layer.forward_E_cond(fix_inputs, fix_values)
            for layer in circuit.layers:
                E_cond = layer.forward_E(E_cond)
            return E_cond


def _cov(circuit: TensorCircuit, cov: Tensor, E: Tensor) -> tuple[Tensor, Tensor]:
    """Covariance forward pass for the DeepPCE.

    Args:
        circuit (TensorCircuit): DeepPCE
        cov (Tensor): Tensor with covariances from previous layer.
        E (Tensor): Tensor with expected values from previous layer.

    Returns:
        tuple[Tensor, Tensor]: Tensors with covariances and expectations.
    """
    with torch.no_grad():
        for layer in circuit.layers:
            if isinstance(layer, CircuitBatchNorm2d):
                cov = layer.forward_cov(cov)
                E = layer.forward_E(E)
            else:
                cov = layer.forward_cov(cov, E)
                E = layer.forward_E(E)
        return cov, E


def _Exy(circuit: TensorCircuit, Exy: Tensor, E: Tensor):
    """Second moment forward pass for the DeepPCE.

    Args:
        circuit (TensorCircuit): DeepPCE
        cov (Tensor): Tensor with second moments from previous layer.
        E (Tensor): Tensor with expected values from previous layer.

    Returns:
        tuple[Tensor, Tensor]: Tensors with second moments and expectations.
    """
    with torch.no_grad():
        for layer in circuit.layers:
            if isinstance(layer, CircuitBatchNorm2d):
                Exy = layer.forward_Exy(Exy, E)
                E = layer.forward_E(E)
            else:
                Exy = layer.forward_Exy(Exy)
                E = layer.forward_E(E)
        return Exy, E


def covariance(
    circuit: TensorCircuit,
    fix_inputs: Tensor | None = None,
    fix_values: Tensor | None = None,
    mode: str = "Exy",
) -> Tensor:
    """Compute the covariance matrix cov(Y, Y)

    | cov(Y_1, Y_1) . . . cov(Y_n, Y_1) |
    |       .       .           .       |
    |       .         .         .       |
    |       .           .       .       |
    | cov(Y_n, Y_1) . . . cov(Y_n, Y_n) |

    or, if conditionals are given, the conditional covariance matrix cov(Y, Y | X_c = x_c), with
    X = X_m U X_c where X_c denote the conditioned variabels and X_m denote the unconditioned (marginal)
    variabels.

    | cov(Y_1 | X_c = x, Y_1 | X_c = x) . . . cov(Y_n | X_c = x, Y_1 | X_c = x)  |
    |                  .                .                      .                 |
    |                  .                  .                    .                 |
    |                  .                    .                  .                 |
    | cov(Y_n | X_c = x, Y_1 | X_c = x) . . . cov(Y_n | X_c = x, Y_n | X_c = x)  |

    Args:
        circuit (TensorCircuit): DeepPCE.
        fix_inputs (Tensor | None, optional): Indices of conditional inputs. Defaults to None.
        fix_values (Tensor | None, optional): Values of conditional inputs. Defaults to None.
        mode (str, optional): Mode of the forward pass.
            'Exy':  Forward pass of second moments (E[X_1, X_2]).
            'cov': Forward pass of covariances (cov(X_1, X_2)).

    Returns:
        Tensor: Tensor with covariances for each output with shape (N, N).
    """

    if fix_inputs is None:
        with torch.no_grad():
            if mode == "cov":
                E = circuit.input_layer.forward_E()
                cov = circuit.input_layer.forward_cov()
                cov, E = _cov(circuit, cov, E)
                return cov
            elif mode == "Exy":
                E = circuit.input_layer.forward_E()
                Exy = circuit.input_layer.forward_Exy()
                Exy, E = _Exy(circuit, Exy, E)
                cov = Exy - torch.einsum("bi, bj -> bij", E, E)
                return cov

    else:
        if fix_inputs.shape != fix_values.shape:
            raise AssertionError("fix_inputs and fix_values must have same shape!")
        if fix_inputs.ndim < 1:
            raise AssertionError("fix_inputs and fix_values must be at least one dimensional!")

        if fix_inputs.ndim < 2:
            fix_inputs = fix_inputs.reshape(1, -1)
            fix_values = fix_values.reshape(1, -1)

        with torch.no_grad():
            if mode == "cov":
                E_cond = circuit.input_layer.forward_E_cond(fix_inputs, fix_values)
                cov_cond = circuit.input_layer.forward_cov_cond(fix_inputs, fix_values)
                cov_cond, E_cond = _cov(circuit, cov_cond, E_cond)
                return cov_cond
            elif mode == "Exy":
                E_cond = circuit.input_layer.forward_E_cond(fix_inputs, fix_values)
                Exy_cond = circuit.input_layer.forward_Exy_cond(fix_inputs, fix_values)
                Exy_cond, E_cond = _Exy(circuit, Exy_cond, E_cond)
                cov_cond = Exy_cond - torch.einsum("bi, bj -> bij", E_cond, E_cond)
                return cov_cond


def covariance_conditional_expectations(
    circuit: TensorCircuit, fix_inputs: Tensor, mode: str = "Exy"
) -> Tensor:
    """Compute the covariances of conditional expectations

    | cov(E[Y_1 | X_c], E[Y_1 | X_c]) . . . cov(E[Y_1 | X_c], E[Y_n | X_c]) |
    |                 .               .                     .               |
    |                 .                 .                   .               |
    |                 .                   .                 .               |
    | cov(E[Y_n | X_c], E[Y_1 | X_c]) . . . cov(E[Y_n | X_c], E[Y_n | X_c]) |

    Args:
        circuit (TensorCircuit): DeepPCE.
        fix_inputs (Tensor | None, optional): Indices of conditional inputs. Defaults to None.
        mode (str, optional): Mode of the forward pass.
            'Exy':  Forward pass of second moments (E[X_1, X_2]).
            'cov': Forward pass of covariances (cov(X_1, X_2)).

    Returns:
        Tensor: Tensor with covariances of conditional expectations for each output with shape (N, N).

    """
    if fix_inputs.ndim < 2:
        fix_inputs = fix_inputs.reshape(1, -1)

    with torch.no_grad():
        if mode == "cov":
            E = circuit.input_layer.forward_E()
            cov_E_cond = circuit.input_layer.forward_cov_E_cond(fix_inputs)
            cov_E_cond, E = _cov(circuit, cov_E_cond, E)
            return cov_E_cond
        elif mode == "Exy":
            E = circuit.input_layer.forward_E()
            Exy_E_cond = circuit.input_layer.forward_Exy_E_cond(fix_inputs)
            Exy_E_cond, E = _Exy(circuit, Exy_E_cond, E)
            cov_E_cond = Exy_E_cond - torch.einsum("bi, bj -> bij", E, E)
            return cov_E_cond


def expectation_conditional_covariances(
    circuit: TensorCircuit, fix_inputs: Tensor, mode: str = "Exy"
) -> Tensor:
    """Compute the expected conditional covariances using the law of total covariance

    | E[cov(Y_1 | X_c, Y_1 | X_c)] . . . E[cov(Y_1 | X_c, Y_n | X_c)] |
    |                .             .                    .             |
    |                .               .                  .             |
    |                .                 .                .             |
    | E[cov(Y_n | X_c, Y_1 | X_c)] . . . E[cov(Y_n | X_c, Y_n | X_c)] |

    Args:
        circuit (TensorCircuit): DeepPCE.
        fix_inputs (Tensor | None, optional): Indices of conditional inputs. Defaults to None.
        mode (str, optional): Mode of the forward pass.
            'Exy':  Forward pass of second moments (E[X_1, X_2]).
            'cov': Forward pass of covariances (cov(X_1, X_2)).

    Returns:
        Tensor: Tensor with expectations of conditional covariances for each output with shape (N, N).

    """
    if fix_inputs.ndim < 2:
        fix_inputs = fix_inputs.reshape(1, -1)

    with torch.no_grad():
        cov = covariance(circuit, mode=mode)
        cov_E_cond = covariance_conditional_expectations(circuit, fix_inputs, mode=mode)
        E_cov_cond = cov - cov_E_cond
        return E_cov_cond


def sobol_indices_first_order(
    circuit: TensorCircuit, indices: Tensor | None = None, mode: str = "Exy"
) -> Tensor:
    """Compute the first order Sobol Indices given by

    $$
    S_{i} = \\frac{\\text{Var}_{X_{i}}(\\mathbb{E}_{\\sim \\mathbf{X}_{i}}[f(\\mathbf{X}) \\mid X_i])}
    {\\text{Var}(f(\\mathbf{X}))}.
    $$

    Args:
        circuit (TensorCircuit): DeepPCE
        indices (Tensor | None, optional): Indices of inputs to compute the Sobol indices from. If
            None, computes Sobol indices for all inputs. Defaults to None.
        mode (str, optional): 'Exy': Computes indices based on forward passes of second moments (E[X_1, X_2]).
            'cov': Computes indices based on forward passes of covariances (cov(X_1, X_2)).
            Defaults to 'Exy'.

    Returns:
        Tensor: Tensor with first order Sobol indices for each circuit input.
    """
    device = circuit.layers[-1].weights.device
    if indices is None:
        indices = torch.arange(circuit.n_inputs, device=device).unsqueeze(1)
    elif indices.ndim < 2:
        indices = indices.reshape(1, -1)

    total_var = torch.sum(covariance(circuit, mode=mode))
    sobol_indices = torch.zeros(len(indices)).to(device)

    for i, idx in enumerate(indices):
        var_E_cond_Xi = torch.sum(
            covariance_conditional_expectations(circuit, fix_inputs=idx.unsqueeze(0), mode=mode)
        )
        sobol_indices[i] = var_E_cond_Xi

    return sobol_indices / total_var


def sobol_indices_total_effect(
    circuit: TensorCircuit, indices: Tensor | None = None, mode: str = "Exy"
) -> Tensor:
    """Compute the total effect Sobol Indices given by

    $$
    S_{T_i} = \\frac{\\mathbb{E}_{\\sim \\mathbf{X}_{i}}[\\text{Var}_{X_{i}}(f(\\mathbf{X}) \\mid
              \\sim \\mathbf{X}_i)]} {\\text{Var}(f(\\mathbf{X}))}
            = 1 - \frac{\\text{Var}_{\\sim \\mathbf{X}_{i}}(\\mathbb{E}_{X_{i}}[f(\\mathbf{X}) \\mid
              \\sim \\mathbf{X}_i])} {\\text{Var}(f(\\mathbf{X}))}.
    $$

    Args:
        circuit (TensorCircuit): DeepPCE
        indices (Tensor | None, optional): Indices of inputs to compute the Sobol indices from. If
            None, computes Sobol indices for all inputs. Defaults to None.
        mode (str, optional): 'Exy': Computes indices based on forward passes of second moments (E[X_1, X_2]).
            'cov': Computes indices based on forward passes of covariances (cov(X_1, X_2)).
            Defaults to 'Exy'.

    Returns:
        Tensor: Tensor with total effect Sobol indices for each circuit input.
    """
    device = circuit.layers[-1].weights.device
    if indices is None:
        indices = torch.arange(circuit.n_inputs, device=device).unsqueeze(1)
    elif indices.ndim < 2:
        indices = indices.reshape(1, -1)

    total_var = torch.sum(covariance(circuit, mode=mode))
    sobol_indices = torch.zeros(len(indices)).to(device)

    if indices.shape[1] > 1:
        raise AssertionError("Can only compute total effects index of a single variable!")

    cond_idx_matrix = torch.ones((len(indices), 1)) * torch.arange(circuit.n_inputs)
    cond_idx_matrix = cond_idx_matrix.to(device)
    cond_idx_matrix = cond_idx_matrix[cond_idx_matrix != indices].reshape(
        cond_idx_matrix.shape[0], -1
    )
    for i, idx in enumerate(cond_idx_matrix):
        var_E_cond_X = torch.sum(
            covariance_conditional_expectations(circuit, fix_inputs=idx.unsqueeze(0), mode=mode)
        )
        sobol_indices[i] = 1 - (var_E_cond_X / total_var)

    return sobol_indices
