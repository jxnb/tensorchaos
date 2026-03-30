import numpy as np
import torch
from functools import partial
from collections.abc import Iterable, Callable

from tensorchaos.circuits.layers.input import InputLayer
from tensorchaos.circuits.layers.input import PCEInputLayer
from tensorchaos.circuits.layers.sumproduct import HadamardSumProductLayer, KroneckerSumProductLayer
from tensorchaos.circuits.layers.sumproduct import HadamardOutputLayer, KroneckerOutputLayer
from tensorchaos.circuits.layers.batchnorm import CircuitBatchNorm2d
from tensorchaos.circuits.region_graphs import RegionGraph, RandomBinaryTree
from tensorchaos.circuits.init import Parameterization, PCEParameterization
from tensorchaos.circuits.tensorproducts import full_basis_tensor_products


class TensorCircuit(torch.nn.Module):
    def __init__(self, input_layer: InputLayer, layers: Iterable):
        """Tensorized deep circuit.

        Args:
            input_layer (InputLayer): The circuit input layer.
            layers (Iterable): List of circuit layers.
        """
        super().__init__()

        self.input_layer = input_layer
        self.layers = torch.nn.ModuleList(layers)

    def forward(self, x):
        out = self.input_layer(x)
        for layer in self.layers:
            out = layer(out)
        return out

    def predict(self, x):
        self.eval()
        with torch.no_grad():
            out = self.input_layer(x)
            for layer in self.layers:
                out = layer(out)
            return out

    def get_weights(self):
        weight_dict = self._get_weight_dict()
        for k, v in weight_dict.items():
            weight_dict[k] = v.detach().cpu()
        return weight_dict

    def get_gradients(self):
        weight_dict = self._get_weight_dict()
        for k, v in weight_dict.items():
            weight_dict[k] = v.grad.detach().cpu()
        return weight_dict

    def _get_weight_dict(self):
        weight_dict = {}
        named_modules = dict(self.named_modules())
        lnum = 0
        for n, p in self.named_parameters():
            lname_parts = n.split(".")
            if lname_parts[-1] == "weights":
                module_name = ".".join(lname_parts[:-1])
                lname = f"{lnum}_{type(named_modules[module_name]).__name__}"
                weight_dict[lname] = p
                lnum += 1
        return weight_dict

    def get_layers(self):
        return [self.input_layer, *self.layers]

    def reset_parameters(self):
        self.input_layer.reset_parameters()
        for layer in self.layers:
            if hasattr(layer, "reset_parameters"):
                layer.reset_parameters()

    def get_layerwise_outputs(self, x):
        out = self.input_layer(x)
        layers_out = [out]
        for layer in self.layers:
            out = layer(out)
            layers_out.append(out)
        return layers_out

    @property
    def n_params(self):
        n_params = 0
        for _, param in self.named_parameters():
            n_params += param.numel()
        return n_params

    @property
    def n_repetitions(self):
        return self.input_layer.n_repetitions

    @property
    def n_inputs(self):
        return torch.sum(self.input_layer.scopes[0] != -1).cpu().item()

    @property
    def n_outputs(self):
        return self.layers[-1].n_outputs


def build_tensorized_circuit(
    input_shape: Iterable,
    n_outputs: int,
    n_sums: int,
    scope_size: int | None = None,
    circuit_depth: int | None = None,
    input_layer: str = "pce-hermite",
    product_layer: str = "hadamard",
    region_graph: RegionGraph | str = "random-binary-tree-td",
    max_order: int = 3,
    batch_norm: bool = True,
    param_init: Callable | dict | None = torch.nn.init.normal_,
    pce_var_decay: float | None = None,
    pce_var_rank: str | None = "sum",
    rng_seed: int | None = None,
    dtype=torch.float32,
) -> tuple[TensorCircuit, RegionGraph]:
    """Build a DeepPCE as a tensorized circuit.

    Args:
        input_shape (Iterable): Shape of the inputs.
        n_outputs (int): Number of outputs.
        n_sums (int): Number of sum nodes in each layer.
        scope_size (int | None, optional): Size of input scopes. Defaults to None.
        circuit_depth (int | None, optional): Depth of circuit. Defaults to None.
        input_layer (str, optional): Type of input layer.
            'pce-hermite': builds a DeepPCE with orthonormal Hermite polynomial basis functions.
            'pce-legendre': builds a DeepPCE with orthonormal Legendre polynomial basis functions.
            Defaults to 'pce-hermite'.
        product_layer (str, optional): Type of product layers to use - see also [1].
            'hadamard': Computes element-wise products of inputs.
            'kronecker': Computes outer product of inputs.
        region_graph (RegionGraph | str, optional): Type of region graph to build the circuit.
            'random-binary-tree-td': A binary tree from randomly permuted inputs, built top-down
                from the root node.
            'random-binary-tree-bu'; A binary tree from randomly permuted inputs, built bottom-up
                from the leaf nodes.
            'binary-tree-td': Like 'random-binary-tree-td', but without random permutations of inputs.
            'binary-tree-bu': Like 'random-binary-tree-bu', but without random permutations of inputs.
            Defaults to 'random-binary-tree-td'.
        max_order (int, optional): Maximum order of the polynomial expansion at the PCE input layer.
            Defaults to 3.
        batch_norm (bool, optional): Use batch normalization. Defaults to True.
        param_init (Callable | dict | None, optional): A function to sample circuit weights, taking
            the weight tensor as input and setting the weights in place.
            Defaults to torch.nn.init.normal_.
        pce_var_decay (float | None, optional): Decay parameter for variance scaling of the weight
            initialization distribution, based on the rank of polynomial terms. Defaults to None.
        pce_var_rank (str | None, optional): Method to compute rank of polynomial terms.
            Options: 'sum' or 'max'. Defaults to 'sum'.
        rng_seed (int | None, optional): Random seed for the region graph. Defaults to None.
        dtype (_type_, optional): Data type of circuit tensors. Defaults to torch.float32.

    [1] Lorenzo Loconte, Antonio Mari, Gennaro Gala, Robert Peharz, Cassio de Campos, Erik Quaeghebeur,
    Gennaro Vessio, Antonio Vergari. What Is the Relationship between Tensor Factorizations and
    Circuits (and How Can We Exploit It)? Transactions on Machine Learning Research, 2025.

    Returns:
        tuple[TensorCircuit, RegionGraph]: DeepPCE and region graph.
    """

    n_repetitions = 1
    if region_graph == "random-binary-tree-td":
        n_inputs = np.prod(input_shape)
        graph = RandomBinaryTree(
            n_inputs,
            n_repetitions,
            scope_size=scope_size,
            depth=circuit_depth,
            mode="top-down",
            rng_seed=rng_seed,
        )
    elif region_graph == "random-binary-tree-bu":
        n_inputs = np.prod(input_shape)
        graph = RandomBinaryTree(
            n_inputs,
            n_repetitions,
            scope_size=scope_size,
            depth=circuit_depth,
            mode="bottom-up",
            rng_seed=rng_seed,
        )
    elif region_graph == "binary-tree-td":
        n_inputs = np.prod(input_shape)
        graph = RandomBinaryTree(
            n_inputs,
            n_repetitions,
            scope_size=scope_size,
            depth=circuit_depth,
            mode="top-down",
            random=False,
        )
    elif region_graph == "binary-tree-bu":
        n_inputs = np.prod(input_shape)
        graph = RandomBinaryTree(
            n_inputs,
            n_repetitions,
            scope_size=scope_size,
            depth=circuit_depth,
            mode="bottom-up",
            random=False,
        )
    else:
        raise ValueError(f"Unknown region graph: {region_graph}")

    max_scope_size = max(graph.scope_sizes[0])
    tensor_product_multiindex = full_basis_tensor_products(max_order, max_scope_size)

    if param_init is None:
        pinit = Parameterization(torch.nn.init.normal_)
    elif isinstance(param_init, dict):
        pinit = Parameterization(torch.nn.init.normal_, **param_init)
    elif isinstance(param_init, partial):
        pinit = Parameterization(param_init.func, **param_init.keywords)
    else:
        pinit = Parameterization(param_init)

    if input_layer not in ["pce-hermite", "pce-legendre"]:
        raise ValueError(f"Unknown input layer: {input_layer}.")
    else:
        if pce_var_decay:
            param_init_inputs = PCEParameterization(
                parameterization=pinit,
                decay=pce_var_decay,
                multi_indices=tensor_product_multiindex,
                rank=pce_var_rank,
            )
        else:
            param_init_inputs = None

        expansion = input_layer.split("-")[1]
        input_layer = PCEInputLayer(
            n_sums=n_sums,
            scopes=graph.make_tensorized_scopes(layer_idx=0),
            tensor_product_multiindex=tensor_product_multiindex,
            expansion=expansion,
            param_init=param_init_inputs if param_init_inputs is not None else param_init,
            dtype=dtype,
        )

    if product_layer == "hadamard":
        sum_product_layer = HadamardSumProductLayer
        output_layer = HadamardOutputLayer
    elif product_layer == "kronecker":
        sum_product_layer = KroneckerSumProductLayer
        output_layer = KroneckerOutputLayer
    else:
        raise AssertionError(f"Unkown product type: {product_layer}")

    # --- Sum-Product Blocks ----
    layers = []
    if batch_norm:
        layers.append(CircuitBatchNorm2d(n_repetitions, dtype=dtype))
    for i in range(len(graph.layer_scopes[1:-1])):
        layer_idx = i + 1
        scopes_tensor = graph.make_tensorized_scopes(layer_idx=layer_idx)
        children_idx = graph.get_children(layer_idx=layer_idx)
        layers.append(
            sum_product_layer(
                n_sums_in=n_sums,
                n_sums=n_sums,
                scopes=scopes_tensor,
                children_idx=children_idx,
                param_init=param_init,
                dtype=dtype,
            )
        )
        if batch_norm:
            layers.append(CircuitBatchNorm2d(n_repetitions, dtype=dtype))

    # --- Output Sum-Product Layer ---
    layer_idx = len(graph.layer_scopes) - 1
    scopes_tensor = graph.make_tensorized_scopes(layer_idx=layer_idx)
    children_idx = graph.get_children(layer_idx=layer_idx)
    out_layer = output_layer(
        n_outputs=n_outputs,
        n_sums_in=n_sums,
        scopes=scopes_tensor,
        children_idx=children_idx,
        param_init=param_init,
        dtype=dtype,
    )
    layers.append(out_layer)
    return TensorCircuit(input_layer, layers), graph
