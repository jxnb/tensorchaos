import numpy as np
from numpy.typing import NDArray
from copy import deepcopy


class RegionGraph:
    """Region graph base class"""

    def __init__(self):
        pass

    @staticmethod
    def _build_graph():
        raise NotImplementedError

    def make_tensorized_scopes(self, layer_idx: int, pad_value=-1) -> NDArray:
        """Generate scope array form region graph

        Args:
            layer_idx (int): Index of layer to generate scope arrays from.
            pad_value (int, optional): Value to pad empty scopes. Defaults to -1.

        Returns:
            NDArray: Scope array for layer with index layer_idx.
        """
        graph_layer_scopes = self.layer_scopes
        if layer_idx >= len(graph_layer_scopes):
            raise ValueError(f"Circuit only has {len(graph_layer_scopes)} layers.")

        layer_scopes = graph_layer_scopes[layer_idx]
        n_repetitions = len(layer_scopes)
        scope_sizes = set([len(s) for s in layer_scopes])
        if scope_sizes == {1}:
            allscopes = [np.array(s[0])[None, None, ...] for s in layer_scopes]
        else:
            allscopes = []
            max_scope_num = max(scope_sizes)
            max_scope_len = max([len(s) for i in range(n_repetitions) for s in layer_scopes[i]])
            if max_scope_num % 2 != 0:
                max_scope_num += 1
            for r, repetition_scopes in enumerate(layer_scopes):
                scopes = np.ones((1, max_scope_num, max_scope_len), dtype=int)
                for i, s in enumerate(repetition_scopes):
                    scopes[0, i, 0 : len(s)] *= np.array(s, dtype=int)
                    scopes[0, i, len(s) :] *= pad_value
                if scopes.shape[1] - len(repetition_scopes) > 0:
                    scopes[0, len(repetition_scopes) :, :] = pad_value
                allscopes.append(scopes)
        scopes_tensor = np.concatenate(allscopes, axis=0)

        n_vars = scopes_tensor.shape[-1]
        empty_scopes = np.all(scopes_tensor == -1, axis=-1)
        if np.any(empty_scopes):
            scopes_tensor = scopes_tensor[
                np.repeat(~empty_scopes[..., None], scopes_tensor.shape[-1], axis=-1)
            ]
            scopes_tensor = scopes_tensor.reshape(n_repetitions, -1, n_vars)
        return scopes_tensor

    def get_children(self, layer_idx: int, pad_value=-1) -> NDArray:
        """Get scopes of input nodes.

        Args:
            layer_idx (int): Index of layer to get input nodes from.
            pad_value (int, optional): Value to pad empty scopes. Defaults to -1.

        Returns:
            NDArray: Scope array of input nodes to layer with index layer_idx.
        """
        if layer_idx == 0:
            raise ValueError(f"Nodes at input layer have no children.")

        # get scopes of child layer
        scopes_tensor = self.make_tensorized_scopes(layer_idx - 1)
        if scopes_tensor.shape[-1] == 1:
            return self.make_tensorized_scopes(layer_idx)
        else:
            reps_idx = []
            for r in range(self.n_repetitions):
                indices = np.arange(scopes_tensor[r].shape[0])
                left = np.array(indices[::2])
                right = np.array(indices[1::2])
                if right.shape[0] != left.shape[0]:
                    right = np.concatenate([right, np.array([pad_value], dtype=int)], axis=0)
                reps_idx.append(
                    np.concatenate([left[..., None], right[..., None]], axis=1)[None, ...]
                )
            return np.concatenate(reps_idx, axis=0)

    @property
    def layer_scopes(self):
        layer_idx = sorted(list(self.graph[0].keys()))[::-1]
        return [
            [[s.flatten() for s in self.graph[i][j]] for i in range(len(self.graph.keys()))]
            for j in layer_idx
        ]

    @property
    def tensor_scopes(self):
        layer_idx = sorted(list(self.graph[0].keys()))[::-1]
        return [self.make_tensorized_scopes(i) for i in layer_idx]

    @property
    def scope_sizes(self):
        return [set([len(s) for s in r]) for r in self.layer_scopes[0]]


class RandomBinaryTree(RegionGraph):
    def __init__(
        self,
        n_inputs: int,
        n_repetitions: int = 1,
        scope_size: int = None,
        allow_larger_scopes: bool = True,
        depth: int = None,
        allow_unequal_scope_sizes: int = True,
        mode: str = "top-down",
        rng_seed: int = None,
        random: bool = True,
    ):
        """Generate a region graph from random partitions of inputs. The method is based on [1].

        [1] Robert Peharz, Antonio Vergari, Karl Stelzner, Alejandro Molina, Xiaoting Shao, Martin
            Trapp, Kristian Kersting, Zoubin Ghahramani. Random Sum-Product Networks: A Simple
            and Effective Approach to Probabilistic Deep Learning. Proceedings of The 35th
            Uncertainty in Artificial Intelligence Conference, 334-44, 2020.

        Args:
            n_inputs (int): Number of inputs.
            n_repetitions (int, optional): Number of repetitions - i.e. the number of circuits with
                different random partitions, which are mixed at the root node. Defaults to 1.
            scope_size (int, optional): Size of input scopes. Defaults to None.
            allow_larger_scopes (bool, optional): If True, region graph allows scope sizes larger
              than scope_size if a split is otherwise not possible. Defaults to True.
            depth (int, optional): Depth of the circuit. scope_size is ignored if depth is set.
                Defaults to None.
            allow_unequal_scope_sizes (int, optional): Allows input scopes of unequal size. Defaults
                to True.
            mode (str, optional): 'top-down': Builds region graph from the root node.
                'bottom-up': Generate scopes from input nodes and builds graph from the input scopes.
                Defaults to 'top-down'.
            rng_seed (int, optional): Seed for random partitioning. Defaults to None.
            random (bool, optional): If False, inputs are not randomly permuted before splitting.
                Defaults to True.
        """

        super().__init__()

        if scope_size < 1:
            raise ValueError("Scope size must be >= 1.")
        if scope_size is None:
            scope_size = 1 if depth is None else np.ceil(n_inputs / 2**depth)
        if n_inputs % scope_size != 0 and not allow_unequal_scope_sizes:
            raise ValueError(
                f"No equal splits possible with {n_inputs} inputs and split size of {scope_size}."
            )

        self.n_inputs = n_inputs
        self.n_repetitions = n_repetitions
        self.scope_size = scope_size
        self.depth = depth
        self.graph = self._build_graph(
            rng_seed=rng_seed, random=random, mode=mode, allow_larger_scopes=allow_larger_scopes
        )

    def _build_graph(self, rng_seed=None, random=True, mode="top-down", allow_larger_scopes=True):
        graph = {}
        if random:
            rng = np.random.default_rng(rng_seed)
        for r in range(self.n_repetitions):
            graph[r] = {}
            if random:
                rand_inputs = rng.permutation(self.n_inputs)
            else:
                rand_inputs = np.arange(self.n_inputs)

            if mode == "top-down":
                d = 0
                graph[r][d] = deepcopy([rand_inputs])
                splits = [rand_inputs]
                while True:
                    d += 1
                    new_splits = []
                    for s in splits:
                        split_len = len(s)
                        new_splits.append(np.array(s[: split_len - split_len // 2]))
                        new_splits.append(np.array(s[split_len - split_len // 2 :]))
                    graph[r][d] = [s for s in new_splits if len(s) > 0]
                    splits = new_splits
                    if allow_larger_scopes:
                        if (
                            np.all([len(s) // 2 < self.scope_size for s in splits])
                            or d == self.depth
                        ):
                            break
                    else:
                        if np.all([len(s) <= self.scope_size for s in splits]) or d == self.depth:
                            break

            elif mode == "bottom-up":
                input_scopes = np.array_split(rand_inputs, self.n_inputs // self.scope_size)
                graph_scopes = [input_scopes]
                while True:
                    prev_layer_scopes = deepcopy(graph_scopes[-1])
                    left = prev_layer_scopes[::2]
                    right = prev_layer_scopes[1::2]
                    new_scopes = []
                    for i, l in enumerate(left):
                        if i < len(right):
                            s = np.concatenate([l, right[i]])
                        else:
                            s = deepcopy(l)
                        new_scopes.append(s)
                    graph_scopes.append(new_scopes)
                    if len(new_scopes) == 1:
                        break
                for i, s in enumerate(graph_scopes[::-1]):
                    graph[r][i] = s
            else:
                raise ValueError(f"Unknown mode: {mode}")

        self.depth = len(graph[0].keys()) - 1
        return graph
