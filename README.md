# Tensorchaos

A library for deep, scalable expansions of orthogonal polynomials (polynomial chaos expansions) based on tractable circuits.

## Install

Clone the repository from github and `cd` into the directory

```
git clone git@github.com:jxnb/tensorchaos.git
```
```
cd tensorchaos
```

If you use `uv`, you can install the dependencies with:

```
uv sync
```

If you use `pip`:

```
python -m venv .venv
source .venv/bin/activate
pip install .
```

If you want to use the tutorial notebooks, also install the additional dependencies:

```
uv sync --extra tutorials
```

or

```
pip install ".[tutorials]"
```

## Related libraries

Parts of this library draw inspiration from pre-existing work on probabilistic circuits:

[Einsum Networks](https://github.com/cambridge-mlg/EinsumNetworks): Implementation of fast probabilistic circuits based on einsum operations.

[Cirkit](https://github.com/april-tools/cirkit): A framework for building, learning and reasoning about tractable probabilistic machine learning models, such as circuits and tensor networks.

## Cite

If you use this library, please cite the following paper:

[Johannes Exenberger, Sascha Ranftl, Robert Peharz. *Deep Polynomial Chaos Expansion*.
29th International Conference on Artificial Intelligence and Statistics (AISTATS), 2026.](https://arxiv.org/abs/2507.21273)

```
@inproceedings{exenberger2026Deep,
  title = {Deep {{Polynomial Chaos Expansion}}},
  booktitle = {Proceedings of the {{29th International Conference}} on {{Artificial Intelligence}} and {{Statistics}} ({{AISTATS}})},
  author = {Exenberger, Johannes and Ranftl, Sascha and Peharz, Robert},
  year = 2026,
  publisher = {PMLR}
}
```
