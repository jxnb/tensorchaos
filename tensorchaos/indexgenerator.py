import numpy as np
import math
import itertools


class MultiIndexGeneratorBase:
    """Base class for multi-index generators."""

    def __init__(self, min_order, max_order, max_rank, conditions=[], dtype=int):
        self.min_order = min_order
        self.max_order = max_order
        self.max_rank = max_rank
        self.conditions = conditions
        self.dtype = dtype

        self._generator_setup()

    def _generator_setup(self):
        if self.max_rank is not None:
            self.conditions.append(self._check_rank)
        if self.conditions:
            self.generate_index = self._generate_truncated_multi_index
        else:
            self.generate_index = self._generate_complete_multi_index

    def __call__(self, ndims):
        return self.generate_index(ndims)

    def _generate_complete_multi_index(self, ndims):
        return itertools.product(
            *[np.arange(self.min_order, self.max_order + 1, dtype=self.dtype) for _ in range(ndims)]
        )

    def _generate_truncated_multi_index(self, ndims):
        """Make multi-index generator with maximum rank truncation.

        Args:
            ndims: Number of variables in the polynomial chaos expansion.

        Returns:
            Multi-index generator.
        """
        state = np.ones(ndims, dtype=self.dtype) * self.min_order
        while True:
            while True:
                if self._check_conditions(state):
                    break

                non_zero_idx = np.where(state)[0]
                if len(non_zero_idx) == 0:
                    return
                else:
                    non_zero_idx = non_zero_idx[-1]
                if non_zero_idx == 0:
                    return

                state[non_zero_idx] = 0
                state[non_zero_idx - 1] += 1

            yield np.array(state)
            state[-1] += 1

    def _check_conditions(self, state):
        return all([cond(state) for cond in self.conditions])

    def _check_rank(self, state):
        rank = len(np.flatnonzero(state))
        return rank <= self.max_rank


class MultiIndexGenerator(MultiIndexGeneratorBase):
    """Generate multi-index sets for polynomial chaos expansions."""

    def __init__(self, max_order, min_order=0, max_rank=None, dtype=int):
        """
        Args:
            max_order: Maximum order of each variable in the polynomial chaos expansion.
            max_rank: Truncation based on maximum rank of the multi-index, i.e. the maximum number of
                variables in the expansion with non-zero polynomial order (see [1]).
            dtype: dtype of output numpy arrays.

        [1] Geraud Blatman and Bruno Sudret. An adaptive algorithm to build up sparse polynomial chaos
            expansions for stochastic finite element analysis. Probabilistic Engineering Mechanics 25,
            183-197, 2010.
        """
        conditions = [] if max_rank is None else [self._check_order]
        super().__init__(min_order, max_order, max_rank, conditions=conditions, dtype=dtype)

    def _check_order(self, state):
        max_orders = np.where(state > self.max_order)[0]
        return len(max_orders) == 0

    def cardinality(self, ndims):
        return int((self.max_order + 1 - self.min_order) ** ndims)


class MultiIndexGeneratorTotalOrder(MultiIndexGeneratorBase):
    """Generate multi-index using truncation scheme based on maximum total order of the polynomial
    expansion."""

    def __init__(self, max_order, max_rank=None, dtype=int):
        """
        Args:
            max_order: Maximum total order of the polynomial chaos expansion.
            max_rank: Truncation based on maximum rank of the multi-index, i.e. the maximum number of
                variables in the expansion with non-zero polynomial order (see [1]).
            dtype: dtype of output numpy arrays.

        [1] Geraud Blatman and Bruno Sudret. An adaptive algorithm to build up sparse polynomial chaos
            expansions for stochastic finite element analysis. Probabilistic Engineering Mechanics 25,
            183-197, 2010.
        """
        conditions = [self._check_total_order]
        super().__init__(max_order, max_rank, conditions, dtype)

    def _check_total_order(self, state):
        total_order = np.sum(state)
        return total_order <= self.max_order

    def cardinality(self, ndims):
        return int(
            math.factorial(self.max_order + ndims)
            / (math.factorial(self.max_order) * math.factorial(ndims))
        )


class MultiIndexGeneratorHyperbolic(MultiIndexGeneratorBase):
    """Generate multi-index using the hyperbolic truncation scheme [1].

    [1] Geraud Blatman and Bruno Sudret. Adaptive sparse polynomial chaos expansion based on Least
        Angle Regression. Journal of Computational Physics 230, 2345-2367, 2011.
    """

    def __init__(self, max_order, q=1, max_rank=None, dtype=int):
        """
        Args:
            q: q of lq-norm.
            max_order: Maximum order of the interaction terms.
            max_rank: Truncation based on maximum rank of the multi-index, i.e. the maximum number of
                variables in the expansion with non-zero polynomial order (see [1]).
            dtype: dtype of output numpy arrays.

        [1] Geraud Blatman and Bruno Sudret. An adaptive algorithm to build up sparse polynomial chaos
            expansions for stochastic finite element analysis. Probabilistic Engineering Mechanics 25,
            183-197, 2010.
        """
        self.q = q
        conditions = [self._check_qnorm] if q != np.inf else []
        super().__init__(0, max_order, max_rank, conditions, dtype)

    def _check_qnorm(self, state):
        norm_q = np.sum(np.fabs(state) ** self.q) ** (1 / self.q)
        return norm_q <= self.max_order

    def cardinality(self, ndims):
        return sum(1 for _ in self(ndims))
