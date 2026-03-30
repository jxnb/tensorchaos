import numpy as np
from numpy.typing import NDArray
from scipy.special import hermitenorm, legendre
import math


def hermite_polynomials(max_order: int, start_order: int = 0, orthonormal: bool = True) -> NDArray:
    """Generate an expansion of probabilists' Hermite polynomials.

    Args:
        max_order (int): Maximum order of the expansion
        start_order (int, optional): Minimum order of the expansion. Defaults to 0.
        orthonormal (bool, optional): Whether polynomials should be orthonormal. Defaults to True.

    Returns:
        NDArray: Numpy array of shape (O, O), where each row r_i are the polynomial coefficients
            of order i.
    """
    poly_coeffs = np.zeros((max_order + 1, max_order + 1))
    for m in range(start_order, max_order + 1):
        coeffs = hermitenorm(m, monic=False).coeffs[::-1]
        poly_coeffs[m, : len(coeffs)] = coeffs
    if orthonormal:
        poly_coeffs /= np.array(
            [np.sqrt(math.factorial(d)) for d in range(start_order, max_order + 1)]
        )[..., None]
    return poly_coeffs


def legendre_polynomials(max_order: int, start_order: int = 0, orthonormal: bool = True) -> NDArray:
    """Generate an expansion of Legendre polynomials.

    Args:
        max_order (int): Maximum order of the expansion
        start_order (int, optional): Minimum order of the expansion. Defaults to 0.
        orthonormal (bool, optional): Whether polynomials should be orthonormal. Defaults to True.

    Returns:
        NDArray: Numpy array of shape (O, O), where each row r_i are the polynomial coefficients of
            order i.
    """
    len_expansion = max_order + 1 - start_order
    poly_coeffs = np.zeros((len_expansion, len_expansion))
    for i, m in enumerate(range(start_order, max_order + 1)):
        coeffs = legendre(m, monic=False).coeffs[::-1]
        poly_coeffs[i, : len(coeffs)] = coeffs
    if orthonormal:
        poly_coeffs /= np.array(
            [np.sqrt(1 / (2 * d + 1)) for d in range(start_order, max_order + 1)]
        )[..., None]
    return poly_coeffs
