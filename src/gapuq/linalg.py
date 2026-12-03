"""Linear algebra for symmetric positive definite matrices (the GGN curvatures).

All curvature matrices in this project are of the form J^T J / sigma^2 + diag(1/v), which
is symmetric positive definite. For such matrices the Cholesky decomposition A = L L^T is
the standard tool (e.g. Golub & Van Loan, Matrix Computations, Sec. 4.2): it is
numerically stable, and it fails exactly when A is not positive definite or contains
NaN/inf, which we report instead of continuing with meaningless numbers.
"""
import torch


def cholesky(A, what="matrix"):
    """Cholesky factor L of A (batched: A (..., P, P)). Raises a clear error if A is not
    positive definite or not finite."""
    if not torch.isfinite(A).all():
        raise FloatingPointError(f"{what}: contains NaN or inf")
    L, info = torch.linalg.cholesky_ex(A)
    if (info != 0).any():
        raise FloatingPointError(f"{what}: not positive definite "
                                 f"({int((info != 0).sum())} of {info.numel()} matrices)")
    return L


def logdet(A, what="matrix"):
    """log|A| = 2 sum_i log L_ii."""
    L = cholesky(A, what)
    return 2 * torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)


def solve(A, B, what="matrix"):
    """A^-1 B."""
    return torch.cholesky_solve(B, cholesky(A, what))


def inverse(A, what="matrix"):
    """A^-1."""
    return torch.cholesky_inverse(cholesky(A, what))
