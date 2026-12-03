"""Linearised Laplace with the GLM predictive (Immer et al., 2021), over all weights,
with the full generalised Gauss-Newton (GGN) matrix, as in Foong et al. (2019).

Weight posterior:  theta ~ N(theta_MAP, Sigma),  Sigma = (J^T J / sigma^2 + diag(1/prior_var))^-1
Predictive:        linearise f around theta_MAP, f(x; theta) ~ f(x; theta_MAP) + J(x)(theta - theta_MAP), so
                   p(y | x) = N(f(x; theta_MAP), J(x) Sigma J(x)^T + sigma^2)
"""
import torch

from .. import linalg
from ..predictive import GaussianPredictive

NAME = "linearised Laplace"


def predict(post, theta, X_test):
    Sigma = linalg.inverse(post.ggn(theta), "linearised Laplace: GGN at the MAP")
    J, mean = post.net.jacobian(theta, X_test)
    f_var = torch.einsum("np,pq,nq->n", J, Sigma, J).detach().numpy()
    return GaussianPredictive(mean=mean.detach().numpy(), var=f_var + post.noise_sd ** 2,
                              epistemic_var=f_var)
