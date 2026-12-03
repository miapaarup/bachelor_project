"""Plug-in (MAP) predictive: p(y | x) = N(f(x; theta_MAP), sigma^2).

Treats the trained network as exact: no uncertainty about the weights.
"""
import numpy as np

from ..predictive import GaussianPredictive

NAME = "plug-in"


def predict(post, theta, X_test):
    mean = post.net.predict(theta, X_test)
    return GaussianPredictive(mean=mean, var=np.full(mean.shape, post.noise_sd ** 2),
                              epistemic_var=np.zeros(mean.shape))
