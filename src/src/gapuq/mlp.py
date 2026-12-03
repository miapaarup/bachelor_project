"""A one-hidden-layer tanh network in PyTorch, written as a function of a flat
parameter vector:

    f(x; theta) = w2 . tanh(W1 x + b1) + b2,   theta = [W1, b1, w2, b2]

P = H*D + 2H + 1 parameters (151 for D = 1, H = 50). Writing the network as a function
of theta lets automatic differentiation give its Jacobian (torch.func.jacfwd), lets SSLA retrain many copies of
the network at once (theta with a leading batch dimension), and lets HMC sample theta
directly.

Prior (Foong et al., 2019, Appendix D): independent N(0, omega^2 / fan_in) on weights,
N(0, 1) on biases, with omega = 4.
"""
from dataclasses import dataclass

import numpy as np
import torch
from torch.func import jacfwd, vmap


@dataclass(frozen=True)
class MLP:
    n_in: int = 1
    n_hidden: int = 50

    # ------------------------------------------------------------ parameters
    @property
    def n_params(self) -> int:
        D, H = self.n_in, self.n_hidden
        return H * D + H + H + 1

    def unpack(self, theta):
        """Split theta (..., P) into W1 (..., H, D), b1 (..., H), w2 (..., H), b2 (...)."""
        D, H = self.n_in, self.n_hidden
        batch = theta.shape[:-1]
        i = 0
        W1 = theta[..., i:i + H * D].reshape(*batch, H, D); i += H * D
        b1 = theta[..., i:i + H]; i += H
        w2 = theta[..., i:i + H]; i += H
        b2 = theta[..., i]
        return W1, b1, w2, b2

    def init_params(self, seed: int) -> torch.Tensor:
        """Standard initialisation (uniform +-1/sqrt(fan_in), as in PyTorch's nn.Linear)."""
        rng = np.random.default_rng(seed)
        D, H = self.n_in, self.n_hidden
        a1, a2 = 1 / np.sqrt(D), 1 / np.sqrt(H)
        return torch.as_tensor(np.concatenate([
            rng.uniform(-a1, a1, H * D), rng.uniform(-a1, a1, H),
            rng.uniform(-a2, a2, H), rng.uniform(-a2, a2, 1),
        ]))

    def prior_var(self, omega: float = 4.0) -> torch.Tensor:
        """Prior variances per parameter (Foong et al., 2019)."""
        D, H = self.n_in, self.n_hidden
        return torch.cat([
            torch.full((H * D,), omega ** 2 / D), torch.ones(H),
            torch.full((H,), omega ** 2 / H), torch.ones(1),
        ])

    # ------------------------------------------------------------ forward
    def forward(self, theta, X):
        """Network output.

        theta (P,) and X (N, D)        -> (N,)
        theta (C, P) and X (N, D)      -> (C, N)   C networks, same inputs
        theta (C, P) and X (C, N, D)   -> (C, N)   C networks, own inputs each
        """
        if not torch.is_tensor(X):
            X = torch.as_tensor(X)
        W1, b1, w2, b2 = self.unpack(theta)
        Z = torch.tanh(X @ W1.transpose(-1, -2) + b1[..., None, :])
        return (Z @ w2[..., :, None]).squeeze(-1) + b2[..., None]

    def predict(self, theta, X) -> np.ndarray:
        """forward() as a NumPy array, for plotting and evaluation."""
        with torch.no_grad():
            return self.forward(torch.as_tensor(theta), X).numpy()

    def jacobian(self, theta, X):
        """J[n, p] = d f(x_n) / d theta_p, shape (N, P), and f, shape (N,)."""
        if not torch.is_tensor(X):
            X = torch.as_tensor(X)
        J = jacfwd(self.forward, argnums=0)(theta, X)
        return J, self.forward(theta, X)

    def jacobian_batched(self, Theta, X):
        """Jacobians of C networks: Theta (C, P), X (N, D) or (C, N, D) -> (C, N, P).

        Forward mode (jacfwd): its memory grows with the number of parameters, not with
        the number of outputs; chunk_size limits how many networks are done at once."""
        if not torch.is_tensor(X):
            X = torch.as_tensor(X)
        in_dims = (0, None) if X.dim() == 2 else (0, 0)
        return vmap(jacfwd(self.forward, argnums=0), in_dims=in_dims,
                    chunk_size=32)(Theta, X)
