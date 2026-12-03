import torch

# Double precision throughout: log-determinants and small density differences need it.
torch.set_default_dtype(torch.float64)
