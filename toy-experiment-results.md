# Experiment 2 (toy problem): final run, 28 Nov 2026

Setup: sin(3x) + N(0, 0.1^2), clusters [-1,-0.5] and [0.5,1], 50 points each; 1 hidden layer, 50 tanh units, Foong prior (omega = 4), noise fixed at 0.1; Adam 1e-3, 20,000 steps; 81 test inputs in [-2, 2]; 10 seeds.
ASSLA/SSLA: 121 candidates over y_hat +- 3 s_y, normalised on the grid (no KDE). Choice checked on seed 0 against 301 over +-5 s_y (sd identical, coverage/NLL within 0.01).
SSLA refit: 1000 Adam steps from the MAP per candidate.
HMC: hamiltorch, settings of Foong et al. App. D (step U[0.001,0.0015], 5-10 leapfrog, 10k burn-in + 20k kept), identity mass, 2 chains from the MAP. Acceptance 0.98, largest split R-hat 1.52: not converged; treat HMC as a comparison method (as in Foong), not ground truth.
Results folder: results/toy/sine_two_clusters/grid_n121_scale3_seeds10

| method | region | sd | cov95 | loglik |
|---|---|---|---|---|
| plug-in | data / between / outside | 0.100 / 0.100 / 0.100 | 0.940 / 0.792 / 0.460 | 0.840 / 0.216 / -19.88 |
| linearised Laplace | | 0.104 / 0.258 / 0.470 | 0.949 / 0.978 / 0.884 | 0.842 / 0.283 / -0.606 |
| ASSLA | | 0.100 / 0.100 / 0.100 | 0.946 / 0.804 / 0.468 | 0.827 / 0.204 / -19.89 |
| SSLA | | 0.103 / 0.178 / 0.269 | 0.951 / 0.960 / 0.747 | 0.823 / 0.353 / -1.219 |
| HMC (not converged) | | 0.104 / 0.316 / 0.368 | 0.951 / 0.994 / 0.919 | 0.852 / 0.172 / -0.363 |

(mean over 10 seeds; sd over seeds in summary.txt)

Main points:
- ASSLA = plug-in in the network as well (same sd everywhere; differences of ~0.01 are grid discretisation).
- SSLA widens away from the data, but less than linearised Laplace and HMC; under-covers outside (0.75).
- HMC is widest between the clusters; linearised Laplace widest outside.
- In this narrow gap the MAP interpolates well, so wider predictives are not rewarded by loglik between the clusters (HMC lowest there).
