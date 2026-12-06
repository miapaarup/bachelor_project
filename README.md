# bnn-gap-uq

Experiments for my bachelor thesis: does the (approximate) self-supervised Laplace
approximation (ASSLA / SSLA, Rodemann et al.) capture **epistemic** uncertainty, i.e.
uncertainty that grows where training data is missing?

The setup follows Foong et al. (2019), *"In-Between" Uncertainty in Bayesian Neural
Networks*: regression problems with gaps in the input data, evaluated **in the data**,
**between** the data clusters and **outside** them, and compared with linearised Laplace
and Hamiltonian Monte Carlo (HMC).

## Structure

```
src/gapuq/
    data.py          toy problems (true function, clusters, noise) and region labels
    mlp.py           1-hidden-layer tanh network (PyTorch): forward, Jacobian via autograd, prior
    linear.py        Bayesian linear regression (Experiment 1a), same interface, closed form
    running_example.py  one-parameter logistic running example of the theory chapter
    uci.py           UCI data, gap splits, hyperparameter search and MAP training (Experiment 3)
    train.py         posterior (loss, gradient, GGN) and MAP training with Adam (PyTorch)
    predictive.py    containers for predictive distributions (mean, sd, intervals)
    candidates.py    ASSLA/SSLA: candidate values, and normalising on a grid (or the authors' KDE)
    evaluate.py      exact coverage and NLL against the known truth, per region
    methods/         one file per method, all with the same predict(post, theta, X_test)
        plugin.py    plug-in (MAP) predictive
        laplace.py   linearised Laplace (GLM predictive, full GGN, all weights)
        assla.py     ASSLA (Algorithm 2 / Section 4), Gauss-Newton curvature
        ssla.py      SSLA (eq. 12), retrains per candidate y, Gauss-Newton curvature
        hmc.py       HMC comparison (hamiltorch), settings of Foong et al. (2019), App. D
experiments/running_example/
    run_running_example.py  running example of the theory chapter (figures)
experiments/blr/
    run_blr.py       Experiment 1a: Bayesian linear regression (exact, SSLA, ASSLA, plug-in)
experiments/logistic/
    exp1b_logistic.py  Experiment 1b: Bayesian logistic regression (exact, Laplace, SSLA, ASSLA, plug-in)
    exp1b_plot.py    figure for Experiment 1b
experiments/toy/
    run_toy.py       Experiment 2: trains the networks, runs the methods, writes tables and figures
    run_sensitivity.py  Experiment 2a: SSLA's settings (refit length, candidates, KDE, prior)
experiments/uci/
    run_uci.py       Experiment 3: UCI regression with gap splits
tests/
    test_mlp.py      finite-difference checks of all derivatives
    test_methods.py  methods against Bayesian linear regression, where the answer is known
    test_running_example.py  running example against numerical integration
    test_uci.py      gap splits, standardisation and noise learning for the UCI data
results/             written by the experiment scripts
```

To add a method: create `src/gapuq/methods/<name>.py` with `NAME` and `predict(...)`,
and add it to `METHODS` in `src/gapuq/methods/__init__.py`.

The network and training are in PyTorch (double precision); derivatives come from
autograd. Evaluation, candidates and plotting work on NumPy arrays.

## Setup

```
python -m venv .venv            # Windows: py -3.12 -m venv .venv (PyTorch needs a supported Python)
.venv\Scripts\activate          # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```
python tests/test_mlp.py
python tests/test_methods.py
python tests/test_running_example.py
python tests/test_uci.py
python experiments/running_example/run_running_example.py   # running example
python experiments/blr/run_blr.py                           # Experiment 1a (BLR)
python experiments/logistic/exp1b_logistic.py               # Experiment 1b (logistic)
python experiments/logistic/exp1b_plot.py                   # its figure
python experiments/blr/run_blr.py --plot-only               # redraw its figures
python experiments/toy/run_toy.py                           # all methods, 10 seeds
python experiments/toy/run_toy.py --methods plugin laplace  # a subset
python experiments/toy/run_toy.py --seeds 2                 # quick check
python experiments/toy/run_toy.py --workers 2               # seeds in parallel
python experiments/toy/run_toy.py --density kde --n-candidates 20 --candidate-scale 1.96   # authors' setting
python experiments/toy/run_toy.py --problem sine_wide_gap   # clusters [-1.5,-1], [1,1.5]
python experiments/toy/run_toy.py --plot-only               # redraw figures, no recomputing
python experiments/toy/run_toy.py --methods hmc --n-candidates 121 --candidate-scale 3
                    # adds HMC to the earlier run with that candidate setting (--fresh: new table)
```

SSLA retrains the network for every test input and every candidate y, so it takes most
of the time (about 3 minutes per seed with 20 candidates). The other methods take seconds.
Results for each candidate setting go to their own folder.

Trained networks are cached in `results/toy/<problem>/map/`; add `--retrain` to retrain.

## Toy problem: design choices

| | Choice | Source |
|---|---|---|
| Data | sin(3x) + N(0, 0.1²); x uniform on [-1, -0.5] and [0.5, 1]; 50 points each | Sine + two clusters + σ = 0.1 from Foong et al.; function, clusters and n are ours |
| Noise in the model | fixed at the true value 0.1 | Foong et al. |
| Network | 1 hidden layer, 50 units, tanh | Foong et al. |
| Prior | N(0, ω²/fan_in) on weights, N(0, 1) on biases, ω = 4 | Foong et al., App. D |
| Training (MAP) | Adam, lr 1e-3, 20,000 full-batch steps; final gradient norm reported | Foong et al. |
| Evaluation | 81 test inputs in [-2, 2], split into data / between / outside | regions are ours |
| Repetitions | 10 seeds (new data and initialisation) | ours |

## Methods: implementation choices

| | Choice | Why |
|---|---|---|
| Curvature | generalised Gauss-Newton (GGN) for all Laplace methods | standard for Laplace in neural networks (MacKay 1992; Immer et al. 2021; Daxberger et al. 2021); Section 4 of the SSLA paper and the authors' code. Algorithms 1-2 speak of the "observed" curvature |
| Prior | included in the curvature | Algorithm 1, lines 5-7 |
| Noise, prior | the same for all methods (σ = 0.1, Foong prior) | differences then come from the method only |
| Candidates (ASSLA, SSLA) | ŷ + evenly spaced offsets over ± scale · sd of the training targets | rule from the authors' code (`NeighborhoodSampling`) |
| Number and range | 301 over ±5 sd (default); authors: 20 over ±1.96 sd | ours: fine enough for a distribution as narrow as the noise, wide enough that the edges carry no weight (tests, edge-weight diagnostic) |
| Density (ASSLA, SSLA) | normalised on the candidate grid; mean, sd, intervals and NLL read from it | ours, as in Experiment 1; the authors' KDE (`--density kde`) adds the kernel width |
| SSLA refit | per candidate y (eq. 12): 1000 full-batch Adam steps (lr 1e-3) from the MAP weights | Algorithm 1 read literally refits once at ŷ, which equals the plug-in; retraining from the trained network as in the authors' code |

The tests check the methods against Bayesian linear regression, where the right answer is
known: at the candidates, SSLA's log-density is the exact one and ASSLA's is the plug-in
log-likelihood. The candidate rule and the KDE step are checked separately.

## UCI with gap splits (Experiment 3)

Get the data once (the standard UCI regression files of Hernández-Lobato & Adams, 2015, as
distributed with Gal's DropoutUncertaintyExps):

    git clone https://github.com/yaringal/DropoutUncertaintyExps data/DropoutUncertaintyExps

Then, per data set, first time SSLA, then run (results are saved per split and method, so
an interrupted run continues where it stopped when started again):

    python experiments/uci/run_uci.py --dataset yacht --timing
    python experiments/uci/run_uci.py --dataset yacht

| | Choice | Source |
|---|---|---|
| Data sets | boston, concrete, energy, kin8nm, naval, power, protein, wine, yacht; SSLA only on the four smallest (boston, concrete, energy, yacht) | Foong et al., App. D; SSLA is too slow for the larger ones |
| Splits | one gap split per input dimension: middle third along that dimension = test set | Foong et al., Sec. 4; ties broken by data order (ours) |
| Preprocessing | inputs and targets standardised with training statistics | Foong et al., App. D |
| Network | 1 hidden layer, 50 tanh units | Foong et al. |
| Prior | N(0, ω²) on every parameter | Foong et al., App. D |
| Noise | log σ² initialised at −1, learned by maximum likelihood with the MAP; then fixed for all methods | Foong et al., App. D; fixing it afterwards (also in SSLA's refits) is ours |
| Training | Adam, minibatches of 100 drawn with replacement; grid search ω ∈ {1, 2}, lr ∈ {0.01, 0.001}, epochs ∈ {40, 100, 200, 400} on 10% validation, retrain on all | Foong et al., App. D; selection by the validation log-likelihood of linearised Laplace (default, `--select laplace`), following Gal & Ghahramani (2016); `--select plugin` uses the MAP network instead |
| Methods | plug-in, linearised Laplace, ASSLA, SSLA (no HMC) | Foong et al. ran no HMC on UCI |
| SSLA refit | 1000 full-batch Adam steps from the MAP, with the selected learning rate | as in the toy problem |
| Candidates | 121 over ±3 sd of the (standardised) training targets, grid density; 601 on yacht, energy and naval; authors' setting: `--n-candidates 20 --candidate-scale 1.96` | as in the toy problem; edge weight reported as a check |
| Metrics | coverage of the 50/75/90/95% intervals (fraction of test y inside), held-out log-likelihood in original units, sd, RMSE; mean ± standard error over splits | coverage as in Rodemann et al., Table 4; log-likelihood and standard errors as in Foong et al. |
| Test subset | optional `--max-test k`: the same random k test points per split for every method | ours, only if SSLA is too slow |