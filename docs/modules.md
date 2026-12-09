# Modules overview

cds2 ships 46 flat public modules (plus 6 subpackages) and a CLI — 52 public modules in total, documented by 47 generated API pages. Every heavy computation is
delegated to NumPy/SciPy; pandas carries tabular data; matplotlib renders
figures.

Two thin wrappers, `cds2.special` and `cds2.distributions`, are
[deprecated since 4.3.0](deprecated.md); prefer `scipy.special` and
`scipy.stats` directly.

## Core scientific stack

| Module | Built on | Purpose |
|---|---|---|
| [`cds2.linalg`](api/linalg.md) | numpy.linalg | solve, det, inv, pinv, eig/eigh, SVD, least squares, cholesky, norms |
| [`cds2.stats`](api/stats.md) | scipy.stats | t-tests, ANOVA, non-parametrics, correlations, chi-square, effect sizes |
| [`cds2.optimize`](api/optimize.md) | scipy.optimize | minimize, root finding, linear programming, curve fitting |
| [`cds2.integrate`](api/integrate.md) | scipy.integrate | quad, multi-dimensional integration, ODE solvers, Newton-Cotes rules |
| [`cds2.interpolate`](api/interpolate.md) | scipy.interpolate | linear/cubic/pchip splines, lagrange, scattered and regular grids |
| [`cds2.signals`](api/signals.md) | scipy.signal | FFT family, PSD/welch/spectrogram, Butterworth filters, peaks, envelope |
| [`cds2.montecarlo`](api/montecarlo.md) | numpy.random | seeded pi estimate, MC integration/expectation, Metropolis-Hastings |
| [`cds2.graph`](api/graph.md) | scipy.sparse.csgraph | components, shortest paths, MST, PageRank, centrality measures |
| [`cds2.ml`](api/ml.md) | numpy + cKDTree | linear/logistic regression, k-means++, PCA, kNN, metrics, generators |
| [`cds2.timeseries`](api/timeseries.md) | pandas | moving average, EWM, decomposition, ACF/PACF, Ljung-Box |
| [`cds2.viz`](api/viz.md) | matplotlib | series, histogram, scatter, heatmap, spectrum, regression, confusion |
| [`cds2.io`](api/io.md) | pandas | CSV/JSON read-write, optional Excel/Parquet bridges, DataFrame summaries |
| [`cds2.calculus`](api/calculus.md) | NumPy/SciPy | derivative, complex-step gradient, jacobian, hessian, error propagation |
| [`cds2.special`](api/special.md) (deprecated) | scipy.special | gamma, erf, Bessels, elliptics, orthogonal polynomials, zeta |
| [`cds2.sparse`](api/sparse.md) | scipy.sparse.linalg | CG/GMRES/BiCGSTAB, Lanczos eigenpairs, truncated SVD |
| [`cds2.spectral`](api/spectral.md) | scipy.sparse | Laplacians, Fiedler vector, algebraic connectivity, spectral clustering |
| [`cds2.distributions`](api/distributions.md) (deprecated) | scipy.stats | pdf/cdf/ppf for twenty-plus distributions |

## Discovery and modelling

| Module | Built on | Purpose |
|---|---|---|
| [`cds2.infotheory`](api/infotheory.md) | NumPy | entropy, KL / Jensen-Shannon divergence, mutual information, permutation entropy |
| [`cds2.chaos`](api/chaos.md) | NumPy | delay embedding, Lyapunov exponents, correlation dimension, Hurst exponent |
| [`cds2.bayes`](api/bayes.md) | scipy.stats | conjugate updates, credible intervals, naive Bayes, Metropolis posteriors |
| [`cds2.metaheuristics`](api/metaheuristics.md) | NumPy | genetic algorithm, particle swarm optimization, simulated annealing |
| [`cds2.geometry`](api/geometry.md) | scipy.spatial | convex hull, closest pair, polygons, point-in-polygon, intersections |
| [`cds2.rl`](api/rl.md) | NumPy | bandits (epsilon-greedy, UCB1), tabular Q-learning, grid world |
| [`cds2.quality`](api/quality.md) | NumPy + scipy.stats | Shewhart/EWMA/CUSUM/p control charts, Cp/Cpk capability, defective PPM |
| [`cds2.design`](api/design.md) | NumPy | full & fractional factorial DOE, Latin hypercube sampling, central composite |
| [`cds2.modeling`](api/modeling.md) | pure Python | expression trees, symbolic diff/integral, polynomial solving, MathModel |
| [`cds2.hypothesis`](api/hypothesis.md) | pure Python | heuristic hypothesis generation with confidence scores |
| [`cds2.knowledge`](api/knowledge.md) | pure Python | knowledge graph, notebook, ranked search |
| [`cds2.scientific`](api/scientific.md) | pure Python | physical constants, formulas and unit conversion |
| [`cds2.quantum`](api/quantum.md) | NumPy | statevector circuit simulator up to 16 qubits |
| [`cds2.nlp`](api/nlp.md) | NumPy | scalar autograd, BPE tokenizer, attention, mini-GPT forward pass |
| [`cds2.cli`](api/cli.md) | argparse | `cds2` console entry point |

| [`cds2.bayesopt`](api/bayesopt.md) | NumPy | Gaussian Process and Bayesian optimization. |
| [`cds2.combinatorial`](api/combinatorial.md) | NumPy | Discrete optimization: TSP heuristics, knapsack, assignment, LCS. |
| [`cds2.data_analysis`](api/data_analysis.md) | pandas | Pandas-backed DataSet and DataFrame bridge. |
| [`cds2.epidemiology`](api/epidemiology.md) | NumPy | Compartmental epidemic models: SIR/SEIR simulation and analysis. |
| [`cds2.finance`](api/finance.md) | NumPy | Quantitative finance: returns, risk metrics, Black-Scholes, VaR. |
| [`cds2.game_theory`](api/game_theory.md) | NumPy | Two-player games: Nash equilibria, dominance, iterated prisoner's dilemma. |
| [`cds2.genetics`](api/genetics.md) | NumPy | DNA sequence analysis: alignment, ORFs, k-mers. |
| [`cds2.guided_fit`](api/guided_fit.md) | matplotlib | Guided scientific fitting adds a user-controlled workflow on top of the low-level optimization API. |
| [`cds2.image`](api/image.md) | NumPy | Grayscale image processing: convolution, edges, morphology. |
| [`cds2.pde`](api/pde.md) | NumPy | Partial differential equations: heat and wave equations in 1D/2D. |
| [`cds2.reliability`](api/reliability.md) | NumPy | Survival analysis and reliability: Kaplan-Meier, Weibull, MTBF. |
| [`cds2.sde`](api/sde.md) | NumPy | Stochastic differential equations: Euler-Maruyama and Milstein ensembles. |
| [`cds2.spatial`](api/spatial.md) | NumPy | Spatial statistics: Moran's I, Geary's C, nearest-neighbor index. |
| [`cds2.text`](api/text.md) | NumPy | Lightweight text analysis: TF-IDF, similarity, summaries. |
| [`cds2.wavelets`](api/wavelets.md) | NumPy | Haar wavelet transforms and wavelet denoising. |

## Import styles

Flat re-exports live on the package root for the most common helpers:

```python
import cds2

cds2.pagerank
cds2.pi_estimate
cds2.minimize
```

Each module can also be imported directly:

```python
from cds2.graph import pagerank
```

## Versioning

Static semantic versioning: `cds2.__version__` mirrors the git tag. The v1.x
zero-dependency line is maintained separately in its own repository.
