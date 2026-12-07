# Learning Julia

A collection of [Pluto](https://plutojl.org) notebooks for learning [Julia](https://julialang.org) by porting mathematics I have already learned in numpy. Each notebook takes a topic from a sibling repository, rebuilds it in Julia, and spends most of its time on what Julia does differently: fast plain loops, multiple dispatch, generic code, automatic differentiation, and a strong numerical ecosystem (Distributions.jl, DifferentialEquations.jl, JuMP).

The rule: **no new mathematics without a numpy original to compare against.** Julia is the new thing here, not the math.

This repository builds on the others in the series:

- [LearningLinearAlgebra](../LearningLinearAlgebra/) — vectors, matrices, transformations, eigenvalues.
- [LearningCalculus](../LearningCalculus/) — derivatives, the chain rule, gradients, gradient descent.
- [LearningProbability](../LearningProbability/) — distributions, sampling, the law of large numbers, the CLT.
- [LearningNeuralNetworks](../LearningNeuralNetworks/) — the deep-learning prerequisites in numpy, PyTorch and MLX.
- [LearningMathFinance](../LearningMathFinance/) — portfolios, risk measures, stochastic processes.

## Curriculum

| # | Notebook | What it covers | Mirrors |
|---|---|---|---|
| 01 | [Arrays, Types and Multiple Dispatch](./notebooks/01_arrays_types_and_dispatch.jl) | 1-based column-major arrays, the type hierarchy, broadcasting with dot syntax, multiple dispatch, a one-hot vector type that makes an embedding lookup free | LearningLinearAlgebra `02_vector_and_linear_transformation`, LearningNeuralNetworks prerequisites 01–02 |
| 02 | [Performance: Loops vs Vectorization](./notebooks/02_performance_loops_vs_vectorization.jl) | compile time vs run time, a `@simd` loop matching `Base.sum`, type stability (globals, abstract fields, `Vector{Any}`) with `@code_warntype`, allocations removed with fusion, `.=`, `mul!` and views, loop order and cache lines, an allocation-free softmax | LearningNeuralNetworks prerequisites 07–08 |
| 03 | [Automatic Differentiation](./notebooks/03_automatic_differentiation.jl) | a generic `Dual <: Real` with promotion rules, a reverse-mode tape rebuilding prerequisites 06's `Value`, ForwardDiff and Zygote checked against hand-derived gradients (neuron, softmax, a two-layer network) and central differences, forward vs reverse cost measured, a custom `rrule`, perturbation confusion | LearningNeuralNetworks prerequisites 04, 06–08 |
| 04 | [Monte Carlo with Distributions.jl](./notebooks/04_monte_carlo_with_distributions.jl) | distributions as typed values, inverse-transform sampling, an allocation-free estimator with standard errors, sample sizes for rare events, the LLN and the CLT (and where the CLT is off), a threaded estimator that is bit-for-bit reproducible on any thread count, Monte Carlo VaR and expected shortfall, antithetic variates, importance sampling | LearningProbability `01_probability_distribution`, `04_sampling_and_point_estimation`; LearningMathFinance `05_risk_measures` |
| 05 | [Stochastic Processes](./notebooks/05_stochastic_processes.jl) | Brownian paths one per column, the reflection principle and the bias of discrete monitoring, Euler–Maruyama's strong (½) and weak (1) orders measured against exact GBM, StochasticDiffEq.jl with adaptive steps and reproducible threaded ensembles, Black–Scholes by Monte Carlo, an Asian option with a control variate, Greeks by ForwardDiff through the simulation, Itô vs Stratonovich, Vasicek | LearningMathFinance `10_stochastic_processes_and_pricing` |
| 06 | Portfolio Optimisation with JuMP | minimum-variance and mean-variance portfolios as quadratic programs, CVaR as a linear program, constraints the closed-form solutions cannot handle | LearningMathFinance `04_portfolio_mathematics`, `05_risk_measures` |
| 07 | A Small Neural Network in Lux | the network of prerequisites notebook 08 in Lux, gradients from Zygote checked against the numpy backward pass | LearningNeuralNetworks prerequisites 08, pytorch 01 |

**Status:** notebooks 01–05 complete (all run end to end with `scripts/check_notebooks.jl`); 06–07 planned.

## Getting Started

Install Julia with [juliaup](https://github.com/JuliaLang/juliaup), then Pluto:

```bash
brew install juliaup
juliaup add release
julia -e 'using Pkg; Pkg.add("Pluto")'
```

Open the notebooks:

```bash
julia -e 'using Pluto; Pluto.run()'
```

and open a file from `notebooks/` in the browser tab Pluto starts.

Each notebook manages its own packages: Pluto installs whatever a notebook's `using` lines need the first time it runs and records the exact versions inside the `.jl` file, so a notebook is reproducible on its own and there is no shared environment to keep in sync. The first run of a notebook is slow (packages download and precompile); later runs are fast.

To run notebooks headlessly and report any cell that errors (the equivalent of `nbconvert --execute`):

```bash
julia scripts/check_notebooks.jl notebooks/*.jl
```

The check runs a copy of each notebook in a temporary directory, so it never rewrites the files. Add `--show-outputs` to print every code cell's output (plots are saved as files and their paths printed), for checking the prose against the numbers.

## Why Pluto, not Jupyter

- A notebook is a plain `.jl` file: readable diffs, no outputs to strip, nothing like nbstripout needed.
- Cells are **reactive**: changing a cell reruns every cell that depends on it, so the notebook is never in a stale state. That also means a variable can be defined in only one cell (use `let … end` blocks for scratch work).
- Sliders and other inputs (PlutoUI) bind directly to variables, which suits exploring a parameter.

## License

This project is for educational purposes.
