### A Pluto.jl notebook ###
# v0.20.4

using Markdown
using InteractiveUtils

# This Pluto notebook uses @bind for interactivity. When running this notebook outside of Pluto, the following 'mock version' of @bind gives bound variables a default value (instead of an error).
macro bind(def, element)
    #! format: off
    quote
        local iv = try Base.loaded_modules[Base.PkgId(Base.UUID("6e696c72-6542-2067-7265-42206c756150"), "AbstractPlutoDingetjes")].Bonds.initial_value catch; b -> missing; end
        local el = $(esc(element))
        global $(esc(def)) = Core.applicable(Base.get, el) ? Base.get(el) : iv(el)
        el
    end
    #! format: on
end

# ╔═╡ 84cc4435-8d37-4ca3-8ffb-94a00ece9098
md"""
# Stochastic Processes

LearningMathFinance module 10 went from a random walk to Brownian motion, from Brownian motion to geometric Brownian motion and Itô's lemma, and from there to Black–Scholes prices checked by Monte Carlo. This notebook takes the same route in Julia. Paths come from hand-written loops in the allocation-free style of notebook 02, and from **StochasticDiffEq.jl**, the SDE part of the DifferentialEquations.jl ecosystem. Every simulation is checked against a closed form: the reflection principle, the lognormal moments of geometric Brownian motion, the Black–Scholes price and its Greeks. On the way the notebook measures the two kinds of discretization error, strong and weak, and corrects a third, the bias of watching a continuous path at discrete times.

It is the Julia companion of LearningMathFinance module 10, notebooks 02–05, and notebook 5 of 7 in the **Learning Julia** series.
"""

# ╔═╡ edc90120-d41c-470c-a54e-a6e2d47ccf6a
md"""
## 1. Introduction

### Why this matters

- Asset prices, interest rates and the parameters of many models evolve randomly in continuous time. Stochastic differential equations (SDEs) describe them; simulation is how most of them are priced, hedged and stress-tested.
- Simulating an SDE introduces errors that plain Monte Carlo does not have: the time step biases the result, and a path observed only at grid points misses what happens between them. Knowing their size, and their rate of decay as the step shrinks, is what separates a reliable simulation from a plausible-looking one.
- Julia's SDE solvers are fast, offer many algorithms behind one interface, and parallelize over paths with one keyword. Because they are ordinary generic Julia code, the techniques of notebooks 02–04 (loops, dispatch, automatic differentiation, threads) apply to them directly.

### What you will be able to do

- Simulate Brownian motion and geometric Brownian motion, exactly where possible and with Euler–Maruyama where not.
- Measure strong and weak convergence and explain their rates, ``\tfrac12`` and 1.
- Define an `SDEProblem`, solve it with fixed and adaptive steps, and run a threaded, reproducible ensemble of paths.
- Price European and path-dependent options by Monte Carlo, reduce the variance with a control variate, and compute Greeks by differentiating the simulation with ForwardDiff.

### Prerequisites

- [Notebook 02](./02_performance_loops_vs_vectorization.jl) (loops and allocations), [notebook 03](./03_automatic_differentiation.jl) (ForwardDiff, for Exercise 6), [notebook 04](./04_monte_carlo_with_distributions.jl) (Monte Carlo estimators and standard errors).
- LearningMathFinance module 10: [from random walk to Brownian motion](../../LearningMathFinance/modules/10_stochastic_processes_and_pricing/02_from_random_walk_to_brownian_motion.ipynb), [geometric Brownian motion and lognormal prices](../../LearningMathFinance/modules/10_stochastic_processes_and_pricing/03_geometric_brownian_motion_and_lognormal_prices.ipynb), [Itô's lemma intuitively](../../LearningMathFinance/modules/10_stochastic_processes_and_pricing/04_itos_lemma_intuitively.ipynb), [Black–Scholes and Monte Carlo pricing](../../LearningMathFinance/modules/10_stochastic_processes_and_pricing/05_black_scholes_and_monte_carlo_pricing.ipynb). The worked examples reuse their numbers.
- LearningProbability: [the normal distribution](../../LearningProbability/coursera/01_probability_distribution/10_normal_distribution.ipynb).
"""

# ╔═╡ 41100fe3-5d88-4d8c-a5ca-06e521d819bb
md"""
## 2. Theory
"""

# ╔═╡ 1496c040-0f87-4bb1-9746-1a035fa7ac10
md"""
### 2.1 Brownian motion

A **random walk** with ``n`` steps of size ``\pm\sqrt{\Delta t}`` over ``[0, T]`` (``\Delta t = T/n``) has variance ``n\,\Delta t = T`` at the end, whatever ``n`` is. As ``n \to \infty`` it converges to **Brownian motion** ``W_t``, the process with

- ``W_0 = 0`` and continuous paths;
- independent increments: ``W_t - W_s`` is independent of everything up to time ``s``;
- normal increments: ``W_t - W_s \sim \mathcal{N}(0,\, t - s)``.

Consequences: ``\operatorname{Cov}(W_s, W_t) = \min(s, t)``; the quadratic variation ``\sum (\Delta W)^2`` over ``[0, T]`` tends to ``T`` (the root of Itô calculus, ``(dW)^2 = dt``); and the **reflection principle**

```math
P\Big(\max_{0 \le s \le T} W_s \ge b\Big) = 2\,P(W_T \ge b) = 2\big(1 - \Phi(b/\sqrt T)\big).
```

**Simulation** on a grid is exact at the grid points: ``W_{t_{k+1}} = W_{t_k} + \sqrt{\Delta t}\,Z_k`` with independent standard normal ``Z_k``. What happens *between* grid points is not simulated, which matters for anything that depends on the path's maximum (section 4.3).
"""

# ╔═╡ ad2fc59e-4455-4b07-b5b4-37cd20923b5a
md"""
### 2.2 SDEs and the Euler–Maruyama scheme

An Itô stochastic differential equation

```math
dX_t = a(X_t, t)\,dt + b(X_t, t)\,dW_t
```

has a drift ``a`` and a diffusion ``b``. The **Euler–Maruyama** (EM) scheme replaces ``dt`` by ``\Delta t`` and ``dW`` by a normal increment:

```math
X_{k+1} = X_k + a(X_k, t_k)\,\Delta t + b(X_k, t_k)\,\Delta W_k,
\qquad \Delta W_k \sim \mathcal{N}(0, \Delta t).
```

Two notions of error:

- **Strong error** ``\mathbb{E}\,|X^{\text{EM}}_T - X_T|``, path by path, with both driven by the same Brownian path. It matters when individual paths matter (hedging simulations, path-dependent payoffs). For EM it decays like ``\Delta t^{1/2}`` when ``b`` depends on ``X``.
- **Weak error** ``|\mathbb{E}[f(X^{\text{EM}}_T)] - \mathbb{E}[f(X_T)]|``, in distribution only. It matters for prices, which are expectations. For EM it decays like ``\Delta t^{1}``.

Higher-order schemes improve the strong rate (Milstein: order 1); **adaptive** schemes such as SRIW1 choose ``\Delta t`` to meet an error tolerance.
"""

# ╔═╡ 7cf6a1b7-db61-4228-a98e-5b27f02e00ad
md"""
### 2.3 Geometric Brownian motion

The standard model of a stock price is

```math
dS_t = \mu S_t\,dt + \sigma S_t\,dW_t .
```

Itô's lemma applied to ``\ln S_t`` gives ``d \ln S_t = (\mu - \tfrac12\sigma^2)\,dt + \sigma\,dW_t``, so the solution is explicit:

```math
S_t = S_0 \exp\!\Big(\big(\mu - \tfrac12\sigma^2\big)t + \sigma W_t\Big).
```

``S_t`` is lognormal with ``\mathbb{E}[S_t] = S_0 e^{\mu t}`` and median ``S_0 e^{(\mu - \sigma^2/2)t}``. The gap between mean and median is the **volatility drag** ``\tfrac12\sigma^2``. Because of the explicit solution, GBM can be sampled **exactly** at any set of times, with no discretization error; that also makes it the ideal test case for measuring the error of a scheme that does discretize, like EM.
"""

# ╔═╡ 342b7d68-2cb2-4cc7-8727-2d93a7622cdb
md"""
### 2.4 Risk-neutral pricing

Under the risk-neutral measure the drift ``\mu`` is replaced by the risk-free rate ``r``, and the price of a payoff ``h`` at ``T`` is its discounted expectation:

```math
V_0 = e^{-rT}\,\mathbb{E}^{\mathbb{Q}}\big[h(S)\big].
```

For a European call, ``h = (S_T - K)^+``, and the expectation has the **Black–Scholes** closed form

```math
C = S_0\,\Phi(d_1) - K e^{-rT}\,\Phi(d_2),
\qquad
d_{1,2} = \frac{\ln(S_0/K) + (r \pm \tfrac12\sigma^2)T}{\sigma\sqrt T}.
```

Monte Carlo prices the same expectation by simulation (notebook 04's estimator with standard error). For European payoffs, ``S_T`` is sampled exactly in one step. **Path-dependent** payoffs (Asian options on an average, barriers on a maximum) need the path at many dates, which is where time stepping and its errors enter.

The **Greeks** are derivatives of the price: delta ``\partial V / \partial S_0 = \Phi(d_1)`` for the call, vega ``\partial V / \partial \sigma = S_0\,\varphi(d_1)\sqrt T``. A Monte Carlo price written as generic Julia code can be differentiated by ForwardDiff (notebook 03) if every path uses the same random numbers (**common random numbers**).
"""

# ╔═╡ 939194a6-97ae-4404-ad5f-e8d1ffa5e18c
md"""
### 2.5 SDEs in Julia: StochasticDiffEq.jl

- `SDEProblem(drift, noise, u0, tspan, p)` defines the problem: `drift(u, p, t)` is ``a``, `noise(u, p, t)` is ``b``, `p` holds parameters (here a `NamedTuple`).
- `solve(problem, EM(); dt=0.01, seed=1)` integrates with Euler–Maruyama and a fixed step; `solve(problem, SRIW1())` uses an adaptive, higher-order method. The solution object holds the times `sol.t`, the states `sol.u` and the Brownian path that drove them, `sol.W`, so the exact GBM solution can be evaluated on the same path.
- `EnsembleProblem(problem)` plus `solve(…, EnsembleThreads(); trajectories=10_000, seed=42)` simulates many independent paths on all threads. The `seed` generates one seed per trajectory, so the ensemble is reproducible regardless of the thread count (the scheme of notebook 04, section 2.5, built into the package). The individual solutions are in `ensemble.u`.
- `save_everystep=false` keeps only the endpoints, which is all a European price needs.

StochasticDiffEq.jl is a large package: the first `using` in a fresh environment takes minutes to install and precompile. The SciML interfaces also evolve; this notebook follows the current one (per-trajectory seeds through `seed=…`).
"""

# ╔═╡ b361498b-271c-4f51-a79f-71b79d92d97b
md"""
### 2.6 Translation table

| numpy / Python | Julia | Note |
|---|---|---|
| `np.cumsum(np.sqrt(dt) * rng.standard_normal((paths, steps)), axis=1)` | `cumsum(sqrt(dt) .* randn(rng, steps, paths); dims=1)` | one path per **column** (column-major) |
| a Python loop over time steps | the same loop | fast in Julia (notebook 02) |
| `sdeint.itoEuler(f, G, y0, tspan)` | `solve(SDEProblem(f, g, u0, tspan), EM(); dt)` | |
| hand-written adaptive schemes | `SRIW1()`, `SOSRI()` | adaptive, higher strong order |
| `multiprocessing` over paths | `EnsembleThreads()` | reproducible with `seed` |
| `scipy.stats.norm.cdf` | `cdf(Normal(), x)` | Distributions.jl |
| finite-difference (bump-and-revalue) Greeks | `ForwardDiff.derivative(price, S0)` | exact for the simulated estimator |
"""

# ╔═╡ 489276e5-05ac-4691-8808-668bf707d26b
md"""
## 3. Worked Examples

**Example 1: the maximum of Brownian motion (LearningMathFinance 10/02).** Over one year,

```math
P\Big(\max_{[0, 1]} W \ge 1\Big) = 2(1 - \Phi(1)) = 2 \times 0.1587 = 0.317,
\qquad
P(W_1 \ge 1) = 0.159 .
```

A simulation that checks the maximum only at ``n`` grid points misses crossings between them. A classical correction (Broadie, Glasserman and Kou) says the discretely monitored path behaves like the continuous one with the barrier shifted out by ``\beta\sqrt{\Delta t}``, ``\beta = 0.5826``. With ``n = 100`` steps, ``\Delta t = 0.01``:

```math
P_{\text{discrete}} \approx 2\big(1 - \Phi(1 + 0.5826 \times 0.1)\big) = 2\big(1 - \Phi(1.0583)\big) = 0.290 .
```

**Example 2: ten years of GBM (LearningMathFinance 10/03).** ``S_0 = 100``, ``\mu = 7\%``, ``\sigma = 20\%``, so ``\mu - \tfrac12\sigma^2 = 5\%``. Mean ``\mathbb{E}[S_{10}] = 100\,e^{0.7} = 201.4``; median ``100\,e^{0.5} = 164.9``; the standard deviation of ``\ln S_{10}`` is ``0.2\sqrt{10} = 0.632``, so

```math
P(S_{10} < 100) = \Phi\!\left(\frac{-0.5}{0.632}\right) = \Phi(-0.791) = 21.4\% .
```

**Example 3: Black–Scholes (LearningMathFinance 10/05).** ``S_0 = K = 100``, ``T = 1``, ``r = 1\%``, ``\sigma = 20\%``: ``d_1 = (0 + 0.01 + 0.02)/0.2 = 0.15``, ``d_2 = -0.05``, ``\Phi(d_1) = 0.5596``, ``\Phi(d_2) = 0.4801``, ``Ke^{-rT} = 99.005``:

```math
C = 55.96 - 99.005 \times 0.4801 = 8.43,
\qquad
P = C - S_0 + Ke^{-rT} = 7.44 .
```

Delta is ``\Phi(d_1) = 0.560``; vega is ``100\,\varphi(0.15) = 39.4`` per unit of volatility. With a discounted-payoff standard deviation of about 13.5, ``10^6`` paths give a standard error of ``0.0135``.

**Example 4: the weak error of Euler–Maruyama for GBM.** EM's expected value is deterministic: each step multiplies the mean by ``(1 + \mu\Delta t)``, so ``\mathbb{E}[S^{\text{EM}}_T] = S_0(1 + \mu\Delta t)^n``. With ``T = 1``, ``\mu = 7\%`` and ``n = 10`` steps:

```math
100\big(e^{0.07} - 1.007^{10}\big) = 100\,(1.072508 - 1.072247) = 0.026,
```

and since ``(1 + \mu\Delta t)^n = e^{\mu T - \mu^2 T\Delta t/2 + \dots}``, the error is about ``S_0 e^{\mu T}\,\tfrac12\mu^2 T\,\Delta t``, proportional to ``\Delta t``: weak order 1.
"""

# ╔═╡ 94e22ba0-ed78-448f-809c-2f121934af9b
md"""
## 4. Julia Examples
"""

# ╔═╡ 83b1e157-9a72-45be-8d95-c1917cf25b72
md"""
### 4.1 Packages

StochasticDiffEq for the SDE solvers, Distributions for ``\Phi``, ForwardDiff for the Greeks in Exercise 6. The first run of this notebook installs and precompiles StochasticDiffEq, which can take several minutes.
"""

# ╔═╡ 76de8000-154f-4c0c-95e0-6b96641b96a5
using StochasticDiffEq, Distributions, ForwardDiff, Random, Statistics, Plots, PlutoUI

# ╔═╡ 02034eb2-da26-470c-87ac-25322fbe1cfa
TableOfContents()

# ╔═╡ 3e8943a6-085d-4f7e-b47c-a552a7841538
Φ(x) = cdf(Normal(), x)

# ╔═╡ 05821b3b-3ea6-4157-899f-f1e25d4e2c1f
md"""
### 4.2 Brownian paths

`brownian_paths` returns an ``(n + 1) \times m`` matrix: row ``k + 1`` is time ``k\,\Delta t``, and each **column** is one path, so a path is contiguous in memory (notebook 01's column-major order). With ``2 \times 10^4`` paths of 100 steps, the sample variance of ``W_1`` is close to 1 and the covariance of ``W_{0.25}`` and ``W_1`` close to ``\min(0.25, 1) = 0.25``, the numbers of LearningMathFinance 10/02's Example 2. The quadratic variation of each path is close to ``T = 1``.
"""

# ╔═╡ b2095ec3-dfbd-4bd4-b5a5-06ac2ca1318c
function brownian_paths(rng, n_steps, n_paths; T=1.0)
    dt = T / n_steps
    increments = sqrt(dt) .* randn(rng, n_steps, n_paths)
    return vcat(zeros(1, n_paths), cumsum(increments; dims=1))
end

# ╔═╡ 4c82133d-87b6-4d7e-be9f-ddb9ea28c506
let
    W = brownian_paths(Xoshiro(1), 100, 20_000)
    W_quarter = W[26, :]          # t = 0.25
    W_one = W[101, :]             # t = 1
    quadratic_variation = vec(sum(abs2, diff(W; dims=1); dims=1))

    @assert abs(var(W_one) - 1) < 0.05
    @assert abs(cov(W_quarter, W_one) - 0.25) < 0.03
    @assert abs(mean(quadratic_variation) - 1) < 0.01
    (
        variance_W1 = var(W_one),
        covariance_W025_W1 = cov(W_quarter, W_one),
        correlation = cor(W_quarter, W_one),
        mean_quadratic_variation = mean(quadratic_variation),
        std_quadratic_variation = std(quadratic_variation),
    )
end

# ╔═╡ e830f3f5-8b43-46ec-9ee3-6bd5edf6321d
md"""
The correlation is close to ``\sqrt{0.25 / 1} = 0.5``. The quadratic variation varies very little from path to path (its standard deviation is ``\sqrt{2\Delta t\,T} \approx 0.14``, shrinking with the step): ``\sum(\Delta W)^2`` is nearly deterministic, the numerical face of ``(dW)^2 = dt``.
"""

# ╔═╡ fed1fc22-d1ce-4ea0-b489-9ce8f70d8b14
md"""
### 4.3 The maximum, and the bias of discrete monitoring

`max_hit_fraction` simulates paths step by step and stops a path as soon as it reaches the level 1, so it never stores a path and allocates nothing. With ``10^5`` paths and ``n = 10, 100, 1000`` steps the fraction of hits climbs towards the continuous value 0.317, but slowly, because the bias shrinks only like ``\sqrt{\Delta t}``. The shifted-barrier formula of worked example 1 predicts each discrete value closely, best for fine grids.
"""

# ╔═╡ 78123294-5fdd-4bb5-80bf-fe81115fa177
function max_hit_fraction(rng, n_steps, n_paths; level=1.0)
    dt = 1 / n_steps
    hits = 0
    for _ in 1:n_paths
        w = 0.0
        for _ in 1:n_steps
            w += sqrt(dt) * randn(rng)
            if w >= level
                hits += 1
                break
            end
        end
    end
    return hits / n_paths
end

# ╔═╡ 226c073d-284a-4673-b90c-4af6eab4d22c
let
    n_paths = 10^5
    continuous = 2 * (1 - Φ(1))
    rows = map([10, 100, 1000]) do n_steps
        simulated = max_hit_fraction(Xoshiro(n_steps), n_steps, n_paths)
        corrected = 2 * (1 - Φ(1 + 0.5826 * sqrt(1 / n_steps)))
        standard_error = sqrt(simulated * (1 - simulated) / n_paths)
        (steps = n_steps, simulated = simulated, corrected_formula = corrected, standard_error = standard_error)
    end
    @assert isapprox(continuous, 0.317; atol=5e-4)
    for row in rows[2:end]
        @assert abs(row.simulated - row.corrected_formula) < 4 * row.standard_error
    end
    @assert all(row.simulated < continuous for row in rows)
    (continuous_value = continuous, rows = rows)
end

# ╔═╡ a7c24a17-9811-4fcd-8454-efbff98b720d
md"""
### 4.4 Euler–Maruyama against the exact solution

`gbm_exact_and_euler` drives one EM path and the exact GBM solution with the **same** Brownian increments, so the difference at ``T`` is the strong error of that path. Averaging over ``10^4`` paths for ``n = 4, 16, \dots, 1024`` steps estimates the strong error. The weak error needs no simulation: worked example 4 gives it in closed form. The slopes of ``\log(\text{error})`` against ``\log \Delta t``, fitted by least squares, are close to ``\tfrac12`` and 1.
"""

# ╔═╡ aa0c6cef-c251-4603-a363-0d656fbcd2ff
function gbm_exact_and_euler(rng, S0, μ, σ, T, n_steps)
    dt = T / n_steps
    S_euler = S0
    W = 0.0
    for _ in 1:n_steps
        dW = sqrt(dt) * randn(rng)
        S_euler += μ * S_euler * dt + σ * S_euler * dW
        W += dW
    end
    S_exact = S0 * exp((μ - σ^2 / 2) * T + σ * W)
    return S_exact, S_euler
end

# ╔═╡ 61489c39-ea24-4cca-8ebb-9299b9b85801
convergence = let
    S0, μ, σ, T = 100.0, 0.07, 0.20, 1.0
    steps = [4, 16, 64, 256, 1024]
    strong = Float64[]
    for n in steps
        rng = Xoshiro(n)
        total = 0.0
        for _ in 1:10_000
            S_exact, S_euler = gbm_exact_and_euler(rng, S0, μ, σ, T, n)
            total += abs(S_euler - S_exact)
        end
        push!(strong, total / 10_000)
    end
    weak = [S0 * (exp(μ * T) - (1 + μ * T / n)^n) for n in steps]
    (dt = T ./ steps, strong = strong, weak = weak)
end

# ╔═╡ 9d45c911-ad51-4828-9a32-e83100de3469
let
    slope(x, y) = (fit = hcat(ones(length(x)), log.(x)) \ log.(y); fit[2])
    strong_order = slope(convergence.dt, convergence.strong)
    weak_order = slope(convergence.dt, convergence.weak)
    weak_10_steps = 100 * (exp(0.07) - 1.007^10)

    @assert 0.4 < strong_order < 0.6
    @assert 0.98 < weak_order < 1.02
    @assert round(weak_10_steps; digits=3) == 0.026
    (strong_order = strong_order, weak_order = weak_order, weak_error_10_steps = weak_10_steps)
end

# ╔═╡ 92f349f7-aebc-4d8e-a3dd-ca3cb873d86c
md"""
### 4.5 StochasticDiffEq.jl

The same GBM as an `SDEProblem` over ten years, with the parameters of worked example 2 in a `NamedTuple`. One EM path with ``\Delta t = 0.01`` is compared with the exact solution evaluated on the Brownian path the solver used, `sol.W`; the adaptive SRIW1 method gets much closer to its exact solution, with fewer steps.
"""

# ╔═╡ 1b177d82-3f89-41cc-9493-d1ec16d7e4c7
gbm_drift(u, p, t) = p.μ * u

# ╔═╡ 734c1780-8ff0-4b04-8eb2-6c3de47781dc
gbm_noise(u, p, t) = p.σ * u

# ╔═╡ e880693e-9f09-4414-b0d3-efb6c6394103
gbm_problem = SDEProblem(gbm_drift, gbm_noise, 100.0, (0.0, 10.0), (μ = 0.07, σ = 0.20))

# ╔═╡ 06e11cea-9d1d-4b80-bd38-bff2faed7b88
let
    exact_on(sol) = 100 * exp((0.07 - 0.20^2 / 2) * sol.t[end] + 0.20 * sol.W.u[end])

    euler = solve(gbm_problem, EM(); dt=0.01, seed=1)
    adaptive = solve(gbm_problem, SRIW1(); seed=1)
    euler_error = abs(euler.u[end] - exact_on(euler)) / exact_on(euler)
    adaptive_error = abs(adaptive.u[end] - exact_on(adaptive)) / exact_on(adaptive)

    @assert euler_error < 0.05
    @assert adaptive_error < 0.01
    (
        euler = (steps = length(euler.t) - 1, final = euler.u[end], exact = exact_on(euler), relative_error = euler_error),
        sriw1 = (steps = length(adaptive.t) - 1, final = adaptive.u[end], exact = exact_on(adaptive), relative_error = adaptive_error),
    )
end

# ╔═╡ af4e2d59-eaee-4f38-8d75-6f8bada0cfc1
md"""
**An ensemble on all threads.** ``10^4`` trajectories with `EnsembleThreads()`, a master `seed`, and only the endpoints saved. The terminal values reproduce worked example 2 within their standard errors: the mean ``201.4`` (standard error about ``142/\sqrt{10^4} = 1.4``), the median ``164.9`` and ``P(S_{10} < 100) = 21.4\%``. Solving again with the same seed gives the identical ensemble.
"""

# ╔═╡ 612ffd29-ad09-45e3-a63d-f5e8ed4616ac
gbm_ensemble = solve(EnsembleProblem(gbm_problem), EM(), EnsembleThreads();
    dt=0.01, trajectories=10_000, save_everystep=false, seed=42);

# ╔═╡ 8c1e414e-18c5-44b4-9dfa-9d2b68a191f3
let
    terminal = [path.u[end] for path in gbm_ensemble.u]
    repeated = solve(EnsembleProblem(gbm_problem), EM(), EnsembleThreads();
        dt=0.01, trajectories=10_000, save_everystep=false, seed=42)
    @assert [path.u[end] for path in repeated.u] == terminal

    exact_mean = 100 * exp(0.7)
    exact_sd = exact_mean * sqrt(exp(0.2^2 * 10) - 1)
    exact_probability = Φ(-0.5 / (0.2 * sqrt(10)))
    @assert abs(mean(terminal) - exact_mean) < 4 * exact_sd / sqrt(10_000)
    @assert isapprox(median(terminal), 100 * exp(0.5); rtol=0.03)
    @assert abs(mean(terminal .< 100) - exact_probability) < 4 * sqrt(0.214 * 0.786 / 10_000)
    (
        threads = Threads.nthreads(),
        mean = (simulated = mean(terminal), exact = exact_mean),
        median = (simulated = median(terminal), exact = 100 * exp(0.5)),
        probability_below_100 = (simulated = mean(terminal .< 100), exact = exact_probability),
    )
end

# ╔═╡ 878f6dcc-de17-4355-89d9-06881210e043
md"""
### 4.6 Pricing a European call

The Black–Scholes formula of section 2.4, and a Monte Carlo price that samples ``S_T`` exactly from a vector of standard normals `z`. Passing `z` in, instead of drawing inside, is what makes the estimator a deterministic function of ``S_0`` and ``\sigma``, the common random numbers that Exercise 6 differentiates. With ``10^6`` paths the price matches worked example 3, ``8.43``, within its standard error of about ``0.0135``.
"""

# ╔═╡ d3125a56-b91a-43a6-b859-b4c1396325e1
function black_scholes_call(S0, K, T, r, σ)
    d1 = (log(S0 / K) + (r + σ^2 / 2) * T) / (σ * sqrt(T))
    d2 = d1 - σ * sqrt(T)
    return S0 * Φ(d1) - K * exp(-r * T) * Φ(d2)
end

# ╔═╡ fae94480-eb90-44bf-933a-5aef28b6d98e
function monte_carlo_call(S0, K, T, r, σ, z)
    total = zero(S0 * σ)
    total_squares = zero(S0 * σ)
    for zi in z
        S_T = S0 * exp((r - σ^2 / 2) * T + σ * sqrt(T) * zi)
        payoff = exp(-r * T) * max(S_T - K, zero(S_T))
        total += payoff
        total_squares += payoff^2
    end
    n = length(z)
    estimate = total / n
    return (price = estimate, standard_error = sqrt((total_squares / n - estimate^2) / (n - 1)))
end

# ╔═╡ 0b95285f-3687-4eab-b1ba-0aa7fae4ddf5
pricing_normals = randn(Xoshiro(5), 10^6);

# ╔═╡ 507b6ee3-cabf-4657-a810-c3a511f268e1
let
    exact = black_scholes_call(100.0, 100.0, 1.0, 0.01, 0.20)
    put = exact - 100 + 100 * exp(-0.01)
    mc = monte_carlo_call(100.0, 100.0, 1.0, 0.01, 0.20, pricing_normals)

    @assert round(exact; digits=2) == 8.43 && round(put; digits=2) == 7.44
    @assert abs(mc.price - exact) < 4 * mc.standard_error
    @assert isapprox(mc.standard_error * sqrt(10^6), 13.5; rtol=0.02)
    (black_scholes = exact, put_by_parity = put, monte_carlo = mc, payoff_standard_deviation = mc.standard_error * sqrt(10^6))
end

# ╔═╡ 0b3590ad-70a7-4f0c-a438-ff47b048fd0e
md"""
## 5. Visualizations
"""

# ╔═╡ 71e050ee-8181-4300-8677-15718673cb2a
md"""
### 5.1 From random walk to Brownian motion

A scaled random walk on ``[0, 1]``: ``n`` coin flips, each a step of ``\pm\sqrt{1/n}``. Choose ``n``. With few steps the walk is visibly a staircase; by a few thousand it has the rough look of Brownian motion. At every ``n`` its variance at time ``t`` is ``t``, and the dashed ``\pm 1.96\sqrt t`` band contains it 95% of the time at any fixed ``t``.
"""

# ╔═╡ 5d8aacd9-05f6-45ad-b91b-0bbaee4eb99b
@bind walk_steps Select([4, 16, 64, 256, 1024, 4096]; default=64)

# ╔═╡ 6561cfaf-af67-4ce9-9ced-05ed76ac7283
let
    rng = Xoshiro(8)
    t = range(0, 1; length=walk_steps + 1)
    p = plot(title="Scaled random walks with n = $(walk_steps) steps of ±√(1/n)",
        xlabel="time t", ylabel="value", size=(800, 500), legend=:topleft, ylims=(-3, 3), right_margin=6Plots.mm)
    for path in 1:5
        flips = rand(rng, (-1.0, 1.0), walk_steps)
        plot!(p, t, vcat(0.0, cumsum(flips .* sqrt(1 / walk_steps))); label=path == 1 ? "random walks" : "", color=path, linewidth=1)
    end
    band = 1.96 .* sqrt.(range(0, 1; length=200))
    plot!(p, range(0, 1; length=200), band; color=:black, linestyle=:dash, label="±1.96√t")
    plot!(p, range(0, 1; length=200), -band; color=:black, linestyle=:dash, label="")
end

# ╔═╡ b50d43b3-9ccd-40ae-a83c-e371838c35f9
md"""
### 5.2 Ten years of geometric Brownian motion

The fan chart of LearningMathFinance 10/03, rebuilt: 2000 paths sampled **exactly** at monthly dates (no discretization error), 30 of them drawn in grey, the band between the 5% and 95% quantiles at each date, and the mean ``S_0 e^{\mu t}`` and median ``S_0 e^{(\mu - \sigma^2/2)t}`` curves. The mean runs above the median, increasingly so: volatility drag. The paths are stored one per column, and each step multiplies a whole row by its lognormal factor.
"""

# ╔═╡ 7d374466-fc6a-47e5-a7ff-6375dd4aa78d
let
    rng = Xoshiro(9)
    S0, μ, σ = 100.0, 0.07, 0.20
    months = 120
    dt = 1 / 12
    paths = 2000
    S = zeros(months + 1, paths)
    S[1, :] .= S0
    for k in 1:months
        S[k + 1, :] .= S[k, :] .* exp.((μ - σ^2 / 2) * dt .+ σ * sqrt(dt) .* randn(rng, paths))
    end
    years = (0:months) .* dt
    lower = [quantile(S[k, :], 0.05) for k in 1:months + 1]
    upper = [quantile(S[k, :], 0.95) for k in 1:months + 1]

    p = plot(years, lower; fillrange=upper, fillalpha=0.15, linewidth=0, color=:steelblue,
        label="5–95% of paths", title="Geometric Brownian motion: μ = 7%, σ = 20%, S₀ = 100",
        xlabel="years", ylabel="price", ylims=(0, 600), size=(800, 500), legend=:topleft, right_margin=6Plots.mm)
    for path in 1:30
        plot!(p, years, S[:, path]; color=:gray, alpha=0.3, linewidth=0.6, label="")
    end
    plot!(p, years, S0 .* exp.(μ .* years); color=:firebrick, linewidth=2, label="mean S₀e^(μt)")
    plot!(p, years, S0 .* exp.((μ - σ^2 / 2) .* years); color=:steelblue, linewidth=2, label="median S₀e^((μ−σ²/2)t)")
end

# ╔═╡ 158c5ae4-c106-40a7-912a-3dae3f2de2ce
md"""
### 5.3 Strong and weak convergence of Euler–Maruyama

The errors of section 4.4 against the step size, log–log, with dashed reference lines of slope ``\tfrac12`` and 1, drawn a factor of two above the data so they stay visible. The strong error runs parallel to the ``\sqrt{\Delta t}`` line and the weak error parallel to the ``\Delta t`` line: halving the error costs four times the steps for paths, but only twice for prices.
"""

# ╔═╡ 492b8e3a-7fab-432e-ae4e-1cb8415bea39
let
    c = convergence
    p = plot(c.dt, c.strong; marker=:circle, label="strong error E|S_EM − S|", xscale=:log10, yscale=:log10,
        title="Euler–Maruyama for GBM: error vs step size (log–log)", xlabel="step size Δt", ylabel="error",
        size=(800, 500), legend=:bottomright, right_margin=6Plots.mm)
    plot!(p, c.dt, c.weak; marker=:square, label="weak error |E S_EM − E S|")
    plot!(p, c.dt, 2 .* c.strong[1] .* sqrt.(c.dt ./ c.dt[1]); linestyle=:dash, color=:black, label="slope ½ (reference)")
    plot!(p, c.dt, 2 .* c.weak[1] .* (c.dt ./ c.dt[1]); linestyle=:dash, color=:gray, label="slope 1 (reference)")
end

# ╔═╡ 48a71c9f-03d3-47f2-9ef2-5c6c77879d99
md"""
### 5.4 A Monte Carlo price converging

The running Monte Carlo price of the call over the first ``n`` of the ``10^6`` normals, with its ``\pm 1.96`` standard-error band, against the Black–Scholes price. The band narrows like ``1/\sqrt n`` (a straight funnel on the log axis) and contains the exact price throughout most of the run.
"""

# ╔═╡ 36b7f8af-e568-46a7-9f6a-b6be4776dcee
let
    sizes = round.(Int, 10 .^ range(2, 6; length=40))
    results = [monte_carlo_call(100.0, 100.0, 1.0, 0.01, 0.20, view(pricing_normals, 1:n)) for n in sizes]
    prices = [r.price for r in results]
    errors = [1.96 * r.standard_error for r in results]
    exact = black_scholes_call(100.0, 100.0, 1.0, 0.01, 0.20)

    plot(sizes, prices; ribbon=errors, fillalpha=0.2, marker=:circle, markersize=2, label="Monte Carlo ± 1.96 SE",
        xscale=:log10, title="Monte Carlo price of the at-the-money call (log x axis)",
        xlabel="number of paths", ylabel="price", size=(800, 500), legend=:topright, right_margin=6Plots.mm)
    hline!([exact]; color=:black, linestyle=:dash, label="Black–Scholes 8.433")
end

# ╔═╡ f8fe1a0b-d0ab-429c-9bbd-9e0a8af760e5
md"""
## 6. Exercises

### Basic

**Exercise 1.** Check ``\operatorname{Cov}(W_s, W_t) = \min(s, t)`` and ``\operatorname{Corr}(W_s, W_t) = \sqrt{s/t}`` by simulation for ``s = 0.5``, ``t = 0.75``.

**Exercise 2.** Volatility drag (LearningMathFinance 10/03, Example 4). With ``\mu = 7\%`` and ``\sigma = 40\%``, the median drift is ``\mu - \tfrac12\sigma^2 = -1\%``. Compute ``P(S_{30} < S_0)`` and ``\mathbb{E}[S_{30}]/S_0`` exactly, and check both by exact sampling of ``10^5`` terminal values.

### Intermediate

**Exercise 3.** The Itô integral ``\int_0^1 W\,dW`` (LearningMathFinance 10/04, Example 3). On paths of ``10^4`` steps, compare the left-point sum ``\sum W_{t_k}\,\Delta W_k`` with ``\tfrac12(W_1^2 - 1)`` and the midpoint sum ``\sum \tfrac12(W_{t_k} + W_{t_{k+1}})\,\Delta W_k`` with ``\tfrac12 W_1^2``. Which identity is exact, and why do the two sums differ?

**Exercise 4.** The Vasicek interest-rate model ``dr_t = \theta(m - r_t)\,dt + s\,dW_t`` (an Ornstein–Uhlenbeck process) with ``\theta = 0.5``, ``m = 3\%``, ``s = 1\%``, starting at ``r_0 = 8\%``. Simulate ``10^4`` paths to ``T = 5`` with StochasticDiffEq, and compare the mean and standard deviation of ``r_5`` with the exact ``m + (r_0 - m)e^{-\theta T}`` and ``s\sqrt{(1 - e^{-2\theta T})/(2\theta)}``.

### Advanced

**Exercise 5.** An Asian call pays ``(\bar S - K)^+`` where ``\bar S`` is the arithmetic average of 12 monthly prices. There is no closed form, but the **geometric** average has one. Price the arithmetic Asian by Monte Carlo with ``10^5`` paths, then use the geometric Asian as a **control variate** and compare the standard errors.

**Exercise 6.** Greeks by automatic differentiation. Differentiate `monte_carlo_call` with ForwardDiff with respect to ``S_0`` and ``\sigma``, using the fixed `pricing_normals`, and compare with the Black–Scholes delta ``\Phi(d_1)`` and vega ``S_0\varphi(d_1)\sqrt T``. Why does it matter that the normals are fixed?
"""

# ╔═╡ 9b10ae84-4610-4c22-85e4-e9289a1d14ba
md"""
## 7. Solutions
"""

# ╔═╡ b70cc24c-ffe7-4221-b27c-91727a7b8a52
md"""
### Solution 1

``\operatorname{Cov}(W_{0.5}, W_{0.75}) = 0.5`` and ``\operatorname{Corr} = \sqrt{0.5/0.75} = 0.816``. The reason is independence of increments: ``W_{0.75} = W_{0.5} + (W_{0.75} - W_{0.5})``, and the second term is independent of ``W_{0.5}``, so the covariance is ``\operatorname{Var}(W_{0.5}) = 0.5``.
"""

# ╔═╡ 7c3737fb-8b15-4ecb-b974-6a542f5f7009
let
    W = brownian_paths(Xoshiro(11), 100, 20_000)
    W_half = W[51, :]
    W_three_quarters = W[76, :]
    @assert abs(cov(W_half, W_three_quarters) - 0.5) < 0.03
    @assert abs(cor(W_half, W_three_quarters) - sqrt(0.5 / 0.75)) < 0.01
    (covariance = cov(W_half, W_three_quarters), correlation = cor(W_half, W_three_quarters), exact_correlation = sqrt(0.5 / 0.75))
end

# ╔═╡ 3f1fb46b-7c7e-4b0a-bd31-9df7c392243a
md"""
### Solution 2

``\ln(S_{30}/S_0) \sim \mathcal{N}(-0.01 \times 30,\ 0.4^2 \times 30)``, so ``P(S_{30} < S_0) = \Phi\big(0.3/(0.4\sqrt{30})\big) = \Phi(0.137) = 55.4\%``: more likely than not to lose money over 30 years. Yet ``\mathbb{E}[S_{30}]/S_0 = e^{0.07 \times 30} = e^{2.1} = 8.17``. A few paths grow enormously and carry the mean, while the typical path shrinks. The sample mean is a noisy estimate here (the lognormal with ``\sigma\sqrt{30} = 2.2`` is extremely skewed), so it gets a loose tolerance; the probability is estimated precisely.
"""

# ╔═╡ 7f2e25aa-5418-40f6-9eac-26e79ccb8ae6
let
    μ, σ, T = 0.07, 0.40, 30.0
    rng = Xoshiro(21)
    ratios = exp.((μ - σ^2 / 2) * T .+ σ * sqrt(T) .* randn(rng, 10^5))
    exact_probability = Φ(0.01 * sqrt(T) / σ)
    @assert round(exact_probability; digits=3) == 0.554
    @assert abs(mean(ratios .< 1) - exact_probability) < 4 * sqrt(0.554 * 0.446 / 10^5)
    @assert isapprox(mean(ratios), exp(2.1); rtol=0.3)
    (probability_of_loss = (simulated = mean(ratios .< 1), exact = exact_probability),
     mean_ratio = (simulated = mean(ratios), exact = exp(2.1)), median_ratio = median(ratios))
end

# ╔═╡ e97ef854-d833-4106-a4b4-cc4d98607958
md"""
### Solution 3

Write ``\Delta W_k = W_{t_{k+1}} - W_{t_k}``. The **midpoint** sum telescopes exactly:

```math
\sum_k \tfrac12(W_{t_k} + W_{t_{k+1}})(W_{t_{k+1}} - W_{t_k}) = \sum_k \tfrac12\big(W_{t_{k+1}}^2 - W_{t_k}^2\big) = \tfrac12 W_1^2,
```

the rule of ordinary calculus (this is the Stratonovich integral). The **left-point** sum differs from it by ``\tfrac12\sum (\Delta W_k)^2``, the quadratic variation, which tends to 1:

```math
\sum_k W_{t_k}\,\Delta W_k = \tfrac12 W_1^2 - \tfrac12\sum_k (\Delta W_k)^2 \;\longrightarrow\; \tfrac12(W_1^2 - 1).
```

So the Itô identity holds up to the fluctuation of the quadratic variation (small, and shrinking with the step), while the Stratonovich identity holds to rounding error. The Itô integral is the one that does not look into the future (it evaluates ``W`` at the start of each step), which is why finance uses it. On LearningMathFinance's example path with ``W_1 = 1.2`` the two give ``0.22`` and ``0.72``.
"""

# ╔═╡ 52c10b11-01a8-47ce-ade2-404c47c10300
let
    W = brownian_paths(Xoshiro(31), 10_000, 200)
    ΔW = diff(W; dims=1)
    left = vec(sum(W[1:end-1, :] .* ΔW; dims=1))
    midpoint = vec(sum((W[1:end-1, :] .+ W[2:end, :]) ./ 2 .* ΔW; dims=1))
    W1 = W[end, :]

    @assert maximum(abs.(midpoint .- W1 .^ 2 ./ 2)) < 1e-10
    @assert mean(abs.(left .- (W1 .^ 2 .- 1) ./ 2)) < 0.02
    @assert abs(mean(left)) < 0.2 && abs(mean(midpoint) - 0.5) < 0.2
    (
        max_error_stratonovich_identity = maximum(abs.(midpoint .- W1 .^ 2 ./ 2)),
        mean_error_ito_identity = mean(abs.(left .- (W1 .^ 2 .- 1) ./ 2)),
        mean_ito_sum = mean(left),
        mean_midpoint_sum = mean(midpoint),
        example_path = (ito = (1.2^2 - 1) / 2, ordinary = 1.2^2 / 2),
    )
end

# ╔═╡ 43d1da0d-38b6-4eda-98cd-6686b06c9dda
md"""
### Solution 4

The rate is pulled back towards ``m`` at speed ``\theta``. The mean decays exponentially from ``r_0`` to ``m``, ``m + (r_0 - m)e^{-\theta T} = 0.03 + 0.05e^{-2.5} = 3.41\%``, and the variance grows towards the stationary ``s^2/(2\theta)``: ``\operatorname{sd}(r_5) = 0.01\sqrt{(1 - e^{-5})/1} = 0.997\%``. The noise is additive (``b`` does not depend on ``r``), so EM has strong order 1 here, and with ``\Delta t = 0.01`` its bias is negligible against the Monte Carlo error. Unlike GBM, the Vasicek rate can go negative, with probability ``\Phi(-3.41/0.997)`` at ``T = 5``, a few in ten thousand.
"""

# ╔═╡ 6b3407a2-aa9c-414c-b2cf-bd09eafce1ef
let
    θ, m, s, r0, T = 0.5, 0.03, 0.01, 0.08, 5.0
    vasicek = SDEProblem((r, p, t) -> θ * (m - r), (r, p, t) -> s, r0, (0.0, T))
    ensemble = solve(EnsembleProblem(vasicek), EM(), EnsembleThreads();
        dt=0.01, trajectories=10_000, save_everystep=false, seed=43)
    rates = [path.u[end] for path in ensemble.u]

    exact_mean = m + (r0 - m) * exp(-θ * T)
    exact_sd = s * sqrt((1 - exp(-2θ * T)) / (2θ))
    @assert abs(mean(rates) - exact_mean) < 4 * exact_sd / sqrt(10_000)
    @assert isapprox(std(rates), exact_sd; rtol=0.05)
    (mean = (simulated = mean(rates), exact = exact_mean), sd = (simulated = std(rates), exact = exact_sd),
     probability_negative = Φ(-exact_mean / exact_sd))
end

# ╔═╡ e406d7d6-a566-44df-8be5-1f8b7a0b9d02
md"""
### Solution 5

With monitoring dates ``t_i = iT/n``, ``i = 1, \dots, n``, the log of the geometric average is normal with

```math
\mathbb{E}[\ln G] = \ln S_0 + \big(r - \tfrac12\sigma^2\big)\frac{T(n + 1)}{2n},
\qquad
\operatorname{Var}(\ln G) = \sigma^2 T\,\frac{(n + 1)(2n + 1)}{6n^2},
```

so the geometric Asian call has a Black–Scholes-type price ``e^{-rT}\big(e^{m + v/2}\Phi(d_1) - K\Phi(d_2)\big)`` with ``d_1 = (m - \ln K + v)/\sqrt v`` and ``d_2 = d_1 - \sqrt v``. The arithmetic and geometric payoffs of each path are almost perfectly correlated, so the control-variate estimator

```math
\hat C_{\text{cv}} = \overline{Y} - \beta\big(\overline{G} - C_G\big),
\qquad \beta = \frac{\operatorname{Cov}(Y, G)}{\operatorname{Var}(G)},
```

removes nearly all the noise: the variance falls by a factor of the order of a thousand, equivalent to a thousand times as many paths. Averaging lowers the volatility, so the Asian is worth less than the European call (about 5.1 against 8.43).
"""

# ╔═╡ ba3f3771-c1a3-40a8-8982-213a222d0a46
let
    S0, K, r, σ, T, n = 100.0, 100.0, 0.01, 0.20, 1.0, 12
    paths = 10^5
    rng = Xoshiro(51)
    dt = T / n
    arithmetic = zeros(paths)
    geometric = zeros(paths)
    for p in 1:paths
        S = S0
        sum_prices = 0.0
        sum_logs = 0.0
        for _ in 1:n
            S *= exp((r - σ^2 / 2) * dt + σ * sqrt(dt) * randn(rng))
            sum_prices += S
            sum_logs += log(S)
        end
        arithmetic[p] = exp(-r * T) * max(sum_prices / n - K, 0)
        geometric[p] = exp(-r * T) * max(exp(sum_logs / n) - K, 0)
    end

    m = log(S0) + (r - σ^2 / 2) * T * (n + 1) / (2n)
    v = σ^2 * T * (n + 1) * (2n + 1) / (6n^2)
    d1 = (m - log(K) + v) / sqrt(v)
    geometric_exact = exp(-r * T) * (exp(m + v / 2) * Φ(d1) - K * Φ(d1 - sqrt(v)))

    β = cov(arithmetic, geometric) / var(geometric)
    controlled = arithmetic .- β .* (geometric .- geometric_exact)
    plain_se = std(arithmetic) / sqrt(paths)
    controlled_se = std(controlled) / sqrt(paths)

    @assert abs(mean(geometric) - geometric_exact) < 4 * std(geometric) / sqrt(paths)
    @assert abs(mean(controlled) - mean(arithmetic)) < 4 * plain_se
    @assert (plain_se / controlled_se)^2 > 100
    (
        plain = (price = mean(arithmetic), standard_error = plain_se),
        control_variate = (price = mean(controlled), standard_error = controlled_se),
        variance_reduction = (plain_se / controlled_se)^2,
        geometric_exact = geometric_exact,
        correlation = cor(arithmetic, geometric),
    )
end

# ╔═╡ 68100559-8f8b-46ed-a957-86213c05554c
md"""
### Solution 6

`monte_carlo_call` is generic: with `S0` or `σ` a ForwardDiff dual number, every ``S_T``, every payoff and the average carry a derivative (`max` passes the derivative of whichever branch is active). The result is the **pathwise derivative**, the exact derivative of the simulated estimator, which estimates the true Greek with its own Monte Carlo error. Both land close to the Black–Scholes values ``\Phi(0.15) = 0.5596`` and ``100\,\varphi(0.15) = 39.45``.

The normals must be fixed because the derivative compares the price at ``S_0`` with the price at an infinitesimally different ``S_0``; drawing new random numbers in between would make the "price" a different random variable at each point, and its derivative meaningless. Finite-difference ("bump and revalue") Greeks have the same requirement, and a step-size dilemma on top (notebook 03, section 5.1). The pathwise method works here because the payoff is continuous in ``S_0``; for a digital option, whose payoff jumps, it would return 0 and other methods (likelihood ratios) are needed.
"""

# ╔═╡ 82004f57-3a2a-41b1-b09d-28b6fc37d75c
let
    delta = ForwardDiff.derivative(S -> monte_carlo_call(S, 100.0, 1.0, 0.01, 0.20, pricing_normals).price, 100.0)
    vega = ForwardDiff.derivative(σ -> monte_carlo_call(100.0, 100.0, 1.0, 0.01, σ, pricing_normals).price, 0.20)
    d1 = (0.01 + 0.20^2 / 2) / 0.20
    exact_delta = Φ(d1)
    exact_vega = 100 * pdf(Normal(), d1)
    @assert abs(delta - exact_delta) < 0.005
    @assert abs(vega - exact_vega) < 0.5
    (delta = (pathwise = delta, black_scholes = exact_delta), vega = (pathwise = vega, black_scholes = exact_vega))
end

# ╔═╡ a09ef1d8-2899-499c-8856-fbeb346825e1
md"""
## 8. Conclusion

### Recap

- Brownian motion on a grid is a cumulative sum of ``\sqrt{\Delta t}``-scaled normals, one path per column. Covariances ``\min(s, t)``, a nearly deterministic quadratic variation, and the reflection principle all check out numerically.
- Watching a path only at grid points misses crossings: the hit probability of the maximum is biased low by an amount that shrinks like ``\sqrt{\Delta t}``, and the shifted-barrier formula predicts it.
- Euler–Maruyama converges with strong order ``\tfrac12`` and weak order 1 for GBM; exact sampling, available for GBM, has no time-step error at all.
- StochasticDiffEq.jl solves the same SDEs with fixed or adaptive steps and runs reproducible threaded ensembles; its GBM ensemble reproduces the lognormal mean, median and loss probability of LearningMathFinance 10/03, and its Vasicek ensemble the Ornstein–Uhlenbeck moments.
- Monte Carlo prices the Black–Scholes call (8.43) within its standard error; a geometric-average control variate cuts the variance of an Asian price by a factor of about a thousand; and ForwardDiff through the simulation returns delta and vega.

### Next

Prices and paths describe one asset at a time; a portfolio combines many. Notebook 06, *Portfolio Optimisation with JuMP*, turns the mean–variance problems of LearningMathFinance modules 04–05 into optimization models: the minimum-variance and tangency portfolios as quadratic programs checked against their closed forms, then the constraints the closed forms cannot handle (no short sales, position limits), and CVaR minimization as a linear program over simulated scenarios like the ones generated here.
"""

# ╔═╡ Cell order:
# ╟─84cc4435-8d37-4ca3-8ffb-94a00ece9098
# ╟─edc90120-d41c-470c-a54e-a6e2d47ccf6a
# ╟─41100fe3-5d88-4d8c-a5ca-06e521d819bb
# ╟─1496c040-0f87-4bb1-9746-1a035fa7ac10
# ╟─ad2fc59e-4455-4b07-b5b4-37cd20923b5a
# ╟─7cf6a1b7-db61-4228-a98e-5b27f02e00ad
# ╟─342b7d68-2cb2-4cc7-8727-2d93a7622cdb
# ╟─939194a6-97ae-4404-ad5f-e8d1ffa5e18c
# ╟─b361498b-271c-4f51-a79f-71b79d92d97b
# ╟─489276e5-05ac-4691-8808-668bf707d26b
# ╟─94e22ba0-ed78-448f-809c-2f121934af9b
# ╟─83b1e157-9a72-45be-8d95-c1917cf25b72
# ╠═76de8000-154f-4c0c-95e0-6b96641b96a5
# ╠═02034eb2-da26-470c-87ac-25322fbe1cfa
# ╠═3e8943a6-085d-4f7e-b47c-a552a7841538
# ╟─05821b3b-3ea6-4157-899f-f1e25d4e2c1f
# ╠═b2095ec3-dfbd-4bd4-b5a5-06ac2ca1318c
# ╠═4c82133d-87b6-4d7e-be9f-ddb9ea28c506
# ╟─e830f3f5-8b43-46ec-9ee3-6bd5edf6321d
# ╟─fed1fc22-d1ce-4ea0-b489-9ce8f70d8b14
# ╠═78123294-5fdd-4bb5-80bf-fe81115fa177
# ╠═226c073d-284a-4673-b90c-4af6eab4d22c
# ╟─a7c24a17-9811-4fcd-8454-efbff98b720d
# ╠═aa0c6cef-c251-4603-a363-0d656fbcd2ff
# ╠═61489c39-ea24-4cca-8ebb-9299b9b85801
# ╠═9d45c911-ad51-4828-9a32-e83100de3469
# ╟─92f349f7-aebc-4d8e-a3dd-ca3cb873d86c
# ╠═1b177d82-3f89-41cc-9493-d1ec16d7e4c7
# ╠═734c1780-8ff0-4b04-8eb2-6c3de47781dc
# ╠═e880693e-9f09-4414-b0d3-efb6c6394103
# ╠═06e11cea-9d1d-4b80-bd38-bff2faed7b88
# ╟─af4e2d59-eaee-4f38-8d75-6f8bada0cfc1
# ╠═612ffd29-ad09-45e3-a63d-f5e8ed4616ac
# ╠═8c1e414e-18c5-44b4-9dfa-9d2b68a191f3
# ╟─878f6dcc-de17-4355-89d9-06881210e043
# ╠═d3125a56-b91a-43a6-b859-b4c1396325e1
# ╠═fae94480-eb90-44bf-933a-5aef28b6d98e
# ╠═0b95285f-3687-4eab-b1ba-0aa7fae4ddf5
# ╠═507b6ee3-cabf-4657-a810-c3a511f268e1
# ╟─0b3590ad-70a7-4f0c-a438-ff47b048fd0e
# ╟─71e050ee-8181-4300-8677-15718673cb2a
# ╠═5d8aacd9-05f6-45ad-b91b-0bbaee4eb99b
# ╠═6561cfaf-af67-4ce9-9ced-05ed76ac7283
# ╟─b50d43b3-9ccd-40ae-a83c-e371838c35f9
# ╠═7d374466-fc6a-47e5-a7ff-6375dd4aa78d
# ╟─158c5ae4-c106-40a7-912a-3dae3f2de2ce
# ╠═492b8e3a-7fab-432e-ae4e-1cb8415bea39
# ╟─48a71c9f-03d3-47f2-9ef2-5c6c77879d99
# ╠═36b7f8af-e568-46a7-9f6a-b6be4776dcee
# ╟─f8fe1a0b-d0ab-429c-9bbd-9e0a8af760e5
# ╟─9b10ae84-4610-4c22-85e4-e9289a1d14ba
# ╟─b70cc24c-ffe7-4221-b27c-91727a7b8a52
# ╠═7c3737fb-8b15-4ecb-b974-6a542f5f7009
# ╟─3f1fb46b-7c7e-4b0a-bd31-9df7c392243a
# ╠═7f2e25aa-5418-40f6-9eac-26e79ccb8ae6
# ╟─e97ef854-d833-4106-a4b4-cc4d98607958
# ╠═52c10b11-01a8-47ce-ade2-404c47c10300
# ╟─43d1da0d-38b6-4eda-98cd-6686b06c9dda
# ╠═6b3407a2-aa9c-414c-b2cf-bd09eafce1ef
# ╟─e406d7d6-a566-44df-8be5-1f8b7a0b9d02
# ╠═ba3f3771-c1a3-40a8-8982-213a222d0a46
# ╟─68100559-8f8b-46ed-a957-86213c05554c
# ╠═82004f57-3a2a-41b1-b09d-28b6fc37d75c
# ╟─a09ef1d8-2899-499c-8856-fbeb346825e1
