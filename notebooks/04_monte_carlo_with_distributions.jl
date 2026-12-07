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

# ╔═╡ 040bdcd3-be12-400d-b14a-d11323d8135b
md"""
# Monte Carlo with Distributions.jl

LearningProbability defined distributions by their mass and density functions, sampled from them, and watched sample means settle (the law of large numbers) and become normal (the central limit theorem). This notebook does the same in Julia, where a distribution is a **value of a type**: `Normal(0, 1)` is a `Normal{Float64}`, and `pdf`, `cdf`, `quantile`, `mean` and `rand` are generic functions that dispatch on it, so code written for one distribution works for all of them. On that foundation it builds a **Monte Carlo estimator** with an honest standard error, in the allocation-free loop style of notebook 02. It then makes the estimator run on all processor cores while giving the same answer on any number of threads, and ends with three ways to get more accuracy from the same number of samples: antithetic variates, importance sampling, and simply knowing how many samples a rare event needs.

It is the Julia companion of LearningProbability's `01_probability_distribution` and `04_sampling_and_point_estimation` notebooks and notebook 4 of 7 in the **Learning Julia** series.
"""

# ╔═╡ da7cfe37-de49-40b2-8818-50b1ab3b8607
md"""
## 1. Introduction

### Why this matters

- Most quantities in finance and machine learning are expectations: an option price, a value-at-risk, an expected loss, the gradient of a loss averaged over data. When no closed form exists, Monte Carlo estimates them by averaging over random samples, with an error that shrinks like ``1/\sqrt{n}`` *whatever the dimension*.
- An estimate without its standard error is a guess. The central limit theorem turns every Monte Carlo average into an estimate with a confidence interval, and tells you how many samples you need before you run them.
- Distributions.jl is a good example of multiple dispatch at scale. Over a hundred distribution types share one interface, so a function such as `monte_carlo(g, d, n)` is written once and works for a normal, a Student-t, a binomial or a mixture.

### What you will be able to do

- Create distributions as values, query their properties, and sample from them with an explicit random number generator.
- Write a Monte Carlo estimator that reports its standard error, and decide in advance how many samples an accuracy target needs.
- Verify the law of large numbers and the central limit theorem numerically, and see where the normal approximation is poor.
- Parallelize a simulation with threads so that the result does not depend on the number of threads.
- Reduce variance with antithetic variates and importance sampling.

### Prerequisites

- [Notebook 01](./01_arrays_types_and_dispatch.jl) (types and dispatch) and [notebook 02](./02_performance_loops_vs_vectorization.jl) (allocation-free loops, BenchmarkTools, and its Exercise 5, a first Monte Carlo estimate of ``\pi``).
- LearningProbability: [the binomial distribution](../../LearningProbability/coursera/01_probability_distribution/03_binomial_distribution.ipynb), [the probability density function](../../LearningProbability/coursera/01_probability_distribution/07_probability_density_function.ipynb), [the cumulative distribution function](../../LearningProbability/coursera/01_probability_distribution/08_cumulative_distribution_function.ipynb), [the normal distribution](../../LearningProbability/coursera/01_probability_distribution/10_normal_distribution.ipynb), [sampling from a distribution](../../LearningProbability/coursera/01_probability_distribution/12_sampling_from_a_distribution.ipynb), [the law of large numbers](../../LearningProbability/coursera/04_sampling_and_point_estimation/05_law_of_large_numbers.ipynb), [the central limit theorem](../../LearningProbability/coursera/04_sampling_and_point_estimation/07_central_limit_theorem_continuous.ipynb).
- LearningMathFinance, for Exercise 4: [value at risk](../../LearningMathFinance/modules/05_risk_measures/01_value_at_risk.ipynb) and [expected shortfall](../../LearningMathFinance/modules/05_risk_measures/02_expected_shortfall.ipynb).
"""

# ╔═╡ a738b138-79cf-474e-9440-c6badcab530f
md"""
## 2. Theory
"""

# ╔═╡ 4857e868-6e84-49ce-8133-ccc5efebcb52
md"""
### 2.1 Distributions as types

In scipy, `scipy.stats.norm(loc=0, scale=1)` is an object whose *methods* (`.pdf`, `.cdf`, `.rvs`) do the work. In Distributions.jl, `Normal(0, 1)` is a plain immutable value of type `Normal{Float64}`, and the work is done by *generic functions* with one method per distribution type:

- `pdf(d, x)`, `logpdf(d, x)`, `cdf(d, x)`, `ccdf(d, x)` (the complementary ``1 - F``, accurate in the far tail), `quantile(d, p)`;
- `mean(d)`, `var(d)`, `std(d)`, `skewness(d)`, `kurtosis(d)` (excess kurtosis), `entropy(d)`;
- `rand(rng, d)` and `rand(rng, d, n)`;
- `fit(Normal, data)`, the maximum-likelihood fit.

The types form a hierarchy, `Normal{Float64} <: Distribution{Univariate, Continuous}`, with `Binomial` under `Distribution{Univariate, Discrete}`, so a function can require "any continuous univariate distribution" and dispatch does the rest. Distributions can also be built from others: `truncated(Normal(), 0, Inf)`, `MixtureModel([Normal(-1, 1), Normal(1, 1)])`, or `2 * Normal() + 1` (an affine transformation, which is again a `Normal`).

One trap for scipy users: parameters follow the textbook *of the package*, not scipy. `Exponential(θ)` takes the **scale** ``\theta = 1/\lambda`` (the mean), as scipy's `expon(scale=θ)` does, not the rate ``\lambda``. When in doubt, check `mean(d)`.
"""

# ╔═╡ ff59bb5a-2617-456a-9606-44e3225b2dcc
md"""
### 2.2 The Monte Carlo estimator

To estimate ``\theta = \mathbb{E}[g(X)]``, draw ``X_1, \dots, X_n`` independently from the distribution of ``X`` and average:

```math
\hat\theta_n = \frac{1}{n}\sum_{i=1}^{n} g(X_i),
\qquad
\mathbb{E}[\hat\theta_n] = \theta,
\qquad
\operatorname{Var}(\hat\theta_n) = \frac{\sigma_g^2}{n},
\quad \sigma_g^2 = \operatorname{Var}(g(X)).
```

The **standard error** replaces the unknown ``\sigma_g`` by the sample standard deviation ``s_g``:

```math
\operatorname{SE} = \frac{s_g}{\sqrt n},
\qquad
\text{95\% confidence interval: } \hat\theta_n \pm 1.96\,\operatorname{SE}.
```

Probabilities are expectations of indicators: ``P(X \in A) = \mathbb{E}[\mathbf{1}\{X \in A\}]``, with ``\sigma_g^2 = p(1-p)``. Two consequences:

- **Accuracy costs quadratically.** One more correct digit (a tenfold smaller SE) needs a hundredfold more samples.
- **Rare events are expensive.** The *relative* standard error of an estimated probability ``p`` is ``\sqrt{(1-p)/(np)}``, so small ``p`` needs ``n \gg 1/p`` (worked example 1).

The rate ``1/\sqrt n`` does not depend on the dimension of ``X``, which is why Monte Carlo beats grid-based numerical integration in more than a few dimensions.
"""

# ╔═╡ 241f2f19-9b62-497d-b844-ef8eabda21ec
md"""
### 2.3 Why it works: the law of large numbers and the central limit theorem

- **Law of large numbers**: ``\hat\theta_n \to \theta`` as ``n \to \infty`` (with probability 1), provided ``\mathbb{E}|g(X)| < \infty``. It says the estimator converges, not how fast.
- **Central limit theorem**: if ``\sigma_g^2 < \infty``,

```math
\frac{\hat\theta_n - \theta}{\sigma_g / \sqrt n} \;\xrightarrow{\ d\ }\; \mathcal{N}(0, 1),
```

which is what makes the confidence interval of section 2.2 valid for large ``n``. The approximation is poorer when ``g(X)`` is skewed: the skewness of a mean of ``n`` independent copies is the original skewness divided by ``\sqrt n``, so a skewed distribution needs a larger ``n`` before its sample means look normal (worked example 2, section 5.2).
"""

# ╔═╡ 41145185-1b39-4b74-b6d8-fb194f011c6c
md"""
### 2.4 Random number generators in Julia

- A generator is a value: `rng = Xoshiro(42)` creates a seeded Xoshiro256++ generator (Julia's default algorithm). Passing `rng` explicitly to every `rand` call makes a computation reproducible and keeps it independent of whatever else draws random numbers.
- Without an `rng` argument, `rand` uses the **task-local default generator**: each task (and therefore each thread) has its own stream, so default random numbers are thread-safe, but not reproducible across runs unless seeded.
- The exact stream of a seed may change between Julia versions. For streams that must never change (archived results, tests), the StableRNGs.jl package provides one. This notebook therefore checks results against exact values and standard errors, never against stored random draws.
"""

# ╔═╡ 5217a915-a86a-4845-a725-4951e9a922eb
md"""
### 2.5 Parallel Monte Carlo that does not depend on the thread count

Monte Carlo samples are independent, so the work splits naturally: cut the ``n`` draws into ``K`` chunks, give each chunk its own generator, run the chunks as parallel tasks, and add up the partial sums. Two design choices make the result **reproducible**:

1. **Fix the chunks, not the threads.** ``K`` and the chunk lengths depend only on ``n``, never on `Threads.nthreads()`. The scheduler decides which thread runs which chunk, but every chunk does exactly the same work wherever it runs.
2. **Seed per chunk.** Chunk ``c`` uses `Xoshiro(seed + c)`, so its draws do not depend on timing or on which thread runs it. Combining the partial sums in chunk order then gives a bit-for-bit identical result on 1 thread or 16.

`Threads.@spawn expression` starts a task that may run on any thread and returns a handle; `fetch(task)` waits for its result. With ``K`` well above the number of threads, the load balances itself. The ideal speed-up is the number of cores; Pluto starts each notebook with about as many threads as the machine has cores (check `Threads.nthreads()`).
"""

# ╔═╡ 07336d56-9c23-4ec1-8ad6-a7fae4ec3c5b
md"""
### 2.6 Translation table

| numpy / scipy | Julia | Note |
|---|---|---|
| `rng = np.random.default_rng(42)` | `rng = Xoshiro(42)` | pass `rng` to every call |
| `rng.normal(0, 1, n)` | `rand(rng, Normal(0, 1), n)` | or `randn(rng, n)` |
| `stats.norm(0, 1)` | `Normal(0, 1)` | a value, not an object with methods |
| `stats.norm.pdf(x)`, `.cdf(x)`, `.ppf(p)` | `pdf(d, x)`, `cdf(d, x)`, `quantile(d, p)` | broadcast with `pdf.(d, xs)` |
| `stats.norm.sf(x)` | `ccdf(d, x)` | accurate in the tail |
| `stats.expon(scale=θ)` | `Exponential(θ)` | scale, not rate |
| `stats.binom(n, p).pmf(k)` | `pdf(Binomial(n, p), k)` | `pdf` for discrete distributions too |
| `stats.t(df)` | `TDist(df)` | |
| `stats.norm.fit(data)` | `fit(Normal, data)` | maximum likelihood |
| `np.mean`, `np.std(ddof=1)`, `np.quantile` | `mean`, `std`, `quantile` | Statistics; `std` divides by ``n-1`` |
| `multiprocessing`, `joblib` | `Threads.@spawn`, `fetch` | shared memory, no pickling |
"""

# ╔═╡ d89d6daa-b494-4fca-a11c-904bc777cb7f
md"""
## 3. Worked Examples

**Example 1: how many samples for a tail probability?** For ``Z \sim \mathcal{N}(0, 1)``, ``p = P(Z > 2) = 1 - \Phi(2) = 0.02275``. With ``n = 10^4`` samples the standard error is

```math
\operatorname{SE} = \sqrt{\frac{p(1-p)}{n}} = \sqrt{\frac{0.02275 \times 0.97725}{10^4}} = 0.00149,
```

a relative error of ``0.00149 / 0.02275 \approx 6.6\%``. To reach a relative standard error of 1%:

```math
\sqrt{\frac{1-p}{np}} = 0.01
\quad\Longrightarrow\quad
n = \frac{1-p}{p \cdot 0.01^2} = \frac{0.97725}{0.02275 \times 10^{-4}} \approx 4.3 \times 10^5 .
```

**Example 2: a central limit theorem approximation, and its error.** Let ``\bar X`` be the mean of ``n = 30`` independent ``\operatorname{Exponential}(1)`` variables (mean 1, standard deviation 1, skewness 2). By the CLT, ``\bar X \approx \mathcal{N}(1, 1/30)``, with standard deviation ``1/\sqrt{30} = 0.1826``, so

```math
P(\bar X > 1.3) \approx 1 - \Phi\!\left(\frac{0.3}{0.1826}\right) = 1 - \Phi(1.643) = 0.0502 .
```

The exact answer is available too, because a sum of 30 exponentials is ``\operatorname{Gamma}(30, 1)``: ``P(\bar X > 1.3) = P(\text{Gamma}(30, 1) > 39) = 0.0591``. The normal approximation is 15% too low in the right tail, because the skewness of ``\bar X`` is still ``2/\sqrt{30} = 0.37``. Section 4.6 confirms both numbers by simulation.

**Example 3: a binomial probability.** For ``X \sim \operatorname{Binomial}(10, \tfrac12)``,

```math
P(X \le 3) = \frac{1}{2^{10}}\left[\binom{10}{0} + \binom{10}{1} + \binom{10}{2} + \binom{10}{3}\right] = \frac{1 + 10 + 45 + 120}{1024} = \frac{176}{1024} = 0.171875 .
```
"""

# ╔═╡ d8cdad3f-660c-4606-94a9-cee3488f9a5f
md"""
## 4. Julia Examples
"""

# ╔═╡ aaa43d85-8a9f-43e0-8b99-2722e644b5fe
md"""
### 4.1 Packages

Distributions.jl for the distributions; Statistics (part of Julia) for `mean`, `std` and `quantile` of data.
"""

# ╔═╡ 91f6c757-355e-4caa-815e-d9faff5d87ff
using Distributions, Random, Statistics, BenchmarkTools, Plots, PlutoUI

# ╔═╡ 185db4c5-9a32-471c-8c47-5690012b5715
TableOfContents()

# ╔═╡ 585c375e-22c1-4c6c-b3ec-a1b454401876
md"""
### 4.2 Distributions as values

A distribution is an ordinary immutable value with a concrete type. Its supertype records whether it is univariate and continuous or discrete.
"""

# ╔═╡ 3d3ac38d-ea84-4af7-8901-1474f0dd502b
let
    standard_normal = Normal(0, 1)
    (
        type = typeof(standard_normal),
        supertype = supertype(typeof(standard_normal)),
        binomial_supertype = supertype(typeof(Binomial(10, 0.5))),
        is_continuous = standard_normal isa ContinuousUnivariateDistribution,
    )
end

# ╔═╡ afa93392-c5f1-4a5e-acf7-6052122cb626
md"""
One generic loop queries six different distributions through the same functions. Look at the 99% quantile column: the Student-t with 4 degrees of freedom has variance 2, and its 99% quantile (3.75) is well above that of a normal with the same variance (3.29), the fat tail of Exercise 4. `Exponential(2.0)` has mean 2: the parameter is the scale.
"""

# ╔═╡ 458da835-a944-4dd6-aae7-b9465b1a5d0b
let
    distributions = [Normal(0, 1), Normal(0, sqrt(2)), TDist(4), Exponential(2.0), Uniform(0, 1), Binomial(10, 0.5)]
    [
        (
            distribution = string(d),
            mean = mean(d),
            variance = var(d),
            skewness = skewness(d),
            quantile_99 = quantile(d, 0.99),
        )
        for d in distributions
    ]
end

# ╔═╡ 12079559-9664-4111-9bf9-24a6c9150b27
md"""
Worked example 3, three ways: the binomial `cdf`, the sum of the mass function, and exact rational arithmetic with `binomial` coefficients. The `cdf` is computed through an incomplete beta function in floating point, so it matches 176/1024 to rounding, not bit for bit.
"""

# ╔═╡ 6400091f-aa7e-4ccb-b1a8-d45a215f0f48
let
    d = Binomial(10, 0.5)
    exact = sum(binomial(10, k) for k in 0:3) // 2^10
    @assert exact == 176 // 1024
    @assert cdf(d, 3) ≈ 176 / 1024
    @assert sum(pdf(d, k) for k in 0:3) ≈ 176 / 1024
    (exact = exact, from_cdf = cdf(d, 3), from_pmf_sum = sum(pdf(d, k) for k in 0:3))
end

# ╔═╡ 13f7b2d5-0ec8-4f2b-a847-f16746e69e4a
md"""
### 4.3 Sampling

`rand(rng, d, n)` draws ``n`` samples. The sample mean and variance of ``10^5`` draws from `Exponential(2.0)` land within a few standard errors of the exact values 2 and 4. The standard error of the sample mean is ``\sigma/\sqrt n = 2/\sqrt{10^5} \approx 0.0063``.

The second half reproduces LearningProbability's *sampling from a distribution*: the **inverse transform method**. If ``U \sim \operatorname{Uniform}(0, 1)`` then ``F^{-1}(U)`` has distribution ``F``, so `quantile.(d, rand(rng, n))` samples any distribution whose quantile function is known. Both sets of samples have matching quantiles.
"""

# ╔═╡ fb85617e-5e8d-4e65-8c9e-af1be0a6e29f
let
    rng = Xoshiro(42)
    d = Exponential(2.0)
    n = 10^5
    direct = rand(rng, d, n)
    by_inverse_transform = quantile.(d, rand(rng, n))

    standard_error = std(d) / sqrt(n)
    @assert abs(mean(direct) - mean(d)) < 4 * standard_error
    @assert abs(mean(by_inverse_transform) - mean(d)) < 4 * standard_error

    probabilities = [0.1, 0.5, 0.9, 0.99]
    (
        sample_mean = mean(direct),
        sample_variance = var(direct),
        exact_quantiles = quantile.(d, probabilities),
        direct_quantiles = quantile(direct, probabilities),
        inverse_transform_quantiles = quantile(by_inverse_transform, probabilities),
    )
end

# ╔═╡ dab40402-79c7-4878-ad42-46f0b2ded494
md"""
### 4.4 A Monte Carlo estimator with a standard error

`chunk_sums` draws ``n`` values, applies ``g`` and accumulates the sum and the sum of squares, in one allocation-free loop (notebook 02). `summarize` turns the two sums into the estimate and its standard error (section 2.2). `monte_carlo` combines them. It is generic: `g` is any function, `d` any distribution. (The sum-of-squares formula for the variance can lose precision when the mean is huge compared with the spread; for the bounded and moderate quantities here it is accurate, and it combines trivially across chunks, which section 4.7 needs.)
"""

# ╔═╡ 03288486-553c-4d6b-9156-9b47fa705246
function chunk_sums(g, d, n, rng)
    total = 0.0
    total_squares = 0.0
    for _ in 1:n
        y = g(rand(rng, d))
        total += y
        total_squares += y^2
    end
    return (total, total_squares)
end

# ╔═╡ 54d3f14f-3ed3-46b6-ba6f-0b87463fbabb
function summarize(total, total_squares, n)
    estimate = total / n
    variance = (total_squares - n * estimate^2) / (n - 1)
    return (estimate = estimate, standard_error = sqrt(variance / n))
end

# ╔═╡ ef4ed919-cbdc-4950-8596-82ce65fb14a8
monte_carlo(g, d, n; rng) = summarize(chunk_sums(g, d, n, rng)..., n)

# ╔═╡ 040e9716-4d69-47f0-b007-bda59cbf0ab2
md"""
Worked example 1: ``P(Z > 2)`` with ``10^4`` samples. The estimated standard error agrees with the theoretical 0.00149, and the estimate lies within a few standard errors of the exact ``0.02275`` (computed with `ccdf`, which stays accurate in the tail). `@ballocated` confirms that the estimator allocates nothing.
"""

# ╔═╡ f1510a42-4304-43ec-9900-bd53b6315c88
let
    exact = ccdf(Normal(), 2)
    result = monte_carlo(z -> z > 2, Normal(), 10^4; rng=Xoshiro(1))
    theoretical_se = sqrt(exact * (1 - exact) / 10^4)

    @assert abs(result.estimate - exact) < 4 * theoretical_se
    @assert isapprox(result.standard_error, theoretical_se; rtol=0.2)
    @assert (@ballocated monte_carlo(z -> z > 2, Normal(), 10^4; rng=rng) setup=(rng = Xoshiro(1))) == 0

    samples_for_1_percent = (1 - exact) / (exact * 0.01^2)
    (
        exact = exact,
        estimate = result.estimate,
        standard_error = result.standard_error,
        theoretical_standard_error = theoretical_se,
        relative_standard_error = result.standard_error / result.estimate,
        samples_needed_for_1_percent = round(Int, samples_for_1_percent),
    )
end

# ╔═╡ 30b036b9-2f7a-4306-ae12-ed57b47e6ae7
md"""
Running the estimator with the number of samples worked example 1 asked for, ``4.3 \times 10^5``, brings the relative standard error down to about 1%.
"""

# ╔═╡ 02f485a9-8a64-4e5e-bf9b-f29f8f10a852
let
    result = monte_carlo(z -> z > 2, Normal(), 430_000; rng=Xoshiro(2))
    relative = result.standard_error / result.estimate
    @assert isapprox(relative, 0.01; rtol=0.1)
    @assert abs(result.estimate - ccdf(Normal(), 2)) < 4 * result.standard_error
    (estimate = result.estimate, relative_standard_error = relative)
end

# ╔═╡ 9437b1b6-2e04-4fa6-93f5-25a51dce0840
md"""
### 4.5 The law of large numbers

The running mean ``\bar X_k = \frac1k \sum_{i \le k} X_i`` of ``10^4`` draws from `Exponential(1.0)`, for five independent seeds, computed with `cumsum`. Every path converges to 1; section 5.1 plots them against the ``\pm 1.96/\sqrt k`` band the CLT predicts.
"""

# ╔═╡ b4e2c41e-6346-4722-8ab1-236147230199
running_means = let
    n = 10^4
    paths = Vector{Vector{Float64}}()
    for seed in 1:5
        draws = rand(Xoshiro(seed), Exponential(1.0), n)
        push!(paths, cumsum(draws) ./ (1:n))
    end
    paths
end;

# ╔═╡ cc9ada52-326f-45fd-801a-1136bef73862
let
    final_means = last.(running_means)
    @assert all(abs.(final_means .- 1) .< 4 / sqrt(10^4))
    (final_means = final_means, standard_error_at_n = 1 / sqrt(10^4))
end

# ╔═╡ 862a624c-a861-4c09-8fbf-226b703b2bcf
md"""
### 4.6 The central limit theorem

Worked example 2 by simulation: ``10^5`` sample means, each of ``30`` draws from `Exponential(1.0)`. The simulated tail probability ``P(\bar X > 1.3)`` lands close to the exact Gamma value 0.0591, several standard errors above the CLT approximation 0.0502. The sample skewness of the means is close to the predicted ``2/\sqrt{30} = 0.37``.
"""

# ╔═╡ 28d1c891-ada5-48a3-9155-8f4eda79f1d4
let
    rng = Xoshiro(3)
    replications = 10^5
    sample_means = [mean(rand(rng, Exponential(1.0), 30)) for _ in 1:replications]

    simulated = mean(sample_means .> 1.3)
    simulated_se = sqrt(simulated * (1 - simulated) / replications)
    exact = ccdf(Gamma(30, 1), 39)
    clt = ccdf(Normal(1, 1 / sqrt(30)), 1.3)

    @assert abs(simulated - exact) < 4 * simulated_se
    @assert (simulated - clt) > 4 * simulated_se
    @assert isapprox(skewness(sample_means), 2 / sqrt(30); atol=0.05)
    (
        simulated = simulated,
        standard_error = simulated_se,
        exact_gamma = exact,
        clt_approximation = clt,
        sample_skewness = skewness(sample_means),
        predicted_skewness = 2 / sqrt(30),
    )
end

# ╔═╡ 4befa8a0-0324-4d9e-89cd-7d99c979e47a
md"""
### 4.7 Threads: the same answer, faster

`monte_carlo_chunked` implements section 2.5: ``K = 64`` chunks whose lengths depend only on ``n``, chunk ``c`` seeded with `Xoshiro(seed + c)`, run either one after another or as parallel tasks, and combined in chunk order.
"""

# ╔═╡ a48446fc-3444-494b-ab29-3144277fe290
function monte_carlo_chunked(g, d, n; seed, chunks=64, threaded=true)
    lengths = [n ÷ chunks + (c <= n % chunks ? 1 : 0) for c in 1:chunks]
    if threaded
        tasks = [Threads.@spawn chunk_sums(g, d, lengths[c], Xoshiro(seed + c)) for c in 1:chunks]
        parts = fetch.(tasks)
    else
        parts = [chunk_sums(g, d, lengths[c], Xoshiro(seed + c)) for c in 1:chunks]
    end
    total = sum(first, parts)
    total_squares = sum(last, parts)
    return summarize(total, total_squares, n)
end

# ╔═╡ 10eb69da-30da-4cf1-8c4b-8a09d36de950
md"""
The threaded and the sequential runs return **identical** results, compared with `===`, bit for bit: the threads changed when each chunk ran, not what it computed. The speed-up approaches the number of threads; on machines with a mix of performance and efficiency cores it is lower than the thread count.
"""

# ╔═╡ d285d406-2dc2-4a11-bc33-ed290e33793c
let
    n = 5 * 10^7
    g = z -> z > 2
    sequential = monte_carlo_chunked(g, Normal(), n; seed=100, threaded=false)
    threaded = monte_carlo_chunked(g, Normal(), n; seed=100, threaded=true)
    @assert threaded === sequential
    @assert abs(threaded.estimate - ccdf(Normal(), 2)) < 4 * threaded.standard_error

    t_sequential = @belapsed monte_carlo_chunked($g, Normal(), $n; seed=100, threaded=false) seconds=2
    t_threaded = @belapsed monte_carlo_chunked($g, Normal(), $n; seed=100, threaded=true) seconds=2
    (
        threads = Threads.nthreads(),
        estimate = threaded.estimate,
        relative_standard_error = threaded.standard_error / threaded.estimate,
        speedup = t_sequential / t_threaded,
    )
end

# ╔═╡ 7856cd27-ed59-4a18-9b0e-685c03e1704a
md"""
## 5. Visualizations
"""

# ╔═╡ 036e57ce-dd32-473b-9a99-f0ecc668540a
md"""
### 5.1 The law of large numbers, with the CLT's funnel

Five running means of `Exponential(1.0)` draws, on a logarithmic sample-size axis. The dashed curves are ``1 \pm 1.96/\sqrt k``: the CLT says each path should be inside this funnel about 95% of the time at any given ``k``. The early part of each path wanders widely; by ``10^4`` samples the paths are within a few hundredths of 1, consistent with the standard error ``1/\sqrt{10^4} = 0.01``.
"""

# ╔═╡ 03f83e0c-8b09-4b93-b7c3-c77d2f072012
let
    k = 1:length(running_means[1])
    p = plot(title="Running mean of Exponential(1) samples (log x axis)",
        xlabel="number of samples k", ylabel="running mean", xscale=:log10,
        ylims=(0, 2.5), size=(800, 500), legend=:topright)
    for (seed, path) in enumerate(running_means)
        plot!(p, k, path; label="seed $(seed)", linewidth=1)
    end
    plot!(p, k, 1 .+ 1.96 ./ sqrt.(k); color=:black, linestyle=:dash, label="1 ± 1.96/√k")
    plot!(p, k, 1 .- 1.96 ./ sqrt.(k); color=:black, linestyle=:dash, label="")
    hline!(p, [1.0]; color=:gray, label="true mean")
end

# ╔═╡ 67cb4fd7-10d3-4336-9cd0-b5196a2a244a
md"""
### 5.2 The central limit theorem, interactively

Histograms of ``(\bar X - 1)\sqrt{n}``, the standardized mean of ``n`` exponential draws, from ``4 \times 10^4`` replications, against the standard normal density. Choose ``n``: at ``n = 1`` the histogram is the exponential itself, shifted (skewness 2); as ``n`` grows the skewness ``2/\sqrt n`` fades and the histogram approaches the bell curve, more slowly in the right tail than in the centre.
"""

# ╔═╡ 5bd8ebd9-b90d-4f1d-bee4-0d745b7e0d31
@bind clt_n Select([1, 2, 5, 10, 30, 100]; default=5)

# ╔═╡ d703f1de-75b9-40e1-9a79-c8777eb57c7f
let
    rng = Xoshiro(4)
    replications = 4 * 10^4
    standardized = [(mean(rand(rng, Exponential(1.0), clt_n)) - 1) * sqrt(clt_n) for _ in 1:replications]
    grid = range(-4, 6; length=300)

    sample_skewness = round(skewness(standardized); digits=2)
    predicted_skewness = round(2 / sqrt(clt_n); digits=2)
    p = histogram(standardized; normalize=:pdf, bins=range(-4, 6; length=81), alpha=0.5,
        label="standardized means",
        title="Mean of n = $(clt_n) Exponential(1) draws: skewness $(sample_skewness) (predicted 2/√n = $(predicted_skewness))",
        titlefontsize=11, xlabel="(x̄ − 1)·√n", ylabel="density", size=(800, 500), xlims=(-4, 6), right_margin=6Plots.mm)
    plot!(p, grid, pdf.(Normal(), grid); linewidth=2, color=:black, label="N(0, 1)")
    ylims!(p, 0, 1.15 * ylims(p)[2])
end

# ╔═╡ 076dd8e1-70ca-4d4a-85c1-20d22919a312
md"""
## 6. Exercises

### Basic

**Exercise 1.** For ``X \sim \operatorname{Binomial}(20, 0.3)``, compute the mean, the variance, ``P(X = 6)`` and ``P(X \le 4)`` from the formulas, then with Distributions.jl. Estimate ``P(X \le 4)`` by Monte Carlo with ``10^5`` samples and check that the exact value lies within the 95% interval.

**Exercise 2.** Sample an exponential distribution with **rate** ``\lambda = 2`` by the inverse transform ``X = -\log(U)/\lambda``, with ``10^5`` draws. Which `Exponential(…)` in Distributions.jl is this? Check the sample mean and three sample quantiles against it.

### Intermediate

**Exercise 3.** Check that the 95% confidence interval of section 2.2 really covers the truth 95% of the time: repeat 2000 times a Monte Carlo estimate of ``\mathbb{E}[X] = 1`` for ``X \sim \operatorname{Exponential}(1)`` with ``n = 1000``, and count how often ``\hat\theta \pm 1.96\,\operatorname{SE}`` contains 1.

**Exercise 4.** Fat tails and risk. Model a daily loss as Student-t with 4 degrees of freedom (variance 2), and compare with a normal of the same variance. Estimate the 99% value at risk (the 99% quantile of the loss) and the expected shortfall (the mean loss beyond it) by Monte Carlo with ``10^6`` samples, and compare with the exact values. By how much does the normal model understate each?

### Advanced

**Exercise 5.** Antithetic variates. To estimate ``\mathbb{E}[e^Z] = e^{1/2}`` for ``Z \sim \mathcal{N}(0, 1)``, average ``\tfrac12(e^{Z} + e^{-Z})`` over pairs instead of ``e^Z`` over single draws. Derive the variance reduction per function evaluation, and check it by simulation.

**Exercise 6.** Importance sampling. Estimate ``p = P(Z > 4) \approx 3.17 \times 10^{-5}`` with ``10^5`` samples, first by plain Monte Carlo, then by sampling from ``\mathcal{N}(4, 1)`` and weighting each sample by the likelihood ratio ``\varphi(x)/\varphi(x - 4)``. Compare the standard errors.
"""

# ╔═╡ f6532419-1b89-47bc-b12f-f679ac48fa26
md"""
## 7. Solutions
"""

# ╔═╡ fdc58af3-cc76-4b61-8c96-b04749838f7a
md"""
### Solution 1

``\mathbb{E}[X] = np = 6`` and ``\operatorname{Var}(X) = np(1-p) = 4.2``. ``P(X = 6) = \binom{20}{6}\, 0.3^6\, 0.7^{14} = 38760 \times 0.000729 \times 0.0067822 = 0.1916``. ``P(X \le 4) = \sum_{k=0}^{4} \binom{20}{k} 0.3^k 0.7^{20-k} = 0.2375``. The Monte Carlo estimate with ``10^5`` samples has standard error ``\sqrt{0.2375 \times 0.7625 / 10^5} \approx 0.0013``, and its 95% interval contains the exact value (as it will for about 95% of seeds; Exercise 3 checks that rate).
"""

# ╔═╡ 7d22be46-40ff-4010-9ab1-3e8327a9227e
let
    d = Binomial(20, 0.3)
    p6 = binomial(20, 6) * 0.3^6 * 0.7^14
    p_le_4 = sum(binomial(20, k) * 0.3^k * 0.7^(20 - k) for k in 0:4)
    @assert mean(d) ≈ 6 && var(d) ≈ 4.2
    @assert pdf(d, 6) ≈ p6 && cdf(d, 4) ≈ p_le_4

    result = monte_carlo(x -> x <= 4, d, 10^5; rng=Xoshiro(11))
    interval = (result.estimate - 1.96 * result.standard_error, result.estimate + 1.96 * result.standard_error)
    @assert interval[1] <= p_le_4 <= interval[2]
    (P_X_equals_6 = p6, P_X_at_most_4 = p_le_4, estimate = result.estimate, interval_95 = interval)
end

# ╔═╡ 9f6b61db-496f-4604-9fe0-9f2081d0f675
md"""
### Solution 2

If ``U \sim \operatorname{Uniform}(0, 1)``, then ``P(-\log(U)/\lambda > x) = P(U < e^{-\lambda x}) = e^{-\lambda x}``, the survival function of the exponential with rate ``\lambda``. Its mean is ``1/\lambda = 0.5``, so in Distributions.jl it is `Exponential(0.5)`: the parameter is the scale ``1/\lambda``, not the rate. `Exponential(2.0)` would be the distribution with mean 2, four times too large.
"""

# ╔═╡ dae7e9d1-5c0a-431f-b2c7-2447f40006d6
let
    rng = Xoshiro(21)
    rate = 2.0
    samples = -log.(rand(rng, 10^5)) ./ rate
    d = Exponential(1 / rate)
    @assert mean(d) == 0.5
    @assert abs(mean(samples) - 0.5) < 4 * std(d) / sqrt(10^5)
    probabilities = [0.25, 0.5, 0.95]
    @assert all(isapprox.(quantile(samples, probabilities), quantile.(d, probabilities); rtol=0.03))
    (sample_mean = mean(samples), sample_quantiles = quantile(samples, probabilities), exact_quantiles = quantile.(d, probabilities))
end

# ╔═╡ ccc2851a-a0d0-4013-b871-8425fb12e97d
md"""
### Solution 3

Each repetition either covers 1 or not, so the observed coverage of 2000 repetitions has its own standard error, ``\sqrt{0.95 \times 0.05 / 2000} \approx 0.005``. The observed rate lands within about two of these of 0.95. The interval relies on the CLT, and the exponential's skewness makes it very slightly too narrow on one side, but with ``n = 1000`` the effect is too small to see here.
"""

# ╔═╡ 916b2f1c-1f47-41ba-b461-2d9855241062
let
    rng = Xoshiro(31)
    repetitions = 2000
    covered = 0
    for _ in 1:repetitions
        result = monte_carlo(identity, Exponential(1.0), 1000; rng=rng)
        if abs(result.estimate - 1) <= 1.96 * result.standard_error
            covered += 1
        end
    end
    coverage = covered / repetitions
    @assert 0.93 <= coverage <= 0.97
    (coverage = coverage, standard_error_of_coverage = sqrt(0.95 * 0.05 / repetitions))
end

# ╔═╡ 3b97652c-b11d-430d-a9d3-89183b91f6f1
md"""
### Solution 4

The exact 99% VaR of ``t_4`` is `quantile(TDist(4), 0.99)` ``= 3.747``. Its expected shortfall has a closed form for the Student-t,

```math
\operatorname{ES}_\alpha = \frac{\nu + q^2}{\nu - 1}\,\frac{f_\nu(q)}{1 - \alpha},
\qquad q = \operatorname{VaR}_\alpha,
```

which gives ``5.22``. For the normal with the same variance (``\sigma = \sqrt 2``): ``\operatorname{VaR} = \sigma z_{0.99} = 3.29`` and ``\operatorname{ES} = \sigma\,\varphi(z_{0.99}) / 0.01 = 3.77``. The normal model understates the VaR by about 12% and the expected shortfall by about 28%: the same variance hides very different tails, and expected shortfall, which looks into the tail, sees the difference most. The Monte Carlo estimates land close to the exact t values; the ES estimate is the noisier of the two, because it averages only the 1% of samples in the tail.
"""

# ╔═╡ 3f51f10d-994b-4b4e-9ea0-af54aca65b90
let
    rng = Xoshiro(41)
    losses = rand(rng, TDist(4), 10^6)
    var_mc = quantile(losses, 0.99)
    es_mc = mean(losses[losses .>= var_mc])

    ν = 4
    var_t = quantile(TDist(ν), 0.99)
    es_t = (ν + var_t^2) / (ν - 1) * pdf(TDist(ν), var_t) / 0.01
    σ = sqrt(2)
    z = quantile(Normal(), 0.99)
    var_normal = σ * z
    es_normal = σ * pdf(Normal(), z) / 0.01

    @assert isapprox(var_mc, var_t; rtol=0.02)
    @assert isapprox(es_mc, es_t; rtol=0.03)
    (
        VaR = (monte_carlo = var_mc, exact_t = var_t, normal = var_normal, normal_understates_by = 1 - var_normal / var_t),
        ES = (monte_carlo = es_mc, exact_t = es_t, normal = es_normal, normal_understates_by = 1 - es_normal / es_t),
    )
end

# ╔═╡ ab648415-220f-4782-bb16-5f6e4a27daf8
md"""
### Solution 5

Plain Monte Carlo: ``\operatorname{Var}(e^Z) = \mathbb{E}[e^{2Z}] - (\mathbb{E}[e^Z])^2 = e^2 - e = e(e - 1) \approx 4.671`` per evaluation, so two evaluations give variance ``4.671/2 = 2.335``. Antithetic pair: ``\operatorname{Var}\big(\tfrac12(e^Z + e^{-Z})\big) = \tfrac12\big(\operatorname{Var}(e^Z) + \operatorname{Cov}(e^Z, e^{-Z})\big)``, with ``\operatorname{Cov}(e^Z, e^{-Z}) = \mathbb{E}[1] - e^{1/2}e^{1/2} = 1 - e \approx -1.718``. So the pair has variance ``\tfrac12(4.671 - 1.718) = 1.476`` for the same two evaluations: a reduction by a factor of

```math
\frac{2.335}{1.476} \approx 1.58 .
```

The trick works because ``e^z`` is monotone, so ``e^Z`` and ``e^{-Z}`` are negatively correlated and their errors partly cancel. For a function symmetric in ``z`` it would gain nothing (the two halves would be identical).
"""

# ╔═╡ 58938f40-1cfa-449f-ad9f-62028b3f4fdf
let
    evaluations = 10^6
    rng = Xoshiro(51)
    plain = monte_carlo(exp, Normal(), evaluations; rng=rng)
    antithetic = monte_carlo(z -> (exp(z) + exp(-z)) / 2, Normal(), evaluations ÷ 2; rng=rng)

    exact = exp(0.5)
    theory = (exp(1) * (exp(1) - 1) / 2) / ((exp(1) * (exp(1) - 1) + 1 - exp(1)) / 2)
    measured = (plain.standard_error / antithetic.standard_error)^2
    @assert abs(plain.estimate - exact) < 4 * plain.standard_error
    @assert abs(antithetic.estimate - exact) < 4 * antithetic.standard_error
    @assert isapprox(measured, theory; rtol=0.1)
    (exact = exact, plain = plain, antithetic = antithetic, variance_reduction = measured, theory = theory)
end

# ╔═╡ 1c2f0485-3c48-4e11-8415-384e28b3c20f
md"""
### Solution 6

Plain Monte Carlo expects ``10^5 \times 3.17 \times 10^{-5} \approx 3`` samples above 4, so the estimate is 0, ``10^{-5}``, ``2 \times 10^{-5}``, … with a relative standard error of about ``1/\sqrt{3} \approx 58\%``, and it may not see a single hit.

Importance sampling draws from ``q = \mathcal{N}(4, 1)``, which puts half its samples beyond 4, and corrects with the likelihood ratio:

```math
p = \mathbb{E}_q\!\left[\mathbf{1}\{X > 4\}\,\frac{\varphi(X)}{\varphi(X - 4)}\right],
\qquad
\frac{\varphi(x)}{\varphi(x - 4)} = e^{-4x + 8}.
```

Every sample beyond 4 now contributes a small weight instead of a rare 1. The standard error falls to a fraction of a percent of ``p``, a variance reduction of thousands per sample. The general rule: sample where the integrand is large, and reweight. Choosing ``q`` badly (too far out, or with thinner tails than the target) can increase the variance instead, so the standard error must always be checked.
"""

# ╔═╡ 10fc2ff9-878b-4b82-aca7-4c38a6721420
let
    n = 10^5
    exact = ccdf(Normal(), 4)
    plain = monte_carlo(z -> z > 4, Normal(), n; rng=Xoshiro(61))

    weighted(x) = x > 4 ? exp(-4x + 8) : 0.0
    importance = monte_carlo(weighted, Normal(4, 1), n; rng=Xoshiro(62))

    @assert abs(importance.estimate - exact) < 4 * importance.standard_error
    @assert importance.standard_error / exact < 0.02
    @assert plain.estimate == 0 || plain.standard_error / importance.standard_error > 20
    (
        exact = exact,
        plain = plain,
        hits_in_plain = round(Int, plain.estimate * n),
        importance_sampling = importance,
        relative_standard_error = importance.standard_error / exact,
    )
end

# ╔═╡ 238a2211-c7f6-42a6-a758-2edf89bb722c
md"""
## 8. Conclusion

### Recap

- In Distributions.jl a distribution is a typed value, and `pdf`, `cdf`, `quantile`, `mean` and `rand` dispatch on it, so a Monte Carlo estimator written once works for every distribution. Watch the parameterizations: `Exponential(θ)` takes the scale.
- A Monte Carlo estimate comes with a standard error ``s/\sqrt n``. A tenfold improvement costs a hundredfold more samples, and a probability ``p`` needs ``n \gg 1/p`` samples for a useful relative error.
- The law of large numbers makes running means converge; the central limit theorem makes their errors normal and the confidence interval valid. Skewness slows the approximation, worst in the tails: for the mean of 30 exponentials the CLT puts ``P(\bar X > 1.3)`` at 0.050, against an exact 0.059.
- Fixed chunks with per-chunk seeds make a threaded simulation bit-for-bit reproducible on any number of threads, with a speed-up close to the number of cores.
- Antithetic variates (factor 1.58 for ``e^Z``) and importance sampling (factor thousands for ``P(Z > 4)``) buy accuracy without more samples.

### Next

So far each random draw stood alone. Notebook 05, *Stochastic Processes*, chains them in time: a random walk, its limit Brownian motion, and geometric Brownian motion, the model behind Black–Scholes. It simulates paths with hand-written loops in the style of this notebook, then with DifferentialEquations.jl's SDE solvers, and prices an option by Monte Carlo against the closed-form price of LearningMathFinance module 10.
"""

# ╔═╡ Cell order:
# ╟─040bdcd3-be12-400d-b14a-d11323d8135b
# ╟─da7cfe37-de49-40b2-8818-50b1ab3b8607
# ╟─a738b138-79cf-474e-9440-c6badcab530f
# ╟─4857e868-6e84-49ce-8133-ccc5efebcb52
# ╟─ff59bb5a-2617-456a-9606-44e3225b2dcc
# ╟─241f2f19-9b62-497d-b844-ef8eabda21ec
# ╟─41145185-1b39-4b74-b6d8-fb194f011c6c
# ╟─5217a915-a86a-4845-a725-4951e9a922eb
# ╟─07336d56-9c23-4ec1-8ad6-a7fae4ec3c5b
# ╟─d89d6daa-b494-4fca-a11c-904bc777cb7f
# ╟─d8cdad3f-660c-4606-94a9-cee3488f9a5f
# ╟─aaa43d85-8a9f-43e0-8b99-2722e644b5fe
# ╠═91f6c757-355e-4caa-815e-d9faff5d87ff
# ╠═185db4c5-9a32-471c-8c47-5690012b5715
# ╟─585c375e-22c1-4c6c-b3ec-a1b454401876
# ╠═3d3ac38d-ea84-4af7-8901-1474f0dd502b
# ╟─afa93392-c5f1-4a5e-acf7-6052122cb626
# ╠═458da835-a944-4dd6-aae7-b9465b1a5d0b
# ╟─12079559-9664-4111-9bf9-24a6c9150b27
# ╠═6400091f-aa7e-4ccb-b1a8-d45a215f0f48
# ╟─13f7b2d5-0ec8-4f2b-a847-f16746e69e4a
# ╠═fb85617e-5e8d-4e65-8c9e-af1be0a6e29f
# ╟─dab40402-79c7-4878-ad42-46f0b2ded494
# ╠═03288486-553c-4d6b-9156-9b47fa705246
# ╠═54d3f14f-3ed3-46b6-ba6f-0b87463fbabb
# ╠═ef4ed919-cbdc-4950-8596-82ce65fb14a8
# ╟─040e9716-4d69-47f0-b007-bda59cbf0ab2
# ╠═f1510a42-4304-43ec-9900-bd53b6315c88
# ╟─30b036b9-2f7a-4306-ae12-ed57b47e6ae7
# ╠═02f485a9-8a64-4e5e-bf9b-f29f8f10a852
# ╟─9437b1b6-2e04-4fa6-93f5-25a51dce0840
# ╠═b4e2c41e-6346-4722-8ab1-236147230199
# ╠═cc9ada52-326f-45fd-801a-1136bef73862
# ╟─862a624c-a861-4c09-8fbf-226b703b2bcf
# ╠═28d1c891-ada5-48a3-9155-8f4eda79f1d4
# ╟─4befa8a0-0324-4d9e-89cd-7d99c979e47a
# ╠═a48446fc-3444-494b-ab29-3144277fe290
# ╟─10eb69da-30da-4cf1-8c4b-8a09d36de950
# ╠═d285d406-2dc2-4a11-bc33-ed290e33793c
# ╟─7856cd27-ed59-4a18-9b0e-685c03e1704a
# ╟─036e57ce-dd32-473b-9a99-f0ecc668540a
# ╠═03f83e0c-8b09-4b93-b7c3-c77d2f072012
# ╟─67cb4fd7-10d3-4336-9cd0-b5196a2a244a
# ╠═5bd8ebd9-b90d-4f1d-bee4-0d745b7e0d31
# ╠═d703f1de-75b9-40e1-9a79-c8777eb57c7f
# ╟─076dd8e1-70ca-4d4a-85c1-20d22919a312
# ╟─f6532419-1b89-47bc-b12f-f679ac48fa26
# ╟─fdc58af3-cc76-4b61-8c96-b04749838f7a
# ╠═7d22be46-40ff-4010-9ab1-3e8327a9227e
# ╟─9f6b61db-496f-4604-9fe0-9f2081d0f675
# ╠═dae7e9d1-5c0a-431f-b2c7-2447f40006d6
# ╟─ccc2851a-a0d0-4013-b871-8425fb12e97d
# ╠═916b2f1c-1f47-41ba-b461-2d9855241062
# ╟─3b97652c-b11d-430d-a9d3-89183b91f6f1
# ╠═3f51f10d-994b-4b4e-9ea0-af54aca65b90
# ╟─ab648415-220f-4782-bb16-5f6e4a27daf8
# ╠═58938f40-1cfa-449f-ad9f-62028b3f4fdf
# ╟─1c2f0485-3c48-4e11-8415-384e28b3c20f
# ╠═10fc2ff9-878b-4b82-aca7-4c38a6721420
# ╟─238a2211-c7f6-42a6-a758-2edf89bb722c
