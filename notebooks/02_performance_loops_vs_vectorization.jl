### A Pluto.jl notebook ###
# v0.20.4

using Markdown
using InteractiveUtils

# ╔═╡ 8e143735-2f49-4bc3-9196-9dfc5cc7b325
md"""
# Performance: Loops vs Vectorization

Every numpy notebook in the sibling repositories obeys one rule without saying so: never loop over elements in Python, push the loop into numpy's compiled C code instead. Julia has no such rule. Its compiler turns a plain `for` loop into machine code as good as numpy's C, *provided* it can work out the type of every value. This notebook measures that claim and its fine print: what compilation costs, what makes code **type-unstable** and slow, where memory **allocations** come from and how in-place operations remove them, and why the order of two nested loops can matter by a factor of tens. It ends by rewriting the softmax of LearningNeuralNetworks prerequisites notebook 07 so that it allocates nothing.

It is the Julia companion of the numpy code in LearningNeuralNetworks prerequisites notebooks 07–08 and notebook 2 of 7 in the **Learning Julia** series.
"""

# ╔═╡ 11886440-f5c5-4c53-b864-1da64a281ac7
md"""
## 1. Introduction

### Why this matters

- In numpy, speed comes from avoiding Python: an algorithm that does not fit numpy's vectorized operations (a recursion, a simulation step that depends on the previous step, an early exit) is slow, or needs a second tool such as Numba or Cython. This is the **two-language problem**. Julia's answer is that the language you prototype in is the one that runs fast.
- That answer has conditions. The same Julia function can run at C speed or a hundred times slower depending on whether the compiler can infer types. Knowing the handful of patterns that break inference is most of what "writing fast Julia" means.
- Neural networks and Monte Carlo simulations (notebooks 04–05) spend their time in exactly these inner loops and in the temporary arrays they allocate.

### What you will be able to do

- Separate compile time from run time, and benchmark correctly with BenchmarkTools.
- Recognize and fix type instability: non-constant globals, abstract field types, untyped containers, accumulators that change type.
- Count and remove allocations with fused broadcasting, `.=`, `mul!` and views.
- Order nested loops for column-major memory, and explain the measured speed-ups with cache lines and SIMD.

### Prerequisites

- [Notebook 01: arrays, types and multiple dispatch](./01_arrays_types_and_dispatch.jl), especially column-major storage (section 2.1), types (section 2.2), broadcasting (section 2.3) and Exercise 3, whose loop order this notebook times.
- LearningNeuralNetworks: [prerequisites 07, softmax and cross-entropy](../../LearningNeuralNetworks/prerequisites/07_softmax_and_cross_entropy.ipynb), whose numerically stable `softmax` section 4.7 rewrites, and [prerequisites 08, a tiny neural network in numpy](../../LearningNeuralNetworks/prerequisites/08_tiny_neural_network_in_numpy.ipynb), whose forward pass Exercise 3 makes allocation-free.
"""

# ╔═╡ 6a000061-0d14-4252-bbbc-93e6e1973f83
md"""
## 2. Theory
"""

# ╔═╡ 52412520-55a8-4d80-8425-396aa119b563
md"""
### 2.1 Why numpy has to vectorize

A Python loop `for v in values: total += v` does, for every element: fetch the next object, look up its type, find the `+` method for that pair of types, allocate a new float object for the result, and drop the old one. The addition itself is one machine instruction; the bookkeeping around it costs tens of nanoseconds. numpy's `values.sum()` makes those decisions once, for the whole array, and runs a tight C loop over raw `double`s.

So numpy's performance model is: **the cost of an operation is the number of numpy calls, not the number of elements**. Code is fast when each call does a lot of work, which forces every algorithm into whole-array operations.
"""

# ╔═╡ f52bea03-281a-4946-b7aa-a381f881c764
md"""
### 2.2 How Julia compiles

Julia compiles each function **for the concrete types of its arguments**, the first time it is called with them (just-in-time, or JIT). Calling `loop_sum(v)` with a `Vector{Float64}` produces a machine-code version of `loop_sum` in which `total` is known to be a `Float64` and `+` is the processor's floating-point addition: no type lookups, no allocations. Calling it later with a `Vector{Int64}` compiles a second version.

- The **first call** of a function with new argument types includes compilation, typically milliseconds. Every later call runs the stored machine code.
- The macros `@code_lowered`, `@code_typed`, `@code_llvm` and `@code_native` show each stage of the result, from the lowered syntax to the processor instructions.

So Julia's performance model is: **the cost of an operation is the cost of the machine code the compiler could generate for it**. A loop is no worse than a library call, provided the compiler knows the types.
"""

# ╔═╡ 87630688-6bec-4505-bd1a-d32714f8929f
md"""
### 2.3 Type stability

A function is **type-stable** when the types of its local variables and its result follow from the types of its arguments alone. Then the compiler can generate specialized code. When it cannot infer a type it falls back to treating the value as `Any`: the value is **boxed** (stored on the heap with a type tag) and every operation on it is looked up at run time, which is exactly what Python does on every operation.

The common causes, each measured in section 4.4:

1. **Non-constant globals.** A global variable can be reassigned to a value of any type at any time, so a function that reads one cannot assume its type. Every global in a Pluto notebook is of this kind. *Fix:* pass the value as an argument (or declare the global `const`, or give it a type: `global data::Vector{Float64}`).
2. **Abstract field types.** In `struct Scale; factor::Real; end` the field could hold any `Real`, so every read of `factor` is dynamic. *Fix:* a type parameter, `struct Scale{T<:Real}; factor::T; end`.
3. **Untyped containers.** A `Vector{Any}` (or `Vector{Real}`) stores pointers to boxed values. *Fix:* concrete element types, which array literals produce automatically.
4. **Variables that change type.** `total = 0` followed by `total += 0.5` makes `total` an `Int64` or a `Float64`. Julia handles such *small unions* well, often at no cost, but the union leaks into the return type. *Fix:* start from `zero(eltype(v))`.

`@code_warntype f(args...)` prints the inferred type of every variable and highlights non-concrete ones; `Base.return_types(f, (argument types...))` returns the inferred result type programmatically.
"""

# ╔═╡ 77f9243f-67ff-4be0-957d-1b06dc9eff5b
md"""
### 2.4 Allocations

Every operation that creates a new array asks the memory manager for space, and the garbage collector must eventually find and free it. For large arrays the bigger cost is memory traffic: writing a temporary array and reading it back moves bytes through the memory system for no mathematical reason.

- **Fused broadcasting** removes temporaries: `a .* x .+ b` is one loop that writes one result, where `t = a .* x; t .+ b` writes and rereads an intermediate array.
- **In-place broadcasting** `y .= a .* x .+ b` writes into an existing array and allocates nothing.
- **In-place linear algebra**: `mul!(y, W, x)` computes ``W\mathbf{x}`` into `y`; `ldiv!`, `axpy!` and others follow the same naming convention, where a trailing `!` means "modifies an argument".
- **Views**: `A[:, j]` *copies* a column (the opposite of numpy, where basic slices are views); `@view A[:, j]` or `view(A, :, j)` refers to the original memory.
"""

# ╔═╡ 78f5f822-5d5f-415b-90df-9d6ca68b5cf3
md"""
### 2.5 Memory order, cache lines and SIMD

Memory reaches the processor in **cache lines** of 64 bytes, eight `Float64`s. Reading consecutive elements uses all eight values of each line; reading elements far apart uses one value per line and wastes the other seven. Since Julia matrices are column-major (notebook 01, section 2.1), consecutive elements run *down a column*: the inner loop of a nested pair should run over the row index.

A second effect multiplies the first. Modern processors have **SIMD** (single instruction, multiple data) instructions that add two, four or more numbers in one step. The compiler uses them when consecutive iterations are independent and touch consecutive memory. Floating-point addition is not associative, ``(a + b) + c`` and ``a + (b + c)`` can differ in the last bit, so the compiler will not reorder a sum on its own; `@simd` gives it permission. Library functions such as `sum` already sum in blocks (pairwise summation), which is both faster and more accurate.
"""

# ╔═╡ fbd2a5f6-ffba-4247-be9d-1224eb978524
md"""
### 2.6 Measuring correctly

- Never time the first call: it includes compilation.
- Repeat and take the minimum (or a robust summary): a single measurement includes noise from the operating system and the garbage collector.
- Benchmark values, not globals: in BenchmarkTools, a dollar sign in front of an argument name (as in every benchmark cell below) interpolates the *value* of that variable into the benchmark, so the measurement is not polluted by global-variable lookups (cause 1 of section 2.3).

BenchmarkTools does all three: `@btime` prints the minimum time and allocations, `@benchmark` the full distribution, `@belapsed` returns the minimum in seconds and `@ballocated` the bytes allocated. This notebook limits each benchmark to half a second (`seconds=0.5`) so the whole notebook runs in about a minute.

Absolute timings depend on the machine, so the notebook reports **ratios** and the prose quotes ranges. The patterns are stable; the microseconds are not.
"""

# ╔═╡ 172e9148-ca33-4841-8dd6-c93c74e443d5
md"""
### 2.7 Translation table

| Python / numpy | Julia | Note |
|---|---|---|
| `%timeit f(x)` | `@btime` | interpolate arguments, as in the code cells; `@benchmark` for the distribution |
| `tracemalloc`, memory profilers | `@allocated`, `@ballocated` | bytes allocated by one call |
| `np.add(a, b, out=c)` | `c .= a .+ b` | any fused expression, not only one ufunc |
| `np.matmul(W, x, out=y)` | `mul!(y, W, x)` | LinearAlgebra |
| `A[:, j]` (a view) | `@view A[:, j]` | in Julia `A[:, j]` copies |
| `A[:, j].copy()` | `A[:, j]` | |
| Numba `@njit` | nothing | every Julia function is compiled |
| `np.float64` arrays only | any concrete element type | `Vector{Any}` is the slow, Python-like case |
| `cProfile`, `line_profiler` | `@profile`, `Profile`, ProfileView | not used in this notebook |
"""

# ╔═╡ c1c0c346-bba4-402b-90b9-d8d976d563dc
md"""
## 3. Worked Examples

**Example 1: memory traffic of ``\mathbf{y} = a\mathbf{x} + b``.** Let ``\mathbf{x}`` have ``n = 10^6`` `Float64` elements, 8 bytes each, so 8 MB.

- *Unfused* (`t = a .* x` then `t .+ b`): read ``\mathbf{x}`` (8 MB), write ``\mathbf{t}`` (8 MB), read ``\mathbf{t}`` (8 MB), write ``\mathbf{y}`` (8 MB): **32 MB** of traffic and **16 MB** allocated (two new arrays).
- *Fused* (`a .* x .+ b`): read ``\mathbf{x}``, write ``\mathbf{y}``: **16 MB** of traffic, **8 MB** allocated.
- *In place* (`y .= a .* x .+ b`): the same 16 MB of traffic and **0 bytes** allocated.

The arithmetic, two operations per element, is identical in all three. Section 4.5 measures the allocations exactly.

**Example 2: cache lines and loop order.** A ``2048 \times 2048`` `Float64` matrix occupies ``2048^2 \cdot 8`` bytes ``= 32`` MB, far more than a processor's fast caches. Each column is ``2048 \cdot 8 = 16{,}384`` bytes long, so

- walking **down a column** moves 8 bytes per step: each 64-byte cache line delivers 8 useful values;
- walking **along a row** moves 16,384 bytes per step: each cache line delivers 1 useful value, and the other 7 are evicted before the loop comes back for them.

Row order therefore moves up to 8 times more data. Section 5.2 measures more than that, because row order also prevents SIMD (section 2.5).

**Example 3: softmax of ``(2, 1, 0)``.** Subtract the maximum for stability (shift invariance, prerequisites 07): ``(0, -1, -2)``. Exponentiate: ``(1,\ 0.3679,\ 0.1353)``, which sum to ``1.5032``. Divide:

```math
\operatorname{softmax}(2, 1, 0) = \left(\frac{1}{1.5032},\ \frac{0.3679}{1.5032},\ \frac{0.1353}{1.5032}\right) \approx (0.6652,\ 0.2447,\ 0.0900),
```

the values prerequisites notebook 07 prints. The numpy version allocates three arrays on the way (shifted, exponentials, result); section 4.7 computes it with none.
"""

# ╔═╡ 6cc6f4c2-8df1-4e10-89c3-68e54133863c
md"""
## 4. Julia Examples
"""

# ╔═╡ bb00938e-8082-4e67-bbfe-e72211ad5674
md"""
### 4.1 Packages

BenchmarkTools is the standard benchmarking package; the others are as in notebook 01.
"""

# ╔═╡ 4498f1d3-052d-4194-8e08-b438d5c4e957
using BenchmarkTools, LinearAlgebra, Random, Plots, PlutoUI

# ╔═╡ 70fffd3d-4c20-48f2-b455-a743276b77c5
TableOfContents()

# ╔═╡ ca104434-4080-4bcf-a617-1b354faac26f
md"""
### 4.2 Compile time vs run time

A function defined inside the cell is new every time the cell runs, so its first call always includes compilation. The first call takes milliseconds; the second, which runs the stored machine code on a thousand numbers, takes about a microsecond or less, so the ratio is in the thousands or more.
"""

# ╔═╡ 0a5f1ba8-28a8-41ae-8ef6-7312ff7d3aa2
let
    small_data = rand(Xoshiro(1), 1000)
    sum_of_squares(v) = sum(abs2, v)      # a fresh function, not compiled yet

    first_call = @elapsed sum_of_squares(small_data)
    second_call = @elapsed sum_of_squares(small_data)
    (first_call_ms = 1e3 * first_call, second_call_ms = 1e3 * second_call, ratio = first_call / second_call)
end

# ╔═╡ efb0d563-16e9-4c3a-9b62-7bce8025274c
md"""
### 4.3 A plain loop against library code

Four ways to sum a million `Float64`s:

1. `loop_sum` over a `Vector{Any}`: the same loop, but every element is boxed and every `+` is looked up at run time. This is what a Python loop pays.
2. `loop_sum` over a `Vector{Float64}`: a plain loop, compiled for `Float64`.
3. `loop_sum_simd`: the same loop with `@simd`, which allows the compiler to reorder the additions, and `@inbounds`, which drops the bounds checks.
4. `Base.sum`, the library function.

`loop_sum` takes an optional starting value because `zero(Any)` does not exist; for the `Vector{Any}` the start is `0.0`.
"""

# ╔═╡ e05125b0-b800-4f9f-a677-9e3197be91a3
function loop_sum(v, total=zero(eltype(v)))
    for value in v
        total += value
    end
    return total
end

# ╔═╡ fc84d89f-a96f-4c3c-b943-90081457c648
function loop_sum_simd(v)
    total = zero(eltype(v))
    @inbounds @simd for i in eachindex(v)
        total += v[i]
    end
    return total
end

# ╔═╡ 23ee8b7c-6ed7-4efa-a835-171b813ec252
begin
    n = 10^6
    data = rand(Xoshiro(42), n)
    data_any = Vector{Any}(data)       # the same numbers, boxed
end;

# ╔═╡ 713a196f-9941-48c2-b663-ae260c4cfbdc
md"""
All four agree with the exact sum (computed in 256-bit `BigFloat`) to far better than ``10^{-10}`` relative error; they differ only in the last few bits, because they add in different orders (Exercise 6).
"""

# ╔═╡ d38ba599-c28e-47ea-8251-216e469e269d
let
    exact = sum(big.(data))
    results = (
        any_loop = loop_sum(data_any, 0.0),
        plain_loop = loop_sum(data),
        simd_loop = loop_sum_simd(data),
        library = sum(data),
    )
    @assert all(r -> abs(r - exact) / exact < 1e-10, results)
    results
end

# ╔═╡ c7f2dfd1-2a36-4cef-84fb-a5f66f139830
sum_ns_per_element = let
    t_any = @belapsed loop_sum($data_any, 0.0) seconds=0.5
    t_plain = @belapsed loop_sum($data) seconds=0.5
    t_simd = @belapsed loop_sum_simd($data) seconds=0.5
    t_library = @belapsed sum($data) seconds=0.5
    [
        "loop over Vector{Any}" => 1e9 * t_any / n,
        "plain loop" => 1e9 * t_plain / n,
        "loop with @simd" => 1e9 * t_simd / n,
        "Base.sum" => 1e9 * t_library / n,
    ]
end

# ╔═╡ 9a84fec5-43df-4768-ae85-d188275c7bb0
let
    t = Dict(sum_ns_per_element)
    (
        any_over_plain = t["loop over Vector{Any}"] / t["plain loop"],
        plain_over_simd = t["plain loop"] / t["loop with @simd"],
        simd_over_library = t["loop with @simd"] / t["Base.sum"],
    )
end

# ╔═╡ d9095891-e8a7-4d6a-bc30-7b791bf7c245
md"""
What the ratios show (exact values vary by machine; section 5.1 plots the times):

- The boxed `Vector{Any}` loop is **one to two orders of magnitude** slower than the plain loop: this is the per-element bookkeeping of section 2.1, and roughly what a pure-Python loop pays.
- The plain loop is **several times** slower than the `@simd` loop. It is already compiled machine code; it is held back only because it must add the numbers strictly one after another, each addition waiting for the previous one.
- With `@simd` the hand-written loop runs **as fast as `Base.sum`** (a ratio close to 1). There is no hidden fast path that user code cannot reach.
"""

# ╔═╡ a19e57fc-ffc1-4764-93ec-ad3a09d1f459
md"""
### 4.4 Type stability

**Non-constant globals.** `sum_of_global` reads the Pluto global `global_data` inside its loop. Since the global could be reassigned to anything, the compiler infers its type, and so `total`'s, as `Any`. `@code_warntype` shows this (the output appears below the cell; look for `Any` in the variable list), and `Base.return_types` confirms it programmatically.
"""

# ╔═╡ 1918ae48-d398-42e6-90ba-886a648eb7b4
global_data = rand(Xoshiro(7), 10^5)

# ╔═╡ eb28c2f4-284a-4e14-b555-f37dfc5d826a
function sum_of_global()
    total = 0.0
    for i in 1:length(global_data)
        total += global_data[i]       # type of global_data unknown: dynamic lookup every time
    end
    return total
end

# ╔═╡ 6927758a-9fe1-4e95-af00-e923dd411fd2
@code_warntype sum_of_global()

# ╔═╡ 57018468-a602-4826-a574-5756c5686d6f
md"""
The same sum with the array passed as an argument is `loop_sum` from section 4.3, which infers `Float64`. The fix costs nothing and is typically **tens of times** faster.
"""

# ╔═╡ b1e373ad-97a6-40c6-a7ed-fbf984898f42
let
    @assert Base.return_types(sum_of_global, ()) == [Any]
    @assert Base.return_types(loop_sum, (Vector{Float64},)) == [Float64]
    @assert sum_of_global() == loop_sum(global_data)

    t_global = @belapsed sum_of_global() seconds=0.5
    t_argument = @belapsed loop_sum($global_data) seconds=0.5
    (global_over_argument = t_global / t_argument,)
end

# ╔═╡ efcfe466-bbe8-46bd-93e3-1af126ee276b
md"""
**A variable that changes type.** `sum_unstable` starts `total` as the integer `0`, so after the first addition it may be an `Int64` or a `Float64`. The inferred return type is the union `Union{Float64, Int64}`. Here the measured cost is close to nothing (a ratio near 1): Julia compiles both branches and switches between them cheaply ("union splitting"). The union still leaks to every caller of `sum_unstable`, which is why `zero(eltype(v))` is the habit to keep.
"""

# ╔═╡ 7415dad7-b323-4aa3-b0ae-16a75141fae4
function sum_unstable(v)
    total = 0                 # an Int64, until the first Float64 is added
    for value in v
        total += value
    end
    return total
end

# ╔═╡ 17bcd83a-2e60-4d1a-99d6-c2fd186cefcc
let
    @assert Base.return_types(sum_unstable, (Vector{Float64},)) == [Union{Float64, Int64}]
    t_unstable = @belapsed sum_unstable($data) seconds=0.5
    t_stable = @belapsed loop_sum($data) seconds=0.5
    (unstable_over_stable = t_unstable / t_stable,)
end

# ╔═╡ 95e7ff0e-a778-43bc-a3de-20968bd05d82
md"""
**Abstract field types.** `ScaleAbstract` stores its factor in a field of abstract type `Real`, so every read of `scale.factor` inside the loop is dynamic. `ScaleConcrete{T}` is the same struct with a type parameter: `ScaleConcrete(2.0)` is a `ScaleConcrete{Float64}`, and the compiler knows the field is a `Float64`. One generic function, `scaled_sum`, serves both; only the struct definition differs, and the abstract one is again **tens of times** slower.
"""

# ╔═╡ 26a7d555-476d-445b-944d-610bdd0dc0fd
begin
    struct ScaleAbstract
        factor::Real
    end

    struct ScaleConcrete{T<:Real}
        factor::T
    end

    function scaled_sum(scale, v)
        total = 0.0
        for value in v
            total += scale.factor * value
        end
        return total
    end
end

# ╔═╡ f6c5d8d2-73e7-4965-9a05-439064ee7542
let
    abstract_scale = ScaleAbstract(2.0)
    concrete_scale = ScaleConcrete(2.0)
    @assert scaled_sum(abstract_scale, data) == scaled_sum(concrete_scale, data)
    @assert Base.return_types(scaled_sum, (ScaleConcrete{Float64}, Vector{Float64})) == [Float64]

    t_abstract = @belapsed scaled_sum($abstract_scale, $data) seconds=0.5
    t_concrete = @belapsed scaled_sum($concrete_scale, $data) seconds=0.5
    (abstract_over_concrete = t_abstract / t_concrete,)
end

# ╔═╡ 6ae05460-af73-4c41-9719-6b36fac51248
md"""
### 4.5 Allocations

Worked example 1 in code: the same ``a\mathbf{x} + b`` unfused, fused and in place.
"""

# ╔═╡ bc9a4d21-530d-4aca-9bcc-2b9621e1e58b
function axpb_unfused(a, x, b)
    scaled = a .* x           # a temporary array
    return scaled .+ b        # a second array
end

# ╔═╡ 94f09bec-68d0-4550-a935-0d248f4ee425
axpb_fused(a, x, b) = a .* x .+ b      # one loop, one new array

# ╔═╡ a019224a-c984-4a99-8483-2315e02aaddc
function axpb!(y, a, x, b)
    y .= a .* x .+ b          # one loop, writes into y
    return y
end

# ╔═╡ a50df76b-f947-41d8-b688-23b1945d25ff
md"""
The measured allocations match worked example 1: twice ``8n`` bytes, once ``8n`` bytes, and nothing (up to a fraction of a percent of bookkeeping per array). The times follow the memory traffic: fusing is faster than not fusing, typically by a factor of two to three. Writing in place runs at about the same speed as the fused version (a ratio near 1): both move the same 16 MB. Its benefit is the zero in the allocation column. In a loop that runs thousands of times, every allocation adds garbage for the collector to find, and an in-place step never triggers it.
"""

# ╔═╡ d2d3abb6-7d93-4e06-ad4b-e456ff4dc486
let
    output = similar(data)
    @assert axpb_unfused(2.0, data, 1.0) == axpb_fused(2.0, data, 1.0) == axpb!(output, 2.0, data, 1.0)

    bytes_unfused = @ballocated axpb_unfused(2.0, $data, 1.0)
    bytes_fused = @ballocated axpb_fused(2.0, $data, 1.0)
    bytes_in_place = @ballocated axpb!($output, 2.0, $data, 1.0)
    @assert isapprox(bytes_unfused, 2 * 8n; rtol=0.01)
    @assert isapprox(bytes_fused, 8n; rtol=0.01)
    @assert bytes_in_place == 0

    t_unfused = @belapsed axpb_unfused(2.0, $data, 1.0) seconds=0.5
    t_fused = @belapsed axpb_fused(2.0, $data, 1.0) seconds=0.5
    t_in_place = @belapsed axpb!($output, 2.0, $data, 1.0) seconds=0.5
    (
        megabytes = (unfused = bytes_unfused / 1e6, fused = bytes_fused / 1e6, in_place = bytes_in_place / 1e6),
        unfused_over_fused = t_unfused / t_fused,
        fused_over_in_place = t_fused / t_in_place,
    )
end

# ╔═╡ 53206a97-c59e-4c6d-aa54-29622572a8bf
md"""
**Slices, views and `mul!`.** A slice `M[:, 3]` copies the column (1000 `Float64`s, about 8 kB); a view does not allocate. Likewise `W * x` allocates its result, while `mul!(out, W, x)` writes into `out`.
"""

# ╔═╡ a069bca3-754e-404a-ac93-bfc90c9e4d76
let
    M = rand(Xoshiro(3), 1000, 1000)
    W = rand(Xoshiro(4), 100, 50)
    x = rand(Xoshiro(5), 50)
    out = zeros(100)

    @assert sum(M[:, 3]) == sum(@view M[:, 3])
    @assert mul!(out, W, x) ≈ W * x

    bytes = (
        slice = @ballocated(sum($M[:, 3])),
        view = @ballocated(sum(@view $M[:, 3])),
        product = @ballocated($W * $x),
        in_place_product = @ballocated(mul!($out, $W, $x)),
    )
    @assert bytes.view == 0 && bytes.in_place_product == 0
    @assert bytes.slice >= 8 * 1000
    bytes
end

# ╔═╡ 7c63ef8c-8117-4f62-b05b-615e3edb3646
md"""
### 4.6 Loop order

Notebook 01's Exercise 3 summed the rows of a matrix with the column loop outside and the row loop inside. Here are both orders. They compute the same sums in the same order for each row, so the results are identical; only the memory access pattern differs.
"""

# ╔═╡ 83d3f1b1-2fb4-49f1-b389-39b3c386c1db
function row_sums_column_order(M)
    sums = zeros(eltype(M), size(M, 1))
    for j in axes(M, 2)          # outer: columns
        for i in axes(M, 1)      # inner: down one column, consecutive memory
            sums[i] += M[i, j]
        end
    end
    return sums
end

# ╔═╡ c83514f7-6ce7-4727-8fa4-f3db90142319
function row_sums_row_order(M)
    sums = zeros(eltype(M), size(M, 1))
    for i in axes(M, 1)          # outer: rows
        for j in axes(M, 2)      # inner: along one row, jumping a whole column each step
            sums[i] += M[i, j]
        end
    end
    return sums
end

# ╔═╡ 2c70460d-6b35-40aa-8f44-f57f9dcad98c
md"""
At ``2048 \times 2048`` (worked example 2), the row-order loop is typically **tens of times** slower. Section 5.2 shows how the ratio grows with the size of the matrix.
"""

# ╔═╡ 27396810-aeb2-40ea-aba7-dd12ddb53c61
let
    M = rand(Xoshiro(11), 2048, 2048)
    @assert row_sums_column_order(M) == row_sums_row_order(M)
    @assert row_sums_column_order(M) ≈ vec(sum(M; dims=2))

    t_column = @belapsed row_sums_column_order($M) seconds=0.5
    t_row = @belapsed row_sums_row_order($M) seconds=0.5
    (row_order_over_column_order = t_row / t_column,)
end

# ╔═╡ f3ea486b-f168-4c73-b46e-784ca89d44ec
md"""
### 4.7 Softmax without allocations

The numerically stable softmax of prerequisites notebook 07, translated line by line, allocates three arrays: the shifted logits, their exponentials, and the result.
"""

# ╔═╡ 1ed9fd8a-2b68-4805-9819-167a32d658e3
function softmax_allocating(z)
    shifted = z .- maximum(z)
    exps = exp.(shifted)
    return exps ./ sum(exps)
end

# ╔═╡ 605c8849-dc79-4504-b156-f6cec8eeaae9
md"""
The in-place version does the same arithmetic in one pass that writes the exponentials into `out` while summing them, then one pass that divides. It allocates nothing, and the caller owns the output buffer, which matters when a softmax runs once per token per training step.
"""

# ╔═╡ d3c4989c-c12d-49bc-8868-fb987f7554ab
function softmax!(out, z)
    m = maximum(z)
    total = zero(eltype(out))
    @inbounds for i in eachindex(out, z)
        e = exp(z[i] - m)
        out[i] = e
        total += e
    end
    out ./= total
    return out
end

# ╔═╡ 0c03f3a8-8a89-4e8f-95b8-0358a45e4ea0
md"""
Worked example 3, then a vocabulary-sized vector of ``10^5`` logits. The allocating version requests about 2.4 MB (three arrays of 800 kB) per call; the in-place version, none. The two run at about the same speed (a ratio near 1), because computing ``10^5`` exponentials costs more than moving the arrays: here, too, the gain is memory, not time.
"""

# ╔═╡ 93910a8c-a8e3-4f75-85e3-e9a2bd690c14
let
    z = [2.0, 1.0, 0.0]
    p = softmax!(similar(z), z)
    @assert round.(p; digits=4) == [0.6652, 0.2447, 0.0900]
    @assert p ≈ softmax_allocating(z)
    @assert sum(p) ≈ 1
    p
end

# ╔═╡ 49e60fb6-88ae-4b52-b230-9bf33c54bb7b
let
    logits = 10 .* randn(Xoshiro(12), 10^5)
    out = similar(logits)
    @assert softmax!(out, logits) ≈ softmax_allocating(logits)
    shifted_result = softmax!(similar(logits), logits .+ 1000)   # shift invariance, no overflow
    @assert shifted_result ≈ softmax!(out, logits)

    bytes_allocating = @ballocated softmax_allocating($logits)
    bytes_in_place = @ballocated softmax!($out, $logits)
    @assert isapprox(bytes_allocating, 3 * 8 * 10^5; rtol=0.01)
    @assert bytes_in_place == 0

    t_allocating = @belapsed softmax_allocating($logits) seconds=0.5
    t_in_place = @belapsed softmax!($out, $logits) seconds=0.5
    (megabytes_allocating = bytes_allocating / 1e6, allocating_over_in_place = t_allocating / t_in_place)
end

# ╔═╡ f336805f-aa49-4b2f-9439-b4d8ee945ec3
md"""
The shift-invariance check feeds `logits .+ 1000`: a naive softmax would overflow (``e^{1000}`` is `Inf`), while the stable one returns the same probabilities. That line allocates the shifted copy, which is fine in a check and is why it sits outside the benchmarks.
"""

# ╔═╡ a9a78634-c39e-4558-9196-9ff4eb8300b1
md"""
## 5. Visualizations
"""

# ╔═╡ 0921cf03-bec6-4166-816b-8e8fea68d904
md"""
### 5.1 Four ways to sum, on a log scale

The time per element of the four implementations of section 4.3. The vertical axis is logarithmic: each grid step is a factor of ten. Look for the large step from the boxed loop to the plain loop (compilation and concrete types), the smaller step to the `@simd` loop (reordering the additions), and no step to `Base.sum`.
"""

# ╔═╡ 0ab0eee6-1926-4a14-bf59-5578e112837c
let
    labels = first.(sum_ns_per_element)
    nanoseconds = last.(sum_ns_per_element)
    bar(labels, nanoseconds;
        yscale=:log10, fillrange=1e-3, ylims=(1e-2, 1e2),
        legend=false, color=[:firebrick, :orange, :seagreen, :steelblue],
        title="Summing 10⁶ Float64 values (log scale)",
        xlabel="implementation", ylabel="nanoseconds per element",
        size=(800, 500))
end

# ╔═╡ 9f9f9744-ddf9-41fd-914d-296574f61946
md"""
### 5.2 Loop order as the matrix grows

Row sums of ``m \times m`` matrices in both loop orders, for ``m`` from 32 to 2048, as nanoseconds per element. Both axes are logarithmic. The column-order time stays flat: it streams through memory with SIMD whatever the size. The row-order time is already two to five times higher for small matrices, where everything fits in cache and only SIMD is lost, and climbs steeply once the matrix outgrows the caches and each step fetches a new cache line (worked example 2). This takes a few seconds to run.
"""

# ╔═╡ e6572522-69b5-437a-bdc6-02320d3adf97
loop_order_sweep = let
    sizes = [32, 64, 128, 256, 512, 1024, 2048]
    column_ns = Float64[]
    row_ns = Float64[]
    for m in sizes
        M = rand(Xoshiro(m), m, m)
        push!(column_ns, 1e9 * (@belapsed row_sums_column_order($M) seconds=0.2) / m^2)
        push!(row_ns, 1e9 * (@belapsed row_sums_row_order($M) seconds=0.2) / m^2)
    end
    (sizes = sizes, column_ns = column_ns, row_ns = row_ns)
end

# ╔═╡ 5d8a8074-5f6d-4bd3-b97a-76ba97196bbc
let
    s = loop_order_sweep
    plot(s.sizes, s.column_ns; marker=:circle, label="column order (inner loop down a column)",
        xscale=:log2, yscale=:log10, xticks=(s.sizes, string.(s.sizes)), xlims=(24, 2800),
        title="Row sums of an m × m matrix: time per element (log–log)",
        xlabel="matrix size m", ylabel="nanoseconds per element", size=(800, 500), legend=:topleft)
    plot!(s.sizes, s.row_ns; marker=:square, label="row order (inner loop along a row)")
end

# ╔═╡ 8613b55f-3f4d-4291-8085-0901c73f6002
(ratio_row_over_column = loop_order_sweep.row_ns ./ loop_order_sweep.column_ns,)

# ╔═╡ fd4d5972-e5a9-44d5-b343-782db4f92f6b
md"""
## 6. Exercises

### Basic

**Exercise 1.** This function computes a mean:

```julia
function mean_unstable(v)
    total = 0
    for value in v
        total += value
    end
    return total / length(v)
end
```

What is its inferred return type for a `Vector{Float32}` argument, and why? Fix it so the return type is `Float32`, and confirm both with `Base.return_types`.

**Exercise 2.** For a vector `x` of 1000 `Float64`s, predict which of these allocate, then measure with `@ballocated`: `x .= x .+ 1`, `x .+ 1`, `sum(x[2:end])`, `sum(@view x[2:end])`, `sum(abs2, x)`, `sum(x .^ 2)`.

### Intermediate

**Exercise 3.** Write `dense!(h, W, x, b)`, an allocation-free version of the dense layer ``\mathbf{h} = \sigma(W\mathbf{x} + \mathbf{b})`` from notebook 01, section 4.5 (and prerequisites 08's forward pass, one sample at a time). Check it against the allocating expression, show that it allocates nothing, and compare times for a ``256 \times 512`` layer.

**Exercise 4.** Write `softmax_columns!(out, Z)` that applies `softmax!` to every column of a matrix of logits (vocabulary × batch), using views. Check that every column of the result sums to 1 and matches `softmax_allocating`, and that the function allocates nothing.

### Advanced

**Exercise 5.** Estimate ``\pi`` by Monte Carlo (the fraction of random points in the unit square that fall inside the quarter circle, times 4) with ``10^6`` points, twice: with a loop that draws one point at a time, and with numpy-style vectorized code that draws two arrays of ``10^6`` numbers. Compare allocations and times, and check both estimates against ``\pi`` using the standard error.

**Exercise 6.** `loop_sum`, `loop_sum_simd` and `sum` add the same numbers in different orders. Show that floating-point addition is not associative with a three-number example, then measure the error of each of the three sums of `data` against the exact `BigFloat` sum. Which is usually the most accurate, and why?
"""

# ╔═╡ 19797818-54d1-4d85-90f2-785accb6fba1
md"""
## 7. Solutions
"""

# ╔═╡ 7ffe5a90-f982-42da-90f1-5ce4271bdf1f
md"""
### Solution 1

`total` starts as an `Int64` and becomes a `Float32` after the first addition, so inside the loop it is a `Union{Int64, Float32}`. The division then has two possible types: `Int64 / Int64` is a `Float64` (an empty vector returns `0 / 0`, which is `NaN`), while `Float32 / Int64` is a `Float32`. The inferred return type is therefore `Union{Float32, Float64}`: a `Float32` caller can silently receive a `Float64`. Starting from `zero(eltype(v))` makes `total` a `Float32` throughout, and the result a `Float32`.
"""

# ╔═╡ c2665f67-15bd-4f26-a271-d1140ce83926
let
    function mean_unstable(v)
        total = 0
        for value in v
            total += value
        end
        return total / length(v)
    end

    function mean_stable(v)
        total = zero(eltype(v))
        for value in v
            total += value
        end
        return total / length(v)
    end

    sample_values = Float32[1, 2, 3, 4]
    @assert Base.return_types(mean_unstable, (Vector{Float32},)) == [Union{Float32, Float64}]
    @assert Base.return_types(mean_stable, (Vector{Float32},)) == [Float32]
    @assert mean_stable(sample_values) === 2.5f0
    (unstable = Base.return_types(mean_unstable, (Vector{Float32},))[1],
     stable = Base.return_types(mean_stable, (Vector{Float32},))[1])
end

# ╔═╡ 1a901679-c10c-4f44-ab20-fdf39d3ea8af
md"""
### Solution 2

- `x .= x .+ 1` writes into `x`: no allocation.
- `x .+ 1` creates a new array of 1000 elements: about 8 kB.
- `x[2:end]` copies 999 elements before summing them: about 8 kB.
- `@view x[2:end]` refers to the original memory: no allocation.
- `sum(abs2, x)` applies `abs2` while summing: no allocation.
- `sum(x .^ 2)` first builds the array of squares: about 8 kB. This is the numpy habit (`(x**2).sum()`) that Julia does not need.
"""

# ╔═╡ 26a00662-8b6d-4080-a8eb-152a4a891a88
let
    x = rand(Xoshiro(21), 1000)
    bytes = (
        in_place_update = @ballocated($x .= $x .+ 1),
        new_array = @ballocated($x .+ 1),
        slice_sum = @ballocated(sum($x[2:end])),
        view_sum = @ballocated(sum(@view $x[2:end])),
        mapped_sum = @ballocated(sum(abs2, $x)),
        squared_array_sum = @ballocated(sum($x .^ 2)),
    )
    @assert bytes.in_place_update == 0 && bytes.view_sum == 0 && bytes.mapped_sum == 0
    @assert all(>=(8 * 999), (bytes.new_array, bytes.slice_sum, bytes.squared_array_sum))
    bytes
end

# ╔═╡ 6edae93c-c3dc-4e70-91d4-1eee0ebb33a7
md"""
### Solution 3

`mul!(h, W, x)` writes ``W\mathbf{x}`` into `h` (an optimized BLAS call, as `W * x` would be), and one fused, in-place broadcast adds the bias and applies the sigmoid. The result is identical to the allocating `sigmoid.(W * x .+ b)` up to rounding, with zero bytes allocated. For a layer this size the matrix–vector product dominates, so both versions take about the same time (a ratio near 1): two small allocations are cheap next to 131,072 multiply-adds. The win is the zero allocations, which in a training loop means the garbage collector never has to run.
"""

# ╔═╡ cb6cf874-050c-40cb-a796-2083c1e1d87d
begin
    dense_sigmoid(z) = 1 / (1 + exp(-z))

    function dense!(h, W, x, b)
        mul!(h, W, x)
        h .= dense_sigmoid.(h .+ b)
        return h
    end
end

# ╔═╡ f77ee9f3-c5aa-4f53-83e8-86f1b0e043f5
let
    rng = Xoshiro(31)
    W = randn(rng, 256, 512) ./ sqrt(512)
    x = randn(rng, 512)
    b = randn(rng, 256)
    h = zeros(256)

    @assert dense!(h, W, x, b) ≈ dense_sigmoid.(W * x .+ b)
    @assert (@ballocated dense!($h, $W, $x, $b)) == 0

    t_allocating = @belapsed dense_sigmoid.($W * $x .+ $b) seconds=0.5
    t_in_place = @belapsed dense!($h, $W, $x, $b) seconds=0.5
    (allocating_over_in_place = t_allocating / t_in_place,)
end

# ╔═╡ 8362cec6-0a2c-4ff0-b35a-4afe0d3da15f
md"""
### Solution 4

Each column of `Z` is one example's logits; `view(out, :, j)` and `view(Z, :, j)` are columns without copies, and because columns are contiguous in memory (column-major again), `softmax!` streams through each one. The views themselves are small structs that the compiler keeps out of the heap, so the whole function allocates nothing.
"""

# ╔═╡ d4f26db7-a1e0-4f39-b6b1-91e166239188
function softmax_columns!(out, Z)
    for j in axes(Z, 2)
        softmax!(view(out, :, j), view(Z, :, j))
    end
    return out
end

# ╔═╡ e84c6786-afba-4210-bb0f-13c81688095e
let
    Z = 3 .* randn(Xoshiro(41), 1000, 64)      # vocabulary 1000, batch 64
    out = similar(Z)
    softmax_columns!(out, Z)

    @assert all(sum(out; dims=1) .≈ 1)
    for j in axes(Z, 2)
        @assert out[:, j] ≈ softmax_allocating(Z[:, j])
    end
    @assert (@ballocated softmax_columns!($out, $Z)) == 0
    (columns = size(out, 2), largest_deviation_of_column_sums = maximum(abs.(sum(out; dims=1) .- 1)))
end

# ╔═╡ 3ff96f04-95e1-4ffa-811f-ba122361c9cc
md"""
### Solution 5

A point ``(u, v)`` drawn uniformly from the unit square lands inside the quarter circle ``u^2 + v^2 \le 1`` with probability ``p = \pi/4``, so ``4 \times`` (fraction inside) estimates ``\pi``. Each point is a Bernoulli trial, so the estimate has standard error

```math
\operatorname{SE} = 4\sqrt{\frac{p(1-p)}{n}} = 4\sqrt{\frac{0.7854 \times 0.2146}{10^6}} \approx 0.0016 .
```

Both estimates should land within a few standard errors of ``\pi``; the check uses four. The loop draws two numbers at a time and keeps only an integer count: zero allocations. The vectorized version allocates two arrays of ``10^6`` numbers, plus a small `BitVector` for the comparison, about 16 MB in all.

The timing goes the other way from what this notebook might suggest: the vectorized version is typically *faster*, by a factor of one and a half to two. The reason is not vectorization in numpy's sense but the random number generator: `rand(rng, n)` fills an array in bulk with SIMD instructions, generating several numbers per step, while `rand(rng)` produces one number per call. The lesson is to measure rather than assume. The best of both is a fixed-size buffer refilled with `rand!(rng, buffer)` in chunks: bulk generation with constant memory. (The two versions draw the random numbers in different orders, so their estimates differ slightly even with the same seed.)
"""

# ╔═╡ 24244d8e-cebd-4d8c-999e-699371dd656a
begin
    function estimate_pi_loop(rng, n)
        inside = 0
        for _ in 1:n
            u = rand(rng)
            v = rand(rng)
            inside += (u^2 + v^2 <= 1)
        end
        return 4 * inside / n
    end

    function estimate_pi_vectorized(rng, n)
        u = rand(rng, n)
        v = rand(rng, n)
        return 4 * count(u .^ 2 .+ v .^ 2 .<= 1) / n
    end
end

# ╔═╡ 311fcb65-33f9-48c0-b98e-a3677460da1c
let
    points = 10^6
    p = π / 4
    standard_error = 4 * sqrt(p * (1 - p) / points)

    loop_estimate = estimate_pi_loop(Xoshiro(51), points)
    vectorized_estimate = estimate_pi_vectorized(Xoshiro(51), points)
    @assert abs(loop_estimate - π) < 4 * standard_error
    @assert abs(vectorized_estimate - π) < 4 * standard_error

    bytes_loop = @ballocated estimate_pi_loop(rng, $points) setup=(rng = Xoshiro(51))
    bytes_vectorized = @ballocated estimate_pi_vectorized(rng, $points) setup=(rng = Xoshiro(51))
    @assert bytes_loop == 0
    @assert bytes_vectorized >= 2 * 8 * points

    t_loop = @belapsed estimate_pi_loop(rng, $points) setup=(rng = Xoshiro(51)) seconds=0.5
    t_vectorized = @belapsed estimate_pi_vectorized(rng, $points) setup=(rng = Xoshiro(51)) seconds=0.5
    (
        loop_estimate = loop_estimate,
        vectorized_estimate = vectorized_estimate,
        standard_error = standard_error,
        megabytes_vectorized = bytes_vectorized / 1e6,
        vectorized_over_loop = t_vectorized / t_loop,
    )
end

# ╔═╡ 2ebf6b72-f248-4133-8312-b893a7857c3b
md"""
### Solution 6

``0.1``, ``0.2`` and ``0.3`` have no exact binary representation, and each addition rounds, so ``(0.1 + 0.2) + 0.3 = 0.6000000000000001`` while ``0.1 + (0.2 + 0.3) = 0.6``. A sum of a million numbers rounds a million times, and the order decides how the rounding errors accumulate.

- The **plain loop** adds each number to one running total. Once the total is large, every addition loses the low bits of the small number being added; the error bound grows like ``n\,\varepsilon``.
- The **`@simd` loop** keeps several running totals (one per SIMD lane) and combines them at the end, so each total is smaller and loses fewer bits.
- **`Base.sum`** uses pairwise summation: it splits the array in halves recursively and adds the partial sums, so every number passes through only about ``\log_2 n`` additions; the error bound grows like ``\varepsilon \log_2 n``.

So `Base.sum` is usually the most accurate and the plain loop the least, all three far below ``10^{-10}`` relative error here. "Usually", because rounding errors can cancel by luck for one particular dataset; the bounds are what is guaranteed. This is also why the compiler needs `@simd` to reorder: it changes the answer, if only in the last bits.
"""

# ╔═╡ 899adc12-d981-4229-8a85-3beec1d35365
let
    @assert (0.1 + 0.2) + 0.3 != 0.1 + (0.2 + 0.3)

    exact = sum(big.(data))
    relative_error(s) = Float64(abs(s - exact) / exact)
    errors = (
        plain_loop = relative_error(loop_sum(data)),
        simd_loop = relative_error(loop_sum_simd(data)),
        pairwise_sum = relative_error(sum(data)),
    )
    @assert all(<(1e-10), errors)
    (left_to_right = repr((0.1 + 0.2) + 0.3), right_to_left = repr(0.1 + (0.2 + 0.3)), relative_errors = errors)
end

# ╔═╡ 97960b97-9b08-4b54-af4a-70721efd130b
md"""
## 8. Conclusion

### Recap

- Julia compiles every function for the concrete types it is called with. The first call pays milliseconds of compilation; later calls run machine code, and a plain loop with `@simd` matches `Base.sum`.
- Speed depends on **type stability**. A boxed `Vector{Any}`, a non-constant global read inside a loop, or an abstract field type each costs one to two orders of magnitude; a small union, such as an `Int`/`Float64` accumulator, costs little but leaks into the return type.
- **Allocations** come from temporaries and copies. Fuse broadcasts, write in place with `.=` and `mul!`, use `@view` for slices, and pass `f` to `sum(f, x)` instead of building `f.(x)`.
- **Loop order** follows column-major memory: the inner loop runs down a column. The penalty for the wrong order grows from a few times (lost SIMD) to tens of times (one cache line per element) as the matrix outgrows the caches.
- Benchmark with BenchmarkTools, interpolate the arguments, report ratios, and expect machine-specific numbers.

### Next

The softmax and the dense layer have run forward; training needs their gradients. Notebook 03, *Automatic Differentiation*, extends Solution 6 of notebook 01 (dual numbers) into proper forward-mode differentiation, then uses Zygote's reverse mode, the engine behind `gradient(loss, params)`, and checks both against the hand-built backpropagation of LearningNeuralNetworks prerequisites 06 and against finite differences.
"""

# ╔═╡ Cell order:
# ╟─8e143735-2f49-4bc3-9196-9dfc5cc7b325
# ╟─11886440-f5c5-4c53-b864-1da64a281ac7
# ╟─6a000061-0d14-4252-bbbc-93e6e1973f83
# ╟─52412520-55a8-4d80-8425-396aa119b563
# ╟─f52bea03-281a-4946-b7aa-a381f881c764
# ╟─87630688-6bec-4505-bd1a-d32714f8929f
# ╟─77f9243f-67ff-4be0-957d-1b06dc9eff5b
# ╟─78f5f822-5d5f-415b-90df-9d6ca68b5cf3
# ╟─fbd2a5f6-ffba-4247-be9d-1224eb978524
# ╟─172e9148-ca33-4841-8dd6-c93c74e443d5
# ╟─c1c0c346-bba4-402b-90b9-d8d976d563dc
# ╟─6cc6f4c2-8df1-4e10-89c3-68e54133863c
# ╟─bb00938e-8082-4e67-bbfe-e72211ad5674
# ╠═4498f1d3-052d-4194-8e08-b438d5c4e957
# ╠═70fffd3d-4c20-48f2-b455-a743276b77c5
# ╟─ca104434-4080-4bcf-a617-1b354faac26f
# ╠═0a5f1ba8-28a8-41ae-8ef6-7312ff7d3aa2
# ╟─efb0d563-16e9-4c3a-9b62-7bce8025274c
# ╠═e05125b0-b800-4f9f-a677-9e3197be91a3
# ╠═fc84d89f-a96f-4c3c-b943-90081457c648
# ╠═23ee8b7c-6ed7-4efa-a835-171b813ec252
# ╟─713a196f-9941-48c2-b663-ae260c4cfbdc
# ╠═d38ba599-c28e-47ea-8251-216e469e269d
# ╠═c7f2dfd1-2a36-4cef-84fb-a5f66f139830
# ╠═9a84fec5-43df-4768-ae85-d188275c7bb0
# ╟─d9095891-e8a7-4d6a-bc30-7b791bf7c245
# ╟─a19e57fc-ffc1-4764-93ec-ad3a09d1f459
# ╠═1918ae48-d398-42e6-90ba-886a648eb7b4
# ╠═eb28c2f4-284a-4e14-b555-f37dfc5d826a
# ╠═6927758a-9fe1-4e95-af00-e923dd411fd2
# ╟─57018468-a602-4826-a574-5756c5686d6f
# ╠═b1e373ad-97a6-40c6-a7ed-fbf984898f42
# ╟─efcfe466-bbe8-46bd-93e3-1af126ee276b
# ╠═7415dad7-b323-4aa3-b0ae-16a75141fae4
# ╠═17bcd83a-2e60-4d1a-99d6-c2fd186cefcc
# ╟─95e7ff0e-a778-43bc-a3de-20968bd05d82
# ╠═26a7d555-476d-445b-944d-610bdd0dc0fd
# ╠═f6c5d8d2-73e7-4965-9a05-439064ee7542
# ╟─6ae05460-af73-4c41-9719-6b36fac51248
# ╠═bc9a4d21-530d-4aca-9bcc-2b9621e1e58b
# ╠═94f09bec-68d0-4550-a935-0d248f4ee425
# ╠═a019224a-c984-4a99-8483-2315e02aaddc
# ╟─a50df76b-f947-41d8-b688-23b1945d25ff
# ╠═d2d3abb6-7d93-4e06-ad4b-e456ff4dc486
# ╟─53206a97-c59e-4c6d-aa54-29622572a8bf
# ╠═a069bca3-754e-404a-ac93-bfc90c9e4d76
# ╟─7c63ef8c-8117-4f62-b05b-615e3edb3646
# ╠═83d3f1b1-2fb4-49f1-b389-39b3c386c1db
# ╠═c83514f7-6ce7-4727-8fa4-f3db90142319
# ╟─2c70460d-6b35-40aa-8f44-f57f9dcad98c
# ╠═27396810-aeb2-40ea-aba7-dd12ddb53c61
# ╟─f3ea486b-f168-4c73-b46e-784ca89d44ec
# ╠═1ed9fd8a-2b68-4805-9819-167a32d658e3
# ╟─605c8849-dc79-4504-b156-f6cec8eeaae9
# ╠═d3c4989c-c12d-49bc-8868-fb987f7554ab
# ╟─0c03f3a8-8a89-4e8f-95b8-0358a45e4ea0
# ╠═93910a8c-a8e3-4f75-85e3-e9a2bd690c14
# ╠═49e60fb6-88ae-4b52-b230-9bf33c54bb7b
# ╟─f336805f-aa49-4b2f-9439-b4d8ee945ec3
# ╟─a9a78634-c39e-4558-9196-9ff4eb8300b1
# ╟─0921cf03-bec6-4166-816b-8e8fea68d904
# ╠═0ab0eee6-1926-4a14-bf59-5578e112837c
# ╟─9f9f9744-ddf9-41fd-914d-296574f61946
# ╠═e6572522-69b5-437a-bdc6-02320d3adf97
# ╠═5d8a8074-5f6d-4bd3-b97a-76ba97196bbc
# ╠═8613b55f-3f4d-4291-8085-0901c73f6002
# ╟─fd4d5972-e5a9-44d5-b343-782db4f92f6b
# ╟─19797818-54d1-4d85-90f2-785accb6fba1
# ╟─7ffe5a90-f982-42da-90f1-5ce4271bdf1f
# ╠═c2665f67-15bd-4f26-a271-d1140ce83926
# ╟─1a901679-c10c-4f44-ab20-fdf39d3ea8af
# ╠═26a00662-8b6d-4080-a8eb-152a4a891a88
# ╟─6edae93c-c3dc-4e70-91d4-1eee0ebb33a7
# ╠═cb6cf874-050c-40cb-a796-2083c1e1d87d
# ╠═f77ee9f3-c5aa-4f53-83e8-86f1b0e043f5
# ╟─8362cec6-0a2c-4ff0-b35a-4afe0d3da15f
# ╠═d4f26db7-a1e0-4f39-b6b1-91e166239188
# ╠═e84c6786-afba-4210-bb0f-13c81688095e
# ╟─3ff96f04-95e1-4ffa-811f-ba122361c9cc
# ╠═24244d8e-cebd-4d8c-999e-699371dd656a
# ╠═311fcb65-33f9-48c0-b98e-a3677460da1c
# ╟─2ebf6b72-f248-4133-8312-b893a7857c3b
# ╠═899adc12-d981-4229-8a85-3beec1d35365
# ╟─97960b97-9b08-4b54-af4a-70721efd130b
