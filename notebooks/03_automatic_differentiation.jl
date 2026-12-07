### A Pluto.jl notebook ###
# v0.20.4

using Markdown
using InteractiveUtils

# ╔═╡ 05c31062-d449-4f7e-91f2-c61804301a62
md"""
# Automatic Differentiation

LearningNeuralNetworks built backpropagation by hand twice: as a chain of local derivatives in prerequisites notebook 04, and as a small engine, the `Value` class, in prerequisites notebook 06. This notebook builds both kinds of automatic differentiation in Julia. **Forward mode** uses dual numbers, extended from notebook 01's Solution 6 into a number type that any generic Julia code accepts. **Reverse mode** uses a tape, which is the `Value` engine rebuilt on multiple dispatch. Both are then compared with Julia's production tools, ForwardDiff and Zygote. Every derivative is checked against finite differences and against the hand-derived gradients of the numpy notebooks. A timing study shows when each mode wins.

It is the Julia companion of LearningNeuralNetworks prerequisites notebooks 04 and 06 and notebook 3 of 7 in the **Learning Julia** series.
"""

# ╔═╡ ef3a313e-e640-4d42-a385-a8bf2e318d4c
md"""
## 1. Introduction

### Why this matters

- Training a network, calibrating a model or optimizing a portfolio all need gradients. **Automatic differentiation** (AD) computes them exactly (up to rounding), for any program built from differentiable pieces, at a cost of a small multiple of the program itself.
- AD is not symbolic differentiation (no expression swell) and not finite differences (no step size, no truncation error). It applies the chain rule to the actual operations the program performs.
- In Julia, AD is an application of the ideas of notebook 01: a new number type plus methods for `+`, `*`, `sin`, … turns *existing* code into code that also computes derivatives. That is why one AD package can differentiate through another package's code without either knowing about the other.

### What you will be able to do

- Implement forward-mode AD with dual numbers that work in generic code, through promotion rules.
- Implement reverse-mode AD with a tape, and explain why it computes a whole gradient in one backward pass.
- Use ForwardDiff and Zygote, and choose between them from the shape of the problem.
- Check any gradient against central differences, and write a custom derivative rule when the automatic one is numerically poor.

### Prerequisites

- [Notebook 01](./01_arrays_types_and_dispatch.jl), sections 2.4 and 4.6 (multiple dispatch, a new array type) and Solution 6 (dual numbers); [notebook 02](./02_performance_loops_vs_vectorization.jl), for benchmarking with BenchmarkTools.
- LearningNeuralNetworks: [prerequisites 04, the chain rule and computation graphs](../../LearningNeuralNetworks/prerequisites/04_chain_rule_and_computation_graphs.ipynb), whose neuron loss is worked example 2 and whose central differences section 4.2 ports; [prerequisites 06, backpropagation from scratch](../../LearningNeuralNetworks/prerequisites/06_backpropagation_from_scratch.ipynb), whose `Value` engine section 4.4 rebuilds; [prerequisites 07](../../LearningNeuralNetworks/prerequisites/07_softmax_and_cross_entropy.ipynb) and [08](../../LearningNeuralNetworks/prerequisites/08_tiny_neural_network_in_numpy.ipynb), for the gradient ``\mathbf{p} - \mathbf{y}`` and the hand-derived backward pass that section 4.5 checks Zygote against.
- LearningCalculus: [gradients](../../LearningCalculus/coursera/02_gradients/).
"""

# ╔═╡ f283fb6d-ca3b-4146-9d06-2c0966c6e76b
md"""
## 2. Theory
"""

# ╔═╡ 3d0878c9-bd07-4fc2-b0c4-335cf690ffc4
md"""
### 2.1 Three ways to compute a derivative

- **Symbolic**: manipulate the formula (`sympy.diff`). Exact, but the expressions can grow exponentially, and it needs a formula, not a program with loops and branches.
- **Numerical**: central differences,

```math
f'(x) \approx \frac{f(x + h) - f(x - h)}{2h},
```

with truncation error of order ``h^2`` and rounding error of order ``\varepsilon / h`` (``\varepsilon \approx 2.2 \times 10^{-16}``). The best ``h`` balances the two, near ``10^{-5}``, and leaves roughly ten correct digits (section 5.1). A gradient of ``n`` variables needs ``2n`` evaluations of ``f``.
- **Automatic**: run the program, and apply the chain rule to each elementary operation it performs, using the known derivative of each (``\sin \mapsto \cos``, ``\exp \mapsto \exp``, products by the product rule). Exact up to rounding, and works for any program. It comes in two modes, which order the chain-rule products differently.
"""

# ╔═╡ e240c289-03c6-4eda-a5ab-2b6134a52ddf
md"""
### 2.2 Forward mode: dual numbers

A **dual number** ``a + b\,\varepsilon`` with ``\varepsilon^2 = 0`` carries a value ``a`` and a derivative ``b``. Arithmetic on dual numbers is the chain rule:

```math
(a + b\varepsilon) + (c + d\varepsilon) = (a + c) + (b + d)\varepsilon,
\qquad
(a + b\varepsilon)(c + d\varepsilon) = ac + (ad + bc)\varepsilon,
```

```math
g(a + b\varepsilon) = g(a) + g'(a)\, b\,\varepsilon \quad\text{for every elementary } g.
```

Evaluating ``f`` at ``x + 1\cdot\varepsilon`` therefore returns ``f(x) + f'(x)\,\varepsilon``. For ``f : \mathbb{R}^n \to \mathbb{R}``, seeding input ``i`` with derivative 1 and the others with 0 gives the partial derivative ``\partial f / \partial x_i``. More generally, one forward pass with seed ``\mathbf{v}`` computes the directional derivative ``J\mathbf{v}``, a **Jacobian–vector product**.

**Cost**: one pass per input direction. A full gradient needs ``n`` passes (ForwardDiff carries up to 12 directions per pass, which divides the count but keeps the growth proportional to ``n``).

**In Julia**: making `Dual <: Real` and adding **promotion rules** (how to combine a `Dual` with a `Float64` or an `Int`) is enough for generic code (`x^3`, `2x`, `dot(w, x)`, `1 / (1 + exp(-z))`) to accept dual numbers unchanged.
"""

# ╔═╡ fe9099a6-741d-4612-b317-11335be308c1
md"""
### 2.3 Reverse mode: the tape

Reverse mode runs the program once forward, **recording** each operation and the local derivatives of its output with respect to its inputs: the computation graph of prerequisites 04, also called the tape. Then it walks the tape **backwards** from the output, accumulating the **adjoint** ``\bar v = \partial f / \partial v`` of every intermediate value ``v``:

```math
\bar f = 1,
\qquad
\bar v = \sum_{w \,:\, v \to w} \bar w \, \frac{\partial w}{\partial v},
```

where the sum runs over every operation ``w`` that used ``v``. When the walk finishes, the adjoints of the inputs are the full gradient ``\nabla f``. In matrix terms one backward pass computes a **vector–Jacobian product** ``\mathbf{u}^\top J``; for a scalar output, ``\mathbf{u} = 1`` and the product is the gradient.

**Cost**: one forward and one backward pass, a small constant multiple of evaluating ``f`` (often quoted as at most about 3–5), **whatever ``n`` is**. The price is memory: every intermediate value must be kept until the backward pass uses it.

This is backpropagation. Prerequisites 06's `Value` class stored, for each node, a closure `_backward` that pushed its gradient to its parents. Section 4.4 stores instead, with each node, its parents and the local derivative to each; the backward pass multiplies and accumulates. Making the node type `<: Real` again lets ordinary Julia code build the tape.
"""

# ╔═╡ d9fc79c9-7e83-4cbf-b898-2a9f95ce28e9
md"""
### 2.4 Which mode when

For ``f : \mathbb{R}^n \to \mathbb{R}^m`` the Jacobian is ``m \times n``. Forward mode produces it a column at a time (``n`` passes), reverse mode a row at a time (``m`` passes):

| Shape | Example | Better mode |
|---|---|---|
| ``n \gg m``, scalar loss of many parameters | training a network, calibrating a model | reverse |
| ``n \ll m``, few inputs, many outputs | sensitivities of a whole price curve to one rate | forward |
| ``n \approx m``, small | a ``2 \times 2`` change of variables | either; forward has less overhead |

Forward mode also needs no memory for a tape and handles code that mutates arrays without trouble, so it is often preferred for small ``n`` even with a scalar output.
"""

# ╔═╡ 4946166c-d722-4d6a-9476-7ff6c356dc6d
md"""
### 2.5 The Julia AD ecosystem

- **ForwardDiff.jl**: forward mode with dual numbers, exactly section 2.2 plus *tags* that keep nested derivatives apart (Exercise 6). Robust and fast for small ``n``.
- **Zygote.jl**: reverse mode by **source-to-source** transformation: instead of recording a tape at run time, it generates the backward code for each function from its compiled form. It cannot differentiate code that mutates arrays (`x[i] = …`, `push!`, `.=`), so the allocating style of notebook 02 is the one to use inside a Zygote loss.
- **Enzyme.jl**: reverse and forward mode at the level of LLVM, the compiler's intermediate representation. Handles mutation and is very fast, at the cost of stricter requirements on the code. Not used here.
- **ChainRulesCore.jl**: the shared vocabulary of derivative **rules**. An `rrule` (reverse) or `frule` (forward) defined once is used by Zygote, Enzyme (through an adapter) and others. Section 7, Solution 5 writes one.
"""

# ╔═╡ af52405e-fc3a-4eeb-9f77-92784b399d7d
md"""
### 2.6 Translation table

| PyTorch / JAX | Julia | Note |
|---|---|---|
| `loss.backward()`, `jax.grad(f)(x)` | `Zygote.gradient(f, x)` | returns a tuple, one entry per argument |
| `jax.value_and_grad` | `Zygote.withgradient` | value and gradient together |
| `torch.func.jvp`, `jax.jvp` | `ForwardDiff.derivative`, dual numbers | forward mode |
| `jax.jacfwd` / `jax.jacrev` | `ForwardDiff.jacobian` / `Zygote.jacobian` | |
| `jax.hessian` | `ForwardDiff.hessian`, `Zygote.hessian` | forward over reverse |
| `torch.autograd.Function` (custom backward) | `ChainRulesCore.rrule` | |
| `torch.autograd.gradcheck` | central differences, FiniteDifferences.jl | section 4.2 |
| `requires_grad=True` on parameters | nothing | Zygote differentiates with respect to the arguments |
| `model.parameters()` | a `NamedTuple` of arrays | gradients come back with the same structure |
"""

# ╔═╡ 9aa00091-1099-4a29-bcc8-7343f71e7fe8
md"""
## 3. Worked Examples

**Example 1: both modes on ``f(x, y) = xy + \sin x`` at ``(2, 3)``.** The computation is ``a = xy = 6``, ``b = \sin x = 0.9093``, ``f = a + b = 6.9093``.

*Forward mode, seeding ``x``* (``\dot x = 1, \dot y = 0``):

```math
\dot a = \dot x\, y + x\, \dot y = 3,
\qquad
\dot b = \cos(x)\,\dot x = \cos 2 = -0.4161,
\qquad
\dot f = \dot a + \dot b = 2.5839 = \frac{\partial f}{\partial x}.
```

A second pass seeding ``y`` (``\dot x = 0, \dot y = 1``) gives ``\dot a = x = 2``, ``\dot b = 0``, so ``\partial f / \partial y = 2``. Two inputs, two passes.

*Reverse mode*, one backward pass from ``\bar f = 1``:

```math
\bar a = \bar f \cdot 1 = 1,
\qquad
\bar b = \bar f \cdot 1 = 1,
```

```math
\bar x = \bar a\, y + \bar b \cos x = 3 - 0.4161 = 2.5839,
\qquad
\bar y = \bar a\, x = 2 .
```

Both partial derivatives from one pass. Note how ``\bar x`` sums two contributions, because ``x`` feeds both ``a`` and ``b``.

**Example 2: the neuron of prerequisites 04.** ``L = (\sigma(wx + b) - y)^2`` with ``w = 0.5``, ``b = 0``, ``x = 2``, ``y = 1``. Forward: ``z = 1``, ``a = \sigma(1) = 0.7311``, ``L = (-0.2689)^2 = 0.0723``. Backward:

```math
\frac{\partial L}{\partial a} = 2(a - y) = -0.5379,
\qquad
\frac{\partial a}{\partial z} = a(1 - a) = 0.1966,
\qquad
\frac{\partial L}{\partial z} = -0.1058,
```

```math
\frac{\partial L}{\partial w} = \frac{\partial L}{\partial z}\, x = -0.2115,
\qquad
\frac{\partial L}{\partial b} = \frac{\partial L}{\partial z} = -0.1058 .
```

**Example 3: softmax and cross-entropy (prerequisites 07).** For logits ``\mathbf{z} = (2, 1, 0)`` and true class 1 (the first), ``L = -\log \operatorname{softmax}(\mathbf{z})_1`` has gradient ``\mathbf{p} - \mathbf{y}``. With ``\mathbf{p} = (0.6652, 0.2447, 0.0900)`` from notebook 02, worked example 3:

```math
\nabla_{\mathbf{z}} L = (0.6652 - 1,\ 0.2447,\ 0.0900) = (-0.3348,\ 0.2447,\ 0.0900).
```
"""

# ╔═╡ e4f08981-e585-4f13-8abe-4f27e02bdf6e
md"""
## 4. Julia Examples
"""

# ╔═╡ cab32193-1a7d-4372-87c2-f1162a7c88ed
md"""
### 4.1 Packages

ForwardDiff and Zygote are the two AD packages; ChainRulesCore lets section 7 add a custom rule. The first call into Zygote compiles a lot of code and can take tens of seconds; later calls are fast.
"""

# ╔═╡ b6a89c62-92c5-491d-82a5-94355bbcac50
using ForwardDiff, Zygote, ChainRulesCore, BenchmarkTools, LinearAlgebra, Random, Plots, PlutoUI

# ╔═╡ 99845502-5a72-4b9b-be12-94b80fd373aa
TableOfContents()

# ╔═╡ e18dff46-2979-481c-86b3-31db27f30659
md"""
### 4.2 The reference: central differences

The same two helpers as prerequisites 04: a central difference, and a relative error that stays meaningful when both values are small. `relative_error` uses `norm`, so it works for numbers and arrays alike. `numerical_gradient` perturbs one coordinate at a time, ``2n`` evaluations in all.
"""

# ╔═╡ 919bde06-cfe3-49b8-b720-858f75d2f331
central_difference(f, x; h=1e-5) = (f(x + h) - f(x - h)) / (2h)

# ╔═╡ 75f03872-5a2f-48ab-8b84-3b8c83c42549
relative_error(a, b) = norm(a - b) / (norm(a) + norm(b) + 1e-12)

# ╔═╡ 54a4a1b6-6a99-4570-93ae-6e8eae1b63a0
function numerical_gradient(f, x::AbstractVector; h=1e-5)
    gradient = zeros(length(x))
    for i in eachindex(x)
        step = zeros(length(x))
        step[i] = h
        gradient[i] = (f(x + step) - f(x - step)) / (2h)
    end
    return gradient
end

# ╔═╡ b79985fd-45cf-4d06-ba38-d2622aba3df6
md"""
The two functions of worked examples 1 and 2, written as ordinary Julia code with no knowledge of AD.
"""

# ╔═╡ 674ee515-c6de-4ac4-8994-67550bc67c0d
example_f(x, y) = x * y + sin(x)

# ╔═╡ da13e3c9-2ac9-414d-949a-6a2afe6aed1c
sigmoid(z) = 1 / (1 + exp(-z))

# ╔═╡ d715d34b-d54d-4057-9df5-34e015febbcc
neuron_loss(w, b, x, y) = (sigmoid(w * x + b) - y)^2

# ╔═╡ 494ab451-68f2-4fb0-80ca-7b1734d0cc6a
md"""
### 4.3 Forward mode: a dual number type

Notebook 01's `Dual` worked only with the methods written for it: `2x` needed its own method, and `x^3` had to be written `x * x * x`. This version is a subtype of `Real` with three additions that make it work in generic code:

- `convert` turns any real number into a dual number with derivative 0 (a constant);
- two `promote_rule`s tell Julia that a `Dual` combined with a `Float64`, an `Int` or another `Dual` should become a `Dual`, so the methods for `Dual`–`Dual` arithmetic cover all mixed cases;
- the type parameter `T` lets the value itself be a `Dual`, which gives second derivatives (Exercise 6).

`x^3` then works through Base's generic power method (repeated multiplication), `2x` through promotion, and `1 / (1 + exp(-z))` through both.
"""

# ╔═╡ 403000e8-1230-4eb4-97db-e27175a18d3f
begin
    struct Dual{T<:Real} <: Real
        value::T
        deriv::T
    end
    Dual(value::Real, deriv::Real) = Dual(promote(value, deriv)...)

    # constants are dual numbers with derivative 0
    Base.convert(::Type{Dual{T}}, x::Real) where {T} = Dual(convert(T, x), zero(T))
    Base.convert(::Type{Dual{T}}, x::Dual) where {T} = Dual(convert(T, x.value), convert(T, x.deriv))
    Base.promote_rule(::Type{Dual{T}}, ::Type{S}) where {T<:Real,S<:Real} = Dual{promote_type(T, S)}
    Base.promote_rule(::Type{Dual{T}}, ::Type{Dual{S}}) where {T<:Real,S<:Real} = Dual{promote_type(T, S)}

    # arithmetic: the sum, product and quotient rules
    Base.:+(a::Dual, b::Dual) = Dual(a.value + b.value, a.deriv + b.deriv)
    Base.:-(a::Dual, b::Dual) = Dual(a.value - b.value, a.deriv - b.deriv)
    Base.:-(a::Dual) = Dual(-a.value, -a.deriv)
    Base.:*(a::Dual, b::Dual) = Dual(a.value * b.value, a.deriv * b.value + a.value * b.deriv)
    Base.:/(a::Dual, b::Dual) = Dual(a.value / b.value, (a.deriv * b.value - a.value * b.deriv) / b.value^2)

    # elementary functions: the chain rule
    Base.sin(a::Dual) = Dual(sin(a.value), cos(a.value) * a.deriv)
    Base.cos(a::Dual) = Dual(cos(a.value), -sin(a.value) * a.deriv)
    Base.exp(a::Dual) = Dual(exp(a.value), exp(a.value) * a.deriv)
    Base.log(a::Dual) = Dual(log(a.value), a.deriv / a.value)

    # comparisons look at the value only
    Base.:<(a::Dual, b::Dual) = a.value < b.value
end

# ╔═╡ 4b800162-c9c5-4a91-87a5-e8375fdc99b0
md"""
`dual_derivative` seeds one input; `dual_gradient` makes one pass per coordinate, seeding each in turn, which is the ``n``-pass cost of section 2.2 made visible.
"""

# ╔═╡ cf096d37-476f-4ad3-abb1-6957591d7561
dual_derivative(f, x::Real) = f(Dual(x, one(x))).deriv

# ╔═╡ 8401630c-3fc3-4c08-8b5a-48e797bdf534
function dual_gradient(f, x::AbstractVector)
    gradient = zeros(length(x))
    for i in eachindex(x)
        seeded = [Dual(x[j], j == i ? 1.0 : 0.0) for j in eachindex(x)]   # one pass per input
        gradient[i] = f(seeded).deriv
    end
    return gradient
end

# ╔═╡ ec5d533f-ce73-4204-9ab3-3f9152e1326f
md"""
Worked examples 1 and 2 with dual numbers, compared with the hand computations, with ForwardDiff, and with central differences. The neuron numbers are the ones prerequisites 04 prints.
"""

# ╔═╡ 322ef54c-9fcf-4c4a-b508-bc0e73ae84bd
let
    gradient_f = dual_gradient(v -> example_f(v[1], v[2]), [2.0, 3.0])
    @assert gradient_f ≈ [3 + cos(2), 2.0]
    @assert gradient_f ≈ ForwardDiff.gradient(v -> example_f(v[1], v[2]), [2.0, 3.0])

    gradient_neuron = dual_gradient(p -> neuron_loss(p[1], p[2], 2.0, 1.0), [0.5, 0.0])
    @assert round.(gradient_neuron; digits=4) == [-0.2115, -0.1058]
    numeric = numerical_gradient(p -> neuron_loss(p[1], p[2], 2.0, 1.0), [0.5, 0.0])
    @assert relative_error(gradient_neuron, numeric) < 1e-8

    (example_1 = gradient_f, example_2 = gradient_neuron, relative_error_vs_central_differences = relative_error(gradient_neuron, numeric))
end

# ╔═╡ 4228829c-7c7e-4cd5-a57e-79c36f770450
md"""
Generic code at work: notebook 01's Solution 6 needed `t * t * t`; now `x^3` and `2x` go through unchanged. A dot product of a dual vector with a plain vector goes through LinearAlgebra's generic `dot`, and differentiating ``\mathbf{w} \mapsto \mathbf{w}^\top \mathbf{x}`` gives ``\mathbf{x}``.
"""

# ╔═╡ 2d4c152e-bc19-4a23-845e-8ef0afd1d35a
let
    cubic(x) = x^3 - 2x + sin(x)
    @assert dual_derivative(cubic, 1.5) ≈ 3 * 1.5^2 - 2 + cos(1.5)
    @assert dual_gradient(w -> dot(w, [1.0, 2.0]), [0.5, -0.25]) == [1.0, 2.0]
    (cubic_derivative = dual_derivative(cubic, 1.5), forwarddiff = ForwardDiff.derivative(cubic, 1.5))
end

# ╔═╡ 7818bda5-aa6a-4101-8450-71c4e6ccc658
md"""
### 4.4 Reverse mode: a tape

`TapeNode` is prerequisites 06's `Value`, rebuilt. Each node stores its value, its adjoint `grad`, and a list of `(parent, local derivative)` pairs recorded when the node was created. It is a `mutable struct`, because the backward pass updates `grad` in place, and a subtype of `Real` with the same `convert` and `promote_rule` pattern as `Dual`, so the same generic code builds the tape.

`backward!` orders the nodes so that every node comes after its parents (a depth-first topological sort, as in prerequisites 06), sets the output's adjoint to 1, and walks the order backwards, pushing ``\bar w \cdot \partial w / \partial v`` to each parent ``v``: the sum of section 2.3.
"""

# ╔═╡ 72dc6796-758d-4048-9337-2d7f65117d34
begin
    mutable struct TapeNode <: Real
        value::Float64
        grad::Float64
        parents::Vector{Tuple{TapeNode,Float64}}     # (parent, ∂self/∂parent)
    end
    TapeNode(value::Real) = TapeNode(Float64(value), 0.0, Tuple{TapeNode,Float64}[])

    Base.convert(::Type{TapeNode}, x::Real) = TapeNode(x)   # a constant: no parents
    Base.convert(::Type{TapeNode}, x::TapeNode) = x
    Base.promote_rule(::Type{TapeNode}, ::Type{<:Real}) = TapeNode

    # each operation records its local derivatives
    Base.:+(a::TapeNode, b::TapeNode) = TapeNode(a.value + b.value, 0.0, [(a, 1.0), (b, 1.0)])
    Base.:-(a::TapeNode, b::TapeNode) = TapeNode(a.value - b.value, 0.0, [(a, 1.0), (b, -1.0)])
    Base.:-(a::TapeNode) = TapeNode(-a.value, 0.0, [(a, -1.0)])
    Base.:*(a::TapeNode, b::TapeNode) = TapeNode(a.value * b.value, 0.0, [(a, b.value), (b, a.value)])
    Base.:/(a::TapeNode, b::TapeNode) =
        TapeNode(a.value / b.value, 0.0, [(a, 1 / b.value), (b, -a.value / b.value^2)])
    Base.sin(a::TapeNode) = TapeNode(sin(a.value), 0.0, [(a, cos(a.value))])
    Base.exp(a::TapeNode) = TapeNode(exp(a.value), 0.0, [(a, exp(a.value))])
    Base.log(a::TapeNode) = TapeNode(log(a.value), 0.0, [(a, 1 / a.value)])

    function backward!(output::TapeNode)
        order = TapeNode[]
        visited = Base.IdSet{TapeNode}()
        function visit(node)
            node in visited && return
            push!(visited, node)
            for (parent, _) in node.parents
                visit(parent)
            end
            push!(order, node)
        end
        visit(output)

        output.grad = 1.0
        for node in reverse(order)
            for (parent, local_derivative) in node.parents
                parent.grad += local_derivative * node.grad
            end
        end
        return output
    end
end

# ╔═╡ 97e112df-13a4-4667-822c-b5ac28b8043a
md"""
Worked example 1 in one backward pass: both partial derivatives at once, ``\bar x = 3 + \cos 2`` and ``\bar y = 2``. The tape for ``x`` has two outgoing uses (in ``xy`` and in ``\sin x``), and `backward!` adds both contributions, as the hand computation did.
"""

# ╔═╡ d61c2caf-6fc7-4460-b688-b497ebce8878
let
    x = TapeNode(2.0)
    y = TapeNode(3.0)
    output = example_f(x, y)
    backward!(output)
    @assert output.value ≈ 6 + sin(2)
    @assert x.grad ≈ 3 + cos(2) && y.grad == 2.0
    (value = output.value, x_bar = x.grad, y_bar = y.grad)
end

# ╔═╡ bd81d423-2f4f-43ff-82d1-64f5b5966e64
md"""
Worked example 2 through `neuron_loss` and `sigmoid`, which mix `TapeNode`s with the constants ``1``, ``x = 2`` and ``y = 1``: promotion turns the constants into parentless nodes, which receive adjoints that nobody reads.
"""

# ╔═╡ a729b4d6-99df-4bfe-82fb-7386a9ff0b7c
let
    w = TapeNode(0.5)
    b = TapeNode(0.0)
    loss = neuron_loss(w, b, 2.0, 1.0)
    backward!(loss)
    @assert round(loss.value; digits=4) == 0.0723
    @assert [w.grad, b.grad] ≈ dual_gradient(p -> neuron_loss(p[1], p[2], 2.0, 1.0), [0.5, 0.0])
    (loss = loss.value, w_bar = w.grad, b_bar = b.grad)
end

# ╔═╡ fe2ed3a9-60db-49e0-9e18-9cfca676b1c9
md"""
### 4.5 Zygote

Zygote differentiates the same ordinary functions with no special number type: it transforms the code itself. `gradient` returns one entry per argument.
"""

# ╔═╡ 8593f9f0-092f-493c-b72a-aebaf23ffadf
let
    @assert all(Zygote.gradient(example_f, 2.0, 3.0) .≈ (3 + cos(2), 2.0))
    @assert all(Zygote.gradient((w, b) -> neuron_loss(w, b, 2.0, 1.0), 0.5, 0.0) .≈ (-0.2115083711370669, -0.10575418556853344))
    (example_1 = Zygote.gradient(example_f, 2.0, 3.0), example_2 = Zygote.gradient((w, b) -> neuron_loss(w, b, 2.0, 1.0), 0.5, 0.0))
end

# ╔═╡ c17e210e-73df-49cc-955a-ae3f1f77947c
md"""
**Softmax and cross-entropy.** Written without mutation, as Zygote requires: the column-wise softmax of prerequisites 08 (one example per column, notebook 01's convention), and the cross-entropy against a one-hot matrix. Worked example 3: the gradient is ``\mathbf{p} - \mathbf{y}``.
"""

# ╔═╡ acf4c39b-87a1-48fe-94c6-ab5132e46aab
function softmax_columns(Z)
    exps = exp.(Z .- maximum(Z; dims=1))
    return exps ./ sum(exps; dims=1)
end

# ╔═╡ 9d9daf52-f512-4a12-85d4-b25b94c59a4d
cross_entropy(Z, Y) = -sum(Y .* log.(softmax_columns(Z))) / size(Z, 2)

# ╔═╡ 07685da3-4db8-4fc9-8e30-085c102bd0a7
let
    z = [2.0, 1.0, 0.0]
    y = [1.0, 0.0, 0.0]
    gradient_z = Zygote.gradient(logits -> cross_entropy(logits, y), z)[1]
    @assert gradient_z ≈ softmax_columns(z) - y
    @assert round.(gradient_z; digits=4) == [-0.3348, 0.2447, 0.0900]
    gradient_z
end

# ╔═╡ d0be94b5-33fe-4011-bfc1-90d0760c2e5b
md"""
**A two-layer network, checked against the hand-derived backward pass.** The network of prerequisites 08 in column form: ``Z_1 = W_1 X + \mathbf{b}_1``, ``A_1 = \operatorname{relu}(Z_1)``, ``Z_2 = W_2 A_1 + \mathbf{b}_2``, ``P = \operatorname{softmax}(Z_2)``, and the mean cross-entropy over ``N`` examples. The parameters are a `NamedTuple` of arrays, and Zygote returns the gradient as a `NamedTuple` with the same fields. Prerequisites 08's backward pass, transposed to columns:

```math
\bar Z_2 = \frac{P - Y}{N},\quad
\bar W_2 = \bar Z_2 A_1^\top,\quad
\bar{\mathbf{b}}_2 = \textstyle\sum_{\text{cols}} \bar Z_2,\quad
\bar A_1 = W_2^\top \bar Z_2,\quad
\bar Z_1 = \bar A_1 \odot [Z_1 > 0],\quad
\bar W_1 = \bar Z_1 X^\top,\quad
\bar{\mathbf{b}}_1 = \textstyle\sum_{\text{cols}} \bar Z_1 .
```
"""

# ╔═╡ 99b9c5dd-036a-4be3-affe-bcde6fbf0490
relu(z) = max(z, zero(z))

# ╔═╡ 0b448794-024f-459b-bf8e-e5e3a4e24b58
function network_loss(params, X, Y)
    Z1 = params.W1 * X .+ params.b1
    A1 = relu.(Z1)
    Z2 = params.W2 * A1 .+ params.b2
    return cross_entropy(Z2, Y)
end

# ╔═╡ 16daeaaa-ff95-46fc-b218-eeea7cc62a25
function network_backward(params, X, Y)
    N = size(X, 2)
    Z1 = params.W1 * X .+ params.b1
    A1 = relu.(Z1)
    P = softmax_columns(params.W2 * A1 .+ params.b2)

    dZ2 = (P .- Y) ./ N
    dW2 = dZ2 * A1'
    db2 = vec(sum(dZ2; dims=2))
    dA1 = params.W2' * dZ2
    dZ1 = dA1 .* (Z1 .> 0)
    dW1 = dZ1 * X'
    db1 = vec(sum(dZ1; dims=2))
    return (W1 = dW1, b1 = db1, W2 = dW2, b2 = db2)
end

# ╔═╡ 89b3c2c6-2945-45ba-859e-7178e2c0f3c0
md"""
A small problem: 8 examples with 2 features and 3 classes, 5 hidden units. Zygote, the hand-derived backward pass and ForwardDiff (on ``W_1``, 10 inputs) agree to rounding, and one entry is checked against a central difference as well.
"""

# ╔═╡ baf3a2f4-7d82-4660-80d9-0ba37b1ead5c
begin
    network_rng = Xoshiro(1)
    network_X = randn(network_rng, 2, 8)
    network_labels = rand(network_rng, 1:3, 8)
    network_Y = zeros(3, 8)
    for k in 1:8
        network_Y[network_labels[k], k] = 1.0
    end
    network_params = (
        W1 = randn(network_rng, 5, 2), b1 = zeros(5),
        W2 = randn(network_rng, 3, 5), b2 = zeros(3),
    )
end;

# ╔═╡ 27f225b1-7945-422b-bc74-da3eb9c15406
let
    params, X, Y = network_params, network_X, network_Y
    from_zygote = Zygote.gradient(p -> network_loss(p, X, Y), params)[1]
    by_hand = network_backward(params, X, Y)
    for name in keys(by_hand)
        @assert from_zygote[name] ≈ by_hand[name]
    end

    loss_of_W1(W1) = network_loss((W1 = W1, b1 = params.b1, W2 = params.W2, b2 = params.b2), X, Y)
    @assert ForwardDiff.gradient(loss_of_W1, params.W1) ≈ by_hand.W1

    unit_matrix = zeros(size(params.W1))
    unit_matrix[2, 1] = 1.0
    numeric_entry = central_difference(t -> loss_of_W1(params.W1 .+ t .* unit_matrix), 0.0)
    @assert relative_error(numeric_entry, by_hand.W1[2, 1]) < 1e-7

    (
        largest_relative_error = maximum(relative_error(from_zygote[name], by_hand[name]) for name in keys(by_hand)),
        W1_entry_central_difference = numeric_entry,
        W1_entry_backward = by_hand.W1[2, 1],
    )
end

# ╔═╡ 9aa354ea-0596-4582-96ea-8bb1ca9b0022
md"""
### 4.6 The cost of each mode

**Many inputs, one output.** The test function ``h(\mathbf{x}) = \sum_i x_i^2 + \sum_i \sin x_i`` has gradient ``2\mathbf{x} + \cos\mathbf{x}``. The cell times the gradient by ForwardDiff and by Zygote, as a multiple of the time to evaluate ``h`` itself, for ``n`` from 2 to ``10^4``. Reverse mode should stay at a small constant multiple; forward mode should grow roughly in proportion to ``n``. It takes several seconds.
"""

# ╔═╡ b769da6c-f5a4-481f-bb3a-deccda907740
test_function(x) = sum(abs2, x) + sum(sin, x)

# ╔═╡ 81639c91-6e05-4d64-bc46-5d0bf1ff803c
cost_sweep = let
    sizes = [2, 10, 100, 1000, 10_000]
    forward_cost = Float64[]
    reverse_cost = Float64[]
    for n in sizes
        x = randn(Xoshiro(n), n)
        @assert ForwardDiff.gradient(test_function, x) ≈ 2x .+ cos.(x)
        @assert Zygote.gradient(test_function, x)[1] ≈ 2x .+ cos.(x)
        t_function = @belapsed test_function($x) seconds=0.3
        t_forward = @belapsed ForwardDiff.gradient(test_function, $x) seconds=0.3
        t_reverse = @belapsed Zygote.gradient(test_function, $x) seconds=0.3
        push!(forward_cost, t_forward / t_function)
        push!(reverse_cost, t_reverse / t_function)
    end
    (sizes = sizes, forward_cost = forward_cost, reverse_cost = reverse_cost)
end

# ╔═╡ 53672bd6-2263-4e37-992d-b59b60b48ce7
md"""
Read the two columns of multiples. From ``n = 100`` on, reverse mode settles at a small constant, typically under twice the cost of ``h``; for the smallest ``n`` the fixed overhead of a Zygote call makes it several times. Forward mode grows by about a factor of ten for each factor of ten in ``n`` from ``n = 100`` on, reaching thousands of times the cost of ``h`` at ``n = 10^4``. (At ``n = 2`` it, too, is dominated by per-call overhead, which is why it can cost more there than at ``n = 10``.) Section 5.2 plots them.
"""

# ╔═╡ 435cef3b-1eab-4bf5-a10f-1040b786af5a
md"""
**One input, many outputs.** Now the opposite shape: ``\mathbf{c}(t) = \sin(t\,\mathbf{a})`` for a fixed vector ``\mathbf{a}`` of length ``m = 1000``, a curve of ``1000`` outputs depending on one parameter. Forward mode gets the whole derivative ``\mathbf{c}'(t) = \mathbf{a} \odot \cos(t\,\mathbf{a})`` in one pass; reverse mode needs one backward pass per output. Forward mode is typically hundreds of times faster here.
"""

# ╔═╡ b0af88ed-dde8-4685-adc3-cea0f4637928
let
    a = randn(Xoshiro(3), 1000)
    curve(t) = sin.(t .* a)
    forward = ForwardDiff.derivative(curve, 0.3)
    reverse = vec(Zygote.jacobian(curve, 0.3)[1])
    @assert forward ≈ reverse ≈ a .* cos.(0.3 .* a)

    t_forward = @belapsed ForwardDiff.derivative($curve, 0.3) seconds=0.5
    t_reverse = @belapsed Zygote.jacobian($curve, 0.3) seconds=0.5
    (reverse_over_forward = t_reverse / t_forward,)
end

# ╔═╡ 1b41ce86-d462-47d4-99d5-3af574ebaf01
md"""
## 5. Visualizations
"""

# ╔═╡ 937f1f3b-20ef-4dc5-a7a0-9a9e74083843
md"""
### 5.1 The step-size dilemma of finite differences

The relative error of a central difference for ``f(x) = x^3 - 2x + \sin x`` at ``x = 1.5``, for ``h`` from ``10^{-1}`` down to ``10^{-13}``, both axes logarithmic. For large ``h`` the truncation error falls as ``h^2`` (two decades per decade of ``h``); for small ``h`` the rounding error, about ``\varepsilon / h``, rises again and becomes erratic. The best ``h`` is near ``10^{-5}``, with about ten correct digits. The dashed line is machine epsilon: the dual-number derivative's error is at or below it, at every "step size", because there is no step.
"""

# ╔═╡ 566dd776-af28-4f32-967f-b77801043c4b
let
    cubic(x) = x^3 - 2x + sin(x)
    exact = 3 * 1.5^2 - 2 + cos(1.5)
    steps = 10.0 .^ (-1:-0.5:-13)
    errors = [abs(central_difference(cubic, 1.5; h=h) - exact) / abs(exact) for h in steps]
    dual_error = abs(dual_derivative(cubic, 1.5) - exact) / abs(exact)
    @assert dual_error <= eps()
    @assert argmin(errors) in findall(h -> 1e-7 <= h <= 1e-3, steps)

    plot(steps, errors; xscale=:log10, yscale=:log10, xflip=true, marker=:circle,
        xticks=10.0 .^ (-1:-2:-13), xlims=(10^-13.5, 10^-0.5), right_margin=4Plots.mm,
        label="central difference", title="Relative error of f′(1.5): finite differences vs AD (log–log)",
        xlabel="step size h (decreasing →)", ylabel="relative error", size=(800, 500), legend=:bottomright)
    hline!([eps()]; linestyle=:dash, color=:black, label="machine epsilon (dual numbers: error ≤ this)")
end

# ╔═╡ 1d836b56-a5fd-47bd-aec8-7d8cbad81869
md"""
### 5.2 Forward vs reverse as the number of inputs grows

The cost of a gradient as a multiple of the cost of the function, from section 4.6, on log–log axes. Forward mode rises with slope about 1 (cost proportional to ``n``) once the per-call overhead is amortized; reverse mode flattens out at a small multiple. Whether forward mode is ever the cheaper one at the smallest ``n`` depends on the machine and on each package's per-call overhead (here it is not, even at ``n = 2``). What does not depend on them is that reverse mode wins by a widening margin as ``n`` grows, which is why every deep-learning framework is built on it.
"""

# ╔═╡ 2b0a0e2c-f264-488b-af84-e016a29fee56
let
    s = cost_sweep
    plot(s.sizes, s.forward_cost; marker=:circle, label="forward mode (ForwardDiff)",
        xscale=:log10, yscale=:log10, xticks=(s.sizes, string.(s.sizes)), xlims=(1.4, 15_000), right_margin=8Plots.mm,
        title="Cost of a gradient, as a multiple of one evaluation (log–log)",
        xlabel="number of inputs n", ylabel="gradient time / function time", size=(800, 500), legend=:topleft)
    plot!(s.sizes, s.reverse_cost; marker=:square, label="reverse mode (Zygote)")
end

# ╔═╡ 0efb6ff4-5e61-4d02-b895-9dcd5a7357a6
(forward_cost = round.(cost_sweep.forward_cost; sigdigits=3), reverse_cost = round.(cost_sweep.reverse_cost; sigdigits=3))

# ╔═╡ baae5b7d-9bed-46a5-8bda-c2067f069cee
md"""
## 6. Exercises

### Basic

**Exercise 1.** Differentiate ``\tanh x = \dfrac{e^x - e^{-x}}{e^x + e^{-x}}``, written exactly that way as a Julia function, at ``x = 0.7`` with `dual_derivative`, with the tape and with Zygote. Compare with ``1 - \tanh^2 x``.

**Exercise 2.** For ``g(x, y) = x^2 y + e^y`` at ``(1, 0)``, compute the gradient by hand twice: in forward mode (two passes) and in reverse mode (one pass). Check with `dual_gradient`, the tape and Zygote.

### Intermediate

**Exercise 3.** The change to polar coordinates ``(r, \theta) \mapsto (r\cos\theta,\ r\sin\theta)`` has Jacobian determinant ``r``. Compute the Jacobian at ``(2, \pi/6)`` with `ForwardDiff.jacobian` and `Zygote.jacobian`, compare with the analytic matrix, and check the determinant.

**Exercise 4.** Train logistic regression by gradient descent with Zygote gradients: 200 points in two Gaussian clouds centred at ``\pm(1, 1)`` with unit variance, the mean log-loss, learning rate 0.5, 200 steps. Check that the loss decreases at every step, that Zygote's gradient equals the closed form ``X(\boldsymbol\sigma - \mathbf{y})/N``, and report the training accuracy.

### Advanced

**Exercise 5.** ``\operatorname{softplus}(x) = \log(1 + e^x)`` overflows for large ``x``. Write a stable version, ``\max(x, 0) + \log(1 + e^{-|x|})``, and give Zygote a custom rule for it (an `rrule`) using ``\operatorname{softplus}'(x) = \sigma(x)``. Compare values and gradients of the naive and stable versions at ``x = 1000`` and ``x = 0``.

**Exercise 6.** Nested derivatives. (a) Compute ``\dfrac{d^2}{dx^2} x^3`` at ``x = 2`` by applying `dual_derivative` twice. (b) Compute

```math
\frac{d}{dx}\left[\, x \cdot \frac{d}{dy}(x + y)\Big|_{y = 1} \right]_{x = 1}
```

by hand, then with `dual_derivative` nested, and with `ForwardDiff.derivative` nested. Explain the difference.
"""

# ╔═╡ 893c8bb0-334a-4a21-b399-adc3f12c8e7f
md"""
## 7. Solutions
"""

# ╔═╡ 954f2d36-f56c-425b-b460-3591ba46c7b7
md"""
### Solution 1

The derivative of ``\tanh`` is ``1 - \tanh^2 x``, so at ``x = 0.7`` it is ``1 - 0.6044^2 \approx 0.6347``. The function below uses `exp`, unary minus, `+`, `-` and `/`, all of which `Dual` and `TapeNode` support, so all three tools differentiate it unchanged and agree to rounding.
"""

# ╔═╡ bfe93fc8-8243-47aa-b348-b531a8f84886
let
    tanh_by_exp(x) = (exp(x) - exp(-x)) / (exp(x) + exp(-x))
    exact = 1 - tanh(0.7)^2

    from_duals = dual_derivative(tanh_by_exp, 0.7)
    x = TapeNode(0.7)
    backward!(tanh_by_exp(x))
    from_tape = x.grad
    from_zygote = Zygote.gradient(tanh_by_exp, 0.7)[1]

    @assert from_duals ≈ exact && from_tape ≈ exact && from_zygote ≈ exact
    (exact = exact, duals = from_duals, tape = from_tape, zygote = from_zygote)
end

# ╔═╡ a4df751a-6ae8-430c-bba5-5a37de8687a0
md"""
### Solution 2

Intermediates: ``u = x^2 = 1``, ``v = u\,y = 0``, ``w = e^y = 1``, ``g = v + w = 1``.

*Forward, seeding ``x``*: ``\dot u = 2x = 2``, ``\dot v = \dot u\, y + u\,\dot y = 0``, ``\dot w = 0``, so ``\partial g/\partial x = 0``. *Seeding ``y``*: ``\dot u = 0``, ``\dot v = u = 1``, ``\dot w = e^0 = 1``, so ``\partial g/\partial y = 2``.

*Reverse*: ``\bar g = 1`` gives ``\bar v = \bar w = 1``; then ``\bar u = \bar v\, y = 0`` and ``\bar y = \bar v\, u + \bar w\, e^y = 1 + 1 = 2``; finally ``\bar x = \bar u \cdot 2x = 0``. So ``\nabla g(1, 0) = (0, 2)``, from one pass.
"""

# ╔═╡ 4c5a59c4-bc64-464a-92c6-bf323dc4042b
let
    g(x, y) = x^2 * y + exp(y)
    from_duals = dual_gradient(v -> g(v[1], v[2]), [1.0, 0.0])

    x = TapeNode(1.0)
    y = TapeNode(0.0)
    backward!(g(x, y))
    from_tape = [x.grad, y.grad]
    from_zygote = collect(Zygote.gradient(g, 1.0, 0.0))

    @assert from_duals == from_tape == from_zygote == [0.0, 2.0]
    (duals = from_duals, tape = from_tape, zygote = from_zygote)
end

# ╔═╡ eceba3ee-f63a-48cb-97b4-8d43eb7b7ee5
md"""
### Solution 3

```math
J(r, \theta) = \begin{pmatrix} \cos\theta & -r\sin\theta \\ \sin\theta & r\cos\theta \end{pmatrix},
\qquad
\det J = r\cos^2\theta + r\sin^2\theta = r .
```

At ``(2, \pi/6)``: ``J = \begin{pmatrix} 0.8660 & -1 \\ 0.5 & 1.7321 \end{pmatrix}`` and ``\det J = 2``. This is the factor ``r`` in ``dx\,dy = r\,dr\,d\theta``. ForwardDiff builds ``J`` column by column (two forward passes, one per input), Zygote row by row (two backward passes, one per output); here the two shapes cost the same.
"""

# ╔═╡ 1ec32c69-073a-42e5-91d2-30575d7079de
let
    polar(v) = [v[1] * cos(v[2]), v[1] * sin(v[2])]
    r, θ = 2.0, π / 6
    analytic = [cos(θ) -r*sin(θ); sin(θ) r*cos(θ)]

    from_forward = ForwardDiff.jacobian(polar, [r, θ])
    from_reverse = Zygote.jacobian(polar, [r, θ])[1]
    @assert from_forward ≈ analytic && from_reverse ≈ analytic
    @assert det(from_forward) ≈ r
    (jacobian = from_forward, determinant = det(from_forward))
end

# ╔═╡ 0251bb03-f6ff-44fd-a7c0-e072f943b4a4
md"""
### Solution 4

With ``\mathbf{w}`` a weight vector and ``b`` a bias stacked as ``\boldsymbol\theta = (\mathbf{w}, b)``, and the features augmented with a row of ones, the mean log-loss is convex and its gradient is ``X(\boldsymbol\sigma - \mathbf{y})/N``, the same ``\mathbf{p} - \mathbf{y}`` pattern as softmax with two classes. With a learning rate this small relative to the curvature, gradient descent decreases the loss at every step. The two clouds overlap, so no line separates them perfectly: the best achievable accuracy is about 92%, and the trained model lands close to it (the exact figure depends on the random sample).
"""

# ╔═╡ 90724c21-6fcf-4f15-92a3-aa4398de954a
let
    rng = Xoshiro(61)
    N = 200
    labels = vcat(ones(N ÷ 2), zeros(N ÷ 2))
    centres = vcat(fill(1.0, N ÷ 2), fill(-1.0, N ÷ 2))
    features = vcat((centres .+ randn(rng, N))', (centres .+ randn(rng, N))')   # 2 × N
    X = vcat(features, ones(1, N))                                             # bias row

    log_loss(θ) = -sum(labels .* log.(sigmoid.(X' * θ)) .+ (1 .- labels) .* log.(1 .- sigmoid.(X' * θ))) / N

    θ = zeros(3)
    losses = [log_loss(θ)]
    for step in 1:200
        θ = θ .- 0.5 .* Zygote.gradient(log_loss, θ)[1]
        push!(losses, log_loss(θ))
    end

    @assert all(diff(losses) .< 0)
    @assert Zygote.gradient(log_loss, θ)[1] ≈ X * (sigmoid.(X' * θ) .- labels) ./ N
    accuracy = sum((sigmoid.(X' * θ) .> 0.5) .== (labels .== 1)) / N
    @assert accuracy > 0.8
    (initial_loss = losses[1], final_loss = losses[end], weights = θ, accuracy = accuracy)
end

# ╔═╡ 6a86c253-25f8-4339-bdc9-ffc0cbbe2af2
md"""
### Solution 5

At ``x = 1000``, ``e^{1000}`` overflows to `Inf`: the naive value is `Inf` and its derivative ``e^x / (1 + e^x)`` is `Inf / Inf`, which is `NaN`. The stable form never exponentiates a positive number. Zygote could differentiate it automatically, through `max`, `abs` and `log1p`, but the custom `rrule` hands it the derivative ``\sigma(x)`` directly: a single, well-conditioned expression, and no kink handling at ``x = 0``. An `rrule` returns the value and a *pullback*, a function that maps the adjoint of the output ``\bar y`` to the adjoints of the inputs. The first slot is for the function itself, which has no derivative (`NoTangent()`).

The rule must be defined before Zygote first differentiates the function. In Pluto that is guaranteed by placing function and rule in one cell, which every user of `stable_softplus` depends on.
"""

# ╔═╡ 24eb2397-2780-4ad2-ac0c-6b771ef56856
begin
    naive_softplus(x) = log(1 + exp(x))
    stable_softplus(x) = max(x, zero(x)) + log1p(exp(-abs(x)))

    function ChainRulesCore.rrule(::typeof(stable_softplus), x::Real)
        y = stable_softplus(x)
        softplus_pullback(ȳ) = (NoTangent(), ȳ * sigmoid(x))
        return y, softplus_pullback
    end
end

# ╔═╡ ad57257e-2f94-4631-91c7-f6231b84898c
let
    naive_at_1000 = (naive_softplus(1000.0), Zygote.gradient(naive_softplus, 1000.0)[1])
    stable_at_1000 = (stable_softplus(1000.0), Zygote.gradient(stable_softplus, 1000.0)[1])
    stable_at_0 = (stable_softplus(0.0), Zygote.gradient(stable_softplus, 0.0)[1])

    @assert isinf(naive_at_1000[1]) && isnan(naive_at_1000[2])
    @assert stable_at_1000 == (1000.0, 1.0)
    @assert stable_at_0[1] ≈ log(2) && stable_at_0[2] == 0.5
    @assert naive_softplus(0.5) ≈ stable_softplus(0.5)
    (naive_at_1000 = naive_at_1000, stable_at_1000 = stable_at_1000, stable_at_0 = stable_at_0)
end

# ╔═╡ 8f4ea930-b80d-4a3e-9d2d-2a20dd91fc20
md"""
### Solution 6

**(a)** `dual_derivative(t -> t^3, x)` evaluated at a dual number ``x = 2 + \varepsilon_1`` produces a dual number whose derivative part is ``\tfrac{d}{dx}3x^2 = 6x``; the outer `dual_derivative` extracts ``6 \cdot 2 = 12``. This works because `Dual{T}` accepts a `Dual` as its `T`.

**(b)** By hand: ``\tfrac{d}{dy}(x + y) = 1`` for every ``x``, so the bracket is ``x \cdot 1 = x`` and its derivative is **1**. Nested `dual_derivative` returns **2**. Inside, ``x`` is the outer dual number ``1 + \varepsilon_1`` and the inner seed is ``y = 1 + \varepsilon_2``, but our `Dual` has a single derivative slot, so it cannot tell ``\varepsilon_1`` from ``\varepsilon_2``. The inner sum gets derivative ``1 + 1 = 2``, counting the outer perturbation as if it belonged to ``y``. This is **perturbation confusion**. ForwardDiff avoids it by **tagging** each dual number with the derivative call that created it (a type parameter), so perturbations from different levels are different types and never mix. It returns the correct 1.
"""

# ╔═╡ a979bc1d-fe93-410f-99f2-53d18bf36d35
let
    second_derivative = dual_derivative(x -> dual_derivative(t -> t^3, x), 2.0)
    @assert second_derivative == 12.0

    naive_nested = dual_derivative(x -> x * dual_derivative(y -> x + y, 1.0), 1.0)
    tagged_nested = ForwardDiff.derivative(x -> x * ForwardDiff.derivative(y -> x + y, 1.0), 1.0)
    @assert naive_nested == 2.0       # wrong: perturbation confusion
    @assert tagged_nested == 1.0      # right
    (second_derivative = second_derivative, naive_nested = naive_nested, forwarddiff_nested = tagged_nested)
end

# ╔═╡ dd56e26b-7148-4a74-905a-1f0a6dfbe5aa
md"""
## 8. Conclusion

### Recap

- **Forward mode** carries a derivative alongside each value. With `Dual <: Real`, `convert` and two `promote_rule`s, generic Julia code (`x^3`, `2x`, `dot`, `sigmoid`) differentiates unchanged. Cost: one pass per input.
- **Reverse mode** records the computation and accumulates adjoints backwards. `TapeNode` rebuilds prerequisites 06's `Value` with the same dispatch tricks. Cost: one forward and one backward pass, a small multiple of the function, for any number of inputs, at the price of memory for the tape.
- **ForwardDiff** and **Zygote** reproduce every hand-derived gradient of prerequisites 04, 07 and 08, including the two-layer network's backward pass, and central differences confirm them to about ten digits.
- Measured: for a gradient of ``n`` inputs, forward mode's cost grows with ``n`` while reverse mode's stays flat; for one input and many outputs, forward mode is far faster.
- A custom `rrule` fixes a numerically poor derivative; tags keep nested forward-mode derivatives apart.

### Next

Gradients tell an optimizer where to go; the next notebooks need randomness. Notebook 04, *Monte Carlo with Distributions.jl*, treats probability distributions as Julia types, with methods for `rand`, `pdf`, `cdf`, `mean` and `quantile` chosen by dispatch. It samples from them, watches the law of large numbers and the central limit theorem happen, and writes a threaded Monte Carlo estimator that uses the loop-based, allocation-free style of notebook 02.
"""

# ╔═╡ Cell order:
# ╟─05c31062-d449-4f7e-91f2-c61804301a62
# ╟─ef3a313e-e640-4d42-a385-a8bf2e318d4c
# ╟─f283fb6d-ca3b-4146-9d06-2c0966c6e76b
# ╟─3d0878c9-bd07-4fc2-b0c4-335cf690ffc4
# ╟─e240c289-03c6-4eda-a5ab-2b6134a52ddf
# ╟─fe9099a6-741d-4612-b317-11335be308c1
# ╟─d9fc79c9-7e83-4cbf-b898-2a9f95ce28e9
# ╟─4946166c-d722-4d6a-9476-7ff6c356dc6d
# ╟─af52405e-fc3a-4eeb-9f77-92784b399d7d
# ╟─9aa00091-1099-4a29-bcc8-7343f71e7fe8
# ╟─e4f08981-e585-4f13-8abe-4f27e02bdf6e
# ╟─cab32193-1a7d-4372-87c2-f1162a7c88ed
# ╠═b6a89c62-92c5-491d-82a5-94355bbcac50
# ╠═99845502-5a72-4b9b-be12-94b80fd373aa
# ╟─e18dff46-2979-481c-86b3-31db27f30659
# ╠═919bde06-cfe3-49b8-b720-858f75d2f331
# ╠═75f03872-5a2f-48ab-8b84-3b8c83c42549
# ╠═54a4a1b6-6a99-4570-93ae-6e8eae1b63a0
# ╟─b79985fd-45cf-4d06-ba38-d2622aba3df6
# ╠═674ee515-c6de-4ac4-8994-67550bc67c0d
# ╠═da13e3c9-2ac9-414d-949a-6a2afe6aed1c
# ╠═d715d34b-d54d-4057-9df5-34e015febbcc
# ╟─494ab451-68f2-4fb0-80ca-7b1734d0cc6a
# ╠═403000e8-1230-4eb4-97db-e27175a18d3f
# ╟─4b800162-c9c5-4a91-87a5-e8375fdc99b0
# ╠═cf096d37-476f-4ad3-abb1-6957591d7561
# ╠═8401630c-3fc3-4c08-8b5a-48e797bdf534
# ╟─ec5d533f-ce73-4204-9ab3-3f9152e1326f
# ╠═322ef54c-9fcf-4c4a-b508-bc0e73ae84bd
# ╟─4228829c-7c7e-4cd5-a57e-79c36f770450
# ╠═2d4c152e-bc19-4a23-845e-8ef0afd1d35a
# ╟─7818bda5-aa6a-4101-8450-71c4e6ccc658
# ╠═72dc6796-758d-4048-9337-2d7f65117d34
# ╟─97e112df-13a4-4667-822c-b5ac28b8043a
# ╠═d61c2caf-6fc7-4460-b688-b497ebce8878
# ╟─bd81d423-2f4f-43ff-82d1-64f5b5966e64
# ╠═a729b4d6-99df-4bfe-82fb-7386a9ff0b7c
# ╟─fe2ed3a9-60db-49e0-9e18-9cfca676b1c9
# ╠═8593f9f0-092f-493c-b72a-aebaf23ffadf
# ╟─c17e210e-73df-49cc-955a-ae3f1f77947c
# ╠═acf4c39b-87a1-48fe-94c6-ab5132e46aab
# ╠═9d9daf52-f512-4a12-85d4-b25b94c59a4d
# ╠═07685da3-4db8-4fc9-8e30-085c102bd0a7
# ╟─d0be94b5-33fe-4011-bfc1-90d0760c2e5b
# ╠═99b9c5dd-036a-4be3-affe-bcde6fbf0490
# ╠═0b448794-024f-459b-bf8e-e5e3a4e24b58
# ╠═16daeaaa-ff95-46fc-b218-eeea7cc62a25
# ╟─89b3c2c6-2945-45ba-859e-7178e2c0f3c0
# ╠═baf3a2f4-7d82-4660-80d9-0ba37b1ead5c
# ╠═27f225b1-7945-422b-bc74-da3eb9c15406
# ╟─9aa354ea-0596-4582-96ea-8bb1ca9b0022
# ╠═b769da6c-f5a4-481f-bb3a-deccda907740
# ╠═81639c91-6e05-4d64-bc46-5d0bf1ff803c
# ╟─53672bd6-2263-4e37-992d-b59b60b48ce7
# ╟─435cef3b-1eab-4bf5-a10f-1040b786af5a
# ╠═b0af88ed-dde8-4685-adc3-cea0f4637928
# ╟─1b41ce86-d462-47d4-99d5-3af574ebaf01
# ╟─937f1f3b-20ef-4dc5-a7a0-9a9e74083843
# ╠═566dd776-af28-4f32-967f-b77801043c4b
# ╟─1d836b56-a5fd-47bd-aec8-7d8cbad81869
# ╠═2b0a0e2c-f264-488b-af84-e016a29fee56
# ╠═0efb6ff4-5e61-4d02-b895-9dcd5a7357a6
# ╟─baae5b7d-9bed-46a5-8bda-c2067f069cee
# ╟─893c8bb0-334a-4a21-b399-adc3f12c8e7f
# ╟─954f2d36-f56c-425b-b460-3591ba46c7b7
# ╠═bfe93fc8-8243-47aa-b348-b531a8f84886
# ╟─a4df751a-6ae8-430c-bba5-5a37de8687a0
# ╠═4c5a59c4-bc64-464a-92c6-bf323dc4042b
# ╟─eceba3ee-f63a-48cb-97b4-8d43eb7b7ee5
# ╠═1ec32c69-073a-42e5-91d2-30575d7079de
# ╟─0251bb03-f6ff-44fd-a7c0-e072f943b4a4
# ╠═90724c21-6fcf-4f15-92a3-aa4398de954a
# ╟─6a86c253-25f8-4339-bdc9-ffc0cbbe2af2
# ╠═24eb2397-2780-4ad2-ac0c-6b771ef56856
# ╠═ad57257e-2f94-4631-91c7-f6231b84898c
# ╟─8f4ea930-b80d-4a3e-9d2d-2a20dd91fc20
# ╠═a979bc1d-fe93-410f-99f2-53d18bf36d35
# ╟─dd56e26b-7148-4a74-905a-1f0a6dfbe5aa
