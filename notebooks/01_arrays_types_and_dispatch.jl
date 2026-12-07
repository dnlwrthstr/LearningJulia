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

# ╔═╡ 75ab9a24-59a5-4987-af0b-85934d3839d3
md"""
# Arrays, Types and Multiple Dispatch

Every numpy notebook in the sibling repositories starts from the same three things: an array, a dtype, and a function applied to it. Julia has all three, but arranges them differently. Arrays are 1-based and stored column by column; every value has a type the compiler knows; and instead of methods belonging to objects, a function picks its implementation from the types of *all* its arguments. This notebook rebuilds the dot product, the matrix–vector product and a dense layer in Julia, then uses multiple dispatch to write a one-hot vector type that turns an embedding lookup into a plain column read.

It is the Julia companion of LearningLinearAlgebra's `02_vector_and_linear_transformation` notebooks and of LearningNeuralNetworks prerequisites notebooks 01–02, and notebook 1 of 7 in the **Learning Julia** series.
"""

# ╔═╡ cebde5ee-e295-44f3-95c3-6d0a630e8d8f
md"""
## 1. Introduction

### Why this matters

- The mathematics of a neural network or a portfolio is mostly linear algebra on arrays. Julia's arrays are where its speed and its surprises (for a numpy user) live: indexing from 1, column-major memory, and no separate "vectorized" world, since loops are already fast.
- **Types** are how Julia generates fast code: the compiler specializes every function for the concrete types it is called with. Writing *generic* code (for any `Real`, any `AbstractVector`) costs nothing and lets the same function run on `Float64`, exact `Rational`s, `BigFloat`s or dual numbers.
- **Multiple dispatch** is Julia's organizing idea. It replaces numpy's special cases (sparse matrices, masked arrays, `np.dot` vs `@`) with one rule: the most specific method for the argument types wins. Packages extend each other's functions this way, which is why a JuMP variable can flow through LinearAlgebra code.

### What you will be able to do

- Create and index vectors and matrices, and explain column-major storage and 1-based indexing.
- Read and use Julia's type hierarchy, and write a function that works for any number type.
- Use broadcasting (`f.(x)`, `.+`, `@.`) where numpy uses implicit vectorization.
- Define a new array type with a handful of methods and specialize existing functions (`dot`, `*`) for it.

### Prerequisites

- LearningLinearAlgebra: [the dot product](../../LearningLinearAlgebra/coursera/02_vector_and_linear_transformation/03_the_dot_product.ipynb), [the geometric dot product](../../LearningLinearAlgebra/coursera/02_vector_and_linear_transformation/04_geometric_dot_product.ipynb), [matrices as linear transformations](../../LearningLinearAlgebra/coursera/02_vector_and_linear_transformation/06_matrices_as_linear_transformations.ipynb), [matrix multiplication](../../LearningLinearAlgebra/coursera/02_vector_and_linear_transformation/08_matrix_multiplication.ipynb).
- LearningNeuralNetworks: [prerequisites 01, vectors and dot products](../../LearningNeuralNetworks/prerequisites/01_vectors_and_dot_products.ipynb), [prerequisites 02, matrix multiplication as transformation](../../LearningNeuralNetworks/prerequisites/02_matrix_multiplication_as_transformation.ipynb), and, for the sigmoid layer in section 4.5, [prerequisites 03, activation functions](../../LearningNeuralNetworks/prerequisites/03_activation_functions.ipynb).
"""

# ╔═╡ 05fea260-4716-47bf-8d2e-73c3f760afe2
md"""
## 2. Theory
"""

# ╔═╡ 78ccbd05-2ddc-4eef-96f4-b241bf66b623
md"""
### 2.1 Arrays: 1-based and column-major

A `Vector{T}` is a one-dimensional array with elements of type `T`; a `Matrix{T}` is two-dimensional. Both are aliases of `Array{T, N}` with `N = 1` and `N = 2`.

- **Indexing starts at 1**, as in mathematics: ``x_1`` is `x[1]`, and the last element is `x[end]`.
- **A vector is a column.** `[1, 2, 3]` is a `Vector` of length 3, and it behaves like a ``3 \times 1`` column in products. Its transpose (strictly, its adjoint) `x'` is a ``1 \times 3`` row, so `x' * y` is the scalar ``\mathbf{x}^\top \mathbf{y}``.
- **Matrices are stored column by column** (column-major, as in Fortran and MATLAB; numpy defaults to row-major). For an ``m \times n`` matrix the element ``A_{ij}`` sits at memory offset

```math
\text{offset}(i, j) = (i - 1) + (j - 1)\,m ,
```

so walking down a column touches consecutive memory, and walking along a row jumps by ``m`` elements each step. A matrix can also be indexed by that single **linear index** (offset + 1): `A[k]`.

Column-major order has a consequence for the whole series: Julia code puts **one sample per column** (features × samples), where numpy code puts one sample per row. A dense layer is `W * X` rather than `X @ W.T`.
"""

# ╔═╡ 333f6152-66ab-497f-9501-257e522524c5
md"""
### 2.2 Types

Every value has a **concrete type**: `1` is an `Int64`, `1.0` a `Float64`, `1//2` a `Rational{Int64}`. Concrete types sit at the leaves of a tree of **abstract types**:

```math
\texttt{Float64} <: \texttt{AbstractFloat} <: \texttt{Real} <: \texttt{Number} <: \texttt{Any}
```

(read `<:` as "is a subtype of"). Abstract types cannot be instantiated; they exist to be dispatched on.

- **Parametric types** carry type parameters: `Vector{Float64}`, `Matrix{Int64}`, `Rational{Int64}`. An array literal picks the narrowest element type that holds all its elements, *promoting* where needed: `[1, 2.5]` is a `Vector{Float64}`.
- **Integers are machine integers.** An `Int64` overflows silently, wrapping around, like a numpy `int64` and unlike a Python `int`.
- **Annotations are for dispatch, not speed.** `f(x::Real)` restricts which arguments `f` accepts; it does not make `f` faster. The compiler specializes `f` for every concrete type it meets anyway, so `f(x) = 2x` compiled for `Float64` is as fast as hand-written machine code.
"""

# ╔═╡ 935c00db-326d-47dd-82b6-74f264ea1b99
md"""
### 2.3 Broadcasting

numpy vectorizes implicitly: `np.exp(x)` applies to every element because `np.exp` was written to. In Julia, `exp(x)` on a vector is an error (or the *matrix* exponential, for a square matrix); applying a function elementwise is always explicit, with a dot:

- `f.(x)` applies any function `f`, including your own, to every element.
- `x .+ y`, `x .* y`, `x .^ 2` are the elementwise operators. Shapes broadcast as in numpy: a length-3 vector `.+` a ``3 \times 5`` matrix adds the vector to every column.
- Chained dots **fuse** into one loop with no temporary arrays: `sigmoid.(W * x .+ b)` computes `W * x` once and then makes a single elementwise pass.
- `@.` puts a dot on every call and operator in an expression: `@. 1 / (1 + exp(-z))`. Beware: it also dots `*`, so `@. W * x + b` would turn the matrix product into an elementwise one.

Because loops are compiled, broadcasting is a matter of readability, not speed: a hand-written loop is just as fast (notebook 02 measures this).
"""

# ╔═╡ c753c086-8c6f-4700-a6ce-27b69ccf68c9
md"""
### 2.4 Multiple dispatch

A Julia **function** is a name with a set of **methods**, one per combination of argument types it has been defined for. When the function is called, Julia picks the **most specific** method matching the types of *all* the arguments:

```julia
describe(x::Number)         = "a number"
describe(x::AbstractVector) = "a vector"
describe(x)                 = "something else"   # the fallback, for x::Any
```

Compare the object-oriented `x.describe()`, which looks only at `x`. Dispatching on all arguments is what makes the following possible: LinearAlgebra defines a generic `dot(x::AbstractVector, y::AbstractVector)` that loops over elements; anyone can add a method `dot(e::OneHot, v::AbstractVector)` for their own type, and every piece of code that calls `dot` (including LinearAlgebra's own) picks it up automatically.

A one-hot vector ``\mathbf{e}_k`` (all zeros except a 1 at position ``k``) shows why this matters. Mathematically,

```math
\mathbf{e}_k^\top \mathbf{v} = v_k ,
\qquad
E\,\mathbf{e}_k = \text{column } k \text{ of } E ,
```

so a generic dot product does ``n`` multiplications to compute what is really one lookup. The embedding layer of LearningNeuralNetworks' language models is exactly ``E\,\mathbf{e}_k``. A `OneHot` type that stores only ``k`` and the length, plus two methods, turns both operations into a direct read, without changing a line of the code that uses them.

When two methods are equally specific for a call, Julia does not guess: it raises an **ambiguity error** naming both, and you resolve it by adding a method for the exact combination (Exercise 5 meets one).
"""

# ╔═╡ 51464dc6-0120-4858-9145-d0d3e535ed42
md"""
### 2.5 Translation table

| numpy | Julia | Note |
|---|---|---|
| `np.array([1.0, 2.0])` | `[1.0, 2.0]` | a `Vector{Float64}` |
| `np.array([[1, 2], [3, 4]])` | `[1 2; 3 4]` | spaces separate columns, `;` rows |
| `x[0]`, `x[-1]` | `x[1]`, `x[end]` | 1-based |
| `A[i, :]`, `A[:, j]` | `A[i, :]`, `A[:, j]` | slices copy; `@view A[:, j]` does not |
| `x.dtype` | `eltype(x)` | `typeof(x)` gives the full array type |
| `A.shape` | `size(A)` | `size(A, 1)` is the number of rows |
| `np.arange(6).reshape(2, 3)` | `reshape(1:6, 2, 3)` | Julia fills **columns** first |
| `x @ y`, `np.dot(x, y)` | `dot(x, y)`, `x ⋅ y`, `x' * y` | `⋅` is typed `\cdot<Tab>`; needs `using LinearAlgebra` |
| `A @ x` | `A * x` | `*` is the matrix product |
| `A * B` (elementwise) | `A .* B` | every elementwise operation is dotted |
| `np.exp(x)` | `exp.(x)` | `exp(A)` is the matrix exponential |
| `np.linalg.norm(x)` | `norm(x)` | LinearAlgebra |
| `A.T` | `transpose(A)` or `A'` | `'` is the conjugate transpose |
| `X @ W.T + b` (rows = samples) | `W * X .+ b` (columns = samples) | follows column-major order |
| `np.random.default_rng(42)` | `Xoshiro(42)` | pass it to every random call: `randn(rng, 3)` |
"""

# ╔═╡ 99a47a9a-d8e9-4db0-bb68-fbca7b6a5c0f
md"""
## 3. Worked Examples

**Example 1: dot product, norms and angle.** Let ``\mathbf{x} = (1, 2, 3)`` and ``\mathbf{y} = (4, -1, 2)``.

```math
\mathbf{x}^\top\mathbf{y} = 1\cdot 4 + 2\cdot(-1) + 3\cdot 2 = 4 - 2 + 6 = 8
```

```math
\lVert\mathbf{x}\rVert = \sqrt{1 + 4 + 9} = \sqrt{14},
\qquad
\lVert\mathbf{y}\rVert = \sqrt{16 + 1 + 4} = \sqrt{21}
```

```math
\cos\theta = \frac{8}{\sqrt{14}\,\sqrt{21}} = \frac{8}{\sqrt{294}} \approx \frac{8}{17.146} \approx 0.4666,
\qquad
\theta \approx 62^\circ .
```

**Example 2: a matrix times a vector, and where its entries live.** Let

```math
A = \begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix},
\qquad
A \begin{pmatrix} 1 \\ 1 \end{pmatrix} = \begin{pmatrix} 1 + 2 \\ 3 + 4 \end{pmatrix} = \begin{pmatrix} 3 \\ 7 \end{pmatrix}.
```

In column-major order the memory holds the first column, then the second: ``(1, 3, 2, 4)``. The element ``A_{12} = 2`` has offset ``(1 - 1) + (2 - 1)\cdot 2 = 2``, so its linear index is 3: `A[3] == A[1, 2] == 2`. (In numpy's row-major order the memory would be ``(1, 2, 3, 4)``.)

**Example 3: an embedding lookup is a one-hot product.** Take the ``3 \times 5`` matrix whose columns are the embeddings of five tokens, filled column by column with ``1, 2, \dots, 15``:

```math
E = \begin{pmatrix} 1 & 4 & 7 & 10 & 13 \\ 2 & 5 & 8 & 11 & 14 \\ 3 & 6 & 9 & 12 & 15 \end{pmatrix},
\qquad
E\,\mathbf{e}_4 = 0\cdot\text{col}_1 + 0\cdot\text{col}_2 + 0\cdot\text{col}_3 + 1\cdot\text{col}_4 + 0\cdot\text{col}_5 = \begin{pmatrix} 10 \\ 11 \\ 12 \end{pmatrix}.
```

The product does 15 multiplications to read three numbers. Likewise ``\mathbf{e}_4^\top (1, 2, 3, 4, 5) = 4``.
"""

# ╔═╡ 5e2bd030-8bb2-4476-aa99-39c3109d2423
md"""
## 4. Julia Examples
"""

# ╔═╡ 6af4238e-4f96-4b62-b632-fb0855e8c4a7
md"""
### 4.1 Packages

`LinearAlgebra` and `Random` ship with Julia; `Plots` draws the figures and `PlutoUI` provides the slider in section 5.1 and the table of contents. The first run of the notebook downloads and precompiles them, which takes a few minutes; Pluto then records their versions inside this file.
"""

# ╔═╡ e36f9456-8f1e-4e29-aa64-d51dff086ca8
using LinearAlgebra, Random, Plots, PlutoUI

# ╔═╡ 530a2fc0-e3c8-43dd-8ea8-86d6bbbc7f49
TableOfContents()

# ╔═╡ b00cd915-aacf-4e24-be05-053903dba249
md"""
### 4.2 Vectors and the dot product

The vectors of worked example 1. A hand-written dot product is a plain loop; `eachindex(a, b)` iterates over the shared indices and throws a `DimensionMismatch` if the lengths differ. The accumulator starts at `zero(...)` of the product's type, so the function works for any element type, a point section 4.4 returns to.
"""

# ╔═╡ 87b70c38-9286-49ff-8a0e-e75cd4deb2fd
begin
    x = [1.0, 2.0, 3.0]
    y = [4.0, -1.0, 2.0]
end

# ╔═╡ 6de811c7-d89c-4d21-81a6-b1b7de5bf12c
function mydot(a::AbstractVector, b::AbstractVector)
    total = zero(eltype(a)) * zero(eltype(b))
    for i in eachindex(a, b)
        total += a[i] * b[i]
    end
    return total
end

# ╔═╡ 485fd090-5da0-4c57-9ba2-e419afd47d9a
md"""
Reproduce worked example 1: the loop, LinearAlgebra's `dot`, its operator form `⋅`, and the cosine and angle (`acosd` is the arccosine in degrees).
"""

# ╔═╡ 8c30546a-fe12-499a-add2-c16e16e00293
let
    @assert mydot(x, y) == 8.0
    @assert dot(x, y) == x ⋅ y == x' * y == 8.0
    @assert norm(x)^2 ≈ 14
    @assert norm(y)^2 ≈ 21

    cos_θ = dot(x, y) / (norm(x) * norm(y))
    @assert cos_θ ≈ 8 / sqrt(294)
    (cos_θ = cos_θ, angle_degrees = acosd(cos_θ))
end

# ╔═╡ fb3f89ce-2cbb-4118-b8b2-c3c2413c5e3a
md"""
### 4.3 Column-major storage

The matrix of worked example 2. `vec(A)` shows the elements in memory order, and linear indexing reads that order directly.
"""

# ╔═╡ be9dd273-26c9-473f-a73a-905a4da6ef54
A = [1 2; 3 4]

# ╔═╡ 58ef1c88-e612-482f-b43d-cdc8bf6a772f
let
    @assert vec(A) == [1, 3, 2, 4]          # memory order: first column, then second
    @assert A[3] == A[1, 2] == 2             # linear index 3 is row 1, column 2
    @assert A * [1, 1] == [3, 7]
    (memory_order = vec(A), strides = strides(A), linear_index_of_A12 = LinearIndices(A)[1, 2])
end

# ╔═╡ d7de1251-b288-43bd-ae34-1d5ee0622857
md"""
`strides(A) == (1, 2)`: one step in memory moves one row down, two steps move one column right. `reshape` fills columns first too, so the same call gives a different matrix than numpy's `np.arange(6).reshape(2, 3)`, which is `[[0, 1, 2], [3, 4, 5]]`:
"""

# ╔═╡ 177b75e1-f16b-4da2-b50b-8ad4b500cdab
collect(reshape(1:6, 2, 3))

# ╔═╡ 61e041dc-1d1c-401c-ba96-9bc362669fe0
md"""
### 4.4 Types and generic code

The types of some everyday values. Note how the array literals promote: one `Float64` makes the whole vector `Float64`.
"""

# ╔═╡ ddc02f8d-3e83-4b2c-8b6e-9478a2c57885
[
    "1" => typeof(1),
    "1.0" => typeof(1.0),
    "1//2" => typeof(1 // 2),
    "1 + 2im" => typeof(1 + 2im),
    "[1, 2]" => typeof([1, 2]),
    "[1, 2.5]" => typeof([1, 2.5]),
    "[1 2; 3 4]" => typeof([1 2; 3 4]),
]

# ╔═╡ ce3aed0c-a419-4ab5-9fea-370296089ba6
md"""
The chain of supertypes from section 2.2, and the check that `Float64` and `Rational` meet at `Real`:
"""

# ╔═╡ 1e95d0cf-3a66-44bc-9fdf-d70f126befb2
let
    @assert Float64 <: Real && Rational{Int} <: Real
    @assert !(Complex{Float64} <: Real)
    supertypes(Float64)
end

# ╔═╡ a43b4320-7ed0-42eb-910d-e645e0ccd6fb
md"""
`mydot` never mentions `Float64`, so it runs unchanged on integers, exact rationals and 256-bit `BigFloat`s; the compiler generates a separate specialized version for each. With rationals the answer is exact: ``\tfrac12 \cdot 3 + \tfrac13 \cdot 6 = \tfrac72``.
"""

# ╔═╡ 2d586827-5c17-4c41-be59-214c7bcd76b7
let
    @assert mydot([1, 2, 3], [4, -1, 2]) === 8                     # Int64 in, Int64 out
    @assert mydot([1 // 2, 1 // 3], [3 // 1, 6 // 1]) === 7 // 2    # exact
    @assert mydot(big.(x), big.(y)) == 8                            # BigFloat
    (
        int = mydot([1, 2, 3], [4, -1, 2]),
        rational = mydot([1 // 2, 1 // 3], [3 // 1, 6 // 1]),
        bigfloat = mydot(big.(x), big.(y)),
    )
end

# ╔═╡ 72c5b3ed-b035-4cc4-8c7e-cd245ebe4e0c
md"""
### 4.5 Broadcasting: a dense layer

The dense layer of LearningNeuralNetworks prerequisites 02–03, ``\mathbf{h} = \sigma(W\mathbf{x} + \mathbf{b})``, with three outputs and four inputs. `sigmoid` is written for one number; the dot in `sigmoid.(…)` applies it elementwise. The random generator is seeded and passed explicitly to every call.
"""

# ╔═╡ 4086f150-3e46-440b-bc77-092b7dc0fd83
sigmoid(z) = 1 / (1 + exp(-z))

# ╔═╡ 2f6aee9b-eff0-4e9f-b136-601ba4a6072a
begin
    layer_rng = Xoshiro(42)
    W = randn(layer_rng, 3, 4)       # 3 outputs × 4 inputs
    b = randn(layer_rng, 3)
    layer_input = randn(layer_rng, 4)
end;

# ╔═╡ 50313d85-fe6c-4710-88b2-004423e3a2ae
hidden = sigmoid.(W * layer_input .+ b)

# ╔═╡ 3c4d8e58-f084-46e7-ac74-a414fd4116e8
md"""
The same computation as two explicit loops, the way numpy would force you *not* to write it. In Julia this version is as fast as the broadcast one; it is just longer.
"""

# ╔═╡ 4bb58602-163b-426b-9a67-cc766f67f2f0
let
    looped = zeros(3)
    for i in 1:3
        z = b[i]
        for j in 1:4
            z += W[i, j] * layer_input[j]
        end
        looped[i] = sigmoid(z)
    end
    @assert looped ≈ hidden
    @assert all(0 .< hidden .< 1)
    looped
end

# ╔═╡ 9089c481-3871-436f-8434-32d78f59ebe8
md"""
### 4.6 Multiple dispatch

First the `describe` function of section 2.4: three methods, and each call picks the most specific one for its argument.
"""

# ╔═╡ e4eb0e4e-cb16-48d4-a2f2-bfa52279cc64
begin
    describe(value::Number) = "a number"
    describe(value::AbstractVector) = "a vector of length $(length(value))"
    describe(value::AbstractMatrix) = "a $(size(value, 1))×$(size(value, 2)) matrix"
    describe(value) = "something else"
end

# ╔═╡ 47ebb79f-13cc-413a-9f4d-f6c2188d5dfb
[describe(3.0), describe(x), describe(A), describe("text")]

# ╔═╡ 53e0015e-e249-497b-89c5-f9a2d643f474
md"""
Now the `OneHot` type. Declaring it a subtype of `AbstractVector{Bool}` and defining `size` and `getindex` is all the array interface needs: from those two methods it can be printed, iterated, `collect`ed, summed and multiplied by any generic code. The last two methods specialize `dot` and `*` so they read one element or one column instead of looping. (A type and all its methods go in one cell, so editing the type reruns everything that depends on it.)
"""

# ╔═╡ bc2bed54-7ab2-49a9-aaa3-8f62ef03bde7
begin
    """
        OneHot(index, length)

    The `index`-th standard basis vector of the given length, stored as two integers.
    """
    struct OneHot <: AbstractVector{Bool}
        index::Int
        length::Int
    end

    # The array interface: everything else is derived from these two.
    Base.size(e::OneHot) = (e.length,)
    function Base.getindex(e::OneHot, i::Int)
        @boundscheck checkbounds(e, i)
        return i == e.index
    end

    # Specializations: the generic methods would give the same results with a loop.
    LinearAlgebra.dot(e::OneHot, v::AbstractVector) = v[e.index]
    Base.:*(M::AbstractMatrix, e::OneHot) = M[:, e.index]
end

# ╔═╡ 74ecc273-06f2-44df-bf3e-96d57c35e60f
md"""
Worked example 3: the ``3 \times 5`` embedding matrix filled with ``1, \dots, 15`` (column by column, so `reshape` is exactly right) and the fourth token.
"""

# ╔═╡ be7ea862-b3da-4c24-90a7-0712bfb2bc9a
begin
    vocab_size = 5
    embedding_dim = 3
    E = reshape(collect(1.0:15.0), embedding_dim, vocab_size)   # one column per token
    token = OneHot(4, vocab_size)
end

# ╔═╡ 04025d0c-5e02-45c9-871d-96cdbebca9a7
md"""
The specialized and the generic computations agree. `collect(token)` turns the `OneHot` into an ordinary `Vector{Bool}`, which goes through LinearAlgebra's generic matrix–vector product; `@which` shows which method each call dispatches to.
"""

# ╔═╡ c5f04722-40b8-4656-b6d4-6fb79d5b290a
let
    dense_token = collect(token)            # an ordinary Vector{Bool}
    @assert dense_token == [false, false, false, true, false]
    @assert E * token == E * dense_token == E[:, 4] == [10.0, 11.0, 12.0]
    @assert dot(token, 1:5) == 4
    (specialized = (@which E * token), generic = (@which E * dense_token))
end

# ╔═╡ 74e00145-4459-48c9-91b8-ccc8da018f3c
md"""
## 5. Visualizations
"""

# ╔═╡ 66790828-525e-43ef-926f-68e318009f4c
md"""
### 5.1 A matrix is what it does to the basis vectors

The matrix ``T = R(\theta)\,\mathrm{diag}(2, 0.5)`` first stretches the plane by 2 along ``x`` and squeezes it by 0.5 along ``y``, then rotates it by ``\theta``. Its columns are the images of the basis vectors ``\mathbf{e}_1, \mathbf{e}_2`` (the arrows), and it maps the unit circle to an ellipse whose semi-axes are 2 and 0.5. Move the slider: the plot recomputes as you drag, because Pluto reruns every cell that depends on `θ_degrees`. The unit circle is stored as a ``2 \times 200`` matrix, one point per column, so `T * circle` transforms all points with a single product.
"""

# ╔═╡ 3184002c-7b44-4fcd-adae-04b22e659d9d
@bind θ_degrees Slider(0:5:360; default=30, show_value=true)

# ╔═╡ 0944fa62-50ee-4fa2-a697-d4809d7e0384
let
    θ = deg2rad(θ_degrees)
    rotation = [cos(θ) -sin(θ); sin(θ) cos(θ)]
    stretch = [2.0 0.0; 0.0 0.5]
    T = rotation * stretch

    angles = range(0, 2π; length=200)
    circle = [cos.(angles)'; sin.(angles)']   # 2 × 200, one point per column
    image = T * circle

    p = plot(circle[1, :], circle[2, :];
        label="unit circle", linestyle=:dash, color=:gray,
        title="T = rotation($(θ_degrees)°) × diag(2, 0.5)",
        xlabel="x₁", ylabel="x₂", aspect_ratio=:equal,
        xlims=(-2.5, 2.5), ylims=(-2.5, 2.5), size=(650, 600))
    plot!(p, image[1, :], image[2, :]; label="image of the circle", color=:black, linewidth=2)
    plot!(p, [0, T[1, 1]], [0, T[2, 1]]; arrow=true, color=:red, linewidth=2, label="T e₁ (column 1)")
    plot!(p, [0, T[1, 2]], [0, T[2, 2]]; arrow=true, color=:blue, linewidth=2, label="T e₂ (column 2)")
    p
end

# ╔═╡ 3c36f72b-2071-4104-8f84-43e75e4d39fa
md"""
### 5.2 Column-major order, drawn

Each cell of a ``4 \times 6`` matrix shows its linear index, the order of its element in memory. The numbers run down each column before moving right; in numpy's default layout they would run along each row. A loop whose inner index walks down a column reads memory in order, which is why Exercise 3 puts the column loop outside.
"""

# ╔═╡ 81464afd-d479-4ae5-9f92-28293609a2f4
let
    n_rows, n_cols = 4, 6
    linear = collect(LinearIndices((n_rows, n_cols)))

    p = heatmap(1:n_cols, 1:n_rows, linear;
        yflip=true, color=:viridis, colorbar_title="linear index",
        title="Column-major order: memory runs down each column",
        xlabel="column j", ylabel="row i", size=(800, 450), right_margin=6Plots.mm)
    labels = [(j, i, text(string(linear[i, j]), 11, linear[i, j] > 16 ? :black : :white))
              for i in 1:n_rows for j in 1:n_cols]
    annotate!(p, labels)
    p
end

# ╔═╡ 2838d24f-bb2c-484a-9147-dfecf656e1d9
md"""
## 6. Exercises

### Basic

**Exercise 1.** Compute the cosine similarity of ``\mathbf{u} = (1, 0, 1, 0)`` and ``\mathbf{w} = (1, 1, 1, 1)`` by hand, then in Julia using only `mydot` and `sqrt`. Check it against `dot` and `norm`, and give the angle.

**Exercise 2.** Predict the type of each expression before evaluating it: `[1, 2.5]`, `[1, true]`, `1//2 + 1`, `[1 2; 3 4] / 2`, `[1, "a"]`. Then predict the *value* of `2^62 + 2^62`.

### Intermediate

**Exercise 3.** Write `row_sums(M)` that returns the sum of each row of a matrix, with the loop over columns *outside* and the loop over rows inside. Explain why this order suits column-major storage, and check the result against `sum(M; dims=2)` on the ``3 \times 4`` matrix filled column by column with ``1, \dots, 12``.

**Exercise 4.** Apply the dense layer of section 4.5 to a whole batch: a ``4 \times 5`` matrix `X` whose columns are five inputs. Check that each column of the result equals the single-input computation, and that numpy's row-per-sample convention gives the transpose.

### Advanced

**Exercise 5.** Define `MyDiagonal{T} <: AbstractMatrix{T}` that stores only its diagonal. Implement `size` and `getindex`, then specialize `*` with a vector so the product costs ``n`` multiplications instead of ``n^2``. Check it against LinearAlgebra's `Diagonal` and the dense matrix. What happens when you multiply a `MyDiagonal` by a `OneHot`, and how do you fix it?

**Exercise 6.** Forward-mode automatic differentiation by dispatch. A **dual number** ``a + b\varepsilon`` with ``\varepsilon^2 = 0`` satisfies ``f(x + \varepsilon) = f(x) + f'(x)\,\varepsilon``. Define a `Dual` type with methods for `+`, `-`, `*` (including a number times a `Dual`) and `sin`, and use it to differentiate ``f(x) = x^3 - 2x + \sin x`` at ``x = 1.5``. Compare with the exact derivative and a central finite difference.
"""

# ╔═╡ 5a5ac8e3-8fb3-4f55-baeb-0e70cb91c49d
md"""
## 7. Solutions
"""

# ╔═╡ 53b6ca5f-2b11-4483-b8ba-35e346ab2115
md"""
### Solution 1

By hand: ``\mathbf{u}^\top\mathbf{w} = 2``, ``\lVert\mathbf{u}\rVert = \sqrt 2``, ``\lVert\mathbf{w}\rVert = 2``, so ``\cos\theta = 2 / (2\sqrt2) = 1/\sqrt2 \approx 0.7071`` and ``\theta = 45^\circ``. The norms come from `mydot(u, u)`, since ``\lVert\mathbf{u}\rVert^2 = \mathbf{u}^\top\mathbf{u}``.
"""

# ╔═╡ 278111d1-3c78-462b-b57e-5c5abe9f1c0b
let
    u = [1.0, 0.0, 1.0, 0.0]
    w = [1.0, 1.0, 1.0, 1.0]
    cos_by_hand = mydot(u, w) / (sqrt(mydot(u, u)) * sqrt(mydot(w, w)))
    @assert cos_by_hand ≈ 1 / sqrt(2)
    @assert cos_by_hand ≈ dot(u, w) / (norm(u) * norm(w))
    @assert acosd(cos_by_hand) ≈ 45
    (cosine = cos_by_hand, angle_degrees = acosd(cos_by_hand))
end

# ╔═╡ 7e421d92-76bf-4ae7-b970-fc17dc352cea
md"""
### Solution 2

- `[1, 2.5]` promotes to `Vector{Float64}`.
- `[1, true]` is a `Vector{Int64}`: `Bool` is a subtype of `Integer` and promotes to `Int64` (`true` becomes 1).
- `1//2 + 1` is the `Rational{Int64}` ``3/2``: integers promote to rationals, exactly.
- `[1 2; 3 4] / 2` is a `Matrix{Float64}`: `/` always returns floating point; integer division is `div` or `÷`.
- `[1, "a"]` has no common type narrower than `Any`, so it is a `Vector{Any}`, the slow, untyped case to avoid.
- `2^62 + 2^62` is ``2^{63}``, one more than `typemax(Int64)`, so it **wraps around** to `typemin(Int64)` ``= -2^{63}``, a large negative number. Use `big(2)^63` or floats when values can get that large.
"""

# ╔═╡ 7a426a43-d8fe-470b-b0e9-fde74622e83d
let
    @assert typeof([1, 2.5]) == Vector{Float64}
    @assert typeof([1, true]) == Vector{Int64}
    @assert 1 // 2 + 1 === 3 // 2
    @assert typeof([1 2; 3 4] / 2) == Matrix{Float64}
    @assert typeof([1, "a"]) == Vector{Any}
    @assert 2^62 + 2^62 == typemin(Int64) < 0
    (overflowed = 2^62 + 2^62, exact = big(2)^63)
end

# ╔═╡ e29e0e2c-ff18-44b3-9d71-85cff5a2e546
md"""
### Solution 3

The inner loop runs over rows ``i`` for a fixed column ``j``, so it reads `M[1, j], M[2, j], …`, which are consecutive in memory (section 5.2). The reversed order would jump ``m`` elements between reads. On a small matrix the difference is invisible; notebook 02 times it on a large one. The matrix is

```math
M = \begin{pmatrix} 1 & 4 & 7 & 10 \\ 2 & 5 & 8 & 11 \\ 3 & 6 & 9 & 12 \end{pmatrix},
```

with row sums ``22, 26, 30``.
"""

# ╔═╡ a0b19cc0-6172-4b53-9d5c-5fcf0b5b02cb
let
    function row_sums(M::AbstractMatrix)
        sums = zeros(eltype(M), size(M, 1))
        for j in axes(M, 2)          # outer loop: columns
            for i in axes(M, 1)      # inner loop: down one column, in memory order
                sums[i] += M[i, j]
            end
        end
        return sums
    end

    M = reshape(collect(1.0:12.0), 3, 4)
    @assert row_sums(M) == vec(sum(M; dims=2)) == [22.0, 26.0, 30.0]
    row_sums(M)
end

# ╔═╡ d3b37c00-05ba-4a9b-98b8-012bb90406e8
md"""
### Solution 4

`W * X` is ``3 \times 5``, one column of pre-activations per input, and `.+ b` broadcasts the length-3 bias across all five columns, exactly as a ``3 \times 1`` column would. In numpy's convention the batch is ``5 \times 4`` (rows are samples), the layer is `X @ W.T + b` and the result is ``5 \times 3``, the transpose of Julia's. `b'` is a ``1 \times 3`` row, which broadcasts down the rows.
"""

# ╔═╡ dbc20586-d463-4a94-870f-af2bc39db6a1
let
    batch_rng = Xoshiro(7)
    X = randn(batch_rng, 4, 5)           # 4 features × 5 samples
    H = sigmoid.(W * X .+ b)
    @assert size(H) == (3, 5)
    for k in axes(X, 2)
        @assert H[:, k] ≈ sigmoid.(W * X[:, k] .+ b)
    end
    # numpy's convention, rows as samples, gives the transpose
    @assert sigmoid.(X' * W' .+ b') ≈ H'
    H
end

# ╔═╡ 1503c845-9285-4956-ad4c-fde05a18a5ae
md"""
### Solution 5

As with `OneHot`, `size` and `getindex` make `MyDiagonal` a full `AbstractMatrix`: it prints, converts with `Matrix(D)`, and works with every generic routine. The specialized `*` multiplies the diagonal elementwise with the vector, ``n`` multiplications.

Multiplying a `MyDiagonal` by a `OneHot` is the interesting case. Two methods match: `*(D::MyDiagonal, v::AbstractVector)` (more specific in the first argument) and section 4.6's `*(M::AbstractMatrix, e::OneHot)` (more specific in the second). Neither is more specific in *both*, so Julia raises a `MethodError` saying the call is ambiguous instead of choosing arbitrarily. The fix is a third method for exactly `(MyDiagonal, OneHot)`; here it returns ``d_k \mathbf{e}_k``, the ``k``-th column of the diagonal matrix.
"""

# ╔═╡ f9c34e3f-a785-4b4c-9c18-2d0bf6e1634d
begin
    struct MyDiagonal{T} <: AbstractMatrix{T}
        diag::Vector{T}
    end

    Base.size(D::MyDiagonal) = (length(D.diag), length(D.diag))
    function Base.getindex(D::MyDiagonal{T}, i::Int, j::Int) where {T}
        @boundscheck checkbounds(D, i, j)
        return i == j ? D.diag[i] : zero(T)
    end

    Base.:*(D::MyDiagonal, v::AbstractVector) = D.diag .* v
    # resolves the ambiguity with *(::AbstractMatrix, ::OneHot)
    Base.:*(D::MyDiagonal, e::OneHot) = D.diag .* e
end

# ╔═╡ fcfe0e6b-5dd1-4034-97a3-b775a7be5d90
let
    d = [2.0, -1.0, 0.5]
    D = MyDiagonal(d)
    v = [1.0, 2.0, 3.0]
    @assert D * v == Diagonal(d) * v == Matrix(D) * v == [2.0, -2.0, 1.5]
    @assert Matrix(D) == Matrix(Diagonal(d))
    @assert D * OneHot(2, 3) == [0.0, -1.0, 0.0]
    (matrix = D, method_used = (@which D * v))
end

# ╔═╡ 5d22eeb3-78a3-448b-b027-7b375d4b5a67
md"""
### Solution 6

Writing ``x = a + b\varepsilon`` and dropping ``\varepsilon^2``:

```math
(a + b\varepsilon)(c + d\varepsilon) = ac + (ad + bc)\,\varepsilon,
\qquad
\sin(a + b\varepsilon) = \sin a + b\cos a\;\varepsilon ,
```

the product rule and the chain rule, carried along automatically. Evaluating ``f`` at ``x + 1\cdot\varepsilon`` therefore returns ``f'(x)`` in the ``\varepsilon`` part. The function `f` below is ordinary Julia code that knows nothing about `Dual`; dispatch picks the `Dual` methods for every `+`, `*` and `sin` inside it. This is how ForwardDiff.jl works, and notebook 03 builds on it.

The exact derivative is ``f'(x) = 3x^2 - 2 + \cos x``, so ``f'(1.5) = 6.75 - 2 + \cos 1.5 \approx 4.8207``. The dual number reproduces it to rounding error; the central difference with ``h = 10^{-5}`` agrees to about ten significant digits, limited by truncation and rounding.
"""

# ╔═╡ d2458fb9-89db-434b-aee8-6ef18dffdcd2
begin
    struct Dual
        value::Float64
        derivative::Float64
    end

    Base.:+(a::Dual, b::Dual) = Dual(a.value + b.value, a.derivative + b.derivative)
    Base.:-(a::Dual, b::Dual) = Dual(a.value - b.value, a.derivative - b.derivative)
    Base.:*(a::Dual, b::Dual) = Dual(a.value * b.value, a.derivative * b.value + a.value * b.derivative)
    Base.:*(c::Real, a::Dual) = Dual(c * a.value, c * a.derivative)
    Base.sin(a::Dual) = Dual(sin(a.value), cos(a.value) * a.derivative)

    forward_derivative(f, x::Real) = f(Dual(x, 1.0)).derivative
end

# ╔═╡ d3e3c97d-7a76-49b3-83b2-1636f75592de
let
    f(t) = t * t * t - 2t + sin(t)
    f_prime(t) = 3t^2 - 2 + cos(t)
    x0 = 1.5

    from_duals = forward_derivative(f, x0)
    h = 1e-5
    central_difference = (f(x0 + h) - f(x0 - h)) / (2h)

    @assert from_duals ≈ f_prime(x0)
    @assert abs(central_difference - f_prime(x0)) / abs(f_prime(x0)) < 1e-8
    (from_duals = from_duals, exact = f_prime(x0), central_difference = central_difference)
end

# ╔═╡ d278336f-a7bd-4c99-85d0-e62b1e7cb8e1
md"""
## 8. Conclusion

### Recap

- Julia arrays are 1-based and **column-major**: memory runs down each column, so Julia code puts one sample per column and writes a dense layer as `W * X .+ b`.
- Every value has a concrete type in a tree of abstract types; array literals promote to a common element type, and `Int64` arithmetic wraps on overflow.
- Type annotations are for dispatch, not speed: generic code like `mydot` is compiled separately for `Int`, `Rational`, `BigFloat` and dual numbers.
- Elementwise operations are explicit and fused: `f.(x)`, `.+`, `@.`.
- **Multiple dispatch** chooses a method from the types of all arguments. Two methods (`size`, `getindex`) make a new array type; two more (`dot`, `*`) make `OneHot` products free, and every existing caller benefits. Ambiguities are errors, resolved with a more specific method.
- Dispatch on a `Dual` type differentiates ordinary code: forward-mode automatic differentiation in a dozen lines.

### Next

This notebook claimed several times that a plain Julia loop is as fast as numpy's compiled C, and that column order matters for speed. Notebook 02, *Performance: Loops vs Vectorization*, measures those claims with BenchmarkTools: it looks at what the compiler generates, what makes a function **type-unstable** and slow, where allocations come from, and how in-place broadcasting (`.=`) removes them.
"""

# ╔═╡ Cell order:
# ╟─75ab9a24-59a5-4987-af0b-85934d3839d3
# ╟─cebde5ee-e295-44f3-95c3-6d0a630e8d8f
# ╟─05fea260-4716-47bf-8d2e-73c3f760afe2
# ╟─78ccbd05-2ddc-4eef-96f4-b241bf66b623
# ╟─333f6152-66ab-497f-9501-257e522524c5
# ╟─935c00db-326d-47dd-82b6-74f264ea1b99
# ╟─c753c086-8c6f-4700-a6ce-27b69ccf68c9
# ╟─51464dc6-0120-4858-9145-d0d3e535ed42
# ╟─99a47a9a-d8e9-4db0-bb68-fbca7b6a5c0f
# ╟─5e2bd030-8bb2-4476-aa99-39c3109d2423
# ╟─6af4238e-4f96-4b62-b632-fb0855e8c4a7
# ╠═e36f9456-8f1e-4e29-aa64-d51dff086ca8
# ╠═530a2fc0-e3c8-43dd-8ea8-86d6bbbc7f49
# ╟─b00cd915-aacf-4e24-be05-053903dba249
# ╠═87b70c38-9286-49ff-8a0e-e75cd4deb2fd
# ╠═6de811c7-d89c-4d21-81a6-b1b7de5bf12c
# ╟─485fd090-5da0-4c57-9ba2-e419afd47d9a
# ╠═8c30546a-fe12-499a-add2-c16e16e00293
# ╟─fb3f89ce-2cbb-4118-b8b2-c3c2413c5e3a
# ╠═be9dd273-26c9-473f-a73a-905a4da6ef54
# ╠═58ef1c88-e612-482f-b43d-cdc8bf6a772f
# ╟─d7de1251-b288-43bd-ae34-1d5ee0622857
# ╠═177b75e1-f16b-4da2-b50b-8ad4b500cdab
# ╟─61e041dc-1d1c-401c-ba96-9bc362669fe0
# ╠═ddc02f8d-3e83-4b2c-8b6e-9478a2c57885
# ╟─ce3aed0c-a419-4ab5-9fea-370296089ba6
# ╠═1e95d0cf-3a66-44bc-9fdf-d70f126befb2
# ╟─a43b4320-7ed0-42eb-910d-e645e0ccd6fb
# ╠═2d586827-5c17-4c41-be59-214c7bcd76b7
# ╟─72c5b3ed-b035-4cc4-8c7e-cd245ebe4e0c
# ╠═4086f150-3e46-440b-bc77-092b7dc0fd83
# ╠═2f6aee9b-eff0-4e9f-b136-601ba4a6072a
# ╠═50313d85-fe6c-4710-88b2-004423e3a2ae
# ╟─3c4d8e58-f084-46e7-ac74-a414fd4116e8
# ╠═4bb58602-163b-426b-9a67-cc766f67f2f0
# ╟─9089c481-3871-436f-8434-32d78f59ebe8
# ╠═e4eb0e4e-cb16-48d4-a2f2-bfa52279cc64
# ╠═47ebb79f-13cc-413a-9f4d-f6c2188d5dfb
# ╟─53e0015e-e249-497b-89c5-f9a2d643f474
# ╠═bc2bed54-7ab2-49a9-aaa3-8f62ef03bde7
# ╟─74ecc273-06f2-44df-bf3e-96d57c35e60f
# ╠═be7ea862-b3da-4c24-90a7-0712bfb2bc9a
# ╟─04025d0c-5e02-45c9-871d-96cdbebca9a7
# ╠═c5f04722-40b8-4656-b6d4-6fb79d5b290a
# ╟─74e00145-4459-48c9-91b8-ccc8da018f3c
# ╟─66790828-525e-43ef-926f-68e318009f4c
# ╠═3184002c-7b44-4fcd-adae-04b22e659d9d
# ╠═0944fa62-50ee-4fa2-a697-d4809d7e0384
# ╟─3c36f72b-2071-4104-8f84-43e75e4d39fa
# ╠═81464afd-d479-4ae5-9f92-28293609a2f4
# ╟─2838d24f-bb2c-484a-9147-dfecf656e1d9
# ╟─5a5ac8e3-8fb3-4f55-baeb-0e70cb91c49d
# ╟─53b6ca5f-2b11-4483-b8ba-35e346ab2115
# ╠═278111d1-3c78-462b-b57e-5c5abe9f1c0b
# ╟─7e421d92-76bf-4ae7-b970-fc17dc352cea
# ╠═7a426a43-d8fe-470b-b0e9-fde74622e83d
# ╟─e29e0e2c-ff18-44b3-9d71-85cff5a2e546
# ╠═a0b19cc0-6172-4b53-9d5c-5fcf0b5b02cb
# ╟─d3b37c00-05ba-4a9b-98b8-012bb90406e8
# ╠═dbc20586-d463-4a94-870f-af2bc39db6a1
# ╟─1503c845-9285-4956-ad4c-fde05a18a5ae
# ╠═f9c34e3f-a785-4b4c-9c18-2d0bf6e1634d
# ╠═fcfe0e6b-5dd1-4034-97a3-b775a7be5d90
# ╟─5d22eeb3-78a3-448b-b027-7b375d4b5a67
# ╠═d2458fb9-89db-434b-aee8-6ef18dffdcd2
# ╠═d3e3c97d-7a76-49b3-83b2-1636f75592de
# ╟─d278336f-a7bd-4c99-85d0-e62b1e7cb8e1
