# GUIDELINES.md

The specification every notebook in this repository follows. Read it before creating or editing a notebook.

The repository teaches Julia by porting mathematics already learned in numpy in the sibling repositories (`../LearningLinearAlgebra`, `../LearningCalculus`, `../LearningProbability`, `../LearningNeuralNetworks`, `../LearningMathFinance`). The notebooks are [Pluto](https://plutojl.org) notebooks: plain `.jl` files in `notebooks/`, named `NN_topic.jl`.

These guidelines follow `../LearningNeuralNetworks/GUIDELINES.md`; the sections below say where Pluto and Julia change things.

---

## Golden Rule

Every notebook should help the learner **understand**, **see** and **apply** the concept, and every Julia idiom is tied back to the numpy code it replaces. The mathematics is not new; what is new is how Julia expresses it and why that matters.

---

## Teaching Style

### Tone

- Clear, structured, precise.
- Beginner-friendly in Julia, but assume the mathematics and numpy are known.
- Practical: every idea is computed, plotted or checked, not only stated.

### Explain in layers

For each topic:

1. Intuition, and the numpy version the reader already knows
2. The Julia concept, formally (types, methods, macros)
3. Worked examples, by hand
4. Julia implementation
5. Visual explanation
6. Exercises with solutions
7. Summary

### Build on what came before

Refer to earlier material explicitly and specifically: "notebook 01's `OneHot` type", "LearningNeuralNetworks prerequisites notebook 06's `Value` class", "LearningMathFinance module 04, notebook 03". A reader should always be able to follow a reference to the exact place.

---

## Notebook Structure

Every notebook has these sections, in this order, with these numbered headings. In Pluto each section heading is its own markdown cell.

### Title cell

`# Title`, a paragraph describing what the notebook builds and why, and a closing sentence:

"It is the Julia companion of <the notebooks it mirrors> and notebook N of 7 in the **Learning Julia** series."

### 1. Introduction

- **Why this matters** — why the topic matters, and what Julia changes about it.
- **What you will be able to do** — concrete skills.
- **Prerequisites** — links to the earlier notebooks of this series and to the specific sibling-repository notebooks being mirrored, as relative links (`../../LearningLinearAlgebra/coursera/02_vector_and_linear_transformation/03_the_dot_product.ipynb`). Link a specific folder or notebook, never a whole course.

### 2. Theory

Markdown with LaTeX, in numbered subsections (2.1, 2.2, …). End with a **translation table** from numpy (or PyTorch) to Julia for everything the notebook uses.

### 3. Worked Examples

Small numerical examples computed step by step, by hand, with every number shown. Section 4 reproduces them in code with `@assert`.

### 4. Julia Examples

Numbered subsections (4.1, 4.2, …), each a markdown cell saying what the code does and why, followed by the code. The packages cell comes first.

### 5. Visualizations

Numbered subsections, each with a markdown cell that says what the plot shows and what to look for. Use a PlutoUI slider where exploring a parameter is the point.

### 6. Exercises

Six exercises in three levels, two each:

- **Basic** — direct application.
- **Intermediate** — multi-step reasoning.
- **Advanced** — interpretation, proof, or building something new.

### 7. Solutions

A full solution for every exercise: an explanation in markdown, followed by the code that confirms it. Never a heading followed only by code.

### 8. Conclusion

- **Recap** — the key results as a short bullet list.
- **Next** — a closing paragraph hinting at the following notebook's topic.

(Concept sheets, as in the sibling repositories, are not part of this series yet.)

---

## Pluto Rules

- **One definition per variable.** A global name can be assigned in only one cell; Pluto refuses a second. Put scratch work, exercises and solutions in `let … end` blocks so their names stay local.
- **One expression per cell.** Group several statements with `begin … end`.
- **A type and its methods live in one cell.** Define a `struct` together with its methods in one `begin … end` block, so redefining the type reruns everything that depends on it.
- **No mutation of a global from another cell.** Pluto cannot track it, and reactivity breaks silently.
- **Hide setup output** where it is noise, by ending the cell with `;` or `nothing`.
- **Packages.** Load all packages in one `using` cell near the top of section 4. Pluto's package manager records exact versions inside the notebook file the first time it runs; commit that embedded environment.

---

## Markdown and LaTeX in `md"""…"""`

Julia's `md` strings interpolate `$name` and `$(expr)`, so `$` is not safe for LaTeX:

- Inline math uses double backticks: ``` ``\mathbf{x}^\top \mathbf{y}`` ```.
- Display math uses a `math` code block:

  ````markdown
  ```math
  \cos\theta = \frac{\mathbf{x}^\top\mathbf{y}}{\lVert\mathbf{x}\rVert\,\lVert\mathbf{y}\rVert}
  ```
  ````

- Never write a literal `$` in prose. Write currency amounts as code spans (`` `CHF 1,000` ``) and keep currency symbols out of formulas.
- Use code spans for code, types and shapes: `Vector{Float64}`, `(n, m)`.
- Use headings generously, numbered as above; use bullet lists; keep paragraphs short.

---

## Checking

A notebook does not only state a result; it checks it.

- **Against numpy.** Where a notebook ports a numpy computation, reproduce at least one of its deterministic numbers (a closed-form result, a worked example) and say which notebook it comes from.
- **Gradients.** Every derivative, whether from dual numbers, Zygote or a hand-written backward pass, is compared against central finite differences (relative error) or a second implementation.
- **Worked examples.** The numbers in section 3 are reproduced by code in section 4 with `@assert`.
- **Bounds and identities.** When the theory promises an inequality or identity, check it numerically.

---

## Prose That Matches the Outputs

Every number and claim in the prose must agree with what the code shows.

- Julia's default random number stream may change between Julia versions. Seed every generator explicitly (`rng = Xoshiro(42)`) and pass `rng` to every random call, but still describe random results as patterns and ranges, not exact digits.
- Benchmarks: time with BenchmarkTools (`@btime`, `@benchmark`), which warms up and repeats, and describe ratios and trends ("roughly as fast as numpy", "tens of times faster than the type-unstable version"), never one run's microseconds.
- The first call of any function includes compilation. Say so whenever a timing or a "this is slow" observation might be about compile time.
- Quote exact numbers only where they are deterministic: closed forms, exact rational arithmetic, worked examples.

---

## Code Rules

- Readable names; comments sparingly but clearly; no dense one-liners.
- Write generic code (`AbstractVector`, `Real`) unless a concrete type is the point being made.
- Prefer a plain loop when it is clearer; in Julia it is also fast. Use broadcasting (`f.(x)`, `.+`, `@.`) when it reads like the mathematics.
- Unicode names (`θ`, `σ`, `μ`) are fine where they match the formulas; always give an ASCII alternative in the text the first time (`\theta<Tab>`).
- Use `x ⋅ y` or `dot(x, y)` from `LinearAlgebra`, not `sum(x .* y)`, unless the notebook is building the dot product by hand.

Good:

```julia
x = range(-5, 5; length=400)
y = x .^ 2
```

Avoid:

```julia
a=range(-5,5,length=400);b=a.^2
```

---

## Visualization Rules

Use Plots.jl (GR backend, the default).

- A readable size (`size=(800, 500)`)
- A title and axis labels
- A grid where it helps reading values (on by default)
- A legend whenever there is more than one series; `legend=false` otherwise
- `aspect_ratio=:equal` for anything geometric
- If an axis does not start at zero, say so in the title or the text

Template:

```julia
plot(x, y; label="f(x)", title="Function Plot", xlabel="x", ylabel="y", size=(800, 500))
```

---

## Quality Checklist

Before finishing:

- `julia scripts/check_notebooks.jl notebooks/NN_*.jl` reports no errored cell.
- The notebook opens in Pluto; markdown and math render.
- No literal `$` in prose; no `$` LaTeX in `md` strings.
- Every number and claim in the prose matches the outputs.
- Every derivative and ported computation is checked as described in *Checking*.
- Every internal reference and every link points to the right place.
- The title sentence, the Prerequisites list and the Next paragraph follow the conventions above.
- Every solution has explanatory prose.
- The README's curriculum table and status are up to date.
