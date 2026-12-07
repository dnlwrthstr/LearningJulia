# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this project is

A personal learning project: Julia, learned by porting mathematics the sibling repositories already built in numpy (`../LearningLinearAlgebra`, `../LearningCalculus`, `../LearningProbability`, `../LearningNeuralNetworks`, `../LearningMathFinance`). The deliverables are Pluto notebooks. There is no application code, build system, or test suite.

## Structure

- `notebooks/NN_topic.jl` — Pluto notebooks (plain Julia files with `# ╔═╡` cell markers). The curriculum is the table in `README.md`; keep its status line current.
- `scripts/check_notebooks.jl` — runs notebooks headlessly (on temporary copies) and reports errored cells.
- `GUIDELINES.md` — the authoritative spec for every notebook. Read it before creating or editing a notebook.

## Essentials

- Section order and series conventions follow GUIDELINES.md (title sentence "notebook N of 7 in the **Learning Julia** series", Prerequisites links to the mirrored sibling notebooks, a Next paragraph).
- Pluto rules: each global defined in exactly one cell; `begin … end` for multi-statement cells; `let … end` for exercises and solutions; a `struct` and its methods in one cell.
- LaTeX in `md"""…"""` uses ``` ``inline`` ``` and ```` ```math ```` blocks, never `$` (it interpolates). No literal `$` in prose.
- Seed every RNG with `Xoshiro(42)` and pass it explicitly; describe random results and timings as ranges and ratios, since Julia versions change random streams and machines change timings.
- Pluto embeds each notebook's package environment (Project and Manifest) in the `.jl` file the first time it runs; commit it.
- When writing a notebook by hand, give every cell a fresh UUID and list every cell exactly once in the `# ╔═╡ Cell order:` footer.

## Environment

Julia via juliaup; Pluto installed in the default environment. Open notebooks with `julia -e 'using Pluto; Pluto.run()'`. Verify with `julia scripts/check_notebooks.jl notebooks/*.jl`.
