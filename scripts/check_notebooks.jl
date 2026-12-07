# Run Pluto notebooks headlessly and report any cell that errors.
#
#     julia scripts/check_notebooks.jl notebooks/*.jl
#     julia scripts/check_notebooks.jl --show-outputs notebooks/02_*.jl
#
# With --show-outputs it also prints a short form of every code cell's output,
# for checking the prose against the numbers.
#
# Each notebook is copied into a temporary directory first, so Pluto's package
# manager and file writes never touch the committed files. Exits with status 1
# if any cell in any notebook errored.

using Pluto

function check_notebook(session, path; show_outputs=false)
    scratch_dir = mktempdir(; cleanup=false)   # kept, so saved plots can be inspected
    scratch_path = joinpath(scratch_dir, basename(path))
    cp(path, scratch_path)

    println("Running ", path, " …")
    notebook = Pluto.SessionActions.open(session, scratch_path; run_async=false)

    failed_cells = filter(cell -> cell.errored, notebook.cells)
    for cell in failed_cells
        first_line = first(split(cell.code, '\n'))
        println("  ERROR in cell starting with: ", first_line)
        body = cell.output.body
        message = body isa AbstractDict ? get(body, :msg, body) : body
        println("    ", message)
    end
    if show_outputs
        for cell in notebook.cells
            startswith(cell.code, "md\"") && continue
            println("  ── ", first(split(cell.code, '\n')))
            mime = string(cell.output.mime)
            if startswith(mime, "image/")
                extension = mime == "image/svg+xml" ? "svg" : last(split(mime, '/'))
                image_path = joinpath(scratch_dir, "cell_$(cell.cell_id).$(extension)")
                write(image_path, cell.output.body)
                println("     [", mime, "] saved to ", image_path)
            else
                println("     ", output_summary(cell.output.body))
            end
        end
    end
    println("  ", length(notebook.cells), " cells, ", length(failed_cells), " errored")

    Pluto.SessionActions.shutdown(session, notebook)
    return isempty(failed_cells)
end

# Pluto sends outputs as strings, or as nested Dicts for its tree views
# (tuples, arrays, structs). Flatten them to one readable line.
function output_summary(body; limit=600)
    flatten(x::AbstractString) = x
    flatten(x::AbstractDict) = join((flatten(v) for (k, v) in x if k in (:prefix, :elements, :key, :value) || k isa Integer), " ")
    flatten(x::Union{Tuple,AbstractVector}) = join((flatten(v) for v in x if !(v isa AbstractString && startswith(v, "text/") || v isa MIME)), " ")
    flatten(x) = string(x)
    text = replace(flatten(body), r"<[^>]*>" => "", r"\s+" => " ")
    return length(text) > limit ? first(text, limit) * " …" : text
end

function main(arguments)
    show_outputs = "--show-outputs" in arguments
    paths = filter(!=("--show-outputs"), arguments)
    isempty(paths) && error("usage: julia scripts/check_notebooks.jl notebooks/*.jl")
    session = Pluto.ServerSession()
    results = [check_notebook(session, path; show_outputs) for path in paths]
    if all(results)
        println("All notebooks ran without errors.")
    else
        println("Some notebooks had errors.")
        exit(1)
    end
end

main(ARGS)
