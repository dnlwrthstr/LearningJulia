# Run Pluto notebooks headlessly and report any cell that errors.
#
#     julia scripts/check_notebooks.jl notebooks/*.jl
#
# Each notebook is copied into a temporary directory first, so Pluto's package
# manager and file writes never touch the committed files. Exits with status 1
# if any cell in any notebook errored.

using Pluto

function check_notebook(session, path)
    scratch_dir = mktempdir()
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
    println("  ", length(notebook.cells), " cells, ", length(failed_cells), " errored")

    Pluto.SessionActions.shutdown(session, notebook)
    return isempty(failed_cells)
end

function main(paths)
    isempty(paths) && error("usage: julia scripts/check_notebooks.jl notebooks/*.jl")
    session = Pluto.ServerSession()
    results = [check_notebook(session, path) for path in paths]
    if all(results)
        println("All notebooks ran without errors.")
    else
        println("Some notebooks had errors.")
        exit(1)
    end
end

main(ARGS)
