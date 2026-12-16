# 1D slice plot of the moving water steady states: node-wise vs. element-wise limiting.
#
# For each test case (subsonic, transonic, shock) the elixir is run with node-wise and with
# element-wise blending until `t_end`. The final solution is extracted along the center line
# y = L_y / 2 of the strip (the solution is interpolated in y with the DG polynomial of each
# element) and compared to the continuous steady state, i.e., the initial condition. The
# figure shows the total water height H = h + b and the bottom topography b over x, with
# one column per scheme and one row per test case.
#
# As in `run_moving_water_test.jl`, the time integration stops after the first full time
# step with `t >= t_end` and is not shortened to hit `t_end` exactly.
#
# The slice data are written to `output_dir` as plain text files. If they already exist the
# simulations are skipped and only the figure is created; set `rerun = true` to recompute.
#
# Usage from the repository root:
#   julia --project=. examples/moving_water/plot_moving_water_slice.jl
# or, in the REPL,
#   include(joinpath("examples", "moving_water", "plot_moving_water_slice.jl"))
# To change the parameters below, use, e.g.,
#   trixi_include(joinpath("examples", "moving_water", "plot_moving_water_slice.jl"),
#                 testcases = ["subsonic"], nelements = 32, rerun = true)

using Trixi
using CairoMakie
using DelimitedFiles

polydeg = 3
nelements = 128 # multiple of 8, see `moving_water_setup.jl`
testcases = ["subsonic", "transonic", "shock"]
schemes = ["nodewise", "elementwise"]
t_end = 30.0
cfl = 0.5 # same as in the elixirs
rerun = false
output_dir = joinpath(@__DIR__, "out_moving_water_slice_N$(polydeg)_K$(nelements)")
figure_file = joinpath(@__DIR__, "moving_water_slice_N$(polydeg)_K$(nelements).pdf")

scheme_labels = Dict("nodewise" => "Node-wise limiting",
                     "elementwise" => "Element-wise limiting")

slice_file(testcase, scheme) = joinpath(output_dir, "slice_$(testcase)_$(scheme).txt")
reference_file(testcase) = joinpath(output_dir, "reference_$(testcase).txt")

"""
    centerline_slice(u_ode, semi)

Return a matrix with the columns `element, x, H, b, hv1, hv2` along the center line of the
strip, sorted by `x`. The solution is interpolated from the LGL nodes in y-direction to the
center of the (single) element in y-direction.
"""
function centerline_slice(u_ode, semi)
    mesh, equations, solver, cache = Trixi.mesh_equations_solver_cache(semi)
    u = Trixi.wrap_array(u_ode, semi)
    nodes = solver.basis.nodes
    # Interpolation weights from the nodes in y-direction to the reference coordinate 0
    l = Trixi.lagrange_interpolating_polynomials(0.0, nodes,
                                                 Trixi.barycentric_weights(nodes))
    rows = Vector{Vector{Float64}}()
    for element in eachelement(solver, cache), i in eachnode(solver)
        x = sum(l[j] * cache.elements.node_coordinates[1, i, j, element]
                for j in eachnode(solver))
        u_slice = sum(l[j] * Trixi.get_node_vars(u, equations, solver, i, j, element)
                      for j in eachnode(solver))
        h, hv1, hv2, b = u_slice
        push!(rows, [element, x, h + b, b, hv1, hv2])
    end
    # The elements of the P4estMesh are not necessarily ordered along x
    sort!(rows, by = r -> (r[2], r[1]))
    return permutedims(reduce(hcat, rows))
end

###############################################################################
# Run the simulations and store the slices

# Stop after the first full time step with `t >= t_end`, see above
stop_callback = Trixi.DiscreteCallback((u, t, integrator) -> t >= t_end,
                                       Trixi.terminate!;
                                       save_positions = (false, false))

mkpath(output_dir)
for testcase in testcases, scheme in schemes
    isfile(slice_file(testcase, scheme)) && !rerun && continue

    elixir = joinpath(@__DIR__, "elixir_shallowwater_moving_water_$(testcase).jl")
    sol = trixi_include(elixir; scheme = scheme, polydeg = polydeg,
                        nelements = nelements, tspan = (0.0, 2 * t_end),
                        output_directory = joinpath(output_dir, "$(testcase)_$(scheme)"),
                        analysis_interval = 10000,
                        save_solution = TrivialCallback(),
                        stepsize_callback = CallbackSet(StepsizeCallback(cfl = cfl),
                                                        stop_callback))
    sol.t[end] < t_end && error("$testcase / $scheme stopped early at t = $(sol.t[end])")

    data = centerline_slice(sol.u[end], sol.prob.p)
    open(slice_file(testcase, scheme), "w") do io
        println(io, "# $testcase, $scheme, polydeg = $polydeg, nelements = $nelements, ",
                "t = $(sol.t[end])")
        println(io, "# element x H b hv1 hv2")
        writedlm(io, data)
    end

    # Reference solution: continuous steady state (= initial condition) on a fine grid
    initial_condition = sol.prob.p.initial_condition
    equations = sol.prob.p.equations
    x_ref = collect(range(0.0, MOVING_WATER_L, length = 4001))
    # Resolve the jump of the standing shock
    isdefined(Main, :MOVING_WATER_X_SHOCK) && testcase == "shock" &&
        append!(x_ref, MOVING_WATER_X_SHOCK .+ (-1e-10, 1e-10))
    sort!(x_ref)
    ref = map(x_ref) do x
        u = Base.invokelatest(initial_condition, SVector(x, 0.0), 0.0, equations)
        [x, u[1] + u[4], u[4]]
    end
    open(reference_file(testcase), "w") do io
        println(io, "# $testcase, continuous steady state")
        println(io, "# x H b")
        writedlm(io, permutedims(reduce(hcat, ref)))
    end
end

###############################################################################
# Plot

set_theme!(theme_latexfonts())

# Insert NaN between elements so that the lines are not connected across element
# interfaces, which makes jumps at the interfaces visible
function split_elements(data, col)
    x = Float64[]
    y = Float64[]
    for k in axes(data, 1)
        if k > 1 && data[k, 1] != data[k - 1, 1]
            push!(x, NaN)
            push!(y, NaN)
        end
        push!(x, data[k, 2])
        push!(y, data[k, col])
    end
    return x, y
end

fig = Figure(size = (350 * length(schemes), 260 * length(testcases)))
for (row, testcase) in enumerate(testcases)
    ref = readdlm(reference_file(testcase), comments = true)
    ax_row = Axis[]
    for (col, scheme) in enumerate(schemes)
        data = readdlm(slice_file(testcase, scheme), comments = true)
        ax = Axis(fig[row, col],
                  title = row == 1 ? scheme_labels[scheme] : "",
                  xlabel = row == length(testcases) ? L"x" : "",
                  ylabel = col == 1 ? "$(testcase)" : "",
                  limits = ((0.0, MOVING_WATER_L), nothing))
        push!(ax_row, ax)

        band!(ax, ref[:, 1], zero(ref[:, 3]), ref[:, 3], color = (:sienna, 0.3))
        lines!(ax, ref[:, 1], ref[:, 3], color = :sienna, linewidth = 1.5,
               label = L"b")
        lines!(ax, ref[:, 1], ref[:, 2], color = :black, linewidth = 1.5,
               linestyle = :dash, label = L"H = h + b \textrm{ (reference)}")
        x, H = split_elements(data, 3)
        lines!(ax, x, H, color = :blue, linewidth = 1.5, label = L"H = h + b")

        row == 1 && col == length(schemes) &&
            axislegend(ax, position = :rc, framevisible = false, labelsize = 11)
    end
    linkyaxes!(ax_row...)
    for ax in ax_row[2:end]
        hideydecorations!(ax, grid = false)
    end
end

save(figure_file, fig)
println("Saved figure to ", figure_file)
fig
