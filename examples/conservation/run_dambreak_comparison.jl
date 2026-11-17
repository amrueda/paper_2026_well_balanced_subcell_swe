# Run Stoker's dam break (SWASHES Section 4.1.1) with pure DG, pure FV, element-wise
# blending and node-wise blending and compare
# - Shock position at the final time with the analytic one
# - Conservation errors over time.
#
# Usage from the repository root:
#   julia --project=. examples/conservation/run_dambreak_comparison.jl
# or, in the REPL,
#   include(joinpath("examples", "conservation", "run_dambreak_comparison.jl"))
# To change the parameters below, use, e.g.,
#   trixi_include(joinpath("examples", "conservation", "run_dambreak_comparison.jl"),
#                 polydeg = 4, nelements = 200)
#

using Trixi
using CairoMakie
using DelimitedFiles
using Printf
using LaTeXStrings

elixir = joinpath(@__DIR__, "elixir_shallowwater_dambreak.jl")
polydeg = 3
nelements = 2000
schemes = ["dg", "fv", "elementwise", "nodewise"]
output_dir = joinpath(@__DIR__, "comparison_N$(polydeg)_K$(nelements)")

###############################################################################
# Helper functions

"""
    read_analysis_dat(filename)

Read an `analysis.dat` file written by Trixi's `AnalysisCallback`.
Returns a `Dict` mapping column names (e.g., `"time"`, `"cons_h1_v1"`) to vectors.
"""
function read_analysis_dat(filename)
    header = split(lstrip(readline(filename), '#'))
    data = readdlm(filename, Float64; comments = true, comment_char = '#')
    return Dict(String(name) => data[:, k] for (k, name) in enumerate(header))
end

"""
    line_data(sol, semi)

Return the water height along the first row of nodes in y-direction as a named tuple
`(; x, h, x_plot, h_plot)`.
- `x`, `h`: the original node coordinates and values, sorted in x (duplicate interface
  nodes are kept).
- `x_plot`, `h_plot`: the DG polynomial of each element reinterpolated to `2 * polydeg + 1`
  equidistant points (i.e., twice the original polynomial degree) for a smoother
  representation in plots. The elements are separated by `NaN`, such that the
  discontinuities at the element interfaces are not bridged by lines.
"""
function line_data(sol, semi)
    u = Trixi.wrap_array(sol.u[end], semi)
    node_coordinates = semi.cache.elements.node_coordinates
    x_nodes = node_coordinates[1, :, 1, :] # (nnodes, nelements)
    h_nodes = u[1, :, 1, :]

    # Original nodal data
    x = vec(x_nodes)
    h = vec(h_nodes)
    p = sortperm(x)

    # Reinterpolation of each element to twice the polynomial degree
    nodes_in = semi.solver.basis.nodes
    polydeg_plot = 4 * (length(nodes_in) - 1)
    nodes_out = range(-1, 1, length = polydeg_plot + 1)
    vandermonde = Trixi.polynomial_interpolation_matrix(nodes_in, nodes_out)
    x_fine = vandermonde * x_nodes
    h_fine = vandermonde * h_nodes

    # Sort the elements in x and separate them by NaN
    element_order = sortperm(x_nodes[1, :])
    nan_row = fill(NaN, 1, size(x_fine, 2))
    x_plot = vec(vcat(x_fine, nan_row)[:, element_order])
    h_plot = vec(vcat(h_fine, nan_row)[:, element_order])

    return (; x = x[p], h = h[p], x_plot, h_plot)
end

# `shock_position` and `ShockPositionCallback` are defined in the elixir

###############################################################################
# Run all schemes

mkpath(output_dir)
run_dir(scheme) = joinpath(output_dir, "out_$(scheme)")
sols = Dict(scheme => trixi_include(elixir; scheme = scheme, polydeg = polydeg, nelements = nelements,
                                    output_directory = run_dir(scheme))
            for scheme in schemes)

###############################################################################
# Postprocessing

results = Dict{String, Any}()

for scheme in schemes
    sol = sols[scheme]
    semi = sol.prob.p

    # Shock position at the final time
    g = semi.equations.gravity
    _, _, x_C, cm = stoker_wave_positions(sol.t[end], g)
    h_m = cm^2 / g
    (; x, h, x_plot, h_plot) = line_data(sol, semi)
    x_shock = shock_position(x, h, 0.5 * (h_m + STOKER_HR))

    # Conservation errors from `analysis.dat`. Trixi writes |∫U - ∫U₀| / |Ω|.
    # The momentum is not constant for this problem: the wall pressure gives the exact
    # balance ∫hv dx = g/2 (h_l^2 - h_r^2) t (per unit width) as long as the waves have not
    # reached the walls. Hence, we report the deviation from this balance.
    analysis = read_analysis_dat(joinpath(run_dir(scheme), "analysis.dat"))
    t = analysis["time"]
    e_mom = STOKER_L .* analysis["cons_h1_v1"] .-
            0.5 * g * (STOKER_HL^2 - STOKER_HR^2) .* t
    e_mass = STOKER_L .* analysis["cons_h1"]

    # The initial condition is the analytic solution, so these are errors w.r.t. it
    l2_h = analysis["l2_h1"][end]
    linf_h = analysis["linf_h1"][end]

    # Shock position over time, written by the `ShockPositionCallback`
    shock = read_analysis_dat(joinpath(run_dir(scheme), "shock_position.dat"))

    results[scheme] = (; x, h, x_plot, h_plot, x_shock, x_C, l2_h, linf_h, t, e_mom, e_mass,
                       t_shock = shock["time"], x_shock_t = shock["x_shock"],
                       x_exact_t = shock["x_exact"], err_shock_t = shock["error"],
                       finished = sol.t[end] ≈ STOKER_T)
end

###############################################################################
# Summary table

g = equations.gravity # same for all runs
mom_scale = 0.5 * g * (STOKER_HL^2 - STOKER_HR^2) * STOKER_T # ∫hv dx at the final time

io = IOBuffer()
@printf(io, "%-12s %10s %10s %11s %15s %12s %12s %14s %14s %12s\n", "scheme", "x_shock",
        "x_C exact", "shock err", "max|shock err|", "L2 err h", "Linf err h", "max|e_mom|",
        "max|e_mom|/M(T)", "max|e_mass|")
rows = Any["scheme" "x_shock" "x_C" "shock_error" "max_abs_shock_error" "L2_error_h" "Linf_error_h" "max_abs_momentum_error" "max_rel_momentum_error" "max_abs_mass_error"]
for scheme in schemes
    r = results[scheme]
    max_mom = maximum(abs, r.e_mom)
    max_mass = maximum(abs, r.e_mass)
    max_shock = maximum(abs, r.err_shock_t)
    @printf(io, "%-12s %10.5f %10.5f %11.2e %15.4e %12.4e %12.4e %14.4e %14.4e %12.4e%s\n",
            scheme, r.x_shock, r.x_C, r.x_shock - r.x_C, max_shock, r.l2_h, r.linf_h,
            max_mom, max_mom / mom_scale, max_mass, r.finished ? "" : "  (did not finish)")
    global rows = vcat(rows,
                       [scheme r.x_shock r.x_C (r.x_shock - r.x_C) max_shock r.l2_h r.linf_h max_mom (max_mom / mom_scale) max_mass])
end
table = String(take!(io))
println("\nStoker dam break, polydeg = $polydeg, nelements = $nelements, ",
        "$(nelements * (polydeg + 1)) DOFs, T = $STOKER_T")
println(table)
write(joinpath(output_dir, "summary.txt"), table)
writedlm(joinpath(output_dir, "summary.csv"), rows, ',')

###############################################################################
# Figure 1: water height at the final time with the analytic solution

labels = Dict("dg" => "DG", "fv" => "FV", "elementwise" => "element-wise",
              "nodewise" => "node-wise")
x_exact = range(0, STOKER_L, length = 4001)
h_exact = [first(stoker_solution(xi, STOKER_T, g)) for xi in x_exact]

fig = Figure(size = (1100, 450))
ax1 = Axis(fig[1, 1], xlabel = "x (m)", ylabel = "water height (m)",
           title = "Stoker dam break, t = $STOKER_T s")
ax2 = Axis(fig[1, 2], xlabel = "x (m)", ylabel = "water height (m)", title = "zoom on shock")
legend_entries = Any[LineElement(color = :black, linewidth = 2)]
for ax in (ax1, ax2)
    lines!(ax, x_exact, h_exact, color = :black, linewidth = 2)
    for scheme in schemes
        r = results[scheme]
        # Reinterpolated polynomial as lines, original nodal values as markers
        color = Makie.wong_colors()[findfirst(==(scheme), schemes)]
        lines!(ax, r.x_plot, r.h_plot, color = color, linewidth = 1)
        scatter!(ax, r.x, r.h, color = color, markersize = 4)
        if ax === ax2
            # Legend entry combining line and marker
            push!(legend_entries, [LineElement(color = color, linewidth = 1),
                                   MarkerElement(color = color, marker = :circle,
                                                 markersize = 4)])
        end
    end
end
x_C = results[first(schemes)].x_C
xlims!(ax2, x_C - 0.2, x_C + 0.2)
axislegend(ax2, legend_entries, vcat("exact", [labels[s] for s in schemes]),
           position = :rt)
save(joinpath(output_dir, "stoker_waterheight.pdf"), fig)

###############################################################################
# Figure 2: momentum and mass errors over time
#   E_hv(t) = |∫hv dx - g/2 (h_l^2 - h_r^2) t|   (momentum balance with the wall pressure)
#   E_h(t)  = |∫h dx - ∫h_0 dx|                  (mass)

fig2 = Figure(size = (1100, 450))
ax3 = Axis(fig2[1, 1], xlabel = "t (s)",
           ylabel = L"\mathcal{E}^{hv}",
           yscale = log10, title = "momentum error")
ax4 = Axis(fig2[1, 2], xlabel = "t (s)", ylabel = L"\mathcal{E}^{h}",
           yscale = log10, title = "mass error")
floor_ = 1e-20 # to show exact zeros on the log scale
for scheme in schemes
    r = results[scheme]
    lines!(ax3, r.t, max.(abs.(r.e_mom), floor_), label = labels[scheme])
    lines!(ax4, r.t, max.(abs.(r.e_mass), floor_), label = labels[scheme])
end
# Same y-scale in both panels
linkyaxes!(ax3, ax4)
axislegend(ax4, position = :rt)
save(joinpath(output_dir, "stoker_conservation.pdf"), fig2)

###############################################################################
# Figure 3: shock position and its error over time

fig3 = Figure(size = (1100, 450))
ax5 = Axis(fig3[1, 1], xlabel = "t (s)", ylabel = "shock position (m)",
           title = "shock position")
ax6 = Axis(fig3[1, 2], xlabel = "t (s)", ylabel = L"|x_\mathrm{shock} - x_C|",
           yscale = log10, title = "shock position error")
t_exact = range(0, STOKER_T, length = 501)
lines!(ax5, t_exact, [stoker_wave_positions(ti, g)[3] for ti in t_exact],
       color = :black, linewidth = 2, label = "exact")
for scheme in schemes
    r = results[scheme]
    color = Makie.wong_colors()[findfirst(==(scheme), schemes)]
    lines!(ax5, r.t_shock, r.x_shock_t, color = color, label = labels[scheme])
    lines!(ax6, r.t_shock, max.(abs.(r.err_shock_t), floor_), color = color,
           label = labels[scheme])
end
# Mean node spacing as a reference for the resolution
hlines!(ax6, STOKER_L / (nelements * polydeg), color = :gray, linestyle = :dot,
       label = L"\Delta x / N")
axislegend(ax5, position = :lt)
axislegend(ax6, position = :rb)
save(joinpath(output_dir, "stoker_shock_position.pdf"), fig3)
