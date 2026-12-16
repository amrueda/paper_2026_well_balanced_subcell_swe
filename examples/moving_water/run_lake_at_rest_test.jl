# Well-balancedness test on the setup of the moving water test cases: lake at rest over the
# parabolic bump with pure DG and with random node-wise blending factors. Both have to
# preserve the lake at rest up to machine precision.
#
# Usage from the repository root:
#   julia --project=. examples/moving_water/run_lake_at_rest_test.jl
# or, in the REPL,
#   include(joinpath("examples", "moving_water", "run_lake_at_rest_test.jl"))
# To change the parameters below, use, e.g.,
#   trixi_include(joinpath("examples", "moving_water", "run_lake_at_rest_test.jl"),
#                 polydeg = 4, nelements = 64)
#

using Trixi
using DelimitedFiles
using Printf

elixir = joinpath(@__DIR__, "elixir_shallowwater_lake_at_rest_bump.jl")
polydeg = 3
nelements = 128
schemes = ["dg", "random"]
output_dir = joinpath(@__DIR__, "out_lake_at_rest_test_N$(polydeg)_K$(nelements)")

io = IOBuffer()
@printf(io, "%-8s %8s %14s %14s %14s %14s\n", "scheme", "t_end", "max|H-H0|",
        "max|hv1|", "max|hv2|", "max L2 err h")

for scheme in schemes
    run_dir = joinpath(output_dir, "out_$(scheme)")
    sol = trixi_include(elixir; scheme = scheme, polydeg = polydeg, nelements = nelements,
                        output_directory = run_dir)

    # Nodal errors at the final time
    u = Trixi.wrap_array(sol.u[end], sol.prob.p)
    H0 = sol.prob.p.equations.H0
    err_H = maximum(abs, u[1, :, :, :] .+ u[4, :, :, :] .- H0)
    err_hv1 = maximum(abs, u[2, :, :, :])
    err_hv2 = maximum(abs, u[3, :, :, :])

    # Maximum over time of the L2 error of h from `analysis.dat`
    header = split(lstrip(readline(joinpath(run_dir, "analysis.dat")), '#'))
    data = readdlm(joinpath(run_dir, "analysis.dat"), Float64;
                   comments = true, comment_char = '#')
    max_l2_h = maximum(abs, data[:, findfirst(==("l2_h1"), header)])

    @printf(io, "%-8s %8.2f %14.4e %14.4e %14.4e %14.4e\n", scheme, sol.t[end], err_H,
            err_hv1, err_hv2, max_l2_h)
end

table = String(take!(io))
println("\nLake at rest over the bump, polydeg = $polydeg, nelements = $nelements")
println(table)
write(joinpath(output_dir, "summary.txt"), table)
