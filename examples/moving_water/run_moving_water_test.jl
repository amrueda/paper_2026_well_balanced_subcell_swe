# Steady-state errors of the moving water equilibria (subsonic, transonic, shock) for the
# different volume integrals.
#
# The exact (continuous) moving water steady state is used as initial condition. The
# discretizations are not exactly well-balanced for moving water, so the solution relaxes
# to a discrete steady state that differs from the continuous one by the discretization
# error. For each run, the table therefore lists
# - the deviation from the continuous steady state at the final time, i.e., the L1 error
#   (mean absolute nodal error) and the Linf error of `h`, `hv1` and `hv2` (the exact
#   `hv2` is zero, so its errors measure the loss of the 1D symmetry), and
# - the steady-state residual `max|u^{n+1} - u^n| / dt` of one additional SSPRK33 step
#   (including the limiter) from the final state, which shows whether the solution has
#   converged to a discrete steady state.
# The time integration is not shortened in the last step to hit `t_end` exactly; instead,
# it stops after the first full time step that reaches `t_end`. The blending factors of the
# limited schemes depend on `dt`, so their discrete steady state also depends on `dt`, and a
# shortened last step would push the solution away from it.
# The runs are repeated for several meshes to show that the deviation from the continuous
# steady state is a discretization error that decreases under mesh refinement.
#
# Usage from the repository root:
#   julia --project=. examples/moving_water/run_moving_water_test.jl
# or, in the REPL,
#   include(joinpath("examples", "moving_water", "run_moving_water_test.jl"))
# To change the parameters below, use, e.g.,
#   trixi_include(joinpath("examples", "moving_water", "run_moving_water_test.jl"),
#                 polydeg = 4, nelements_list = [64, 128])

using Trixi
using Printf

polydeg = 3
nelements_list = [32, 64, 128, 256] # multiples of 8, see `moving_water_setup.jl`
testcases = ["subsonic", "transonic", "shock"]
schemes = ["dg", "fv", "elementwise", "nodewise"]
t_end = 30.0
cfl = 0.5 # same as in the elixirs
output_dir = joinpath(@__DIR__, "out_moving_water_test_N$(polydeg)")

"""
    steady_state_errors(sol, initial_condition)

L1 (mean absolute nodal error, integrated with the LGL quadrature) and Linf errors of
`h`, `hv1` and `hv2` w.r.t. the continuous steady state given by `initial_condition`.
"""
function steady_state_errors(sol, initial_condition)
    semi = sol.prob.p
    mesh, equations, solver, cache = Trixi.mesh_equations_solver_cache(semi)
    u = Trixi.wrap_array(sol.u[end], semi)
    weights = solver.basis.weights
    l1 = zeros(3)
    linf = zeros(3)
    volume = 0.0
    for element in eachelement(solver, cache), j in eachnode(solver), i in eachnode(solver)
        x = Trixi.get_node_coords(cache.elements.node_coordinates, equations, solver,
                                  i, j, element)
        u_exact = initial_condition(x, sol.t[end], equations)
        dV = weights[i] * weights[j] / cache.elements.inverse_jacobian[i, j, element]
        for v in 1:3
            err = abs(u[v, i, j, element] - u_exact[v])
            l1[v] += err * dV
            linf[v] = max(linf[v], err)
        end
        volume += dV
    end
    return l1 ./ volume, linf
end

"""
    steady_state_residual(sol, scheme, cfl)

Perform one SSPRK33 step (including the limiter of `scheme`) from the final state of `sol`
and return `max|u^{n+1} - u^n| / dt` over `h` and `hv1`.
"""
function steady_state_residual(sol, scheme, cfl)
    semi = sol.prob.p
    t = sol.t[end]
    ode = semidiscretize(semi, (t, t + 1.0))
    stepsize_callback = StepsizeCallback(cfl = cfl)
    integrator = Trixi.init(ode,
                            Trixi.SimpleSSPRK33(stage_callbacks = stage_callbacks_for(scheme));
                            dt = 1.0, callback = CallbackSet(stepsize_callback))
    integrator.u .= sol.u[end]
    stepsize_callback.affect!(integrator) # recompute dt for the final state
    Trixi.step!(integrator)
    u_old = Trixi.wrap_array(sol.u[end], semi)
    u_new = Trixi.wrap_array(integrator.u, semi)
    return maximum(abs, u_new[1:2, :, :, :] .- u_old[1:2, :, :, :]) / integrator.dt
end

# Stop after the first full time step with `t >= t_end`, see above
stop_callback = Trixi.DiscreteCallback((u, t, integrator) -> t >= t_end,
                                       Trixi.terminate!;
                                       save_positions = (false, false))

results = Dict()
for testcase in testcases, nelements in nelements_list, scheme in schemes
    elixir = joinpath(@__DIR__, "elixir_shallowwater_moving_water_$(testcase).jl")
    run_dir = joinpath(output_dir, "$(testcase)_$(scheme)_K$(nelements)")
    try
        sol = trixi_include(elixir; scheme = scheme, polydeg = polydeg,
                            nelements = nelements, tspan = (0.0, 2 * t_end),
                            output_directory = run_dir, analysis_interval = 10000,
                            save_solution = TrivialCallback(),
                            stepsize_callback = CallbackSet(StepsizeCallback(cfl = cfl),
                                                            stop_callback))
        if sol.t[end] < t_end
            results[(testcase, nelements, scheme)] = nothing
            continue
        end
        # The elixir defines new methods (initial condition, limiter) while this loop is
        # running, so call the post-processing in the latest world age
        l1, linf = Base.invokelatest(steady_state_errors, sol,
                                     sol.prob.p.initial_condition)
        residual = Base.invokelatest(steady_state_residual, sol, scheme, cfl)
        results[(testcase, nelements, scheme)] = (; l1, linf, residual)
    catch err
        @warn "Run failed" testcase nelements scheme exception=err
        results[(testcase, nelements, scheme)] = nothing
    end
end

io = IOBuffer()
println(io, "Moving water steady states: deviation from the continuous steady state at ",
        "t = $t_end and steady-state residual, polydeg = $polydeg")
for testcase in testcases
    println(io, "\n", testcase)
    @printf(io, "%-12s %5s %11s %11s %11s %11s %11s %11s %11s\n", "scheme", "K",
            "L1 h", "Linf h", "L1 hv1", "Linf hv1", "L1 hv2", "Linf hv2", "residual")
    for scheme in schemes, nelements in nelements_list
        r = results[(testcase, nelements, scheme)]
        if r === nothing
            @printf(io, "%-12s %5d %11s\n", scheme, nelements, "failed")
        else
            @printf(io, "%-12s %5d %11.3e %11.3e %11.3e %11.3e %11.3e %11.3e %11.3e\n",
                    scheme, nelements, r.l1[1], r.linf[1], r.l1[2], r.linf[2], r.l1[3],
                    r.linf[3], r.residual)
        end
    end
end

table = String(take!(io))
println("\n", table)
mkpath(output_dir)
write(joinpath(output_dir, "summary.txt"), table)
