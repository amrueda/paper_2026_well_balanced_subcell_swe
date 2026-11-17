using OrdinaryDiffEqSSPRK
using Trixi
using TrixiShallowWater
using Random

include("constant_limiter.jl")
include("../well_balanced/random_limiter.jl")

###############################################################################
# Stoker's dam break on a wet domain without friction, following the setup of
#
# - O. Delestre, C. Lucas, P.-A. Ksinant, F. Darboux, C. Laguerre, T.N.T. Vo,
#   F. James, S. Cordier (2013)
#   SWASHES: a compilation of shallow water analytic solutions for hydraulic
#   and environmental studies, Section 4.1.1
#   [DOI: 10.1002/fld.3741](https://doi.org/10.1002/fld.3741)
#
#
# Subcell limiting is currently only available in 2D. Therefore, the 1D problem is computed on a strip
# [0, L] x [0, L / nelements] with one element in y-direction and periodic boundaries
# in y.
#
# The parameter `scheme` selects the volume integral:
# - `"dg"`          pure DGSEM flux differencing (α = 1)
# - `"fv"`          pure first-order LGL subcell FV (α = 0)
# - `"elementwise"` element-wise blending (maximum node-wise blending factor per element)
# - `"nodewise"`    node-wise blending
#
# Change it with, e.g.,
#   trixi_include("elixir_shallowwater_dambreak.jl", scheme = "fv")
#

###############################################################################
# Semidiscretization of the multilayer shallow water equations with one layer
# to fallback to be the standard shallow water equations

equations = ShallowWaterMultiLayerEquations2D(gravity = 9.81, H0 = 0.005,
                                              rhos = 1.0)

# Use nodewise limiting by default
scheme = "nodewise"

# Stoker's dam break parameters
STOKER_HL = 0.005
STOKER_HR = 0.001
STOKER_X0 = 5.0
STOKER_L = 10.0
STOKER_T = 16.0

"""
    stoker_cm(g, hl, hr)

Compute `c_m = sqrt(g h_m)` as the root of
-8 g hr cm^2 (sqrt(g hl) - cm)^2 + (cm^2 - g hr)^2 (cm^2 + g hr) = 0
in the interval (sqrt(g hr), sqrt(g hl)) via bisection.
"""
function stoker_cm(g, hl, hr)
    f(cm) = -8 * g * hr * cm^2 * (sqrt(g * hl) - cm)^2 + (cm^2 - g * hr)^2 * (cm^2 + g * hr)
    a, b = sqrt(g * hr), sqrt(g * hl)
    fa = f(a)
    for _ in 1:200
        c = 0.5 * (a + b)
        fc = f(c)
        if sign(fc) == sign(fa)
            a, fa = c, fc
        else
            b = c
        end
    end
    return 0.5 * (a + b)
end

"""
    stoker_wave_positions(t, g; hl, hr, x0)

Return `(x_A, x_B, x_C, c_m)`: head and tail of the rarefaction and the shock position.
"""
function stoker_wave_positions(t, g; hl = STOKER_HL, hr = STOKER_HR, x0 = STOKER_X0)
    cm = stoker_cm(g, hl, hr)
    x_A = x0 - t * sqrt(g * hl)
    x_B = x0 + t * (2 * sqrt(g * hl) - 3 * cm)
    x_C = x0 + t * (2 * cm^2 * (sqrt(g * hl) - cm)) / (cm^2 - g * hr)
    return x_A, x_B, x_C, cm
end

"""
    stoker_solution(x, t, g; hl, hr, x0)

Analytic solution `(h, v)` of Stoker's dam break, SWASHES Section 4.1.1.
"""
function stoker_solution(x, t, g; hl = STOKER_HL, hr = STOKER_HR, x0 = STOKER_X0)
    if t <= 0
        return x <= x0 ? (hl, 0.0) : (hr, 0.0)
    end
    x_A, x_B, x_C, cm = stoker_wave_positions(t, g; hl, hr, x0)
    if x <= x_A
        return hl, 0.0
    elseif x <= x_B
        h = 4 / (9 * g) * (sqrt(g * hl) - (x - x0) / (2 * t))^2
        v = 2 / 3 * ((x - x0) / t + sqrt(g * hl))
        return h, v
    elseif x <= x_C
        return cm^2 / g, 2 * (sqrt(g * hl) - cm)
    else
        return hr, 0.0
    end
end

"""
    shock_position(x, h, h_mid)

Rightmost crossing of the level `h_mid`, located by linear interpolation between nodes.
"""
function shock_position(x, h, h_mid)
    for k in (length(x) - 1):-1:1
        if (h[k] - h_mid) * (h[k + 1] - h_mid) <= 0 && h[k] != h[k + 1]
            return x[k] + (h_mid - h[k]) * (x[k + 1] - x[k]) / (h[k + 1] - h[k])
        end
    end
    return NaN
end

"""
    nodal_line(u_ode, semi)

Node coordinates `x` and water heights `h` along the first row of nodes in y-direction,
sorted in x (duplicate interface nodes are kept).
"""
function nodal_line(u_ode, semi)
    u = Trixi.wrap_array(u_ode, semi)
    node_coordinates = semi.cache.elements.node_coordinates
    x = vec(node_coordinates[1, :, 1, :])
    h = vec(u[1, :, 1, :])
    p = sortperm(x)
    return x[p], h[p]
end

"""
    ShockPositionCallback(; interval, output_directory, filename = "shock_position.dat")

Every `interval` time steps (and at the final time), locate the shock as the rightmost
crossing of `(h_m + h_r) / 2`. The values are collected in memory and written as
`time x_shock x_exact error` to `joinpath(output_directory, filename)` at the final time.
The initial time is skipped since the shock is not defined there.
"""
function ShockPositionCallback(; interval, output_directory,
                               filename = "shock_position.dat")
    file = joinpath(output_directory, filename)
    times = Float64[]
    x_shocks = Float64[]
    x_exacts = Float64[]

    condition(u, t, integrator) = integrator.stats.naccept % interval == 0 ||
                                  Trixi.isfinished(integrator)

    function affect!(integrator)
        t = integrator.t
        if t > 0
            semi = integrator.p
            g = semi.equations.gravity
            _, _, x_C, cm = stoker_wave_positions(t, g)
            h_mid = 0.5 * (cm^2 / g + STOKER_HR)
            x, h = nodal_line(integrator.u, semi)
            push!(times, t)
            push!(x_shocks, shock_position(x, h, h_mid))
            push!(x_exacts, x_C)
        end

        if Trixi.isfinished(integrator)
            mkpath(output_directory)
            open(file, "w") do io
                println(io, "# time x_shock x_exact error")
                for k in eachindex(times)
                    println(io, times[k], " ", x_shocks[k], " ", x_exacts[k], " ",
                            x_shocks[k] - x_exacts[k])
                end
            end
        end

        u_modified!(integrator, false)
        return nothing
    end

    # Reset the data such that the callback can be reused for another run
    function initialize!(cb, u, t, integrator)
        empty!(times)
        empty!(x_shocks)
        empty!(x_exacts)
        return nothing
    end

    return DiscreteCallback(condition, affect!; initialize = initialize!,
                            save_positions = (false, false))
end

function initial_condition_stoker(x, t, equations::ShallowWaterMultiLayerEquations2D)
    h, v = stoker_solution(x[1], t, equations.gravity)
    return prim2cons(SVector(h, v, 0.0, 0.0), equations)
end

initial_condition = initial_condition_stoker

boundary_conditions = (; x_neg = boundary_condition_slip_wall,
                         x_pos = boundary_condition_slip_wall)

###############################################################################
# Get the DG approximation space
volume_flux = (flux_ersing_etal, flux_nonconservative_ersing_etal_local_jump)
surface_flux = (FluxPlusDissipation(flux_ersing_etal, DissipationLocalLaxFriedrichs()),
                flux_nonconservative_ersing_etal_local_jump)

polydeg = 4
basis = LobattoLegendreBasis(polydeg)
limiter_idp = SubcellLimiterIDP(equations, basis;
                                local_twosided_variables_cons = ["h1"])
volume_integral = VolumeIntegralSubcellLimiting(limiter_idp;
                                                volume_flux_dg = volume_flux,
                                                volume_flux_fv = surface_flux)
solver = DGSEM(basis, surface_flux, volume_integral)

###############################################################################
# Create p4est Mesh with one element in y-direction

nelements = 100

mesh = P4estMesh((nelements, 1); polydeg = 1,
                 coordinates_min = (0.0, 0.0),
                 coordinates_max = (STOKER_L, 1.0),
                 initial_refinement_level = 0,
                 periodicity = (false, true))

semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition, solver;
                                    boundary_conditions = boundary_conditions)

###############################################################################
# ODE solver

tspan = (0.0, STOKER_T)
ode = semidiscretize(semi, tspan)

###############################################################################
# Callbacks
output_directory = joinpath(@__DIR__, "out_$(scheme)_N$(polydeg)_K$(nelements)")

summary_callback = SummaryCallback()

analysis_interval = 200
analysis_callback = AnalysisCallback(semi, interval = analysis_interval, 
                                     extra_analysis_errors = (:conservation_error,),
                                     output_directory = output_directory,
                                     save_analysis = true)

alive_callback = AliveCallback(analysis_interval = analysis_interval)

save_solution = SaveSolutionCallback(dt = 1.0,
                                     save_initial_solution = true,
                                     save_final_solution = true,
                                     output_directory = output_directory,
                                     extra_node_variables =  (:limiting_coefficient,))

stepsize_callback = StepsizeCallback(cfl = 0.2)

shock_callback = ShockPositionCallback(interval = analysis_interval,
                                       output_directory = output_directory)

callbacks = CallbackSet(summary_callback,
                        analysis_callback,
                        shock_callback,
                        stepsize_callback,
                        save_solution,
                        alive_callback)

###############################################################################
# run the simulation

if scheme == "dg"
    stage_callbacks = (SubcellLimiterConstantIDPCorrection(0.0),)
elseif scheme == "fv"
    stage_callbacks = (SubcellLimiterConstantIDPCorrection(1.0),)
elseif scheme == "elementwise"
    stage_callbacks = (SubcellLimiterConstantIDPCorrection(nothing),)
elseif scheme == "nodewise"
    stage_callbacks = (SubcellLimiterIDPCorrection(),)
elseif scheme == "random"
    stage_callbacks = (SubcellLimiterRandomIDPCorrection(),)
else
    error("Unknown scheme: $scheme")
end


sol = Trixi.solve(ode, Trixi.SimpleSSPRK33(stage_callbacks = stage_callbacks);
                    dt = 1.0, # overwritten by the stepsize_callback
                    ode_default_options()...,
                    callback = callbacks, adaptive = false)
