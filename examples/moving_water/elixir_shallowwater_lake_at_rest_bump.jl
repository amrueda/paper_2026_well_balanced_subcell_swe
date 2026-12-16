using Trixi
using TrixiShallowWater
using Random

include(joinpath(@__DIR__, "moving_water_setup.jl"))

###############################################################################
# Lake at rest over the parabolic bump of the moving water test cases to test the
# well-balancedness on the same setup. The total water height is constant, H = H0, and the
# velocity is zero. See `moving_water_setup.jl` for the 1D strip setup and the available
# values of `scheme`. The test is meant for
# - `scheme = "dg"`     (pure DGSEM, i.e., `alpha = 0` everywhere)
# - `scheme = "random"` (random node-wise blending factors `alpha` in [0, 1])
# Both have to preserve the lake at rest up to machine precision.

equations = ShallowWaterMultiLayerEquations2D(gravity = 9.812, H0 = 2.0, rhos = 1.0)

scheme = "random"

function initial_condition_lake_at_rest_bump(x, t,
                                             equations::ShallowWaterMultiLayerEquations2D)
    b = bottom_topography_bump(x[1])
    return prim2cons(SVector(equations.H0, 0.0, 0.0, b), equations)
end

initial_condition = initial_condition_lake_at_rest_bump

boundary_conditions = (; x_neg = boundary_condition_slip_wall,
                         x_pos = boundary_condition_slip_wall)

###############################################################################
# Get the DG approximation space

volume_flux = (flux_ersing_etal, flux_nonconservative_ersing_etal_local_jump)
surface_flux = (FluxPlusDissipation(flux_ersing_etal,
                                    DissipationLaxFriedrichsEntropyVariables()),
                flux_nonconservative_ersing_etal_local_jump)

polydeg = 3
basis = LobattoLegendreBasis(polydeg)
limiter_idp = SubcellLimiterIDP(equations, basis;
                                local_twosided_variables_cons = ["h1"])
volume_integral = VolumeIntegralSubcellLimiting(limiter_idp;
                                                volume_flux_dg = volume_flux,
                                                volume_flux_fv = surface_flux)
solver = DGSEM(basis, surface_flux, volume_integral)

###############################################################################
# Create a P4estMesh with one (square) element in y-direction

nelements = 128 # multiple of 8 to align the element interfaces with the bump corners

mesh = P4estMesh((nelements, 1); polydeg = 1,
                 coordinates_min = (0.0, 0.0),
                 coordinates_max = (MOVING_WATER_L, MOVING_WATER_L / nelements),
                 initial_refinement_level = 0,
                 periodicity = (false, true))

semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition, solver;
                                    boundary_conditions = boundary_conditions)

###############################################################################
# ODE solver

tspan = (0.0, 10.0)
ode = semidiscretize(semi, tspan)

###############################################################################
# Callbacks

output_directory = joinpath(@__DIR__,
                            "out_lake_at_rest_$(scheme)_N$(polydeg)_K$(nelements)")

summary_callback = SummaryCallback()

# The L2 and Linf errors w.r.t. the initial condition and the `lake_at_rest_error`
# (mean of |H - H0|) measure the deviation from the lake at rest
analysis_interval = 100
analysis_callback = AnalysisCallback(semi, interval = analysis_interval,
                                     extra_analysis_integrals = (lake_at_rest_error,),
                                     output_directory = output_directory,
                                     save_analysis = true)

alive_callback = AliveCallback(analysis_interval = analysis_interval)

save_solution = SaveSolutionCallback(dt = 1.0,
                                     save_initial_solution = true,
                                     save_final_solution = true,
                                     output_directory = output_directory,
                                     extra_node_variables = (:limiting_coefficient,))

stepsize_callback = StepsizeCallback(cfl = 0.5)

callbacks = CallbackSet(summary_callback, analysis_callback, alive_callback,
                        stepsize_callback, save_solution)

###############################################################################
# run the simulation

sol = Trixi.solve(ode, Trixi.SimpleSSPRK33(stage_callbacks = stage_callbacks_for(scheme));
                  dt = 1.0, # overwritten by the stepsize_callback
                  ode_default_options()...,
                  callback = callbacks, adaptive = false)
