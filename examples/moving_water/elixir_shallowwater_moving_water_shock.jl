using Trixi
using TrixiShallowWater
using Random

include(joinpath(@__DIR__, "moving_water_setup.jl"))

###############################################################################
# Transonic moving water steady state with a standing shock over a parabolic bump,
# following Section 4.1 of
#
# - Sebastian Noelle, Yulong Xing and Chi-Wang Shu (2007)
#   High Order Well-balanced Finite Volume WENO Schemes for Shallow Water Equation with
#   Moving Water
#   [DOI: 10.1016/j.jcp.2007.03.031](https://doi.org/10.1016/j.jcp.2007.03.031)
#
# Adapted from `examples/tree_1d_dgsem/elixir_shallowwater_moving_water_shock.jl` of
# TrixiShallowWater.jl. See `moving_water_setup.jl` for the 1D strip setup and the
# available values of `scheme`.

equations = ShallowWaterMultiLayerEquations2D(gravity = 9.812, H0 = 3.25, rhos = 1.0)

scheme = "nodewise"

# Position of the standing shock
MOVING_WATER_X_SHOCK = 11.665504281554291

function initial_condition_moving_water_shock(x, t,
                                              equations::ShallowWaterMultiLayerEquations2D)
    g = equations.gravity
    hv = 0.18 # momentum
    b = bottom_topography_bump(x[1])

    # Total energy before and after the shock
    if x[1] < MOVING_WATER_X_SHOCK
        E = 3 / 2 * (g * 0.18)^(2 / 3) + g * 0.2
    else
        E = 0.18^2 / (2 * 0.33^2) + g * 0.33
    end

    # Flow regime: subsonic upstream, sonic at the top of the bump (x = 10), supersonic
    # until the shock and subsonic after it
    tol = 1e-12
    if x[1] <= 10.0 - tol || x[1] >= MOVING_WATER_X_SHOCK
        sigma = -1 # subsonic
    elseif 10.0 - tol < x[1] < 10.0 + tol
        sigma = 0 # sonic
    else
        sigma = 1 # supersonic
    end

    h = inverse_transform(E, hv, sigma, b, g)
    return moving_water_state(h, hv, b, equations)
end

initial_condition = initial_condition_moving_water_shock

# Impose the exact steady state at the inflow and outflow
boundary_condition_exact = BoundaryConditionDirichlet(initial_condition)
boundary_conditions = (; x_neg = boundary_condition_exact,
                         x_pos = boundary_condition_exact)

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
                            "out_shock_$(scheme)_N$(polydeg)_K$(nelements)")

summary_callback = SummaryCallback()

# The initial condition is the exact steady state, so the L2 and Linf errors measure
# the deviation from it
analysis_interval = 1000
analysis_callback = AnalysisCallback(semi, interval = analysis_interval,
                                     extra_analysis_errors = (:conservation_error,),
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
