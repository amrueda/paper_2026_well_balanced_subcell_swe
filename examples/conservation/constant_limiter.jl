####################################################################
# Define an IDP limiter that allows to switch between pure FV, pure DG, and element-wise blending.

"""
    SubcellLimiterConstantIDPCorrection(alpha_ref)

Perform an antidiffusive correction stage with constant element-wise blending coefficients for the a 
posteriori IDP limiter [`SubcellLimiterIDP`](@ref) called with [`VolumeIntegralSubcellLimiting`](@ref).

Depending on the choice of alpha the limiter can be set to:
- `alpha_ref = 0.0` pure FV
- `alpha_ref = 1.0` pure DG
- `alpha_ref = x.x` constant element-wise blending
- `alpha_ref = nothing` (default) element-wise blending with the maximum of the node-wise blending factors`

!!! note
    This callback and the actual limiter [`SubcellLimiterIDP`](@ref) only work together.
    This is not a replacement but a necessary addition.
"""
struct SubcellLimiterConstantIDPCorrection
    alpha_ref :: Union{Float64, Nothing}
end

function (limiter!::SubcellLimiterConstantIDPCorrection)(u_ode,
                                                       integrator::Trixi.SimpleIntegratorSSP,
                                                       stage)
    semi = integrator.p
    limiter!(u_ode, semi, integrator.t, integrator.dt, semi.solver.volume_integral)
end

function (limiter!::SubcellLimiterConstantIDPCorrection)(u_ode, semi, t, dt,
                                                       volume_integral::VolumeIntegralSubcellLimiting)
    Trixi.@trixi_timeit Trixi.timer() "a posteriori limiter" limiter!(u_ode, semi, t, dt,
                                                                      volume_integral.limiter)
end

function (limiter!::SubcellLimiterConstantIDPCorrection)(u_ode, semi, t, dt,
                                                       limiter::SubcellLimiterIDP)
    mesh, equations, solver, cache = Trixi.mesh_equations_solver_cache(semi)

    u = Trixi.wrap_array(u_ode, mesh, equations, solver, cache)

    # Calculate blending factor alpha in [0,1]
    # f_ij = alpha_ij * f^(FV)_ij + (1 - alpha_ij) * f^(DG)_ij
    #      = f^(FV)_ij + (1 - alpha_ij) * f^(antidiffusive)_ij
    Trixi.@trixi_timeit Trixi.timer() "blending factors" solver.volume_integral.limiter(u,
                                                                                        semi,
                                                                                        equations,
                                                                                        solver,
                                                                                        t,
                                                                                        dt)

    # Set constant element-wise blending factors
    if limiter!.alpha_ref !== nothing
        @unpack alpha = limiter.cache.subcell_limiter_coefficients
        Trixi.@threaded for element in eachelement(solver, semi.cache)
            alpha[:, :, element] .= limiter!.alpha_ref
        end
    else # use the maximum of the node-wise blending factors
        @unpack alpha = limiter.cache.subcell_limiter_coefficients
        Trixi.@threaded for element in eachelement(solver, semi.cache)
            alpha[:, :, element] .= maximum(alpha[:, :, element])
        end
    end

    Trixi.perform_idp_correction!(u, dt, mesh, equations, solver, cache)

    return nothing
end

Trixi.init_callback(limiter!::SubcellLimiterConstantIDPCorrection, semi) = nothing

Trixi.finalize_callback(limiter!::SubcellLimiterConstantIDPCorrection, semi) = nothing