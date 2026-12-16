###############################################################################
# Shared setup for the moving water steady states over a parabolic bump.
#
# The test cases are taken from the 1D elixirs `elixir_shallowwater_moving_water_*.jl` of
# TrixiShallowWater.jl (`examples/tree_1d_dgsem`). Here they are computed with the
# multilayer equations with one layer (i.e., the standard shallow water equations) on a
# strip [0, L] x [0, L / nelements] with one element in y-direction and periodic
# boundaries in y, since subcell limiting is only available in 2D.
#
# The parameter `scheme` of the elixirs selects the volume integral:
# - `"nodewise"`    node-wise blending (default)
# - `"elementwise"` element-wise blending (maximum node-wise blending factor per element)
# - `"dg"`          pure DGSEM flux differencing
# - `"fv"`          pure first-order LGL subcell FV
# - `"random"`      random node-wise blending factors (to test well-balancedness)

include(joinpath(@__DIR__, "..", "conservation", "constant_limiter.jl"))
include(joinpath(@__DIR__, "..", "well_balanced", "random_limiter.jl"))

# Length of the channel. The corners of the bump at x = 8 and x = 12 coincide with
# element interfaces if `nelements` is a multiple of 8.
MOVING_WATER_L = 32.0

"""
    bottom_topography_bump(x)

Parabolic bump on `8 <= x <= 12` with a maximum height of 0.2 at `x = 10`.
"""
function bottom_topography_bump(x)
    return 8 <= x <= 12 ? 0.2 - 0.05 * (x - 10.0)^2 : 0.0
end

"""
    inverse_transform(E, hv, sigma, b, g)

Inverse transformation from equilibrium variables (E, hv) to the water height `h`.
Besides the equilibrium variables, which are the total energy `E` and momentum `hv`, the
function also depends on the bottom topography `b`, the gravitational acceleration `g`
and the flow regime `sigma` (supersonic = 1 , sonic = 0 or subsonic = -1).

The implementation follows Section 2.1 of
- Sebastian Noelle, Yulong Xing and Chi-Wang Shu (2007)
  High Order Well-balanced Finite Volume WENO Schemes for Shallow Water Equation with
  Moving Water
  [DOI: 10.1016/j.jcp.2007.03.031](https://doi.org/10.1016/j.jcp.2007.03.031).
It is the same as in TrixiShallowWater.jl, but solves the scalar root finding problem with
a plain Newton iteration instead of Roots.jl to avoid an additional dependency.
"""
function inverse_transform(E, hv, sigma, b, g)
    # Compute water height and specific energy at the sonic point
    h_0 = 1 / g * (g * abs(hv))^(2 / 3)
    phi_0 = 3 / 2 * (g * abs(hv))^(2 / 3)

    # normalized total energy
    E_hat = (E - g * b) / phi_0

    # Check if the state is admissible and compute the water height
    # as in equation (2.19) of the reference in the docstring.
    if sigma == 0 && E_hat ≈ 1 # sonic state
        h_hat = 1.0
    elseif abs(sigma) == 1 && E_hat > 1 # supersonic / subsonic state
        # Initial guess based on the flow regime: supersonic needs < 1, subsonic > 1
        h_hat = sigma == 1 ? 0.5 : 2.0

        # Newton's method for f(h_hat) = E_hat - 2/3 (1 / (2 h_hat^2) + h_hat) = 0
        for _ in 1:100
            f = E_hat - 2 / 3 * (1 / (2 * h_hat^2) + h_hat)
            df = -2 / 3 * (1 - 1 / h_hat^3)
            delta = f / df
            h_hat -= delta
            abs(delta) <= 4 * eps(h_hat) && break
        end
    else
        throw(error("The given state is not admissible: E_hat = $E_hat, sigma = $sigma"))
    end

    # Compute the water height `h` from the normalized water height `h_hat = h / h_0`.
    return h_hat * h_0
end

"""
    moving_water_state(h, hv, b, equations::ShallowWaterMultiLayerEquations2D)

Conservative state of the one-layer multilayer equations for water height `h`, momentum
`hv` in x-direction and bottom topography `b`.
"""
function moving_water_state(h, hv, b, equations::ShallowWaterMultiLayerEquations2D)
    return prim2cons(SVector(h + b, hv / h, 0.0, b), equations)
end

"""
    stage_callbacks_for(scheme)

Stage callbacks of `SimpleSSPRK33` that realize the volume integral selected by `scheme`.
Note that the blending factor `alpha` multiplies the FV part, i.e., `alpha = 0` is pure DG.
"""
function stage_callbacks_for(scheme)
    if scheme == "dg"
        return (SubcellLimiterConstantIDPCorrection(0.0),)
    elseif scheme == "fv"
        return (SubcellLimiterConstantIDPCorrection(1.0),)
    elseif scheme == "elementwise"
        return (SubcellLimiterConstantIDPCorrection(nothing),)
    elseif scheme == "nodewise"
        return (SubcellLimiterIDPCorrection(),)
    elseif scheme == "random"
        return (SubcellLimiterRandomIDPCorrection(),)
    else
        error("Unknown scheme: $scheme")
    end
end
