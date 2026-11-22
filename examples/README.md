# Numerical experiments

This directory contains all source code required to reproduce the numerical experiments presented in the paper.
The instructions below assume that the Julia REPL has been started in the main directory of this reproducibility repository.

All the simulations were visualized in ParaView where the HDF5 `TrixiShallowWater.jl` output
files were converted using `Trixi2Vtk.jl`.

| Section | Test case | Figures / Tables | Directory |
|---------|-----------|------------------|-----------|
| 4.2 | Convergence test | Table 1 | `examples/convergence` |
| 4.3 | Well-balancedness test | Figures 2 and 3 | `examples/well_balanced` |
| 4.4 | Perturbed well-balancedness test | Figures 4 and 5 | `examples/well_balanced` |
| 4.5 | Stoker's dam break | Figures 6 and 7 | `examples/conservation` |
| 4.6 | Circular dam break | Figure 8 | `examples/circular_dam_break` |
| 4.7 | Dam break past an oblique object | Figures 10, 11 and 12, Table 2 | `examples/channel_obstacle` |

# Convergence test

Run the full convergence test and output a table of the L1, L2, and Linf errors and EOCs to generate
results for Table 1 of the article
```julia
include(joinpath("examples", "convergence", "convergence_test_l1.jl"))
convergence_test_l1(joinpath("examples", "convergence", "elixir_shallowwater_multilayer_convergence_sc_subcell.jl"), 4);
```

# Well-balancedness test

Generate results for the Ersing-jump formulation
```julia
include(joinpath("examples", "well_balanced", "elixir_shallowwater_sc_wb_random_curved.jl"));
```

Generate results for the Wintermeyer-jump formulation
```julia
include(joinpath("examples", "well_balanced", "elixir_shallowwater_sc_wb_random_curved_wintermeyer_jump.jl"));
```

Generate results for the Wintermeyer-symmetric formulation
```julia
include(joinpath("examples", "well_balanced", "elixir_shallowwater_sc_wb_random_curved_wintermeyer_symmetric.jl"));
```

After a run, use a command like the following to create output `.vtu` files
```julia
using Trixi2Vtk
trixi2vtk(joinpath("examples", "well_balanced", "results_ersing_jump", "solution_*.h5"), output_directory=joinpath("examples", "well_balanced","results_ersing_jump"), reinterpolate=false)
```

- To create Figures 2(a) and 2(b) start Paraview and load the statefiles `examples/well_balanced/setup_wb_mesh.pvsm` and `examples/well_balanced/setup_wb_alphas.pvsm`, respectively.

- To create Figure 3(a) run the Ersing-jump version, convert the HDF5 files, start Paraview, and load the statefile `examples/well_balanced/setup_wb_plot.pvsm`
- To create Figure 3(b) run the Wintermeyer-jump version, convert the HDF5 files, start Paraview, and load the statefile `examples/well_balanced/setup_wb_plot.pvsm`
- To create Figure 3(c) run the Wintermeyer-symmetric version, convert the HDF5 files, start Paraview, and load the statefile `examples/well_balanced/setup_wb_plot.pvsm`

# Perturbed well-balancedness test

Generate results for the perturbed lake-at-rest test
```julia
include(joinpath("examples", "well_balanced", "elixir_shallowwater_sc_wb_random_curved_perturbation.jl"));
```

After a run, use the following command to create output `.vtu` files
```julia
using Trixi2Vtk
trixi2vtk(joinpath("examples", "well_balanced", "results_perturbation", "solution_*.h5"), output_directory=joinpath("examples", "well_balanced", "results_perturbation"), reinterpolate=false)
```

- To create Figure 4 start Paraview and load the statefile `examples/well_balanced/setup_perturbation_plot.pvsm`
- Figure 5 is created automatically at the end of the run and saved as `examples/well_balanced/results_perturbation/time_series_lake_at_rest.pdf`

# Stoker's dam break

Run Stoker's dam break with pure DG, pure FV, element-wise and node-wise limiting and create the comparison plots
```julia
include(joinpath("examples", "conservation", "run_dambreak_comparison.jl"));
```

By default the script uses a polynomial of degree 3 and 2000 elements as in the paper.
The results are written to an output folder containing both parameters, e.g., `examples/conservation/comparison_N3_K2000`.

- Figure 6 is saved as `stoker_conservation.pdf` in the output folder
- Figure 7 is saved as `stoker_waterheight.pdf` in the output folder

# Circular dam break

The circular dam break that generates the result in Figure 8(a)
```julia
include(joinpath("examples", "circular_dam_break", "01_new_formula", "elixir_shallowwater_multilayer_dam_break.jl"));
```

The circular dam break that generates the result in Figure 8(b)
```julia
include(joinpath("examples", "circular_dam_break", "02_nonsymmetric", "elixir_shallowwater_multilayer_dam_break.jl"));
```

> [!WARNING]
> If one runs the `examples/circular_dam_break/02_nonsymmetric/elixir_shallowwater_multilayer_dam_break.jl` test case, the Julia session should be ended and restarted before running other test cases.
> This is because that elixir redefines the function `calcflux_fhat!`.

After a run, use a command like the following to create output `.vtu` files
```julia
using Trixi2Vtk
trixi2vtk(joinpath("examples", "circular_dam_break", "01_new_formula", "out", "solution_*.h5"), output_directory=joinpath("examples", "circular_dam_break", "01_new_formula", "out"), reinterpolate=false)
```
To create Figure 8(a) start Paraview and load the statefile `examples/circular_dam_break/State_3D.pvsm`

# Dam break past an oblique object

To run the dam break flow past an obstacle with elementwise limiting use
```julia
include(joinpath("examples", "channel_obstacle", "elixir_shallowwater_multilayer_channel_obstacle_elementwise_limiting.jl"));
```

To run the dam break flow past an obstacle with nodewise limiting use
```julia
include(joinpath("examples", "channel_obstacle", "elixir_shallowwater_multilayer_channel_obstacle_nodewise_limiting.jl"));
```

By default either elixir will use a polynomial of degree five. To change this, one can do, e.g.,
```julia
using Trixi
trixi_include(joinpath("examples", "channel_obstacle", "elixir_shallowwater_multilayer_channel_obstacle_nodewise_limiting.jl"), polydeg = 3);
```

A run generates an out folder containing the polynomial degree, e.g., `examples/channel_obstacle/nodewise_N5`.

- After running the element-wise version, use the following to create output `.vtu` files for the limiting coefficients
  ```julia
  using Trixi2Vtk
  trixi2vtk(joinpath("examples", "channel_obstacle", "elementwise_N5", "solution_*.h5"), output_directory=joinpath("examples", "channel_obstacle", "elementwise_N5"), nvisnodes=10)
  ```
  Then to create Figures 10(a) and 11(a) start Paraview and load the statefile `sol_and_elementwise_coeff.pvsm`

- After running the node-wise version, use the following to create output `.vtu` files for the limiting coefficients
  ```julia
  using Trixi2Vtk
  trixi2vtk(joinpath("examples", "channel_obstacle", "nodewise_N5", "solution_*.h5"), output_directory=joinpath("examples", "channel_obstacle", "limit_coeff_N5"), reinterpolate=false)
  ```
  and to reinterpolate the solution quantities onto uniform points
  ```julia
  trixi2vtk(joinpath("examples", "channel_obstacle", "nodewise_N5", "solution_*.h5"), output_directory=joinpath("examples", "channel_obstacle", "nodewise_N5"), nvisnodes=10)
  ```
  Then to create Figures 10(b) and 11(b) start Paraview and load the statefile `sol_and_nodewise_coeff.pvsm`

- For the gauge comparison data needed to create Figure 12 start Paraview and load the statefile `comparison_gauges.pvsm`.
  The data at a particular gauge point is extracted from the solution checkpoint files created by `Trixi2Vtk` with ParaView's `Probe Location` filter.
  Only one gauge point is plotted at a time and the user must manually change the particular point for which data is plotted under the `Sphere Parameters` of each `Probe Location` filter.
  The gauge point locations are given in Table 2, but the four examined in Figure 12 are written below for convenience:

  - G2: (10.35, 1.2)
  - G4: (11.7, 1.0)
  - G5: (12.9, 2.1)
  - G6: (5.83, 2.9)

  To export the gauge point data as a `.csv` file, select the desired `Probe Location` in the Pipeline Browser of ParaView, go to File > Save Data and choose an appropriate file name, e.g., `nodewise_G3_N5.csv` for the node-wise limiting data at gauge point G3 with `polydeg = 5`.
  After all the CSV files are created run the plot script `make_gauge_plots.jl` to create the separate figures for the gauge plot comparisons.
  This plot script uses experimental data contained in the file `ref_building_gauges_h.txt` that is also available as a supplement from Soares-Frazão and Zech (2007) [DOI: 10.1080/00221686.2007.9521830](https://doi.org/10.1080/00221686.2007.9521830).
