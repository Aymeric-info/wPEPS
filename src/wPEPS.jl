module wPEPS

################# Imports ###################
using LinearAlgebra
using TensorKit
using PEPSKit
import wMPS
import wMixedBasisMPS
using wMixedBasisMPS: mora_castin
using wMixedBasisMPS: kinetic, overlaps, dispersion, dispersion_excess, gauss_legendre, integrate,
                      contact_matrix, EULER_GAMMA
import wMixedBasisMPS: gross_pitaevskii, bogoliubov, lattice_spacing,
                       recalibrate, check_window, localdim
using KrylovKit: eigsolve
using PEPSKit: @autoopt
import OptimKit

################# Exports ###################
#parameters, two-body calculator, references
export mora_castin
export lattice_constant, lattice_scattering_length, plane_coupling
export PlaneGas, recalibrate, check_window, lattice_spacing, filling
export gross_pitaevskii, bogoliubov, lattice_fluctuation, h2_reference, gapped_h2_energy, infrared_penalty

#lattice models and exact diagonalisation
export AxialModel, lattice_model, h2_model, bose_hubbard, localdim, hop_range
export product_energy, coherent_state, product_minimum, torus_levels, torus_pair_energy

#states, environments, ground state
export product_state, peps_tensor, peps_array, bonddim, C4vSymmetry, symmetrize_c4v, isc4v, c4v_dimension
export random_c4v_peps, expand_bonds, pair_channels, perturbative_peps
export physical_operator, strip_sweep, onsite_expectation, axial_correlators, energy, local_operator
export environment, groundstate, reevaluate, energy_gradient, c4v_basis, twisted_energy_gradient

#observables and extrapolation
export measure, transfer_spectrum, extrapolate_energy, extrapolate_condensate, extrapolate_correlation_length

################# Includes ###################
#physics layer: no tensor network
include("twobody.jl")
include("params.jl")
include("reference.jl")
include("models.jl")
include("ed.jl")
#PEPS layer
include("states.jl")
include("contractions.jl")
include("groundstate.jl")
include("observables.jl")
include("extrapolation.jl")

end
