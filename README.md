# wPEPS

Infinite PEPS for the ground state of the 2D Bose gas with contact repulsion on the plane: Daubechies scaling functions in both directions (the lattice D6⊗D6 of spacing Δ = 2⁻ʳ), one real tensor per site, broken U(1).

Part of the [BoseGas2D](https://github.com/Aymeric-info/BoseGas2D) workspace, where it is included as a git submodule. It reuses the wavelet data of [wMPS](https://github.com/mollykaplan/wMPS) and the references of wMixedBasisMPS, and contracts with [PEPSKit](https://github.com/QuantumKitHub/PEPSKit.jl). Shared conventions and reference values are in the workspace's `docs/` folder.

## Status

The physics layer (two-body calibration, lattice models, exact references) is complete and tested against exact values. The PEPS layer finds ground states at D = 2 on a desktop; larger D needs the gradient described under "Limits".

- `lattice_constant`, `lattice_scattering_length`, `plane_coupling`: the two-body problem of the lattice on the infinite plane, ln(Δ/a) = 2π/c + C(c), for the on-site regulator (`:local`, C = 0.778240 at every c) and the Galerkin one (`:galerkin`, Γ4⊗Γ4), at zero energy or at a matching point κ (`src/twobody.jl`)
- `PlaneGas`: the gas of scattering length `a` at resolution `r`, with its bare coupling, `recalibrate` for another resolution, and the warnings of `check_window` (`src/params.jl`)
- `gross_pitaevskii`, `bogoliubov`, `lattice_fluctuation`, `h2_reference`, `gapped_h2_energy`, `infrared_penalty`, `mora_castin`: references that use no tensor network, among them the exact Gaussian ground state of the Bogoliubov Hamiltonian H2 on the lattice and the energy cost of a finite correlation length, 0.018757 μ²(ξ/ξ_D)³ (`src/reference.jl`)
- `AxialModel`, `lattice_model`, `h2_model`, `bose_hubbard`: Hamiltonians with an on-site term and hoppings along the two axes up to range 4; `product_minimum`, the best real product state (D = 1); `torus_levels`, `torus_pair_energy`: exact diagonalisation on a torus (`src/models.jl`, `src/ed.jl`)
- `C4vSymmetry`, `product_state`, `random_c4v_peps`, `expand_bonds`, `perturbative_peps`: real 1×1 states, their point-group symmetry with a sign on the virtual indices, and the seeds of the optimisation (`src/states.jl`)
- `strip_sweep`, `axial_correlators`, `energy`, `local_operator`: the energy per site and the correlators along an axis from one sweep of a strip between the CTMRG edges, differentiable (`src/contractions.jl`)
- `environment`, `groundstate`, `reevaluate`: CTMRG environments and L-BFGS over the symmetric tensors, with a climb in D from the best product state (`src/groundstate.jl`)
- `measure`, `transfer_spectrum`, `extrapolate_energy`, `extrapolate_condensate`, `extrapolate_correlation_length`: observables in lattice and physical units, and the extrapolations in the correlation length (`src/observables.jl`, `src/extrapolation.jl`)

## Installation

The package needs the `dense-blas` branch of [AntoineTilloy/MPSKit.jl](https://github.com/AntoineTilloy/MPSKit.jl) and checkouts of wMPS and wMixedBasisMPS next to it, as in the BoseGas2D workspace. All three are declared in the `[sources]` section of `Project.toml` (Julia ≥ 1.11, PEPSKit 0.8):

```bash
julia --project=wPEPS -e 'using Pkg; Pkg.instantiate()'
```

## Example

```julia
using wPEPS

gas = PlaneGas(2; μ=1.0, a=0.0173, d=4)     #Δ = ξ/4, scattering length in, bare coupling out
gas.c                                       #on-site coupling of the local regulator
model = lattice_model(gas)                  #H_code = 4ʳ H: the energy per site is Ω/A
product_minimum(model).e                    #best product state, below Gross-Pitaevskii
res = groundstate(model; D=2, χ=8)          #twisted C4v, seed from perturbation theory
obs = measure(gas, res.peps, res.env; c4v=false)
obs.Ω_A, obs.n, obs.n0, obs.ξ               #grand potential per area, density, condensate, ξ_D
mora_castin(gas.μ, gas.a)                   #the 2D equation of state
```

`examples/h2_bench.jl` runs the Bogoliubov bench: H2 against its exact energy.

## Conventions

ħ = 2m = 1, Δ = 2⁻ʳ in both directions, and every Hamiltonian is multiplied by 4ʳ = Δ⁻², so that the energy per site is an energy per unit area. A contact c ψ⁺ψ⁺ψψ is the potential 2c δ. The model is set by the 2D scattering length `a`; the bare coupling is an output, recomputed at every resolution. All tensors are real (`Float64`), and the on-site operators are normal-ordered products of truncated matrices.

## Two facts the code relies on

**The best product state is not Gross-Pitaevskii.** The on-site state of the D = 1 optimum is squeezed, not coherent: the coupling is renormalised to c/(1 + c/2K₀) and the energy lies below −μ²/4c by μ²/8K₀ = 0.0237 μ², whatever c. `product_minimum` is the D = 1 reference; `gross_pitaevskii` is the energy of the coherent state.

**A real tensor invariant under reflections cannot describe these ground states.** Such a state is reflection positive, which forces ⟨X₀X₁⟩ ≥ 0 and ⟨P₀P₁⟩ ≤ 0 for X = a + a⁺, P = i(a⁺ − a): hard-core bosons at μ = 0 are then bounded by the mean-field energy −1 at every D, and the phase correlations of a condensate have the wrong sign. `C4vSymmetry(D; twisted=true)`, the default, lets the reflections act with the signs (+1, −1, +1, …) on the virtual indices: the state is still C4v symmetric, and the odd indices carry the negative bond weight that these states need. The price is that PEPSKit's `C4vCTMRG` no longer applies.

## Limits

- The twisted states are contracted with the generic `SimultaneousCTMRG`, and their gradient is a central finite difference over the invariant coordinates (6d parameters at D = 2, 21d at D = 3): PEPSKit's reverse-mode gradient through that CTMRG does not finish compiling on a desktop. A C4v CTMRG for the twisted symmetry, with the fixed-point gradient, is the missing piece for D ≥ 3.
- The many-body Hamiltonian uses the on-site regulator only; the Galerkin one exists in the two-body calculator.
- The energy from a truncated environment is not a bound: `groundstate` returns the energy of the optimum with a fresh environment at 2χ (`info.energy_2χ`), and `reevaluate` does it at any χ. The correlation length is that of the environment: it grows with χ.
- The twisted family contains states that are not injective (a state plus its complex conjugate), where a real environment returns unphysical numbers without failing (as does a generic CTMRG started from a random real environment, which is why `environment` starts from the identity). `measure` and `groundstate` report |⟨a⁺ − a⟩|, zero for a sound real state (`imbalance`, `info.reliable`); the optimiser does not reject such points on its way.
- At a given D the signature of the bond signs is a choice (`parity` of `groundstate`): the default alternates them, and other signatures, different ansätze from D = 4 on, have not been explored.

## Tests

```bash
julia --project=wPEPS -e 'using Pkg; Pkg.test()'
```

About 6 minutes, most of it compilation. Every brick has its exact reference: the two-body constants against the design note and the Mora-Castin lattice constant, the torus pair levels against the secular equation and the continuum calibration, H2 against its Gaussian solution, the strip energy against `product_energy` at D = 1, against PEPSKit's `LocalOperator` contraction, against the exact transfer matrix of decoupled chains and against Onsager's solution of the Ising model (correlation and correlation length, for an untwisted and a twisted state), the two gradients against each other and against finite differences, and the optimiser against hard-core bosons (between −1.0977, the Monte Carlo value, and −1.07 at D = 2).
