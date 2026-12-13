#Bogoliubov bench H2 (step É2 of the design note): wPEPS ground states at D = 1, 2, … against the exact
#Gaussian energy, with the fraction of the correlation energy and the correlation length.
#  julia --project=examples examples/h2_bench.jl [r] [Dmax] [χ] [d]
using wPEPS
using LinearAlgebra, Printf

#the finite-difference gradient is spread over the Julia threads (julia -t N): one BLAS thread each
BLAS.set_num_threads(Threads.nthreads() > 1 ? 1 : 3)

################# Parameters ###################
r = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 1        #Δ = ξ/2 at r = 1 (μ = 1)
Dmax = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 2
χ = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 16
d = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 4
μ = 1.0

################# Ground states ###################
model = h2_model(r; μ, d)
eexact = h2_reference(r; μ).e                           #exact per site, without Fock truncation
eprod = product_minimum(model).e                       #best product state (D = 1)
@printf("H2 r = %d, d = %d: exact %.6f, best product state %.6f\n", r, d, eexact, eprod)
for D in 2:Dmax
    walltime = @elapsed (res = groundstate(model; D, χ, gradtol = 1e-5, maxiter = 200))
    obs = measure(model, res.peps, res.env; c4v = false)
    frac = (eprod - res.energy) / (eprod - eexact)
    #cost of a finite correlation length in the continuum, for the measured ξ_D = ξ Δ
    penalty = infrared_penalty(obs.ξ * 2.0^(-r); μ)
    @printf("D = %d, χ = %d: e = %.8f (χ = %d: %.8f), fraction of the correlation energy %.3f, ξ = %.3f sites, %d steps, %.0f s\n",
            D, χ, res.energy, 2χ, res.info.energy_2χ, frac, obs.ξ, length(res.info.costs), walltime)
    @printf("RUNLOG model=H2 mu=%g r=%d d=%d D=%d chi=%d symmetry=C4v_twisted e=%.10f e_reeval=%.10f chi_reeval=%d e_exact=%.10f e_product=%.10f frac=%.4f xi=%.4f ir_penalty=%.3e nb=%.6e pair=%.6e G1=%.6e F1=%.6e steps=%d gradnorm=%.2e converged=%s imbalance=%.1e reliable=%s threads=%d walltime=%.1f\n",
            μ, r, d, D, χ, res.energy, res.info.energy_2χ, 2χ, eexact, eprod, frac, obs.ξ, penalty, obs.density, obs.pair,
            obs.G[1], obs.F[1], length(res.info.costs), res.info.gradnorms[end], res.info.converged, res.info.imbalance, res.info.reliable,
            Threads.nthreads(), walltime)
end
