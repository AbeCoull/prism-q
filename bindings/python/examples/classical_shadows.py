"""Acquire local Pauli, global Clifford, derandomized, and noise-mitigated shadows."""

from prism_q import (
    NoiseBuilder,
    PauliObservable,
    RobustShadowCalibration,
    ShadowEnsemble,
    StabilizerBackend,
    circuits,
    simulate,
)

ghz = circuits.ghz(4)
hamiltonian = PauliObservable([(0.5, "IIII"), (1.0, "ZZII"), (1.0, "IIZZ")])

# 1. Uniform local Pauli shadow for Pauli expectations, Hamiltonians, RDMs, and purity.
local = simulate(ghz).seed(42).classical_shadows(ShadowEnsemble.local_pauli(), 6_000)
zz = local.estimate_pauli("ZZII", num_batches=9)
energy = local.estimate_observable(hamiltonian, num_batches=9)
purity = local.estimate_purity([0], num_batches=9)
rdm = local.estimate_reduced_density_matrix([0, 1])
print(
    f"local Pauli: <ZZII>={zz.median_of_means:.3f} (exact 1.0), "
    f"<H>={energy.median_of_means:.3f} (exact 2.5), "
    f"purity(q0)={purity.median_of_means:.3f} (exact 0.5), "
    f"rdm shape={rdm.matrix.shape}"
)

# 2. Greedy derandomized Pauli schedule tailored to a known Hamiltonian.
derand = (
    simulate(ghz)
    .seed(55)
    .classical_shadows(ShadowEnsemble.derandomized_pauli(hamiltonian, eta=0.9), 2_000)
)
derand_energy = derand.estimate_observable(hamiltonian, num_batches=9)
print(f"derandomized Pauli: <H>={derand_energy.mean:.3f} (std_error={derand_energy.std_error:.3f})")

# 3. Global Clifford shadow for target state fidelity.
cliff = simulate(ghz).seed(7).classical_shadows(ShadowEnsemble.global_clifford(), 2_000)
cliff.prepare_tableaux()
target = StabilizerBackend(0)
target.run(ghz)
fidelity = cliff.estimate_fidelity_stabilizer(target, num_batches=9)
print(f"global Clifford: fidelity={fidelity.median_of_means:.3f} (exact 1.0)")

# 4. Robust noise-mitigated shadow calibrated under symmetric readout error.
readout = [(0.08, 0.08)] * 4
cal = RobustShadowCalibration.calibrate_with_readout(
    4,
    ShadowEnsemble.local_pauli(),
    readout,
    num_snapshots=8_000,
    max_weight=2,
    seed=77,
)
builder = NoiseBuilder().uniform_readout_error(0.08, 0.08)
noisy = (
    simulate(ghz)
    .shadow_noise(builder)
    .seed(88)
    .classical_shadows(ShadowEnsemble.local_pauli(), 8_000)
)
raw_zz = noisy.estimate_pauli("ZZII", num_batches=9)
mit_zz = noisy.estimate_pauli_mitigated("ZZII", cal, num_batches=9)
print(
    f"robust shadow: raw <ZZII>={raw_zz.median_of_means:.3f}, "
    f"mitigated <ZZII>={mit_zz.median_of_means:.3f} (f_2={cal.factor_for_weight(2):.3f})"
)
