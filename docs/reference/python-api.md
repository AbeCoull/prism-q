# Python API

The Rust free functions with a Python counterpart, Rust paths relative to the crate root.
Methods and result fields map one to one under Python conventions; the rules and the
renamed classes are on [Errors, Typing and Names](../guides/python-names.md#names).
`bindings/python/parity.toml` gives the reason for each function left out, and
`bindings/python/tests/test_parity.py` fails when this table and the manifest disagree.

<!-- parity-table:start -->
| Rust | Python |
|------|--------|
| `analyze` | `analyze` |
| `analyze_detailed` | `analyze` |
| `backend::stabilizer::random_clifford::random_clifford_circuit` | `circuits.random_clifford` |
| `backend::stabilizer::random_clifford::random_clifford_tableau` | `StabilizerBackend.random_clifford` |
| `circuit::guarded` | `CircuitBuilder.guarded` |
| `circuit::openqasm::parse` | `parse_qasm` |
| `circuit::openqasm::parse_braket` | `parse_braket` |
| `circuit::openqasm::parse_dynamic` | `parse_qasm_dynamic` |
| `circuit::openqasm::parse_dynamic_with_externs` | `parse_qasm_dynamic` |
| `circuit::openqasm::parse_dynamic_with_inputs` | `parse_qasm_dynamic` |
| `circuit::openqasm::parse_parametric` | `parse_qasm_parametric` |
| `circuit::openqasm::parse_parametric_with_externs` | `parse_qasm_parametric` |
| `circuit::openqasm::parse_parametric_with_inputs` | `parse_qasm_parametric` |
| `circuit::openqasm::parse_with_externs` | `parse_qasm` |
| `circuit::qasm_export::to_qasm3` | `Circuit.to_qasm` |
| `circuits::clifford_heavy_circuit` | `circuits.clifford_heavy` |
| `circuits::clifford_random_pairs` | `circuits.clifford_random_pairs` |
| `circuits::clifford_t_circuit` | `circuits.clifford_t` |
| `circuits::cz_chain_circuit` | `circuits.cz_chain` |
| `circuits::ghz_circuit` | `circuits.ghz` |
| `circuits::hardware_efficient_ansatz` | `circuits.hardware_efficient_ansatz` |
| `circuits::independent_bell_pairs` | `circuits.independent_bell_pairs` |
| `circuits::independent_random_blocks` | `circuits.independent_random_blocks` |
| `circuits::local_clifford_blocks` | `circuits.local_clifford_blocks` |
| `circuits::maxcut_qaoa_circuit` | `circuits.maxcut_qaoa` |
| `circuits::phase_estimation_circuit` | `circuits.phase_estimation` |
| `circuits::qaoa_circuit` | `circuits.qaoa` |
| `circuits::qft_circuit` | `circuits.qft` |
| `circuits::quantum_volume_circuit` | `circuits.quantum_volume` |
| `circuits::random_circuit` | `circuits.random` |
| `circuits::random_clifford_circuit` | `circuits.random_clifford` |
| `circuits::single_qubit_rotation_circuit` | `circuits.single_qubit_rotation` |
| `circuits::w_state_circuit` | `circuits.w_state` |
| `compile_measurements` | `CompiledSampler` |
| `compile_noisy` | `CompiledSampler` |
| `default_limits` | `default_limits` |
| `density_matrix_expectation_values` | `Simulation.expectation` |
| `engines::homological::noisy_marginals_analytical` | `noisy_marginals_analytical` |
| `engines::spectral_dm::run_spectral_dm_gradient` | `run_spectral_dm_gradient` |
| `engines::spectral_dm::run_spectral_dm_gradient_with_gpu` | `run_spectral_dm_gradient` |
| `gpu::cublas_available` | `GpuContext.cublas_available` |
| `gpu::cusolver_available` | `GpuContext.cusolver_available` |
| `gpu::is_available` | `GpuContext.is_available` |
| `optimization::cubic_cut_bound` | `optimization.MaxCut.solve_classical` |
| `optimization::verify_cut` | `optimization.verify_cut` |
| `parse_qec_program` | `QecProgram.from_text` |
| `parse_stim_circuit` | `QecProgram.from_stim` |
| `run_noisy_expectation_gradient` | `run_noisy_expectation_gradient` |
| `run_qasm` | `run_qasm` |
| `run_qasm_dynamic` | `run_qasm_dynamic` |
| `run_qec_program` | `QecProgram.run` |
| `run_qec_program_reference` | `QecProgram.run_reference` |
| `run_qec_program_with_strategy` | `QecProgram.run` |
| `run_shots_compiled` | `Simulation.shots` |
| `run_shots_noisy` | `Simulation.shots` |
| `run_spd` | `BackendKind.deterministic_pauli` |
| `run_spd_with` | `BackendKind.deterministic_pauli_budget` |
| `run_spp` | `BackendKind.stochastic_pauli` |
| `run_stabilizer_rank` | `BackendKind.stabilizer_rank` |
| `set_default_limits` | `set_default_limits` |
| `sim::calibration::presets::neutral_atom` | `DeviceCalibration.neutral_atom` |
| `sim::calibration::presets::superconducting_transmon` | `DeviceCalibration.superconducting_transmon` |
| `sim::calibration::presets::trapped_ion` | `DeviceCalibration.trapped_ion` |
| `sim::gradient::run_expectation_gradient` | `Simulation.expectation_gradient` |
| `sim::gradient::run_expectation_gradient_shift` | `Simulation.expectation_gradient_shift` |
| `sim::run_batch` | `run_batch` |
| `sim::run_expectation_values` | `Simulation.expectation` |
| `sim::run_observable_expectation` | `Simulation.expectation` |
| `simulate` | `simulate` |
| `simulate_program` | `simulate_program` |
| `stabilizer_overlap_sq` | `stabilizer_overlap_sq` |
<!-- parity-table:end -->
