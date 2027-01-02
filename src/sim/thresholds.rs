//! Centralized routing and heuristic thresholds for `src/sim/`.
//!
//! Every `#[cfg(prism_lowered_thresholds)]` override lives in [`DEFAULT`] so the
//! lowered-threshold test lane and native builds share one typed configuration with
//! zero runtime overhead.

/// Compile-time routing, crossover, and sampling heuristic thresholds.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RouteThresholds {
    pub(crate) mps_gate_cut_overhead: f64,
    pub(crate) max_auto_mid_circuit_branch_t: usize,
    pub(crate) min_qubits_for_spd_auto: usize,
    pub(crate) auto_spd_amplitudes_per_term: usize,
    pub(crate) min_factored_stabilizer_qubits: usize,
    pub(crate) min_block_for_factored_stab: usize,
    pub(crate) auto_noisy_exact_mps_max_bond: usize,
    pub(crate) min_noisy_exact_mps_pauli_qubits: usize,
    pub(crate) min_noisy_exact_mps_damping_qubits: usize,
    pub(crate) min_noisy_exact_mps_jump_rate: f64,
    pub(crate) auto_sparse_max_support: usize,
    pub(crate) auto_sparse_high_mps_cost: f64,
    pub(crate) auto_sparse_max_scaled_support: usize,
    pub(crate) auto_sparse_max_probed_support: usize,
    pub(crate) auto_sparse_probe_mps_share: f64,
    pub(crate) min_below_cap_sparse_qubits: usize,
    pub(crate) small_sparse_support_cap: usize,
    pub(crate) small_sparse_log2_bound: usize,
    pub(crate) min_below_cap_exact_mps_qubits: usize,
    pub(crate) auto_exact_mps_max_bond: usize,
    pub(crate) min_auto_pauli_path_qubits: usize,
    pub(crate) max_auto_pauli_path_observables: usize,
    pub(crate) auto_pauli_path_min_damping_ratio: f64,
    pub(crate) auto_pauli_path_min_damping_per_qubit: f64,
    pub(crate) auto_pauli_path_max_terms: usize,
    pub(crate) auto_pauli_path_analytic_l1_tol: f64,
    pub(crate) shift_dag_max_terms: usize,
    pub(crate) min_decomposition_qubits: usize,
    #[cfg(feature = "parallel")]
    pub(crate) min_qubits_for_parallel_splits: usize,
    #[cfg(feature = "parallel")]
    pub(crate) max_parallel_split_depth: usize,
    #[cfg(feature = "parallel")]
    pub(crate) run_split_qubits: usize,
    pub(crate) min_auto_clifford_register_qubits: usize,
    pub(crate) max_pair_masks_per_group: usize,
    pub(crate) min_ptm_cpu_qubits: usize,
    #[cfg(feature = "gpu")]
    pub(crate) min_ptm_gpu_qubits: usize,
    pub(crate) tensor_route_min_qubits: usize,
    pub(crate) tensor_route_mps_cost_per_observable: f64,
    pub(crate) tensor_route_mps_blocks_per_observable: usize,
    pub(crate) tensor_route_mps_blocks_per_cone_gate: usize,
    pub(crate) tensor_plan_mps_cost_per_observable: f64,
    pub(crate) tensor_element_mps_cost: f64,
    pub(crate) tensor_deep_mps_cost: f64,
    pub(crate) tensor_element_deep_mps_cost: f64,
    pub(crate) causal_cone_max_sv_qubits: usize,
    pub(crate) causal_cone_sv_amplitudes_per_mps_unit: f64,
    pub(crate) causal_cone_cluster_mps_overhead: f64,
    pub(crate) dense_mixture_entry_cost: usize,
    pub(crate) mixture_split_planning_entries: usize,
    #[cfg(feature = "parallel")]
    pub(crate) max_parallel_mixture_cluster_qubits: usize,
    pub(crate) register_pass_statevector_amplitudes: f64,
    pub(crate) min_auto_register_expectation_qubits: usize,
    pub(crate) max_register_subset_qubits: usize,
    pub(crate) min_below_cap_hypergraph_qubits: usize,
    pub(crate) enforce_below_cap_hypergraph_obs_cap: bool,
    pub(crate) min_below_cap_orbit_qubits: usize,
    pub(crate) below_cap_orbit_max_dim: usize,
    pub(crate) below_cap_orbit_min_compression: usize,
    pub(crate) zx_auto_max_ops: usize,
    pub(crate) zx_auto_max_edge_ops: usize,
    pub(crate) zx_auto_max_verts: usize,
    pub(crate) zx_auto_max_instructions: usize,
    pub(crate) zx_auto_angle_tol: f64,
    pub(crate) min_below_cap_cpu_real_qubits: usize,
    pub(crate) max_dense_count_bins: usize,
    pub(crate) searched_cdf_max_len: usize,
    #[cfg(feature = "parallel")]
    pub(crate) stabilizer_small_shot_serial_qubits: usize,
    #[cfg(feature = "parallel")]
    pub(crate) min_par_count_walk: usize,
    #[cfg(feature = "parallel")]
    pub(crate) min_count_walk_workers: usize,
    #[cfg(feature = "parallel")]
    pub(crate) min_par_shot_walk: usize,
    #[cfg(feature = "parallel")]
    pub(crate) min_shot_walk_workers: usize,
}

impl RouteThresholds {
    /// Production thresholds calibrated on host benchmarks.
    pub(crate) const NATIVE: Self = Self {
        mps_gate_cut_overhead: 256.0,
        max_auto_mid_circuit_branch_t: 6,
        min_qubits_for_spd_auto: 12,
        auto_spd_amplitudes_per_term: 64,
        min_factored_stabilizer_qubits: 16,
        min_block_for_factored_stab: 2,
        auto_noisy_exact_mps_max_bond: 16,
        min_noisy_exact_mps_pauli_qubits: 16,
        min_noisy_exact_mps_damping_qubits: 18,
        min_noisy_exact_mps_jump_rate: 0.05,
        auto_sparse_max_support: 128,
        auto_sparse_high_mps_cost: 5e4,
        auto_sparse_max_scaled_support: 16_384,
        auto_sparse_max_probed_support: 1 << 20,
        auto_sparse_probe_mps_share: 0.01,
        min_below_cap_sparse_qubits: 16,
        small_sparse_support_cap: 256,
        small_sparse_log2_bound: 8,
        min_below_cap_exact_mps_qubits: 20,
        auto_exact_mps_max_bond: 16,
        min_auto_pauli_path_qubits: 10,
        max_auto_pauli_path_observables: 64,
        auto_pauli_path_min_damping_ratio: 0.04,
        auto_pauli_path_min_damping_per_qubit: 0.4,
        auto_pauli_path_max_terms: 4_096,
        auto_pauli_path_analytic_l1_tol: 1e-3,
        shift_dag_max_terms: 8_192,
        min_decomposition_qubits: 8,
        #[cfg(feature = "parallel")]
        min_qubits_for_parallel_splits: 10,
        #[cfg(feature = "parallel")]
        max_parallel_split_depth: 12,
        #[cfg(feature = "parallel")]
        run_split_qubits: {
            #[cfg(miri)]
            {
                crate::backend::PARALLEL_THRESHOLD_QUBITS
            }
            #[cfg(not(miri))]
            {
                17
            }
        },
        min_auto_clifford_register_qubits: 16,
        max_pair_masks_per_group: 20,
        min_ptm_cpu_qubits: 8,
        #[cfg(feature = "gpu")]
        min_ptm_gpu_qubits: 8,
        tensor_route_min_qubits: 18,
        tensor_route_mps_cost_per_observable: 24e3,
        tensor_route_mps_blocks_per_observable: 24,
        tensor_route_mps_blocks_per_cone_gate: 1,
        tensor_plan_mps_cost_per_observable: 4_000.0,
        tensor_element_mps_cost: 0.5,
        tensor_deep_mps_cost: 1.5e6,
        tensor_element_deep_mps_cost: 6.0,
        causal_cone_max_sv_qubits: 14,
        causal_cone_sv_amplitudes_per_mps_unit: 16.0,
        causal_cone_cluster_mps_overhead: 512.0,
        dense_mixture_entry_cost: 8,
        mixture_split_planning_entries: 8_192,
        #[cfg(feature = "parallel")]
        max_parallel_mixture_cluster_qubits: 10,
        register_pass_statevector_amplitudes: 8.0,
        min_auto_register_expectation_qubits: 12,
        max_register_subset_qubits: 10,
        min_below_cap_hypergraph_qubits: 14,
        enforce_below_cap_hypergraph_obs_cap: true,
        min_below_cap_orbit_qubits: 18,
        below_cap_orbit_max_dim: 16_384,
        below_cap_orbit_min_compression: 64,
        zx_auto_max_ops: 2_000,
        zx_auto_max_edge_ops: 50_000,
        zx_auto_max_verts: 4_000,
        zx_auto_max_instructions: 2_000,
        zx_auto_angle_tol: 1e-12,
        min_below_cap_cpu_real_qubits: 20,
        max_dense_count_bins: 1 << 20,
        searched_cdf_max_len: 1 << 15,
        #[cfg(feature = "parallel")]
        stabilizer_small_shot_serial_qubits: 2048,
        #[cfg(feature = "parallel")]
        min_par_count_walk: 1 << 18,
        #[cfg(feature = "parallel")]
        min_count_walk_workers: 2,
        #[cfg(feature = "parallel")]
        min_par_shot_walk: 1 << 20,
        #[cfg(feature = "parallel")]
        min_shot_walk_workers: 4,
    };

    /// Lowered crossover thresholds used under `--cfg prism_lowered_thresholds` so
    /// small-width correctness suites exercise every routed engine.
    #[cfg(any(prism_lowered_thresholds, test))]
    pub(crate) const LOWERED: Self = Self {
        min_factored_stabilizer_qubits: 6,
        min_auto_clifford_register_qubits: 4,
        tensor_route_min_qubits: 4,
        register_pass_statevector_amplitudes: 1.0,
        min_auto_register_expectation_qubits: 4,
        min_below_cap_hypergraph_qubits: 4,
        enforce_below_cap_hypergraph_obs_cap: false,
        min_below_cap_orbit_qubits: 4,
        below_cap_orbit_min_compression: 2,
        min_below_cap_cpu_real_qubits: 4,
        max_dense_count_bins: 1 << 4,
        ..Self::NATIVE
    };
}

/// Active routing thresholds for the current build configuration.
#[cfg(not(prism_lowered_thresholds))]
pub(crate) const DEFAULT: RouteThresholds = RouteThresholds::NATIVE;

/// Active routing thresholds for the current build configuration.
#[cfg(prism_lowered_thresholds)]
pub(crate) const DEFAULT: RouteThresholds = RouteThresholds::LOWERED;

/// Fixed cost of one gate at one cut in `mps_apply_cost` units, standing for the
/// per-gate work (tensor reshapes, gauge moves, allocation) a small bond does not
/// amortize. Fit on 85 circuits at 32 to 64 qubits: about 4 us per gate cut against
/// about 15 ns per unit of bond cubed.
/// Bracketed by `auto/expectation_above_cap` (`hea_l2/64` against `su4_brick_d6/64`).
pub(crate) const MPS_GATE_CUT_OVERHEAD: f64 = DEFAULT.mps_gate_cut_overhead;

/// Most T gates, guarded ones included, at which `Auto` samples a circuit past the
/// statevector cap on the stabilizer-rank branches when its measurements stay in place.
/// Bracketed by `auto/clifford_t_price` (`rank_mid/mid_32q_t6_16shots` and `rank_mid/mid_32q_t8_4shots` on the branches, `auto_mid/guarded_s_32q_t{6,8}` on the route `Auto` takes).
pub(crate) const MAX_AUTO_MID_CIRCUIT_BRANCH_T: usize = DEFAULT.max_auto_mid_circuit_branch_t;

/// Bracketed by `auto/crossover` (`spd_10q_8t`, `spd_12q_8t` and `spd_16q_8t` rows).
pub(crate) const MIN_QUBITS_FOR_SPD_AUTO: usize = DEFAULT.min_qubits_for_spd_auto;

/// Statevector amplitude updates one SPD term step is priced at when `Auto` answers
/// marginals.
/// Bracketed by `auto/crossover` (`spd_wide_*` rows).
pub(crate) const AUTO_SPD_AMPLITUDES_PER_TERM: usize = DEFAULT.auto_spd_amplitudes_per_term;

/// Bracketed by `auto/crossover` (`fstab_*` rows).
pub(crate) const MIN_FACTORED_STABILIZER_QUBITS: usize = DEFAULT.min_factored_stabilizer_qubits;

/// No bench row brackets this yet.
pub(crate) const MIN_BLOCK_FOR_FACTORED_STAB: usize = DEFAULT.min_block_for_factored_stab;

/// Maximum exact MPS bond dimension for automatic noisy trajectory routing.
pub(crate) const AUTO_NOISY_EXACT_MPS_MAX_BOND: usize = DEFAULT.auto_noisy_exact_mps_max_bond;

/// Cap of a low-bond noisy MPS run over its bond bound. Swap routing moves sites off the
/// layout the bound was read on, and an intermediate cut can need more.
pub(crate) const AUTO_NOISY_MPS_CAP_HEADROOM: usize = 4;

/// Fidelity below which a low-bond noisy MPS run stops and repeats on the statevector,
/// one minus the rounding a run without truncation accumulates.
pub(crate) const AUTO_NOISY_MPS_FIDELITY_FLOOR: f64 = 1.0 - 1e-14;

/// Minimum width for low-bond MPS trajectories under Pauli noise.
pub(crate) const MIN_NOISY_EXACT_MPS_PAULI_QUBITS: usize = DEFAULT.min_noisy_exact_mps_pauli_qubits;

/// Minimum width for low-bond MPS trajectories under damping noise.
pub(crate) const MIN_NOISY_EXACT_MPS_DAMPING_QUBITS: usize =
    DEFAULT.min_noisy_exact_mps_damping_qubits;

/// Summed event probability per shot below which damping noise stays on the host
/// statevector, whose shots share one no-jump walk until their first jump.
pub(crate) const MIN_NOISY_EXACT_MPS_JUMP_RATE: f64 = DEFAULT.min_noisy_exact_mps_jump_rate;

/// Entry bound under which `Auto` takes the sparse map over the MPS past the
/// statevector cap.
/// Bracketed by `auto/sparse_support_shots` (`wide_k6/64` against `wide_k12/64`).
pub(crate) const AUTO_SPARSE_MAX_SUPPORT: usize = DEFAULT.auto_sparse_max_support;

/// MPS work estimate above which `Auto` scales the sparse support probe cap past
/// [`AUTO_SPARSE_MAX_SUPPORT`].
pub(crate) const AUTO_SPARSE_HIGH_MPS_COST: f64 = DEFAULT.auto_sparse_high_mps_cost;

/// Upper bound on the sparse support probe cap scaled by MPS cost.
pub(crate) const AUTO_SPARSE_MAX_SCALED_SUPPORT: usize = DEFAULT.auto_sparse_max_scaled_support;

/// Upper bound on the sparse support the last probe before the MPS may reach.
pub(crate) const AUTO_SPARSE_MAX_PROBED_SUPPORT: usize = DEFAULT.auto_sparse_max_probed_support;

/// Most sparse entry updates that probe may need past the scaled cap, per unit of
/// estimated MPS work. An update costs about 10 ns and a unit about 15 ns, but the
/// estimate can run 40 times high, so the share leaves room for that.
/// Bracketed by `auto/sparse_support_shots` (`multiplier_8x8` against `qaoa_3reg_40`).
pub(crate) const AUTO_SPARSE_PROBE_MPS_SHARE: f64 = DEFAULT.auto_sparse_probe_mps_share;

/// Pauli strings one Hamiltonian term may spread to before a single shift gradient
/// stops compiling and runs the shifted evaluations.
/// Bracketed by `gradient/shift_wide` (`qaoa_3reg_40q_p2` against `hea_l2_40q`).
pub(crate) const SHIFT_DAG_MAX_TERMS: usize = DEFAULT.shift_dag_max_terms;

/// Minimum qubit count for below-cap automatic routing to the sparse backend.
pub(crate) const MIN_BELOW_CAP_SPARSE_QUBITS: usize = DEFAULT.min_below_cap_sparse_qubits;

/// Active basis-state cap for the fixed-capacity dry-run sparse probe and exact
/// branching-gate sparse routing below the statevector cap.
pub(crate) const SMALL_SPARSE_SUPPORT_CAP: usize = DEFAULT.small_sparse_support_cap;

/// `log2(SMALL_SPARSE_SUPPORT_CAP)`: branching-gate count below which active support
/// cannot exceed [`SMALL_SPARSE_SUPPORT_CAP`] along any measurement branch.
pub(crate) const SMALL_SPARSE_LOG2_BOUND: usize = DEFAULT.small_sparse_log2_bound;

/// Minimum qubit count for below-cap exact nearest-neighbor MPS routing.
pub(crate) const MIN_BELOW_CAP_EXACT_MPS_QUBITS: usize = DEFAULT.min_below_cap_exact_mps_qubits;

/// Maximum exact 1D MPS bond dimension routed below the statevector cap.
pub(crate) const AUTO_EXACT_MPS_MAX_BOND: usize = DEFAULT.auto_exact_mps_max_bond;

/// Minimum qubit count for automatic noisy expectation routing to `PauliPath`.
pub(crate) const MIN_AUTO_PAULI_PATH_QUBITS: usize = DEFAULT.min_auto_pauli_path_qubits;

/// Maximum observable count per call routed automatically to `PauliPath`.
pub(crate) const MAX_AUTO_PAULI_PATH_OBSERVABLES: usize = DEFAULT.max_auto_pauli_path_observables;

/// Minimum ratio of total channel damping to non-Clifford rotations for automatic
/// noisy `PauliPath` routing.
pub(crate) const AUTO_PAULI_PATH_MIN_DAMPING_RATIO: f64 = DEFAULT.auto_pauli_path_min_damping_ratio;

/// Minimum average damping per qubit for automatic noisy `PauliPath` routing.
pub(crate) const AUTO_PAULI_PATH_MIN_DAMPING_PER_QUBIT: f64 =
    DEFAULT.auto_pauli_path_min_damping_per_qubit;

/// Per-observable term budget for automatic budgeted `PauliPath` routing.
pub(crate) const AUTO_PAULI_PATH_MAX_TERMS: usize = DEFAULT.auto_pauli_path_max_terms;

/// Target L1 truncation error bound for automatic analytic noisy `PauliPath`.
pub(crate) const AUTO_PAULI_PATH_ANALYTIC_L1_TOL: f64 = DEFAULT.auto_pauli_path_analytic_l1_tol;

/// Width from which independent-subsystem decomposition runs.
pub(crate) const MIN_DECOMPOSITION_QUBITS: usize = DEFAULT.min_decomposition_qubits;

/// Width from which the two branches of a split may run on separate workers.
#[cfg(feature = "parallel")]
pub(crate) const MIN_QUBITS_FOR_PARALLEL_SPLITS: usize = DEFAULT.min_qubits_for_parallel_splits;

/// Splits that may hand their two branches to separate workers, counted from the root.
#[cfg(feature = "parallel")]
pub(crate) const MAX_PARALLEL_SPLIT_DEPTH: usize = DEFAULT.max_parallel_split_depth;

/// Width below which separate runs split across Rayon workers.
/// Bracketed by `batch/hea_l2_sweep` (`run_batch/16` and `run_batch/18` against `loop`).
#[cfg(all(feature = "parallel", not(miri)))]
pub(crate) const RUN_SPLIT_QUBITS: usize = DEFAULT.run_split_qubits;
#[cfg(all(feature = "parallel", miri))]
pub(crate) const RUN_SPLIT_QUBITS: usize = DEFAULT.run_split_qubits;

/// Shots for each worker from which a noisy dynamic program of 18 qubits splits across
/// workers, halved for each qubit fewer down to 15.
///
/// One shot can run far longer than the rest, through a loop or a deep branch, and a split
/// holds it to one worker with serial kernels. On 24 workers a deep branch taken by few
/// shots took up to 104% of the unsplit time at 24 shots; at 48 it and a retry loop took
/// 47% to 66%. The halving was measured at its own counts, 24, 12 and 6 shots at 17, 16 and
/// 15 qubits, where a split took at most 81%.
/// `dynamic/rus_noisy/18q/64` times a split run and `retry_18q/4`, a different program, one
/// too short to split.
#[cfg(feature = "parallel")]
pub(crate) const DYNAMIC_SPLIT_SHOTS_PER_WORKER: usize = 2;

/// Fewest workers [`DYNAMIC_SPLIT_SHOTS_PER_WORKER`] is counted for. A small pool does not
/// cross over earlier: with 8 workers the same loop took 112% to 162% of the unsplit time
/// at 8 shots, and the branch 114% at 16.
#[cfg(feature = "parallel")]
pub(crate) const DYNAMIC_SPLIT_MIN_WORKERS: usize = 24;

/// Narrowest register `Auto` samples through the Clifford register rather than the
/// statevector.
/// No bench row brackets this yet.
pub(crate) const MIN_AUTO_CLIFFORD_REGISTER_QUBITS: usize =
    DEFAULT.min_auto_clifford_register_qubits;

/// Pair-expansion budget per commuting group.
/// Bracketed by `expectation/pauli_sum_grouped` (`grouped/16`, `grouped/20`).
pub(crate) const MAX_PAIR_MASKS_PER_GROUP: usize = DEFAULT.max_pair_masks_per_group;

/// Width from which CPU noisy exact density-matrix queries route to the PTM path.
pub(crate) const MIN_PTM_CPU_QUBITS: usize = DEFAULT.min_ptm_cpu_qubits;

/// Width from which GPU noisy exact density-matrix queries route to the PTM path.
#[cfg(feature = "gpu")]
pub(crate) const MIN_PTM_GPU_QUBITS: usize = DEFAULT.min_ptm_gpu_qubits;

/// Width from which an `Auto` expectation terminal tries the scalar tensor path first.
/// Bracketed by `expectation/pauli_sum` (`16` against `18` and `20`).
pub(crate) const TENSOR_ROUTE_MIN_QUBITS: usize = DEFAULT.tensor_route_min_qubits;

/// MPS work per observable, in `mps_apply_cost` units, from which an `Auto` expectation
/// above the statevector cap plans the scalar tensor route before running MPS.
/// Bracketed by `auto/expectation_above_cap` (`tfim_s4/32` and `su4_brick_d4/64` against `brickwork_d8_local/64` and `brickwork_d8_local/128`).
pub(crate) const TENSOR_ROUTE_MPS_COST_PER_OBSERVABLE: f64 =
    DEFAULT.tensor_route_mps_cost_per_observable;

/// Block-start cuts per observable from which the same route also weighs circuits under
/// the estimate floor.
pub(crate) const TENSOR_ROUTE_MPS_BLOCKS_PER_OBSERVABLE: usize =
    DEFAULT.tensor_route_mps_blocks_per_observable;

/// Block-start cuts per entangling gate in the observables' light cones required before
/// the dry run.
pub(crate) const TENSOR_ROUTE_MPS_BLOCKS_PER_CONE_GATE: usize =
    DEFAULT.tensor_route_mps_blocks_per_cone_gate;

/// Fixed `mps_apply_cost` units per observable for scalar tensor planning (`plan_pairs`).
pub(crate) const TENSOR_PLAN_MPS_COST_PER_OBSERVABLE: f64 =
    DEFAULT.tensor_plan_mps_cost_per_observable;

/// `mps_apply_cost` units one planned tensor-network element costs.
/// Bracketed by `auto/expectation_above_cap` (`brickwork_d8_local/128` against `brickwork_d10_zz/48`).
pub(crate) const TENSOR_ELEMENT_MPS_COST: f64 = DEFAULT.tensor_element_mps_cost;

/// `mps_apply_cost` from which its units run several times faster, on wide bonds where the
/// SVD and GEMM kernels fork. Units past it buy planned elements at
/// [`TENSOR_ELEMENT_DEEP_MPS_COST`]. Bracketed by `brickwork_circuit(48, d)` under eight
/// two-local `Z` observables (the tensor network wins at 11 layers and loses at 12).
pub(crate) const TENSOR_DEEP_MPS_COST: f64 = DEFAULT.tensor_deep_mps_cost;

/// Units past [`TENSOR_DEEP_MPS_COST`] that one planned tensor-network element costs.
pub(crate) const TENSOR_ELEMENT_DEEP_MPS_COST: f64 = DEFAULT.tensor_element_deep_mps_cost;

/// Maximum cluster width (in qubits) for causal cone clustering on exact 1D MPS circuits.
pub(crate) const CAUSAL_CONE_MAX_SV_QUBITS: usize = DEFAULT.causal_cone_max_sv_qubits;

/// Statevector amplitude updates priced at one `mps_apply_cost` unit when comparing
/// clustered causal cone statevector work against exact 1D MPS.
pub(crate) const CAUSAL_CONE_SV_AMPLITUDES_PER_MPS_UNIT: f64 =
    DEFAULT.causal_cone_sv_amplitudes_per_mps_unit;

/// Fixed per-cluster setup overhead in `mps_apply_cost` units for causal cone clustering
/// on exact 1D MPS circuits.
pub(crate) const CAUSAL_CONE_CLUSTER_MPS_OVERHEAD: f64 = DEFAULT.causal_cone_cluster_mps_overhead;

/// Cost of one density matrix entry update on the dense engine, below
/// [`MIN_PTM_CPU_QUBITS`], in entry updates of the Pauli transfer engine.
pub(crate) const DENSE_MIXTURE_ENTRY_COST: usize = DEFAULT.dense_mixture_entry_cost;

/// Density matrix entry updates per gate and observable that a merged noisy cone must cost
/// before a split into narrower cones is planned, which bounds planning to a few percent.
/// Bracketed by `expectation/causal_cone_prepass` (`noisy_dm_split_zz4` against `noisy_dm_merged_zz3` and `noisy_dm_merged_xyz6`).
pub(crate) const MIXTURE_SPLIT_PLANNING_ENTRIES: usize = DEFAULT.mixture_split_planning_entries;

/// Widest noisy cone cluster evaluated concurrently with its siblings.
#[cfg(feature = "parallel")]
pub(crate) const MAX_PARALLEL_MIXTURE_CLUSTER_QUBITS: usize =
    DEFAULT.max_parallel_mixture_cluster_qubits;

/// Ratio of statevector amplitudes to Clifford register units used to decide register vs
/// dense sampling.
/// Bracketed by `auto/clifford_t_price` (register side only).
pub(crate) const REGISTER_PASS_STATEVECTOR_AMPLITUDES: f64 =
    DEFAULT.register_pass_statevector_amplitudes;

/// Width from which `Auto` tries Clifford register expectation evaluation.
pub(crate) const MIN_AUTO_REGISTER_EXPECTATION_QUBITS: usize =
    DEFAULT.min_auto_register_expectation_qubits;

/// Maximum subset width for Clifford register subset probability readout.
pub(crate) const MAX_REGISTER_SUBSET_QUBITS: usize = DEFAULT.max_register_subset_qubits;

/// Minimum width for `HypergraphC3` routing below the statevector cap.
pub(crate) const MIN_BELOW_CAP_HYPERGRAPH_QUBITS: usize = DEFAULT.min_below_cap_hypergraph_qubits;

/// Minimum width for `DickeEngine` (`TwinBlocks`) orbit routing below the statevector cap.
pub(crate) const MIN_BELOW_CAP_ORBIT_QUBITS: usize = DEFAULT.min_below_cap_orbit_qubits;

/// Reduced dimension ceiling for `TwinBlocks` routing below the statevector cap.
pub(crate) const BELOW_CAP_ORBIT_MAX_DIM: usize = DEFAULT.below_cap_orbit_max_dim;

/// Minimum compression factor `2^n / reduced_dim` for `TwinBlocks` routing below the cap.
pub(crate) const BELOW_CAP_ORBIT_MIN_COMPRESSION: usize = DEFAULT.below_cap_orbit_min_compression;

/// Deterministic budget caps for automatic ZX phase teleportation.
pub(crate) const ZX_AUTO_MAX_OPS: usize = DEFAULT.zx_auto_max_ops;
pub(crate) const ZX_AUTO_MAX_EDGE_OPS: usize = DEFAULT.zx_auto_max_edge_ops;
pub(crate) const ZX_AUTO_MAX_VERTS: usize = DEFAULT.zx_auto_max_verts;
pub(crate) const ZX_AUTO_MAX_INSTRUCTIONS: usize = DEFAULT.zx_auto_max_instructions;
pub(crate) const ZX_AUTO_ANGLE_TOL: f64 = DEFAULT.zx_auto_angle_tol;

/// Minimum qubit count for CPU `Auto` promotion to `RealStatevectorBackend` below the
/// statevector cap.
/// Bracketed by `auto/real_below_cap` (promoted side only).
pub(crate) const MIN_BELOW_CAP_CPU_REAL_QUBITS: usize = DEFAULT.min_below_cap_cpu_real_qubits;

/// Maximum number of bins for dense count aggregation before falling back to sparse maps.
pub(crate) const MAX_DENSE_COUNT_BINS: usize = DEFAULT.max_dense_count_bins;

/// CDF length cutoff switching from searched CDF draws to sorted-merge draws.
pub(crate) const SEARCHED_CDF_MAX_LEN: usize = DEFAULT.searched_cdf_max_len;

/// Width cutoff below which small-shot stabilizer batches stay serial.
#[cfg(feature = "parallel")]
pub(crate) const STABILIZER_SMALL_SHOT_SERIAL_QUBITS: usize =
    DEFAULT.stabilizer_small_shot_serial_qubits;

/// Entries of a terminal distribution from which the walk for counts splits.
/// Bracketed by `run_counts_terminal/nonclifford_reversed_20q` (split side only).
#[cfg(feature = "parallel")]
pub(crate) const MIN_PAR_COUNT_WALK: usize = DEFAULT.min_par_count_walk;

/// Workers from which the walk for counts splits. Two already win: the serial walk checks
/// sign and ties at every entry, which the split leaves to the chunks that hold a draw.
#[cfg(feature = "parallel")]
pub(crate) const MIN_COUNT_WALK_WORKERS: usize = DEFAULT.min_count_walk_workers;

/// Entries from which the walk for shots splits. Its serial walk is lighter than the one for
/// counts, and at `2^18` entries the split ran 12% slower.
#[cfg(feature = "parallel")]
pub(crate) const MIN_PAR_SHOT_WALK: usize = DEFAULT.min_par_shot_walk;

/// Workers from which the walk for shots splits: it makes three passes against one, and ran
/// 40% slower on two workers.
#[cfg(feature = "parallel")]
pub(crate) const MIN_SHOT_WALK_WORKERS: usize = DEFAULT.min_shot_walk_workers;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lowered_thresholds_do_not_exceed_native() {
        let n = RouteThresholds::NATIVE;
        let l = RouteThresholds::LOWERED;
        assert!(l.min_factored_stabilizer_qubits <= n.min_factored_stabilizer_qubits);
        assert!(l.min_auto_clifford_register_qubits <= n.min_auto_clifford_register_qubits);
        assert!(l.tensor_route_min_qubits <= n.tensor_route_min_qubits);
        assert!(l.register_pass_statevector_amplitudes <= n.register_pass_statevector_amplitudes);
        assert!(l.min_auto_register_expectation_qubits <= n.min_auto_register_expectation_qubits);
        assert!(l.min_below_cap_hypergraph_qubits <= n.min_below_cap_hypergraph_qubits);
        assert!(l.min_below_cap_orbit_qubits <= n.min_below_cap_orbit_qubits);
        assert!(l.below_cap_orbit_min_compression <= n.below_cap_orbit_min_compression);
        assert!(l.min_below_cap_cpu_real_qubits <= n.min_below_cap_cpu_real_qubits);
        assert!(l.max_dense_count_bins <= n.max_dense_count_bins);
    }
}
