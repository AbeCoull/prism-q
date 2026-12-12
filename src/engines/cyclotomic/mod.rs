//! Finite field cyclotomic (`Z[w_16, 1/2] -> F_p`) Clifford+T exact equivalence and
//! zero support oracle.
//!
//! Represents a `2^n` Clifford+T statevector as `u32` Montgomery residues modulo 31-bit
//! NTT primes (`4 bytes/amplitude`), enabling exact equivalence checking and zero support
//! queries up to 31 qubits on a 16 GiB GPU (`8.00 GiB` buffer) without rounding drift.
//! Never produces Born probabilities or samples; use dedicated entry points
//! [`check_clifford_t_equivalence`] and [`check_clifford_t_zero_support`] (and their
//! `_with_gpu` counterparts when the `gpu` feature is enabled).

pub(crate) mod field;
pub(crate) mod lower;
#[cfg(test)]
mod tests;

#[cfg(feature = "gpu")]
use std::sync::Arc;

use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::circuit::Circuit;
use crate::error::{PrismError, ResourceKind, Result};
#[cfg(feature = "gpu")]
use crate::gpu::GpuContext;
use crate::limits::{LimitKnob, LimitSource, ResolvedLimits, resource_limit_error};

use field::{PRIMES, PrimeField};
use lower::{
    CyclotomicOp, EncodedOp, OP_CPHASE, OP_CX, OP_CZ, OP_DIAG1Q, OP_H, OP_MAT1Q, OP_S, OP_SDG,
    OP_SWAP, OP_SX, OP_SXDG, OP_T, OP_TDG, OP_X, OP_Y, OP_Z, adjoint_ops, lower_circuit,
    schedule_tiles,
};

/// Largest qubit count supported by the host scalar reference path (`2^26 * 4 B = 256 MiB`).
const MAX_HOST_QUBITS: usize = 26;

/// Largest qubit count supported by the 4-byte-per-amplitude GPU path (`2^31 * 4 B = 8 GiB`
/// fits on a 16 GiB card; wider GPUs may reach up to 34 qubits within VRAM).
#[cfg(feature = "gpu")]
const MAX_GPU_QUBITS: usize = 34;

/// Configuration for [`check_clifford_t_equivalence`] and [`check_clifford_t_zero_support`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CyclotomicOptions {
    /// Number of independent 31-bit NTT primes (`1..=3`, default `1`).
    ///
    /// Collision bound on an inequivalent circuit or nonzero amplitude
    /// drops from `<= 1e-9` (`1` prime) to `<= 1e-18` (`2`) and `<= 1e-27` (`3`),
    /// reusing the same `2^n * 4 B` buffer sequentially with no extra memory.
    pub num_primes: usize,
    /// Accept equivalence up to an exact 16th-root-of-unity global phase (`c^16 == 1 mod p`).
    /// When `false`, requires exact phase `c == 1 (mod p)`.
    pub ignore_global_phase: bool,
    /// Number of computational basis probe inputs for equivalence checking (`>= 1`, default `1`).
    ///
    /// Probe `0` is always `|0...0>`; additional probes test deterministic seeded basis states
    /// and verify that every probe shares the same global phase scalar.
    pub probe_inputs: usize,
    /// Fixed RNG seed for selecting additional basis probes when `probe_inputs > 1`.
    pub probe_seed: u64,
}

impl Default for CyclotomicOptions {
    fn default() -> Self {
        Self {
            num_primes: 1,
            ignore_global_phase: true,
            probe_inputs: 1,
            probe_seed: 42,
        }
    }
}

impl CyclotomicOptions {
    pub fn with_num_primes(mut self, num_primes: usize) -> Self {
        self.num_primes = num_primes;
        self
    }

    pub fn with_ignore_global_phase(mut self, ignore_global_phase: bool) -> Self {
        self.ignore_global_phase = ignore_global_phase;
        self
    }

    pub fn with_probe_inputs(mut self, probe_inputs: usize) -> Self {
        self.probe_inputs = probe_inputs;
        self
    }

    pub fn with_probe_seed(mut self, probe_seed: u64) -> Self {
        self.probe_seed = probe_seed;
        self
    }

    fn validate(&self) -> Result<()> {
        if !(1..=PRIMES.len()).contains(&self.num_primes) {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "cyclotomic num_primes must be in 1..={}, got {}",
                    PRIMES.len(),
                    self.num_primes
                ),
            });
        }
        if self.probe_inputs == 0 {
            return Err(PrismError::InvalidParameter {
                message: "cyclotomic probe_inputs must be at least 1".into(),
            });
        }
        Ok(())
    }
}

/// Result of [`check_clifford_t_equivalence`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CyclotomicEquivalenceReport {
    /// Whether `lhs` and `rhs` agreed across every tested prime and basis probe.
    pub equivalent: bool,
    /// Whether `rhs^\dagger lhs |x> == |x>` held with exact unit phase (`c == 1`) on every probe.
    pub exact_phase: bool,
    pub num_qubits: usize,
    pub num_primes: usize,
    pub probes_run: usize,
    /// Number of 10-qubit (`3lo + 7hi`) tiles scheduled for the combined `rhs^\dagger lhs` stream.
    pub gpu_tiles: usize,
    /// Count of nonzero amplitudes outside the probe basis (or probes disagreeing in phase).
    pub mismatch_count: u64,
    /// Smallest basis state index exhibiting a mismatch, if any.
    pub first_mismatch_basis: Option<u64>,
    pub used_gpu: bool,
}

/// Result of [`check_clifford_t_zero_support`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CyclotomicSupportReport {
    pub num_qubits: usize,
    pub num_primes: usize,
    pub gpu_tiles: usize,
    /// Number of nonzero computational basis amplitudes in `U |0...0>` (max across primes).
    pub support_count: u64,
    /// For each index in `query_bases`, `true` iff the amplitude was nonzero modulo at least one prime.
    pub queried_nonzero: Vec<bool>,
    /// Count of nonzero basis states `x` violating `(x & mask) == expected` when a forbidden mask is given.
    pub forbidden_leak_count: u64,
    /// Smallest leaking basis state index violating `forbidden_mask`, if any.
    pub first_forbidden_basis: Option<u64>,
    pub used_gpu: bool,
}

trait CyclotomicRunner {
    const USED_GPU: bool;
    type Program;

    fn prepare_program(
        &self,
        num_qubits: usize,
        ops: &[CyclotomicOp],
        tiles: &[lower::ScheduledTile],
        field: &PrimeField,
    ) -> Result<Self::Program>;

    fn run_basis(&mut self, basis: u64, program: &Self::Program, field: &PrimeField) -> Result<()>;

    fn reduce_equivalence(&mut self, probe_basis: u64) -> Result<(u32, u64, Option<u64>)>;

    fn reduce_support(
        &mut self,
        forbidden_mask: Option<(u64, u64)>,
    ) -> Result<(u64, u64, Option<u64>)>;

    fn mark_queried_nonzero(
        &mut self,
        query_bases: &[u64],
        queried_nonzero: &mut [bool],
    ) -> Result<()>;
}

struct HostCyclotomicRunner {
    num_qubits: usize,
    state: Vec<u32>,
}

impl HostCyclotomicRunner {
    fn new(num_qubits: usize) -> Self {
        Self {
            num_qubits,
            state: vec![0u32; 1usize << num_qubits],
        }
    }
}

impl CyclotomicRunner for HostCyclotomicRunner {
    const USED_GPU: bool = false;
    type Program = Vec<EncodedOp>;

    fn prepare_program(
        &self,
        _num_qubits: usize,
        ops: &[CyclotomicOp],
        _tiles: &[lower::ScheduledTile],
        field: &PrimeField,
    ) -> Result<Self::Program> {
        Ok(ops
            .iter()
            .map(|&op| EncodedOp::encode(op, field, |q| q as u32))
            .collect())
    }

    fn run_basis(&mut self, basis: u64, program: &Self::Program, field: &PrimeField) -> Result<()> {
        run_host_state(&mut self.state, self.num_qubits, basis, program, field);
        Ok(())
    }

    fn reduce_equivalence(&mut self, probe_basis: u64) -> Result<(u32, u64, Option<u64>)> {
        Ok(reduce_host_equivalence(&self.state, probe_basis))
    }

    fn reduce_support(
        &mut self,
        forbidden_mask: Option<(u64, u64)>,
    ) -> Result<(u64, u64, Option<u64>)> {
        Ok(reduce_host_support(&self.state, forbidden_mask))
    }

    fn mark_queried_nonzero(
        &mut self,
        query_bases: &[u64],
        queried_nonzero: &mut [bool],
    ) -> Result<()> {
        for (dst, &basis) in queried_nonzero.iter_mut().zip(query_bases) {
            if self.state[basis as usize] != 0 {
                *dst = true;
            }
        }
        Ok(())
    }
}

#[cfg(feature = "gpu")]
struct GpuCyclotomicRunner<'a> {
    state: &'a mut crate::gpu::kernels::cyclotomic::CyclotomicGpuState,
}

#[cfg(feature = "gpu")]
impl CyclotomicRunner for GpuCyclotomicRunner<'_> {
    const USED_GPU: bool = true;
    type Program = crate::gpu::kernels::cyclotomic::PreparedGpuProgram;

    fn prepare_program(
        &self,
        num_qubits: usize,
        _ops: &[CyclotomicOp],
        tiles: &[lower::ScheduledTile],
        field: &PrimeField,
    ) -> Result<Self::Program> {
        encode_gpu_program(self.state.context(), num_qubits, tiles, field)
    }

    fn run_basis(&mut self, basis: u64, program: &Self::Program, field: &PrimeField) -> Result<()> {
        self.state.reset_to_basis(basis, field.mont_one)?;
        self.state.run_program(program, field_to_gpu_arg(field))
    }

    fn reduce_equivalence(&mut self, probe_basis: u64) -> Result<(u32, u64, Option<u64>)> {
        self.state.reduce_equivalence(probe_basis)
    }

    fn reduce_support(
        &mut self,
        forbidden_mask: Option<(u64, u64)>,
    ) -> Result<(u64, u64, Option<u64>)> {
        self.state.reduce_support(forbidden_mask)
    }

    fn mark_queried_nonzero(
        &mut self,
        query_bases: &[u64],
        queried_nonzero: &mut [bool],
    ) -> Result<()> {
        if !query_bases.is_empty() {
            let vals = self.state.gather_bases(query_bases)?;
            for (dst, val) in queried_nonzero.iter_mut().zip(vals) {
                if val != 0 {
                    *dst = true;
                }
            }
        }
        Ok(())
    }
}

fn trivial_equivalence_report(
    options: CyclotomicOptions,
    used_gpu: bool,
) -> CyclotomicEquivalenceReport {
    CyclotomicEquivalenceReport {
        equivalent: true,
        exact_phase: true,
        num_qubits: 0,
        num_primes: options.num_primes,
        probes_run: 1,
        gpu_tiles: 0,
        mismatch_count: 0,
        first_mismatch_basis: None,
        used_gpu,
    }
}

fn trivial_support_report(
    query_bases: &[u64],
    forbidden_mask: Option<(u64, u64)>,
    options: CyclotomicOptions,
    used_gpu: bool,
) -> CyclotomicSupportReport {
    let leaked = forbidden_mask.is_some_and(|(_, e)| e != 0);
    CyclotomicSupportReport {
        num_qubits: 0,
        num_primes: options.num_primes,
        gpu_tiles: 0,
        support_count: 1,
        queried_nonzero: vec![true; query_bases.len()],
        forbidden_leak_count: u64::from(leaked),
        first_forbidden_basis: leaked.then_some(0),
        used_gpu,
    }
}

fn run_equivalence_with<R: CyclotomicRunner>(
    runner: &mut R,
    num_qubits: usize,
    combined: &[CyclotomicOp],
    tiles: &[lower::ScheduledTile],
    options: CyclotomicOptions,
) -> Result<CyclotomicEquivalenceReport> {
    let probes = build_basis_probes(num_qubits, options.probe_inputs, options.probe_seed);
    let mut exact_phase = true;
    let mut probes_run = 0usize;

    for prime_idx in 0..options.num_primes {
        let field = PrimeField::for_index(prime_idx);
        let program = runner.prepare_program(num_qubits, combined, tiles, &field)?;
        let mut expected_phase: Option<u32> = None;

        for (probe_i, &basis) in probes.iter().enumerate() {
            probes_run = probes_run.max(probe_i + 1);
            runner.run_basis(basis, &program, &field)?;
            let (probe_amp, mismatch_count, first_mismatch) = runner.reduce_equivalence(basis)?;
            if mismatch_count > 0 {
                return Ok(CyclotomicEquivalenceReport {
                    equivalent: false,
                    exact_phase: false,
                    num_qubits,
                    num_primes: options.num_primes,
                    probes_run,
                    gpu_tiles: tiles.len(),
                    mismatch_count,
                    first_mismatch_basis: first_mismatch,
                    used_gpu: R::USED_GPU,
                });
            }
            let phase_ok = check_probe_phase(
                &field,
                probe_amp,
                options.ignore_global_phase,
                &mut expected_phase,
                &mut exact_phase,
            );
            if !phase_ok {
                return Ok(CyclotomicEquivalenceReport {
                    equivalent: false,
                    exact_phase: false,
                    num_qubits,
                    num_primes: options.num_primes,
                    probes_run,
                    gpu_tiles: tiles.len(),
                    mismatch_count: 1,
                    first_mismatch_basis: Some(basis),
                    used_gpu: R::USED_GPU,
                });
            }
        }
    }

    Ok(CyclotomicEquivalenceReport {
        equivalent: true,
        exact_phase,
        num_qubits,
        num_primes: options.num_primes,
        probes_run,
        gpu_tiles: tiles.len(),
        mismatch_count: 0,
        first_mismatch_basis: None,
        used_gpu: R::USED_GPU,
    })
}

fn run_zero_support_with<R: CyclotomicRunner>(
    runner: &mut R,
    num_qubits: usize,
    ops: &[CyclotomicOp],
    tiles: &[lower::ScheduledTile],
    query_bases: &[u64],
    forbidden_mask: Option<(u64, u64)>,
    options: CyclotomicOptions,
) -> Result<CyclotomicSupportReport> {
    let mut support_count = 0u64;
    let mut queried_nonzero = vec![false; query_bases.len()];
    let mut forbidden_leak_count = 0u64;
    let mut first_forbidden: Option<u64> = None;

    for prime_idx in 0..options.num_primes {
        let field = PrimeField::for_index(prime_idx);
        let program = runner.prepare_program(num_qubits, ops, tiles, &field)?;
        runner.run_basis(0, &program, &field)?;
        let (sup, leak, first_leak) = runner.reduce_support(forbidden_mask)?;
        support_count = support_count.max(sup);
        forbidden_leak_count = forbidden_leak_count.max(leak);
        first_forbidden = match (first_forbidden, first_leak) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        runner.mark_queried_nonzero(query_bases, &mut queried_nonzero)?;
    }

    Ok(CyclotomicSupportReport {
        num_qubits,
        num_primes: options.num_primes,
        gpu_tiles: tiles.len(),
        support_count,
        queried_nonzero,
        forbidden_leak_count,
        first_forbidden_basis: first_forbidden,
        used_gpu: R::USED_GPU,
    })
}

/// Check exact Clifford+T equivalence of `lhs` and `rhs` over `F_p` on the host.
///
/// Computes `rhs^\dagger lhs |x>` for `options.probe_inputs` computational basis states
/// (starting with `|0...0>`) across `options.num_primes` 31-bit NTT primes.
pub fn check_clifford_t_equivalence(
    lhs: &Circuit,
    rhs: &Circuit,
    options: CyclotomicOptions,
) -> Result<CyclotomicEquivalenceReport> {
    options.validate()?;
    if lhs.num_qubits != rhs.num_qubits {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "circuit width mismatch: lhs has {} qubits, rhs has {}",
                lhs.num_qubits, rhs.num_qubits
            ),
        });
    }
    let num_qubits = lhs.num_qubits;
    let combined = combine_equivalence_ops(lhs, rhs)?;
    let tiles = schedule_tiles(num_qubits, &combined);

    if num_qubits == 0 {
        return Ok(trivial_equivalence_report(options, false));
    }
    check_host_budget(num_qubits)?;
    let mut runner = HostCyclotomicRunner::new(num_qubits);
    run_equivalence_with(&mut runner, num_qubits, &combined, &tiles, options)
}

/// Evaluate exact zero support and forbidden syndrome leakage of `circuit |0...0>` over `F_p`
/// on the host.
///
/// When `forbidden_mask` is `Some((mask, expected))`, any nonzero basis state `x` with
/// `(x & mask) != expected` is counted in `forbidden_leak_count`.
pub fn check_clifford_t_zero_support(
    circuit: &Circuit,
    query_bases: &[u64],
    forbidden_mask: Option<(u64, u64)>,
    options: CyclotomicOptions,
) -> Result<CyclotomicSupportReport> {
    options.validate()?;
    let num_qubits = circuit.num_qubits;
    validate_query_bases(num_qubits, query_bases)?;
    let ops = lower_circuit(circuit)?;
    let tiles = schedule_tiles(num_qubits, &ops);

    if num_qubits == 0 {
        return Ok(trivial_support_report(
            query_bases,
            forbidden_mask,
            options,
            false,
        ));
    }
    check_host_budget(num_qubits)?;
    let mut runner = HostCyclotomicRunner::new(num_qubits);
    run_zero_support_with(
        &mut runner,
        num_qubits,
        &ops,
        &tiles,
        query_bases,
        forbidden_mask,
        options,
    )
}

/// Reusable `4 bytes/amplitude` Clifford+T cyclotomic oracle resident on the device.
///
/// Allocates one `2^num_qubits * 4 B` VRAM buffer at construction and reuses it across
/// repeated equivalence and zero support checks without allocating device memory per call.
#[cfg(feature = "gpu")]
pub struct CyclotomicGpuOracle {
    num_qubits: usize,
    runner: Option<crate::gpu::kernels::cyclotomic::CyclotomicGpuState>,
}

#[cfg(feature = "gpu")]
fn field_to_gpu_arg(f: &PrimeField) -> crate::gpu::kernels::cyclotomic::CyclotomicFieldArg {
    crate::gpu::kernels::cyclotomic::CyclotomicFieldArg {
        p: f.p,
        p_inv_neg: f.p_inv_neg,
        w8: f.w8,
        w8_inv: f.w8_inv,
        imag: f.imag,
        neg_imag: f.neg_imag,
        inv_sqrt2: f.inv_sqrt2,
        sx_diag: f.sx_diag,
        sx_off: f.sx_off,
    }
}

#[cfg(feature = "gpu")]
fn encode_gpu_program(
    context: &GpuContext,
    num_qubits: usize,
    tiles: &[lower::ScheduledTile],
    field: &PrimeField,
) -> Result<crate::gpu::kernels::cyclotomic::PreparedGpuProgram> {
    use crate::gpu::kernels::cyclotomic::{
        CyclotomicOpArg, CyclotomicTileSlice, PreparedGpuProgram,
    };
    use lower::{GPU_TILE_LO_QUBITS, GPU_TILE_QUBITS};

    let total_ops: usize = tiles.iter().map(|t| t.ops.len()).sum();
    let mut flat = Vec::with_capacity(total_ops);
    let mut slices = Vec::with_capacity(tiles.len());

    for tile in tiles {
        let offset = u32::try_from(flat.len()).map_err(|_| PrismError::InvalidParameter {
            message: format!("cyclotomic op offset {} exceeds u32::MAX", flat.len()),
        })?;
        let count = u32::try_from(tile.ops.len()).map_err(|_| PrismError::InvalidParameter {
            message: format!(
                "cyclotomic tile op count {} exceeds u32::MAX",
                tile.ops.len()
            ),
        })?;
        let to_arg = |enc: EncodedOp| CyclotomicOpArg {
            kind: enc.kind,
            q0: enc.q0,
            q1: enc.q1,
            c0: enc.c0,
            c1: enc.c1,
            c2: enc.c2,
            c3: enc.c3,
            pad: 0,
        };
        if num_qubits < GPU_TILE_QUBITS {
            for &op in &tile.ops {
                flat.push(to_arg(EncodedOp::encode(op, field, |q| q as u32)));
            }
        } else {
            let hi = tile.hi_qubits;
            for &op in &tile.ops {
                flat.push(to_arg(EncodedOp::encode(op, field, |q| {
                    if q < GPU_TILE_LO_QUBITS {
                        q as u32
                    } else {
                        let pos = hi
                            .iter()
                            .position(|&hq| hq as usize == q)
                            .expect("scheduled op qubit must be resident in tile");
                        (GPU_TILE_LO_QUBITS + pos) as u32
                    }
                })));
            }
        }
        slices.push(CyclotomicTileSlice {
            hi_qubits: tile.hi_qubits,
            op_offset: offset,
            op_count: count,
        });
    }

    PreparedGpuProgram::upload(context, &flat, slices)
}

#[cfg(feature = "gpu")]
impl CyclotomicGpuOracle {
    /// Allocate a resident `2^num_qubits` `u32` Montgomery state buffer on `context`.
    pub fn new(num_qubits: usize, context: Arc<GpuContext>) -> Result<Self> {
        if num_qubits == 0 {
            return Ok(Self {
                num_qubits: 0,
                runner: None,
            });
        }
        check_gpu_budget(&context, num_qubits)?;
        let runner = crate::gpu::kernels::cyclotomic::CyclotomicGpuState::new(context, num_qubits)?;
        Ok(Self {
            num_qubits,
            runner: Some(runner),
        })
    }

    pub fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    /// Check exact Clifford+T equivalence of `lhs` and `rhs` using the resident VRAM buffer.
    pub fn check_equivalence(
        &mut self,
        lhs: &Circuit,
        rhs: &Circuit,
        options: CyclotomicOptions,
    ) -> Result<CyclotomicEquivalenceReport> {
        options.validate()?;
        if lhs.num_qubits != self.num_qubits || rhs.num_qubits != self.num_qubits {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "circuit width mismatch: oracle holds {} qubits, got lhs={} and rhs={}",
                    self.num_qubits, lhs.num_qubits, rhs.num_qubits
                ),
            });
        }
        let num_qubits = self.num_qubits;
        let combined = combine_equivalence_ops(lhs, rhs)?;
        let tiles = schedule_tiles(num_qubits, &combined);

        let Some(state) = self.runner.as_mut() else {
            return Ok(trivial_equivalence_report(options, true));
        };
        let mut runner = GpuCyclotomicRunner { state };
        run_equivalence_with(&mut runner, num_qubits, &combined, &tiles, options)
    }

    /// Evaluate exact zero support and forbidden syndrome leakage using the resident VRAM buffer.
    pub fn check_zero_support(
        &mut self,
        circuit: &Circuit,
        query_bases: &[u64],
        forbidden_mask: Option<(u64, u64)>,
        options: CyclotomicOptions,
    ) -> Result<CyclotomicSupportReport> {
        options.validate()?;
        if circuit.num_qubits != self.num_qubits {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "circuit width mismatch: oracle holds {} qubits, got {}",
                    self.num_qubits, circuit.num_qubits
                ),
            });
        }
        let num_qubits = self.num_qubits;
        validate_query_bases(num_qubits, query_bases)?;
        let ops = lower_circuit(circuit)?;
        let tiles = schedule_tiles(num_qubits, &ops);

        let Some(state) = self.runner.as_mut() else {
            return Ok(trivial_support_report(
                query_bases,
                forbidden_mask,
                options,
                true,
            ));
        };
        let mut runner = GpuCyclotomicRunner { state };
        run_zero_support_with(
            &mut runner,
            num_qubits,
            &ops,
            &tiles,
            query_bases,
            forbidden_mask,
            options,
        )
    }
}

/// GPU Clifford+T exact equivalence oracle (`4 bytes/amplitude` CUDA Montgomery
/// kernel, supporting up to 31 qubits in `8.00 GiB` VRAM).
#[cfg(feature = "gpu")]
pub fn check_clifford_t_equivalence_with_gpu(
    lhs: &Circuit,
    rhs: &Circuit,
    options: CyclotomicOptions,
    context: Arc<GpuContext>,
) -> Result<CyclotomicEquivalenceReport> {
    options.validate()?;
    if lhs.num_qubits != rhs.num_qubits {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "circuit width mismatch: lhs has {} qubits, rhs has {}",
                lhs.num_qubits, rhs.num_qubits
            ),
        });
    }
    let mut oracle = CyclotomicGpuOracle::new(lhs.num_qubits, context)?;
    oracle.check_equivalence(lhs, rhs, options)
}

/// GPU Clifford+T exact zero support and forbidden syndrome oracle (`4 bytes/amplitude`).
#[cfg(feature = "gpu")]
pub fn check_clifford_t_zero_support_with_gpu(
    circuit: &Circuit,
    query_bases: &[u64],
    forbidden_mask: Option<(u64, u64)>,
    options: CyclotomicOptions,
    context: Arc<GpuContext>,
) -> Result<CyclotomicSupportReport> {
    options.validate()?;
    validate_query_bases(circuit.num_qubits, query_bases)?;
    let mut oracle = CyclotomicGpuOracle::new(circuit.num_qubits, context)?;
    oracle.check_zero_support(circuit, query_bases, forbidden_mask, options)
}

fn combine_equivalence_ops(lhs: &Circuit, rhs: &Circuit) -> Result<Vec<CyclotomicOp>> {
    let mut ops = lower_circuit(lhs)?;
    let rhs_ops = lower_circuit(rhs)?;
    ops.extend(adjoint_ops(&rhs_ops));
    Ok(ops)
}

fn validate_query_bases(num_qubits: usize, query_bases: &[u64]) -> Result<()> {
    let limit = if num_qubits >= 64 {
        u64::MAX
    } else {
        (1u64 << num_qubits) - 1
    };
    for &basis in query_bases {
        if basis > limit {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "query basis {basis} out of range for {num_qubits}-qubit register"
                ),
            });
        }
    }
    Ok(())
}

fn check_host_budget(num_qubits: usize) -> Result<()> {
    let limits = ResolvedLimits::process_default();
    let cap = limits.statevector_qubits.value.min(MAX_HOST_QUBITS);
    if num_qubits > cap {
        let source = if cap == MAX_HOST_QUBITS && limits.statevector_qubits.value > MAX_HOST_QUBITS
        {
            LimitSource::Detected
        } else {
            limits.statevector_qubits.source
        };
        return Err(resource_limit_error(
            "cyclotomic",
            "the host cyclotomic F_p statevector",
            ResourceKind::Qubits,
            num_qubits as u128,
            cap as u128,
            LimitKnob::StatevectorQubits,
            source,
        ));
    }
    Ok(())
}

#[cfg(feature = "gpu")]
fn check_gpu_budget(context: &GpuContext, num_qubits: usize) -> Result<()> {
    if num_qubits > MAX_GPU_QUBITS {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "cyclotomic GPU oracle supports up to {MAX_GPU_QUBITS} qubits, got {num_qubits}"
            ),
        });
    }
    let needed = (num_qubits < usize::BITS as usize - 2)
        .then(|| (1usize << num_qubits).saturating_mul(std::mem::size_of::<u32>()));
    context.require_device_bytes(
        "cyclotomic-gpu",
        format!("the {num_qubits}-qubit cyclotomic F_p state on the device"),
        needed,
    )
}

fn build_basis_probes(num_qubits: usize, probe_inputs: usize, seed: u64) -> Vec<u64> {
    let total_states = if num_qubits >= 63 {
        u64::MAX
    } else {
        1u64 << num_qubits
    };
    let count = (probe_inputs as u64).min(total_states) as usize;
    let mut probes = Vec::with_capacity(count);
    probes.push(0);
    if count == 1 {
        return probes;
    }
    let mask = if num_qubits >= 64 {
        u64::MAX
    } else {
        (1u64 << num_qubits) - 1
    };
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    while probes.len() < count {
        let cand = if total_states <= 64 {
            // Enumerate sequentially for tiny registers so probes never spin on collisions.
            probes.len() as u64
        } else {
            rng.random::<u64>() & mask
        };
        if !probes.contains(&cand) {
            probes.push(cand);
        }
    }
    probes
}

fn check_probe_phase(
    field: &PrimeField,
    probe_amp: u32,
    ignore_global_phase: bool,
    expected_phase: &mut Option<u32>,
    exact_phase: &mut bool,
) -> bool {
    if probe_amp != field.mont_one {
        *exact_phase = false;
    }
    let valid_scalar = if ignore_global_phase {
        field.is_16th_root_of_unity(probe_amp)
    } else {
        probe_amp == field.mont_one
    };
    if !valid_scalar {
        return false;
    }
    match *expected_phase {
        None => {
            *expected_phase = Some(probe_amp);
            true
        }
        Some(prev) => prev == probe_amp,
    }
}

pub(crate) fn run_host_state(
    state: &mut [u32],
    num_qubits: usize,
    init_basis: u64,
    ops: &[EncodedOp],
    field: &PrimeField,
) {
    state.fill(0);
    state[init_basis as usize] = field.mont_one;
    let len = 1usize << num_qubits;

    for &op in ops {
        let q0 = op.q0 as usize;
        let q1 = op.q1 as usize;
        match op.kind {
            OP_X => apply_1q_pairs(state, len, q0, |a, b| (b, a)),
            OP_Y => apply_1q_pairs(state, len, q0, |a, b| {
                (
                    field.mont_mul(field.neg_imag, b),
                    field.mont_mul(field.imag, a),
                )
            }),
            OP_Z => apply_1q_one_bit(state, len, q0, |b| field.neg(b)),
            OP_H => apply_1q_pairs(state, len, q0, |a, b| {
                (
                    field.mont_mul(field.inv_sqrt2, field.add(a, b)),
                    field.mont_mul(field.inv_sqrt2, field.sub(a, b)),
                )
            }),
            OP_S => apply_1q_one_bit(state, len, q0, |b| field.mont_mul(field.imag, b)),
            OP_SDG => apply_1q_one_bit(state, len, q0, |b| field.mont_mul(field.neg_imag, b)),
            OP_T => apply_1q_one_bit(state, len, q0, |b| field.mont_mul(field.w8, b)),
            OP_TDG => apply_1q_one_bit(state, len, q0, |b| field.mont_mul(field.w8_inv, b)),
            OP_SX => apply_1q_pairs(state, len, q0, |a, b| {
                (
                    field.add(
                        field.mont_mul(field.sx_diag, a),
                        field.mont_mul(field.sx_off, b),
                    ),
                    field.add(
                        field.mont_mul(field.sx_off, a),
                        field.mont_mul(field.sx_diag, b),
                    ),
                )
            }),
            OP_SXDG => apply_1q_pairs(state, len, q0, |a, b| {
                (
                    field.add(
                        field.mont_mul(field.sx_off, a),
                        field.mont_mul(field.sx_diag, b),
                    ),
                    field.add(
                        field.mont_mul(field.sx_diag, a),
                        field.mont_mul(field.sx_off, b),
                    ),
                )
            }),
            OP_DIAG1Q => {
                let step = 1usize << q0;
                for base in (0..len).step_by(step << 1) {
                    for i in base..base + step {
                        state[i] = field.mont_mul(op.c0, state[i]);
                        state[i + step] = field.mont_mul(op.c1, state[i + step]);
                    }
                }
            }
            OP_MAT1Q => apply_1q_pairs(state, len, q0, |a, b| {
                (
                    field.add(field.mont_mul(op.c0, a), field.mont_mul(op.c1, b)),
                    field.add(field.mont_mul(op.c2, a), field.mont_mul(op.c3, b)),
                )
            }),
            OP_CX => {
                let c_mask = 1usize << q0;
                let t_mask = 1usize << q1;
                for idx in 0..len {
                    if (idx & c_mask) != 0 && (idx & t_mask) == 0 {
                        state.swap(idx, idx | t_mask);
                    }
                }
            }
            OP_CZ => {
                let mask = (1usize << q0) | (1usize << q1);
                for (idx, amp) in state.iter_mut().enumerate() {
                    if (idx & mask) == mask {
                        *amp = field.neg(*amp);
                    }
                }
            }
            OP_SWAP => {
                let m0 = 1usize << q0;
                let m1 = 1usize << q1;
                for idx in 0..len {
                    if (idx & m0) != 0 && (idx & m1) == 0 {
                        state.swap(idx, (idx ^ m0) | m1);
                    }
                }
            }
            OP_CPHASE => {
                let mask = (1usize << q0) | (1usize << q1);
                for (idx, amp) in state.iter_mut().enumerate() {
                    if (idx & mask) == mask {
                        *amp = field.mont_mul(*amp, op.c0);
                    }
                }
            }
            _ => unreachable!("invalid encoded cyclotomic op kind"),
        }
    }
}

#[inline]
fn apply_1q_pairs(state: &mut [u32], len: usize, qubit: usize, f: impl Fn(u32, u32) -> (u32, u32)) {
    let step = 1usize << qubit;
    for base in (0..len).step_by(step << 1) {
        for i in base..base + step {
            let (na, nb) = f(state[i], state[i + step]);
            state[i] = na;
            state[i + step] = nb;
        }
    }
}

#[inline]
fn apply_1q_one_bit(state: &mut [u32], len: usize, qubit: usize, f: impl Fn(u32) -> u32) {
    let step = 1usize << qubit;
    for base in (0..len).step_by(step << 1) {
        for amp in &mut state[base + step..base + (step << 1)] {
            *amp = f(*amp);
        }
    }
}

fn reduce_host_equivalence(state: &[u32], probe_basis: u64) -> (u32, u64, Option<u64>) {
    let mut mismatch_count = 0u64;
    let mut first_mismatch: Option<u64> = None;
    for (idx, &val) in state.iter().enumerate() {
        let b = idx as u64;
        if b != probe_basis && val != 0 {
            mismatch_count += 1;
            if first_mismatch.is_none() {
                first_mismatch = Some(b);
            }
        }
    }
    (state[probe_basis as usize], mismatch_count, first_mismatch)
}

fn reduce_host_support(
    state: &[u32],
    forbidden_mask: Option<(u64, u64)>,
) -> (u64, u64, Option<u64>) {
    let mut support_count = 0u64;
    let mut leak_count = 0u64;
    let mut first_leak: Option<u64> = None;
    for (idx, &val) in state.iter().enumerate() {
        if val != 0 {
            support_count += 1;
            if let Some((mask, expected)) = forbidden_mask {
                let b = idx as u64;
                if (b & mask) != expected {
                    leak_count += 1;
                    if first_leak.is_none() {
                        first_leak = Some(b);
                    }
                }
            }
        }
    }
    (support_count, leak_count, first_leak)
}
