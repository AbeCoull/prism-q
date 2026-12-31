//! Predicated Clifford tableau transposed across 64 shots.
//!
//! Packs 64 independent shots into each `u64` word in a qubit-major layout so
//! conditional gates, guarded regions, and dynamic control flow run
//! branchlessly with exact RNG parity against [`StabilizerBackend`].
//!
//! [`StabilizerBackend`]: crate::backend::stabilizer::StabilizerBackend

use std::cell::RefCell;

use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::circuit::dynamic::{
    Action, BinaryOp, ClassicalExpr, ClassicalValue, DynamicProgram, Terminator, UnaryOp,
};
use crate::circuit::{Circuit, ClassicalCondition, Instruction};
use crate::error::{PrismError, Result};
use crate::gates::Gate;
use crate::limits::ResolvedLimits;
use crate::metadata::{ResolvedBackend, RunMetadata};
use crate::rng::mix_seed;

use super::shots::ShotsResult;

/// Upper qubit bound where the 64-shot qubit-major working set stays within L3 cache.
pub(crate) const MAX_QUBITS: usize = 256;

/// Minimum shot count needed to amortize 64-lane SIMD execution over single-shot tableaux.
pub(crate) const MIN_SHOTS: usize = 16;

/// Target aggregate working set across concurrent Rayon workers to avoid L3 thrashing.
#[cfg(feature = "parallel")]
const L3_TARGET_BYTES: usize = 16 * 1024 * 1024;

/// Bytes held by one 64-shot tableau workspace at `num_qubits`.
pub(crate) fn working_set_bytes(num_qubits: usize) -> usize {
    let stride = (2 * num_qubits).next_multiple_of(4);
    (2 * num_qubits * stride + stride + 2 * num_qubits + 3 * stride) * size_of::<u64>()
}

fn memory_budget_bytes(limits: &ResolvedLimits) -> u128 {
    if limits.statevector_qubits.value >= 124 {
        u128::MAX
    } else {
        16u128 << limits.statevector_qubits.value
    }
}

fn is_supported_gate(gate: &Gate) -> bool {
    matches!(
        gate,
        Gate::Id
            | Gate::X
            | Gate::Y
            | Gate::Z
            | Gate::H
            | Gate::S
            | Gate::Sdg
            | Gate::SX
            | Gate::SXdg
            | Gate::Cx
            | Gate::Cz
            | Gate::Swap
    )
}

fn instructions_supported(instructions: &[Instruction]) -> bool {
    instructions.iter().all(|inst| match inst {
        Instruction::Gate { gate, .. } | Instruction::Conditional { gate, .. } => {
            is_supported_gate(gate)
        }
        Instruction::Measure { .. } | Instruction::Reset { .. } | Instruction::Barrier { .. } => {
            true
        }
        Instruction::Region(region) => instructions_supported(region.body()),
        Instruction::Save { .. } => false,
    })
}

/// Whether `circuit` qualifies for batched 64-shot predicated tableau execution.
pub(crate) fn circuit_eligible(
    circuit: &Circuit,
    num_shots: usize,
    limits: &ResolvedLimits,
) -> bool {
    (1..=MAX_QUBITS).contains(&circuit.num_qubits)
        && num_shots >= MIN_SHOTS
        && (working_set_bytes(circuit.num_qubits) as u128) <= memory_budget_bytes(limits)
        && instructions_supported(&circuit.instructions)
}

/// Whether `program` with fused `block_instructions` qualifies for batched 64-shot execution.
pub(crate) fn program_eligible(
    program: &DynamicProgram,
    block_instructions: &[&[Instruction]],
    num_shots: usize,
    limits: &ResolvedLimits,
) -> bool {
    let n = program.num_qubits();
    (1..=MAX_QUBITS).contains(&n)
        && num_shots >= MIN_SHOTS
        && (working_set_bytes(n) as u128) <= memory_budget_bytes(limits)
        && program.blocks().iter().all(|block| {
            block
                .actions
                .iter()
                .all(|action| !matches!(action, Action::Rotation { .. }))
        })
        && block_instructions
            .iter()
            .all(|instructions| instructions_supported(instructions))
}

#[inline]
pub(super) fn two_slices_mut(
    buf: &mut [u64],
    s: usize,
    a: usize,
    b: usize,
) -> (&mut [u64], &mut [u64]) {
    assert_ne!(a, b);
    if a < b {
        let (left, right) = buf.split_at_mut(b * s);
        (&mut left[a * s..(a + 1) * s], &mut right[..s])
    } else {
        let (left, right) = buf.split_at_mut(a * s);
        (&mut right[..s], &mut left[b * s..(b + 1) * s])
    }
}

#[cfg(target_arch = "x86_64")]
pub(super) mod avx2 {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn apply_x(z: &[u64], phase: &mut [u64], mask: u64) {
        let len = phase.len();
        assert_eq!(z.len(), len);
        assert_eq!(len % 4, 0);
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe {
            let vm = _mm256_set1_epi64x(mask as i64);
            let mut r = 0;
            while r < len {
                let vz = _mm256_loadu_si256(z.as_ptr().add(r).cast());
                let vp = _mm256_loadu_si256(phase.as_ptr().add(r).cast());
                let np = _mm256_xor_si256(vp, _mm256_and_si256(vz, vm));
                _mm256_storeu_si256(phase.as_mut_ptr().add(r).cast(), np);
                r += 4;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn apply_z(x: &[u64], phase: &mut [u64], mask: u64) {
        let len = phase.len();
        assert_eq!(x.len(), len);
        assert_eq!(len % 4, 0);
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe {
            let vm = _mm256_set1_epi64x(mask as i64);
            let mut r = 0;
            while r < len {
                let vx = _mm256_loadu_si256(x.as_ptr().add(r).cast());
                let vp = _mm256_loadu_si256(phase.as_ptr().add(r).cast());
                let np = _mm256_xor_si256(vp, _mm256_and_si256(vx, vm));
                _mm256_storeu_si256(phase.as_mut_ptr().add(r).cast(), np);
                r += 4;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn apply_y(x: &[u64], z: &[u64], phase: &mut [u64], mask: u64) {
        let len = phase.len();
        assert_eq!(x.len(), len);
        assert_eq!(z.len(), len);
        assert_eq!(len % 4, 0);
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe {
            let vm = _mm256_set1_epi64x(mask as i64);
            let mut r = 0;
            while r < len {
                let vx = _mm256_loadu_si256(x.as_ptr().add(r).cast());
                let vz = _mm256_loadu_si256(z.as_ptr().add(r).cast());
                let vp = _mm256_loadu_si256(phase.as_ptr().add(r).cast());
                let np = _mm256_xor_si256(vp, _mm256_and_si256(_mm256_xor_si256(vx, vz), vm));
                _mm256_storeu_si256(phase.as_mut_ptr().add(r).cast(), np);
                r += 4;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn apply_h(x: &mut [u64], z: &mut [u64], phase: &mut [u64], mask: u64) {
        let len = phase.len();
        assert_eq!(x.len(), len);
        assert_eq!(z.len(), len);
        assert_eq!(len % 4, 0);
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe {
            let vm = _mm256_set1_epi64x(mask as i64);
            let mut r = 0;
            while r < len {
                let vx = _mm256_loadu_si256(x.as_ptr().add(r).cast());
                let vz = _mm256_loadu_si256(z.as_ptr().add(r).cast());
                let vp = _mm256_loadu_si256(phase.as_ptr().add(r).cast());
                let np = _mm256_xor_si256(vp, _mm256_and_si256(_mm256_and_si256(vx, vz), vm));
                let diff = _mm256_and_si256(_mm256_xor_si256(vx, vz), vm);
                _mm256_storeu_si256(phase.as_mut_ptr().add(r).cast(), np);
                _mm256_storeu_si256(x.as_mut_ptr().add(r).cast(), _mm256_xor_si256(vx, diff));
                _mm256_storeu_si256(z.as_mut_ptr().add(r).cast(), _mm256_xor_si256(vz, diff));
                r += 4;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn apply_s(x: &[u64], z: &mut [u64], phase: &mut [u64], mask: u64) {
        let len = phase.len();
        assert_eq!(x.len(), len);
        assert_eq!(z.len(), len);
        assert_eq!(len % 4, 0);
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe {
            let vm = _mm256_set1_epi64x(mask as i64);
            let mut r = 0;
            while r < len {
                let vx = _mm256_loadu_si256(x.as_ptr().add(r).cast());
                let vz = _mm256_loadu_si256(z.as_ptr().add(r).cast());
                let vp = _mm256_loadu_si256(phase.as_ptr().add(r).cast());
                let xm = _mm256_and_si256(vx, vm);
                let np = _mm256_xor_si256(vp, _mm256_and_si256(xm, vz));
                _mm256_storeu_si256(phase.as_mut_ptr().add(r).cast(), np);
                _mm256_storeu_si256(z.as_mut_ptr().add(r).cast(), _mm256_xor_si256(vz, xm));
                r += 4;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn apply_sdg(x: &[u64], z: &mut [u64], phase: &mut [u64], mask: u64) {
        let len = phase.len();
        assert_eq!(x.len(), len);
        assert_eq!(z.len(), len);
        assert_eq!(len % 4, 0);
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe {
            let vm = _mm256_set1_epi64x(mask as i64);
            let mut r = 0;
            while r < len {
                let vx = _mm256_loadu_si256(x.as_ptr().add(r).cast());
                let vz = _mm256_loadu_si256(z.as_ptr().add(r).cast());
                let vp = _mm256_loadu_si256(phase.as_ptr().add(r).cast());
                let xm = _mm256_and_si256(vx, vm);
                let np = _mm256_xor_si256(vp, _mm256_andnot_si256(vz, xm));
                _mm256_storeu_si256(phase.as_mut_ptr().add(r).cast(), np);
                _mm256_storeu_si256(z.as_mut_ptr().add(r).cast(), _mm256_xor_si256(vz, xm));
                r += 4;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn apply_sx(x: &mut [u64], z: &[u64], phase: &mut [u64], mask: u64) {
        let len = phase.len();
        assert_eq!(x.len(), len);
        assert_eq!(z.len(), len);
        assert_eq!(len % 4, 0);
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe {
            let vm = _mm256_set1_epi64x(mask as i64);
            let mut r = 0;
            while r < len {
                let vx = _mm256_loadu_si256(x.as_ptr().add(r).cast());
                let vz = _mm256_loadu_si256(z.as_ptr().add(r).cast());
                let vp = _mm256_loadu_si256(phase.as_ptr().add(r).cast());
                let zm = _mm256_and_si256(vz, vm);
                let np = _mm256_xor_si256(vp, _mm256_andnot_si256(vx, zm));
                _mm256_storeu_si256(phase.as_mut_ptr().add(r).cast(), np);
                _mm256_storeu_si256(x.as_mut_ptr().add(r).cast(), _mm256_xor_si256(vx, zm));
                r += 4;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn apply_sxdg(x: &mut [u64], z: &[u64], phase: &mut [u64], mask: u64) {
        let len = phase.len();
        assert_eq!(x.len(), len);
        assert_eq!(z.len(), len);
        assert_eq!(len % 4, 0);
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe {
            let vm = _mm256_set1_epi64x(mask as i64);
            let mut r = 0;
            while r < len {
                let vx = _mm256_loadu_si256(x.as_ptr().add(r).cast());
                let vz = _mm256_loadu_si256(z.as_ptr().add(r).cast());
                let vp = _mm256_loadu_si256(phase.as_ptr().add(r).cast());
                let zm = _mm256_and_si256(vz, vm);
                let np = _mm256_xor_si256(vp, _mm256_and_si256(vx, zm));
                _mm256_storeu_si256(phase.as_mut_ptr().add(r).cast(), np);
                _mm256_storeu_si256(x.as_mut_ptr().add(r).cast(), _mm256_xor_si256(vx, zm));
                r += 4;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn apply_cx(
        xc: &[u64],
        xt: &mut [u64],
        zc: &mut [u64],
        zt: &[u64],
        phase: &mut [u64],
        mask: u64,
    ) {
        let len = phase.len();
        assert_eq!(xc.len(), len);
        assert_eq!(xt.len(), len);
        assert_eq!(zc.len(), len);
        assert_eq!(zt.len(), len);
        assert_eq!(len % 4, 0);
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe {
            let vm = _mm256_set1_epi64x(mask as i64);
            let mut r = 0;
            while r < len {
                let vxc = _mm256_loadu_si256(xc.as_ptr().add(r).cast());
                let vxt = _mm256_loadu_si256(xt.as_ptr().add(r).cast());
                let vzc = _mm256_loadu_si256(zc.as_ptr().add(r).cast());
                let vzt = _mm256_loadu_si256(zt.as_ptr().add(r).cast());
                let vp = _mm256_loadu_si256(phase.as_ptr().add(r).cast());
                let xcm = _mm256_and_si256(vxc, vm);
                let ztm = _mm256_and_si256(vzt, vm);
                let pflip =
                    _mm256_andnot_si256(_mm256_xor_si256(vxt, vzc), _mm256_and_si256(xcm, vzt));
                _mm256_storeu_si256(
                    phase.as_mut_ptr().add(r).cast(),
                    _mm256_xor_si256(vp, pflip),
                );
                _mm256_storeu_si256(xt.as_mut_ptr().add(r).cast(), _mm256_xor_si256(vxt, xcm));
                _mm256_storeu_si256(zc.as_mut_ptr().add(r).cast(), _mm256_xor_si256(vzc, ztm));
                r += 4;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn apply_cz(
        xa: &[u64],
        xb: &[u64],
        za: &mut [u64],
        zb: &mut [u64],
        phase: &mut [u64],
        mask: u64,
    ) {
        let len = phase.len();
        assert_eq!(xa.len(), len);
        assert_eq!(xb.len(), len);
        assert_eq!(za.len(), len);
        assert_eq!(zb.len(), len);
        assert_eq!(len % 4, 0);
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe {
            let vm = _mm256_set1_epi64x(mask as i64);
            let mut r = 0;
            while r < len {
                let vxa = _mm256_loadu_si256(xa.as_ptr().add(r).cast());
                let vxb = _mm256_loadu_si256(xb.as_ptr().add(r).cast());
                let vza = _mm256_loadu_si256(za.as_ptr().add(r).cast());
                let vzb = _mm256_loadu_si256(zb.as_ptr().add(r).cast());
                let vp = _mm256_loadu_si256(phase.as_ptr().add(r).cast());
                let xam = _mm256_and_si256(vxa, vm);
                let xbm = _mm256_and_si256(vxb, vm);
                let pflip =
                    _mm256_and_si256(_mm256_and_si256(xam, vxb), _mm256_xor_si256(vza, vzb));
                _mm256_storeu_si256(
                    phase.as_mut_ptr().add(r).cast(),
                    _mm256_xor_si256(vp, pflip),
                );
                _mm256_storeu_si256(za.as_mut_ptr().add(r).cast(), _mm256_xor_si256(vza, xbm));
                _mm256_storeu_si256(zb.as_mut_ptr().add(r).cast(), _mm256_xor_si256(vzb, xam));
                r += 4;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn apply_swap(
        xa: &mut [u64],
        xb: &mut [u64],
        za: &mut [u64],
        zb: &mut [u64],
        mask: u64,
    ) {
        let len = xa.len();
        assert_eq!(xb.len(), len);
        assert_eq!(za.len(), len);
        assert_eq!(zb.len(), len);
        assert_eq!(len % 4, 0);
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe {
            let vm = _mm256_set1_epi64x(mask as i64);
            let mut r = 0;
            while r < len {
                let vxa = _mm256_loadu_si256(xa.as_ptr().add(r).cast());
                let vxb = _mm256_loadu_si256(xb.as_ptr().add(r).cast());
                let vza = _mm256_loadu_si256(za.as_ptr().add(r).cast());
                let vzb = _mm256_loadu_si256(zb.as_ptr().add(r).cast());
                let dx = _mm256_and_si256(_mm256_xor_si256(vxa, vxb), vm);
                let dz = _mm256_and_si256(_mm256_xor_si256(vza, vzb), vm);
                _mm256_storeu_si256(xa.as_mut_ptr().add(r).cast(), _mm256_xor_si256(vxa, dx));
                _mm256_storeu_si256(xb.as_mut_ptr().add(r).cast(), _mm256_xor_si256(vxb, dx));
                _mm256_storeu_si256(za.as_mut_ptr().add(r).cast(), _mm256_xor_si256(vza, dz));
                _mm256_storeu_si256(zb.as_mut_ptr().add(r).cast(), _mm256_xor_si256(vzb, dz));
                r += 4;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn rowmul_qubit_sweep(
        sx: u64,
        sz: u64,
        row_mask: &[u64],
        dx: &mut [u64],
        dz: &mut [u64],
        acc_lo: &mut [u64],
        acc_hi: &mut [u64],
    ) {
        let len = row_mask.len();
        assert_eq!(dx.len(), len);
        assert_eq!(dz.len(), len);
        assert_eq!(acc_lo.len(), len);
        assert_eq!(acc_hi.len(), len);
        assert_eq!(len % 4, 0);
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe {
            let vsx = _mm256_set1_epi64x(sx as i64);
            let vsz = _mm256_set1_epi64x(sz as i64);
            let mut r = 0;
            while r < len {
                let rm = _mm256_loadu_si256(row_mask.as_ptr().add(r).cast());
                let x1 = _mm256_and_si256(vsx, rm);
                let z1 = _mm256_and_si256(vsz, rm);
                let x2 = _mm256_loadu_si256(dx.as_ptr().add(r).cast());
                let z2 = _mm256_loadu_si256(dz.as_ptr().add(r).cast());
                let x3 = _mm256_xor_si256(x1, x2);
                let z3 = _mm256_xor_si256(z1, z2);
                _mm256_storeu_si256(dx.as_mut_ptr().add(r).cast(), x3);
                _mm256_storeu_si256(dz.as_mut_ptr().add(r).cast(), z3);

                let y1 = _mm256_and_si256(x1, z1);
                let y2 = _mm256_and_si256(x2, z2);
                let y3 = _mm256_and_si256(x3, z3);
                let lo_q = _mm256_xor_si256(_mm256_xor_si256(y1, y2), y3);
                let hi_q = _mm256_xor_si256(
                    _mm256_or_si256(
                        _mm256_and_si256(y1, y2),
                        _mm256_andnot_si256(_mm256_or_si256(y1, y2), y3),
                    ),
                    _mm256_and_si256(z1, x2),
                );
                let alo = _mm256_loadu_si256(acc_lo.as_ptr().add(r).cast());
                let ahi = _mm256_loadu_si256(acc_hi.as_ptr().add(r).cast());
                let carry = _mm256_and_si256(alo, lo_q);
                _mm256_storeu_si256(
                    acc_lo.as_mut_ptr().add(r).cast(),
                    _mm256_xor_si256(alo, lo_q),
                );
                _mm256_storeu_si256(
                    acc_hi.as_mut_ptr().add(r).cast(),
                    _mm256_xor_si256(ahi, _mm256_xor_si256(hi_q, carry)),
                );
                r += 4;
            }
        }
    }
}

/// 64-shot qubit-major stabilizer tableau with reusable measurement scratch buffers.
struct HyperTableau64 {
    n: usize,
    row_stride: usize,
    x: Vec<u64>,
    z: Vec<u64>,
    phase: Vec<u64>,
    scratch_x: Vec<u64>,
    scratch_z: Vec<u64>,
    row_mask: Vec<u64>,
    acc_lo: Vec<u64>,
    acc_hi: Vec<u64>,
    pivots: Vec<(usize, u64)>,
    #[cfg(target_arch = "x86_64")]
    use_avx2: bool,
}

impl HyperTableau64 {
    fn empty() -> Self {
        Self {
            n: 0,
            row_stride: 0,
            x: Vec::new(),
            z: Vec::new(),
            phase: Vec::new(),
            scratch_x: Vec::new(),
            scratch_z: Vec::new(),
            row_mask: Vec::new(),
            acc_lo: Vec::new(),
            acc_hi: Vec::new(),
            pivots: Vec::new(),
            #[cfg(target_arch = "x86_64")]
            use_avx2: is_x86_feature_detected!("avx2"),
        }
    }

    fn resize_and_reset(&mut self, n: usize) {
        let stride = (2 * n).next_multiple_of(4);
        self.n = n;
        self.row_stride = stride;
        let xz_len = n * stride;
        self.x.resize(xz_len, 0);
        self.z.resize(xz_len, 0);
        self.phase.resize(stride, 0);
        self.scratch_x.resize(n, 0);
        self.scratch_z.resize(n, 0);
        self.row_mask.resize(stride, 0);
        self.acc_lo.resize(stride, 0);
        self.acc_hi.resize(stride, 0);
        self.x.fill(0);
        self.z.fill(0);
        self.phase.fill(0);
        for q in 0..n {
            self.x[q * stride + q] = u64::MAX;
            self.z[q * stride + n + q] = u64::MAX;
        }
    }

    #[inline(always)]
    fn apply_gate(&mut self, gate: &Gate, targets: &[usize], mask: u64) {
        if mask == 0 {
            return;
        }
        match gate {
            Gate::Id => {}
            Gate::X => self.apply_x(targets[0], mask),
            Gate::Y => self.apply_y(targets[0], mask),
            Gate::Z => self.apply_z(targets[0], mask),
            Gate::H => self.apply_h(targets[0], mask),
            Gate::S => self.apply_s(targets[0], mask),
            Gate::Sdg => self.apply_sdg(targets[0], mask),
            Gate::SX => self.apply_sx(targets[0], mask),
            Gate::SXdg => self.apply_sxdg(targets[0], mask),
            Gate::Cx => self.apply_cx(targets[0], targets[1], mask),
            Gate::Cz => self.apply_cz(targets[0], targets[1], mask),
            Gate::Swap => self.apply_swap(targets[0], targets[1], mask),
            Gate::T
            | Gate::Tdg
            | Gate::Rx(_)
            | Gate::Ry(_)
            | Gate::Rz(_)
            | Gate::P(_)
            | Gate::Rzz(_)
            | Gate::Cu(_)
            | Gate::Mcu(_)
            | Gate::Fused(_)
            | Gate::BatchPhase(_)
            | Gate::BatchRzz(_)
            | Gate::DiagonalBatch(_)
            | Gate::MultiFused(_)
            | Gate::Fused2q(_)
            | Gate::Multi2q(_)
            | Gate::QftBlock { .. }
            | Gate::PauliRot(_)
            | Gate::MultiPauliRot(_)
            | Gate::Unitary(_) => unreachable!("non-Clifford gate filtered out by eligibility"),
        }
    }

    #[inline(always)]
    fn apply_x(&mut self, q: usize, mask: u64) {
        let s = self.row_stride;
        let z = &self.z[q * s..(q + 1) * s];
        let phase = &mut self.phase[..s];
        #[cfg(target_arch = "x86_64")]
        if self.use_avx2 {
            // SAFETY: AVX2 detected.
            unsafe { avx2::apply_x(z, phase, mask) };
            return;
        }
        for r in 0..2 * self.n {
            phase[r] ^= z[r] & mask;
        }
    }

    #[inline(always)]
    fn apply_z(&mut self, q: usize, mask: u64) {
        let s = self.row_stride;
        let x = &self.x[q * s..(q + 1) * s];
        let phase = &mut self.phase[..s];
        #[cfg(target_arch = "x86_64")]
        if self.use_avx2 {
            // SAFETY: AVX2 detected.
            unsafe { avx2::apply_z(x, phase, mask) };
            return;
        }
        for r in 0..2 * self.n {
            phase[r] ^= x[r] & mask;
        }
    }

    #[inline(always)]
    fn apply_y(&mut self, q: usize, mask: u64) {
        let s = self.row_stride;
        let x = &self.x[q * s..(q + 1) * s];
        let z = &self.z[q * s..(q + 1) * s];
        let phase = &mut self.phase[..s];
        #[cfg(target_arch = "x86_64")]
        if self.use_avx2 {
            // SAFETY: AVX2 detected.
            unsafe { avx2::apply_y(x, z, phase, mask) };
            return;
        }
        for r in 0..2 * self.n {
            phase[r] ^= (x[r] ^ z[r]) & mask;
        }
    }

    #[inline(always)]
    fn apply_h(&mut self, q: usize, mask: u64) {
        let s = self.row_stride;
        let x = &mut self.x[q * s..(q + 1) * s];
        let z = &mut self.z[q * s..(q + 1) * s];
        let phase = &mut self.phase[..s];
        #[cfg(target_arch = "x86_64")]
        if self.use_avx2 {
            // SAFETY: AVX2 detected.
            unsafe { avx2::apply_h(x, z, phase, mask) };
            return;
        }
        for r in 0..2 * self.n {
            let xr = x[r];
            let zr = z[r];
            phase[r] ^= (xr & zr) & mask;
            let diff = (xr ^ zr) & mask;
            x[r] = xr ^ diff;
            z[r] = zr ^ diff;
        }
    }

    #[inline(always)]
    fn apply_s(&mut self, q: usize, mask: u64) {
        let s = self.row_stride;
        let x = &self.x[q * s..(q + 1) * s];
        let z = &mut self.z[q * s..(q + 1) * s];
        let phase = &mut self.phase[..s];
        #[cfg(target_arch = "x86_64")]
        if self.use_avx2 {
            // SAFETY: AVX2 detected.
            unsafe { avx2::apply_s(x, z, phase, mask) };
            return;
        }
        for r in 0..2 * self.n {
            let xm = x[r] & mask;
            phase[r] ^= xm & z[r];
            z[r] ^= xm;
        }
    }

    #[inline(always)]
    fn apply_sdg(&mut self, q: usize, mask: u64) {
        let s = self.row_stride;
        let x = &self.x[q * s..(q + 1) * s];
        let z = &mut self.z[q * s..(q + 1) * s];
        let phase = &mut self.phase[..s];
        #[cfg(target_arch = "x86_64")]
        if self.use_avx2 {
            // SAFETY: AVX2 detected.
            unsafe { avx2::apply_sdg(x, z, phase, mask) };
            return;
        }
        for r in 0..2 * self.n {
            let xm = x[r] & mask;
            phase[r] ^= xm & !z[r];
            z[r] ^= xm;
        }
    }

    #[inline(always)]
    fn apply_sx(&mut self, q: usize, mask: u64) {
        let s = self.row_stride;
        let x = &mut self.x[q * s..(q + 1) * s];
        let z = &self.z[q * s..(q + 1) * s];
        let phase = &mut self.phase[..s];
        #[cfg(target_arch = "x86_64")]
        if self.use_avx2 {
            // SAFETY: AVX2 detected.
            unsafe { avx2::apply_sx(x, z, phase, mask) };
            return;
        }
        for r in 0..2 * self.n {
            let zm = z[r] & mask;
            phase[r] ^= !x[r] & zm;
            x[r] ^= zm;
        }
    }

    #[inline(always)]
    fn apply_sxdg(&mut self, q: usize, mask: u64) {
        let s = self.row_stride;
        let x = &mut self.x[q * s..(q + 1) * s];
        let z = &self.z[q * s..(q + 1) * s];
        let phase = &mut self.phase[..s];
        #[cfg(target_arch = "x86_64")]
        if self.use_avx2 {
            // SAFETY: AVX2 detected.
            unsafe { avx2::apply_sxdg(x, z, phase, mask) };
            return;
        }
        for r in 0..2 * self.n {
            let zm = z[r] & mask;
            phase[r] ^= x[r] & zm;
            x[r] ^= zm;
        }
    }

    #[inline(always)]
    fn apply_cx(&mut self, ctrl: usize, tgt: usize, mask: u64) {
        let s = self.row_stride;
        let (xc, xt) = two_slices_mut(&mut self.x, s, ctrl, tgt);
        let (zc, zt) = two_slices_mut(&mut self.z, s, ctrl, tgt);
        let phase = &mut self.phase[..s];
        #[cfg(target_arch = "x86_64")]
        if self.use_avx2 {
            // SAFETY: AVX2 detected.
            unsafe { avx2::apply_cx(xc, xt, zc, zt, phase, mask) };
            return;
        }
        for r in 0..2 * self.n {
            let xcm = xc[r] & mask;
            let ztm = zt[r] & mask;
            phase[r] ^= xcm & zt[r] & !(xt[r] ^ zc[r]);
            xt[r] ^= xcm;
            zc[r] ^= ztm;
        }
    }

    #[inline(always)]
    fn apply_cz(&mut self, a: usize, b: usize, mask: u64) {
        let s = self.row_stride;
        let (xa, xb) = two_slices_mut(&mut self.x, s, a, b);
        let (za, zb) = two_slices_mut(&mut self.z, s, a, b);
        let phase = &mut self.phase[..s];
        #[cfg(target_arch = "x86_64")]
        if self.use_avx2 {
            // SAFETY: AVX2 detected.
            unsafe { avx2::apply_cz(xa, xb, za, zb, phase, mask) };
            return;
        }
        for r in 0..2 * self.n {
            let xam = xa[r] & mask;
            let xbm = xb[r] & mask;
            phase[r] ^= xam & xb[r] & (za[r] ^ zb[r]);
            za[r] ^= xbm;
            zb[r] ^= xam;
        }
    }

    #[inline(always)]
    fn apply_swap(&mut self, a: usize, b: usize, mask: u64) {
        let s = self.row_stride;
        let (xa, xb) = two_slices_mut(&mut self.x, s, a, b);
        let (za, zb) = two_slices_mut(&mut self.z, s, a, b);
        #[cfg(target_arch = "x86_64")]
        if self.use_avx2 {
            // SAFETY: AVX2 detected.
            unsafe { avx2::apply_swap(xa, xb, za, zb, mask) };
            return;
        }
        for r in 0..2 * self.n {
            let dx = (xa[r] ^ xb[r]) & mask;
            let dz = (za[r] ^ zb[r]) & mask;
            xa[r] ^= dx;
            xb[r] ^= dx;
            za[r] ^= dz;
            zb[r] ^= dz;
        }
    }

    fn pred_measure(&mut self, q: usize, active_mask: u64, rngs: &mut [ChaCha8Rng]) -> u64 {
        if active_mask == 0 {
            return 0;
        }
        let n = self.n;
        let stride = self.row_stride;
        let qx_base = q * stride;

        self.pivots.clear();
        let mut unassigned = active_mask;
        let mut any_random = 0u64;
        for p in n..2 * n {
            let hit = self.x[qx_base + p] & unassigned;
            if hit != 0 {
                self.pivots.push((p, hit));
                unassigned &= !hit;
                any_random |= hit;
                if unassigned == 0 {
                    break;
                }
            }
        }
        let det_mask = active_mask & !any_random;
        let mut outcomes = 0u64;

        if any_random != 0 {
            let mut scratch_phase = 0u64;
            if self.pivots.len() == 1 {
                let (p, pm) = self.pivots[0];
                scratch_phase = self.phase[p] & pm;
                for k in 0..n {
                    self.scratch_x[k] = self.x[k * stride + p] & pm;
                    self.scratch_z[k] = self.z[k * stride + p] & pm;
                }
            } else {
                self.scratch_x[..n].fill(0);
                self.scratch_z[..n].fill(0);
                for &(p, pm) in &self.pivots {
                    scratch_phase |= self.phase[p] & pm;
                    for k in 0..n {
                        self.scratch_x[k] |= self.x[k * stride + p] & pm;
                        self.scratch_z[k] |= self.z[k * stride + p] & pm;
                    }
                }
            }

            let mut any_row_mask = 0u64;
            for r in 0..2 * n {
                let rm = self.x[qx_base + r] & any_random;
                self.row_mask[r] = rm;
                any_row_mask |= rm;
            }
            for r in 2 * n..stride {
                self.row_mask[r] = 0;
            }
            for &(p, pm) in &self.pivots {
                self.row_mask[p] &= !pm;
            }

            if any_row_mask != 0 {
                self.acc_lo[..stride].fill(0);
                self.acc_hi[..stride].fill(0);
                for k in 0..n {
                    let sx = self.scratch_x[k];
                    let sz = self.scratch_z[k];
                    if (sx | sz) == 0 {
                        continue;
                    }
                    let dx = &mut self.x[k * stride..(k + 1) * stride];
                    let dz = &mut self.z[k * stride..(k + 1) * stride];
                    #[cfg(target_arch = "x86_64")]
                    if self.use_avx2 {
                        // SAFETY: AVX2 detected.
                        unsafe {
                            avx2::rowmul_qubit_sweep(
                                sx,
                                sz,
                                &self.row_mask[..stride],
                                dx,
                                dz,
                                &mut self.acc_lo[..stride],
                                &mut self.acc_hi[..stride],
                            );
                        }
                        continue;
                    }
                    for r in 0..2 * n {
                        let rm = self.row_mask[r];
                        if rm == 0 {
                            continue;
                        }
                        let x1 = sx & rm;
                        let z1 = sz & rm;
                        let x2 = dx[r];
                        let z2 = dz[r];
                        let x3 = x1 ^ x2;
                        let z3 = z1 ^ z2;
                        dx[r] = x3;
                        dz[r] = z3;
                        let y1 = x1 & z1;
                        let y2 = x2 & z2;
                        let y3 = x3 & z3;
                        let lo_q = y1 ^ y2 ^ y3;
                        let hi_q = ((y1 & y2) | (!(y1 | y2) & y3)) ^ (z1 & x2);
                        let carry = self.acc_lo[r] & lo_q;
                        self.acc_lo[r] ^= lo_q;
                        self.acc_hi[r] ^= hi_q ^ carry;
                    }
                }
                for r in 0..2 * n {
                    let rm = self.row_mask[r];
                    self.phase[r] ^= (scratch_phase & rm) ^ self.acc_hi[r];
                }
            }

            let mut rand_outcomes = 0u64;
            let mut rem = any_random;
            while rem != 0 {
                let lane = rem.trailing_zeros() as usize;
                if rngs[lane].random::<bool>() {
                    rand_outcomes |= 1u64 << lane;
                }
                rem &= rem - 1;
            }

            for &(p, pm) in &self.pivots {
                let dest = p - n;
                let keep = !pm;
                for k in 0..n {
                    let base = k * stride;
                    self.x[base + dest] = (self.x[base + dest] & keep) | (self.scratch_x[k] & pm);
                    self.z[base + dest] = (self.z[base + dest] & keep) | (self.scratch_z[k] & pm);
                    self.x[base + p] &= keep;
                    self.z[base + p] &= keep;
                }
                self.phase[dest] = (self.phase[dest] & keep) | (scratch_phase & pm);
                self.z[qx_base + p] |= pm;
                self.phase[p] = (self.phase[p] & keep) | (rand_outcomes & pm);
            }
            outcomes |= rand_outcomes;
        }

        if det_mask != 0 {
            self.scratch_x[..n].fill(0);
            self.scratch_z[..n].fill(0);
            let mut acc_phase = 0u64;
            for i in 0..n {
                let rm = self.x[qx_base + i] & det_mask;
                if rm == 0 {
                    continue;
                }
                let r = i + n;
                let mut acc_lo = 0u64;
                let mut acc_hi = 0u64;
                for k in 0..n {
                    let x1 = self.x[k * stride + r] & rm;
                    let z1 = self.z[k * stride + r] & rm;
                    let x2 = self.scratch_x[k];
                    let z2 = self.scratch_z[k];
                    let x3 = x1 ^ x2;
                    let z3 = z1 ^ z2;
                    self.scratch_x[k] = x3;
                    self.scratch_z[k] = z3;
                    let y1 = x1 & z1;
                    let y2 = x2 & z2;
                    let y3 = x3 & z3;
                    let lo_q = y1 ^ y2 ^ y3;
                    let hi_q = ((y1 & y2) | (!(y1 | y2) & y3)) ^ (z1 & x2);
                    let carry = acc_lo & lo_q;
                    acc_lo ^= lo_q;
                    acc_hi ^= hi_q ^ carry;
                }
                acc_phase ^= (self.phase[r] & rm) ^ acc_hi;
            }
            outcomes |= acc_phase & det_mask;
        }

        outcomes
    }
}

thread_local! {
    static SCRATCH: RefCell<HyperTableau64> = RefCell::new(HyperTableau64::empty());
}

pub(super) fn eval_classical_condition(c: &ClassicalCondition, cbits: &[u64], active: u64) -> u64 {
    match c {
        ClassicalCondition::BitIsOne(bit) => cbits[*bit] & active,
        ClassicalCondition::BitIsZero(bit) => !cbits[*bit] & active,
        ClassicalCondition::RegisterEquals {
            offset,
            size,
            value,
        }
        | ClassicalCondition::RegisterNotEquals {
            offset,
            size,
            value,
        } => {
            let mut eq = if *size < 64 && (*value >> *size) != 0 {
                0
            } else {
                let mut mask = active;
                let low = (*size).min(64);
                for i in 0..low {
                    let bit_word = cbits[*offset + i];
                    if (*value >> i) & 1 != 0 {
                        mask &= bit_word;
                    } else {
                        mask &= !bit_word;
                    }
                }
                for i in 64..*size {
                    mask &= !cbits[*offset + i];
                }
                mask
            };
            if matches!(c, ClassicalCondition::RegisterNotEquals { .. }) {
                eq = active & !eq;
            }
            eq
        }
        ClassicalCondition::Parity { bits, expected } => {
            let mut acc = 0u64;
            for &bit in bits.iter() {
                acc ^= cbits[bit];
            }
            if *expected {
                acc & active
            } else {
                !acc & active
            }
        }
    }
}

fn exec_instructions(
    ht: &mut HyperTableau64,
    instructions: &[Instruction],
    active: u64,
    cbits: &mut [u64],
    rngs: &mut [ChaCha8Rng],
) {
    for inst in instructions {
        match inst {
            Instruction::Gate { gate, targets } => ht.apply_gate(gate, targets, active),
            Instruction::Conditional {
                condition,
                gate,
                targets,
            } => {
                let m = eval_classical_condition(condition, cbits, active);
                if m != 0 {
                    ht.apply_gate(gate, targets, m);
                }
            }
            Instruction::Measure {
                qubit,
                classical_bit,
            } => {
                let m = ht.pred_measure(*qubit, active, rngs);
                cbits[*classical_bit] = (cbits[*classical_bit] & !active) | m;
            }
            Instruction::Reset { qubit } => {
                let m = ht.pred_measure(*qubit, active, rngs);
                if m != 0 {
                    ht.apply_x(*qubit, m);
                }
            }
            Instruction::Barrier { .. } => {}
            Instruction::Region(region) => {
                let m = eval_classical_condition(region.condition(), cbits, active);
                if m != 0 {
                    exec_instructions(ht, region.body(), m, cbits, rngs);
                }
            }
            Instruction::Save { .. } => unreachable!("save points filtered out by eligibility"),
        }
    }
}

/// Evaluate `expr` across all `active` lanes as a 1-bit mask when every
/// subexpression is guaranteed to produce a non-float `{0, 1}` value (`Bool`
/// or `Int(0 | 1)`).
///
/// Only strictly `{0, 1}` non-float expressions satisfy both
/// `truthy() == (bit == 1)` and `(to_int() & 1 == 1) == (bit == 1)` and agree
/// with full-width integer semantics under `BitAnd`/`BitOr`/`BitXor`. All
/// other expressions return `None` so callers fall back to per-lane
/// `ClassicalExpr::eval`.
fn try_eval_bool_expr(expr: &ClassicalExpr, active: u64, cbits: &[u64]) -> Option<u64> {
    match expr {
        ClassicalExpr::Const(ClassicalValue::Bool(value)) => Some(if *value { active } else { 0 }),
        ClassicalExpr::Const(ClassicalValue::Int(0)) => Some(0),
        ClassicalExpr::Const(ClassicalValue::Int(1)) => Some(active),
        ClassicalExpr::Const(_) => None,
        ClassicalExpr::Bit(bit) => Some(cbits[*bit] & active),
        ClassicalExpr::Unary {
            op: UnaryOp::Not,
            operand,
        } => Some(active & !try_eval_bool_expr(operand, active, cbits)?),
        ClassicalExpr::Binary { op, lhs, rhs } => match op {
            BinaryOp::And | BinaryOp::BitAnd => {
                let l = try_eval_bool_expr(lhs, active, cbits)?;
                let r = try_eval_bool_expr(rhs, active, cbits)?;
                Some(l & r)
            }
            BinaryOp::Or | BinaryOp::BitOr => {
                let l = try_eval_bool_expr(lhs, active, cbits)?;
                let r = try_eval_bool_expr(rhs, active, cbits)?;
                Some(l | r)
            }
            BinaryOp::BitXor => {
                let l = try_eval_bool_expr(lhs, active, cbits)?;
                let r = try_eval_bool_expr(rhs, active, cbits)?;
                Some(l ^ r)
            }
            _ => None,
        },
        _ => None,
    }
}

fn unpack_lane_cbits(cbits: &[u64], lane: usize, out: &mut [bool]) {
    let bit = 1u64 << lane;
    for (slot, &word) in out.iter_mut().zip(cbits.iter()) {
        *slot = (word & bit) != 0;
    }
}

fn eval_expr_truthy_mask(
    expr: &ClassicalExpr,
    active: u64,
    cbits: &[u64],
    vars: &[Vec<ClassicalValue>],
    shot_cbits: &mut [bool],
) -> Result<u64> {
    if let Some(mask) = try_eval_bool_expr(expr, active, cbits) {
        return Ok(mask);
    }
    let mut out = 0u64;
    let mut rem = active;
    while rem != 0 {
        let lane = rem.trailing_zeros() as usize;
        unpack_lane_cbits(cbits, lane, shot_cbits);
        let lane_vars = vars.get(lane).map_or(&[][..], Vec::as_slice);
        if expr.eval(shot_cbits, lane_vars)?.truthy() {
            out |= 1u64 << lane;
        }
        rem &= rem - 1;
    }
    Ok(out)
}

fn unpack_wave_shots(cbits: &[u64], wave_len: usize, num_bits: usize) -> Vec<Vec<bool>> {
    let mut out = Vec::with_capacity(wave_len);
    for lane in 0..wave_len {
        let bit = 1u64 << lane;
        let mut shot = Vec::with_capacity(num_bits);
        for &word in cbits.iter().take(num_bits) {
            shot.push((word & bit) != 0);
        }
        out.push(shot);
    }
    out
}

fn wave_rngs(seed: u64, wave_start: usize, wave_len: usize) -> Vec<ChaCha8Rng> {
    (0..wave_len)
        .map(|lane| ChaCha8Rng::seed_from_u64(mix_seed(seed, wave_start + lane)))
        .collect()
}

fn run_circuit_wave(
    ht: &mut HyperTableau64,
    circuit: &Circuit,
    seed: u64,
    wave_start: usize,
    wave_len: usize,
) -> Vec<Vec<bool>> {
    ht.resize_and_reset(circuit.num_qubits);
    let wave_mask = if wave_len == 64 {
        u64::MAX
    } else {
        (1u64 << wave_len) - 1
    };
    let mut cbits = vec![0u64; circuit.num_classical_bits];
    let mut rngs = wave_rngs(seed, wave_start, wave_len);
    exec_instructions(ht, &circuit.instructions, wave_mask, &mut cbits, &mut rngs);
    unpack_wave_shots(&cbits, wave_len, circuit.num_classical_bits)
}

fn step_limit_error(program: &DynamicProgram, at: usize, max_steps: u64) -> PrismError {
    PrismError::StepLimit {
        region: match &program.blocks()[at].loop_name {
            Some(name) => format!("loop `{name}`"),
            None => format!("block {at}"),
        },
        max_steps,
    }
}

struct ProgramContext<'a> {
    program: &'a DynamicProgram,
    block_instructions: &'a [&'a [Instruction]],
    initial_vars: &'a [ClassicalValue],
    max_steps: u64,
    seed: u64,
}

fn run_program_wave(
    ht: &mut HyperTableau64,
    ctx: &ProgramContext<'_>,
    wave_start: usize,
    wave_len: usize,
) -> Result<Vec<Vec<bool>>> {
    let program = ctx.program;
    let n = program.num_qubits();
    let num_held_bits = program.num_held_bits();
    let blocks = program.blocks();
    let variables = program.variables();
    ht.resize_and_reset(n);
    let wave_mask = if wave_len == 64 {
        u64::MAX
    } else {
        (1u64 << wave_len) - 1
    };
    let mut cbits = vec![0u64; num_held_bits];
    let mut shot_cbits = vec![false; num_held_bits];
    let mut vars: Vec<Vec<ClassicalValue>> = if ctx.initial_vars.is_empty() {
        Vec::new()
    } else {
        vec![ctx.initial_vars.to_vec(); wave_len]
    };
    let mut rngs = wave_rngs(ctx.seed, wave_start, wave_len);
    let mut block_mask = vec![0u64; blocks.len()];
    let mut steps = [0u64; 64];
    block_mask[0] = wave_mask;

    while let Some(at) = block_mask.iter().position(|&mask| mask != 0) {
        let active = block_mask[at];
        block_mask[at] = 0;

        let mut rem = active;
        while rem != 0 {
            let lane = rem.trailing_zeros() as usize;
            if steps[lane] == ctx.max_steps {
                return Err(step_limit_error(program, at, ctx.max_steps));
            }
            steps[lane] += 1;
            rem &= rem - 1;
        }

        let instructions = ctx.block_instructions[at];
        if !instructions.is_empty() {
            exec_instructions(ht, instructions, active, &mut cbits, &mut rngs);
        }

        let block = &blocks[at];
        for action in &block.actions {
            match action {
                Action::Assign { var, value } => {
                    let mut rem = active;
                    while rem != 0 {
                        let lane = rem.trailing_zeros() as usize;
                        unpack_lane_cbits(&cbits, lane, &mut shot_cbits);
                        let evaluated = value.eval(&shot_cbits, &vars[lane])?;
                        vars[lane][var.index()] = variables[var.index()].ty.store(evaluated);
                        rem &= rem - 1;
                    }
                }
                Action::WriteBits { bits, value } => {
                    if bits.len() == 1
                        && let Some(mask) = try_eval_bool_expr(value, active, &cbits)
                    {
                        cbits[bits[0]] = (cbits[bits[0]] & !active) | mask;
                    } else {
                        let mut rem = active;
                        while rem != 0 {
                            let lane = rem.trailing_zeros() as usize;
                            let lane_bit = 1u64 << lane;
                            unpack_lane_cbits(&cbits, lane, &mut shot_cbits);
                            let lane_vars = vars.get(lane).map_or(&[][..], Vec::as_slice);
                            let word = value.eval(&shot_cbits, lane_vars)?.to_int();
                            for (bit_pos, &bit_idx) in bits.iter().enumerate() {
                                if (word >> bit_pos) & 1 == 1 {
                                    cbits[bit_idx] |= lane_bit;
                                } else {
                                    cbits[bit_idx] &= !lane_bit;
                                }
                            }
                            rem &= rem - 1;
                        }
                    }
                }
                Action::Rotation { .. } => {
                    unreachable!("runtime rotations filtered out by eligibility")
                }
            }
        }

        match &block.terminator {
            Terminator::Jump(target) => {
                block_mask[target.index()] |= active;
            }
            Terminator::Branch {
                condition,
                then,
                otherwise,
            } => {
                let taken =
                    eval_expr_truthy_mask(condition, active, &cbits, &vars, &mut shot_cbits)?;
                let not_taken = active & !taken;
                if taken != 0 {
                    block_mask[then.index()] |= taken;
                }
                if not_taken != 0 {
                    block_mask[otherwise.index()] |= not_taken;
                }
            }
            Terminator::End => {}
        }
    }

    Ok(unpack_wave_shots(&cbits, wave_len, num_held_bits))
}

#[cfg(feature = "parallel")]
fn worker_chunk_count(num_qubits: usize, num_waves: usize, limits: &ResolvedLimits) -> usize {
    let budget = memory_budget_bytes(limits).min(L3_TARGET_BYTES as u128);
    let per_worker = working_set_bytes(num_qubits).max(1) as u128;
    let mem_cap = (budget / per_worker).clamp(1, usize::MAX as u128) as usize;
    mem_cap
        .min(rayon::current_num_threads())
        .min(num_waves)
        .max(1)
}

fn run_waves<F>(
    num_qubits: usize,
    num_shots: usize,
    limits: &ResolvedLimits,
    run_wave: F,
) -> Result<Vec<Vec<bool>>>
where
    F: Fn(&mut HyperTableau64, usize, usize) -> Result<Vec<Vec<bool>>> + Sync,
{
    let num_waves = num_shots.div_ceil(64);
    #[cfg(feature = "parallel")]
    {
        let n_chunks = worker_chunk_count(num_qubits, num_waves, limits);
        if n_chunks > 1 {
            use rayon::prelude::*;
            let waves_per_chunk = num_waves.div_ceil(n_chunks);
            let active_chunks = num_waves.div_ceil(waves_per_chunk);
            let chunk_results: Vec<Result<Vec<Vec<bool>>>> = (0..active_chunks)
                .into_par_iter()
                .map(|chunk_idx| {
                    let start_wave = chunk_idx * waves_per_chunk;
                    let end_wave = ((chunk_idx + 1) * waves_per_chunk).min(num_waves);
                    SCRATCH.with(|cell| {
                        let mut ht = cell.borrow_mut();
                        let mut out = Vec::with_capacity((end_wave - start_wave) * 64);
                        for w in start_wave..end_wave {
                            let wave_start = w * 64;
                            let wave_len = (num_shots - wave_start).min(64);
                            out.extend(run_wave(&mut ht, wave_start, wave_len)?);
                        }
                        Ok(out)
                    })
                })
                .collect();
            let mut shots = Vec::with_capacity(num_shots);
            for chunk in chunk_results {
                shots.extend(chunk?);
            }
            return Ok(shots);
        }
    }
    #[cfg(not(feature = "parallel"))]
    let _ = (num_qubits, limits);

    SCRATCH.with(|cell| {
        let mut ht = cell.borrow_mut();
        let mut shots = Vec::with_capacity(num_shots);
        for w in 0..num_waves {
            let wave_start = w * 64;
            let wave_len = (num_shots - wave_start).min(64);
            shots.extend(run_wave(&mut ht, wave_start, wave_len)?);
        }
        Ok(shots)
    })
}

/// Run `num_shots` of a static Clifford circuit in 64-shot waves with exact RNG parity.
pub(crate) fn run_circuit_shots(
    circuit: &Circuit,
    num_shots: usize,
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<ShotsResult> {
    let shots = run_waves(circuit.num_qubits, num_shots, limits, |ht, start, len| {
        Ok(run_circuit_wave(ht, circuit, seed, start, len))
    })?;
    Ok(ShotsResult::from_shots(shots, circuit.num_classical_bits)
        .with_metadata(RunMetadata::exact(ResolvedBackend::Stabilizer)))
}

/// Run `num_shots` of a Clifford `DynamicProgram` in 64-shot waves with exact RNG parity.
pub(crate) fn run_program_shots(
    program: &DynamicProgram,
    block_instructions: &[&[Instruction]],
    initial_vars: &[ClassicalValue],
    max_steps: u64,
    num_shots: usize,
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<ShotsResult> {
    let ctx = ProgramContext {
        program,
        block_instructions,
        initial_vars,
        max_steps,
        seed,
    };
    let shots = run_waves(program.num_qubits(), num_shots, limits, |ht, start, len| {
        run_program_wave(ht, &ctx, start, len)
    })?;
    Ok(ShotsResult::from_shots(shots, program.num_held_bits())
        .with_metadata(RunMetadata::exact(ResolvedBackend::Stabilizer)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::Backend;
    use crate::backend::stabilizer::StabilizerBackend;
    use crate::circuit::GuardedRegion;
    use crate::circuit::dynamic::{ClassicalType, DynamicProgramBuilder};

    fn reference_circuit_shots(circuit: &Circuit, num_shots: usize, seed: u64) -> Vec<Vec<bool>> {
        let mut out = Vec::with_capacity(num_shots);
        for i in 0..num_shots {
            let mut backend = StabilizerBackend::new(mix_seed(seed, i));
            backend
                .init(circuit.num_qubits, circuit.num_classical_bits)
                .unwrap();
            backend.apply_instructions(&circuit.instructions).unwrap();
            out.push(backend.classical_results().to_vec());
        }
        out
    }

    fn push_cond(
        circuit: &mut Circuit,
        condition: ClassicalCondition,
        gate: Gate,
        targets: &[usize],
    ) {
        circuit.instructions.push(Instruction::Conditional {
            condition,
            gate,
            targets: smallvec::SmallVec::from_slice(targets),
        });
    }

    #[test]
    fn all_twelve_clifford_gates_and_conditions_match_stabilizer() {
        let mut circuit = Circuit::new(6, 6);
        circuit.add_gate(Gate::Id, &[0]);
        circuit.add_gate(Gate::H, &[0]);
        circuit.add_gate(Gate::S, &[0]);
        circuit.add_gate(Gate::Cx, &[0, 1]);
        circuit.add_gate(Gate::SX, &[2]);
        circuit.add_gate(Gate::Cz, &[1, 2]);
        circuit.add_gate(Gate::H, &[3]);
        circuit.add_gate(Gate::Sdg, &[3]);
        circuit.add_gate(Gate::SXdg, &[4]);
        circuit.add_gate(Gate::Swap, &[2, 4]);
        circuit.add_gate(Gate::X, &[5]);
        circuit.add_gate(Gate::Y, &[4]);
        circuit.add_gate(Gate::Z, &[3]);
        circuit.add_measure(0, 0);
        circuit.add_measure(1, 1);
        circuit.add_measure(2, 2);

        push_cond(&mut circuit, ClassicalCondition::BitIsOne(0), Gate::S, &[3]);
        push_cond(
            &mut circuit,
            ClassicalCondition::BitIsZero(1),
            Gate::H,
            &[4],
        );
        push_cond(
            &mut circuit,
            ClassicalCondition::RegisterEquals {
                offset: 0,
                size: 3,
                value: 5,
            },
            Gate::Cx,
            &[3, 5],
        );
        push_cond(
            &mut circuit,
            ClassicalCondition::RegisterNotEquals {
                offset: 0,
                size: 2,
                value: 1,
            },
            Gate::Cz,
            &[4, 5],
        );
        push_cond(
            &mut circuit,
            ClassicalCondition::Parity {
                bits: vec![0, 1, 2].into_boxed_slice(),
                expected: true,
            },
            Gate::SX,
            &[5],
        );

        let inner = GuardedRegion::new(
            ClassicalCondition::BitIsOne(2),
            vec![
                Instruction::Reset { qubit: 3 },
                Instruction::Gate {
                    gate: Gate::H,
                    targets: smallvec::smallvec![3],
                },
                Instruction::Measure {
                    qubit: 3,
                    classical_bit: 3,
                },
            ],
        );
        let outer = GuardedRegion::new(
            ClassicalCondition::BitIsOne(0),
            vec![
                Instruction::Gate {
                    gate: Gate::Sdg,
                    targets: smallvec::smallvec![4],
                },
                Instruction::Region(Box::new(inner)),
            ],
        );
        circuit
            .instructions
            .push(Instruction::Region(Box::new(outer)));

        circuit.add_reset(1);
        circuit.add_gate(Gate::H, &[1]);
        circuit.add_gate(Gate::Cx, &[1, 5]);
        circuit.add_measure(3, 3);
        circuit.add_measure(4, 4);
        circuit.add_measure(5, 5);

        let limits = ResolvedLimits::resolve(None);
        for num_shots in [16, 17, 63, 64, 65, 130] {
            let expected = reference_circuit_shots(&circuit, num_shots, 42);
            let actual = run_circuit_shots(&circuit, num_shots, 42, &limits).unwrap();
            assert_eq!(actual.shots, expected, "mismatch at shots={num_shots}");
            assert_eq!(actual.metadata.backend, ResolvedBackend::Stabilizer);
        }
    }

    #[test]
    fn scalar_and_avx2_paths_agree_bit_for_bit() {
        let mut circuit = Circuit::new(12, 12);
        for q in 0..12 {
            circuit.add_gate(Gate::H, &[q]);
            if q % 2 == 0 {
                circuit.add_gate(Gate::S, &[q]);
            } else {
                circuit.add_gate(Gate::SX, &[q]);
            }
        }
        for q in 0..11 {
            circuit.add_gate(Gate::Cx, &[q, q + 1]);
            circuit.add_gate(Gate::Cz, &[q, (q + 3) % 12]);
        }
        circuit.add_gate(Gate::Swap, &[0, 11]);
        for q in 0..6 {
            circuit.add_measure(q, q);
            push_cond(
                &mut circuit,
                ClassicalCondition::BitIsOne(q),
                Gate::H,
                &[q + 6],
            );
            push_cond(
                &mut circuit,
                ClassicalCondition::BitIsZero(q),
                Gate::Sdg,
                &[q + 6],
            );
        }
        for q in 6..12 {
            circuit.add_measure(q, q);
        }

        let mut scalar_ht = HyperTableau64::empty();
        #[cfg(target_arch = "x86_64")]
        {
            scalar_ht.use_avx2 = false;
        }
        let scalar_shots = run_circuit_wave(&mut scalar_ht, &circuit, 0xDEAD_BEEF, 0, 64);

        let mut default_ht = HyperTableau64::empty();
        let default_shots = run_circuit_wave(&mut default_ht, &circuit, 0xDEAD_BEEF, 0, 64);

        let reference = reference_circuit_shots(&circuit, 64, 0xDEAD_BEEF);
        assert_eq!(scalar_shots, reference);
        assert_eq!(default_shots, reference);
    }

    #[test]
    fn mixed_random_and_deterministic_measurements_in_one_wave() {
        let mut circuit = Circuit::new(4, 4);
        circuit.add_gate(Gate::H, &[0]);
        circuit.add_measure(0, 0);
        // Only shots with bit 0 == 1 put qubit 1 in |+> (random); bit 0 == 0 leaves |0> (det).
        push_cond(&mut circuit, ClassicalCondition::BitIsOne(0), Gate::H, &[1]);
        push_cond(
            &mut circuit,
            ClassicalCondition::BitIsZero(0),
            Gate::X,
            &[2],
        );
        circuit.add_measure(1, 1);
        circuit.add_measure(2, 2);
        circuit.add_reset(1);
        circuit.add_measure(1, 3);

        let limits = ResolvedLimits::resolve(None);
        let expected = reference_circuit_shots(&circuit, 64, 42);
        let actual = run_circuit_shots(&circuit, 64, 42, &limits).unwrap();
        assert_eq!(actual.shots, expected);
    }

    #[test]
    fn register_condition_overflow_and_wide_bits_match_stabilizer() {
        let mut circuit = Circuit::new(3, 70);
        circuit.add_gate(Gate::H, &[0]);
        circuit.add_measure(0, 66);
        push_cond(
            &mut circuit,
            ClassicalCondition::RegisterEquals {
                offset: 0,
                size: 70,
                value: 0,
            },
            Gate::X,
            &[1],
        );
        push_cond(
            &mut circuit,
            ClassicalCondition::RegisterEquals {
                offset: 0,
                size: 2,
                value: 8,
            },
            Gate::X,
            &[2],
        );
        circuit.add_measure(1, 1);
        circuit.add_measure(2, 2);

        let limits = ResolvedLimits::resolve(None);
        let expected = reference_circuit_shots(&circuit, 32, 42);
        let actual = run_circuit_shots(&circuit, 32, 42, &limits).unwrap();
        assert_eq!(actual.shots, expected);
    }

    #[test]
    fn dynamic_program_with_variables_and_rus_loop_matches_stabilizer() {
        let mut b = DynamicProgramBuilder::new(2, 3);
        let count = b.declare(
            "count",
            ClassicalType::Uint { width: 8 },
            ClassicalValue::Int(0),
        );
        b.begin_while(
            "rus",
            ClassicalExpr::Binary {
                op: BinaryOp::And,
                lhs: Box::new(ClassicalExpr::Unary {
                    op: UnaryOp::Not,
                    operand: Box::new(ClassicalExpr::Bit(0)),
                }),
                rhs: Box::new(ClassicalExpr::Binary {
                    op: BinaryOp::Lt,
                    lhs: Box::new(ClassicalExpr::Var(count)),
                    rhs: Box::new(ClassicalExpr::Const(ClassicalValue::Int(4))),
                }),
            },
        );
        b.add_reset(0)
            .add_gate(Gate::H, &[0])
            .add_measure(0, 0)
            .assign(
                count,
                ClassicalExpr::Binary {
                    op: BinaryOp::Add,
                    lhs: Box::new(ClassicalExpr::Var(count)),
                    rhs: Box::new(ClassicalExpr::Const(ClassicalValue::Int(1))),
                },
            );
        b.end().unwrap();
        b.write_bits(&[1, 2], ClassicalExpr::Var(count));

        let program = b.build().unwrap();
        let blocks: Vec<&[Instruction]> = program
            .blocks()
            .iter()
            .map(|blk| blk.circuit.instructions.as_slice())
            .collect();
        let initial: Vec<ClassicalValue> = program.variables().iter().map(|v| v.initial).collect();
        let limits = ResolvedLimits::resolve(None);
        let actual = run_program_shots(&program, &blocks, &initial, 100, 128, 42, &limits).unwrap();
        let mut expected = Vec::with_capacity(128);
        let body_insts = [
            Instruction::Reset { qubit: 0 },
            Instruction::Gate {
                gate: Gate::H,
                targets: smallvec::smallvec![0],
            },
            Instruction::Measure {
                qubit: 0,
                classical_bit: 0,
            },
        ];
        for i in 0..128 {
            let mut backend = StabilizerBackend::new(mix_seed(42, i));
            backend.init(2, 3).unwrap();
            let mut count_val = 0i128;
            while !backend.classical_results()[0] && count_val < 4 {
                backend.apply_instructions(&body_insts).unwrap();
                count_val = (count_val + 1) & 0xFF;
            }
            backend.set_classical_bit(1, (count_val & 1) == 1).unwrap();
            backend
                .set_classical_bit(2, ((count_val >> 1) & 1) == 1)
                .unwrap();
            expected.push(backend.classical_results().to_vec());
        }
        assert_eq!(actual.shots, expected);
    }

    #[test]
    fn eligibility_respects_width_shot_floor_and_memory_budget() {
        let mut c_ok = Circuit::new(64, 64);
        c_ok.add_gate(Gate::H, &[0]);
        c_ok.add_measure(0, 0);
        let limits = ResolvedLimits::resolve(None);
        assert!(circuit_eligible(&c_ok, 16, &limits));
        assert!(!circuit_eligible(&c_ok, 15, &limits));

        let tight = ResolvedLimits::resolve(Some(&crate::Limits {
            memory_budget_bytes: Some(1024),
            ..Default::default()
        }));
        assert!(!circuit_eligible(&c_ok, 64, &tight));

        let mut c_wide = Circuit::new(257, 1);
        c_wide.add_gate(Gate::H, &[0]);
        assert!(!circuit_eligible(&c_wide, 64, &limits));

        let mut c_non_cliff = Circuit::new(4, 1);
        c_non_cliff.add_gate(Gate::T, &[0]);
        assert!(!circuit_eligible(&c_non_cliff, 64, &limits));
    }

    #[test]
    fn run_waves_256q_1024_shots_handles_uneven_chunk_split() {
        let mut circuit = Circuit::new(256, 2);
        circuit.add_gate(Gate::H, &[0]);
        circuit.add_gate(Gate::Cx, &[0, 1]);
        circuit.add_measure(0, 0);
        circuit.add_measure(1, 1);
        let limits = ResolvedLimits::resolve(None);
        let res = run_circuit_shots(&circuit, 1024, 42, &limits).unwrap();
        assert_eq!(res.shots.len(), 1024);
        assert!(res.shots.iter().all(|s| s[0] == s[1]));
    }

    #[test]
    fn dynamic_program_int_and_bitwise_exprs_match_across_wave_threshold() {
        use crate::sim::simulate_program;

        // 2q Clifford Bell preparation so Auto selects Stabilizer and crosses
        // into hyper_tableau at shots >= 16 (vs per-shot Stabilizer at shots == 15).
        let build_write_bits = |expr: ClassicalExpr| {
            let mut b = DynamicProgramBuilder::new(2, 3);
            b.add_gate(Gate::H, &[0])
                .add_gate(Gate::Cx, &[0, 1])
                .add_measure(0, 0)
                .add_measure(1, 1);
            b.write_bits(&[2], expr);
            b.build().unwrap()
        };

        let write_cases = [
            ("const_int_2", ClassicalExpr::Const(ClassicalValue::Int(2))),
            ("const_int_3", ClassicalExpr::Const(ClassicalValue::Int(3))),
            (
                "const_int_neg2",
                ClassicalExpr::Const(ClassicalValue::Int(-2)),
            ),
            (
                "const_int_neg1",
                ClassicalExpr::Const(ClassicalValue::Int(-1)),
            ),
            (
                "bit_bitor_2",
                ClassicalExpr::binary(
                    BinaryOp::BitOr,
                    ClassicalExpr::Bit(0),
                    ClassicalExpr::Const(ClassicalValue::Int(2)),
                ),
            ),
            (
                "bit_bitxor_2",
                ClassicalExpr::binary(
                    BinaryOp::BitXor,
                    ClassicalExpr::Bit(0),
                    ClassicalExpr::Const(ClassicalValue::Int(2)),
                ),
            ),
            (
                "bit_bitand_2",
                ClassicalExpr::binary(
                    BinaryOp::BitAnd,
                    ClassicalExpr::Bit(0),
                    ClassicalExpr::Const(ClassicalValue::Int(2)),
                ),
            ),
        ];

        for (label, expr) in write_cases {
            let program = build_write_bits(expr);
            let s15 = simulate_program(&program).seed(42).shots(15).unwrap();
            let s16 = simulate_program(&program).seed(42).shots(16).unwrap();
            let s64 = simulate_program(&program).seed(42).shots(64).unwrap();
            assert_eq!(
                &s16.shots[..15],
                s15.shots.as_slice(),
                "{label}: shots(16) diverged from shots(15)"
            );
            assert_eq!(
                &s64.shots[..15],
                s15.shots.as_slice(),
                "{label}: shots(64) diverged from shots(15)"
            );
        }

        // Verify exact LSB semantics directly for key WriteBits cases.
        let p_int2 = build_write_bits(ClassicalExpr::Const(ClassicalValue::Int(2)));
        let r_int2 = simulate_program(&p_int2).seed(42).shots(32).unwrap();
        assert!(r_int2.shots.iter().all(|s| !s[2]));

        let p_xor2 = build_write_bits(ClassicalExpr::binary(
            BinaryOp::BitXor,
            ClassicalExpr::Bit(0),
            ClassicalExpr::Const(ClassicalValue::Int(2)),
        ));
        let r_xor2 = simulate_program(&p_xor2).seed(42).shots(32).unwrap();
        assert!(r_xor2.shots.iter().all(|s| s[2] == s[0]));

        // Branch cases with multi-bit integer constants under bitwise/logical ops.
        let build_branch = |cond: ClassicalExpr| {
            let mut b = DynamicProgramBuilder::new(2, 3);
            b.add_gate(Gate::H, &[0])
                .add_gate(Gate::Cx, &[0, 1])
                .add_measure(0, 0)
                .add_measure(1, 1);
            b.begin_if(cond);
            b.write_bits(&[2], ClassicalExpr::Const(ClassicalValue::Bool(true)));
            b.end().unwrap();
            b.build().unwrap()
        };

        let branch_cases = [
            (
                "branch_bit_bitand_2",
                ClassicalExpr::binary(
                    BinaryOp::BitAnd,
                    ClassicalExpr::Bit(0),
                    ClassicalExpr::Const(ClassicalValue::Int(2)),
                ),
            ),
            (
                "branch_bit_bitxor_2",
                ClassicalExpr::binary(
                    BinaryOp::BitXor,
                    ClassicalExpr::Bit(0),
                    ClassicalExpr::Const(ClassicalValue::Int(2)),
                ),
            ),
            (
                "branch_not_bit_bitand_2",
                ClassicalExpr::unary(
                    UnaryOp::Not,
                    ClassicalExpr::binary(
                        BinaryOp::BitAnd,
                        ClassicalExpr::Bit(0),
                        ClassicalExpr::Const(ClassicalValue::Int(2)),
                    ),
                ),
            ),
            (
                "branch_bit_and_2",
                ClassicalExpr::binary(
                    BinaryOp::And,
                    ClassicalExpr::Bit(0),
                    ClassicalExpr::Const(ClassicalValue::Int(2)),
                ),
            ),
            (
                "branch_bit_eq_2",
                ClassicalExpr::binary(
                    BinaryOp::Eq,
                    ClassicalExpr::Bit(0),
                    ClassicalExpr::Const(ClassicalValue::Int(2)),
                ),
            ),
            (
                "branch_const_float_zero",
                ClassicalExpr::Const(ClassicalValue::Float(0.0)),
            ),
            (
                "branch_const_float_half",
                ClassicalExpr::Const(ClassicalValue::Float(0.5)),
            ),
        ];

        for (label, cond) in branch_cases {
            let program = build_branch(cond);
            let s15 = simulate_program(&program).seed(42).shots(15).unwrap();
            let s16 = simulate_program(&program).seed(42).shots(16).unwrap();
            let s64 = simulate_program(&program).seed(42).shots(64).unwrap();
            assert_eq!(
                &s16.shots[..15],
                s15.shots.as_slice(),
                "{label}: shots(16) diverged from shots(15)"
            );
            assert_eq!(
                &s64.shots[..15],
                s15.shots.as_slice(),
                "{label}: shots(64) diverged from shots(15)"
            );
        }

        // Branch(Bit(0) & 2) is always 0 (never taken), Branch(Bit(0) ^ 2) is always 2 or 3 (always taken).
        let p_and2 = build_branch(ClassicalExpr::binary(
            BinaryOp::BitAnd,
            ClassicalExpr::Bit(0),
            ClassicalExpr::Const(ClassicalValue::Int(2)),
        ));
        let r_and2 = simulate_program(&p_and2).seed(42).shots(32).unwrap();
        assert!(r_and2.shots.iter().all(|s| !s[2]));

        let p_bxor2 = build_branch(ClassicalExpr::binary(
            BinaryOp::BitXor,
            ClassicalExpr::Bit(0),
            ClassicalExpr::Const(ClassicalValue::Int(2)),
        ));
        let r_bxor2 = simulate_program(&p_bxor2).seed(42).shots(32).unwrap();
        assert!(r_bxor2.shots.iter().all(|s| s[2]));
    }
}
