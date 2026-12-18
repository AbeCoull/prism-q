//! Native arbitrary-width Kraus channel evolution on [`DensityMatrixBackend`].
//!
//! Evolves `rho -> sum_m K_m rho K_m^dagger` directly over the `4^(n-k)`
//! independent `2^k x 2^k` local density-matrix blocks without allocating any
//! full-system operator, ancillary qubits, or full density-matrix copy.
//!
//! Memory complexity: `O(4^k)` scratch per worker thread (`3 * 4^k * 16` bytes:
//! `block_in`, `tmp`, and `block_acc`), plus `O(M * 4^k)` for precomputed
//! `K_m^dagger` matrices.

use std::cell::RefCell;

use num_complex::Complex64;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use smallvec::SmallVec;

use super::DensityMatrixBackend;
use crate::backend::statevector::kernels::unitary_offsets_vec;
use crate::backend::validate::{insert_zero_bits, validate_kraus_call};
#[cfg(feature = "parallel")]
use crate::backend::{MIN_PAR_ITERS, SendPtr};
use crate::error::Result;

const ZERO: Complex64 = Complex64::new(0.0, 0.0);

/// Minimum `dim` at which `faer` GEMM replaces the sparse-skipping scalar matmul
/// inside block-local `K_m * B * K_m^dagger`.
#[cfg(feature = "parallel")]
const MIN_FAER_KRAUS_DIM: usize = 32;

struct KrausNqScratch {
    block_in: Vec<Complex64>,
    tmp: Vec<Complex64>,
    block_acc: Vec<Complex64>,
}

impl KrausNqScratch {
    fn new() -> Self {
        Self {
            block_in: Vec::new(),
            tmp: Vec::new(),
            block_acc: Vec::new(),
        }
    }

    fn prepare(&mut self, len: usize) {
        if self.block_in.len() < len {
            self.block_in.resize(len, ZERO);
        }
        if self.tmp.len() < len {
            self.tmp.resize(len, ZERO);
        }
        if self.block_acc.len() < len {
            self.block_acc.resize(len, ZERO);
        }
    }
}

thread_local! {
    static KRAUS_NQ_SCRATCH: RefCell<KrausNqScratch> = RefCell::new(KrausNqScratch::new());
}

fn is_all_diagonal(kraus: &[Vec<Complex64>], dim: usize) -> bool {
    kraus.iter().all(|k| {
        for r in 0..dim {
            for c in 0..dim {
                if r != c && (k[r * dim + c].re != 0.0 || k[r * dim + c].im != 0.0) {
                    return false;
                }
            }
        }
        true
    })
}

/// Compute `out = a * b` (`accumulate == false`) or `out += a * b` (`accumulate == true`)
/// for row-major `dim x dim` complex matrices, skipping zero entries of `a`.
#[inline]
fn matmul_sq(
    a: &[Complex64],
    b: &[Complex64],
    out: &mut [Complex64],
    dim: usize,
    accumulate: bool,
) {
    #[cfg(feature = "parallel")]
    if dim >= MIN_FAER_KRAUS_DIM {
        use faer::linalg::matmul::matmul;
        use faer::{Accum, MatMut, MatRef};
        let out_cm = MatMut::from_column_major_slice_mut(out, dim, dim);
        let b_cm = MatRef::from_column_major_slice(b, dim, dim);
        let a_cm = MatRef::from_column_major_slice(a, dim, dim);
        matmul(
            out_cm,
            if accumulate {
                Accum::Add
            } else {
                Accum::Replace
            },
            b_cm,
            a_cm,
            Complex64::new(1.0, 0.0),
            faer::Par::Seq,
        );
        return;
    }

    if !accumulate {
        out.fill(ZERO);
    }
    for (r, out_row) in out.chunks_exact_mut(dim).enumerate() {
        let a_row = &a[r * dim..(r + 1) * dim];
        for (&av, b_row) in a_row.iter().zip(b.chunks_exact(dim)) {
            if av.re == 0.0 && av.im == 0.0 {
                continue;
            }
            for (o, &bv) in out_row.iter_mut().zip(b_row) {
                *o += av * bv;
            }
        }
    }
}

impl DensityMatrixBackend {
    /// Apply an arbitrary-width Kraus channel `rho -> sum_m K_m rho K_m^dagger`
    /// on `targets`, where each operator in `kraus` is a row-major `2^k x 2^k`
    /// matrix (`targets[0]` = MSB).
    ///
    /// One- and two-qubit channels dispatch to [`Self::apply_1q_kraus`] and
    /// [`Self::apply_2q_kraus`] so existing SIMD and GPU fast paths are preserved.
    ///
    /// # Errors
    /// Returns `InvalidParameter` if `targets` is empty, contains duplicates, or
    /// `kraus` is empty or has inconsistent dimensions.
    /// Returns `InvalidQubit` if any target exceeds `self.num_qubits`.
    /// Returns `BackendUnsupported` if the density matrix is GPU-resident for `k >= 3`.
    pub fn apply_nq_kraus(&mut self, targets: &[usize], kraus: &[Vec<Complex64>]) -> Result<()> {
        let k = targets.len();
        let (dim, mat_len) = validate_kraus_call("Kraus channel", targets, kraus, self.num_qubits)?;

        if k == 1 {
            let ops: Vec<[[Complex64; 2]; 2]> =
                kraus.iter().map(|m| [[m[0], m[1]], [m[2], m[3]]]).collect();
            self.apply_1q_kraus(targets[0], &ops);
            return Ok(());
        }
        if k == 2 {
            let ops: Vec<[[Complex64; 4]; 4]> = kraus
                .iter()
                .map(|m| {
                    let mut a = [[ZERO; 4]; 4];
                    for (r, row) in a.iter_mut().enumerate() {
                        row.copy_from_slice(&m[r * 4..r * 4 + 4]);
                    }
                    a
                })
                .collect();
            self.apply_2q_kraus(targets[0], targets[1], &ops);
            return Ok(());
        }

        #[cfg(feature = "gpu")]
        if self.sv.is_gpu_resident() {
            return Err(crate::error::PrismError::BackendUnsupported {
                backend: "density_matrix_gpu".into(),
                operation: format!("{k}-qubit Kraus channel (GPU supports 1 and 2 qubit channels)"),
            });
        }

        let n = self.num_qubits;
        let full_d = self.dim();
        let offsets = unitary_offsets_vec(targets);
        let mut sorted: SmallVec<[usize; 8]> = targets.iter().copied().collect();
        sorted.sort_unstable();
        let env_dim = 1usize << (n - k);

        // Fast path: all Kraus operators are diagonal, so each (a, b) entry of
        // every local block scales independently by sum_m d_m[a] * conj(d_m[b]).
        if is_all_diagonal(kraus, dim) {
            let mut scale_mat = vec![ZERO; mat_len];
            for op in kraus {
                for a in 0..dim {
                    let da = op[a * dim + a];
                    if da.re == 0.0 && da.im == 0.0 {
                        continue;
                    }
                    for b in 0..dim {
                        scale_mat[a * dim + b] += da * op[b * dim + b].conj();
                    }
                }
            }
            let total_blocks = env_dim * env_dim;
            let apply_diag_block = |ptr: *mut Complex64, block_idx: usize| {
                let er = block_idx / env_dim;
                let ec = block_idx % env_dim;
                let row_base = insert_zero_bits(er, &sorted);
                let col_base = insert_zero_bits(ec, &sorted);
                // SAFETY: distinct (er, ec) yield disjoint row/column bases in [0, full_d),
                // so every (row_base + off_a) * full_d + (col_base + off_b) is unique and in bounds.
                unsafe {
                    for (a, &off_a) in offsets.iter().enumerate() {
                        let r_offset = (row_base + off_a) * full_d + col_base;
                        let s_row = &scale_mat[a * dim..(a + 1) * dim];
                        for (&off_b, &sc) in offsets.iter().zip(s_row.iter()) {
                            *ptr.add(r_offset + off_b) *= sc;
                        }
                    }
                }
            };
            #[cfg(feature = "parallel")]
            if total_blocks >= 4 && 2 * n >= crate::platform::PARALLEL_THRESHOLD_QUBITS {
                let ptr = SendPtr(self.sv.state.as_mut_ptr());
                (0..total_blocks)
                    .into_par_iter()
                    .with_min_len(MIN_PAR_ITERS.min(total_blocks))
                    .for_each(|b| apply_diag_block(ptr.as_complex_ptr(), b));
                return Ok(());
            }
            let ptr = self.sv.state.as_mut_ptr();
            for b in 0..total_blocks {
                apply_diag_block(ptr, b);
            }
            return Ok(());
        }

        // Precompute K_m^dagger once outside the block loop.
        let k_daggers: Vec<Vec<Complex64>> = kraus
            .iter()
            .map(|op| {
                let mut adj = vec![ZERO; mat_len];
                for r in 0..dim {
                    for c in 0..dim {
                        adj[r * dim + c] = op[c * dim + r].conj();
                    }
                }
                adj
            })
            .collect();

        let total_blocks = env_dim * env_dim;
        let apply_dense_block = |ptr: *mut Complex64, block_idx: usize| {
            let er = block_idx / env_dim;
            let ec = block_idx % env_dim;
            let row_base = insert_zero_bits(er, &sorted);
            let col_base = insert_zero_bits(ec, &sorted);

            KRAUS_NQ_SCRATCH.with(|cell| {
                let mut scratch = cell.borrow_mut();
                scratch.prepare(mat_len);
                let KrausNqScratch {
                    block_in,
                    tmp,
                    block_acc,
                } = &mut *scratch;
                let b_in = &mut block_in[..mat_len];
                let b_tmp = &mut tmp[..mat_len];
                let b_acc = &mut block_acc[..mat_len];

                // SAFETY: distinct (er, ec) yield disjoint row/col indices within full_d * full_d.
                unsafe {
                    for (a, &off_a) in offsets.iter().enumerate() {
                        let r_offset = (row_base + off_a) * full_d + col_base;
                        let dst_row = &mut b_in[a * dim..(a + 1) * dim];
                        for (slot, &off_b) in dst_row.iter_mut().zip(offsets.iter()) {
                            *slot = *ptr.add(r_offset + off_b);
                        }
                    }
                }

                b_acc.fill(ZERO);
                for (op, op_dag) in kraus.iter().zip(k_daggers.iter()) {
                    matmul_sq(op, b_in, b_tmp, dim, false);
                    matmul_sq(b_tmp, op_dag, b_acc, dim, true);
                }

                // SAFETY: same disjointness and bounds invariant as the gather loop above.
                unsafe {
                    for (a, &off_a) in offsets.iter().enumerate() {
                        let r_offset = (row_base + off_a) * full_d + col_base;
                        let src_row = &b_acc[a * dim..(a + 1) * dim];
                        for (&val, &off_b) in src_row.iter().zip(offsets.iter()) {
                            *ptr.add(r_offset + off_b) = val;
                        }
                    }
                }
            });
        };

        #[cfg(feature = "parallel")]
        if total_blocks >= 2 && (2 * n >= crate::platform::PARALLEL_THRESHOLD_QUBITS || dim >= 8) {
            let ptr = SendPtr(self.sv.state.as_mut_ptr());
            (0..total_blocks).into_par_iter().for_each(|b| {
                apply_dense_block(ptr.as_complex_ptr(), b);
            });
            return Ok(());
        }

        let ptr = self.sv.state.as_mut_ptr();
        for b in 0..total_blocks {
            apply_dense_block(ptr, b);
        }
        Ok(())
    }
}
