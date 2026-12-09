//! Superposition of third-order phase-polynomial (`P_3`) states with cubic branching.

use num_complex::Complex64;

use super::branch::{
    P3State, arity_error, compact_branches, cubic_cap_error, duplicate_qubit_error, rank_cap_error,
};
use super::hypergraph::{CuTargetKind, classify_cu_target, mat_close_2x2, quantize_eighth_turn};
use super::{CubicPhaseOptions, MAX_EXPORT_QUBITS};
use crate::circuit::{Circuit, Instruction};
use crate::error::{PrismError, Result};
use crate::gates::Gate;

/// Superposition of third-order phase-polynomial (`P_3`) states with rare cubic branching.
#[derive(Clone, Debug)]
pub struct CubicPhaseState {
    n: usize,
    options: CubicPhaseOptions,
    pub(super) branches: Vec<P3State>,
    max_rank: usize,
    max_cubic_terms: usize,
}

impl CubicPhaseState {
    /// Initialize `|0...0>` over `num_qubits` qubits with the given resource caps.
    pub fn zero_state(num_qubits: usize, options: CubicPhaseOptions) -> Self {
        Self {
            n: num_qubits,
            options,
            branches: vec![P3State::zero_state(num_qubits)],
            max_rank: 1,
            max_cubic_terms: 0,
        }
    }

    pub fn num_qubits(&self) -> usize {
        self.n
    }

    pub fn rank(&self) -> usize {
        self.branches.len()
    }

    pub fn max_rank(&self) -> usize {
        self.max_rank
    }

    pub fn max_cubic_terms(&self) -> usize {
        self.max_cubic_terms
    }

    fn check_and_record(&mut self) -> Result<()> {
        if self.branches.len() > self.options.max_rank {
            return Err(rank_cap_error(self.options.max_rank));
        }
        if self.branches.len() > self.max_rank {
            self.max_rank = self.branches.len();
        }
        for br in &self.branches {
            if br.t3.len() > self.options.max_cubic_terms {
                return Err(cubic_cap_error(self.options.max_cubic_terms));
            }
            if br.t3.len() > self.max_cubic_terms {
                self.max_cubic_terms = br.t3.len();
            }
        }
        Ok(())
    }

    fn check_qubit(&self, q: usize) -> Result<()> {
        if q >= self.n {
            return Err(PrismError::InvalidQubit {
                index: q,
                register_size: self.n,
            });
        }
        Ok(())
    }

    fn check_pair(&self, op: &str, a: usize, b: usize) -> Result<()> {
        self.check_qubit(a)?;
        self.check_qubit(b)?;
        if a == b {
            return Err(duplicate_qubit_error(op, a));
        }
        Ok(())
    }

    fn check_triple(&self, op: &str, a: usize, b: usize, c: usize) -> Result<()> {
        self.check_qubit(a)?;
        self.check_qubit(b)?;
        self.check_qubit(c)?;
        if a == b {
            return Err(duplicate_qubit_error(op, a));
        }
        if a == c {
            return Err(duplicate_qubit_error(op, a));
        }
        if b == c {
            return Err(duplicate_qubit_error(op, b));
        }
        Ok(())
    }

    pub fn apply_x(&mut self, q: usize) -> Result<()> {
        self.check_qubit(q)?;
        for br in &mut self.branches {
            br.apply_x(q);
        }
        Ok(())
    }

    pub fn apply_y(&mut self, q: usize) -> Result<()> {
        self.check_qubit(q)?;
        for br in &mut self.branches {
            br.apply_t_pow(q, 4);
            br.apply_x(q);
            br.c *= Complex64::new(0.0, 1.0);
        }
        Ok(())
    }

    pub fn apply_z(&mut self, q: usize) -> Result<()> {
        self.apply_t_pow(q, 4)
    }

    pub fn apply_s(&mut self, q: usize) -> Result<()> {
        self.apply_t_pow(q, 2)
    }

    pub fn apply_sdg(&mut self, q: usize) -> Result<()> {
        self.apply_t_pow(q, 6)
    }

    pub fn apply_t(&mut self, q: usize) -> Result<()> {
        self.apply_t_pow(q, 1)
    }

    pub fn apply_tdg(&mut self, q: usize) -> Result<()> {
        self.apply_t_pow(q, 7)
    }

    /// Apply diagonal `T^power` (`power mod 8`) on `q`.
    pub fn apply_t_pow(&mut self, q: usize, power: u8) -> Result<()> {
        self.check_qubit(q)?;
        for br in &mut self.branches {
            br.apply_t_pow(q, power);
        }
        self.check_and_record()
    }

    pub fn apply_cx(&mut self, ctrl: usize, tgt: usize) -> Result<()> {
        self.check_pair("CX", ctrl, tgt)?;
        for br in &mut self.branches {
            br.apply_cx(ctrl, tgt);
        }
        Ok(())
    }

    pub fn apply_swap(&mut self, a: usize, b: usize) -> Result<()> {
        self.check_pair("SWAP", a, b)?;
        for br in &mut self.branches {
            br.apply_swap(a, b);
        }
        Ok(())
    }

    pub fn apply_cz(&mut self, p: usize, q: usize) -> Result<()> {
        self.apply_cs_pow(p, q, 2)
    }

    pub fn apply_cs(&mut self, p: usize, q: usize) -> Result<()> {
        self.apply_cs_pow(p, q, 1)
    }

    pub fn apply_csdg(&mut self, p: usize, q: usize) -> Result<()> {
        self.apply_cs_pow(p, q, 3)
    }

    /// Apply diagonal `CS^power` (`power mod 4`) on `(p, q)`.
    pub fn apply_cs_pow(&mut self, p: usize, q: usize, power: u8) -> Result<()> {
        self.check_pair("CS", p, q)?;
        for br in &mut self.branches {
            br.apply_cs_pow(p, q, power);
        }
        self.check_and_record()
    }

    pub fn apply_ccz(&mut self, p: usize, q: usize, w: usize) -> Result<()> {
        self.check_triple("CCZ", p, q, w)?;
        for br in &mut self.branches {
            br.apply_ccz(p, q, w);
        }
        self.check_and_record()
    }

    /// Apply controlled `H_XY = (X + Y) / sqrt(2) = e^{-i pi / 4} S X` natively inside `C_3`.
    ///
    /// Decomposes as `Tdg(ctrl)`, `CX(ctrl, tgt)`, `CS(ctrl, tgt)` with zero Hadamard
    /// branching.
    pub fn apply_ch_xy(&mut self, ctrl: usize, tgt: usize) -> Result<()> {
        self.check_pair("C-H_XY", ctrl, tgt)?;
        let mut next = self.clone();
        next.apply_tdg(ctrl)?;
        next.apply_cx(ctrl, tgt)?;
        next.apply_cs(ctrl, tgt)?;
        *self = next;
        Ok(())
    }

    pub fn apply_h(&mut self, q: usize) -> Result<()> {
        self.check_qubit(q)?;
        let scratch_cap = self.options.max_rank.saturating_mul(2).max(1);
        let max_cubic = self.options.max_cubic_terms;
        let mut next = Vec::with_capacity(self.branches.len());
        for br in &self.branches {
            let remaining = scratch_cap.saturating_sub(next.len());
            if remaining == 0 {
                return Err(rank_cap_error(self.options.max_rank));
            }
            next.extend(br.clone().apply_h(q, remaining, max_cubic)?);
        }
        compact_branches(&mut next);
        if next.len() > self.options.max_rank {
            return Err(rank_cap_error(self.options.max_rank));
        }
        for br in &next {
            if br.t3.len() > max_cubic {
                return Err(cubic_cap_error(max_cubic));
            }
        }
        self.branches = next;
        self.check_and_record()
    }

    pub fn apply_sx(&mut self, q: usize) -> Result<()> {
        self.check_qubit(q)?;
        let mut next = self.clone();
        next.apply_h(q)?;
        next.apply_s(q)?;
        next.apply_h(q)?;
        *self = next;
        Ok(())
    }

    pub fn apply_sxdg(&mut self, q: usize) -> Result<()> {
        self.check_qubit(q)?;
        let mut next = self.clone();
        next.apply_h(q)?;
        next.apply_sdg(q)?;
        next.apply_h(q)?;
        *self = next;
        Ok(())
    }

    pub fn apply_ccx(&mut self, c0: usize, c1: usize, tgt: usize) -> Result<()> {
        self.check_triple("CCX", c0, c1, tgt)?;
        let mut next = self.clone();
        next.apply_h(tgt)?;
        next.apply_ccz(c0, c1, tgt)?;
        next.apply_h(tgt)?;
        *self = next;
        Ok(())
    }

    /// Project qubit `q` onto computational basis state `outcome` (unnormalized).
    pub fn project_z(&mut self, q: usize, outcome: bool) -> Result<()> {
        self.check_qubit(q)?;
        let old = std::mem::take(&mut self.branches);
        for br in old {
            if let Some(next) = br.project_z(q, outcome) {
                self.branches.push(next);
            }
        }
        self.compact();
        self.check_and_record()
    }

    /// Merge identical `P_3` branches and drop vanishing amplitudes.
    pub fn compact(&mut self) {
        compact_branches(&mut self.branches);
    }

    /// Execute a unitary `C_3` circuit starting from `|0...0>`.
    pub fn from_circuit(circuit: &Circuit, options: CubicPhaseOptions) -> Result<Self> {
        let mut st = Self::zero_state(circuit.num_qubits, options);
        for inst in &circuit.instructions {
            let Instruction::Gate { gate, targets } = inst else {
                return Err(PrismError::BackendUnsupported {
                    backend: "CubicPhase".into(),
                    operation: "only unitary C_3 gate instructions are supported in from_circuit"
                        .into(),
                });
            };
            match gate {
                Gate::Id => {}
                Gate::X => {
                    let &[q] = targets.as_slice() else {
                        return Err(arity_error("X", 1, targets.len()));
                    };
                    st.apply_x(q)?;
                }
                Gate::Y => {
                    let &[q] = targets.as_slice() else {
                        return Err(arity_error("Y", 1, targets.len()));
                    };
                    st.apply_y(q)?;
                }
                Gate::Z => {
                    let &[q] = targets.as_slice() else {
                        return Err(arity_error("Z", 1, targets.len()));
                    };
                    st.apply_z(q)?;
                }
                Gate::H => {
                    let &[q] = targets.as_slice() else {
                        return Err(arity_error("H", 1, targets.len()));
                    };
                    st.apply_h(q)?;
                }
                Gate::S => {
                    let &[q] = targets.as_slice() else {
                        return Err(arity_error("S", 1, targets.len()));
                    };
                    st.apply_s(q)?;
                }
                Gate::Sdg => {
                    let &[q] = targets.as_slice() else {
                        return Err(arity_error("Sdg", 1, targets.len()));
                    };
                    st.apply_sdg(q)?;
                }
                Gate::T => {
                    let &[q] = targets.as_slice() else {
                        return Err(arity_error("T", 1, targets.len()));
                    };
                    st.apply_t(q)?;
                }
                Gate::Tdg => {
                    let &[q] = targets.as_slice() else {
                        return Err(arity_error("Tdg", 1, targets.len()));
                    };
                    st.apply_tdg(q)?;
                }
                Gate::SX => {
                    let &[q] = targets.as_slice() else {
                        return Err(arity_error("SX", 1, targets.len()));
                    };
                    st.apply_sx(q)?;
                }
                Gate::SXdg => {
                    let &[q] = targets.as_slice() else {
                        return Err(arity_error("SXdg", 1, targets.len()));
                    };
                    st.apply_sxdg(q)?;
                }
                Gate::Cx => {
                    let &[a, b] = targets.as_slice() else {
                        return Err(arity_error("CX", 2, targets.len()));
                    };
                    st.apply_cx(a, b)?;
                }
                Gate::Cz => {
                    let &[a, b] = targets.as_slice() else {
                        return Err(arity_error("CZ", 2, targets.len()));
                    };
                    st.apply_cz(a, b)?;
                }
                Gate::Swap => {
                    let &[a, b] = targets.as_slice() else {
                        return Err(arity_error("SWAP", 2, targets.len()));
                    };
                    st.apply_swap(a, b)?;
                }
                Gate::P(theta) => {
                    let &[q] = targets.as_slice() else {
                        return Err(arity_error("P", 1, targets.len()));
                    };
                    let Some(k) = quantize_eighth_turn(*theta) else {
                        return Err(PrismError::BackendUnsupported {
                            backend: "CubicPhase".into(),
                            operation: format!("non-C_3 phase angle {theta}"),
                        });
                    };
                    st.apply_t_pow(q, k)?;
                }
                Gate::Rz(theta) => {
                    let &[q] = targets.as_slice() else {
                        return Err(arity_error("Rz", 1, targets.len()));
                    };
                    let Some(k) = quantize_eighth_turn(*theta) else {
                        return Err(PrismError::BackendUnsupported {
                            backend: "CubicPhase".into(),
                            operation: format!("non-C_3 Rz angle {theta}"),
                        });
                    };
                    let half = -0.5 * (*theta);
                    let gphase = Complex64::new(half.cos(), half.sin());
                    for br in &mut st.branches {
                        br.c *= gphase;
                    }
                    st.apply_t_pow(q, k)?;
                }
                Gate::Cu(mat) => {
                    let &[a, b] = targets.as_slice() else {
                        return Err(arity_error("CU", 2, targets.len()));
                    };
                    match classify_cu_target(mat) {
                        Some(CuTargetKind::X) => st.apply_cx(a, b)?,
                        Some(CuTargetKind::Z) => st.apply_cz(a, b)?,
                        Some(CuTargetKind::S) => st.apply_cs(a, b)?,
                        Some(CuTargetKind::Sdg) => st.apply_csdg(a, b)?,
                        Some(CuTargetKind::Hxy) => st.apply_ch_xy(a, b)?,
                        None => {
                            return Err(PrismError::BackendUnsupported {
                                backend: "CubicPhase".into(),
                                operation: "controlled unitary outside C_3".into(),
                            });
                        }
                    }
                }
                Gate::Mcu(data) if data.num_controls == 2 && targets.len() == 3 => {
                    if mat_close_2x2(&data.mat, &Gate::Z.matrix_2x2()) {
                        st.apply_ccz(targets[0], targets[1], targets[2])?;
                    } else if mat_close_2x2(&data.mat, &Gate::X.matrix_2x2()) {
                        st.apply_ccx(targets[0], targets[1], targets[2])?;
                    } else {
                        return Err(PrismError::BackendUnsupported {
                            backend: "CubicPhase".into(),
                            operation: "3-qubit controlled unitary outside {CCZ, CCX}".into(),
                        });
                    }
                }
                Gate::Rx(_)
                | Gate::Ry(_)
                | Gate::Rzz(_)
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
                | Gate::Unitary(_) => {
                    return Err(PrismError::BackendUnsupported {
                        backend: "CubicPhase".into(),
                        operation: format!("gate {gate:?} is outside C_3"),
                    });
                }
            }
        }
        Ok(st)
    }

    /// Expand the state into a dense `2^n` amplitude vector (up to 24 qubits).
    pub fn to_statevector(&self) -> Result<Vec<Complex64>> {
        if self.n > MAX_EXPORT_QUBITS {
            return Err(PrismError::BackendUnsupported {
                backend: "CubicPhase".into(),
                operation: format!("dense export exceeds {MAX_EXPORT_QUBITS} qubits"),
            });
        }
        for br in &self.branches {
            if br.num_vars() > MAX_EXPORT_QUBITS {
                return Err(PrismError::BackendUnsupported {
                    backend: "CubicPhase".into(),
                    operation: format!("branch dimension exceeds {MAX_EXPORT_QUBITS}"),
                });
            }
        }
        let mut sv = vec![Complex64::new(0.0, 0.0); 1usize << self.n];
        for br in &self.branches {
            br.add_to_statevector(&mut sv);
        }
        Ok(sv)
    }
}
