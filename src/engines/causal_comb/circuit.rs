//! Structured cycle layered circuit representation for causal process tensor cavity BP.

use std::collections::HashMap;

use super::MEASURE_Z_PTM_1Q;
use crate::backend::mpo::ptm::{
    IDENTITY_PTM_1Q, RESET_PTM_1Q, fold_1q_channel_into_1q_ptm, fold_2q_channel_into_2q_ptm,
    identity_ptm_2q, permute_ptm_2q_qubits, ptm_1q_from_unitary, ptm_2q_from_unitary,
};
use crate::circuit::noise::{NoiseChannel, NoiseModel};
use crate::circuit::{Circuit, Instruction};
use crate::error::{PrismError, Result};
use crate::gates::Gate;

/// (`local_ptm[t][q]`), followed by its incident edges in ascending `slot` order.
#[derive(Clone)]
pub struct CombCircuit {
    pub(super) num_qubits: usize,
    pub(super) num_cycles: usize,
    pub(super) edges: Vec<(usize, usize)>,
    pub(super) edge_slots: Vec<usize>,
    pub(super) local_ptm: Vec<Vec<[[f64; 4]; 4]>>,
    pub(super) edge_ptm: Vec<Vec<[[f64; 16]; 16]>>,
    pub(super) edge_active: Vec<Vec<bool>>,
}

#[inline(always)]
pub(super) fn compose_1q(after: &[[f64; 4]; 4], before: &[[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let mut out = [[0.0; 4]; 4];
    for i in 0..4 {
        for k in 0..4 {
            let a = after[i][k];
            if a == 0.0 {
                continue;
            }
            for j in 0..4 {
                out[i][j] += a * before[k][j];
            }
        }
    }
    out
}

#[inline(always)]
fn compose_2q(after: &[[f64; 16]; 16], before: &[[f64; 16]; 16]) -> [[f64; 16]; 16] {
    let mut out = [[0.0; 16]; 16];
    for i in 0..16 {
        for k in 0..16 {
            let a = after[i][k];
            if a == 0.0 {
                continue;
            }
            for j in 0..16 {
                out[i][j] += a * before[k][j];
            }
        }
    }
    out
}

impl CombCircuit {
    /// Create a cycle layered graph circuit with `num_qubits` qubits, edges paired with
    /// their within each cycle sub-layer slot `(u, v, slot)`, and `num_cycles` time steps.
    pub fn new(
        num_qubits: usize,
        edges_with_slots: &[(usize, usize, usize)],
        num_cycles: usize,
    ) -> Result<Self> {
        if num_qubits == 0 || num_cycles == 0 {
            return Err(PrismError::InvalidParameter {
                message: "CombCircuit requires num_qubits >= 1 and num_cycles >= 1".to_string(),
            });
        }
        let mut edges = Vec::with_capacity(edges_with_slots.len());
        let mut edge_slots = Vec::with_capacity(edges_with_slots.len());
        for &(u, v, slot) in edges_with_slots {
            if u >= num_qubits || v >= num_qubits || u == v {
                return Err(PrismError::InvalidParameter {
                    message: format!("invalid edge ({u}, {v}) for {num_qubits}-qubit CombCircuit"),
                });
            }
            edges.push((u, v));
            edge_slots.push(slot);
        }
        let num_edges = edges.len();
        Ok(Self {
            num_qubits,
            num_cycles,
            edges,
            edge_slots,
            local_ptm: vec![vec![IDENTITY_PTM_1Q; num_qubits]; num_cycles],
            edge_ptm: vec![vec![identity_ptm_2q(); num_edges]; num_cycles],
            edge_active: vec![vec![false; num_edges]; num_cycles],
        })
    }

    /// Lower a standard 1q/2q [`Circuit`] and optional [`NoiseModel`] into a [`CombCircuit`].
    ///
    /// Discovers the interaction graph, assigns a greedy edge coloring for within each cycle slot
    /// ordering, and packs instructions into the minimum cycle sequence preserving exact
    /// causal order on every qubit.
    pub fn from_circuit(circuit: &Circuit, noise: Option<&NoiseModel>) -> Result<Self> {
        if let Some(model) = noise {
            model.validate_for(circuit)?;
        }
        let n = circuit.num_qubits;
        if n == 0 {
            return Err(PrismError::InvalidParameter {
                message: "CombCircuit::from_circuit requires at least 1 qubit".to_string(),
            });
        }

        // Pass 1: discover unique undirected edges `(min(u,v), max(u,v))` from 2q gates and 2q noise.
        let mut edge_map: HashMap<(usize, usize), usize> = HashMap::new();
        let mut raw_edges: Vec<(usize, usize)> = Vec::new();
        let mut register_edge = |a: usize, b: usize| -> Result<usize> {
            if a >= n || b >= n || a == b {
                return Err(PrismError::InvalidParameter {
                    message: format!("invalid 2q target pair ({a}, {b}) for {n} qubits"),
                });
            }
            let key = if a < b { (a, b) } else { (b, a) };
            if let Some(&id) = edge_map.get(&key) {
                Ok(id)
            } else {
                let id = raw_edges.len();
                edge_map.insert(key, id);
                raw_edges.push(key);
                Ok(id)
            }
        };

        for (idx, inst) in circuit.instructions.iter().enumerate() {
            match inst {
                Instruction::Gate { gate, targets } => match targets.len() {
                    1 => {
                        if gate.num_qubits() != 1 {
                            return Err(PrismError::IncompatibleBackend {
                                backend: "causal_comb".into(),
                                reason: format!("gate {gate:?} is not a 1q unitary"),
                            });
                        }
                    }
                    2 => {
                        if gate.num_qubits() != 2 {
                            return Err(PrismError::IncompatibleBackend {
                                backend: "causal_comb".into(),
                                reason: format!("gate {gate:?} is not a 2q unitary"),
                            });
                        }
                        register_edge(targets[0], targets[1])?;
                    }
                    _ => {
                        return Err(PrismError::IncompatibleBackend {
                            backend: "causal_comb".into(),
                            reason: "causal_comb supports only 1-qubit and 2-qubit gates".into(),
                        });
                    }
                },
                Instruction::Reset { .. } | Instruction::Barrier { .. } => {}
                Instruction::Measure { .. }
                | Instruction::Conditional { .. }
                | Instruction::Save { .. }
                | Instruction::Region(_) => {
                    return Err(PrismError::IncompatibleBackend {
                        backend: "causal_comb".into(),
                        reason: "use CombCircuit::apply_measure_z / apply_measure_z_feedforward_x \
                                 for mid-circuit measurement instruments"
                            .into(),
                    });
                }
            }
            if let Some(model) = noise {
                for ev in model.after_gate.get(idx).into_iter().flatten() {
                    if ev.qubits.len() == 2 {
                        register_edge(ev.qubits[0], ev.qubits[1])?;
                    }
                }
            }
        }

        // Pass 2: greedy edge coloring so edges incident to the same vertex get distinct slots.
        let mut used_slots: Vec<Vec<bool>> = vec![Vec::new(); n];
        let mut edges_with_slots: Vec<(usize, usize, usize)> = Vec::with_capacity(raw_edges.len());
        for &(u, v) in &raw_edges {
            let mut slot = 0usize;
            while used_slots[u].get(slot).copied().unwrap_or(false)
                || used_slots[v].get(slot).copied().unwrap_or(false)
            {
                slot += 1;
            }
            if used_slots[u].len() <= slot {
                used_slots[u].resize(slot + 1, false);
            }
            if used_slots[v].len() <= slot {
                used_slots[v].resize(slot + 1, false);
            }
            used_slots[u][slot] = true;
            used_slots[v][slot] = true;
            edges_with_slots.push((u, v, slot));
        }

        // Pass 3: pack operations chronologically into cycles while respecting for each qubit
        // ordering: `local(t)` happens before all `slot(t)` edges in cycle `t`, and edges
        // fire in ascending `slot` order within cycle `t`.
        let num_edges = edges_with_slots.len();
        let mut local_ptm: Vec<Vec<[[f64; 4]; 4]>> = vec![vec![IDENTITY_PTM_1Q; n]];
        let mut edge_ptm: Vec<Vec<[[f64; 16]; 16]>> = vec![vec![identity_ptm_2q(); num_edges]];
        let mut edge_active: Vec<Vec<bool>> = vec![vec![false; num_edges]];
        // Track `(cycle, phase)` per qubit: `phase = 0` means still in `local_ptm`,
        // `phase = slot + 1` means edge at `slot` has already fired in `cycle`.
        let mut q_cursor: Vec<(usize, usize)> = vec![(0, 0); n];

        let ensure_cycle = |c: usize,
                            lp: &mut Vec<Vec<[[f64; 4]; 4]>>,
                            ep: &mut Vec<Vec<[[f64; 16]; 16]>>,
                            ea: &mut Vec<Vec<bool>>| {
            while lp.len() <= c {
                lp.push(vec![IDENTITY_PTM_1Q; n]);
                ep.push(vec![identity_ptm_2q(); num_edges]);
                ea.push(vec![false; num_edges]);
            }
        };

        let apply_1q_ptm = |q: usize,
                            ptm: &[[f64; 4]; 4],
                            q_cursor: &mut [(usize, usize)],
                            lp: &mut Vec<Vec<[[f64; 4]; 4]>>,
                            ep: &mut Vec<Vec<[[f64; 16]; 16]>>,
                            ea: &mut Vec<Vec<bool>>| {
            let (mut cyc, phase) = q_cursor[q];
            if phase > 0 {
                cyc += 1;
                q_cursor[q] = (cyc, 0);
            }
            ensure_cycle(cyc, lp, ep, ea);
            lp[cyc][q] = compose_1q(ptm, &lp[cyc][q]);
        };

        let apply_2q_ptm = |a: usize,
                            b: usize,
                            ptm: &[[f64; 16]; 16],
                            q_cursor: &mut [(usize, usize)],
                            lp: &mut Vec<Vec<[[f64; 4]; 4]>>,
                            ep: &mut Vec<Vec<[[f64; 16]; 16]>>,
                            ea: &mut Vec<Vec<bool>>| {
            let (key, reversed) = if a < b {
                ((a, b), false)
            } else {
                ((b, a), true)
            };
            let eid = edge_map[&key];
            let slot = edges_with_slots[eid].2;
            let phase_req = slot + 1;
            let mut cyc = q_cursor[a].0.max(q_cursor[b].0);
            let same_edge_tail = q_cursor[a] == (cyc, phase_req)
                && q_cursor[b] == (cyc, phase_req)
                && cyc < ea.len()
                && ea[cyc][eid];
            if !same_edge_tail
                && ((q_cursor[a].0 == cyc && q_cursor[a].1 >= phase_req)
                    || (q_cursor[b].0 == cyc && q_cursor[b].1 >= phase_req))
            {
                cyc += 1;
            }
            ensure_cycle(cyc, lp, ep, ea);
            let oriented = if reversed {
                permute_ptm_2q_qubits(ptm)
            } else {
                *ptm
            };
            ep[cyc][eid] = compose_2q(&oriented, &ep[cyc][eid]);
            ea[cyc][eid] = true;
            q_cursor[a] = (cyc, phase_req);
            q_cursor[b] = (cyc, phase_req);
        };

        for (idx, inst) in circuit.instructions.iter().enumerate() {
            match inst {
                Instruction::Gate { gate, targets } => {
                    if targets.len() == 1 {
                        let r = ptm_1q_from_unitary(&gate.matrix_2x2());
                        apply_1q_ptm(
                            targets[0],
                            &r,
                            &mut q_cursor,
                            &mut local_ptm,
                            &mut edge_ptm,
                            &mut edge_active,
                        );
                    } else {
                        let r = ptm_2q_from_unitary(&gate.matrix_4x4());
                        apply_2q_ptm(
                            targets[0],
                            targets[1],
                            &r,
                            &mut q_cursor,
                            &mut local_ptm,
                            &mut edge_ptm,
                            &mut edge_active,
                        );
                    }
                }
                Instruction::Reset { qubit } => {
                    apply_1q_ptm(
                        *qubit,
                        &RESET_PTM_1Q,
                        &mut q_cursor,
                        &mut local_ptm,
                        &mut edge_ptm,
                        &mut edge_active,
                    );
                }
                Instruction::Barrier { .. } => {}
                _ => unreachable!(),
            }
            if let Some(model) = noise {
                for ev in model.after_gate.get(idx).into_iter().flatten() {
                    if ev.qubits.len() == 1 {
                        let mut r = IDENTITY_PTM_1Q;
                        fold_1q_channel_into_1q_ptm(&mut r, &ev.channel)?;
                        apply_1q_ptm(
                            ev.qubits[0],
                            &r,
                            &mut q_cursor,
                            &mut local_ptm,
                            &mut edge_ptm,
                            &mut edge_active,
                        );
                    } else if ev.qubits.len() == 2 {
                        let mut r = identity_ptm_2q();
                        fold_2q_channel_into_2q_ptm(&mut r, &ev.channel, false)?;
                        apply_2q_ptm(
                            ev.qubits[0],
                            ev.qubits[1],
                            &r,
                            &mut q_cursor,
                            &mut local_ptm,
                            &mut edge_ptm,
                            &mut edge_active,
                        );
                    }
                }
            }
        }

        let num_cycles = local_ptm.len();
        let edges: Vec<(usize, usize)> = edges_with_slots.iter().map(|&(u, v, _)| (u, v)).collect();
        let edge_slots: Vec<usize> = edges_with_slots.iter().map(|&(_, _, s)| s).collect();
        Ok(Self {
            num_qubits: n,
            num_cycles,
            edges,
            edge_slots,
            local_ptm,
            edge_ptm,
            edge_active,
        })
    }

    pub fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    pub fn num_cycles(&self) -> usize {
        self.num_cycles
    }

    pub fn num_edges(&self) -> usize {
        self.edges.len()
    }

    /// Append a 1-qubit unitary gate to cycle `t` on `qubit`.
    pub fn apply_1q_gate(&mut self, cycle: usize, qubit: usize, gate: &Gate) -> Result<()> {
        self.check_cycle_qubit(cycle, qubit)?;
        if gate.num_qubits() != 1 {
            return Err(PrismError::InvalidParameter {
                message: format!("gate {gate:?} is not a 1-qubit unitary"),
            });
        }
        let u = gate.matrix_2x2();
        let r = ptm_1q_from_unitary(&u);
        self.local_ptm[cycle][qubit] = compose_1q(&r, &self.local_ptm[cycle][qubit]);
        Ok(())
    }

    /// Append a 1-qubit CPTP [`NoiseChannel`] to cycle `t` on `qubit`.
    pub fn apply_1q_noise(
        &mut self,
        cycle: usize,
        qubit: usize,
        channel: &NoiseChannel,
    ) -> Result<()> {
        self.check_cycle_qubit(cycle, qubit)?;
        fold_1q_channel_into_1q_ptm(&mut self.local_ptm[cycle][qubit], channel)
    }

    /// Append a reset-to-`|0>` channel to cycle `t` on `qubit`.
    pub fn apply_reset(&mut self, cycle: usize, qubit: usize) -> Result<()> {
        self.check_cycle_qubit(cycle, qubit)?;
        self.local_ptm[cycle][qubit] = compose_1q(&RESET_PTM_1Q, &self.local_ptm[cycle][qubit]);
        Ok(())
    }

    /// Append a non-selective projective Z measurement `rho -> P0 rho P0 + P1 rho P1`
    /// to cycle `t` on `qubit`.
    pub fn apply_measure_z(&mut self, cycle: usize, qubit: usize) -> Result<()> {
        self.check_cycle_qubit(cycle, qubit)?;
        self.local_ptm[cycle][qubit] = compose_1q(&MEASURE_Z_PTM_1Q, &self.local_ptm[cycle][qubit]);
        Ok(())
    }

    /// Append a mid-circuit Z measurement followed by adaptive X feedforward conditioned
    /// on outcome `1` (quantum instrument `P0 rho P0 + X P1 rho P1 X`), collapsing local
    /// temporal coherence to `|0><0|`.
    pub fn apply_measure_z_feedforward_x(&mut self, cycle: usize, qubit: usize) -> Result<()> {
        self.apply_reset(cycle, qubit)
    }

    /// Append a 2-qubit unitary gate on `edge_id` in `cycle`.
    ///
    /// When `reversed` is true, the gate's first qubit acts on `edges[edge_id].1` and its
    /// second qubit acts on `edges[edge_id].0`.
    pub fn apply_2q_gate(
        &mut self,
        cycle: usize,
        edge_id: usize,
        gate: &Gate,
        reversed: bool,
    ) -> Result<()> {
        self.check_cycle_edge(cycle, edge_id)?;
        if gate.num_qubits() != 2 {
            return Err(PrismError::InvalidParameter {
                message: format!("gate {gate:?} is not a 2-qubit unitary"),
            });
        }
        let u = gate.matrix_4x4();
        let mut r = ptm_2q_from_unitary(&u);
        if reversed {
            r = permute_ptm_2q_qubits(&r);
        }
        self.edge_ptm[cycle][edge_id] = compose_2q(&r, &self.edge_ptm[cycle][edge_id]);
        self.edge_active[cycle][edge_id] = true;
        Ok(())
    }

    /// Append a 2-qubit CPTP [`NoiseChannel`] on `edge_id` in `cycle`.
    pub fn apply_2q_noise(
        &mut self,
        cycle: usize,
        edge_id: usize,
        channel: &NoiseChannel,
        reversed: bool,
    ) -> Result<()> {
        self.check_cycle_edge(cycle, edge_id)?;
        fold_2q_channel_into_2q_ptm(&mut self.edge_ptm[cycle][edge_id], channel, reversed)?;
        self.edge_active[cycle][edge_id] = true;
        Ok(())
    }

    fn check_cycle_qubit(&self, cycle: usize, qubit: usize) -> Result<()> {
        if cycle >= self.num_cycles {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "cycle {cycle} out of range (num_cycles={})",
                    self.num_cycles
                ),
            });
        }
        if qubit >= self.num_qubits {
            return Err(PrismError::InvalidQubit {
                index: qubit,
                register_size: self.num_qubits,
            });
        }
        Ok(())
    }

    fn check_cycle_edge(&self, cycle: usize, edge_id: usize) -> Result<()> {
        if cycle >= self.num_cycles {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "cycle {cycle} out of range (num_cycles={})",
                    self.num_cycles
                ),
            });
        }
        if edge_id >= self.edges.len() {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "edge_id {edge_id} out of range (num_edges={})",
                    self.edges.len()
                ),
            });
        }
        Ok(())
    }
}
