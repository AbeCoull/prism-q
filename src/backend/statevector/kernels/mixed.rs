use super::*;
use crate::backend::statevector::schedule::Action;

#[allow(clippy::large_enum_variant)]
enum Prepared {
    One(usize, simd::PreparedGate1q),
    Two(usize, usize, simd::PreparedGate2q),
    Diagonal {
        a: usize,
        b: usize,
        outer_a: usize,
        outer_b: usize,
        phases: [Complex64; 4],
    },
    DiagonalBatch(Box<DiagBatchTables>),
    Pauli(TiledPauliRot),
    Cx {
        control: usize,
        outer: usize,
        target: usize,
    },
    Swap(usize, usize),
    #[cfg(target_arch = "x86_64")]
    Reg3q(Vec<simd::Reg3qOp>),
}

impl Prepared {
    #[inline(always)]
    fn is_noop_for(&self, base: usize) -> bool {
        match *self {
            Prepared::Cx { outer, .. } => outer != 0 && base & outer == 0,
            Prepared::Diagonal {
                a: 0,
                b: 0,
                outer_a,
                outer_b,
                phases,
            } => {
                let fixed = usize::from(base & outer_a != 0) * 2 + usize::from(base & outer_b != 0);
                phases[fixed] == Complex64::new(1.0, 0.0)
            }
            _ => false,
        }
    }
}

#[inline(always)]
fn apply_ops(tile: &mut [Complex64], base: usize, bits: usize, rest: &[usize], ops: &[Prepared]) {
    let virtual_base = rest
        .iter()
        .enumerate()
        .fold(0, |index, (j, &q)| index | ((base >> q & 1) << (bits + j)));
    for op in ops {
        match op {
            Prepared::One(q, gate) => gate.apply_tiled(tile, *q),
            Prepared::Two(a, b, gate) => gate.apply_tiled(tile, bits, *a, *b),
            Prepared::Pauli(rotation) => rotation.apply(tile, base),
            Prepared::DiagonalBatch(tables) => {
                #[cfg(target_arch = "x86_64")]
                if simd::has_avx2_fma() && simd::has_bmi2() {
                    // SAFETY: AVX2 detected, along with BMI2 and FMA; the tables cover the mapped tile coordinates.
                    unsafe {
                        diagonal_batch_tile_bmi2(
                            tile,
                            virtual_base,
                            &tables.tables,
                            &tables.group_pext_masks,
                            tables.num_groups,
                        );
                    }
                    continue;
                }
                let shifts = diag_batch_group_shifts(&tables.unique_qubits, &tables.group_sizes);
                diagonal_batch_tile_scalar(
                    tile,
                    virtual_base,
                    &tables.tables,
                    &shifts,
                    &tables.group_sizes,
                    tables.num_groups,
                );
            }
            Prepared::Cx {
                control,
                outer,
                target,
            } => {
                let control = *control;
                let outer = *outer;
                let target = *target;
                if outer != 0 {
                    if base & outer == 0 {
                        continue;
                    }
                    for pair in tile.chunks_exact_mut(target << 1) {
                        let (lo, hi) = pair.split_at_mut(target);
                        lo.swap_with_slice(hi);
                    }
                } else if control > target {
                    for blk in tile.chunks_exact_mut(control << 1) {
                        for pair in blk[control..].chunks_exact_mut(target << 1) {
                            let (lo, hi) = pair.split_at_mut(target);
                            lo.swap_with_slice(hi);
                        }
                    }
                } else {
                    for pair in tile.chunks_exact_mut(target << 1) {
                        let (t0, t1) = pair.split_at_mut(target);
                        for (c0, c1) in t0
                            .chunks_exact_mut(control << 1)
                            .zip(t1.chunks_exact_mut(control << 1))
                        {
                            c0[control..].swap_with_slice(&mut c1[control..]);
                        }
                    }
                }
            }
            Prepared::Swap(lo, hi) => {
                let lo = *lo;
                let hi = *hi;
                for pair in tile.chunks_exact_mut(hi << 1) {
                    let (h0, h1) = pair.split_at_mut(hi);
                    for (c0, c1) in h0
                        .chunks_exact_mut(lo << 1)
                        .zip(h1.chunks_exact_mut(lo << 1))
                    {
                        c0[lo..].swap_with_slice(&mut c1[..lo]);
                    }
                }
            }
            #[cfg(target_arch = "x86_64")]
            Prepared::Reg3q(reg_ops) => simd::apply_reg3q_tile(tile, reg_ops),
            Prepared::Diagonal {
                a,
                b,
                outer_a,
                outer_b,
                phases,
            } => {
                let fixed = usize::from(base & outer_a != 0) * 2 + usize::from(base & outer_b != 0);
                let (a, b) = (*a, *b);
                let one = Complex64::new(1.0, 0.0);
                if a == 0 && b == 0 {
                    let phase = phases[fixed];
                    if phase != one {
                        simd::scale_complex_slice(tile, phase);
                    }
                } else if a == b {
                    simd::apply_diagonal_sequential(
                        tile,
                        a.trailing_zeros() as usize,
                        phases[0],
                        phases[3],
                        phases[0] == one,
                    );
                } else if a != 0 && b == 0 {
                    let (d0, d1) = (phases[fixed], phases[fixed | 2]);
                    simd::apply_diagonal_sequential(
                        tile,
                        a.trailing_zeros() as usize,
                        d0,
                        d1,
                        d0 == one,
                    );
                } else if a == 0 {
                    let (d0, d1) = (phases[fixed], phases[fixed | 1]);
                    simd::apply_diagonal_sequential(
                        tile,
                        b.trailing_zeros() as usize,
                        d0,
                        d1,
                        d0 == one,
                    );
                } else if a > b {
                    let lo_bit = b.trailing_zeros() as usize;
                    let (s0, s1) = (phases[0] == one, phases[2] == one);
                    for blk in tile.chunks_exact_mut(a << 1) {
                        let (p0, p1) = blk.split_at_mut(a);
                        simd::apply_diagonal_sequential(p0, lo_bit, phases[0], phases[1], s0);
                        simd::apply_diagonal_sequential(p1, lo_bit, phases[2], phases[3], s1);
                    }
                } else {
                    let lo_bit = a.trailing_zeros() as usize;
                    let (s0, s1) = (phases[0] == one, phases[1] == one);
                    for blk in tile.chunks_exact_mut(b << 1) {
                        let (p0, p1) = blk.split_at_mut(b);
                        simd::apply_diagonal_sequential(p0, lo_bit, phases[0], phases[2], s0);
                        simd::apply_diagonal_sequential(p1, lo_bit, phases[1], phases[3], s1);
                    }
                }
            }
        }
    }
}

// SAFETY: callers partition the state into disjoint subcubes matching `plan`.
#[inline(never)]
unsafe fn apply_mixed_subcube(
    state: *mut Complex64,
    plan: &SubcubePlan,
    rest: &[usize],
    active_rest: &[usize],
    fixed_base: usize,
    outer: usize,
    ops: &[Prepared],
) {
    let base = active_rest
        .iter()
        .enumerate()
        .fold(fixed_base, |base, (j, &q)| base | ((outer >> j & 1) << q));
    if ops.iter().all(|op| op.is_noop_for(base)) {
        return;
    }
    let offset = |c: usize| {
        plan.high
            .iter()
            .enumerate()
            .fold(base, |off, (j, &q)| off | ((c >> j & 1) << q))
    };
    let run = 1usize << plan.low;
    with_subcube_tile(plan.tile_bits, |tile| {
        for c in 0..1usize << plan.high.len() {
            // SAFETY: same contract as the enclosing unsafe fn.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    state.add(offset(c)),
                    tile.as_mut_ptr().add(c * run),
                    run,
                );
            }
        }
        if tile.iter().all(|z| z.re == 0.0 && z.im == 0.0) {
            return;
        }
        apply_ops(tile, base, plan.tile_bits, rest, ops);
        for c in 0..1usize << plan.high.len() {
            // SAFETY: same contract as the enclosing unsafe fn.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    tile.as_ptr().add(c * run),
                    state.add(offset(c)),
                    run,
                );
            }
        }
    });
}

fn try_push_diagonal(entries: &mut Vec<DiagEntry>, a: usize, b: usize, d: [Complex64; 4]) -> bool {
    if a == b {
        entries.push(DiagEntry::Phase1q {
            qubit: a,
            d0: d[0],
            d1: d[3],
        });
        return true;
    }
    if d[0] == d[3] && d[1] == d[2] {
        entries.push(DiagEntry::Parity2q {
            q0: a,
            q1: b,
            same: d[0],
            diff: d[1],
        });
        return true;
    }
    const MIN_NORM_SQR: f64 = 1e-12;
    if d[0].norm_sqr() <= MIN_NORM_SQR
        || d[1].norm_sqr() <= MIN_NORM_SQR
        || d[2].norm_sqr() <= MIN_NORM_SQR
    {
        return false;
    }
    entries.push(DiagEntry::Phase1q {
        qubit: a,
        d0: d[0],
        d1: d[2],
    });
    entries.push(DiagEntry::Phase1q {
        qubit: b,
        d0: Complex64::new(1.0, 0.0),
        d1: d[1] / d[0],
    });
    entries.push(DiagEntry::Phase2q {
        q0: a,
        q1: b,
        phase: d[3] * d[0] / (d[1] * d[2]),
    });
    true
}

impl StatevectorBackend {
    pub(in crate::backend::statevector) fn apply_mixed_stage(
        &mut self,
        actions: &[Action],
        indices: &[usize],
    ) {
        let stage_moved = indices.iter().fold(0u64, |mask, &i| {
            mask | match actions[i] {
                Action::One(q, _) => 1u64 << q,
                Action::Two(a, b, _) => (1u64 << a) | (1u64 << b),
                Action::Pauli(x, _, _) => x as u64,
                Action::Cx(_, b) => 1u64 << b,
                Action::Swap(a, b) => (1u64 << a) | (1u64 << b),
                _ => 0,
            }
        });
        self.pinned.unpin(stage_moved);
        if indices
            .iter()
            .all(|&i| matches!(actions[i], Action::Two(..)))
        {
            let gates: Vec<_> = indices
                .iter()
                .map(|&i| match actions[i] {
                    Action::Two(a, b, m) => (a, b, m),
                    _ => unreachable!(),
                })
                .collect();
            self.apply_multi_2q(&gates);
            return;
        }
        if indices
            .iter()
            .all(|&i| matches!(actions[i], Action::One(..)))
        {
            let gates = crate::backend::statevector::schedule::one_gates(actions, indices);
            self.apply_multi_1q(&gates);
            return;
        }
        if indices
            .iter()
            .all(|&i| matches!(actions[i], Action::Pauli(..)))
        {
            let gates: Vec<_> = indices
                .iter()
                .map(|&i| match actions[i] {
                    Action::Pauli(x, z, t) => (x, z, t),
                    _ => unreachable!(),
                })
                .collect();
            self.apply_multi_pauli_rot(&gates);
            return;
        }
        if indices
            .iter()
            .all(|&i| matches!(actions[i], Action::Diagonal(..)))
        {
            let mut entries = Vec::new();
            let mut all_factored = true;
            for &i in indices {
                let Action::Diagonal(a, b, d) = actions[i] else {
                    unreachable!();
                };
                if !try_push_diagonal(&mut entries, a, b, d) {
                    all_factored = false;
                    break;
                }
            }
            if all_factored {
                self.apply_diagonal_batch(&entries);
                return;
            }
        }
        let moved = indices.iter().fold(0usize, |mask, &i| {
            mask | match actions[i] {
                Action::One(q, _) => 1 << q,
                Action::Two(a, b, _) => 1 << a | 1 << b,
                Action::Pauli(x, _, _) => x,
                Action::Cx(_, b) => 1 << b,
                Action::Swap(a, b) => 1 << a | 1 << b,
                _ => 0,
            }
        });
        let qubits: Vec<_> = (0..self.num_qubits)
            .filter(|q| moved >> q & 1 != 0)
            .collect();
        let bits = multi_2q_tile_bits_for(self.num_qubits).min(self.num_qubits);
        let plan =
            qubit_subcube_plan(qubits.iter().copied(), self.num_qubits).unwrap_or_else(|| {
                assert_eq!(moved >> bits, 0, "mixed stage exceeds the tile budget");
                SubcubePlan {
                    tile_bits: bits,
                    low: bits,
                    high: SmallVec::new(),
                    map: (0..self.num_qubits)
                        .map(|q| if q < bits { q } else { usize::MAX })
                        .collect(),
                }
            });
        let bit = |q: usize| (plan.map[q] != usize::MAX).then_some(plan.map[q]);
        let rest = plan.rest(self.num_qubits);
        let virtual_bit = |q: usize| {
            bit(q).unwrap_or_else(|| bits + rest.iter().position(|&outside| outside == q).unwrap())
        };
        let mut prepared = Vec::new();
        let mut cursor = 0;
        while cursor < indices.len() {
            if matches!(actions[indices[cursor]], Action::Diagonal(..)) {
                let start = cursor;
                let mut touched = 0usize;
                let mut entries = Vec::new();
                while cursor < indices.len() {
                    let Action::Diagonal(a, b, d) = actions[indices[cursor]] else {
                        break;
                    };
                    let joined = touched | 1 << a | 1 << b;
                    if joined.count_ones() as usize > DIAG_BATCH_MAX_QUBITS_PER_GROUP {
                        break;
                    }
                    if !try_push_diagonal(&mut entries, virtual_bit(a), virtual_bit(b), d) {
                        break;
                    }
                    touched = joined;
                    cursor += 1;
                }
                if cursor - start > 1 {
                    let mut tables = Box::new(DiagBatchTables::empty());
                    assert!(fill_diagonal_batch_tables(&entries, &mut tables));
                    prepared.push(Prepared::DiagonalBatch(tables));
                    continue;
                }
                cursor = start;
            }
            #[cfg(target_arch = "x86_64")]
            if bits >= 3 && simd::has_avx2_fma() {
                let start = cursor;
                let mut reg_ops = Vec::new();
                while cursor < indices.len() {
                    let op = match &actions[indices[cursor]] {
                        Action::One(q, m) if plan.map[*q] < 3 => Some(simd::Reg3qOp::Gate1q {
                            q: plan.map[*q] as u8,
                            m: *m,
                        }),
                        Action::Cx(a, b) if plan.map[*a] < 3 && plan.map[*b] < 3 => {
                            Some(simd::Reg3qOp::Cx {
                                control: plan.map[*a] as u8,
                                target: plan.map[*b] as u8,
                            })
                        }
                        Action::Swap(a, b) if plan.map[*a] < 3 && plan.map[*b] < 3 => {
                            let ma = plan.map[*a] as u8;
                            let mb = plan.map[*b] as u8;
                            Some(simd::Reg3qOp::Swap {
                                lo: ma.min(mb),
                                hi: ma.max(mb),
                            })
                        }
                        _ => None,
                    };
                    if let Some(op) = op {
                        reg_ops.push(op);
                        cursor += 1;
                    } else {
                        break;
                    }
                }
                if reg_ops.len() >= 3 {
                    prepared.push(Prepared::Reg3q(reg_ops));
                    continue;
                }
                cursor = start;
            }
            prepared.push(match &actions[indices[cursor]] {
                Action::One(q, m) => Prepared::One(plan.map[*q], simd::PreparedGate1q::new(m)),
                Action::Two(a, b, m) => {
                    Prepared::Two(plan.map[*a], plan.map[*b], simd::PreparedGate2q::new(m))
                }
                Action::Pauli(x, z, t) => Prepared::Pauli(TiledPauliRot::new(*x, *z, *t, bit)),
                Action::Diagonal(a, b, phases) => Prepared::Diagonal {
                    a: bit(*a).map_or(0, |q| 1 << q),
                    b: bit(*b).map_or(0, |q| 1 << q),
                    outer_a: if bit(*a).is_none() { 1 << a } else { 0 },
                    outer_b: if bit(*b).is_none() { 1 << b } else { 0 },
                    phases: *phases,
                },
                Action::Cx(a, b) => Prepared::Cx {
                    control: bit(*a).map_or(0, |q| 1 << q),
                    outer: if bit(*a).is_none() { 1 << a } else { 0 },
                    target: 1 << plan.map[*b],
                },
                Action::Swap(a, b) => {
                    let ma = 1 << plan.map[*a];
                    let mb = 1 << plan.map[*b];
                    Prepared::Swap(ma.min(mb), ma.max(mb))
                }
                Action::Opaque(_) => unreachable!(),
            });
            cursor += 1;
        }
        let pinned = self.pinned;
        #[cfg(test)]
        crate::backend::statevector::sweeps::tick();
        if plan.high.is_empty() {
            let len = 1usize << bits;
            #[cfg(feature = "parallel")]
            if self.num_qubits >= crate::backend::kernel_parallel_qubits() {
                self.state
                    .par_chunks_mut(len)
                    .enumerate()
                    .for_each(|(i, tile)| {
                        if pinned.matches_flat_tile(i * len, bits) {
                            apply_ops(tile, i * len, bits, &rest, &prepared);
                        }
                    });
                return;
            }
            for (i, tile) in self.state.chunks_mut(len).enumerate() {
                if pinned.matches_flat_tile(i * len, bits) {
                    apply_ops(tile, i * len, bits, &rest, &prepared);
                }
            }
            return;
        }
        let (active_rest, fixed_base) = pinned.filter_rest(&rest);
        let count = 1usize << active_rest.len();
        #[cfg(feature = "parallel")]
        if self.num_qubits >= crate::backend::kernel_parallel_qubits() {
            let ptr = SendPtr(self.state.as_mut_ptr());
            (0..count).into_par_iter().for_each(|outer| {
                // SAFETY: each outer index owns a disjoint subcube of the initialized state.
                unsafe {
                    apply_mixed_subcube(
                        ptr.as_complex_ptr(),
                        &plan,
                        &rest,
                        &active_rest,
                        fixed_base,
                        outer,
                        &prepared,
                    );
                }
            });
            return;
        }
        for outer in 0..count {
            // SAFETY: each outer index owns a disjoint subcube of the initialized state.
            unsafe {
                apply_mixed_subcube(
                    self.state.as_mut_ptr(),
                    &plan,
                    &rest,
                    &active_rest,
                    fixed_base,
                    outer,
                    &prepared,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::Backend;
    use crate::circuit::Instruction;
    use crate::gates::Gate;
    use smallvec::smallvec;

    fn random_prepared_state(n: usize) -> StatevectorBackend {
        let mut sv = StatevectorBackend::new(42);
        sv.init(n, 0).unwrap();
        for q in 0..n {
            sv.apply(&Instruction::Gate {
                gate: Gate::Ry(0.21 * (q + 1) as f64),
                targets: smallvec![q],
            })
            .unwrap();
            sv.apply(&Instruction::Gate {
                gate: Gate::Rz(0.17 * (q + 1) as f64),
                targets: smallvec![q],
            })
            .unwrap();
        }
        sv
    }

    #[test]
    fn mixed_cx_swap_and_outer_diagonal_match_gate_by_gate() {
        let n = 12;
        let cz_phases = [
            Complex64::new(1.0, 0.0),
            Complex64::new(1.0, 0.0),
            Complex64::new(1.0, 0.0),
            Complex64::new(-1.0, 0.0),
        ];

        // Case 1: flat low-qubit tile (`plan.high.is_empty()`), mixing outer Cx,
        // inner Cx (`control > target` and `control < target`), Swap, and outer Diagonal.
        let actions_flat = vec![
            Action::Cx(n - 1, 1),
            Action::Cx(3, 0),
            Action::Cx(0, 2),
            Action::Swap(1, 3),
            Action::Swap(2, 0),
            Action::Diagonal(n - 2, n - 1, cz_phases),
            Action::One(1, Gate::H.matrix_2x2()),
        ];
        // Case 2: high-qubit subcube (`!plan.high.is_empty()`), with pure outer Cx
        // exercising the `is_noop_for` skip path and another stage with Swap + Cx.
        let actions_noop_subcube = vec![Action::Cx(n - 2, n - 1)];
        let actions_high_mixed = vec![
            Action::Cx(n - 1, 0),
            Action::Cx(n - 2, n - 1),
            Action::Cx(n - 1, n - 2),
            Action::Swap(n - 1, n - 2),
            Action::Swap(0, n - 1),
            Action::Diagonal(n - 3, n - 4, cz_phases),
        ];

        for actions in [actions_flat, actions_noop_subcube, actions_high_mixed] {
            let mut got = random_prepared_state(n);
            let indices: Vec<usize> = (0..actions.len()).collect();
            got.apply_mixed_stage(&actions, &indices);

            let mut want = random_prepared_state(n);
            for action in &actions {
                match *action {
                    Action::Cx(a, b) => want
                        .apply(&Instruction::Gate {
                            gate: Gate::Cx,
                            targets: smallvec![a, b],
                        })
                        .unwrap(),
                    Action::Swap(a, b) => want
                        .apply(&Instruction::Gate {
                            gate: Gate::Swap,
                            targets: smallvec![a, b],
                        })
                        .unwrap(),
                    Action::Diagonal(a, b, _) => want
                        .apply(&Instruction::Gate {
                            gate: Gate::Cz,
                            targets: smallvec![a, b],
                        })
                        .unwrap(),
                    Action::One(q, _) => want
                        .apply(&Instruction::Gate {
                            gate: Gate::H,
                            targets: smallvec![q],
                        })
                        .unwrap(),
                    _ => unreachable!(),
                }
            }
            crate::test_support::assert_amps_close(got.state_vector(), want.state_vector(), 1e-12);
        }
    }
}
