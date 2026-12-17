//! Reverse-mode adjoint gradient backpropagation for [`SpectralDmState`].

use num_complex::Complex64;

#[cfg(feature = "parallel")]
use crate::backend::kernel_parallel_qubits;
use crate::backend::pauli_eval::pauli_sandwiches_from_masks;
use crate::backend::statevector::StatevectorBackend;
use crate::circuit::parameter::Parameters;
use crate::circuit::{Circuit, Instruction};
use crate::engines::adjoint_gradient::{build_lambda_and_value, generator_masks};
use crate::engines::noise::{NoiseEvent, NoiseModel};
use crate::error::Result;
use crate::gates::Gate;
use crate::limits::ResolvedLimits;
use crate::observable::{PauliObservable, pauli_masks, validate_weighted_observable};

use super::linalg::{
    colmajor_matmul, pack_1q_sectors, pack_2q_sectors, unpack_1q_sectors, unpack_2q_sectors,
};

use super::*;

/// Backpropagate the adjoint state `lambda` through a recorded compression step
/// `S_new = S * C` via the exact adjoint `L_in = L_out * C^H`.
pub(super) fn backprop_compression(
    lambda: &mut Vec<StatevectorBackend>,
    n: usize,
    limits: &ResolvedLimits,
    rec: &RecordedCompression,
    scratch_l: &mut Vec<Complex64>,
    scratch_out: &mut Vec<Complex64>,
) -> Result<()> {
    match rec.kind {
        CompressionKind::OneQubit(q) => {
            let half = 1usize << (n - 1);
            pack_1q_sectors(lambda, n, q, scratch_l)?;
            let k = 2 * rec.r_out;
            let cols = 2 * rec.r_in;
            colmajor_matmul(
                &scratch_l[..half * k],
                &rec.c_mat,
                half,
                k,
                cols,
                true,
                scratch_out,
            )?;
            resize_vec_kets(lambda, n, limits, rec.r_in)?;
            unpack_1q_sectors(&scratch_out[..half * cols], n, q, lambda);
        }
        CompressionKind::TwoQubit(q0, q1) => {
            let quarter = 1usize << (n - 2);
            pack_2q_sectors(lambda, n, q0, q1, scratch_l)?;
            let k = 4 * rec.r_out;
            let cols = 4 * rec.r_in;
            colmajor_matmul(
                &scratch_l[..quarter * k],
                &rec.c_mat,
                quarter,
                k,
                cols,
                true,
                scratch_out,
            )?;
            resize_vec_kets(lambda, n, limits, rec.r_in)?;
            unpack_2q_sectors(&scratch_out[..quarter * cols], n, q0, q1, lambda);
        }
    }
    Ok(())
}

pub(super) fn resize_vec_kets(
    kets: &mut Vec<StatevectorBackend>,
    n: usize,
    limits: &ResolvedLimits,
    r_new: usize,
) -> Result<()> {
    if r_new < kets.len() {
        kets.truncate(r_new);
    } else {
        while kets.len() < r_new {
            kets.push(zero_ket_with_limits(n, limits)?);
        }
    }
    Ok(())
}

/// Replay a recorded linear compression step forward without rerunning eigendecomposition.
pub(super) fn replay_compression_forward(
    phi: &mut SpectralDmState,
    rec: &RecordedCompression,
) -> Result<()> {
    match rec.kind {
        CompressionKind::OneQubit(q) => {
            let half = 1usize << (phi.num_qubits - 1);
            pack_1q_sectors(&phi.kets, phi.num_qubits, q, &mut phi.scratch_s)?;
            let k = 2 * rec.r_in;
            let cols = 2 * rec.r_out;
            colmajor_matmul(
                &phi.scratch_s[..half * k],
                &rec.c_mat,
                half,
                k,
                cols,
                false,
                &mut phi.scratch_out,
            )?;
            phi.resize_kets(rec.r_out)?;
            unpack_1q_sectors(
                &phi.scratch_out[..half * cols],
                phi.num_qubits,
                q,
                &mut phi.kets,
            );
        }
        CompressionKind::TwoQubit(q0, q1) => {
            let quarter = 1usize << (phi.num_qubits - 2);
            pack_2q_sectors(&phi.kets, phi.num_qubits, q0, q1, &mut phi.scratch_s)?;
            let k = 4 * rec.r_in;
            let cols = 4 * rec.r_out;
            colmajor_matmul(
                &phi.scratch_s[..quarter * k],
                &rec.c_mat,
                quarter,
                k,
                cols,
                false,
                &mut phi.scratch_out,
            )?;
            phi.resize_kets(rec.r_out)?;
            unpack_2q_sectors(
                &phi.scratch_out[..quarter * cols],
                phi.num_qubits,
                q0,
                q1,
                &mut phi.kets,
            );
        }
    }
    Ok(())
}

/// Compute `Tr(rho_tilde H)` and its reverse-mode adjoint gradient on [`SpectralDmState`]
/// under optional CPTP noise.
///
/// Exact when no eigenvalues are dropped (`report.discarded_trace == 0.0`). When modes are
/// truncated, evaluates the frozen subspace reverse-mode adjoint (error against the exact
/// noisy gradient scales as `O(||H||_inf * sqrt(discarded_trace))` and omits the derivative
/// of the truncation projector). Identity terms in `hamiltonian` contribute zero to the
/// gradient. Uses `O(sqrt(M))` segmented checkpointing across `M` non-unitary steps;
/// `options.fuse_unitary_runs` is not used during gradient replay. Rejects `QftBlock`,
/// measurements, conditionals, guarded regions, save instructions, readout error, leakage,
/// and quasi-static channels.
///
/// # Examples
///
/// ```
/// use prism_q::circuit::{Circuit, Parameters};
/// use prism_q::gates::Gate;
/// use prism_q::engines::spectral_dm::{SpectralDmOptions, run_spectral_dm_gradient};
/// use prism_q::{PauliObservable, PauliTerm};
///
/// let mut c = Circuit::new(2, 0);
/// c.add_gate(Gate::Ry(0.4), &[0]);
/// c.add_gate(Gate::Cx, &[0, 1]);
/// let params = Parameters::all_rotations(&c);
/// let ham = PauliObservable::from_terms([(1.0, vec![PauliTerm::z(0)])]).unwrap();
/// let out = run_spectral_dm_gradient(&c, None, &ham, &params, SpectralDmOptions::default())
///     .unwrap();
/// assert!((out.value - 0.4_f64.cos()).abs() < 1e-12);
/// assert!((out.gradient[0] + 0.4_f64.sin()).abs() < 1e-12);
/// ```
pub fn run_spectral_dm_gradient(
    circuit: &Circuit,
    noise: Option<&NoiseModel>,
    hamiltonian: &PauliObservable,
    params: &Parameters,
    options: SpectralDmOptions,
) -> Result<SpectralDmGradient> {
    validate_qubit_count(circuit.num_qubits)?;
    options.validate()?;
    validate_evolution_inputs(circuit, noise, circuit.num_qubits, false)?;
    validate_weighted_observable(hamiltonian.terms(), circuit.num_qubits)?;
    params.validate(circuit)?;

    let n = circuit.num_qubits;
    with_spectral_pool(n, || {
        run_spectral_dm_gradient_inner(circuit, noise, hamiltonian, params, options)
    })
}

/// Device variant of [`run_spectral_dm_gradient`].
///
/// Keeps spectral eigenkets, adjoint states, and Kraus Gram and recombination steps on
/// `ctx`, spilling checkpoints to host memory when free VRAM falls below headroom.
#[cfg(feature = "gpu")]
pub fn run_spectral_dm_gradient_with_gpu(
    circuit: &Circuit,
    noise: Option<&NoiseModel>,
    hamiltonian: &PauliObservable,
    params: &Parameters,
    options: SpectralDmOptions,
    ctx: std::sync::Arc<crate::gpu::GpuContext>,
) -> Result<SpectralDmGradient> {
    validate_qubit_count(circuit.num_qubits)?;
    options.validate()?;
    validate_evolution_inputs(circuit, noise, circuit.num_qubits, false)?;
    validate_weighted_observable(hamiltonian.terms(), circuit.num_qubits)?;
    params.validate(circuit)?;
    #[cfg(feature = "parallel")]
    crate::backend::init_thread_pool();
    gpu::run_spectral_dm_gradient_gpu(circuit, noise, hamiltonian, params, options, ctx)
}

pub(super) fn run_spectral_dm_gradient_inner(
    circuit: &Circuit,
    noise: Option<&NoiseModel>,
    hamiltonian: &PauliObservable,
    params: &Parameters,
    options: SpectralDmOptions,
) -> Result<SpectralDmGradient> {
    let n = circuit.num_qubits;
    let num_inst = circuit.instructions.len();
    let mut links_by_inst: Vec<Vec<(usize, f64)>> = vec![Vec::new(); num_inst];
    for link in params.links() {
        links_by_inst[link.instruction].push((link.slot, link.scale));
    }

    // Count instructions carrying non-unitary operations to size O(sqrt(M)) checkpoint stride.
    let nonunitary_insts: Vec<usize> = (0..num_inst)
        .filter(|&i| {
            matches!(circuit.instructions[i], Instruction::Reset { .. })
                || noise
                    .and_then(|m| m.after_gate.get(i))
                    .is_some_and(|evs| !evs.is_empty())
        })
        .collect();
    let stride = (nonunitary_insts.len() as f64).sqrt().ceil().max(1.0) as usize;

    // Forward pass: evolve state, record linear compression maps and segment checkpoints.
    let mut phi = SpectralDmState::new(n, options)?;
    let limits = phi.limits;
    let mut tape: Vec<RecordedCompression> = Vec::new();
    let mut tape_range: Vec<(usize, usize)> = Vec::with_capacity(num_inst);
    let mut checkpoints: Vec<(usize, Vec<Vec<Complex64>>)> = Vec::new();
    let mut nonunitary_seen = 0usize;

    for (idx, inst) in circuit.instructions.iter().enumerate() {
        let events: &[NoiseEvent] = noise
            .and_then(|m| m.after_gate.get(idx))
            .map_or(&[], Vec::as_slice);
        let is_nonunitary = matches!(inst, Instruction::Reset { .. }) || !events.is_empty();
        if is_nonunitary {
            if nonunitary_seen.is_multiple_of(stride) {
                checkpoints.push((idx, phi.snapshot_kets()?));
            }
            nonunitary_seen += 1;
        }

        let t_start = tape.len();
        match inst {
            Instruction::Gate { gate, targets } => {
                phi.apply_gate_unchecked(gate, targets)?;
                for ev in events {
                    phi.apply_channel_recorded(&ev.qubits, &ev.channel, Some(&mut tape))?;
                }
            }
            Instruction::Reset { qubit } => {
                let reset_kraus = [[[ONE, ZERO], [ZERO, ZERO]], [[ZERO, ONE], [ZERO, ZERO]]];
                phi.apply_1q_kraus_recorded(*qubit, &reset_kraus, Some(&mut tape))?;
                for ev in events {
                    phi.apply_channel_recorded(&ev.qubits, &ev.channel, Some(&mut tape))?;
                }
            }
            Instruction::Barrier { .. } => {
                for ev in events {
                    phi.apply_channel_recorded(&ev.qubits, &ev.channel, Some(&mut tape))?;
                }
            }
            Instruction::Measure { .. }
            | Instruction::Conditional { .. }
            | Instruction::Region(_)
            | Instruction::Save { .. } => unreachable!("validated above"),
        }
        tape_range.push((t_start, tape.len()));
    }

    let report = phi.report();

    // Split out the constant identity term so c_0 * I contributes exact 0.0 to gradient
    // even when truncation makes Tr(rho_tilde(theta)) vary with theta.
    let (id_offset, traceless) = hamiltonian.split_identity();
    let masked: Vec<(f64, usize, usize, u32)> = traceless
        .terms()
        .iter()
        .map(|(coeff, terms)| {
            let (xm, zm, ny) = pauli_masks(terms, n)?;
            Ok((*coeff, xm, zm, ny))
        })
        .collect::<Result<_>>()?;

    let mut traceless_value = 0.0f64;
    let mut lambda: Vec<StatevectorBackend> = Vec::with_capacity(phi.rank());
    for ket in &phi.kets {
        let (v, lam_state) = build_lambda_and_value(ket.state_vector(), &masked)?;
        traceless_value += v;
        lambda.push(new_ket_with_limits(n, lam_state, &limits));
    }
    let value = id_offset * report.trace + traceless_value;

    let mut gradient = vec![0.0f64; params.num_slots()];
    let earliest = match params.links().iter().map(|l| l.instruction).min() {
        Some(e) => e,
        None => {
            return Ok(SpectralDmGradient {
                value,
                gradient,
                report,
            });
        }
    };

    // Purely unitary circuit or all trainable gates sit strictly after the last non-unitary op:
    // `phi` is already at `num_inst`, so walk backward in place without replaying any segment.
    let last_nonunitary = nonunitary_insts.last().copied();
    if checkpoints.is_empty() || last_nonunitary.is_some_and(|last_nu| earliest > last_nu) {
        for idx in (earliest..num_inst).rev() {
            step_backward_gate(
                &mut phi,
                &mut lambda,
                &circuit.instructions[idx],
                &links_by_inst[idx],
                idx > earliest,
                &mut gradient,
            );
        }
        return Ok(SpectralDmGradient {
            value,
            gradient,
            report,
        });
    }

    // Build segment boundaries: `[start_idx, end_idx)` where `end_idx` is exclusive.
    let num_segs = checkpoints.len();
    let mut seg_starts: Vec<usize> = checkpoints.iter().map(|&(i, _)| i).collect();
    seg_starts.push(num_inst);
    let first_cp_idx = checkpoints[0].0;

    for seg in (0..num_segs).rev() {
        let s_start = seg_starts[seg];
        let s_end = seg_starts[seg + 1];
        if s_end <= earliest {
            break;
        }

        // Release finished checkpoint buffers; keep checkpoint 0 only if needed for a prefix.
        if seg > 0 || earliest >= first_cp_idx {
            let (_, cp_snap) = checkpoints.pop().expect("checkpoint exists for segment");
            phi.restore_kets_owned(cp_snap);
        } else {
            phi.restore_kets_clone(&checkpoints[0].1)?;
        }

        let mut post_gate_snaps: Vec<(usize, Vec<Vec<Complex64>>)> = Vec::new();
        for (idx, inst) in circuit.instructions[s_start..s_end].iter().enumerate() {
            let abs_idx = s_start + idx;
            let (t0, t1) = tape_range[abs_idx];
            if let Instruction::Gate { gate, targets } = inst {
                phi.apply_gate_unchecked(gate, targets)?;
            }
            if t0 < t1 {
                post_gate_snaps.push((abs_idx, phi.snapshot_kets()?));
                for rec in &tape[t0..t1] {
                    replay_compression_forward(&mut phi, rec)?;
                }
            }
        }

        let stop = s_start.max(earliest);
        for abs_idx in (stop..s_end).rev() {
            let (t0, t1) = tape_range[abs_idx];
            if t0 < t1 {
                for rec in tape[t0..t1].iter().rev() {
                    backprop_compression(
                        &mut lambda,
                        n,
                        &limits,
                        rec,
                        &mut phi.scratch_s,
                        &mut phi.scratch_out,
                    )?;
                }
                let (snap_idx, snap) = post_gate_snaps
                    .pop()
                    .expect("non-unitary snapshot recorded during replay");
                debug_assert_eq!(snap_idx, abs_idx);
                phi.restore_kets_owned(snap);
            }

            step_backward_gate(
                &mut phi,
                &mut lambda,
                &circuit.instructions[abs_idx],
                &links_by_inst[abs_idx],
                abs_idx > earliest,
                &mut gradient,
            );
        }
    }

    // Finish the unitary prefix `[earliest, first_cp_idx)` if any trainable gate lies there.
    if earliest < first_cp_idx {
        let (_, cp0) = checkpoints.pop().expect("checkpoint 0 retained for prefix");
        phi.restore_kets_owned(cp0);
        for abs_idx in (earliest..first_cp_idx).rev() {
            step_backward_gate(
                &mut phi,
                &mut lambda,
                &circuit.instructions[abs_idx],
                &links_by_inst[abs_idx],
                abs_idx > earliest,
                &mut gradient,
            );
        }
    }

    Ok(SpectralDmGradient {
        value,
        gradient,
        report,
    })
}

pub(super) fn step_backward_gate(
    phi: &mut SpectralDmState,
    lambda: &mut [StatevectorBackend],
    inst: &Instruction,
    links: &[(usize, f64)],
    invert: bool,
    gradient: &mut [f64],
) {
    if let Instruction::Gate { gate, targets } = inst {
        if !links.is_empty() {
            accumulate_gate_gradient(&phi.kets, lambda, gate, targets, links, gradient);
        }
        if invert {
            let inv_g = gate.inverse();
            let _ = phi.apply_gate_unchecked(&inv_g, targets);
            apply_gate_to_kets(lambda, phi.num_qubits, &inv_g, targets);
        }
    }
}

pub(super) fn apply_gate_to_kets(
    kets: &mut [StatevectorBackend],
    n: usize,
    gate: &Gate,
    targets: &[usize],
) {
    #[cfg(feature = "parallel")]
    if n < kernel_parallel_qubits() && kets.len() > 1 {
        use rayon::prelude::*;
        kets.par_iter_mut()
            .for_each(|ket| ket.dispatch_gate(gate, targets));
        return;
    }
    let _ = n;
    for ket in kets {
        ket.dispatch_gate(gate, targets);
    }
}

pub(super) fn accumulate_gate_gradient(
    phi_kets: &[StatevectorBackend],
    lambda_kets: &[StatevectorBackend],
    gate: &Gate,
    targets: &[usize],
    links: &[(usize, f64)],
    gradient: &mut [f64],
) {
    if links.is_empty() {
        return;
    }
    let Some(kind) = gate.pauli_generator() else {
        return;
    };
    let mask = [generator_masks(kind, targets)];
    let mut sum_im = 0.0f64;
    for (p, l) in phi_kets.iter().zip(lambda_kets.iter()) {
        let val = pauli_sandwiches_from_masks(l.state_vector(), p.state_vector(), &mask)[0];
        sum_im += val.im;
    }
    for &(slot, scale) in links {
        gradient[slot] += scale * sum_im;
    }
}
