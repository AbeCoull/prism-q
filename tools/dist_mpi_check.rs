//! MPI correctness check for the distributed state vector backend.
//!
//! Run under an MPI launcher; rank 0 compares the gathered distributed result
//! against a one process [`StatevectorBackend`] reference and exits nonzero on
//! mismatch so a test script can gate on the process exit code:
//!
//! ```text
//! . scripts\mpi-env.ps1
//! cargo build -p prism-q-tools --bin dist_mpi_check --features distributed-mpi
//! mpiexec -n 4 target\debug\dist_mpi_check.exe
//! ```
//!
//! Requires the `distributed-mpi` feature. Without it the binary prints a note
//! and exits 0 so a plain `cargo build -p prism-q-tools --bins` stays green.
//!
//! The worker thread uses a larger stack because debug SIMD kernels can exceed
//! the default MSVC main thread stack.

#[cfg(not(feature = "distributed-mpi"))]
fn main() {
    eprintln!("dist_mpi_check requires --features distributed-mpi; nothing to do.");
}

#[cfg(feature = "distributed-mpi")]
fn main() {
    let handle = std::thread::Builder::new()
        .stack_size(256 * 1024 * 1024)
        .spawn(run)
        .expect("spawn worker thread");
    handle.join().expect("worker thread panicked");
}

#[cfg(feature = "distributed-mpi")]
fn run() {
    use prism_q::backend::distributed_statevector::DistributedStatevectorBackend;
    use prism_q::backend::statevector::StatevectorBackend;
    use prism_q::circuit::Circuit;
    use prism_q::circuit::builder::CircuitBuilder;
    use prism_q::distributed::DistributedContext;
    use prism_q::sim::run_on;

    const SEED: u64 = 42;
    const TOL: f64 = 1e-10;

    // Cover local entanglement, global one qubit gates, and two qubit and
    // controlled gates whose operands span local and global qubits.
    fn build_circuit(num_qubits: usize, _local_qubits: usize) -> Circuit {
        let n = num_qubits;
        let hi = n - 1; // global with more than one rank
        let mid = n - 2; // global on 4+ ranks
        let mut b = CircuitBuilder::new(n);
        // Local entanglement on the bottom qubits.
        b.h(0).cx(0, 1).cx(1, 2);
        // One qubit gates on every qubit, including global targets.
        for q in 0..n {
            b.h(q);
        }
        b.rx(0.37, hi).t(hi).rz(-0.6, mid);
        // Two qubit and controlled gates spanning the local/global boundary.
        b.cx(0, hi) // control local, target global
            .cx(hi, 0) // control global, target local
            .cz(1, mid) // diagonal across the boundary
            .rzz(0.4, 2, hi) // parity diagonal across the boundary
            .swap(0, hi) // swap across the boundary
            .cphase(0.5, mid, hi); // controlled phase, both global on 4 ranks
        // Fusion tail: rotations and CX form MultiFused
        // and Fused2q; cphase forms BatchPhase.
        for q in 0..n {
            b.ry(0.2 + 0.01 * q as f64, q).rz(0.1, q);
        }
        for q in 0..n - 1 {
            b.cx(q, q + 1);
        }
        for q in 0..n - 1 {
            b.cphase(0.3, q, n - 1);
        }
        b.build()
    }

    let ctx = DistributedContext::world().expect("MPI world init");
    let rank = ctx.rank();
    let size = ctx.size();
    assert!(size.is_power_of_two(), "rank count must be a power of two");
    let p = size.trailing_zeros() as usize;

    if let Some(reps) = timed_reps() {
        timed_check(ctx, reps);
        return;
    }

    // 16 qubits crosses every fusion threshold (1q, 2q, multi, diagonal batch), so
    // the run exercises fused and batched gates spanning the global qubits.
    let num_qubits = 16;
    let local_qubits = num_qubits - p;
    let circuit = build_circuit(num_qubits, local_qubits);

    let mut backend = DistributedStatevectorBackend::new(ctx.clone(), SEED);
    let probs = run_on(&mut backend, &circuit)
        .expect("distributed run")
        .probabilities
        .expect("probabilities")
        .to_vec();

    if rank == 0 {
        let mut reference = StatevectorBackend::new(SEED);
        let expected = run_on(&mut reference, &circuit)
            .expect("reference run")
            .probabilities
            .expect("probabilities")
            .to_vec();

        assert_eq!(expected.len(), probs.len(), "length mismatch");
        let mut max_err = 0.0_f64;
        for (e, a) in expected.iter().zip(probs.iter()) {
            max_err = max_err.max((e - a).abs());
        }
        if max_err < TOL {
            println!("OK: {size} ranks, {num_qubits} qubits, max_err={max_err:.2e}");
        } else {
            eprintln!("FAIL: max_err={max_err:.3e} exceeds tol {TOL:.1e}");
            std::process::exit(1);
        }
    }

    // Measurement determinism: with a fixed seed every rank count must produce
    // the same classical outcomes. The script compares the printed signature
    // across `-n 1/2/4`. Reuse the existing context (MPI initializes only once).
    measurement_check(ctx.clone(), num_qubits);

    // Shot sampling: terminal measurements sample basis indices without
    // gathering the dense state on any rank.
    shots_check(ctx.clone(), num_qubits);

    // Batched Pauli expectations and single-pass operator variance.
    observable_check(ctx.clone(), num_qubits);

    // Distributed adjoint gradient against parameter-shift and dense reference.
    gradient_check(ctx.clone(), num_qubits);

    // Non-blocking sendrecv overlap progress check under MPI.
    overlap_check();

    // GPU-backed distributed shards when built with `gpu` on a CUDA host.
    #[cfg(feature = "gpu")]
    gpu_shard_check(ctx, num_qubits);
}

/// Repetition count of the timed arm, from `PRISM_DIST_TIMED_REPS`. Unset runs
/// the correctness checks instead.
#[cfg(feature = "distributed-mpi")]
fn timed_reps() -> Option<usize> {
    let raw = std::env::var("PRISM_DIST_TIMED_REPS").ok()?;
    Some(
        raw.trim()
            .parse()
            .expect("PRISM_DIST_TIMED_REPS must be a count"),
    )
}

/// Time `reps` applications of a global 1q wall, a boundary SWAP wall (direct
/// exchange), a planned cyclic wall (relabeling on), and an 8-observable Pauli
/// expectation query at 20 and 22 qubits. Every rank prints one `TIMED:` line
/// per circuit and width, after a warmup pass that grows the staging buffers.
/// Set `PRISM_DIST_EXCHANGE_CHUNK` to tile and pipeline the exchange.
#[cfg(feature = "distributed-mpi")]
fn timed_check(ctx: std::sync::Arc<prism_q::distributed::DistributedContext>, reps: usize) {
    use prism_q::PauliTerm;
    use prism_q::backend::Backend;
    use prism_q::backend::distributed_statevector::DistributedStatevectorBackend;
    use prism_q::circuit::Circuit;
    use prism_q::gates::Gate;
    use std::time::Instant;

    const SEED: u64 = 42;

    let rank = ctx.rank();
    let size = ctx.size();
    let chunk = prism_q::distributed::exchange_chunk();
    for n in [20usize, 22] {
        let top = n - 1;
        let mut wall_1q = Circuit::new(n, 0);
        for _ in 0..8 {
            wall_1q.add_gate(Gate::H, &[top]);
            wall_1q.add_gate(Gate::Rx(0.3), &[top]);
        }
        let mut wall_swap = Circuit::new(n, 0);
        wall_swap.add_gate(Gate::X, &[0]);
        for _ in 0..8 {
            wall_swap.add_gate(Gate::Swap, &[0, top]);
        }
        let mut cyclic_wall = Circuit::new(n, 0);
        for layer in 0..3 {
            for q in 0..n {
                cyclic_wall.add_gate(Gate::Ry(0.2 + 0.03 * (layer + q) as f64), &[q]);
            }
            for q in 0..n {
                cyclic_wall.add_gate(Gate::Cx, &[q, (q + 1) % n]);
            }
        }
        for (label, circuit, relabel) in [
            ("global_1q_wall", &wall_1q, false),
            ("boundary_swap_wall", &wall_swap, false),
            ("cyclic_wall_relabel", &cyclic_wall, true),
        ] {
            let mut backend = DistributedStatevectorBackend::new(ctx.clone(), SEED);
            backend.set_relabel(relabel);
            backend.init(n, 0).expect("init");
            backend
                .apply_instructions(&circuit.instructions)
                .expect("warmup");
            // The marginal is one gather, so it lines the ranks up before
            // the clock starts.
            backend.qubit_probability(0).expect("sync");
            let start = Instant::now();
            for _ in 0..reps {
                backend
                    .apply_instructions(&circuit.instructions)
                    .expect("timed run");
            }
            let wall_ms = start.elapsed().as_secs_f64() * 1e3;
            println!(
                "TIMED: ranks={size} rank={rank} circuit={label} qubits={n} reps={reps} \
                 chunk={chunk} messages={} wall_ms={wall_ms:.3} per_rep_ms={:.3}",
                backend.exchange_messages(),
                wall_ms / reps as f64
            );
        }

        let mut backend = DistributedStatevectorBackend::new(ctx.clone(), SEED);
        backend.init(n, 0).expect("init");
        backend
            .apply_instructions(&cyclic_wall.instructions)
            .expect("prep");
        let observables: Vec<Vec<PauliTerm>> = (0..4)
            .map(|k| vec![PauliTerm::z(k * n / 4)])
            .chain((0..4).map(|k| vec![PauliTerm::x(k * n / 4), PauliTerm::z(top)]))
            .collect();
        let _ = backend.pauli_expectations(&observables).expect("warmup");
        backend.qubit_probability(0).expect("sync");
        let start = Instant::now();
        for _ in 0..reps {
            let _ = backend.pauli_expectations(&observables).expect("timed");
        }
        let wall_ms = start.elapsed().as_secs_f64() * 1e3;
        println!(
            "TIMED: ranks={size} rank={rank} circuit=pauli_expectations_8 qubits={n} reps={reps} \
             chunk={chunk} messages={} wall_ms={wall_ms:.3} per_rep_ms={:.3}",
            backend.exchange_messages(),
            wall_ms / reps as f64
        );
    }
}

#[cfg(feature = "distributed-mpi")]
fn measurement_check(
    ctx: std::sync::Arc<prism_q::distributed::DistributedContext>,
    num_qubits: usize,
) {
    use prism_q::backend::distributed_statevector::DistributedStatevectorBackend;
    use prism_q::circuit::builder::CircuitBuilder;
    use prism_q::sim::run_on;

    const SEED: u64 = 42;

    let n = num_qubits;
    let mut b = CircuitBuilder::new_with_classical(n, n);
    // Superposition + entanglement, then measure every qubit (local and global).
    for q in 0..n {
        b.h(q);
    }
    for q in 0..n - 1 {
        b.cx(q, q + 1);
    }
    for q in 0..n {
        b.measure(q, q);
    }
    let circuit = b.build();

    let rank = ctx.rank();
    let size = ctx.size();
    let mut backend = DistributedStatevectorBackend::new(ctx.clone(), SEED);
    let out = run_on(&mut backend, &circuit).expect("distributed measurement run");

    // Same circuit with qubit relabeling disabled, for the cost comparison.
    let mut direct = DistributedStatevectorBackend::new(ctx, SEED);
    direct.set_relabel(false);
    let direct_out = run_on(&mut direct, &circuit).expect("direct measurement run");
    assert_eq!(
        out.classical_bits, direct_out.classical_bits,
        "relabel and direct runs must measure identical outcomes"
    );

    if rank == 0 {
        // Pack the outcome bits into a signature for rank count comparison.
        let mut sig: u64 = 0;
        for (i, &bit) in out.classical_bits.iter().enumerate() {
            if bit {
                sig ^= 1u64 << (i % 64);
            }
        }
        println!("MEAS: {size} ranks, outcome_sig=0x{sig:016x}");
        // Communication cost proxy: messages and amplitudes exchanged by rank 0,
        // with qubit relabeling (default) and with direct per-gate exchange.
        println!(
            "COMM: {size} ranks, messages={}, amplitudes={}",
            backend.exchange_messages(),
            backend.exchange_amplitudes()
        );
        println!(
            "COMM-DIRECT: {size} ranks, messages={}, amplitudes={}",
            direct.exchange_messages(),
            direct.exchange_amplitudes()
        );
    }
}

#[cfg(feature = "distributed-mpi")]
fn shots_check(ctx: std::sync::Arc<prism_q::distributed::DistributedContext>, num_qubits: usize) {
    use prism_q::circuit::builder::CircuitBuilder;

    const SEED: u64 = 42;
    const NUM_SHOTS: usize = 200;

    let n = num_qubits;
    let mut b = CircuitBuilder::new_with_classical(n, n);
    b.h(0);
    for q in 0..n - 1 {
        b.cx(q, q + 1);
    }
    for q in 0..n {
        b.measure(q, q);
    }
    let circuit = b.build();

    let rank = ctx.rank();
    let size = ctx.size();
    let result = prism_q::simulate(&circuit)
        .distributed(ctx)
        .seed(SEED)
        .shots(NUM_SHOTS)
        .expect("distributed shots");

    let mut ones = 0usize;
    let mut sig: u64 = 0xcbf2_9ce4_8422_2325;
    for shot in &result.shots {
        assert!(
            shot.iter().all(|&bit| bit == shot[0]),
            "GHZ shot must be all zeros or all ones"
        );
        ones += shot[0] as usize;
        sig = (sig ^ shot[0] as u64).wrapping_mul(0x0000_0100_0000_01b3);
    }
    assert!(
        ones > 0 && ones < NUM_SHOTS,
        "200 GHZ shots should produce both outcomes"
    );

    if rank == 0 {
        println!("SHOTS: {size} ranks, ones={ones}/{NUM_SHOTS}, shots_sig=0x{sig:016x}");
    }
}

#[cfg(feature = "distributed-mpi")]
fn observable_check(
    ctx: std::sync::Arc<prism_q::distributed::DistributedContext>,
    num_qubits: usize,
) {
    use prism_q::circuit::builder::CircuitBuilder;
    use prism_q::{BackendKind, PauliObservable, PauliTerm, simulate};

    const SEED: u64 = 42;
    const TOL: f64 = 1e-9;

    let n = num_qubits.min(12);
    let top = n - 1;
    let hi = n - 2;
    let mut b = CircuitBuilder::new(n);
    for q in 0..n {
        b.ry(0.2 + 0.07 * q as f64, q);
    }
    for q in 0..n - 1 {
        b.cx(q, q + 1);
    }
    b.swap(0, top).rx(0.5, hi).ry(-0.4, top);
    let circuit = b.build();

    let obs = PauliObservable::from_terms([
        (0.6, vec![PauliTerm::z(0), PauliTerm::z(top)]),
        (-0.4, vec![PauliTerm::x(top)]),
        (0.5, vec![PauliTerm::y(hi), PauliTerm::x(top)]),
        (-0.3, vec![PauliTerm::x(1), PauliTerm::y(top)]),
        (0.8, vec![PauliTerm::y(hi)]),
        (1.2, Vec::new()),
    ])
    .expect("observable");

    let rank = ctx.rank();
    let size = ctx.size();
    let dist_var = simulate(&circuit)
        .distributed(ctx.clone())
        .seed(SEED)
        .observable_variance(&obs)
        .expect("distributed observable_variance");
    let dist_exp = simulate(&circuit)
        .distributed(ctx)
        .seed(SEED)
        .observable_expectation(&obs)
        .expect("distributed observable_expectation");

    if rank == 0 {
        let ref_var = simulate(&circuit)
            .backend(BackendKind::Statevector)
            .seed(SEED)
            .observable_variance(&obs)
            .expect("reference observable_variance");
        let ref_exp = simulate(&circuit)
            .backend(BackendKind::Statevector)
            .seed(SEED)
            .observable_expectation(&obs)
            .expect("reference observable_expectation");

        assert!(
            (dist_var.mean - ref_var.mean).abs() < TOL,
            "observable_variance mean mismatch: {} vs {}",
            dist_var.mean,
            ref_var.mean
        );
        assert!(
            (dist_var.variance - ref_var.variance).abs() < TOL,
            "observable_variance mismatch: {} vs {}",
            dist_var.variance,
            ref_var.variance
        );
        assert!(
            (dist_exp.mean - ref_exp.mean).abs() < TOL,
            "observable_expectation mean mismatch"
        );
        assert!(
            (dist_exp.variance.unwrap() - ref_exp.variance.unwrap()).abs() < TOL,
            "observable_expectation grouped variance mismatch"
        );
        println!(
            "OBS: {size} ranks, mean={:.6}, var={:.6}",
            dist_var.mean, dist_var.variance
        );
    }
}

#[cfg(feature = "distributed-mpi")]
fn gradient_check(
    ctx: std::sync::Arc<prism_q::distributed::DistributedContext>,
    num_qubits: usize,
) {
    use prism_q::circuit::Parameters;
    use prism_q::circuit::builder::CircuitBuilder;
    use prism_q::{BackendKind, PauliObservable, PauliTerm, simulate};

    const SEED: u64 = 42;
    const TOL: f64 = 1e-8;

    let n = num_qubits.min(10);
    let top = n - 1;
    let hi = n - 2;
    let mut b = CircuitBuilder::new(n);
    b.rx(0.35, 0)
        .ry(0.55, 1)
        .rx(-0.45, hi)
        .ry(0.65, top)
        .cx(0, top)
        .cz(1, hi)
        .rzz(0.3, 0, top)
        .swap(1, top)
        .rz(0.4, top)
        .ry(-0.25, hi);
    let circuit = b.build();
    let params = Parameters::all_rotations(&circuit);

    let ham = PauliObservable::from_terms([
        (0.7, vec![PauliTerm::z(0), PauliTerm::z(top)]),
        (-0.5, vec![PauliTerm::x(top)]),
        (0.4, vec![PauliTerm::y(hi), PauliTerm::x(top)]),
        (0.9, Vec::new()),
    ])
    .expect("hamiltonian");

    let rank = ctx.rank();
    let size = ctx.size();
    let adj = simulate(&circuit)
        .distributed(ctx.clone())
        .seed(SEED)
        .expectation_gradient(&ham, &params)
        .expect("distributed adjoint gradient");
    let shift = simulate(&circuit)
        .distributed(ctx)
        .seed(SEED)
        .expectation_gradient_shift(&ham, &params)
        .expect("distributed shift gradient");

    assert!(
        (adj.value - shift.value).abs() < TOL,
        "rank {rank}: value mismatch {} vs {}",
        adj.value,
        shift.value
    );
    let mut max_diff = 0.0_f64;
    for (&a, &s) in adj.gradient.iter().zip(shift.gradient.iter()) {
        max_diff = max_diff.max((a - s).abs());
    }
    assert!(
        max_diff < TOL,
        "rank {rank}: adjoint vs shift gradient max_diff={max_diff:.3e}"
    );

    if rank == 0 {
        let ref_adj = simulate(&circuit)
            .backend(BackendKind::Statevector)
            .seed(SEED)
            .expectation_gradient(&ham, &params)
            .expect("reference adjoint gradient");
        let mut max_sv_diff = (adj.value - ref_adj.value).abs();
        for (&a, &r) in adj.gradient.iter().zip(ref_adj.gradient.iter()) {
            max_sv_diff = max_sv_diff.max((a - r).abs());
        }
        assert!(
            max_sv_diff < TOL,
            "distributed vs statevector adjoint max_diff={max_sv_diff:.3e}"
        );
        println!(
            "GRAD: {size} ranks, params={}, max_shift_diff={max_diff:.2e}, max_sv_diff={max_sv_diff:.2e}",
            adj.gradient.len()
        );
    }
}

#[cfg(feature = "distributed-mpi")]
fn overlap_check() {
    use num_complex::Complex64;
    use prism_q::distributed::comm::{MpiComm, RankComm};

    let comm = MpiComm::attach_world()
        .expect("attach MPI world")
        .expect("MPI must be initialized");
    let rank = comm.rank();
    let size = comm.size();
    let partner = if size > 1 { rank ^ 1 } else { rank };
    let send: Vec<Complex64> = (0..64)
        .map(|k| Complex64::new((rank * 1000 + k) as f64, -(k as f64)))
        .collect();
    let mut recv = vec![Complex64::new(0.0, 0.0); 64];
    let mut ran = false;
    comm.sendrecv_c64_overlap(partner, &send, &mut recv, &mut || {
        ran = true;
    });
    assert!(ran, "overlap work callback must run on rank {rank}");
    for (k, &got) in recv.iter().enumerate() {
        let want = Complex64::new((partner * 1000 + k) as f64, -(k as f64));
        assert_eq!(got, want, "rank {rank} overlap slot {k}");
    }
    if rank == 0 {
        println!("OVERLAP: {size} ranks, 64 amplitudes verified");
    }
}

#[cfg(all(feature = "distributed-mpi", feature = "gpu"))]
fn gpu_shard_check(
    ctx: std::sync::Arc<prism_q::distributed::DistributedContext>,
    num_qubits: usize,
) {
    use prism_q::circuit::Parameters;
    use prism_q::circuit::builder::CircuitBuilder;
    use prism_q::distributed::comm::{MpiComm, RankComm};
    use prism_q::gpu::GpuContext;
    use prism_q::{BackendKind, PauliObservable, PauliTerm, Placement, simulate};

    const SEED: u64 = 42;
    const TOL: f64 = 1e-8;

    let comm = MpiComm::attach_world()
        .expect("attach MPI world")
        .expect("MPI must be initialized");
    let local_avail = u64::from(GpuContext::is_available());
    let all_avail = comm.allgather_u64(&[local_avail]);
    if all_avail.iter().any(|&v| v == 0) {
        if ctx.rank() == 0 {
            println!("GPU-SHARD: skipped (CUDA device not available on every rank)");
        }
        return;
    }
    let gpu = GpuContext::new(0).expect("init CUDA context");
    let n = num_qubits.min(12);
    let top = n - 1;
    let hi = n - 2;
    let mut b = CircuitBuilder::new(n);
    for q in 0..n {
        b.ry(0.2 + 0.05 * q as f64, q);
    }
    for q in 0..n - 1 {
        b.cx(q, q + 1);
    }
    b.rzz(0.3, 0, top).swap(1, top).rx(0.4, top).ry(-0.3, hi);
    let circuit = b.build();
    let params = Parameters::all_rotations(&circuit);
    let ham = PauliObservable::from_terms([
        (0.7, vec![PauliTerm::z(0), PauliTerm::z(top)]),
        (-0.5, vec![PauliTerm::x(top)]),
        (0.4, vec![PauliTerm::y(hi), PauliTerm::x(top)]),
        (0.9, Vec::new()),
    ])
    .expect("hamiltonian");

    let rank = ctx.rank();
    let size = ctx.size();
    let out = simulate(&circuit)
        .distributed_gpu(ctx.clone(), gpu.clone())
        .seed(SEED)
        .run()
        .expect("distributed GPU run");
    assert_eq!(out.metadata.placement, Placement::Device);
    let var = simulate(&circuit)
        .distributed_gpu(ctx.clone(), gpu.clone())
        .seed(SEED)
        .observable_variance(&ham)
        .expect("distributed GPU variance");
    let grad = simulate(&circuit)
        .distributed_gpu(ctx, gpu)
        .seed(SEED)
        .expectation_gradient(&ham, &params)
        .expect("distributed GPU adjoint gradient");

    if rank == 0 {
        let ref_out = simulate(&circuit)
            .backend(BackendKind::Statevector)
            .seed(SEED)
            .run()
            .expect("reference run");
        let ref_var = simulate(&circuit)
            .backend(BackendKind::Statevector)
            .seed(SEED)
            .observable_variance(&ham)
            .expect("reference variance");
        let ref_grad = simulate(&circuit)
            .backend(BackendKind::Statevector)
            .seed(SEED)
            .expectation_gradient(&ham, &params)
            .expect("reference gradient");
        let gpu_probs = out.probabilities.expect("probs").to_vec();
        let ref_probs = ref_out.probabilities.expect("ref probs").to_vec();
        let mut max_prob_err = 0.0_f64;
        for (a, e) in gpu_probs.iter().zip(ref_probs.iter()) {
            max_prob_err = max_prob_err.max((a - e).abs());
        }
        assert!(max_prob_err < TOL, "GPU shard prob err {max_prob_err:.3e}");
        assert!((var.mean - ref_var.mean).abs() < TOL);
        assert!((var.variance - ref_var.variance).abs() < TOL);
        assert!((grad.value - ref_grad.value).abs() < TOL);
        let mut max_grad_err = 0.0_f64;
        for (a, e) in grad.gradient.iter().zip(ref_grad.gradient.iter()) {
            max_grad_err = max_grad_err.max((a - e).abs());
        }
        assert!(max_grad_err < TOL, "GPU shard grad err {max_grad_err:.3e}");
        println!(
            "GPU-SHARD: {size} ranks, {n} qubits, max_prob_err={max_prob_err:.2e}, max_grad_err={max_grad_err:.2e}"
        );
    }
}
