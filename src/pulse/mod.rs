//! Gate-level unitaries, channels, Pauli rates and leakage compiled from a pulse schedule
//! on a model of one to three transmons, with optional T1/T2 Lindblad relaxation.
//! Unstable: outside the crate's stability promise, so any item here may change or go in
//! a minor release.

mod compiled;
mod device;
mod integrate;
mod schedule;

pub use compiled::CompiledGate;
pub use device::{Device, Transmon};
pub use schedule::{Envelope, Schedule};

use num_complex::Complex64;

/// Largest product of per-site levels a device may have.
pub const MAX_DIMENSION: usize = 4096;

/// Invalid device or schedule input to [`compile`] and [`evolve`].
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum PulseError {
    #[error("a device needs one to three sites, got {0}")]
    SiteCount(usize),

    #[error("site {site} keeps {levels} levels; a transmon needs at least 2")]
    TooFewLevels { site: usize, levels: usize },

    #[error("the device has dimension {0}, above the limit of {MAX_DIMENSION}")]
    DimensionTooLarge(usize),

    #[error("{what} is not finite: {value}")]
    NonFinite { what: &'static str, value: f64 },

    #[error("the sample period must be finite and positive, got {0} s")]
    SamplePeriod(f64),

    #[error("substeps must be at least 1")]
    ZeroSubsteps,

    #[error("the schedule names site {site}, but the device has {sites} sites")]
    MissingSite { site: usize, sites: usize },

    /// A play or frame update whose time is negative or not a whole number of sample
    /// periods.
    #[error("time {time} s on site {site} is negative or off the sample grid")]
    OffGrid { site: usize, time: f64 },

    #[error("two plays on site {site} overlap at {time} s")]
    Overlap { site: usize, time: f64 },

    #[error("the play at {start} s on site {site} is invalid: {reason}")]
    InvalidPlay {
        site: usize,
        start: f64,
        reason: String,
    },

    /// The computational block is too close to singular for a nearest unitary: some
    /// computational state leaks almost entirely.
    #[error("the computational block has smallest singular value {0:e}; it leaked")]
    Leaked(f64),

    /// Relaxation times that are non-finite, non-positive, or violate `t2 <= 2 t1`.
    #[error("invalid relaxation on site {site}: t1 = {t1} s, t2 = {t2} s (need 0 < t2 <= 2 t1)")]
    InvalidRelaxation { site: usize, t1: f64, t2: f64 },

    /// Schedule step count (`samples * substeps * 2`) overflows or exceeds the allocation cap.
    #[error(
        "schedule requires too many integration half steps ({samples} samples x {substeps} substeps; limit {max_half_steps})"
    )]
    ScheduleTooLong {
        samples: usize,
        substeps: usize,
        max_half_steps: usize,
    },
}

/// Integrate `schedule` on `device` with `substeps` segments per sample period and
/// project the propagator or Lindblad channel onto the computational subspace.
///
/// Each site's frame at the end is its drive line's frame, so a net
/// [`Schedule::shift_phase`] shows up in the result as a Z rotation, the virtual Z
/// convention.
///
/// Integration runs in the frame of the earliest play's carrier, with a fourth-order
/// commutator-free Magnus step: two exponentials per segment, the drive sampled at the
/// segment's two Gauss-Legendre nodes. The error falls as the fourth power of the segment
/// length, and a drive on another carrier rotates within each segment: a DRAG pi pulse
/// 300 MHz off the integration frame lands within 1.1e-7 of its converged unitary at 16
/// substeps per ns, and within 1.8e-6 at 8. Raise `substeps` for schedules that mix
/// carriers far apart. When any site sets [`Device::relaxation`], each segment brackets
/// the coherent step with symmetric half steps of the Lindblad dissipators (Strang
/// splitting) to build the computational Choi matrix and Kraus channel.
pub fn compile(
    device: &Device,
    schedule: &Schedule,
    substeps: usize,
) -> Result<CompiledGate, PulseError> {
    let plan = integrate::Plan::new(device, schedule, substeps)?;
    if device.has_relaxation() {
        let evolution = plan.channel();
        CompiledGate::with_channel(device, schedule, substeps, evolution)
    } else if plan.dimension() <= integrate::SPARSE_DIM_THRESHOLD {
        let propagator = plan.propagator();
        CompiledGate::new(device, propagator)
    } else {
        let closed = plan.closed_subspace();
        CompiledGate::from_closed_subspace(device, schedule, substeps, closed)
    }
}

/// Populations of the device basis after each sample period, starting from `initial`.
///
/// Row `k` holds the populations at time `(k + 1) * sample_period`; there is one row per
/// sample up to the end of the last play or frame update.
///
/// # Panics
///
/// Panics if `initial.len()` is not [`Device::dimension`].
pub fn evolve(
    device: &Device,
    schedule: &Schedule,
    initial: &[Complex64],
    substeps: usize,
) -> Result<Vec<Vec<f64>>, PulseError> {
    let plan = integrate::Plan::new(device, schedule, substeps)?;
    assert_eq!(
        initial.len(),
        plan.dimension(),
        "initial state has {} amplitudes, the device has dimension {}",
        initial.len(),
        plan.dimension()
    );
    if device.has_relaxation() {
        Ok(plan.open_populations(initial))
    } else {
        Ok(plan.populations(initial))
    }
}
