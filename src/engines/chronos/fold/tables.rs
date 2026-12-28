//! Factor tables of the gates and the measured operator.

use num_complex::Complex64;

use super::{ONE, ZERO};
use crate::engines::chronos::schedule::Demand;

/// Two-variable factors by gate, filled once per set of angles.
///
/// Labels index 2x2 tables: a mixer for each layer and side, the measured operator read
/// from the ket and from the bra, then a cost gate for each weight class, layer and side.
#[derive(Debug, Clone, Default)]
pub(in crate::engines::chronos) struct GateTables {
    pub(super) values: Vec<[Complex64; 4]>,
}

pub(super) fn mixer_label(t: usize, side: usize) -> u32 {
    (2 * t + side) as u32
}

pub(super) fn observable_label(depth: usize, from_bra: bool) -> u32 {
    (2 * depth + usize::from(from_bra)) as u32
}

pub(super) fn cost_label(depth: usize, t: usize, side: usize, class: u32) -> u32 {
    ((class as usize + 1) * 2 * depth + 2 + 2 * t + side) as u32
}

impl GateTables {
    pub(in crate::engines::chronos) fn fill(
        &mut self,
        beta: &[f64],
        gamma: &[f64],
        weights: &[f64],
    ) {
        let c = Complex64::new;
        self.values.clear();
        for &b in beta {
            for sign in [-1.0, 1.0] {
                let (stay, flip) = (c(b.cos(), 0.0), c(0.0, sign * b.sin()));
                self.values.push([stay, flip, flip, stay]);
            }
        }
        // `exp(i b X) Z exp(-i b X) = cos(2b) Z + sin(2b) Y`, indexed bra then ket.
        let (sin, cos) = (2.0 * beta[beta.len() - 1]).sin_cos();
        let (up, down) = (c(0.0, -sin), c(0.0, sin));
        self.values.push([c(cos, 0.0), down, up, c(-cos, 0.0)]);
        self.values.push([c(cos, 0.0), up, down, c(-cos, 0.0)]);
        for &w in weights {
            for &g in gamma {
                for sign in [-1.0, 1.0] {
                    let phase = Complex64::cis(sign * g * w);
                    self.values.push([ONE, phase, phase, ONE]);
                }
            }
        }
    }

    /// `gradient` with the derivative of every table entry, which each thread keeps.
    pub(in crate::engines::chronos) fn with_entries(&self, gradient: Demand) -> Demand {
        let entries = size_of_val(&self.values[..]) as u128;
        Demand {
            largest: gradient.largest + entries,
            retained: gradient.retained + entries,
        }
    }

    /// Chain the derivatives with respect to every table entry to the angles, adding into
    /// `beta_grad` and `gamma_grad`. Of the cost gates only those of `classes` are read.
    pub(super) fn pull_back(
        &self,
        entries: &[[Complex64; 4]],
        classes: &[u32],
        weights: &[f64],
        beta_grad: &mut [f64],
        gamma_grad: &mut [f64],
    ) {
        let depth = beta_grad.len();
        let dot = |label: usize, d: [Complex64; 4]| -> f64 {
            entries[label].iter().zip(d).map(|(e, d)| (e * d).re).sum()
        };
        for (t, grad) in beta_grad.iter_mut().enumerate() {
            for side in 0..2 {
                let label = mixer_label(t, side) as usize;
                let [stay, flip, ..] = self.values[label];
                // d cos = -sin and d(-i sin) = -i cos, with the conjugate on the bra.
                let sign = if side == 0 { -1.0 } else { 1.0 };
                let d_stay = Complex64::new(-sign * flip.im, 0.0);
                let d_flip = Complex64::new(0.0, sign * stay.re);
                *grad += dot(label, [d_stay, d_flip, d_flip, d_stay]);
            }
        }
        for from_bra in [false, true] {
            let label = observable_label(depth, from_bra) as usize;
            let [diag, off, ..] = self.values[label];
            let sign = if from_bra { -1.0 } else { 1.0 };
            let (cos, sin) = (diag.re, sign * off.im);
            let (d_diag, d_off) = (-2.0 * sin, sign * 2.0 * cos);
            let c = Complex64::new;
            beta_grad[depth - 1] += dot(
                label,
                [
                    c(d_diag, 0.0),
                    c(0.0, d_off),
                    c(0.0, -d_off),
                    c(-d_diag, 0.0),
                ],
            );
        }
        for &class in classes {
            let w = weights[class as usize];
            for (t, grad) in gamma_grad.iter_mut().enumerate() {
                for side in 0..2 {
                    let label = cost_label(depth, t, side, class) as usize;
                    let sign = if side == 0 { -1.0 } else { 1.0 };
                    let d = self.values[label][1] * Complex64::new(0.0, sign * w);
                    *grad += dot(label, [ZERO, d, d, ZERO]);
                }
            }
        }
    }
}
