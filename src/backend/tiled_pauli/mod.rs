//! High-bit-tiled Walsh-Hadamard operator and Pauli expectation evaluation.
//!
//! Splits each basis index `i = i_hi | i_lo` at `TILE_BITS = 8` (`256` amplitudes,
//! 4 KiB per complex tile) and partitions Pauli terms by `(x_hi, x_lo, z_lo)`.
//! Each tile loads `phi[i_hi ^ x_hi .. +256]` once into L1, evaluates `z_hi`
//! parity once per tile instead of once per amplitude, and expands `z_lo` weights
//! across the tile with a direct loop or pruned/full Walsh-Hadamard transform.

use num_complex::Complex64;

pub(crate) const TILE_BITS: usize = 8;
pub(crate) const TILE_LEN: usize = 1 << TILE_BITS;
const TILE_MASK: usize = TILE_LEN - 1;

/// Minimum total Pauli terms before building a tiled operator plan.
pub(crate) const MIN_TILED_TERMS: usize = 16;

#[inline(always)]
fn parity_sign(mask: usize) -> f64 {
    if (mask.count_ones() & 1) == 1 {
        -1.0
    } else {
        1.0
    }
}

#[inline(always)]
fn fwht_f64_256(buf: &mut [f64; TILE_LEN]) {
    let mut step = 1usize;
    while step < TILE_LEN {
        let stride = step << 1;
        let mut base = 0usize;
        while base < TILE_LEN {
            for k in 0..step {
                let i = base + k;
                let j = i + step;
                let a = buf[i];
                let b = buf[j];
                buf[i] = a + b;
                buf[j] = a - b;
            }
            base += stride;
        }
        step = stride;
    }
}

#[inline(always)]
fn fwht_c64_256(buf: &mut [Complex64; TILE_LEN]) {
    let mut step = 1usize;
    while step < TILE_LEN {
        let stride = step << 1;
        let mut base = 0usize;
        while base < TILE_LEN {
            for k in 0..step {
                let i = base + k;
                let j = i + step;
                let a = buf[i];
                let b = buf[j];
                buf[i] = Complex64::new(a.re + b.re, a.im + b.im);
                buf[j] = Complex64::new(a.re - b.re, a.im - b.im);
            }
            base += stride;
        }
        step = stride;
    }
}

#[inline(always)]
fn fwht_f64_pruned(buf: &mut [f64; TILE_LEN], active_mask: u8) {
    let mut bits = active_mask;
    while bits != 0 {
        let bit = bits.trailing_zeros() as u8;
        let step_bit = 1u8 << bit;
        let step = step_bit as usize;
        let rest = active_mask ^ step_bit;
        let mut sub = rest;
        loop {
            let i = sub as usize;
            let j = i | step;
            let a = buf[i];
            let b = buf[j];
            buf[i] = a + b;
            buf[j] = a - b;
            if sub == 0 {
                break;
            }
            sub = (sub - 1) & rest;
        }
        bits ^= step_bit;
    }
}

#[inline(always)]
fn fwht_c64_pruned(buf: &mut [Complex64; TILE_LEN], active_mask: u8) {
    let mut bits = active_mask;
    while bits != 0 {
        let bit = bits.trailing_zeros() as u8;
        let step_bit = 1u8 << bit;
        let step = step_bit as usize;
        let rest = active_mask ^ step_bit;
        let mut sub = rest;
        loop {
            let i = sub as usize;
            let j = i | step;
            let a = buf[i];
            let b = buf[j];
            buf[i] = Complex64::new(a.re + b.re, a.im + b.im);
            buf[j] = Complex64::new(a.re - b.re, a.im - b.im);
            if sub == 0 {
                break;
            }
            sub = (sub - 1) & rest;
        }
        bits ^= step_bit;
    }
}

#[inline(always)]
fn clear_f64_pruned(buf: &mut [f64; TILE_LEN], active_mask: u8) {
    let mut sub = active_mask;
    loop {
        buf[sub as usize] = 0.0;
        if sub == 0 {
            break;
        }
        sub = (sub - 1) & active_mask;
    }
}

#[inline(always)]
fn clear_c64_pruned(buf: &mut [Complex64; TILE_LEN], active_mask: u8) {
    let mut sub = active_mask;
    loop {
        buf[sub as usize] = Complex64::new(0.0, 0.0);
        if sub == 0 {
            break;
        }
        sub = (sub - 1) & active_mask;
    }
}

#[derive(Clone, Copy)]
enum WeightStrategy {
    Single { z_lo: u8 },
    Direct,
    PrunedWht { active_mask: u8 },
    FullWht,
}

#[derive(Clone, Copy)]
enum FactorKind {
    Real,
    Imag,
    Complex,
}

#[derive(Clone, Copy)]
struct ZLoGroup {
    z_lo: u8,
    term_start: u32,
    term_end: u32,
}

#[derive(Clone, Copy)]
struct XLoSubgroup {
    x_lo: usize,
    zlo_start: u32,
    zlo_end: u32,
    strategy: WeightStrategy,
    kind: FactorKind,
}

#[derive(Clone, Copy)]
struct HiBucket {
    x_hi: usize,
    sub_start: u32,
    sub_end: u32,
}

#[derive(Clone, Copy)]
struct HiTermC64 {
    z_hi: usize,
    factor: Complex64,
}

#[derive(Clone, Copy)]
struct HiTermF64 {
    z_hi: usize,
    factor: f64,
}

#[derive(Clone, Copy)]
struct ExpectTerm {
    orig_idx: u32,
    z_hi: usize,
    z_lo: u8,
}

#[derive(Clone, Copy)]
struct ExpectXLo {
    x_lo: usize,
    term_start: u32,
    term_end: u32,
    use_wht: bool,
}

struct ExpectHiBucket {
    x_hi: usize,
    sub_start: u32,
    sub_end: u32,
}

fn choose_strategy(zlos: &[ZLoGroup]) -> WeightStrategy {
    if zlos.len() == 1 {
        return WeightStrategy::Single { z_lo: zlos[0].z_lo };
    }
    if zlos.len() <= 4 {
        return WeightStrategy::Direct;
    }
    let mut active_mask = 0u8;
    for g in zlos {
        active_mask |= g.z_lo;
    }
    if active_mask.count_ones() <= 6 {
        WeightStrategy::PrunedWht { active_mask }
    } else {
        WeightStrategy::FullWht
    }
}

mod complex;
mod real;
#[cfg(test)]
mod tests;

pub(crate) use complex::{
    TiledComplexPlan, build_lambda_and_value_tiled, expectation_sums_tiled,
    operator_moment_partials_tiled,
};
pub(crate) use real::{
    TiledRealPlan, build_real_lambda_and_value_tiled, expectation_sums_real_tiled,
    operator_moment_partials_real_tiled,
};
