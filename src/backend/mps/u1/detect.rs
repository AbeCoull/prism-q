//! Data structures for single-component `U(1)` symmetry plans.

use num_complex::Complex64;

/// `U(1)`-conserving two-qubit gate acting on adjacent sites `(left_site, left_site + 1)`:
/// block-diagonal in `{|00>}`, `{|01>, |10>}`, and `{|11>}`.
#[derive(Clone, Copy, Debug)]
pub(super) struct U1Gate2q {
    pub(super) g00: Complex64,
    pub(super) g11: Complex64,
    pub(super) g_mid: [[Complex64; 2]; 2],
    pub(super) is_diagonal: bool,
}

/// One layer of pairwise disjoint adjacent two-qubit `U(1)` gates.
#[derive(Debug)]
pub(super) struct U1Layer {
    pub(super) gates: Vec<(usize, U1Gate2q)>,
}

/// Planned `U(1)` conserving prefix ready for block-sparse parallel TEBD.
#[derive(Debug)]
pub(super) struct U1Plan {
    pub(super) consumed: usize,
    pub(super) init_bits: Vec<u8>,
    pub(super) global_phase: Complex64,
    pub(super) final_logical_to_site: Vec<usize>,
    pub(super) final_site_to_logical: Vec<usize>,
    pub(super) layers: Vec<U1Layer>,
    pub(super) post_diag: Vec<(usize, [Complex64; 2])>,
}

/// Qubit placement a plan starts from; the two maps are inverses.
#[derive(Clone, Copy)]
pub(super) struct SiteMap<'a> {
    pub(super) logical_to_site: &'a [usize],
    pub(super) site_to_logical: &'a [usize],
}

impl SiteMap<'_> {
    pub(super) fn len(&self) -> usize {
        self.logical_to_site.len()
    }
}
