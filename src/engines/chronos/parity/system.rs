//! Backward propagation of `Z_u Z_v` as affine forms of its sine branches.

use crate::circuit::SmallVec;
use crate::engines::unified_pauli::quotient::gf2::{Echelon, lowest_bit, set_bits};

/// Angle a factor reads: a mixer of one layer, or an edge weight in one layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Angle {
    Mixer { layer: u32 },
    Cost { layer: u32, weight: u32 },
}

/// One rotation on affine forms of the free bits: `activation` says whether the string
/// anticommutes with it, `branch` whether the sine is taken.
///
/// The value is `cos` or `i sin` when active. When inactive it is one without a branch and
/// zero with one.
#[derive(Clone, Debug)]
pub(super) struct Factor {
    pub(super) angle: Angle,
    pub(super) activation: Affine,
    pub(super) branch: Affine,
}

#[derive(Clone, Debug)]
pub(super) struct Affine {
    pub(super) form: Vec<u64>,
    pub(super) constant: bool,
}

/// Variables the factors read, for an elimination order. `extra` holds the scopes of the
/// constraints, which join variables but carry no factor.
pub(super) struct Scopes {
    pub(super) vars: usize,
    pub(super) factors: Vec<Vec<u32>>,
    pub(super) extra: Vec<Vec<u32>>,
}

/// Sum over `free` bits of a product of [`Factor`]s.
pub(super) struct System {
    pub(super) decisions: usize,
    pub(super) constraint_rank: usize,
    pub(super) free: usize,
    pub(super) factors: Vec<Factor>,
    /// The factors on the cumulative branch parities they were built from. These are
    /// sparser than the free bits, with the constraints left in as `extra` scopes.
    pub(super) native: Scopes,
}

/// XOR of decision variables and a constant.
#[derive(Clone, Default)]
struct Sparse {
    vars: SmallVec<[u32; 6]>,
    constant: bool,
}

impl Sparse {
    fn of(vars: impl IntoIterator<Item = Option<u32>>, constant: bool) -> Self {
        Self {
            vars: vars.into_iter().flatten().collect(),
            constant,
        }
    }

    fn is_zero(&self) -> bool {
        self.vars.is_empty() && !self.constant
    }

    /// Add to a row whose last column is the constant.
    fn add_to(&self, row: &mut [u64], constant_col: usize) {
        for &v in &self.vars {
            row[v as usize / 64] ^= 1 << (v % 64);
        }
        if self.constant {
            row[constant_col / 64] ^= 1 << (constant_col % 64);
        }
    }
}

struct Rotation {
    angle: Angle,
    activation: Sparse,
    branch: Sparse,
}

/// Rotations that can branch, and the forms the initial state forces to zero.
///
/// The variable of a decision is the parity of the branches taken so far on its vertex or
/// its edge. The X mask of a vertex is then one variable, its Z mask is one variable for
/// each incident edge, and a branch is the sum of two consecutive variables.
fn propagate(
    num_vertices: usize,
    edges: &[(u32, u32, u32)],
    roots: (u32, u32),
    dist: &[u32],
    depth: usize,
) -> (Vec<Rotation>, Vec<Sparse>) {
    let mut incident: Vec<Vec<usize>> = vec![Vec::new(); num_vertices];
    for (e, &(u, v, _)) in edges.iter().enumerate() {
        if u != v {
            incident[u as usize].push(e);
            incident[v as usize].push(e);
        }
    }
    let mut flipped = vec![None; num_vertices];
    let mut phased = vec![None; edges.len()];
    let mut measured = vec![false; num_vertices];
    measured[roots.0 as usize] ^= true;
    measured[roots.1 as usize] ^= true;

    let z_mask = |v: usize, phased: &[Option<u32>]| {
        Sparse::of(incident[v].iter().map(|&e| phased[e]), measured[v])
    };
    let mut rotations: Vec<Rotation> = Vec::new();
    let mut branch = |angle, activation: Sparse, parity: &mut Option<u32>| {
        if activation.is_zero() {
            return;
        }
        let next = Some(rotations.len() as u32);
        rotations.push(Rotation {
            angle,
            activation,
            branch: Sparse::of([*parity, next], false),
        });
        *parity = next;
    };
    for step in 0..depth {
        let layer = (depth - 1 - step) as u32;
        for v in (0..num_vertices).filter(|&v| dist[v] as usize <= step) {
            branch(Angle::Mixer { layer }, z_mask(v, &phased), &mut flipped[v]);
        }
        for (e, &(u, v, weight)) in edges.iter().enumerate() {
            let ends = [flipped[u as usize], flipped[v as usize]];
            if u != v {
                branch(
                    Angle::Cost { layer, weight },
                    Sparse::of(ends, false),
                    &mut phased[e],
                );
            }
        }
    }
    let ends = (0..num_vertices).map(|v| z_mask(v, &phased)).collect();
    (rotations, ends)
}

impl System {
    /// `None` when the initial state rules out every history.
    pub(super) fn build(
        num_vertices: usize,
        edges: &[(u32, u32, u32)],
        roots: (u32, u32),
        dist: &[u32],
        depth: usize,
    ) -> Option<Self> {
        let (rotations, mut constraints) = propagate(num_vertices, edges, roots, dist, depth);
        constraints.retain(|c| !c.is_zero());
        let decisions = rotations.len();
        let pack = |form: &Sparse, basis: &mut Echelon| {
            let mut row = vec![0u64; (decisions + 1).div_ceil(64)];
            form.add_to(&mut row, decisions);
            basis.reduce(&mut row);
            row
        };

        // The constant is the last column, so it is a pivot only of a contradiction.
        let mut basis = Echelon::new(decisions + 1);
        let mut row = vec![0u64; (decisions + 1).div_ceil(64)];
        for c in &constraints {
            row.fill(0);
            c.add_to(&mut row, decisions);
            basis.insert(&row);
        }
        // An activation that is always zero, or always the complement of its branch, leaves
        // no history that takes the branch.
        let mut forced = vec![false; decisions];
        loop {
            let mut grew = false;
            for (r, forced) in rotations.iter().zip(&mut forced) {
                if *forced {
                    continue;
                }
                let activation = pack(&r.activation, &mut basis);
                let branch = pack(&r.branch, &mut basis);
                let differs = activation.iter().zip(&branch).map(|(a, b)| a ^ b);
                let opposite = lowest_bit(&differs.collect::<Vec<_>>()) == Some(decisions);
                if lowest_bit(&activation).is_none() || opposite {
                    *forced = true;
                    if basis.insert(&branch) {
                        grew = true;
                        constraints.push(r.branch.clone());
                    }
                }
            }
            if !grew {
                break;
            }
        }
        if basis.pivot_row(decisions).is_some() {
            return None;
        }

        let mut column = vec![u32::MAX; decisions];
        let mut free = 0;
        for (v, column) in column.iter_mut().enumerate() {
            if basis.pivot_row(v).is_none() {
                *column = free;
                free += 1;
            }
        }
        let free = free as usize;
        let mut affine = |form: &Sparse| {
            let row = pack(form, &mut basis);
            let mut packed = vec![0u64; free.div_ceil(64).max(1)];
            for v in set_bits(&row).filter(|&v| v < decisions) {
                let c = column[v] as usize;
                packed[c / 64] |= 1 << (c % 64);
            }
            Affine {
                form: packed,
                constant: row[decisions / 64] >> (decisions % 64) & 1 == 1,
            }
        };
        let varies: Vec<bool> = (0..decisions as u32)
            .map(|v| {
                let value = affine(&Sparse::of([Some(v)], false));
                lowest_bit(&value.form).is_some()
            })
            .collect();
        let scope = |forms: &[&Sparse]| {
            let mut vars: Vec<u32> = forms
                .iter()
                .flat_map(|f| f.vars.iter().copied())
                .filter(|&v| varies[v as usize])
                .collect();
            vars.sort_unstable();
            vars.dedup();
            vars
        };

        let mut factors = Vec::new();
        let mut native = Scopes {
            vars: decisions,
            factors: Vec::new(),
            extra: constraints.iter().map(|c| scope(&[c])).collect(),
        };
        for r in &rotations {
            let factor = Factor {
                angle: r.angle,
                activation: affine(&r.activation),
                branch: affine(&r.branch),
            };
            let inactive =
                lowest_bit(&factor.activation.form).is_none() && !factor.activation.constant;
            if !inactive {
                native.factors.push(scope(&[&r.activation, &r.branch]));
                factors.push(factor);
            }
        }
        Some(Self {
            decisions,
            constraint_rank: basis.rank(),
            free,
            factors,
            native,
        })
    }

    /// Scopes of the factors on the free bits.
    pub(super) fn free_scopes(&self) -> Scopes {
        let factors = self
            .factors
            .iter()
            .map(|f| {
                let both: Vec<u64> = f
                    .activation
                    .form
                    .iter()
                    .zip(&f.branch.form)
                    .map(|(a, b)| a | b)
                    .collect();
                set_bits(&both).map(|v| v as u32).collect()
            })
            .collect();
        Scopes {
            vars: self.free,
            factors,
            extra: Vec::new(),
        }
    }
}
