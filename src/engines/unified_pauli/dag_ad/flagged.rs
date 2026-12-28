//! Compiles one observable in flag coordinates, where strings the remaining rotations
//! cannot tell apart share a key.

use super::super::quotient::{Angle, FlagStep, Flagged, flips};
use super::*;
use crate::error::ResourceKind;
use std::sync::atomic::{AtomicU64, Ordering};

/// Edges written by several compiles, whether or not their arenas are kept.
///
/// A finished compile writes the same edges however it was scheduled, so whether all of
/// them fit does not depend on the threads either.
pub(in crate::engines::unified_pauli) struct SharedEdges {
    spent: AtomicU64,
    max: u64,
    /// Strings a run may hold before half its steps are done. The rest would grow one that
    /// passes it further.
    early_terms: usize,
}

impl SharedEdges {
    pub(in crate::engines::unified_pauli) fn new(max: u64, early_terms: usize) -> Self {
        Self {
            spent: AtomicU64::new(0),
            max,
            early_terms,
        }
    }

    /// Stop the runs still going, once one refusal has settled the outcome.
    pub(in crate::engines::unified_pauli) fn close(&self) {
        self.spent.store(u64::MAX / 2, Ordering::Relaxed);
    }

    fn charge(
        &self,
        edges: usize,
        terms: usize,
        early: bool,
    ) -> Option<(ResourceKind, usize, usize)> {
        if early && terms > self.early_terms {
            return Some((ResourceKind::Terms, terms, self.early_terms));
        }
        let edges = edges as u64;
        let spent = self.spent.fetch_add(edges, Ordering::Relaxed) + edges;
        (spent > self.max).then_some((ResourceKind::Edges, spent as usize, self.max as usize))
    }
}

/// Sizes a compile stops at.
#[derive(Clone, Copy)]
pub(in crate::engines::unified_pauli) struct ArenaLimits<'a> {
    pub(in crate::engines::unified_pauli) max_terms: usize,
    pub(in crate::engines::unified_pauli) max_nodes: usize,
    pub(in crate::engines::unified_pauli) max_edges: usize,
    /// Heap bytes of the unfinished arena and the strings held.
    pub(in crate::engines::unified_pauli) max_bytes: usize,
    pub(in crate::engines::unified_pauli) shared: Option<&'a SharedEdges>,
}

impl ArenaLimits<'_> {
    fn check<K>(
        &self,
        terms: &[ActiveTerm<K>],
        builder: &ArenaBuilder,
    ) -> Option<(ResourceKind, usize, usize)> {
        let nodes = builder.next_slot as usize;
        let edges = builder.num_edges();
        let bytes = (edges - builder.static_edges.len()) * size_of::<RotEdge>()
            + size_of_val(builder.static_edges.as_slice())
            + size_of_val(builder.steps.as_slice())
            + size_of_val(terms);
        let terms = terms.len();
        if terms > self.max_terms {
            Some((ResourceKind::Terms, terms, self.max_terms))
        } else if nodes > self.max_nodes {
            Some((ResourceKind::Nodes, nodes, self.max_nodes))
        } else if edges > self.max_edges {
            Some((ResourceKind::Edges, edges, self.max_edges))
        } else if bytes > self.max_bytes {
            Some((ResourceKind::HostBytes, bytes, self.max_bytes))
        } else {
            None
        }
    }
}

/// A finished arena and its size before dead nodes were removed.
pub(in crate::engines::unified_pauli) struct Built {
    pub(in crate::engines::unified_pauli) dag: PauliDagAd,
    pub(in crate::engines::unified_pauli) nodes: usize,
    pub(in crate::engines::unified_pauli) edges: usize,
}

/// Outcome of [`compile_flagged`]: the arena, or the limit it ran into with the size it had
/// reached and the cap.
pub(in crate::engines::unified_pauli) type FlaggedArena =
    std::result::Result<Built, (ResourceKind, usize, usize)>;

/// Compile `weight` times the observable of `problem`.
///
/// `drop_odd` also removes strings an antiunitary symmetry of the remaining rotations
/// forces to zero. Rotations map odd strings to odd ones, so one sweep where the symmetry
/// starts to hold removes them all.
pub(in crate::engines::unified_pauli) fn compile_flagged(
    problem: &Flagged,
    weight: f64,
    num_params: usize,
    limits: &ArenaLimits<'_>,
    drop_odd: bool,
) -> Result<FlaggedArena> {
    with_spd_key!(problem.rank, K => compile::<K>(problem, weight, num_params, limits, drop_odd))
}

fn compile<K: SpdKey>(
    problem: &Flagged,
    weight: f64,
    num_params: usize,
    limits: &ArenaLimits<'_>,
    drop_odd: bool,
) -> Result<FlaggedArena> {
    let weight = if problem.negate { -weight } else { weight };
    let mut deps = Deps::new();
    deps.push((CONST_SLOT, weight));
    let mut terms = vec![ActiveTerm {
        pauli: K::from_words(&problem.x, &problem.z),
        val: weight,
        dmag: 0.0,
        deps,
    }];
    let mut builder = ArenaBuilder::new();
    let mut scratch = CompileScratch::<K>::new(problem.x.len());
    let mut peak_terms = 1;
    let mut charged = 0;
    let odd_from = problem.real_after.filter(|_| drop_odd);

    for (t, step) in problem.steps.iter().enumerate() {
        if odd_from == Some(t) {
            terms.retain(|term| !problem.is_odd(term.pauli.x(), term.pauli.z()));
        }
        if terms.is_empty() {
            break;
        }
        match (step.closes, &step.angle) {
            (Some(bit), _) => close(&mut terms, &mut builder, &mut scratch, step, bit)?,
            (None, Angle::Constant(theta)) => {
                apply_static_rotation(
                    false,
                    &mut terms,
                    &mut scratch,
                    &step.x,
                    &step.z,
                    step.phase,
                    *theta,
                );
                builder.maybe_flush_fanin(&mut terms)?;
            }
            (None, Angle::Trainable { links, template }) => {
                apply_trainable_rotation(
                    false,
                    &mut terms,
                    &mut builder,
                    &mut scratch,
                    &step.x,
                    &step.z,
                    step.phase,
                    links,
                    *template,
                )?;
            }
        }
        peak_terms = peak_terms.max(terms.len());
        let written = builder.num_edges() - std::mem::replace(&mut charged, builder.num_edges());
        let early = 2 * (t + 1) < problem.steps.len();
        let over = limits
            .shared
            .and_then(|shared| shared.charge(written, terms.len(), early));
        if let Some(over) = over.or_else(|| limits.check(&terms, &builder)) {
            return Ok(Err(over));
        }
    }

    // Every coordinate is closed by now, so what is left is a multiple of the identity.
    let mut const_offset = 0.0;
    let mut raw_readout = Vec::new();
    for &(slot, w) in terms.iter().flat_map(|term| &term.deps) {
        if slot == CONST_SLOT {
            const_offset += w;
        } else {
            raw_readout.push((slot, w));
        }
    }
    Ok(Ok(Built {
        nodes: builder.next_slot as usize,
        edges: builder.num_edges(),
        dag: compact_arena(
            num_params,
            const_offset,
            raw_readout,
            builder,
            peak_terms,
            0.0,
            0.0,
            true,
        ),
    }))
}

/// Apply the last rotation that flips coordinate `bit`.
///
/// Its generator flips that coordinate alone, so of the two strings a rotation makes from
/// one, exactly one leaves the coordinate unflipped, and a commuting string that flips it
/// is lost. The step therefore never adds a string. Strings that differed only in their
/// sign on `bit` then merge.
fn close<K: SpdKey>(
    terms: &mut Vec<ActiveTerm<K>>,
    builder: &mut ArenaBuilder,
    scratch: &mut CompileScratch<K>,
    step: &FlagStep,
    bit: usize,
) -> Result<()> {
    scratch.in_support.clear();
    let mut i = 0;
    while i < terms.len() {
        let pauli = &terms[i].pauli;
        if anticommutes_with(pauli, &step.x, &step.z) {
            scratch.in_support.push(i);
        } else if flips(pauli.x(), bit) {
            terms.swap_remove(i);
            continue;
        }
        i += 1;
    }

    let trainable = match &step.angle {
        Angle::Constant(theta) => Err(snapped_sin_cos(*theta)),
        Angle::Trainable { links, template } => {
            builder.flush_term_deps(terms, &scratch.in_support)?;
            Ok((builder.rotation_marks()?, links, *template))
        }
    };

    scratch.index.clear();
    let mut out: Vec<ActiveTerm<K>> = Vec::with_capacity(terms.len());
    let mut support = scratch.in_support.iter().copied().peekable();
    let mut passed = Vec::new();
    for (i, mut term) in terms.drain(..).enumerate() {
        if support.next_if_eq(&i).is_none() {
            clear_z(&mut term.pauli, bit);
            passed.push(term);
            continue;
        }
        let flipped = flips(term.pauli.x(), bit);
        let mut sign = 1.0;
        if flipped {
            sign = hermitian_rot_sign(&term.pauli, &step.x, &step.z, step.phase);
            xor_key(&mut term.pauli, &step.x, &step.z);
        }
        clear_z(&mut term.pauli, bit);
        match trainable {
            Err((sin, cos)) => {
                scale_deps(&mut term.deps, if flipped { sign * sin } else { cos });
                merge(&mut scratch.index, &mut out, term);
            }
            Ok(_) => {
                let src = term.deps[0].0;
                let dst = match scratch.index.get(&term.pauli) {
                    Some(&at) => out[at].deps[0].0,
                    None => {
                        let dst = builder.alloc_slot()?;
                        term.deps[0].0 = dst;
                        merge(&mut scratch.index, &mut out, term);
                        dst
                    }
                };
                let edges = match (flipped, sign > 0.0) {
                    (false, _) => &mut builder.cos_edges,
                    (true, true) => &mut builder.sin_pos_edges,
                    (true, false) => &mut builder.sin_neg_edges,
                };
                edges.push(RotEdge { dst, src });
            }
        }
    }
    if let Ok((start, links, template)) = trainable
        && !scratch.in_support.is_empty()
    {
        builder.push_rotation(start, links, template)?;
    }
    for term in passed {
        merge(&mut scratch.index, &mut out, term);
    }
    out.retain(|term| !term.deps.is_empty());
    *terms = out;
    builder.maybe_flush_fanin(terms)
}

fn clear_z<K: SpdKey>(pauli: &mut K, bit: usize) {
    pauli.words_mut().1[bit / 64] &= !(1 << (bit % 64));
}

fn merge<K: SpdKey>(
    index: &mut FxHashMap<K, usize>,
    out: &mut Vec<ActiveTerm<K>>,
    term: ActiveTerm<K>,
) {
    match index.get(&term.pauli) {
        Some(&at) => add_scaled_deps(&mut out[at].deps, &term.deps, 1.0),
        None => {
            index.insert(term.pauli.clone(), out.len());
            out.push(term);
        }
    }
}
