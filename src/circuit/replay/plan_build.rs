//! Fusion plan construction and site recording.

use std::collections::{HashMap, HashSet};
use std::ops::Range;

use super::super::{Circuit, Instruction};
use crate::gates::{DiagEntry, Gate, is_diagonal_2x2, is_diagonal_4x4};

use super::*;

pub(super) fn step_slice<'a>(pool: &'a [Step], r: &Range<u32>) -> &'a [Step] {
    &pool[r.start as usize..r.end as usize]
}

pub(super) fn build_plan(
    fused: &Circuit,
    mut steps: Vec<Step>,
    mut sites: Vec<Site>,
    old_guard_steps: Vec<Step>,
    old_guards: Vec<Guard>,
) -> FusionPlan {
    let mut fuses1q_covered: HashSet<(&[Step], bool)> = HashSet::new();
    let mut diag1q_covered: HashSet<(&[Step], bool)> = HashSet::new();
    let mut diag4q_covered: HashSet<(&[Step], bool)> = HashSet::new();
    let mut phase2q_covered: HashSet<&[Step]> = HashSet::new();

    for site in &sites {
        let inst = &fused.instructions[site.instruction as usize];
        match &site.recipe {
            Recipe::Mat2(sr, diag) => {
                let s = step_slice(&steps, &sr.range);
                if matches!(
                    inst,
                    Instruction::Gate {
                        gate: Gate::Fused(_) | Gate::MultiFused(_),
                        ..
                    }
                ) {
                    fuses1q_covered.insert((s, *diag));
                }
                diag1q_covered.insert((s, *diag));
            }
            Recipe::Mat4(sr, diag) => {
                diag4q_covered.insert((step_slice(&steps, &sr.range), *diag));
            }
            Recipe::Phase(sr) => {
                let s = step_slice(&steps, &sr.range);
                diag4q_covered.insert((s, true));
                phase2q_covered.insert(s);
            }
            Recipe::Parity(sr) => {
                diag4q_covered.insert((step_slice(&steps, &sr.range), true));
            }
            Recipe::Angle(_) => {}
        }
    }

    let mut keep_guard = vec![false; old_guards.len()];
    let mut seen_fuses1q: HashSet<(&[Step], bool)> = HashSet::new();
    let mut seen_diag1q: HashSet<(&[Step], bool)> = HashSet::new();
    let mut seen_diag4q: HashSet<(&[Step], bool)> = HashSet::new();
    let mut seen_phase2q: HashSet<&[Step]> = HashSet::new();

    for (idx, guard) in old_guards.iter().enumerate() {
        match guard {
            Guard::Fuses1q(sr, diag) => {
                let s = step_slice(&old_guard_steps, &sr.range);
                if !fuses1q_covered.contains(&(s, *diag)) && seen_fuses1q.insert((s, *diag)) {
                    keep_guard[idx] = true;
                }
            }
            Guard::Diag4q(sr, diag) => {
                let s = step_slice(&old_guard_steps, &sr.range);
                if !diag4q_covered.contains(&(s, *diag)) && seen_diag4q.insert((s, *diag)) {
                    keep_guard[idx] = true;
                }
            }
            Guard::Phase2q(sr) => {
                let s = step_slice(&old_guard_steps, &sr.range);
                if !phase2q_covered.contains(s) && seen_phase2q.insert(s) {
                    keep_guard[idx] = true;
                }
            }
            Guard::Diag1q(..) => {}
        }
    }
    for (idx, guard) in old_guards.iter().enumerate() {
        if let Guard::Diag1q(sr, diag) = guard {
            let s = step_slice(&old_guard_steps, &sr.range);
            if !diag1q_covered.contains(&(s, *diag))
                && !seen_fuses1q.contains(&(s, *diag))
                && seen_diag1q.insert((s, *diag))
            {
                keep_guard[idx] = true;
            }
        }
    }

    let mut guard_steps = Vec::new();
    let mut guards = Vec::with_capacity(old_guards.len());
    for (idx, guard) in old_guards.into_iter().enumerate() {
        if !keep_guard[idx] {
            continue;
        }
        let push_range = |pool: &mut Vec<Step>, sr: StepRange| -> StepRange {
            let start = pool.len() as u32;
            pool.extend_from_slice(step_slice(&old_guard_steps, &sr.range));
            StepRange::new(start..pool.len() as u32)
        };
        guards.push(match guard {
            Guard::Fuses1q(sr, d) => Guard::Fuses1q(push_range(&mut guard_steps, sr), d),
            Guard::Diag1q(sr, d) => Guard::Diag1q(push_range(&mut guard_steps, sr), d),
            Guard::Diag4q(sr, d) => Guard::Diag4q(push_range(&mut guard_steps, sr), d),
            Guard::Phase2q(sr) => Guard::Phase2q(push_range(&mut guard_steps, sr)),
        });
    }

    let mut counts_2x2: HashMap<&[Step], usize> = HashMap::new();
    let mut counts_4x4: HashMap<&[Step], usize> = HashMap::new();
    for guard in &guards {
        match guard {
            Guard::Fuses1q(sr, _) | Guard::Diag1q(sr, _) => {
                let s = step_slice(&guard_steps, &sr.range);
                *counts_2x2.entry(s).or_insert(0) += 1;
                count_project_4x4(s, &mut counts_4x4);
            }
            Guard::Diag4q(sr, _) | Guard::Phase2q(sr) => {
                let s = step_slice(&guard_steps, &sr.range);
                *counts_4x4.entry(s).or_insert(0) += 1;
                count_project_4x4(s, &mut counts_4x4);
            }
        }
    }
    for site in &sites {
        match &site.recipe {
            Recipe::Mat2(sr, _) => {
                let s = step_slice(&steps, &sr.range);
                *counts_2x2.entry(s).or_insert(0) += 1;
                count_project_4x4(s, &mut counts_4x4);
            }
            Recipe::Mat4(sr, _) | Recipe::Phase(sr) | Recipe::Parity(sr) => {
                let s = step_slice(&steps, &sr.range);
                *counts_4x4.entry(s).or_insert(0) += 1;
                count_project_4x4(s, &mut counts_4x4);
            }
            Recipe::Angle(_) => {}
        }
    }

    let slots_2x2 = assign_slots(counts_2x2);
    let slots_4x4 = assign_slots(counts_4x4);
    let shared_2x2_count = slots_2x2.len() as u32;
    let shared_4x4_count = slots_4x4.len() as u32;

    if shared_2x2_count > 0 || shared_4x4_count > 0 {
        for guard in &mut guards {
            match guard {
                Guard::Fuses1q(sr, _) | Guard::Diag1q(sr, _) => {
                    sr.slot = slots_2x2.get(step_slice(&guard_steps, &sr.range)).copied();
                }
                Guard::Diag4q(sr, _) | Guard::Phase2q(sr) => {
                    sr.slot = slots_4x4.get(step_slice(&guard_steps, &sr.range)).copied();
                }
            }
        }
        for site in &mut sites {
            match &mut site.recipe {
                Recipe::Mat2(sr, _) => {
                    sr.slot = slots_2x2.get(step_slice(&steps, &sr.range)).copied();
                }
                Recipe::Mat4(sr, _) | Recipe::Phase(sr) | Recipe::Parity(sr) => {
                    sr.slot = slots_4x4.get(step_slice(&steps, &sr.range)).copied();
                }
                Recipe::Angle(_) => {}
            }
        }
        assign_project_slots(&mut guard_steps, &slots_4x4);
        assign_project_slots(&mut steps, &slots_4x4);
    }

    FusionPlan {
        steps,
        sites,
        guard_steps,
        guards,
        shared_2x2_count,
        shared_4x4_count,
    }
}

pub(super) fn assign_slots(counts: HashMap<&[Step], usize>) -> HashMap<Vec<Step>, u32> {
    let mut slots = HashMap::new();
    for (slice, count) in counts {
        if count >= 2 {
            let next = slots.len() as u32;
            slots.insert(slice.to_vec(), next);
        }
    }
    slots
}

pub(super) fn count_project_4x4<'a>(pool: &'a [Step], counts_4x4: &mut HashMap<&'a [Step], usize>) {
    for step in pool {
        if let Step::Project { steps, .. } = step {
            *counts_4x4.entry(steps.as_ref()).or_insert(0) += 1;
            count_project_4x4(steps, counts_4x4);
        }
    }
}

pub(super) fn assign_project_slots(pool: &mut [Step], slots_4x4: &HashMap<Vec<Step>, u32>) {
    for step in pool {
        if let Step::Project { steps, slot, .. } = step {
            *slot = slots_4x4.get(steps.as_ref()).copied();
            assign_project_slots(steps, slots_4x4);
        }
    }
}

/// Build the sites for one fused instruction, or report that its payload shape
/// has no recipe.
pub(super) fn record_sites(
    index: u32,
    inst: &Instruction,
    prov: &Prov,
    constant_sources: &[bool],
    steps: &mut Vec<Step>,
    sites: &mut Vec<Site>,
) -> bool {
    let Instruction::Gate { gate, .. } = inst else {
        return prov.is_empty();
    };

    let mut push_mat = |entry: usize, recipe_steps: &[Step], four: bool, diagonal: bool| {
        if recipe_steps
            .iter()
            .all(|step| step.is_constant(constant_sources))
        {
            return;
        }
        let range = push_steps(steps, recipe_steps);
        sites.push(Site {
            instruction: index,
            entry: entry as u32,
            recipe: if four {
                Recipe::Mat4(range, diagonal)
            } else {
                Recipe::Mat2(range, diagonal)
            },
        });
    };
    let angle_site = |entry: usize, src: u32| Site {
        instruction: index,
        entry: entry as u32,
        recipe: Recipe::Angle(src),
    };

    match gate {
        Gate::Fused(m) => {
            if prov.len() != 1 {
                return false;
            }
            push_mat(0, &prov[0], false, is_diagonal_2x2(m));
            true
        }
        Gate::Fused2q(m) => {
            if prov.len() != 1 {
                return false;
            }
            push_mat(0, &prov[0], true, is_diagonal_4x4(m));
            true
        }
        Gate::MultiFused(d) => {
            if prov.len() != d.gates.len() {
                return false;
            }
            for (entry, p) in prov.iter().enumerate() {
                push_mat(entry, p, false, is_diagonal_2x2(&d.gates[entry].1));
            }
            true
        }
        Gate::Multi2q(d) => {
            if prov.len() != d.gates.len() {
                return false;
            }
            for (entry, p) in prov.iter().enumerate() {
                push_mat(entry, p, true, is_diagonal_4x4(&d.gates[entry].2));
            }
            true
        }
        Gate::Rx(_) | Gate::Ry(_) | Gate::Rz(_) | Gate::P(_) | Gate::Rzz(_) | Gate::PauliRot(_) => {
            let [single] = prov.as_slice() else {
                return false;
            };
            let Some(src) = angle_source(single) else {
                return false;
            };
            if !constant_sources[src as usize] {
                sites.push(angle_site(0, src));
            }
            true
        }
        Gate::BatchRzz(d) => {
            if prov.len() != d.edges.len() {
                return false;
            }
            for (entry, p) in prov.iter().enumerate() {
                let [Step::M2 { src, .. } | Step::Rzz { src }] = p.as_slice() else {
                    return false;
                };
                if !constant_sources[*src as usize] {
                    sites.push(angle_site(entry, *src));
                }
            }
            true
        }
        Gate::MultiPauliRot(d) => {
            if prov.len() != d.rotations.len() {
                return false;
            }
            for (entry, p) in prov.iter().enumerate() {
                let Some(src) = angle_source(p) else {
                    return false;
                };
                if !constant_sources[src as usize] {
                    sites.push(angle_site(entry, src));
                }
            }
            true
        }
        Gate::DiagonalBatch(data) => {
            if prov.len() != data.entries.len() {
                return false;
            }
            for (entry, (p, diagonal)) in prov.iter().zip(&data.entries).enumerate() {
                if p.iter().all(|step| step.is_constant(constant_sources)) {
                    continue;
                }
                let range = push_steps(steps, p);
                let recipe = match diagonal {
                    DiagEntry::Phase1q { .. } => Recipe::Mat2(range, true),
                    DiagEntry::Phase2q { .. } => Recipe::Phase(range),
                    DiagEntry::Parity2q { .. } => Recipe::Parity(range),
                };
                sites.push(Site {
                    instruction: index,
                    entry: entry as u32,
                    recipe,
                });
            }
            true
        }
        Gate::BatchPhase(data) => {
            if prov.len() != data.phases.len() {
                return false;
            }
            for (entry, p) in prov.iter().enumerate() {
                if p.iter().all(|step| step.is_constant(constant_sources)) {
                    continue;
                }
                let range = push_steps(steps, p);
                sites.push(Site {
                    instruction: index,
                    entry: entry as u32,
                    recipe: Recipe::Phase(range),
                });
            }
            true
        }
        Gate::Cu(_) if gate.controlled_phase().is_some() => {
            let [payload] = prov.as_slice() else {
                return false;
            };
            if !payload
                .iter()
                .all(|step| step.is_constant(constant_sources))
            {
                let range = push_steps(steps, payload);
                sites.push(Site {
                    instruction: index,
                    entry: 0,
                    recipe: Recipe::Phase(range),
                });
            }
            true
        }
        // No angle, so a binding leaves these untouched. Listed rather than
        // wildcarded so a new angle-carrying variant fails to compile here.
        Gate::Id
        | Gate::X
        | Gate::Y
        | Gate::Z
        | Gate::H
        | Gate::S
        | Gate::Sdg
        | Gate::T
        | Gate::Tdg
        | Gate::SX
        | Gate::SXdg
        | Gate::Cx
        | Gate::Cz
        | Gate::Swap
        | Gate::Cu(_)
        | Gate::Mcu(_)
        | Gate::QftBlock { .. }
        | Gate::Unitary(_) => true,
    }
}

pub(super) fn push_steps(steps: &mut Vec<Step>, payload: &[Step]) -> StepRange {
    let start = steps.len() as u32;
    steps.extend_from_slice(payload);
    StepRange::new(start..steps.len() as u32)
}

pub(super) fn angle_source(payload: &[Step]) -> Option<u32> {
    match payload {
        [Step::M1 { src } | Step::M2 { src, .. } | Step::Rzz { src }] => Some(*src),
        _ => None,
    }
}
