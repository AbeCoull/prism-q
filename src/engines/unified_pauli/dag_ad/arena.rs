//! Drops the arena slots and edges no surviving term reads, and renumbers the rest.

use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn compact_arena(
    num_params: usize,
    const_offset: f64,
    raw_readout: Vec<(u32, f64)>,
    builder: ArenaBuilder,
    peak_terms: usize,
    l1_discarded: f64,
    l2_discarded: f64,
    exact: bool,
) -> PauliDagAd {
    if raw_readout.is_empty() {
        return PauliDagAd {
            num_params,
            num_slots: 0,
            num_rot_steps: 0,
            const_offset,
            readout: Vec::new(),
            steps: Vec::new(),
            rot_links: Vec::new(),
            static_edges: Vec::new(),
            cos_edges: Vec::new(),
            sin_pos_edges: Vec::new(),
            sin_neg_edges: Vec::new(),
            peak_terms,
            l1_discarded,
            l2_discarded,
            exact,
        };
    }

    let raw_slots = builder.next_slot as usize;
    let mut alive = vec![false; raw_slots];
    for &(slot, _) in &raw_readout {
        alive[slot as usize] = true;
    }

    for step in builder.steps.iter().rev() {
        match *step {
            DagStep::Static {
                edge_start,
                edge_end,
            } => {
                for e in &builder.static_edges[edge_start as usize..edge_end as usize] {
                    if alive[e.dst as usize] {
                        alive[e.src as usize] = true;
                    }
                }
            }
            DagStep::Rot {
                cos_start,
                cos_end,
                sin_pos_start,
                sin_pos_end,
                sin_neg_start,
                sin_neg_end,
                ..
            } => {
                for e in &builder.cos_edges[cos_start as usize..cos_end as usize] {
                    if alive[e.dst as usize] {
                        alive[e.src as usize] = true;
                    }
                }
                for e in &builder.sin_pos_edges[sin_pos_start as usize..sin_pos_end as usize] {
                    if alive[e.dst as usize] {
                        alive[e.src as usize] = true;
                    }
                }
                for e in &builder.sin_neg_edges[sin_neg_start as usize..sin_neg_end as usize] {
                    if alive[e.dst as usize] {
                        alive[e.src as usize] = true;
                    }
                }
            }
        }
    }

    let mut remap = vec![u32::MAX; raw_slots];
    remap[CONST_SLOT as usize] = CONST_SLOT;
    let mut next_id = CONST_SLOT + 1;
    for s in 1..raw_slots {
        if alive[s] {
            remap[s] = next_id;
            next_id += 1;
        }
    }

    let mut steps = Vec::with_capacity(builder.steps.len());
    let mut rot_links = Vec::with_capacity(builder.rot_links.len());
    let mut static_edges = Vec::new();
    let mut cos_edges = Vec::new();
    let mut sin_pos_edges = Vec::new();
    let mut sin_neg_edges = Vec::new();
    let mut num_rot_steps = 0usize;

    for step in builder.steps {
        match step {
            DagStep::Static {
                edge_start,
                edge_end,
            } => {
                let start = static_edges.len() as u32;
                for e in &builder.static_edges[edge_start as usize..edge_end as usize] {
                    if alive[e.dst as usize] {
                        static_edges.push(StaticEdge {
                            dst: remap[e.dst as usize],
                            src: remap[e.src as usize],
                            coeff: e.coeff,
                        });
                    }
                }
                let end = static_edges.len() as u32;
                if end > start {
                    steps.push(DagStep::Static {
                        edge_start: start,
                        edge_end: end,
                    });
                }
            }
            DagStep::Rot {
                link_start,
                link_end,
                template_angle,
                cos_start,
                cos_end,
                sin_pos_start,
                sin_pos_end,
                sin_neg_start,
                sin_neg_end,
            } => {
                let cs = cos_edges.len() as u32;
                for e in &builder.cos_edges[cos_start as usize..cos_end as usize] {
                    if alive[e.dst as usize] {
                        cos_edges.push(RotEdge {
                            dst: remap[e.dst as usize],
                            src: remap[e.src as usize],
                        });
                    }
                }
                let ce = cos_edges.len() as u32;

                let ps = sin_pos_edges.len() as u32;
                for e in &builder.sin_pos_edges[sin_pos_start as usize..sin_pos_end as usize] {
                    if alive[e.dst as usize] {
                        sin_pos_edges.push(RotEdge {
                            dst: remap[e.dst as usize],
                            src: remap[e.src as usize],
                        });
                    }
                }
                let pe = sin_pos_edges.len() as u32;

                let ns = sin_neg_edges.len() as u32;
                for e in &builder.sin_neg_edges[sin_neg_start as usize..sin_neg_end as usize] {
                    if alive[e.dst as usize] {
                        sin_neg_edges.push(RotEdge {
                            dst: remap[e.dst as usize],
                            src: remap[e.src as usize],
                        });
                    }
                }
                let ne = sin_neg_edges.len() as u32;

                if ce > cs || pe > ps || ne > ns {
                    let ls = rot_links.len() as u32;
                    rot_links.extend_from_slice(
                        &builder.rot_links[link_start as usize..link_end as usize],
                    );
                    let le = rot_links.len() as u32;
                    num_rot_steps += 1;
                    steps.push(DagStep::Rot {
                        link_start: ls,
                        link_end: le,
                        template_angle,
                        cos_start: cs,
                        cos_end: ce,
                        sin_pos_start: ps,
                        sin_pos_end: pe,
                        sin_neg_start: ns,
                        sin_neg_end: ne,
                    });
                }
            }
        }
    }

    let readout = raw_readout
        .into_iter()
        .map(|(slot, w)| (remap[slot as usize], w))
        .collect();

    PauliDagAd {
        num_params,
        num_slots: next_id as usize,
        num_rot_steps,
        const_offset,
        readout,
        steps,
        rot_links,
        static_edges,
        cos_edges,
        sin_pos_edges,
        sin_neg_edges,
        peak_terms,
        l1_discarded,
        l2_discarded,
        exact,
    }
}
