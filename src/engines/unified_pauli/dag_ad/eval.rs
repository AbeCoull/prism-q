//! Forward and reverse sweeps over a compiled arena.

use super::*;

impl PauliDagAd {
    /// Add the gradient at `values`, or at the template angles, into `grad` and return
    /// `<H>`.
    pub(super) fn accumulate(
        &self,
        values: Option<&[f64]>,
        grad: &mut [f64],
        scratch: &mut DagScratch,
    ) -> f64 {
        if self.num_slots == 0 || self.readout.is_empty() {
            return self.const_offset;
        }

        let DagScratch { vals, adj } = scratch;
        vals.clear();
        vals.resize(self.num_slots, 0.0);
        vals[CONST_SLOT as usize] = 1.0;

        let mut trig: SmallVecArray<[(f64, f64); 64]> =
            SmallVecArray::with_capacity(self.num_rot_steps);

        for step in &self.steps {
            match *step {
                DagStep::Static {
                    edge_start,
                    edge_end,
                } => {
                    for e in &self.static_edges[edge_start as usize..edge_end as usize] {
                        vals[e.dst as usize] += e.coeff * vals[e.src as usize];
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
                    let theta = match values {
                        Some(v) => {
                            let last = self.rot_links[(link_end - 1) as usize];
                            last.scale * v[last.slot as usize] + last.offset
                        }
                        None => template_angle,
                    };
                    let (s, c) = theta.sin_cos();
                    trig.push((s, c));
                    let _ = link_start;
                    for e in &self.cos_edges[cos_start as usize..cos_end as usize] {
                        vals[e.dst as usize] += c * vals[e.src as usize];
                    }
                    for e in &self.sin_pos_edges[sin_pos_start as usize..sin_pos_end as usize] {
                        vals[e.dst as usize] += s * vals[e.src as usize];
                    }
                    for e in &self.sin_neg_edges[sin_neg_start as usize..sin_neg_end as usize] {
                        vals[e.dst as usize] -= s * vals[e.src as usize];
                    }
                }
            }
        }

        let mut value = self.const_offset;
        adj.clear();
        adj.resize(self.num_slots, 0.0);
        for &(slot, w) in &self.readout {
            value += w * vals[slot as usize];
            adj[slot as usize] += w;
        }

        let mut trig_idx = trig.len();
        for step in self.steps.iter().rev() {
            match *step {
                DagStep::Static {
                    edge_start,
                    edge_end,
                } => {
                    for e in &self.static_edges[edge_start as usize..edge_end as usize] {
                        adj[e.src as usize] += e.coeff * adj[e.dst as usize];
                    }
                }
                DagStep::Rot {
                    link_start,
                    link_end,
                    cos_start,
                    cos_end,
                    sin_pos_start,
                    sin_pos_end,
                    sin_neg_start,
                    sin_neg_end,
                    ..
                } => {
                    trig_idx -= 1;
                    let (s, c) = trig[trig_idx];
                    let mut d_cos = 0.0_f64;
                    let mut d_sin = 0.0_f64;
                    for e in &self.cos_edges[cos_start as usize..cos_end as usize] {
                        let a = adj[e.dst as usize];
                        adj[e.src as usize] += c * a;
                        d_cos += vals[e.src as usize] * a;
                    }
                    for e in &self.sin_pos_edges[sin_pos_start as usize..sin_pos_end as usize] {
                        let a = adj[e.dst as usize];
                        adj[e.src as usize] += s * a;
                        d_sin += vals[e.src as usize] * a;
                    }
                    for e in &self.sin_neg_edges[sin_neg_start as usize..sin_neg_end as usize] {
                        let a = adj[e.dst as usize];
                        adj[e.src as usize] -= s * a;
                        d_sin -= vals[e.src as usize] * a;
                    }
                    let d_theta = d_sin * c - d_cos * s;
                    for link in &self.rot_links[link_start as usize..link_end as usize] {
                        grad[link.slot as usize] += link.scale * d_theta;
                    }
                }
            }
        }

        value
    }
}

/// Value and adjoint buffers one evaluation fills, reused across arenas.
#[derive(Default)]
pub(super) struct DagScratch {
    vals: Vec<f64>,
    adj: Vec<f64>,
}
