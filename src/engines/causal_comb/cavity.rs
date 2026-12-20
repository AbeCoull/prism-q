//! Directed cavity message updates and without SVDs single-qubit Bloch evaluation.

use std::f64::consts::SQRT_2;

use super::circuit::CombCircuit;
use super::mps::{EdgeSchmidt, TempSite, TemporalMps, WireMpo};
use super::{CausalCombBlochResult, CausalCombOptions, CombScratch, INIT_ZERO_VEC, TRACE_COVEC};
use crate::backend::mpo::ptm::IDENTITY_PTM_1Q;

/// Directed edge metadata for fast cavity updates.
#[derive(Clone, Copy)]
pub(super) struct IncidentEdge {
    pub(super) edge_id: usize,
    /// `0` if this vertex is `edges[edge_id].0` (`u_ops`), `1` if `edges[edge_id].1` (`v_ops`).
    pub(super) side: usize,
    pub(super) slot: usize,
    pub(super) incoming_dir_id: usize,
    pub(super) outgoing_dir_id: usize,
}

/// Build the updated directed temporal message `m_{u -> v}` from all incoming cavity combs
/// `m_{k -> u}` (`k != v`).
#[allow(clippy::needless_range_loop, clippy::too_many_arguments)]
pub(super) fn compute_directed_message(
    circuit: &CombCircuit,
    schmidts: &[Vec<EdgeSchmidt>],
    adj: &[Vec<IncidentEdge>],
    messages: &[TemporalMps],
    u: usize,
    out_inc: IncidentEdge,
    options: CausalCombOptions,
    scratch: &mut CombScratch,
) -> (TemporalMps, f64) {
    let t_len = circuit.num_cycles;
    let out_edge = out_inc.edge_id;
    let out_slot = out_inc.slot;
    let out_side = out_inc.side;

    let mut before_inc: Vec<IncidentEdge> = Vec::new();
    let mut after_inc: Vec<IncidentEdge> = Vec::new();
    for &inc in &adj[u] {
        if inc.edge_id == out_edge {
            continue;
        }
        if (inc.slot, inc.edge_id) < (out_slot, out_edge) {
            before_inc.push(inc);
        } else {
            after_inc.push(inc);
        }
    }

    let has_after = !after_inc.is_empty();
    let total_blocks = if has_after { t_len + 1 } else { t_len };

    let mut max_disc = 0.0f64;
    let mid_bond = options.max_memory_dim;

    let mut local_blocks: Vec<[[f64; 4]; 4]> =
        (0..t_len).map(|t| circuit.local_ptm[t][u]).collect();
    if has_after {
        local_blocks.push(IDENTITY_PTM_1Q);
    }
    let mut acc = WireMpo::from_local_ptms(&local_blocks);

    // Chronological order in block `t`: `after_inc(t-1)` then `local(t)` then `before_inc(t)`.
    for inc in after_inc.iter().rev() {
        let ops: Vec<&[[[f64; 4]; 4]]> = (0..t_len)
            .map(|t| {
                if inc.side == 0 {
                    schmidts[t][inc.edge_id].u_ops.as_slice()
                } else {
                    schmidts[t][inc.edge_id].v_ops.as_slice()
                }
            })
            .collect();
        let h_k =
            WireMpo::from_incoming_message(&messages[inc.incoming_dir_id], &ops, total_blocks, 1);
        let (next_acc, disc) =
            WireMpo::compose_and_compress(&acc, &h_k, mid_bond, options.svd_epsilon, scratch);
        acc = next_acc;
        max_disc = max_disc.max(disc);
    }

    for inc in &before_inc {
        let ops: Vec<&[[[f64; 4]; 4]]> = (0..t_len)
            .map(|t| {
                if inc.side == 0 {
                    schmidts[t][inc.edge_id].u_ops.as_slice()
                } else {
                    schmidts[t][inc.edge_id].v_ops.as_slice()
                }
            })
            .collect();
        let h_k =
            WireMpo::from_incoming_message(&messages[inc.incoming_dir_id], &ops, total_blocks, 0);
        let (next_acc, disc) =
            WireMpo::compose_and_compress(&h_k, &acc, mid_bond, options.svd_epsilon, scratch);
        acc = next_acc;
        max_disc = max_disc.max(disc);
    }

    let (cap_bl, cap_vec) = if has_after {
        let last = &acc.sites[t_len];
        debug_assert_eq!(last.br, 1);
        let mut cap = vec![0.0f64; last.bl * 4];
        for l in 0..last.bl {
            for inp in 0..4 {
                let mut val = 0.0;
                for out in 0..4 {
                    val += TRACE_COVEC[out] * last.data[last.idx(l, out * 4 + inp, 0)];
                }
                cap[l * 4 + inp] = val;
            }
        }
        (last.bl, cap)
    } else {
        (1usize, TRACE_COVEC.to_vec())
    };

    let mut comb_sites = Vec::with_capacity(t_len);
    for t in 0..t_len {
        let s = &acc.sites[t];
        let out_ops: &[[[f64; 4]; 4]] = if out_side == 0 {
            &schmidts[t][out_edge].u_ops
        } else {
            &schmidts[t][out_edge].v_ops
        };
        let phys = out_ops.len();

        let bl = if t == 0 { 1 } else { s.bl * 4 };
        let br = if t + 1 == t_len { 1 } else { s.br * 4 };
        let mut data = vec![0.0f64; bl * phys * br];

        for ls in 0..s.bl {
            for rs in 0..s.br {
                let mut b_mat = [[0.0f64; 4]; 4];
                for mid in 0..4 {
                    for inp in 0..4 {
                        b_mat[mid][inp] = s.data[s.idx(ls, mid * 4 + inp, rs)];
                    }
                }
                for (alpha, a_op) in out_ops.iter().enumerate() {
                    let mut c_mat = [[0.0f64; 4]; 4];
                    for out in 0..4 {
                        for mid in 0..4 {
                            let av = a_op[out][mid];
                            if av == 0.0 {
                                continue;
                            }
                            for inp in 0..4 {
                                c_mat[out][inp] += av * b_mat[mid][inp];
                            }
                        }
                    }

                    if t == 0 && t + 1 == t_len {
                        let mut val = 0.0;
                        for out in 0..4 {
                            let cv = cap_vec[rs * 4 + out];
                            for inp in 0..4 {
                                val += cv * c_mat[out][inp] * INIT_ZERO_VEC[inp];
                            }
                        }
                        data[alpha] += val;
                    } else if t == 0 {
                        for out in 0..4 {
                            let mut val = 0.0;
                            for inp in 0..4 {
                                val += c_mat[out][inp] * INIT_ZERO_VEC[inp];
                            }
                            let r = rs * 4 + out;
                            data[alpha * br + r] += val;
                        }
                    } else if t + 1 == t_len {
                        debug_assert_eq!(s.br, cap_bl);
                        for inp in 0..4 {
                            let mut val = 0.0;
                            for out in 0..4 {
                                val += cap_vec[rs * 4 + out] * c_mat[out][inp];
                            }
                            let l = ls * 4 + inp;
                            data[l * phys + alpha] += val;
                        }
                    } else {
                        for inp in 0..4 {
                            let l = ls * 4 + inp;
                            for out in 0..4 {
                                let r = rs * 4 + out;
                                data[(l * phys + alpha) * br + r] += c_mat[out][inp];
                            }
                        }
                    }
                }
            }
        }
        comb_sites.push(TempSite { bl, phys, br, data });
    }

    let causal_vecs: Vec<&[f64]> = (0..t_len)
        .map(|t| {
            if out_side == 0 {
                schmidts[t][out_edge].causal_for_uv.as_slice()
            } else {
                schmidts[t][out_edge].causal_for_vu.as_slice()
            }
        })
        .collect();

    let mut out_msg = TemporalMps { sites: comb_sites };
    let disc = out_msg.compress_causal(
        options.max_memory_dim,
        options.svd_epsilon,
        Some(&causal_vecs),
        scratch,
    );
    max_disc = max_disc.max(disc);
    (out_msg, max_disc)
}

#[inline]
fn rescale_vec_l2(v: &mut [f64], log_scale: &mut f64) {
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm > 1e-30 {
        *log_scale += norm.ln();
        let inv = 1.0 / norm;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

/// Evaluate the full single-qubit Bloch vector `(<X>, <Y>, <Z>)` on `qubit` from its
/// converged incoming cavity combs.
///
/// Uses an exact without SVDs `O(T * D_M^3)` two bond propagation for the final two wire MPOs
/// (zero SVDs total for `degree <= 2`, and `degree - 2` zip-up compositions for `degree >= 3`),
/// with at each step L2 rescaling to prevent `2^{-T}` underflow at deep `T`.
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
pub(super) fn eval_qubit_bloch_with_combs(
    circuit: &CombCircuit,
    schmidts: &[Vec<EdgeSchmidt>],
    adj: &[Vec<IncidentEdge>],
    messages: &[TemporalMps],
    qubit: usize,
    local_override: Option<&[[[f64; 4]; 4]]>,
    options: CausalCombOptions,
    scratch: &mut CombScratch,
) -> CausalCombBlochResult {
    let t_len = circuit.num_cycles;
    let local_ptms: Vec<[[f64; 4]; 4]> = match local_override {
        Some(ov) => ov.to_vec(),
        None => (0..t_len).map(|t| circuit.local_ptm[t][qubit]).collect(),
    };
    let incs = &adj[qubit];

    // Build incoming `WireMpo`s in ascending `(slot, edge_id)` order.
    let mut wire_mpos: Vec<WireMpo> = Vec::with_capacity(incs.len());
    for inc in incs {
        let ops: Vec<&[[[f64; 4]; 4]]> = (0..t_len)
            .map(|t| {
                if inc.side == 0 {
                    schmidts[t][inc.edge_id].u_ops.as_slice()
                } else {
                    schmidts[t][inc.edge_id].v_ops.as_slice()
                }
            })
            .collect();
        wire_mpos.push(WireMpo::from_incoming_message(
            &messages[inc.incoming_dir_id],
            &ops,
            t_len,
            0,
        ));
    }

    // Fold `local_ptms` (bond 1) into the first `WireMpo` in O(T * D_M^2) with zero SVDs,
    // and zip-up any excess neighbors beyond 2 so the final propagation handles at most 2
    // wire MPOs (`mpo_a`, optional `mpo_b`) directly in O(T * D_M^3) with zero SVDs.
    let mut log_scale = 0.0f64;
    let final_state: [f64; 4] = if wire_mpos.is_empty() {
        let mut st = INIT_ZERO_VEC;
        for t in 0..t_len {
            let mut nxt = [0.0f64; 4];
            for out in 0..4 {
                for inp in 0..4 {
                    nxt[out] += local_ptms[t][out][inp] * st[inp];
                }
            }
            st = nxt;
            rescale_vec_l2(&mut st, &mut log_scale);
        }
        st
    } else {
        let local_mpo = WireMpo::from_local_ptms(&local_ptms);
        let (mut mpo_a, _) = WireMpo::compose_and_compress(
            &wire_mpos[0],
            &local_mpo,
            options.max_memory_dim,
            options.svd_epsilon,
            scratch,
        );
        // For degree >= 3, compress `wire_mpos[1..len-1]` into `mpo_a` before exact 2-way eval.
        if wire_mpos.len() >= 3 {
            for w in &wire_mpos[1..wire_mpos.len() - 1] {
                let (next_a, _) = WireMpo::compose_and_compress(
                    w,
                    &mpo_a,
                    options.max_memory_dim,
                    options.svd_epsilon,
                    scratch,
                );
                mpo_a = next_a;
            }
        }

        if wire_mpos.len() == 1 {
            // Exact 1-neighbor propagation: `state[l, p]`.
            let mut state = INIT_ZERO_VEC.to_vec();
            let mut next = Vec::new();
            for t in 0..t_len {
                let s = &mpo_a.sites[t];
                next.clear();
                next.resize(s.br * 4, 0.0);
                for l in 0..s.bl {
                    for inp in 0..4 {
                        let sv = state[l * 4 + inp];
                        if sv == 0.0 {
                            continue;
                        }
                        for out in 0..4 {
                            let base = (l * 16 + out * 4 + inp) * s.br;
                            for r in 0..s.br {
                                next[r * 4 + out] += sv * s.data[base + r];
                            }
                        }
                    }
                }
                rescale_vec_l2(&mut next, &mut log_scale);
                std::mem::swap(&mut state, &mut next);
            }
            [state[0], state[1], state[2], state[3]]
        } else {
            // Exact without SVDs 2-way propagation for `(mpo_a, mpo_b = wire_mpos.last())`:
            // `state[la, lb, inp]` -> apply `mpo_a` -> `mid[ra, lb, mid_p]` -> apply `mpo_b` ->
            // `next[ra, rb, out]`. Strictly O(T * 16 * D_M^3).
            let mpo_b = &wire_mpos[wire_mpos.len() - 1];
            let mut state = INIT_ZERO_VEC.to_vec();
            let mut mid_buf = Vec::new();
            let mut next = Vec::new();
            for t in 0..t_len {
                let sa = &mpo_a.sites[t];
                let sb = &mpo_b.sites[t];
                let abl = sa.bl;
                let abr = sa.br;
                let bbl = sb.bl;
                let bbr = sb.br;

                // Contract `state[la, lb, inp]` with `sa[la, mid_p, inp, ra]` -> `mid[ra, lb, mid_p]`.
                mid_buf.clear();
                mid_buf.resize(abr * bbl * 4, 0.0);
                for la in 0..abl {
                    for lb in 0..bbl {
                        let s_base = (la * bbl + lb) * 4;
                        for inp in 0..4 {
                            let sv = state[s_base + inp];
                            if sv == 0.0 {
                                continue;
                            }
                            for mid_p in 0..4 {
                                let a_base = (la * 16 + mid_p * 4 + inp) * abr;
                                for ra in 0..abr {
                                    mid_buf[(ra * bbl + lb) * 4 + mid_p] +=
                                        sv * sa.data[a_base + ra];
                                }
                            }
                        }
                    }
                }

                // Contract `mid[ra, lb, mid_p]` with `sb[lb, out, mid_p, rb]` -> `next[ra, rb, out]`.
                next.clear();
                next.resize(abr * bbr * 4, 0.0);
                for ra in 0..abr {
                    for lb in 0..bbl {
                        let m_base = (ra * bbl + lb) * 4;
                        for mid_p in 0..4 {
                            let mv = mid_buf[m_base + mid_p];
                            if mv == 0.0 {
                                continue;
                            }
                            for out in 0..4 {
                                let b_base = (lb * 16 + out * 4 + mid_p) * bbr;
                                for rb in 0..bbr {
                                    next[(ra * bbr + rb) * 4 + out] += mv * sb.data[b_base + rb];
                                }
                            }
                        }
                    }
                }

                rescale_vec_l2(&mut next, &mut log_scale);
                std::mem::swap(&mut state, &mut next);
            }
            [state[0], state[1], state[2], state[3]]
        }
    };

    let raw_s0 = final_state[0];
    let trace_norm = SQRT_2 * raw_s0 * log_scale.exp();
    let bloch = if raw_s0.abs() > 1e-15 {
        let inv = 1.0 / raw_s0;
        [
            final_state[1] * inv,
            final_state[2] * inv,
            final_state[3] * inv,
        ]
    } else {
        [0.0; 3]
    };
    CausalCombBlochResult { bloch, trace_norm }
}
