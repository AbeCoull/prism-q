//! Static polymer cluster topology enumeration and incompatibility graph construction.

use std::collections::HashSet;

use smallvec::SmallVec;

use super::code::StabilizerCode;
use super::noise::CrosstalkBond;
use super::pauli::{PAULI_I, PAULI_MUL_OP, PAULI_MUL_PHASE};

#[derive(Debug, Clone, Copy)]
pub(crate) struct ClusterQubitAction {
    pub qubit: u16,
    pub p_chk: u8,
    pub p_bond: u8,
    pub phase_chk_bond: u8,
}

#[derive(Debug, Clone)]
pub(crate) struct PolymerCluster {
    pub checks: SmallVec<[u16; 4]>,
    pub bonds: SmallVec<[u16; 4]>,
    pub actions: SmallVec<[ClusterQubitAction; 16]>,
    pub base_degree: u8,
    pub check_sign_prod: i8,
}

/// Precomputed static polymer topology for a `(StabilizerCode, crosstalk edges)` pair.
#[derive(Debug, Clone)]
pub struct PolymerTopology {
    pub(crate) n: usize,
    pub(crate) clusters: Vec<PolymerCluster>,
    pub(crate) qubit_to_clusters: Vec<Vec<u32>>,
    pub(crate) check_to_clusters: Vec<Vec<u32>>,
    pub(crate) incompat: Vec<Vec<u32>>,
    pub(crate) max_incompat_deg: usize,
}

impl PolymerTopology {
    /// Enumerate connected bulk polymer clusters `(S_chk, S_bond)` up to `k_max_chk`,
    /// `k_max_bond`, and base degree `r_max`, and build the incompatibility graph.
    pub fn build(
        code: &StabilizerCode,
        bonds: &[CrosstalkBond],
        k_max_chk: usize,
        k_max_bond: usize,
        r_max: usize,
    ) -> Self {
        let n = code.n;
        let m_full = code.m_full;
        let num_bonds = bonds.len();

        let degree_slack = if n <= 25 { 2 } else { 0 };
        let max_base_deg = r_max + degree_slack;

        let mut clusters: Vec<PolymerCluster> = Vec::new();
        type ClusterKey = (SmallVec<[u16; 4]>, SmallVec<[u16; 4]>);
        type StabClusterKey = (SmallVec<[(u16, u8); 12]>, SmallVec<[u16; 4]>);
        let mut seen: HashSet<ClusterKey> = HashSet::new();
        // Deduplicate overcomplete small codes by net stabilizer support so redundant check
        // products cannot double-count in the bulk expansion.
        let dedup_by_stab = code.r_over > 0 && n <= 25;
        let mut seen_stab: HashSet<StabClusterKey> = HashSet::new();

        let build_cluster = |checks: &[u16], bond_ids: &[u16]| -> PolymerCluster {
            let mut qubit_list: SmallVec<[u16; 16]> = SmallVec::new();
            for &a in checks {
                for &(q, _) in &code.check_qubits[a as usize] {
                    if !qubit_list.contains(&(q as u16)) {
                        qubit_list.push(q as u16);
                    }
                }
            }
            for &e in bond_ids {
                let b = &bonds[e as usize];
                if !qubit_list.contains(&(b.u as u16)) {
                    qubit_list.push(b.u as u16);
                }
                if !qubit_list.contains(&(b.v as u16)) {
                    qubit_list.push(b.v as u16);
                }
            }
            qubit_list.sort_unstable();

            let mut actions: SmallVec<[ClusterQubitAction; 16]> = SmallVec::new();
            let mut base_deg = bond_ids.len();
            for &q in &qubit_list {
                let qu = q as usize;
                let mut p_chk = PAULI_I;
                let mut phase = 0u8;
                for &a in checks {
                    if let Ok(pos) =
                        code.check_qubits[a as usize].binary_search_by_key(&qu, |x| x.0)
                    {
                        let cp = code.check_qubits[a as usize][pos].1;
                        phase = (phase + PAULI_MUL_PHASE[p_chk as usize][cp as usize]) & 3;
                        p_chk = PAULI_MUL_OP[p_chk as usize][cp as usize];
                    }
                }
                let mut p_bond = PAULI_I;
                for &e in bond_ids.iter().rev() {
                    let b = &bonds[e as usize];
                    let bp = if b.u == qu {
                        b.pauli_u
                    } else if b.v == qu {
                        b.pauli_v
                    } else {
                        PAULI_I
                    };
                    if bp != PAULI_I {
                        phase = (phase + PAULI_MUL_PHASE[p_bond as usize][bp as usize]) & 3;
                        p_bond = PAULI_MUL_OP[p_bond as usize][bp as usize];
                    }
                }
                let net_p = PAULI_MUL_OP[p_chk as usize][p_bond as usize];
                if net_p != PAULI_I {
                    base_deg += 1;
                }
                actions.push(ClusterQubitAction {
                    qubit: q,
                    p_chk,
                    p_bond,
                    phase_chk_bond: phase,
                });
            }

            let mut check_sign_prod = 1i8;
            for &a in checks {
                check_sign_prod *= code.check_signs[a as usize];
            }

            PolymerCluster {
                checks: SmallVec::from_slice(checks),
                bonds: SmallVec::from_slice(bond_ids),
                actions,
                base_degree: base_deg.min(255) as u8,
                check_sign_prod,
            }
        };

        let mut try_insert = |checks: &[u16], bond_ids: &[u16]| {
            let mut kc = SmallVec::<[u16; 4]>::from_slice(checks);
            kc.sort_unstable();
            let mut kb = SmallVec::<[u16; 4]>::from_slice(bond_ids);
            kb.sort_unstable();
            if seen.contains(&(kc.clone(), kb.clone())) {
                return;
            }
            let cl = build_cluster(&kc, &kb);
            if (cl.base_degree as usize) <= max_base_deg {
                if dedup_by_stab {
                    let mut stab_key: SmallVec<[(u16, u8); 12]> = SmallVec::new();
                    for act in &cl.actions {
                        if act.p_chk != PAULI_I {
                            stab_key.push((act.qubit, act.p_chk));
                        }
                    }
                    if !kc.is_empty() && stab_key.is_empty() {
                        return;
                    }
                    if !seen_stab.insert((stab_key, kb.clone())) {
                        return;
                    }
                }
                seen.insert((kc, kb));
                clusters.push(cl);
            }
        };

        let mut qubit_bonds: Vec<SmallVec<[u16; 8]>> = vec![SmallVec::new(); n];
        for (e, b) in bonds.iter().enumerate() {
            qubit_bonds[b.u].push(e as u16);
            qubit_bonds[b.v].push(e as u16);
        }
        let mut bond_adj: Vec<Vec<u16>> = vec![Vec::new(); num_bonds];
        for bs in &qubit_bonds {
            for i in 0..bs.len() {
                for j in (i + 1)..bs.len() {
                    let e1 = bs[i] as usize;
                    let e2 = bs[j] as usize;
                    bond_adj[e1].push(bs[j]);
                    bond_adj[e2].push(bs[i]);
                }
            }
        }
        for adj in &mut bond_adj {
            adj.sort_unstable();
            adj.dedup();
        }

        if m_full + num_bonds <= 12 && k_max_chk >= 1 {
            let total_vars = m_full + num_bonds;
            let deg_cap = if total_vars <= 8 { r_max } else { 8.min(r_max) };
            let mut chks: SmallVec<[u16; 12]> = SmallVec::new();
            let mut bnds: SmallVec<[u16; 12]> = SmallVec::new();
            for mask in 1usize..(1usize << total_vars) {
                chks.clear();
                bnds.clear();
                for a in 0..m_full {
                    if ((mask >> a) & 1) != 0 {
                        chks.push(a as u16);
                    }
                }
                for e in 0..num_bonds {
                    if ((mask >> (m_full + e)) & 1) != 0 {
                        bnds.push(e as u16);
                    }
                }
                let k_tot = chks.len() + bnds.len();
                let mut connected = k_tot <= 1;
                if !connected {
                    let mut vis = [false; 12];
                    let mut q_mask = 0u32;
                    vis[0] = true;
                    if !chks.is_empty() {
                        for &(q, _) in &code.check_qubits[chks[0] as usize] {
                            q_mask |= 1u32 << q;
                        }
                    } else {
                        let b = &bonds[bnds[0] as usize];
                        q_mask |= (1u32 << b.u) | (1u32 << b.v);
                    }
                    let mut vis_cnt = 1usize;
                    loop {
                        let mut grew = false;
                        for (idx, &a) in chks.iter().enumerate() {
                            if vis[idx] {
                                continue;
                            }
                            let mut cm = 0u32;
                            for &(q, _) in &code.check_qubits[a as usize] {
                                cm |= 1u32 << q;
                            }
                            if (cm & q_mask) != 0 {
                                vis[idx] = true;
                                q_mask |= cm;
                                vis_cnt += 1;
                                grew = true;
                            }
                        }
                        for (idx, &e) in bnds.iter().enumerate() {
                            let vi = chks.len() + idx;
                            if vis[vi] {
                                continue;
                            }
                            let b = &bonds[e as usize];
                            let bm = (1u32 << b.u) | (1u32 << b.v);
                            if (bm & q_mask) != 0 {
                                vis[vi] = true;
                                q_mask |= bm;
                                vis_cnt += 1;
                                grew = true;
                            }
                        }
                        if !grew {
                            break;
                        }
                    }
                    connected = vis_cnt == k_tot;
                }
                if connected {
                    let cl = build_cluster(&chks, &bnds);
                    if (cl.base_degree as usize) <= deg_cap {
                        try_insert(&chks, &bnds);
                    }
                }
            }
        } else {
            if k_max_bond >= 1 && num_bonds > 0 {
                let b_cap = k_max_bond.min(4);
                let large_graph = n >= 25;
                #[allow(clippy::too_many_arguments)]
                fn dfs_bonds<F: FnMut(&[u16], &[u16])>(
                    bond_adj: &[Vec<u16>],
                    bonds: &[CrosstalkBond],
                    large_graph: bool,
                    root: u16,
                    b_cap: usize,
                    cur: &mut SmallVec<[u16; 4]>,
                    frontier: &[u16],
                    emit: &mut F,
                ) {
                    let keep = if !large_graph || cur.len() <= 2 {
                        true
                    } else {
                        let mut endpoints: SmallVec<[usize; 8]> = SmallVec::new();
                        for &e in cur.iter() {
                            let b = &bonds[e as usize];
                            for q in [b.u, b.v] {
                                if let Some(pos) = endpoints.iter().position(|&x| x == q) {
                                    endpoints.swap_remove(pos);
                                } else {
                                    endpoints.push(q);
                                }
                            }
                        }
                        endpoints.is_empty()
                    };
                    if keep {
                        emit(&[], cur);
                    }
                    if cur.len() >= b_cap {
                        return;
                    }
                    for (idx, &nb) in frontier.iter().enumerate() {
                        let mut next_f: SmallVec<[u16; 32]> = SmallVec::new();
                        next_f.extend_from_slice(&frontier[(idx + 1)..]);
                        for &n2 in &bond_adj[nb as usize] {
                            if n2 > root
                                && !cur.contains(&n2)
                                && !frontier.contains(&n2)
                                && !next_f.contains(&n2)
                            {
                                next_f.push(n2);
                            }
                        }
                        cur.push(nb);
                        dfs_bonds(
                            bond_adj,
                            bonds,
                            large_graph,
                            root,
                            b_cap,
                            cur,
                            &next_f,
                            emit,
                        );
                        cur.pop();
                    }
                }

                let mut cur_b: SmallVec<[u16; 4]> = SmallVec::new();
                for root in 0..num_bonds {
                    cur_b.clear();
                    cur_b.push(root as u16);
                    let f0: SmallVec<[u16; 16]> = bond_adj[root]
                        .iter()
                        .copied()
                        .filter(|&nb| nb > root as u16)
                        .collect();
                    dfs_bonds(
                        &bond_adj,
                        bonds,
                        large_graph,
                        root as u16,
                        b_cap,
                        &mut cur_b,
                        &f0,
                        &mut try_insert,
                    );
                }

                if n <= 18 && num_bonds >= 6 && r_max >= 6 {
                    let mut path_b: SmallVec<[u16; 6]> = SmallVec::new();
                    for start_e in 0..num_bonds {
                        let sb = &bonds[start_e];
                        if sb.pauli_u != sb.pauli_v {
                            continue;
                        }
                        let target_q = sb.u;
                        let start_q = sb.v;
                        path_b.clear();
                        path_b.push(start_e as u16);
                        #[allow(clippy::too_many_arguments)]
                        fn dfs_cycle6<F: FnMut(&[u16], &[u16])>(
                            bonds: &[CrosstalkBond],
                            qubit_bonds: &[SmallVec<[u16; 8]>],
                            min_e: u16,
                            target_q: usize,
                            cur_q: usize,
                            visited_q: u32,
                            path_b: &mut SmallVec<[u16; 6]>,
                            emit: &mut F,
                        ) {
                            let step = path_b.len();
                            for &ne in &qubit_bonds[cur_q] {
                                if ne <= min_e || path_b.contains(&ne) {
                                    continue;
                                }
                                let nb = &bonds[ne as usize];
                                let nq = if nb.u == cur_q { nb.v } else { nb.u };
                                if step == 5 {
                                    if nq == target_q {
                                        path_b.push(ne);
                                        emit(&[], path_b);
                                        path_b.pop();
                                    }
                                } else if nq != target_q && ((visited_q >> nq) & 1) == 0 {
                                    path_b.push(ne);
                                    dfs_cycle6(
                                        bonds,
                                        qubit_bonds,
                                        min_e,
                                        target_q,
                                        nq,
                                        visited_q | (1u32 << nq),
                                        path_b,
                                        emit,
                                    );
                                    path_b.pop();
                                }
                            }
                        }
                        dfs_cycle6(
                            bonds,
                            &qubit_bonds,
                            start_e as u16,
                            target_q,
                            start_q,
                            (1u32 << target_q) | (1u32 << start_q),
                            &mut path_b,
                            &mut try_insert,
                        );
                    }
                }
            }

            if k_max_chk >= 1 {
                for a in 0..m_full {
                    let a16 = a as u16;
                    try_insert(&[a16], &[]);
                    if k_max_bond == 0 || num_bonds == 0 {
                        continue;
                    }
                    let chk_qs = &code.check_qubits[a];
                    let mut attached: SmallVec<[u16; 24]> = SmallVec::new();
                    let mut internal: SmallVec<[u16; 12]> = SmallVec::new();
                    for &(q, _) in chk_qs {
                        for &e in &qubit_bonds[q] {
                            if !attached.contains(&e) {
                                attached.push(e);
                                let b = &bonds[e as usize];
                                let u_in = chk_qs.binary_search_by_key(&b.u, |x| x.0).is_ok();
                                let v_in = chk_qs.binary_search_by_key(&b.v, |x| x.0).is_ok();
                                if u_in && v_in {
                                    internal.push(e);
                                }
                            }
                        }
                    }
                    for &e in &attached {
                        if n <= 18 || internal.contains(&e) {
                            try_insert(&[a16], &[e]);
                        } else {
                            let b = &bonds[e as usize];
                            let cancels = chk_qs.iter().any(|&(q, cp)| {
                                (q == b.u && cp == b.pauli_u) || (q == b.v && cp == b.pauli_v)
                            });
                            if cancels {
                                try_insert(&[a16], &[e]);
                            }
                        }
                    }
                    if k_max_bond >= 2 {
                        let pair_src = if n <= 18 {
                            &attached[..]
                        } else {
                            &internal[..]
                        };
                        for i in 0..pair_src.len() {
                            for j in (i + 1)..pair_src.len() {
                                try_insert(&[a16], &[pair_src[i], pair_src[j]]);
                            }
                        }
                        if (n <= 18 && chk_qs.len() <= 4) || chk_qs.len() == 2 {
                            let path_deg_cap = if n <= 18 { 6 } else { 5 };
                            for &e1 in &attached {
                                let b1 = &bonds[e1 as usize];
                                let cancels_e1 = chk_qs.iter().any(|&(q, cp)| {
                                    (q == b1.u && cp == b1.pauli_u)
                                        || (q == b1.v && cp == b1.pauli_v)
                                });
                                if !cancels_e1 {
                                    continue;
                                }
                                for &e2 in &bond_adj[e1 as usize] {
                                    if e2 != e1 {
                                        let cl = build_cluster(&[a16], &[e1, e2]);
                                        if (cl.base_degree as usize) <= path_deg_cap {
                                            try_insert(&[a16], &[e1, e2]);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if k_max_bond >= 3 {
                        for i in 0..internal.len() {
                            for j in (i + 1)..internal.len() {
                                for k in (j + 1)..internal.len() {
                                    try_insert(&[a16], &[internal[i], internal[j], internal[k]]);
                                }
                            }
                        }
                        if n <= 18 {
                            for i in 0..internal.len() {
                                for j in (i + 1)..internal.len() {
                                    for &e3 in &attached {
                                        if e3 != internal[i] && e3 != internal[j] {
                                            let cl = build_cluster(
                                                &[a16],
                                                &[internal[i], internal[j], e3],
                                            );
                                            if cl.base_degree <= 5 {
                                                try_insert(&[a16], &[internal[i], internal[j], e3]);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if chk_qs.len() == 2 {
                            let (q0, p0) = chk_qs[0];
                            let (q1, p1) = chk_qs[1];
                            for &e1 in &qubit_bonds[q0] {
                                let b1 = &bonds[e1 as usize];
                                let (mid1, bp1) = if b1.u == q0 {
                                    (b1.v, b1.pauli_u)
                                } else {
                                    (b1.u, b1.pauli_v)
                                };
                                if mid1 == q1 || bp1 != p0 {
                                    continue;
                                }
                                for &e2 in &qubit_bonds[mid1] {
                                    if e2 == e1 {
                                        continue;
                                    }
                                    let b2 = &bonds[e2 as usize];
                                    let mid2 = if b2.u == mid1 { b2.v } else { b2.u };
                                    if mid2 == q0 || mid2 == q1 {
                                        continue;
                                    }
                                    for &e3 in &qubit_bonds[mid2] {
                                        if e3 == e1 || e3 == e2 {
                                            continue;
                                        }
                                        let b3 = &bonds[e3 as usize];
                                        let (end_q, bp3) = if b3.u == mid2 {
                                            (b3.v, b3.pauli_v)
                                        } else {
                                            (b3.u, b3.pauli_u)
                                        };
                                        if end_q == q1 && bp3 == p1 {
                                            try_insert(&[a16], &[e1, e2, e3]);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if k_max_chk >= 2 {
                let c_cap = if k_max_chk >= 3 && n <= 25 {
                    4
                } else {
                    k_max_chk.min(3)
                };
                let mut check_sets: Vec<SmallVec<[u16; 4]>> = Vec::new();
                fn dfs_checks(
                    check_adj: &[Vec<usize>],
                    root: u16,
                    c_cap: usize,
                    cur: &mut SmallVec<[u16; 4]>,
                    frontier: &[u16],
                    out: &mut Vec<SmallVec<[u16; 4]>>,
                ) {
                    if cur.len() >= 2 {
                        out.push(cur.clone());
                    }
                    if cur.len() >= c_cap {
                        return;
                    }
                    for (idx, &nb) in frontier.iter().enumerate() {
                        let mut next_f: SmallVec<[u16; 64]> = SmallVec::new();
                        next_f.extend_from_slice(&frontier[(idx + 1)..]);
                        for &n2 in &check_adj[nb as usize] {
                            let n2u = n2 as u16;
                            if n2u > root
                                && !cur.contains(&n2u)
                                && !frontier.contains(&n2u)
                                && !next_f.contains(&n2u)
                            {
                                next_f.push(n2u);
                            }
                        }
                        cur.push(nb);
                        dfs_checks(check_adj, root, c_cap, cur, &next_f, out);
                        cur.pop();
                    }
                }

                let mut cur_c: SmallVec<[u16; 4]> = SmallVec::new();
                for root in 0..m_full {
                    cur_c.clear();
                    cur_c.push(root as u16);
                    let f0: SmallVec<[u16; 32]> = code.check_adj[root]
                        .iter()
                        .map(|&nb| nb as u16)
                        .filter(|&nb| nb > root as u16)
                        .collect();
                    dfs_checks(
                        &code.check_adj,
                        root as u16,
                        c_cap,
                        &mut cur_c,
                        &f0,
                        &mut check_sets,
                    );
                }

                for cs in &check_sets {
                    if cs.len() == 4 {
                        let cl = build_cluster(cs, &[]);
                        if cl.base_degree <= 8 {
                            try_insert(cs, &[]);
                        }
                    } else {
                        try_insert(cs, &[]);
                    }
                    if n <= 18 && k_max_bond >= 1 && num_bonds > 0 && cs.len() == 2 {
                        let mut b_touch: SmallVec<[u16; 16]> = SmallVec::new();
                        for &chk in cs {
                            for &(q, _) in &code.check_qubits[chk as usize] {
                                for &e in &qubit_bonds[q] {
                                    if !b_touch.contains(&e) {
                                        b_touch.push(e);
                                    }
                                }
                            }
                        }
                        for &e in &b_touch {
                            try_insert(cs, &[e]);
                        }
                        if n <= 9 && k_max_bond >= 2 {
                            for i in 0..b_touch.len() {
                                for j in (i + 1)..b_touch.len() {
                                    let cl = build_cluster(cs, &[b_touch[i], b_touch[j]]);
                                    if cl.base_degree <= 6 {
                                        try_insert(cs, &[b_touch[i], b_touch[j]]);
                                    }
                                }
                            }
                        }
                        if n <= 9 && k_max_bond >= 3 {
                            let mut cs_qm = 0u32;
                            for &c in cs {
                                for &(q, _) in &code.check_qubits[c as usize] {
                                    cs_qm |= 1u32 << q;
                                }
                            }
                            let mut b_ext = b_touch.clone();
                            for &e1 in &b_touch {
                                for &e2 in &bond_adj[e1 as usize] {
                                    if !b_ext.contains(&e2) {
                                        b_ext.push(e2);
                                    }
                                }
                            }
                            for i in 0..b_ext.len() {
                                for j in (i + 1)..b_ext.len() {
                                    for k in (j + 1)..b_ext.len() {
                                        let tri = [b_ext[i], b_ext[j], b_ext[k]];
                                        let mut qm = cs_qm;
                                        let mut used = [false; 3];
                                        for _ in 0..3 {
                                            for idx in 0..3 {
                                                if !used[idx] {
                                                    let b = &bonds[tri[idx] as usize];
                                                    let bm = (1u32 << b.u) | (1u32 << b.v);
                                                    if (bm & qm) != 0 {
                                                        qm |= bm;
                                                        used[idx] = true;
                                                    }
                                                }
                                            }
                                        }
                                        if used[0] && used[1] && used[2] {
                                            let cl = build_cluster(cs, &tri);
                                            if cl.base_degree <= 3 {
                                                try_insert(cs, &tri);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    } else if n <= 18 && k_max_bond >= 1 && num_bonds > 0 && cs.len() == 3 {
                        let base_cl = build_cluster(cs, &[]);
                        if n <= 9 || base_cl.base_degree <= 6 {
                            let mut b_touch: SmallVec<[u16; 16]> = SmallVec::new();
                            let mut b_int: SmallVec<[u16; 12]> = SmallVec::new();
                            let mut net_qs: SmallVec<[usize; 12]> = SmallVec::new();
                            for act in &base_cl.actions {
                                if act.p_chk != PAULI_I {
                                    net_qs.push(act.qubit as usize);
                                }
                            }
                            for &chk in cs {
                                for &(q, _) in &code.check_qubits[chk as usize] {
                                    for &e in &qubit_bonds[q] {
                                        if !b_touch.contains(&e) {
                                            b_touch.push(e);
                                            let b = &bonds[e as usize];
                                            if net_qs.contains(&b.u) && net_qs.contains(&b.v) {
                                                b_int.push(e);
                                            }
                                        }
                                    }
                                }
                            }
                            for &e in &b_touch {
                                let cl = build_cluster(cs, &[e]);
                                if cl.base_degree <= 6 {
                                    try_insert(cs, &[e]);
                                }
                            }
                            if k_max_bond >= 2 {
                                for i in 0..b_int.len() {
                                    for j in (i + 1)..b_int.len() {
                                        let cl = build_cluster(cs, &[b_int[i], b_int[j]]);
                                        if cl.base_degree <= 6 {
                                            try_insert(cs, &[b_int[i], b_int[j]]);
                                        }
                                    }
                                }
                            }
                            if k_max_bond >= 3 {
                                for i in 0..b_int.len() {
                                    for j in (i + 1)..b_int.len() {
                                        for &e3 in &b_touch {
                                            if e3 != b_int[i] && e3 != b_int[j] {
                                                let cl =
                                                    build_cluster(cs, &[b_int[i], b_int[j], e3]);
                                                if cl.base_degree <= 5 {
                                                    try_insert(cs, &[b_int[i], b_int[j], e3]);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                if k_max_bond >= 1 && num_bonds > 0 {
                    let bridge_deg_cap = if n <= 18 { 6 } else { 5 };
                    for (e, b) in bonds.iter().enumerate() {
                        let e16 = e as u16;
                        for &(a, pa) in &code.qubit_checks[b.u] {
                            if pa != b.pauli_u {
                                continue;
                            }
                            for &(c, pc) in &code.qubit_checks[b.v] {
                                if c == a || pc != b.pauli_v {
                                    continue;
                                }
                                let pair = if a < c {
                                    [a as u16, c as u16]
                                } else {
                                    [c as u16, a as u16]
                                };
                                let cl = build_cluster(&pair, &[e16]);
                                if (cl.base_degree as usize) <= bridge_deg_cap {
                                    try_insert(&pair, &[e16]);
                                }
                                if n <= 9 && k_max_bond >= 2 {
                                    for &chk in &pair {
                                        for &(q, cp) in &code.check_qubits[chk as usize] {
                                            for &e2 in &qubit_bonds[q] {
                                                if e2 == e16 {
                                                    continue;
                                                }
                                                let b2 = &bonds[e2 as usize];
                                                let cancels2 = (b2.u == q && b2.pauli_u == cp)
                                                    || (b2.v == q && b2.pauli_v == cp);
                                                if cancels2 {
                                                    let cl2 = build_cluster(&pair, &[e16, e2]);
                                                    if cl2.base_degree <= 5 {
                                                        try_insert(&pair, &[e16, e2]);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                if n <= 9 && num_bonds > 0 && k_max_chk >= 2 {
                    let tot_v = m_full + num_bonds;
                    let mut v_adj: Vec<Vec<u16>> = vec![Vec::new(); tot_v];
                    let mut v_qmask: Vec<u32> = vec![0u32; tot_v];
                    for (a, qmask) in v_qmask.iter_mut().enumerate().take(m_full) {
                        for &(q, _) in &code.check_qubits[a] {
                            *qmask |= 1u32 << q;
                        }
                    }
                    for (e, b) in bonds.iter().enumerate() {
                        v_qmask[m_full + e] = (1u32 << b.u) | (1u32 << b.v);
                    }
                    for u in 0..tot_v {
                        for v in (u + 1)..tot_v {
                            if (v_qmask[u] & v_qmask[v]) != 0 {
                                v_adj[u].push(v as u16);
                                v_adj[v].push(u as u16);
                            }
                        }
                    }
                    #[allow(clippy::too_many_arguments)]
                    fn dfs_joint<F: FnMut(&[u16], &[u16])>(
                        v_adj: &[Vec<u16>],
                        m_full: usize,
                        root: u16,
                        cur: &mut SmallVec<[u16; 6]>,
                        frontier: &[u16],
                        emit: &mut F,
                    ) {
                        if cur.len() >= 3 {
                            let mut cs: SmallVec<[u16; 6]> = SmallVec::new();
                            let mut bs: SmallVec<[u16; 6]> = SmallVec::new();
                            for &v in cur.iter() {
                                if (v as usize) < m_full {
                                    cs.push(v);
                                } else {
                                    bs.push(v - (m_full as u16));
                                }
                            }
                            if !cs.is_empty() && !bs.is_empty() {
                                emit(&cs, &bs);
                            }
                        }
                        if cur.len() >= 5 {
                            return;
                        }
                        for (idx, &nb) in frontier.iter().enumerate() {
                            let mut next_f: SmallVec<[u16; 32]> = SmallVec::new();
                            next_f.extend_from_slice(&frontier[(idx + 1)..]);
                            for &n2 in &v_adj[nb as usize] {
                                if n2 > root
                                    && !cur.contains(&n2)
                                    && !frontier.contains(&n2)
                                    && !next_f.contains(&n2)
                                {
                                    next_f.push(n2);
                                }
                            }
                            cur.push(nb);
                            dfs_joint(v_adj, m_full, root, cur, &next_f, emit);
                            cur.pop();
                        }
                    }
                    let mut cur_v: SmallVec<[u16; 6]> = SmallVec::new();
                    for root in 0..tot_v {
                        cur_v.clear();
                        cur_v.push(root as u16);
                        let f0: SmallVec<[u16; 24]> = v_adj[root]
                            .iter()
                            .copied()
                            .filter(|&nb| nb > root as u16)
                            .collect();
                        dfs_joint(
                            &v_adj,
                            m_full,
                            root as u16,
                            &mut cur_v,
                            &f0,
                            &mut |cs, bs| {
                                let cl = build_cluster(cs, bs);
                                if cl.base_degree <= 5 {
                                    try_insert(cs, bs);
                                }
                            },
                        );
                    }
                }
            }
        }

        let mut qubit_to_clusters = vec![Vec::<u32>::new(); n];
        let mut check_to_clusters = vec![Vec::<u32>::new(); m_full];
        for (cid, cl) in clusters.iter().enumerate() {
            let id = cid as u32;
            for act in &cl.actions {
                qubit_to_clusters[act.qubit as usize].push(id);
            }
            for &a in &cl.checks {
                check_to_clusters[a as usize].push(id);
            }
        }
        for list in &mut qubit_to_clusters {
            list.sort_unstable();
            list.dedup();
        }
        for list in &mut check_to_clusters {
            list.sort_unstable();
            list.dedup();
        }

        let num_cl = clusters.len();
        let mut incompat = vec![Vec::<u32>::new(); num_cl];
        for (cid, cl) in clusters.iter().enumerate() {
            let mut inc = Vec::new();
            for act in &cl.actions {
                inc.extend_from_slice(&qubit_to_clusters[act.qubit as usize]);
            }
            inc.sort_unstable();
            inc.dedup();
            incompat[cid] = inc;
        }

        let max_incompat_deg = incompat.iter().map(|v| v.len()).max().unwrap_or(0);

        Self {
            n,
            clusters,
            qubit_to_clusters,
            check_to_clusters,
            incompat,
            max_incompat_deg,
        }
    }

    /// Number of enumerated static bulk polymer clusters.
    pub fn num_clusters(&self) -> usize {
        self.clusters.len()
    }
}
