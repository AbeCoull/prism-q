//! Third-order phase-polynomial (`P_3`) state branch representation and gate updates.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::SQRT_2;

use num_complex::Complex64;
use std::f64::consts::FRAC_1_SQRT_2;

use super::hypergraph::{BitRow, omega8};
use crate::error::{PrismError, Result};

/// Normalized third-order phase-polynomial term:
/// `c * 2^{-r/2} * sum_{u in F_2^r} omega_8^{a.u + 2 b(u,u) + 4 t3(u,u,u)} |s ^ G u>`,
/// where `G` has full GF(2) row rank `r <= n`.
#[derive(Clone, Debug)]
pub(super) struct P3State {
    pub(super) n: usize,
    pub(super) c: Complex64,
    pub(super) s: BitRow,
    pub(super) g: Vec<BitRow>,
    pub(super) a: Vec<u8>,
    pub(super) b: BTreeMap<(usize, usize), u8>,
    pub(super) t3: BTreeSet<(usize, usize, usize)>,
}

impl P3State {
    pub(super) fn zero_state(n: usize) -> Self {
        Self {
            n,
            c: Complex64::new(1.0, 0.0),
            s: BitRow::zeros(n),
            g: Vec::new(),
            a: Vec::new(),
            b: BTreeMap::new(),
            t3: BTreeSet::new(),
        }
    }

    #[inline]
    pub(super) fn num_vars(&self) -> usize {
        self.g.len()
    }

    #[inline]
    pub(super) fn add_a(&mut self, i: usize, delta: u8) {
        self.a[i] = (self.a[i] + delta) & 7;
    }

    #[inline]
    pub(super) fn add_b(&mut self, i: usize, j: usize, delta_mod4: u8) {
        let d = delta_mod4 & 3;
        if d == 0 {
            return;
        }
        let key = if i < j { (i, j) } else { (j, i) };
        let nv = (self.b.get(&key).copied().unwrap_or(0) + d) & 3;
        if nv == 0 {
            self.b.remove(&key);
        } else {
            self.b.insert(key, nv);
        }
    }

    #[inline]
    pub(super) fn flip_t3(&mut self, i: usize, j: usize, k: usize) {
        let mut arr = [i, j, k];
        arr.sort_unstable();
        let key = (arr[0], arr[1], arr[2]);
        if !self.t3.remove(&key) {
            self.t3.insert(key);
        }
    }

    pub(super) fn add_affine_mod8(&mut self, const_bit: bool, vars: &[usize], coeff_mod8: u8) {
        let k0 = coeff_mod8 & 7;
        if k0 == 0 {
            return;
        }
        let k = if const_bit {
            self.c *= omega8(k0);
            (8 - k0) & 7
        } else {
            k0
        };
        let b_delta = (4 - (k & 3)) & 3;
        let odd_k = (k & 1) != 0;
        let m = vars.len();
        for idx in 0..m {
            let vi = vars[idx];
            self.add_a(vi, k);
            if b_delta != 0 {
                for &vj in &vars[(idx + 1)..m] {
                    self.add_b(vi, vj, b_delta);
                }
            }
            if odd_k {
                for jdx in (idx + 1)..m {
                    let vj = vars[jdx];
                    for &vk in &vars[(jdx + 1)..m] {
                        self.flip_t3(vi, vj, vk);
                    }
                }
            }
        }
    }

    pub(super) fn support(&self, q: usize) -> Vec<usize> {
        let mut out = Vec::new();
        for (i, row) in self.g.iter().enumerate() {
            if row.get(q) {
                out.push(i);
            }
        }
        out
    }

    pub(super) fn apply_x(&mut self, q: usize) {
        self.s.flip(q);
    }

    pub(super) fn apply_cx(&mut self, ctrl: usize, tgt: usize) {
        if self.s.get(ctrl) {
            self.s.flip(tgt);
        }
        for row in &mut self.g {
            if row.get(ctrl) {
                row.flip(tgt);
            }
        }
    }

    pub(super) fn apply_swap(&mut self, a: usize, b: usize) {
        if self.s.get(a) != self.s.get(b) {
            self.s.flip(a);
            self.s.flip(b);
        }
        for row in &mut self.g {
            if row.get(a) != row.get(b) {
                row.flip(a);
                row.flip(b);
            }
        }
    }

    pub(super) fn apply_t_pow(&mut self, q: usize, k: u8) {
        let vars = self.support(q);
        self.add_affine_mod8(self.s.get(q), &vars, k & 7);
    }

    pub(super) fn apply_cs_pow(&mut self, p: usize, q: usize, k: u8) {
        let k = k & 3;
        if k == 0 {
            return;
        }
        let sp = self.s.get(p);
        let sq = self.s.get(q);
        let vp = self.support(p);
        let vq = self.support(q);
        let cp: u8 = u8::from(sp);
        let cq: u8 = u8::from(sq);
        let ap: u8 = if sp { 3 } else { 1 };
        let aq: u8 = if sq { 3 } else { 1 };

        if cp != 0 && cq != 0 {
            self.c *= omega8((2 * k) & 7);
        }
        if cp != 0 {
            self.add_affine_mod8(false, &vq, (2 * k * aq) & 7);
        }
        if cq != 0 {
            self.add_affine_mod8(false, &vp, (2 * k * ap) & 7);
        }
        let prod_lin = (ap * aq * k) & 3;
        for &i in &vp {
            for &j in &vq {
                if i == j {
                    self.add_a(i, (2 * prod_lin) & 7);
                } else {
                    self.add_b(i, j, prod_lin);
                }
            }
        }
        if (k & 1) != 0 {
            for idx in 0..vp.len() {
                for jdx in (idx + 1)..vp.len() {
                    let (i, j) = (vp[idx], vp[jdx]);
                    for &m in &vq {
                        if m == i || m == j {
                            self.add_b(i, j, 2);
                        } else {
                            self.flip_t3(i, j, m);
                        }
                    }
                }
            }
            for idx in 0..vq.len() {
                for jdx in (idx + 1)..vq.len() {
                    let (i, j) = (vq[idx], vq[jdx]);
                    for &m in &vp {
                        if m == i || m == j {
                            self.add_b(i, j, 2);
                        } else {
                            self.flip_t3(i, j, m);
                        }
                    }
                }
            }
        }
    }

    pub(super) fn apply_ccz(&mut self, p: usize, q: usize, w: usize) {
        let sp = self.s.get(p);
        let sq = self.s.get(q);
        let sw = self.s.get(w);
        let vp = self.support(p);
        let vq = self.support(q);
        let vw = self.support(w);

        let add_mono = |st: &mut Self, xs: [Option<usize>; 3]| {
            let mut uniq = [0usize; 3];
            let mut len = 0usize;
            for v in xs.into_iter().flatten() {
                if !uniq[..len].contains(&v) {
                    uniq[len] = v;
                    len += 1;
                }
            }
            match len {
                0 => st.c = -st.c,
                1 => st.add_a(uniq[0], 4),
                2 => st.add_b(uniq[0], uniq[1], 2),
                3 => st.flip_t3(uniq[0], uniq[1], uniq[2]),
                _ => unreachable!(),
            }
        };

        let mut list_p: Vec<Option<usize>> = Vec::with_capacity(vp.len() + 1);
        if sp {
            list_p.push(None);
        }
        list_p.extend(vp.into_iter().map(Some));

        let mut list_q: Vec<Option<usize>> = Vec::with_capacity(vq.len() + 1);
        if sq {
            list_q.push(None);
        }
        list_q.extend(vq.into_iter().map(Some));

        let mut list_w: Vec<Option<usize>> = Vec::with_capacity(vw.len() + 1);
        if sw {
            list_w.push(None);
        }
        list_w.extend(vw.into_iter().map(Some));

        for &xp in &list_p {
            for &xq in &list_q {
                for &xw in &list_w {
                    add_mono(self, [xp, xq, xw]);
                }
            }
        }
    }

    pub(super) fn apply_var_xor(&mut self, tgt: usize, src: usize) {
        debug_assert_ne!(tgt, src);
        let g_tgt = self.g[tgt].clone();
        self.g[src].xor_with(&g_tgt);

        let a_tgt = self.a[tgt];
        let pair_key = if tgt < src { (tgt, src) } else { (src, tgt) };
        let b_pair = self.b.remove(&pair_key).unwrap_or(0);

        let b_other: Vec<(usize, u8)> = self
            .b
            .iter()
            .filter_map(|(&(i, j), &v)| {
                if i == tgt {
                    Some((j, v))
                } else if j == tgt {
                    Some((i, v))
                } else {
                    None
                }
            })
            .collect();

        let t3_with_tgt: Vec<(usize, usize)> = self
            .t3
            .iter()
            .filter_map(|&(i, j, k)| {
                if i == tgt {
                    Some((j, k))
                } else if j == tgt {
                    Some((i, k))
                } else if k == tgt {
                    Some((i, j))
                } else {
                    None
                }
            })
            .collect();

        if a_tgt != 0 {
            self.add_a(src, a_tgt);
            self.add_b(tgt, src, (4 - (a_tgt & 3)) & 3);
        }

        if b_pair != 0 {
            self.add_a(src, (2 * b_pair) & 7);
            self.add_b(tgt, src, (4 - b_pair) & 3);
        }

        for (j, v) in b_other {
            self.add_b(src, j, v);
            if (v & 1) != 0 {
                self.flip_t3(tgt, src, j);
            }
        }

        for (x, y) in t3_with_tgt {
            if x == src {
                self.add_b(src, y, 2);
            } else if y == src {
                self.add_b(src, x, 2);
            } else {
                self.flip_t3(src, x, y);
            }
        }
    }

    pub(super) fn find_row_dependence(&self) -> Option<Vec<usize>> {
        let r = self.num_vars();
        if r == 0 {
            return None;
        }
        let mut basis: Vec<(usize, BitRow, BitRow)> = Vec::with_capacity(r);
        for i in 0..r {
            let mut vec = self.g[i].clone();
            let mut comb = BitRow::zeros(r);
            comb.set(i);
            for (piv_col, b_vec, b_comb) in &basis {
                if vec.get(*piv_col) {
                    vec.xor_with(b_vec);
                    comb.xor_with(b_comb);
                }
            }
            if let Some(col) = vec.first_one() {
                basis.push((col, vec, comb));
            } else {
                return Some(comb.iter_ones().collect());
            }
        }
        None
    }

    pub(super) fn substitute_and_drop(&mut self, pivot: usize, const_bit: bool, rhs: &[usize]) {
        let g_piv = self.g[pivot].clone();
        if const_bit {
            self.s.xor_with(&g_piv);
        }
        for &j in rhs {
            self.g[j].xor_with(&g_piv);
        }

        let a_piv = self.a[pivot];
        let mut b_piv: Vec<(usize, u8)> = Vec::new();
        let b_keys: Vec<(usize, usize)> = self
            .b
            .keys()
            .copied()
            .filter(|&(i, j)| i == pivot || j == pivot)
            .collect();
        for key in b_keys {
            let val = self.b.remove(&key).unwrap();
            let other = if key.0 == pivot { key.1 } else { key.0 };
            b_piv.push((other, val));
        }

        let mut t3_piv: Vec<(usize, usize)> = Vec::new();
        let t3_keys: Vec<(usize, usize, usize)> = self
            .t3
            .iter()
            .copied()
            .filter(|&(i, j, k)| i == pivot || j == pivot || k == pivot)
            .collect();
        for key in t3_keys {
            self.t3.remove(&key);
            let pair = if key.0 == pivot {
                (key.1, key.2)
            } else if key.1 == pivot {
                (key.0, key.2)
            } else {
                (key.0, key.1)
            };
            t3_piv.push(pair);
        }

        self.add_affine_mod8(const_bit, rhs, a_piv);

        for (other, b_val) in b_piv {
            let k = b_val & 3;
            let sign_rhs: u8 = if const_bit { 3 } else { 1 };
            if const_bit {
                self.add_a(other, (2 * k) & 7);
            }
            let lin_c = (k * sign_rhs) & 3;
            for &j in rhs {
                if j == other {
                    self.add_a(other, (2 * lin_c) & 7);
                } else {
                    self.add_b(other, j, lin_c);
                }
            }
            if (k & 1) != 0 {
                for idx in 0..rhs.len() {
                    for jdx in (idx + 1)..rhs.len() {
                        let (i, j) = (rhs[idx], rhs[jdx]);
                        if other == i || other == j {
                            self.add_b(i, j, 2);
                        } else {
                            self.flip_t3(other, i, j);
                        }
                    }
                }
            }
        }

        for (ux, uy) in t3_piv {
            if const_bit {
                self.add_b(ux, uy, 2);
            }
            for &j in rhs {
                if j == ux || j == uy {
                    self.add_b(ux, uy, 2);
                } else {
                    self.flip_t3(ux, uy, j);
                }
            }
        }

        self.g.remove(pivot);
        self.a.remove(pivot);
        let remap = |idx: usize| if idx > pivot { idx - 1 } else { idx };
        let old_b = std::mem::take(&mut self.b);
        for ((i, j), v) in old_b {
            let (ni, nj) = (remap(i), remap(j));
            self.b.insert(if ni < nj { (ni, nj) } else { (nj, ni) }, v);
        }
        let old_t3 = std::mem::take(&mut self.t3);
        for (i, j, k) in old_t3 {
            let mut arr = [remap(i), remap(j), remap(k)];
            arr.sort_unstable();
            self.t3.insert((arr[0], arr[1], arr[2]));
        }
    }

    pub(super) fn apply_h(
        mut self,
        q: usize,
        max_branches: usize,
        max_cubic_terms: usize,
    ) -> Result<Vec<P3State>> {
        let sq = self.s.get(q);
        let vp = self.support(q);
        let v_new = self.num_vars();

        self.g.push(BitRow::zeros(self.n));
        self.a.push(0);

        if sq {
            self.add_a(v_new, 4);
        }
        for &i in &vp {
            self.add_b(i, v_new, 2);
        }

        self.s.clear(q);
        for row in &mut self.g[..v_new] {
            row.clear(q);
        }
        self.g[v_new].set(q);

        self.eliminate_dependent_vars(max_branches, max_cubic_terms)
    }

    pub(super) fn eliminate_dependent_vars(
        self,
        max_branches: usize,
        max_cubic_terms: usize,
    ) -> Result<Vec<P3State>> {
        let mut queue = vec![self];
        let mut done = Vec::new();

        while let Some(mut st) = queue.pop() {
            if st.c.norm_sqr() < 1e-30 {
                continue;
            }
            if st.t3.len() > max_cubic_terms {
                return Err(cubic_cap_error(max_cubic_terms));
            }
            let mut zero_vars: Vec<usize> =
                (0..st.num_vars()).filter(|&i| st.g[i].is_zero()).collect();
            if zero_vars.is_empty() {
                if let Some(dep) = st.find_row_dependence() {
                    let pivot = dep[0];
                    for &other in &dep[1..] {
                        st.apply_var_xor(other, pivot);
                    }
                    debug_assert!(st.g[pivot].is_zero());
                    zero_vars.push(pivot);
                } else {
                    done.push(st);
                    if done.len() + queue.len() > max_branches {
                        return Err(rank_cap_error(max_branches));
                    }
                    continue;
                }
            }

            let mut chosen = None;
            for &p in &zero_vars {
                let has_cubic = st.t3.iter().any(|&(i, j, k)| i == p || j == p || k == p);
                if has_cubic {
                    continue;
                }
                let ap = st.a[p];
                let all_b_even =
                    st.b.iter()
                        .filter(|&(&(i, j), _)| i == p || j == p)
                        .all(|(_, &v)| (v & 1) == 0);
                if all_b_even && (ap & 1) == 0 {
                    chosen = Some(p);
                    break;
                }
            }

            if let Some(p) = chosen {
                let ap = st.a[p];
                let mut lin_vars: Vec<usize> =
                    st.b.iter()
                        .filter_map(|(&(i, j), &v)| {
                            if v == 2 {
                                if i == p {
                                    Some(j)
                                } else if j == p {
                                    Some(i)
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        })
                        .collect();
                lin_vars.sort_unstable();

                if ap == 0 || ap == 4 {
                    let d0 = ap == 4;
                    st.substitute_and_drop(p, false, &[]);
                    if lin_vars.is_empty() {
                        if d0 {
                            continue;
                        }
                        st.c *= SQRT_2;
                        queue.push(st);
                    } else {
                        let remapped: Vec<usize> = lin_vars
                            .into_iter()
                            .map(|j| if j > p { j - 1 } else { j })
                            .collect();
                        let piv = remapped[0];
                        st.substitute_and_drop(piv, d0, &remapped[1..]);
                        queue.push(st);
                    }
                } else {
                    st.substitute_and_drop(p, false, &[]);
                    let remapped: Vec<usize> = lin_vars
                        .into_iter()
                        .map(|j| if j > p { j - 1 } else { j })
                        .collect();
                    if ap == 2 {
                        st.c *= omega8(1);
                        st.add_affine_mod8(false, &remapped, 6);
                    } else {
                        st.c *= omega8(7);
                        st.add_affine_mod8(false, &remapped, 2);
                    }
                    queue.push(st);
                }
            } else {
                if done.len() + queue.len() + 2 > max_branches {
                    return Err(rank_cap_error(max_branches));
                }
                let p = zero_vars[0];
                let mut b0 = st.clone();
                b0.c *= FRAC_1_SQRT_2;
                b0.substitute_and_drop(p, false, &[]);
                let mut b1 = st;
                b1.c *= FRAC_1_SQRT_2;
                b1.substitute_and_drop(p, true, &[]);
                queue.push(b0);
                queue.push(b1);
            }
        }
        Ok(done)
    }

    pub(super) fn project_z(mut self, q: usize, outcome: bool) -> Option<P3State> {
        let vp = self.support(q);
        if vp.is_empty() {
            if self.s.get(q) == outcome {
                Some(self)
            } else {
                None
            }
        } else {
            let piv = vp[0];
            let const_bit = outcome ^ self.s.get(q);
            self.c *= FRAC_1_SQRT_2;
            self.substitute_and_drop(piv, const_bit, &vp[1..]);
            Some(self)
        }
    }

    pub(super) fn add_to_statevector(&self, sv: &mut [Complex64]) {
        let r = self.num_vars();
        let scale = self.c * 2.0_f64.powf(-0.5 * (r as f64));
        let b_list: Vec<(usize, usize, u8)> =
            self.b.iter().map(|(&(i, j), &v)| (i, j, v)).collect();
        let t3_list: Vec<(usize, usize, usize)> = self.t3.iter().copied().collect();
        for mask in 0usize..(1usize << r) {
            let mut phase: u8 = 0;
            for i in 0..r {
                if (mask >> i) & 1 != 0 {
                    phase = (phase + self.a[i]) & 7;
                }
            }
            for &(i, j, v) in &b_list {
                if ((mask >> i) & 1 != 0) && ((mask >> j) & 1 != 0) {
                    phase = (phase + 2 * v) & 7;
                }
            }
            for &(i, j, k) in &t3_list {
                if ((mask >> i) & 1 != 0) && ((mask >> j) & 1 != 0) && ((mask >> k) & 1 != 0) {
                    phase = (phase + 4) & 7;
                }
            }
            let mut idx = 0usize;
            for q in 0..self.n {
                let mut bit = self.s.get(q);
                for i in 0..r {
                    if ((mask >> i) & 1 != 0) && self.g[i].get(q) {
                        bit = !bit;
                    }
                }
                if bit {
                    idx |= 1usize << q;
                }
            }
            sv[idx] += scale * omega8(phase);
        }
    }
}

pub(super) fn rank_cap_error(max_rank: usize) -> PrismError {
    PrismError::BackendUnsupported {
        backend: "CubicPhase".into(),
        operation: format!("cubic branch rank exceeded cap {max_rank}"),
    }
}

pub(super) fn cubic_cap_error(max_cubic_terms: usize) -> PrismError {
    PrismError::BackendUnsupported {
        backend: "CubicPhase".into(),
        operation: format!("sparse cubic term count exceeded cap {max_cubic_terms}"),
    }
}

pub(super) fn duplicate_qubit_error(op: &str, q: usize) -> PrismError {
    PrismError::InvalidParameter {
        message: format!("{op} requires distinct qubits (duplicate qubit {q})"),
    }
}

pub(super) fn arity_error(gate: &str, expected: usize, got: usize) -> PrismError {
    PrismError::GateArity {
        gate: gate.into(),
        expected,
        got,
    }
}

pub(super) fn compact_branches(branches: &mut Vec<P3State>) {
    if branches.len() <= 1 {
        branches.retain(|br| br.c.norm_sqr() >= 1e-28);
        return;
    }
    let mut out: Vec<P3State> = Vec::with_capacity(branches.len());
    'outer: for br in branches.drain(..) {
        if br.c.norm_sqr() < 1e-28 {
            continue;
        }
        for dst in &mut out {
            if dst.s == br.s && dst.g == br.g && dst.a == br.a && dst.b == br.b && dst.t3 == br.t3 {
                dst.c += br.c;
                continue 'outer;
            }
        }
        out.push(br);
    }
    out.retain(|br| br.c.norm_sqr() >= 1e-28);
    *branches = out;
}
