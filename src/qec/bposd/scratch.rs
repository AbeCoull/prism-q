//! Reusable per-shot BP, OSD, LSD, and SIMD scratch buffers.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use super::{BpMethod, BpOsdDecoder, MIN_NNZ_FOR_LAYERED_BP};

/// Reusable per-shot BP and OSD/LSD buffers, sized once from the decoder.
pub(crate) struct BpOsdScratch {
    pub(super) syndrome: Vec<u8>,
    pub(super) v2c: Vec<f64>,
    pub(super) c2v: Vec<f64>,
    pub(super) partial: Vec<f64>,
    pub(super) posterior_f32: Vec<f32>,
    pub(super) c2v_f32: Vec<f32>,
    pub(super) q_buf_f32: Vec<f32>,
    pub(super) relay_mem_f32: Vec<f32>,
    pub(super) relay_mem: Vec<f64>,
    pub(super) posterior: Vec<f64>,
    pub(super) solution: Vec<u8>,
    pub(super) order: Vec<u32>,
    pub(super) rows: Vec<u32>,
    pub(super) row_local: Vec<u32>,
    pub(super) row_mark: Vec<u64>,
    pub(super) row_stamp: u64,
    pub(super) stride: usize,
    pub(super) transform: Vec<u64>,
    pub(super) reduced: Vec<u64>,
    pub(super) touched: Vec<u64>,
    pub(super) pivot_position: Vec<u32>,
    pub(super) is_pivot: Vec<bool>,
    pub(super) free: Vec<u32>,
    pub(super) base: Vec<u64>,
    pub(super) trial: Vec<u64>,
    pub(super) columns: Vec<u64>,
    pub(super) lsd_parent: Vec<u32>,
    pub(super) lsd_checks: Vec<Vec<u32>>,
    pub(super) lsd_rem: Vec<Vec<u32>>,
    pub(super) lsd_has_defect: Vec<bool>,
    pub(super) lsd_basis: Vec<Vec<u32>>,
    pub(super) lsd_col_rank: Vec<u32>,
    pub(super) lsd_consumed: Vec<bool>,
    pub(super) lsd_in_heap: Vec<bool>,
    pub(super) lsd_heap: BinaryHeap<Reverse<(u32, u32)>>,
    pub(super) lsd_absorbed_valid: Vec<u32>,
    pub(super) lsd_vec: Vec<u32>,
    pub(super) lsd_tmp: Vec<u32>,
    pub(super) lsd_col_mark: Vec<u64>,
    pub(super) lsd_col_stamp: u64,
}

impl BpOsdScratch {
    pub(super) fn use_all_rows(&mut self) {
        self.rows.clear();
        for (check, local) in self.row_local.iter_mut().enumerate() {
            *local = check as u32;
            self.rows.push(check as u32);
        }
    }

    pub(super) fn ensure_lsd(&mut self, rows: usize, cols: usize) {
        if self.lsd_parent.len() == rows && self.lsd_col_mark.len() == cols {
            return;
        }
        self.lsd_parent = vec![0; rows];
        self.lsd_checks = (0..rows).map(|_| Vec::with_capacity(4)).collect();
        self.lsd_rem = (0..rows).map(|_| Vec::with_capacity(4)).collect();
        self.lsd_has_defect = vec![false; rows];
        self.lsd_basis = (0..rows).map(|_| Vec::new()).collect();
        self.lsd_col_rank = vec![0; cols];
        self.lsd_consumed = vec![false; cols];
        self.lsd_in_heap = vec![false; cols];
        self.lsd_heap = BinaryHeap::with_capacity(cols.min(256));
        self.lsd_absorbed_valid = Vec::with_capacity(16);
        self.lsd_vec = Vec::with_capacity(16);
        self.lsd_tmp = Vec::with_capacity(16);
        self.lsd_col_mark = vec![0; cols];
        self.lsd_col_stamp = 0;
    }

    pub(super) fn new(decoder: &BpOsdDecoder) -> Self {
        let rows = decoder.num_detectors;
        let columns = decoder.num_columns;
        let nnz = decoder.slot_column.len();
        let row_words = rows.div_ceil(64).max(1);
        let rank_words = rows.min(columns).div_ceil(64);
        let layered_f32 = matches!(decoder.options.bp_method, BpMethod::MinSum { .. })
            && nnz >= MIN_NNZ_FOR_LAYERED_BP;
        Self {
            syndrome: vec![0; rows],
            v2c: if layered_f32 {
                Vec::new()
            } else {
                vec![0.0; nnz]
            },
            c2v: if layered_f32 {
                Vec::new()
            } else {
                vec![0.0; nnz]
            },
            partial: if layered_f32 {
                Vec::new()
            } else {
                vec![0.0; decoder.max_check_degree]
            },
            posterior_f32: if layered_f32 {
                vec![0.0; columns]
            } else {
                Vec::new()
            },
            c2v_f32: if layered_f32 {
                vec![0.0; nnz]
            } else {
                Vec::new()
            },
            q_buf_f32: if layered_f32 {
                vec![0.0; decoder.max_check_degree]
            } else {
                Vec::new()
            },
            relay_mem_f32: if layered_f32 && decoder.relay_legs > 0 {
                vec![0.0; columns]
            } else {
                Vec::new()
            },
            relay_mem: if !layered_f32 && decoder.relay_legs > 0 {
                vec![0.0; columns]
            } else {
                Vec::new()
            },
            posterior: vec![0.0; columns],
            solution: vec![0; columns],
            order: vec![0; columns],
            rows: Vec::with_capacity(rows),
            row_local: vec![0; rows],
            row_mark: vec![0; rows],
            row_stamp: 0,
            stride: row_words,
            transform: vec![0; rows.min(columns) * row_words],
            reduced: vec![0; row_words],
            touched: vec![0; row_words],
            pivot_position: vec![0; rows.min(columns)],
            is_pivot: vec![false; columns],
            free: Vec::with_capacity(columns),
            base: vec![0; row_words],
            trial: vec![0; rank_words],
            columns: vec![0; columns * rank_words],
            lsd_parent: Vec::new(),
            lsd_checks: Vec::new(),
            lsd_rem: Vec::new(),
            lsd_has_defect: Vec::new(),
            lsd_basis: Vec::new(),
            lsd_col_rank: Vec::new(),
            lsd_consumed: Vec::new(),
            lsd_in_heap: Vec::new(),
            lsd_heap: BinaryHeap::new(),
            lsd_absorbed_valid: Vec::new(),
            lsd_vec: Vec::new(),
            lsd_tmp: Vec::new(),
            lsd_col_mark: Vec::new(),
            lsd_col_stamp: 0,
        }
    }
}

/// Reusable scratch buffers for AVX2 layered `f32` BP.
pub(super) struct BpOsdSimdScratch {
    #[cfg(target_arch = "x86_64")]
    pub(super) posterior: Vec<[f32; 8]>,
    #[cfg(target_arch = "x86_64")]
    pub(super) c2v: Vec<[f32; 8]>,
    #[cfg(target_arch = "x86_64")]
    pub(super) q_buf: Vec<[f32; 8]>,
    #[cfg(target_arch = "x86_64")]
    pub(super) relay_mem: Vec<[f32; 8]>,
    #[cfg(target_arch = "x86_64")]
    pub(super) relay_base_prior: Vec<[f32; 8]>,
    #[cfg(target_arch = "x86_64")]
    pub(super) syndrome_mask: Vec<u8>,
    #[cfg(target_arch = "x86_64")]
    pub(super) saved_posterior: Vec<f32>,
}

#[cfg(target_arch = "x86_64")]
impl BpOsdSimdScratch {
    pub(super) fn new(decoder: &BpOsdDecoder) -> Self {
        let columns = decoder.num_columns;
        let nnz = decoder.slot_column.len();
        let relay = decoder.relay_legs > 0;
        Self {
            posterior: vec![[0.0; 8]; columns],
            c2v: vec![[0.0; 8]; nnz],
            q_buf: vec![[0.0; 8]; decoder.max_check_degree],
            relay_mem: if relay {
                vec![[0.0; 8]; columns]
            } else {
                Vec::new()
            },
            relay_base_prior: if relay {
                vec![[0.0; 8]; columns]
            } else {
                Vec::new()
            },
            syndrome_mask: vec![0; decoder.num_detectors],
            saved_posterior: vec![0.0; 8 * columns],
        }
    }
}
