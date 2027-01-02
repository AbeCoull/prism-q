//! Storage for the nonzero amplitudes of a sparse state.

use std::mem;

use num_complex::Complex64;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[cfg(feature = "parallel")]
use super::MIN_STATES_FOR_PAR_INPLACE;
use super::key::BasisKey;
use crate::hash::FxHashMap;

pub(super) type EntryMap<K> = FxHashMap<K, Complex64>;

/// Nonzero amplitudes keyed by basis state.
///
/// A write that moves amplitudes fills the spare map and swaps it in, so both keep
/// their allocations.
pub(super) struct EntryStore<K: BasisKey> {
    map: EntryMap<K>,
    spare: EntryMap<K>,
}

impl<K: BasisKey> EntryStore<K> {
    pub(super) fn from_map(map: EntryMap<K>) -> Self {
        Self {
            map,
            spare: EntryMap::default(),
        }
    }

    /// Copy of the entries without the spare allocation.
    pub(super) fn clone_entries(&self) -> Self {
        Self::from_map(self.map.clone())
    }

    pub(super) fn set_single(&mut self, key: K, amp: Complex64) {
        self.map.clear();
        self.map.insert(key, amp);
    }

    #[inline(always)]
    pub(super) fn len(&self) -> usize {
        self.map.len()
    }

    pub(super) fn capacity(&self) -> usize {
        self.map.capacity()
    }

    /// Map view for point queries.
    #[inline(always)]
    pub(super) fn lookup(&self) -> &EntryMap<K> {
        &self.map
    }

    #[inline(always)]
    pub(super) fn for_each(&self, mut f: impl FnMut(&K, Complex64)) {
        self.map.iter().for_each(|(key, &amp)| f(key, amp));
    }

    #[cfg(feature = "parallel")]
    pub(super) fn par_fold<T: Send>(
        &self,
        identity: impl Fn() -> T + Send + Sync,
        fold: impl Fn(T, &K, Complex64) -> T + Send + Sync,
        reduce: impl Fn(T, T) -> T + Send + Sync,
    ) -> T {
        self.map
            .par_iter()
            .fold(&identity, |acc, (key, &amp)| fold(acc, key, amp))
            .reduce(&identity, &reduce)
    }

    #[cfg(feature = "parallel")]
    pub(super) fn par_map<T: Send>(&self, f: impl Fn(&K, Complex64) -> T + Send + Sync) -> Vec<T> {
        self.map.par_iter().map(|(key, &amp)| f(key, amp)).collect()
    }

    /// Squared norm, summed in order on one thread.
    pub(super) fn norm_sqr(&self) -> f64 {
        self.map.values().map(Complex64::norm_sqr).sum()
    }

    /// Update amplitudes in place.
    #[inline(always)]
    pub(super) fn scale_each(&mut self, f: impl Fn(&K, &mut Complex64) + Send + Sync) {
        #[cfg(feature = "parallel")]
        if self.map.len() >= MIN_STATES_FOR_PAR_INPLACE {
            self.map.par_iter_mut().for_each(|(key, amp)| f(key, amp));
            return;
        }
        self.map.iter_mut().for_each(|(key, amp)| f(key, amp));
    }

    /// Rewrite keys through an injective `f`.
    #[inline(always)]
    pub(super) fn relabel(&mut self, f: impl Fn(&mut K, &mut Complex64)) {
        if self.map.len() == 1 {
            if let Some((key, amp)) = self.map.iter_mut().next() {
                let mut moved = key.clone();
                f(&mut moved, amp);
                if moved != *key {
                    let amp = *amp;
                    self.map.clear();
                    self.map.insert(moved, amp);
                }
            }
            return;
        }
        self.spare.clear();
        self.spare
            .extend(self.map.drain().map(|(mut key, mut amp)| {
                f(&mut key, &mut amp);
                (key, amp)
            }));
        mem::swap(&mut self.map, &mut self.spare);
    }

    #[inline(always)]
    pub(super) fn retain(&mut self, mut f: impl FnMut(&K, &mut Complex64) -> bool) {
        self.map.retain(|key, amp| f(key, amp));
    }

    /// [`Self::retain`] and [`Self::relabel`] in one pass; `f` is injective on the
    /// entries it keeps.
    #[inline(always)]
    pub(super) fn retain_relabel(&mut self, mut f: impl FnMut(&mut K, &mut Complex64) -> bool) {
        self.spare.clear();
        self.spare.extend(
            self.map
                .drain()
                .filter_map(|(mut key, mut amp)| f(&mut key, &mut amp).then_some((key, amp))),
        );
        mem::swap(&mut self.map, &mut self.spare);
    }

    /// Replace the state with the map `emit` accumulates, visiting every entry once.
    /// `capacity` is reserved up front.
    #[inline(always)]
    pub(super) fn merge(
        &mut self,
        capacity: usize,
        emit: impl Fn(&K, Complex64, &mut EntryMap<K>),
    ) {
        self.spare.clear();
        self.spare.reserve(capacity);
        for (key, &amp) in &self.map {
            emit(key, amp, &mut self.spare);
        }
        mem::swap(&mut self.map, &mut self.spare);
    }

    /// Replace the state with `total_len` entries from `chunks`, whose keys are distinct
    /// across all of them.
    #[cfg(feature = "parallel")]
    pub(super) fn replace_with_chunks(
        &mut self,
        total_len: usize,
        chunks: impl Iterator<Item = Vec<(K, Complex64)>>,
    ) {
        self.spare.clear();
        self.spare.reserve(total_len);
        for chunk in chunks {
            self.spare.extend(chunk);
        }
        mem::swap(&mut self.map, &mut self.spare);
    }

    #[cfg(test)]
    pub(super) fn insert(&mut self, key: K, amp: Complex64) {
        let previous = self.map.insert(key, amp);
        assert!(previous.is_none(), "keys must stay distinct");
    }
}
