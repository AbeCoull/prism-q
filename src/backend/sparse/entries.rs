//! Storage for the nonzero amplitudes of a sparse state: a hash map, or a flat list
//! that gates relabel in place.

use std::mem;
use std::sync::{Mutex, OnceLock, PoisonError};

#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};

use num_complex::Complex64;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::MIN_STATES_FOR_PAR_BRANCH;
#[cfg(feature = "parallel")]
use super::MIN_STATES_FOR_PAR_INPLACE;
use super::key::BasisKey;
#[cfg(feature = "parallel")]
use crate::backend::{MIN_PAR_ELEMS, serial_kernels};
use crate::hash::FxHashMap;

type EntryMap<K> = FxHashMap<K, Complex64>;

/// Floor for passes over the flat list. One thread takes 0.2 to 0.9 ns an entry there,
/// and handing the pass to workers costs about 20 us.
#[cfg(feature = "parallel")]
pub(super) const MIN_ENTRIES_FOR_PAR_LIST: usize = 65_536;

/// Entries per partial sum of [`EntryStore::norm_sqr`].
const NORM_CHUNK: usize = 4_096;

enum Form<K> {
    Map(EntryMap<K>),
    /// Distinct keys in no particular order, plus the map a lookup built from them.
    Flat {
        list: Vec<(K, Complex64)>,
        index: OnceLock<EntryMap<K>>,
    },
}

/// Nonzero amplitudes keyed by basis state, each key held once.
///
/// Every write goes through a method that drops or promotes the lookup index, so no
/// reader sees a map older than the list.
pub(super) struct EntryStore<K: BasisKey> {
    form: Form<K>,
    spare_list: Vec<(K, Complex64)>,
    /// Emptied maps kept for their allocation. Behind a lock because a query fills the
    /// index through a shared reference.
    spare_maps: Mutex<Vec<EntryMap<K>>>,
    #[cfg(test)]
    map_builds: AtomicUsize,
}

impl<K: BasisKey> EntryStore<K> {
    /// The caller guarantees distinct keys.
    pub(super) fn from_list(list: Vec<(K, Complex64)>) -> Self {
        Self::from_form(Form::Flat {
            list,
            index: OnceLock::new(),
        })
    }

    fn from_form(form: Form<K>) -> Self {
        Self {
            form,
            spare_list: Vec::new(),
            spare_maps: Mutex::new(Vec::new()),
            #[cfg(test)]
            map_builds: AtomicUsize::new(0),
        }
    }

    /// Copy of the entries without the spare allocations.
    pub(super) fn clone_entries(&self) -> Self {
        match &self.form {
            Form::Map(map) => Self::from_form(Form::Map(map.clone())),
            Form::Flat { list, .. } => Self::from_list(list.clone()),
        }
    }

    pub(super) fn set_single(&mut self, key: K, amp: Complex64) {
        self.replace_list(|list| list.push((key, amp)));
    }

    #[inline(always)]
    pub(super) fn len(&self) -> usize {
        match &self.form {
            Form::Map(map) => map.len(),
            Form::Flat { list, .. } => list.len(),
        }
    }

    /// Slots allocated for live entries, `(map, list)`.
    pub(super) fn capacities(&self) -> (usize, usize) {
        match &self.form {
            Form::Map(map) => (map.capacity(), 0),
            Form::Flat { list, index } => {
                (index.get().map_or(0, EntryMap::capacity), list.capacity())
            }
        }
    }

    #[inline(always)]
    pub(super) fn for_each(&self, mut f: impl FnMut(&K, Complex64)) {
        match &self.form {
            Form::Map(map) => map.iter().for_each(|(key, &amp)| f(key, amp)),
            Form::Flat { list, .. } => list.iter().for_each(|(key, amp)| f(key, *amp)),
        }
    }

    #[cfg(feature = "parallel")]
    pub(super) fn par_fold<T: Send>(
        &self,
        identity: impl Fn() -> T + Send + Sync,
        fold: impl Fn(T, &K, Complex64) -> T + Send + Sync,
        reduce: impl Fn(T, T) -> T + Send + Sync,
    ) -> T {
        match &self.form {
            Form::Map(map) => map
                .par_iter()
                .fold(&identity, |acc, (key, &amp)| fold(acc, key, amp))
                .reduce(&identity, &reduce),
            Form::Flat { list, .. } => list
                .par_iter()
                .fold(&identity, |acc, (key, amp)| fold(acc, key, *amp))
                .reduce(&identity, &reduce),
        }
    }

    #[cfg(feature = "parallel")]
    pub(super) fn par_map<T: Send>(&self, f: impl Fn(&K, Complex64) -> T + Send + Sync) -> Vec<T> {
        match &self.form {
            Form::Map(map) => map.par_iter().map(|(key, &amp)| f(key, amp)).collect(),
            Form::Flat { list, .. } => list.par_iter().map(|(key, amp)| f(key, *amp)).collect(),
        }
    }

    /// Squared norm. The flat form adds partial sums over fixed chunks in list order,
    /// serial or parallel, so the thread count does not reach the result.
    pub(super) fn norm_sqr(&self) -> f64 {
        match &self.form {
            Form::Map(map) => map.values().map(Complex64::norm_sqr).sum(),
            Form::Flat { list, .. } => {
                #[cfg(feature = "parallel")]
                if list.len() >= MIN_ENTRIES_FOR_PAR_LIST && !serial_kernels() {
                    let partial: Vec<f64> =
                        list.par_chunks(NORM_CHUNK).map(chunk_norm_sqr).collect();
                    return partial.iter().sum();
                }
                list.chunks(NORM_CHUNK).map(chunk_norm_sqr).sum()
            }
        }
    }

    /// Map view for point queries. The flat form builds it on the first call and keeps
    /// it until the next write.
    pub(super) fn lookup(&self) -> &EntryMap<K> {
        match &self.form {
            Form::Map(map) => map,
            Form::Flat { list, index } => index.get_or_init(|| {
                let mut map = self.take_spare_map();
                map.extend(list.iter().cloned());
                self.count_map_build();
                map
            }),
        }
    }

    /// Scale amplitudes in place; the form is unchanged unless an index exists.
    #[inline(always)]
    pub(super) fn scale_each(&mut self, f: impl Fn(&K, &mut Complex64) + Send + Sync) {
        self.promote_index();
        match &mut self.form {
            Form::Map(map) => {
                #[cfg(feature = "parallel")]
                if map.len() >= MIN_STATES_FOR_PAR_INPLACE && !serial_kernels() {
                    map.par_iter_mut().for_each(|(key, amp)| f(key, amp));
                    return;
                }
                map.iter_mut().for_each(|(key, amp)| f(key, amp));
            }
            Form::Flat { list, .. } => update_list(list, |(key, amp)| f(key, amp)),
        }
    }

    /// Rewrite keys through an injective `f`, leaving the flat form.
    #[inline(always)]
    pub(super) fn relabel(&mut self, f: impl Fn(&mut K, &mut Complex64) + Send + Sync) {
        update_list(self.flat_list(), |(key, amp)| f(key, amp));
    }

    #[inline(always)]
    pub(super) fn retain(&mut self, mut f: impl FnMut(&K, &mut Complex64) -> bool) {
        self.promote_index();
        match &mut self.form {
            Form::Map(map) => map.retain(|key, amp| f(key, amp)),
            Form::Flat { list, .. } => list.retain_mut(|(key, amp)| f(key, amp)),
        }
    }

    /// [`Self::retain`] and [`Self::relabel`] in one pass; `f` is injective on the
    /// entries it keeps.
    #[inline(always)]
    pub(super) fn retain_relabel(&mut self, mut f: impl FnMut(&mut K, &mut Complex64) -> bool) {
        self.flat_list().retain_mut(|(key, amp)| f(key, amp));
    }

    /// Replace the state with the map `emit` accumulates, visiting every entry once.
    /// `capacity` is reserved up front.
    #[inline(always)]
    pub(super) fn merge(
        &mut self,
        capacity: usize,
        emit: impl Fn(&K, Complex64, &mut EntryMap<K>),
    ) {
        let old_len = self.len();
        let mut out = self.take_spare_map();
        out.reserve(capacity);
        self.for_each(|key, amp| emit(key, amp, &mut out));
        self.count_map_build();
        let old = mem::replace(&mut self.form, Form::Map(out));
        self.recycle_form(old, old_len);
    }

    /// Replace the state with `total_len` entries from `chunks`, whose keys are distinct
    /// across all of them.
    #[cfg(feature = "parallel")]
    pub(super) fn replace_with_chunks(
        &mut self,
        total_len: usize,
        chunks: impl Iterator<Item = Vec<(K, Complex64)>>,
    ) {
        self.replace_list(|list| {
            list.reserve(total_len);
            for mut chunk in chunks {
                list.append(&mut chunk);
            }
        });
    }

    fn replace_list(&mut self, fill: impl FnOnce(&mut Vec<(K, Complex64)>)) {
        let old_len = self.len();
        let mut list = match &mut self.form {
            Form::Map(_) => mem::take(&mut self.spare_list),
            Form::Flat { list, .. } => mem::take(list),
        };
        list.clear();
        fill(&mut list);
        let flat = Form::Flat {
            list,
            index: OnceLock::new(),
        };
        let old = mem::replace(&mut self.form, flat);
        self.recycle_form(old, old_len);
    }

    /// The entries in flat form with the index dropped.
    fn flat_list(&mut self) -> &mut Vec<(K, Complex64)> {
        match &mut self.form {
            Form::Map(map) => {
                let mut map = mem::take(map);
                let len = map.len();
                let mut list = mem::take(&mut self.spare_list);
                list.extend(map.drain());
                self.form = Form::Flat {
                    list,
                    index: OnceLock::new(),
                };
                self.recycle_map(map, len);
            }
            Form::Flat { list, index } => {
                if let Some(map) = index.take() {
                    let len = list.len();
                    self.recycle_map(map, len);
                }
            }
        }
        match &mut self.form {
            Form::Flat { list, .. } => list,
            Form::Map(_) => unreachable!("the arm above leaves the flat form"),
        }
    }

    /// Make a lookup index the primary form, so queries between diagonal gates and
    /// measurements reuse one map.
    #[inline(always)]
    fn promote_index(&mut self) {
        if let Form::Flat { list, index } = &mut self.form
            && let Some(map) = index.take()
        {
            list.clear();
            self.spare_list = mem::take(list);
            self.form = Form::Map(map);
        }
    }

    fn take_spare_map(&self) -> EntryMap<K> {
        self.spare_maps
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop()
            .unwrap_or_default()
    }

    fn recycle_form(&mut self, old: Form<K>, len: usize) {
        match old {
            Form::Map(map) => self.recycle_map(map, len),
            Form::Flat { mut list, index } => {
                if list.capacity() > self.spare_list.capacity() {
                    list.clear();
                    self.spare_list = list;
                }
                if let Some(map) = index.into_inner() {
                    self.recycle_map(map, len);
                }
            }
        }
    }

    /// Clear `map` and keep it for the next merge or lookup. From the parallel branch
    /// floor it replaces the maps already kept, so a large state of `len` entries holds
    /// at most one spare.
    fn recycle_map(&mut self, mut map: EntryMap<K>, len: usize) {
        map.clear();
        let spares = self
            .spare_maps
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner);
        if len >= MIN_STATES_FOR_PAR_BRANCH {
            spares.clear();
        }
        spares.push(map);
    }

    #[inline(always)]
    fn count_map_build(&self) {
        #[cfg(test)]
        self.map_builds.fetch_add(1, Ordering::Relaxed);
    }

    #[cfg(test)]
    pub(super) fn map_builds(&self) -> usize {
        self.map_builds.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(super) fn is_flat(&self) -> bool {
        matches!(self.form, Form::Flat { .. })
    }

    #[cfg(test)]
    pub(super) fn insert(&mut self, key: K, amp: Complex64) {
        assert!(!self.lookup().contains_key(&key), "keys must stay distinct");
        self.flat_list().push((key, amp));
    }
}

fn chunk_norm_sqr<K>(chunk: &[(K, Complex64)]) -> f64 {
    chunk.iter().map(|(_, amp)| amp.norm_sqr()).sum()
}

#[inline(always)]
fn update_list<K: BasisKey>(
    list: &mut [(K, Complex64)],
    f: impl Fn(&mut (K, Complex64)) + Send + Sync,
) {
    #[cfg(feature = "parallel")]
    if list.len() >= MIN_ENTRIES_FOR_PAR_LIST && !serial_kernels() {
        list.par_iter_mut().with_min_len(MIN_PAR_ELEMS).for_each(f);
        return;
    }
    list.iter_mut().for_each(f);
}
