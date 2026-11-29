//! Transmon sites and the device that couples them.

/// One transmon site, a Duffing oscillator with energies `frequency * n + anharmonicity
/// * n (n - 1) / 2` in Hz, truncated to `levels`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Transmon {
    /// The 0 to 1 transition frequency in Hz; also the default carrier of the site's drive
    /// line.
    pub frequency: f64,
    /// `f12 - f01` in Hz, negative for a transmon.
    pub anharmonicity: f64,
    pub levels: usize,
}

/// One to three [`Transmon`] sites with exchange couplings and one drive line per site.
///
/// The device basis is mixed radix with site 0 the least significant digit, the order a
/// [`Circuit`](crate::Circuit) gives qubits: basis index `n0 + d0 * (n1 + d1 * n2)` for
/// levels `n_j` and per-site dimensions `d_j`.
///
/// # Panics
///
/// [`Device::couple`] and [`Device::relaxation`] panic on a site index past the last site;
/// [`Device::couple`] also panics on a pair naming one site twice.
#[derive(Debug, Clone, PartialEq)]
pub struct Device {
    sites: Vec<Transmon>,
    couplings: Vec<(usize, usize, f64)>,
    relaxation: Vec<Option<(f64, f64)>>,
}

impl Device {
    pub fn new(sites: impl IntoIterator<Item = Transmon>) -> Self {
        let sites: Vec<Transmon> = sites.into_iter().collect();
        let relaxation = vec![None; sites.len()];
        Device {
            sites,
            couplings: Vec::new(),
            relaxation,
        }
    }

    /// Add the exchange coupling `g (a_a^dagger a_b + a_b^dagger a_a)`, `g` in Hz.
    pub fn couple(mut self, a: usize, b: usize, g: f64) -> Self {
        let sites = self.sites.len();
        assert!(
            a < sites && b < sites,
            "coupling ({a}, {b}) names a site past the last of {sites}"
        );
        assert_ne!(a, b, "a coupling needs two distinct sites, got ({a}, {a})");
        self.couplings.push((a, b, g));
        self
    }

    /// Set amplitude damping time `t1` and coherence time `t2` in seconds on `site`
    /// (`0 < t2 <= 2 t1`).
    pub fn relaxation(mut self, site: usize, t1: f64, t2: f64) -> Self {
        let sites = self.sites.len();
        assert!(
            site < sites,
            "relaxation names site {site} past the last of {sites}"
        );
        self.relaxation[site] = Some((t1, t2));
        self
    }

    pub fn sites(&self) -> &[Transmon] {
        &self.sites
    }

    /// Product of the per-site levels, the length of a state [`evolve`](super::evolve)
    /// takes.
    pub fn dimension(&self) -> usize {
        self.sites
            .iter()
            .fold(1usize, |dim, site| dim.saturating_mul(site.levels))
    }

    pub(super) fn couplings(&self) -> &[(usize, usize, f64)] {
        &self.couplings
    }

    pub(super) fn relaxations(&self) -> &[Option<(f64, f64)>] {
        &self.relaxation
    }

    pub(super) fn has_relaxation(&self) -> bool {
        self.relaxation.iter().any(Option::is_some)
    }

    /// Basis index step of one level on each site.
    pub(super) fn strides(&self) -> Vec<usize> {
        self.sites
            .iter()
            .scan(1usize, |stride, site| {
                let current = *stride;
                *stride *= site.levels;
                Some(current)
            })
            .collect()
    }

    /// Device basis index for each computational state in [`Gate::unitary`](crate::Gate::unitary)
    /// packing (site 0 the most significant bit).
    pub(super) fn computational_indices(&self) -> Vec<usize> {
        let sites = self.sites.len();
        let strides = self.strides();
        (0..1usize << sites)
            .map(|packed| {
                (0..sites)
                    .filter(|&site| (packed >> (sites - 1 - site)) & 1 == 1)
                    .map(|site| strides[site])
                    .sum()
            })
            .collect()
    }
}
