use super::*;
use crate::backend::statevector::StatevectorBackend;

// The sweep with the zero-skipping loops alone, as the reference for faer sites.
fn reference_inner_product(bra: &MpsBackend, ket: &MpsBackend) -> Complex64 {
    let mut env = vec![ONE];
    for (a, b) in bra.sites.iter().zip(&ket.sites) {
        let (br_a, bl_b, br_b) = (a.bond_right, b.bond_left, b.bond_right);
        let mut tmp = vec![ZERO; bl_b * 2 * br_a];
        for alpha in 0..a.bond_left {
            for j in 0..2 {
                for alpha_p in 0..br_a {
                    let a_val = a.data[a.idx(alpha, j, alpha_p)].conj();
                    if a_val == ZERO {
                        continue;
                    }
                    for beta in 0..bl_b {
                        tmp[beta * (2 * br_a) + j * br_a + alpha_p] +=
                            a_val * env[alpha * bl_b + beta];
                    }
                }
            }
        }
        let mut next = vec![ZERO; br_a * br_b];
        for beta in 0..bl_b {
            for j in 0..2 {
                for beta_p in 0..br_b {
                    let b_val = b.data[b.idx(beta, j, beta_p)];
                    if b_val == ZERO {
                        continue;
                    }
                    for alpha_p in 0..br_a {
                        next[alpha_p * br_b + beta_p] +=
                            tmp[beta * (2 * br_a) + j * br_a + alpha_p] * b_val;
                    }
                }
            }
        }
        env = next;
    }
    env[0]
}

fn random_tensor(rng: &mut ChaCha8Rng, bond_left: usize, bond_right: usize) -> SiteTensor {
    SiteTensor {
        bond_left,
        bond_right,
        data: (0..bond_left * 2 * bond_right)
            .map(|_| Complex64::new(rng.random::<f64>() - 0.5, rng.random::<f64>() - 0.5))
            .collect(),
    }
}

fn random_chain(rng: &mut ChaCha8Rng, bonds: &[usize]) -> MpsBackend {
    let n = bonds.len() + 1;
    let mut b = MpsBackend::new(42, 1024);
    b.init(n, 0).unwrap();
    b.sites = (0..n)
        .map(|s| {
            let left = if s == 0 { 1 } else { bonds[s - 1] };
            let right = if s == n - 1 { 1 } else { bonds[s] };
            random_tensor(rng, left, right)
        })
        .collect();
    b.center = None;
    b
}

// The scratch pair is shared across every overlap, so a stale window from a wider
// chain would show in a narrower one.
#[test]
fn inner_products_match_the_reference_loops_at_unequal_bonds() {
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let (mut tmp, mut next) = (Vec::new(), Vec::new());
    let mut check = |bra: &MpsBackend, ket: &MpsBackend, label: &str| {
        let got = bra
            .inner_product_with_scratch(ket, &mut tmp, &mut next)
            .unwrap();
        let want = reference_inner_product(bra, ket);
        assert!(
            (got - want).norm() <= 1e-12 * want.norm(),
            "{label}: {got} against {want}"
        );
    };
    for n in 2..=12 {
        for round in 0..4 {
            let mut bonds = || -> Vec<usize> {
                (1..n)
                    .map(|_| {
                        let top = 1usize << rng.random_range(0..7u32);
                        rng.random_range(top.div_ceil(2)..=top)
                    })
                    .collect()
            };
            let (bra_bonds, ket_bonds) = (bonds(), bonds());
            let bra = random_chain(&mut rng, &bra_bonds);
            let ket = random_chain(&mut rng, &ket_bonds);
            check(&bra, &ket, &format!("n={n} round={round}"));
        }
    }
    for (bra_bond, ket_bond) in [(64, 64), (64, 1), (1, 64), (64, 17), (32, 64), (1, 1)] {
        let bra = random_chain(&mut rng, &[bra_bond; 5]);
        let ket = random_chain(&mut rng, &[ket_bond; 5]);
        check(&bra, &ket, &format!("bonds {bra_bond} and {ket_bond}"));
        check(&bra, &bra, &format!("bond {bra_bond} norm"));
    }
    // Sites with zeros keep the loop, so dense against sparse mixes the two.
    for (bond, spacing) in [(2, 2), (7, 2), (16, 2), (64, 2), (7, 9), (20, 9), (64, 9)] {
        let mut chains = [(); 2].map(|()| random_chain(&mut rng, &[bond; 5]));
        for site in chains.iter_mut().flat_map(|chain| &mut chain.sites) {
            let (bl, br) = (site.bond_left, site.bond_right);
            for alpha in 0..bl {
                for i in 0..2 {
                    for beta in 0..br {
                        if (alpha + i + beta) % spacing != 0 {
                            let at = site.idx(alpha, i, beta);
                            site.data[at] = ZERO;
                        }
                    }
                }
            }
        }
        let dense = random_chain(&mut rng, &[bond; 5]);
        let label = format!("bond {bond} spacing {spacing}");
        check(&chains[0], &chains[1], &label);
        check(&chains[0], &dense, &label);
        check(&dense, &chains[1], &label);
    }
}

#[cfg(feature = "parallel")]
#[test]
fn density_samples_find_a_zero_in_structured_sites() {
    use crate::backend::mps::env::{density_samples, looks_dense};

    // Whether entry (a, j, b) of a site with bonds (bl, br) is nonzero.
    type Pattern = fn(usize, usize, usize, usize, usize) -> bool;
    let patterns: [(&str, Pattern); 9] = [
        ("identity at qubit 0", |a, j, b, _, _| j == 0 && a == b),
        ("identity at qubit 1", |a, j, b, _, _| j == 1 && a == b),
        ("identity at both", |a, _, b, _, _| a == b),
        ("shifted diagonals", |a, j, b, bl, br| {
            (a + 1 + 2 * j) % bl.max(br) == b
        }),
        ("antidiagonal", |a, _, b, bl, br| a + b + 1 == bl.max(br)),
        ("two blocks", |a, j, b, bl, br| {
            (2 * a / bl + j) % 2 == 2 * b / br
        }),
        ("two charges", |a, j, b, _, _| (a + j + b) % 2 == 0),
        ("single row", |a, _, _, bl, _| a == bl / 2),
        ("single column", |_, _, b, _, br| b == br / 2),
    ];
    let bonds = [
        2, 3, 7, 8, 16, 21, 31, 32, 33, 40, 63, 64, 65, 96, 100, 128, 144, 200, 256,
    ];
    for bl in bonds {
        for br in bonds {
            let len = bl * 2 * br;
            let mut samples: Vec<usize> = density_samples(len).collect();
            if len < 64 {
                samples.dedup();
            }
            assert_eq!(samples.len(), len.min(64));
            assert!(samples.is_sorted_by(|p, q| p < q), "repeat at {bl} x {br}");
            assert!(samples.iter().all(|&at| at < len));

            assert!(looks_dense(&vec![ONE; len]));
            for (name, nonzero) in patterns {
                let site: Vec<Complex64> = (0..len)
                    .map(|at| {
                        let (a, j, b) = (at / (2 * br), at / br % 2, at % br);
                        if nonzero(a, j, b, bl, br) { ONE } else { ZERO }
                    })
                    .collect();
                assert!(!looks_dense(&site), "{name} at {bl} x {br}");
            }
        }
    }
}

#[test]
fn overlap_at_bond_64_matches_statevector() {
    let n = 14;
    let run = |seed: u64| {
        let circuit = crate::circuits::brickwork_circuit(n, 12, seed);
        let mps = mps_after(&circuit, 64);
        assert_eq!(mps.current_max_bond_dim(), 64);
        assert!(mps.truncation_discarded() < 1e-20);
        let mut sv = StatevectorBackend::new(42);
        sv.init(n, 0).unwrap();
        sv.apply_instructions(&circuit.instructions).unwrap();
        (mps, sv)
    };
    let (a, sv_a) = run(42);
    let (b, sv_b) = run(43);

    let want: Complex64 = sv_a
        .export_statevector()
        .unwrap()
        .iter()
        .zip(sv_b.export_statevector().unwrap())
        .map(|(x, y)| x.conj() * y)
        .sum();
    let got = a.inner_product(&b).unwrap();
    assert!((got - want).norm() < 1e-12, "{got} against {want}");
}

#[cfg(feature = "parallel")]
#[test]
fn inner_product_bits_do_not_depend_on_the_thread_count() {
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let bra = random_chain(&mut rng, &[2, 128, 100, 2]);
    let ket = random_chain(&mut rng, &[2, 96, 128, 2]);
    let at = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| bra.inner_product(&ket).unwrap())
    };
    let one = at(1);
    for threads in [2, 3, 8, 24] {
        assert_eq!(at(threads), one, "{threads} threads");
    }
}
