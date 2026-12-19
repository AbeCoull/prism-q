//! Kani proofs and unit tests for Clifford register Pauli algebra and bit compression.

use super::super::{RegisterGate, RegisterPauli, conjugate, letter_phase};
use super::compress;

fn anticommute(a: RegisterPauli, b: RegisterPauli) -> bool {
    ((a.x & b.z) ^ (a.z & b.x)).count_ones() & 1 == 1
}

fn check_compress_invariants(word1: u64, word2: u64, mask: u64) {
    let bits = mask.count_ones();
    let c1 = compress(word1, mask);
    let c2 = compress(word2, mask);
    if bits < 64 {
        assert!(c1 < (1u64 << bits));
        assert!(c2 < (1u64 << bits));
    }
    assert_eq!(c1.count_ones(), (word1 & mask).count_ones());
    assert_eq!(c1 == c2, (word1 & mask) == (word2 & mask));
}

fn check_pauli_group_laws(a: RegisterPauli, b: RegisterPauli, c: RegisterPauli) {
    let ab = a.mul(b);
    let ba = b.mul(a);
    assert_eq!(ab.x, ba.x);
    assert_eq!(ab.z, ba.z);
    if anticommute(a, b) {
        assert_eq!(ab.phase4, (ba.phase4 + 2) & 3);
    } else {
        assert_eq!(ab.phase4, ba.phase4);
    }

    let ab_c = ab.mul(c);
    let a_bc = a.mul(b.mul(c));
    assert_eq!((ab_c.x, ab_c.z, ab_c.phase4), (a_bc.x, a_bc.z, a_bc.phase4));

    let aa = a.mul(a);
    assert_eq!(aa.x, 0);
    assert_eq!(aa.z, 0);
    assert_eq!(aa.phase4, (a.phase4.wrapping_mul(2)) & 3);
    assert_eq!(letter_phase(a.x, a.z, a.x, a.z) & 3, 0);
}

fn check_conjugate_invariants(a: RegisterPauli, b: RegisterPauli, gate: RegisterGate) {
    // Homomorphism: U (A B) U^dag == (U A U^dag) (U B U^dag)
    let mut ab = a.mul(b);
    conjugate(&mut ab, &gate);
    let mut ca = a;
    let mut cb = b;
    conjugate(&mut ca, &gate);
    conjugate(&mut cb, &gate);
    let ca_cb = ca.mul(cb);
    assert_eq!((ab.x, ab.z, ab.phase4), (ca_cb.x, ca_cb.z, ca_cb.phase4));

    // Preserves commutation
    assert_eq!(anticommute(a, b), anticommute(ca, cb));

    // Gate order
    match gate {
        RegisterGate::H(_) | RegisterGate::CxFan { .. } => {
            let mut twice = ca;
            conjugate(&mut twice, &gate);
            assert_eq!((twice.x, twice.z, twice.phase4), (a.x, a.z, a.phase4));
        }
        RegisterGate::Sdg(_) => {
            let mut p = ca;
            for _ in 0..3 {
                conjugate(&mut p, &gate);
            }
            assert_eq!((p.x, p.z, p.phase4), (a.x, a.z, a.phase4));
        }
    }
}

#[cfg(kani)]
mod proofs {
    use super::*;

    #[kani::proof]
    #[kani::unwind(10)]
    fn clifford_register_compress_bounds_and_injective() {
        let word1: u64 = kani::any();
        let word2: u64 = kani::any();
        let mask: u64 = kani::any();
        kani::assume(mask < (1u64 << 8));
        check_compress_invariants(word1, word2, mask);
    }

    #[kani::proof]
    fn clifford_register_pauli_mul_group_laws() {
        let a = RegisterPauli {
            x: kani::any::<u64>() & 0xF,
            z: kani::any::<u64>() & 0xF,
            phase4: kani::any::<u8>() & 3,
        };
        let b = RegisterPauli {
            x: kani::any::<u64>() & 0xF,
            z: kani::any::<u64>() & 0xF,
            phase4: kani::any::<u8>() & 3,
        };
        let c = RegisterPauli {
            x: kani::any::<u64>() & 0xF,
            z: kani::any::<u64>() & 0xF,
            phase4: kani::any::<u8>() & 3,
        };
        check_pauli_group_laws(a, b, c);
    }

    #[kani::proof]
    #[kani::unwind(6)]
    fn clifford_register_conjugate_orders_and_homomorphism() {
        let a = RegisterPauli {
            x: kani::any::<u64>() & 0xF,
            z: kani::any::<u64>() & 0xF,
            phase4: kani::any::<u8>() & 3,
        };
        let b = RegisterPauli {
            x: kani::any::<u64>() & 0xF,
            z: kani::any::<u64>() & 0xF,
            phase4: kani::any::<u8>() & 3,
        };
        let q: usize = kani::any();
        kani::assume(q < 4);
        let gate_kind: u8 = kani::any();
        let gate = match gate_kind % 3 {
            0 => RegisterGate::H(q),
            1 => RegisterGate::Sdg(q),
            _ => {
                let controls: usize = kani::any();
                kani::assume(controls < (1usize << 4));
                kani::assume((controls & (1usize << q)) == 0);
                RegisterGate::CxFan {
                    controls,
                    target: q,
                }
            }
        };
        check_conjugate_invariants(a, b, gate);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn clifford_register_algebra_proof_invariants() {
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        for _ in 0..128 {
            let mask = rng.random::<u64>() & 0xFF;
            check_compress_invariants(rng.random(), rng.random(), mask);

            let mut rand_pauli = || RegisterPauli {
                x: rng.random(),
                z: rng.random(),
                phase4: rng.random::<u8>() & 3,
            };
            let (a, b, c) = (rand_pauli(), rand_pauli(), rand_pauli());
            check_pauli_group_laws(a, b, c);

            let q = rng.random_range(0..6);
            check_conjugate_invariants(a, b, RegisterGate::H(q));
            check_conjugate_invariants(a, b, RegisterGate::Sdg(q));
            let controls = ((rng.random::<u64>() as usize) & 0x3F) & !(1usize << q);
            check_conjugate_invariants(
                a,
                b,
                RegisterGate::CxFan {
                    controls,
                    target: q,
                },
            );
        }
    }
}
