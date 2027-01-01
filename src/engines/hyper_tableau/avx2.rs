//! AVX2 SIMD kernels for 64-shot transposed Clifford tableaux.

use std::arch::x86_64::*;

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn apply_x(z: &[u64], phase: &mut [u64], mask: u64) {
    let len = phase.len();
    assert_eq!(z.len(), len);
    assert_eq!(len % 4, 0);
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let vm = _mm256_set1_epi64x(mask as i64);
        let mut r = 0;
        while r < len {
            let vz = _mm256_loadu_si256(z.as_ptr().add(r).cast());
            let vp = _mm256_loadu_si256(phase.as_ptr().add(r).cast());
            let np = _mm256_xor_si256(vp, _mm256_and_si256(vz, vm));
            _mm256_storeu_si256(phase.as_mut_ptr().add(r).cast(), np);
            r += 4;
        }
    }
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn apply_z(x: &[u64], phase: &mut [u64], mask: u64) {
    let len = phase.len();
    assert_eq!(x.len(), len);
    assert_eq!(len % 4, 0);
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let vm = _mm256_set1_epi64x(mask as i64);
        let mut r = 0;
        while r < len {
            let vx = _mm256_loadu_si256(x.as_ptr().add(r).cast());
            let vp = _mm256_loadu_si256(phase.as_ptr().add(r).cast());
            let np = _mm256_xor_si256(vp, _mm256_and_si256(vx, vm));
            _mm256_storeu_si256(phase.as_mut_ptr().add(r).cast(), np);
            r += 4;
        }
    }
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn apply_y(x: &[u64], z: &[u64], phase: &mut [u64], mask: u64) {
    let len = phase.len();
    assert_eq!(x.len(), len);
    assert_eq!(z.len(), len);
    assert_eq!(len % 4, 0);
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let vm = _mm256_set1_epi64x(mask as i64);
        let mut r = 0;
        while r < len {
            let vx = _mm256_loadu_si256(x.as_ptr().add(r).cast());
            let vz = _mm256_loadu_si256(z.as_ptr().add(r).cast());
            let vp = _mm256_loadu_si256(phase.as_ptr().add(r).cast());
            let np = _mm256_xor_si256(vp, _mm256_and_si256(_mm256_xor_si256(vx, vz), vm));
            _mm256_storeu_si256(phase.as_mut_ptr().add(r).cast(), np);
            r += 4;
        }
    }
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn apply_h(x: &mut [u64], z: &mut [u64], phase: &mut [u64], mask: u64) {
    let len = phase.len();
    assert_eq!(x.len(), len);
    assert_eq!(z.len(), len);
    assert_eq!(len % 4, 0);
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let vm = _mm256_set1_epi64x(mask as i64);
        let mut r = 0;
        while r < len {
            let vx = _mm256_loadu_si256(x.as_ptr().add(r).cast());
            let vz = _mm256_loadu_si256(z.as_ptr().add(r).cast());
            let vp = _mm256_loadu_si256(phase.as_ptr().add(r).cast());
            let np = _mm256_xor_si256(vp, _mm256_and_si256(_mm256_and_si256(vx, vz), vm));
            let diff = _mm256_and_si256(_mm256_xor_si256(vx, vz), vm);
            _mm256_storeu_si256(phase.as_mut_ptr().add(r).cast(), np);
            _mm256_storeu_si256(x.as_mut_ptr().add(r).cast(), _mm256_xor_si256(vx, diff));
            _mm256_storeu_si256(z.as_mut_ptr().add(r).cast(), _mm256_xor_si256(vz, diff));
            r += 4;
        }
    }
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn apply_s(x: &[u64], z: &mut [u64], phase: &mut [u64], mask: u64) {
    let len = phase.len();
    assert_eq!(x.len(), len);
    assert_eq!(z.len(), len);
    assert_eq!(len % 4, 0);
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let vm = _mm256_set1_epi64x(mask as i64);
        let mut r = 0;
        while r < len {
            let vx = _mm256_loadu_si256(x.as_ptr().add(r).cast());
            let vz = _mm256_loadu_si256(z.as_ptr().add(r).cast());
            let vp = _mm256_loadu_si256(phase.as_ptr().add(r).cast());
            let xm = _mm256_and_si256(vx, vm);
            let np = _mm256_xor_si256(vp, _mm256_and_si256(xm, vz));
            _mm256_storeu_si256(phase.as_mut_ptr().add(r).cast(), np);
            _mm256_storeu_si256(z.as_mut_ptr().add(r).cast(), _mm256_xor_si256(vz, xm));
            r += 4;
        }
    }
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn apply_sdg(x: &[u64], z: &mut [u64], phase: &mut [u64], mask: u64) {
    let len = phase.len();
    assert_eq!(x.len(), len);
    assert_eq!(z.len(), len);
    assert_eq!(len % 4, 0);
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let vm = _mm256_set1_epi64x(mask as i64);
        let mut r = 0;
        while r < len {
            let vx = _mm256_loadu_si256(x.as_ptr().add(r).cast());
            let vz = _mm256_loadu_si256(z.as_ptr().add(r).cast());
            let vp = _mm256_loadu_si256(phase.as_ptr().add(r).cast());
            let xm = _mm256_and_si256(vx, vm);
            let np = _mm256_xor_si256(vp, _mm256_andnot_si256(vz, xm));
            _mm256_storeu_si256(phase.as_mut_ptr().add(r).cast(), np);
            _mm256_storeu_si256(z.as_mut_ptr().add(r).cast(), _mm256_xor_si256(vz, xm));
            r += 4;
        }
    }
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn apply_sx(x: &mut [u64], z: &[u64], phase: &mut [u64], mask: u64) {
    let len = phase.len();
    assert_eq!(x.len(), len);
    assert_eq!(z.len(), len);
    assert_eq!(len % 4, 0);
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let vm = _mm256_set1_epi64x(mask as i64);
        let mut r = 0;
        while r < len {
            let vx = _mm256_loadu_si256(x.as_ptr().add(r).cast());
            let vz = _mm256_loadu_si256(z.as_ptr().add(r).cast());
            let vp = _mm256_loadu_si256(phase.as_ptr().add(r).cast());
            let zm = _mm256_and_si256(vz, vm);
            let np = _mm256_xor_si256(vp, _mm256_andnot_si256(vx, zm));
            _mm256_storeu_si256(phase.as_mut_ptr().add(r).cast(), np);
            _mm256_storeu_si256(x.as_mut_ptr().add(r).cast(), _mm256_xor_si256(vx, zm));
            r += 4;
        }
    }
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn apply_sxdg(x: &mut [u64], z: &[u64], phase: &mut [u64], mask: u64) {
    let len = phase.len();
    assert_eq!(x.len(), len);
    assert_eq!(z.len(), len);
    assert_eq!(len % 4, 0);
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let vm = _mm256_set1_epi64x(mask as i64);
        let mut r = 0;
        while r < len {
            let vx = _mm256_loadu_si256(x.as_ptr().add(r).cast());
            let vz = _mm256_loadu_si256(z.as_ptr().add(r).cast());
            let vp = _mm256_loadu_si256(phase.as_ptr().add(r).cast());
            let zm = _mm256_and_si256(vz, vm);
            let np = _mm256_xor_si256(vp, _mm256_and_si256(vx, zm));
            _mm256_storeu_si256(phase.as_mut_ptr().add(r).cast(), np);
            _mm256_storeu_si256(x.as_mut_ptr().add(r).cast(), _mm256_xor_si256(vx, zm));
            r += 4;
        }
    }
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn apply_cx(
    xc: &[u64],
    xt: &mut [u64],
    zc: &mut [u64],
    zt: &[u64],
    phase: &mut [u64],
    mask: u64,
) {
    let len = phase.len();
    assert_eq!(xc.len(), len);
    assert_eq!(xt.len(), len);
    assert_eq!(zc.len(), len);
    assert_eq!(zt.len(), len);
    assert_eq!(len % 4, 0);
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let vm = _mm256_set1_epi64x(mask as i64);
        let mut r = 0;
        while r < len {
            let vxc = _mm256_loadu_si256(xc.as_ptr().add(r).cast());
            let vxt = _mm256_loadu_si256(xt.as_ptr().add(r).cast());
            let vzc = _mm256_loadu_si256(zc.as_ptr().add(r).cast());
            let vzt = _mm256_loadu_si256(zt.as_ptr().add(r).cast());
            let vp = _mm256_loadu_si256(phase.as_ptr().add(r).cast());
            let xcm = _mm256_and_si256(vxc, vm);
            let ztm = _mm256_and_si256(vzt, vm);
            let pflip = _mm256_andnot_si256(_mm256_xor_si256(vxt, vzc), _mm256_and_si256(xcm, vzt));
            _mm256_storeu_si256(
                phase.as_mut_ptr().add(r).cast(),
                _mm256_xor_si256(vp, pflip),
            );
            _mm256_storeu_si256(xt.as_mut_ptr().add(r).cast(), _mm256_xor_si256(vxt, xcm));
            _mm256_storeu_si256(zc.as_mut_ptr().add(r).cast(), _mm256_xor_si256(vzc, ztm));
            r += 4;
        }
    }
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn apply_cz(
    xa: &[u64],
    xb: &[u64],
    za: &mut [u64],
    zb: &mut [u64],
    phase: &mut [u64],
    mask: u64,
) {
    let len = phase.len();
    assert_eq!(xa.len(), len);
    assert_eq!(xb.len(), len);
    assert_eq!(za.len(), len);
    assert_eq!(zb.len(), len);
    assert_eq!(len % 4, 0);
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let vm = _mm256_set1_epi64x(mask as i64);
        let mut r = 0;
        while r < len {
            let vxa = _mm256_loadu_si256(xa.as_ptr().add(r).cast());
            let vxb = _mm256_loadu_si256(xb.as_ptr().add(r).cast());
            let vza = _mm256_loadu_si256(za.as_ptr().add(r).cast());
            let vzb = _mm256_loadu_si256(zb.as_ptr().add(r).cast());
            let vp = _mm256_loadu_si256(phase.as_ptr().add(r).cast());
            let xam = _mm256_and_si256(vxa, vm);
            let xbm = _mm256_and_si256(vxb, vm);
            let pflip = _mm256_and_si256(_mm256_and_si256(xam, vxb), _mm256_xor_si256(vza, vzb));
            _mm256_storeu_si256(
                phase.as_mut_ptr().add(r).cast(),
                _mm256_xor_si256(vp, pflip),
            );
            _mm256_storeu_si256(za.as_mut_ptr().add(r).cast(), _mm256_xor_si256(vza, xbm));
            _mm256_storeu_si256(zb.as_mut_ptr().add(r).cast(), _mm256_xor_si256(vzb, xam));
            r += 4;
        }
    }
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn apply_swap(
    xa: &mut [u64],
    xb: &mut [u64],
    za: &mut [u64],
    zb: &mut [u64],
    mask: u64,
) {
    let len = xa.len();
    assert_eq!(xb.len(), len);
    assert_eq!(za.len(), len);
    assert_eq!(zb.len(), len);
    assert_eq!(len % 4, 0);
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let vm = _mm256_set1_epi64x(mask as i64);
        let mut r = 0;
        while r < len {
            let vxa = _mm256_loadu_si256(xa.as_ptr().add(r).cast());
            let vxb = _mm256_loadu_si256(xb.as_ptr().add(r).cast());
            let vza = _mm256_loadu_si256(za.as_ptr().add(r).cast());
            let vzb = _mm256_loadu_si256(zb.as_ptr().add(r).cast());
            let dx = _mm256_and_si256(_mm256_xor_si256(vxa, vxb), vm);
            let dz = _mm256_and_si256(_mm256_xor_si256(vza, vzb), vm);
            _mm256_storeu_si256(xa.as_mut_ptr().add(r).cast(), _mm256_xor_si256(vxa, dx));
            _mm256_storeu_si256(xb.as_mut_ptr().add(r).cast(), _mm256_xor_si256(vxb, dx));
            _mm256_storeu_si256(za.as_mut_ptr().add(r).cast(), _mm256_xor_si256(vza, dz));
            _mm256_storeu_si256(zb.as_mut_ptr().add(r).cast(), _mm256_xor_si256(vzb, dz));
            r += 4;
        }
    }
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn rowmul_qubit_sweep(
    sx: u64,
    sz: u64,
    row_mask: &[u64],
    dx: &mut [u64],
    dz: &mut [u64],
    acc_lo: &mut [u64],
    acc_hi: &mut [u64],
) {
    let len = row_mask.len();
    assert_eq!(dx.len(), len);
    assert_eq!(dz.len(), len);
    assert_eq!(acc_lo.len(), len);
    assert_eq!(acc_hi.len(), len);
    assert_eq!(len % 4, 0);
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let vsx = _mm256_set1_epi64x(sx as i64);
        let vsz = _mm256_set1_epi64x(sz as i64);
        let mut r = 0;
        while r < len {
            let rm = _mm256_loadu_si256(row_mask.as_ptr().add(r).cast());
            let x1 = _mm256_and_si256(vsx, rm);
            let z1 = _mm256_and_si256(vsz, rm);
            let x2 = _mm256_loadu_si256(dx.as_ptr().add(r).cast());
            let z2 = _mm256_loadu_si256(dz.as_ptr().add(r).cast());
            let x3 = _mm256_xor_si256(x1, x2);
            let z3 = _mm256_xor_si256(z1, z2);
            _mm256_storeu_si256(dx.as_mut_ptr().add(r).cast(), x3);
            _mm256_storeu_si256(dz.as_mut_ptr().add(r).cast(), z3);

            let y1 = _mm256_and_si256(x1, z1);
            let y2 = _mm256_and_si256(x2, z2);
            let y3 = _mm256_and_si256(x3, z3);
            let lo_q = _mm256_xor_si256(_mm256_xor_si256(y1, y2), y3);
            let hi_q = _mm256_xor_si256(
                _mm256_or_si256(
                    _mm256_and_si256(y1, y2),
                    _mm256_andnot_si256(_mm256_or_si256(y1, y2), y3),
                ),
                _mm256_and_si256(z1, x2),
            );
            let alo = _mm256_loadu_si256(acc_lo.as_ptr().add(r).cast());
            let ahi = _mm256_loadu_si256(acc_hi.as_ptr().add(r).cast());
            let carry = _mm256_and_si256(alo, lo_q);
            _mm256_storeu_si256(
                acc_lo.as_mut_ptr().add(r).cast(),
                _mm256_xor_si256(alo, lo_q),
            );
            _mm256_storeu_si256(
                acc_hi.as_mut_ptr().add(r).cast(),
                _mm256_xor_si256(ahi, _mm256_xor_si256(hi_q, carry)),
            );
            r += 4;
        }
    }
}
