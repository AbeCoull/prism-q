use std::f64::consts::TAU;
use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use prism_q::pulse::{Device, Envelope, Schedule, Transmon, compile};

mod common;

const NS: f64 = 1e-9;
const ALPHA: f64 = -300e6;

fn transmon(frequency: f64) -> Transmon {
    Transmon {
        frequency,
        anharmonicity: ALPHA,
        levels: 3,
    }
}

fn bench_pulse_compile(c: &mut Criterion) {
    let mut group = c.benchmark_group("pulse_compile");
    common::configure_group(&mut group);

    // Cross resonance: the control driven at the target's frequency, dimension 9,
    // 300 samples of 2 segments, two exponentials each.
    let pair = Device::new([transmon(5.0e9), transmon(4.9e9)]).couple(0, 1, 3e6);
    let mut cr = Schedule::new(NS);
    cr.set_frequency(0, 0.0, 4.9e9).play(
        0,
        0.0,
        300.0 * NS,
        Envelope::GaussianSquare {
            amp: 20e6,
            sigma: 10.0 * NS,
            width: 260.0 * NS,
        },
    );
    group.bench_function(BenchmarkId::new("cr_two_transmon_d3", "300ns"), |b| {
        b.iter(|| black_box(compile(&pair, &cr, 2).unwrap()))
    });

    // A DRAG pi pulse on one site, dimension 3, 20 samples of 8 segments of two
    // exponentials.
    let single = Device::new([transmon(5.0e9)]);
    let mut x = Schedule::new(NS);
    x.play(
        0,
        0.0,
        20.0 * NS,
        Envelope::Drag {
            amp: 46.7e6,
            sigma: 5.0 * NS,
            beta: -1.0 / (TAU * ALPHA),
        },
    );
    group.bench_function(BenchmarkId::new("x_transmon_d3", "20ns"), |b| {
        b.iter(|| black_box(compile(&single, &x, 8).unwrap()))
    });

    // Two 8-level transmons (dim = 64): closed and open Lindblad compilation.
    let pair_d8 = Device::new([
        Transmon {
            frequency: 5.0e9,
            anharmonicity: ALPHA,
            levels: 8,
        },
        Transmon {
            frequency: 4.9e9,
            anharmonicity: ALPHA,
            levels: 8,
        },
    ])
    .couple(0, 1, 3e6);
    let mut cr_100 = Schedule::new(NS);
    cr_100.set_frequency(0, 0.0, 4.9e9).play(
        0,
        0.0,
        100.0 * NS,
        Envelope::GaussianSquare {
            amp: 20e6,
            sigma: 10.0 * NS,
            width: 60.0 * NS,
        },
    );
    group.bench_function(BenchmarkId::new("cr_two_transmon_d8", "100ns"), |b| {
        b.iter(|| black_box(compile(&pair_d8, &cr_100, 2).unwrap()))
    });

    let pair_d8_open = pair_d8
        .clone()
        .relaxation(0, 40e-6, 30e-6)
        .relaxation(1, 50e-6, 35e-6);
    let mut cr_40 = Schedule::new(NS);
    cr_40.set_frequency(0, 0.0, 4.9e9).play(
        0,
        0.0,
        40.0 * NS,
        Envelope::GaussianSquare {
            amp: 20e6,
            sigma: 5.0 * NS,
            width: 20.0 * NS,
        },
    );
    group.bench_function(BenchmarkId::new("cr_two_transmon_d8_open", "40ns"), |b| {
        b.iter(|| black_box(compile(&pair_d8_open, &cr_40, 2).unwrap()))
    });

    // Three 4-level transmons (dim = 64) and three 8-level transmons (dim = 512).
    let triple_d4 = Device::new([
        Transmon {
            frequency: 5.0e9,
            anharmonicity: ALPHA,
            levels: 4,
        },
        Transmon {
            frequency: 4.9e9,
            anharmonicity: ALPHA,
            levels: 4,
        },
        Transmon {
            frequency: 5.1e9,
            anharmonicity: ALPHA,
            levels: 4,
        },
    ])
    .couple(0, 1, 3e6)
    .couple(1, 2, 2.5e6);
    let mut drive_60 = Schedule::new(NS);
    drive_60.play(
        0,
        0.0,
        60.0 * NS,
        Envelope::GaussianSquare {
            amp: 20e6,
            sigma: 6.0 * NS,
            width: 36.0 * NS,
        },
    );
    group.bench_function(BenchmarkId::new("three_transmon_d4", "60ns"), |b| {
        b.iter(|| black_box(compile(&triple_d4, &drive_60, 2).unwrap()))
    });

    let triple_d8 = Device::new([
        Transmon {
            frequency: 5.0e9,
            anharmonicity: ALPHA,
            levels: 8,
        },
        Transmon {
            frequency: 4.9e9,
            anharmonicity: ALPHA,
            levels: 8,
        },
        Transmon {
            frequency: 5.1e9,
            anharmonicity: ALPHA,
            levels: 8,
        },
    ])
    .couple(0, 1, 3e6)
    .couple(1, 2, 2.5e6);
    let mut drive_20 = Schedule::new(NS);
    drive_20.play(
        0,
        0.0,
        20.0 * NS,
        Envelope::Gaussian {
            amp: 20e6,
            sigma: 5.0 * NS,
        },
    );
    group.bench_function(BenchmarkId::new("three_transmon_d8", "20ns"), |b| {
        b.iter(|| black_box(compile(&triple_d8, &drive_20, 2).unwrap()))
    });

    group.finish();
}

criterion_group! {
    name = benches;
    config = common::criterion_config();
    targets = bench_pulse_compile
}
criterion_main!(benches);
