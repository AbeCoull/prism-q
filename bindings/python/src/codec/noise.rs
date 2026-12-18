//! Noise channel and noise model pickle codecs.

use prism_q::{Gate, NoiseChannel, NoiseEvent, NoiseModel, ReadoutError};
use smallvec::SmallVec;

use crate::error::{PyPrismResult, invalid};

use super::*;

pub(crate) fn write_channel(w: &mut Writer, channel: &NoiseChannel) -> PyPrismResult<()> {
    match channel {
        NoiseChannel::Pauli { px, py, pz } => {
            w.u8(0);
            w.f64s(&[*px, *py, *pz]);
        }
        NoiseChannel::Depolarizing { p } => {
            w.u8(1);
            w.f64(*p);
        }
        NoiseChannel::AmplitudeDamping { gamma } => {
            w.u8(2);
            w.f64(*gamma);
        }
        NoiseChannel::PhaseDamping { gamma } => {
            w.u8(3);
            w.f64(*gamma);
        }
        NoiseChannel::ThermalRelaxation {
            t1,
            t2,
            gate_time,
            excited_population,
        } => {
            w.u8(4);
            w.f64s(&[*t1, *t2, *gate_time, *excited_population]);
        }
        NoiseChannel::TwoQubitDepolarizing { p } => {
            w.u8(5);
            w.f64(*p);
        }
        NoiseChannel::Custom { kraus } => {
            w.u8(6);
            w.usize(kraus.len());
            for mat in kraus {
                w.c64s(flat(mat));
            }
        }
        NoiseChannel::Kraus2q { kraus } => {
            w.u8(7);
            w.usize(kraus.len());
            for mat in kraus {
                w.c64s(flat(mat));
            }
        }
        NoiseChannel::Leakage { p } => {
            w.u8(8);
            w.f64(*p);
        }
        NoiseChannel::Seepage { p } => {
            w.u8(9);
            w.f64(*p);
        }
        NoiseChannel::LeakageTransport { p } => {
            w.u8(10);
            w.f64(*p);
        }
        NoiseChannel::QuasiStatic { axis, weights } => {
            w.u8(11);
            w.u8(axis_tag(*axis));
            w.usize(weights.len());
            for &(source, weight) in weights {
                w.usize(source);
                w.f64(weight);
            }
        }
        NoiseChannel::Kraus { num_qubits, kraus } => {
            w.u8(12);
            w.usize(*num_qubits);
            w.usize(kraus.len());
            for mat in kraus {
                w.c64s(mat.iter().copied());
            }
        }
        other => {
            return Err(invalid(format!(
                "noise channel {other:?} has no pickle encoding"
            )));
        }
    }
    Ok(())
}

pub(crate) fn read_channel(r: &mut Reader<'_>) -> PyPrismResult<NoiseChannel> {
    let tag = r.u8()?;
    let fixed = |r: &mut Reader<'_>, n: usize| -> PyPrismResult<Vec<f64>> {
        let values = r.f64s()?;
        if values.len() != n {
            return Err(invalid("pickle payload holds a malformed noise channel"));
        }
        Ok(values)
    };
    Ok(match tag {
        0 => {
            let v = fixed(r, 3)?;
            NoiseChannel::Pauli {
                px: v[0],
                py: v[1],
                pz: v[2],
            }
        }
        1 => NoiseChannel::Depolarizing { p: r.f64()? },
        2 => NoiseChannel::AmplitudeDamping { gamma: r.f64()? },
        3 => NoiseChannel::PhaseDamping { gamma: r.f64()? },
        4 => {
            let v = fixed(r, 4)?;
            NoiseChannel::ThermalRelaxation {
                t1: v[0],
                t2: v[1],
                gate_time: v[2],
                excited_population: v[3],
            }
        }
        5 => NoiseChannel::TwoQubitDepolarizing { p: r.f64()? },
        6 => {
            let len = r.len(64)?;
            NoiseChannel::Custom {
                kraus: (0..len)
                    .map(|_| r.matrix::<2>())
                    .collect::<PyPrismResult<_>>()?,
            }
        }
        7 => {
            let len = r.len(256)?;
            NoiseChannel::Kraus2q {
                kraus: (0..len)
                    .map(|_| r.matrix::<4>())
                    .collect::<PyPrismResult<_>>()?,
            }
        }
        8 => NoiseChannel::Leakage { p: r.f64()? },
        9 => NoiseChannel::Seepage { p: r.f64()? },
        10 => NoiseChannel::LeakageTransport { p: r.f64()? },
        11 => {
            let axis = axis_of(r.u8()?)?;
            let len = r.len(16)?;
            NoiseChannel::QuasiStatic {
                axis,
                weights: (0..len)
                    .map(|_| Ok((r.usize()?, r.f64()?)))
                    .collect::<PyPrismResult<_>>()?,
            }
        }
        12 => {
            let num_qubits = r.usize()?;
            let len = r.len(16)?;
            let mut kraus = Vec::with_capacity(len);
            for _ in 0..len {
                kraus.push(r.c64s()?);
            }
            NoiseChannel::kraus(kraus, num_qubits)?
        }
        other => return Err(bad_tag("noise channel", other)),
    })
}

pub(crate) fn encode_noise_model(model: &NoiseModel) -> PyPrismResult<Vec<u8>> {
    let mut w = Writer::new(Kind::NoiseModel);
    w.usize(model.after_gate.len());
    for slot in &model.after_gate {
        w.usize(slot.len());
        for event in slot {
            write_channel(&mut w, &event.channel)?;
            w.usizes(&event.qubits);
        }
    }
    w.usize(model.readout.len());
    for entry in &model.readout {
        match entry {
            Some(readout) => {
                w.bool(true);
                w.f64(readout.p01);
                w.f64(readout.p10);
            }
            None => w.bool(false),
        }
    }
    Ok(w.finish())
}

pub(crate) fn decode_noise_model(data: &[u8]) -> PyPrismResult<NoiseModel> {
    let mut r = Reader::new(data, Kind::NoiseModel)?;
    let slots = r.len(8)?;
    let mut after_gate = Vec::with_capacity(slots);
    for _ in 0..slots {
        let events = r.len(1)?;
        let mut slot = Vec::with_capacity(events);
        for _ in 0..events {
            let channel = read_channel(&mut r)?;
            let qubits = SmallVec::from_vec(r.usizes()?);
            slot.push(NoiseEvent { channel, qubits });
        }
        after_gate.push(slot);
    }
    let bits = r.len(1)?;
    let mut readout = Vec::with_capacity(bits);
    for _ in 0..bits {
        readout.push(if r.bool()? {
            Some(ReadoutError {
                p01: r.f64()?,
                p10: r.f64()?,
            })
        } else {
            None
        });
    }
    r.finish()?;
    Ok(NoiseModel {
        after_gate,
        readout,
    })
}

/// The gates a parameter set was pinned against, one per pinned link, so the
/// edit guard survives a round trip; `Parameters` keeps the pin private.
pub(crate) type Pin = Vec<(Gate, SmallVec<[usize; 4]>)>;
