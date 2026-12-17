//! Binary pickle serialization codec for Python bindings.

mod circuit;
mod noise;
mod qec;
mod results;

use num_complex::Complex64;
use prism_q::PauliAxis;

use crate::error::{PyPrismResult, invalid};

const MAGIC: &[u8; 2] = b"PQ";
const VERSION: u8 = 1;

use circuit::read_gate;
pub(crate) use circuit::{
    decode_circuit, encode_circuit, read_condition, read_lone_gate, write_condition, write_gate,
};
pub(crate) use noise::{Pin, decode_noise_model, encode_noise_model, read_channel, write_channel};
pub(crate) use qec::{
    decode_qec_program, encode_qec_program, read_qec_noise, read_record, write_qec_noise,
    write_record,
};
pub(crate) use results::{
    decode_expectation_result, decode_gradient, decode_observable, decode_parameters,
    encode_expectation_result, encode_gradient, encode_observable, encode_parameters,
    restore_parameters,
};

#[derive(Clone, Copy)]
#[repr(u8)]
pub(crate) enum Kind {
    Circuit = b'C',
    Gate = b'G',
    NoiseChannel = b'K',
    NoiseModel = b'N',
    Parameters = b'P',
    QecProgram = b'Q',
    PauliObservable = b'O',
    Condition = b'D',
    RecordRef = b'R',
    QecNoise = b'E',
    ExpectationGradient = b'X',
    ExpectationResult = b'V',
}

pub(crate) struct Writer(Vec<u8>);

impl Writer {
    pub(crate) fn new(kind: Kind) -> Self {
        let mut out = Vec::with_capacity(64);
        out.extend_from_slice(MAGIC);
        out.push(kind as u8);
        out.push(VERSION);
        Self(out)
    }

    pub(crate) fn finish(self) -> Vec<u8> {
        self.0
    }

    fn u8(&mut self, value: u8) {
        self.0.push(value);
    }

    fn u64(&mut self, value: u64) {
        self.0.extend_from_slice(&value.to_le_bytes());
    }

    fn usize(&mut self, value: usize) {
        self.u64(value as u64);
    }

    fn bool(&mut self, value: bool) {
        self.u8(u8::from(value));
    }

    fn f64(&mut self, value: f64) {
        self.u64(value.to_bits());
    }

    fn c64(&mut self, value: Complex64) {
        self.f64(value.re);
        self.f64(value.im);
    }

    fn str(&mut self, value: &str) {
        self.usize(value.len());
        self.0.extend_from_slice(value.as_bytes());
    }

    fn usizes(&mut self, values: &[usize]) {
        self.usize(values.len());
        for &value in values {
            self.usize(value);
        }
    }

    fn f64s(&mut self, values: &[f64]) {
        self.usize(values.len());
        for &value in values {
            self.f64(value);
        }
    }

    fn c64s(&mut self, values: impl ExactSizeIterator<Item = Complex64>) {
        self.usize(values.len());
        for value in values {
            self.c64(value);
        }
    }
}

pub(crate) struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    pub(crate) fn new(data: &'a [u8], kind: Kind) -> PyPrismResult<Self> {
        if data.len() < 4 || &data[..2] != MAGIC {
            return Err(invalid("not a PRISM-Q pickle payload"));
        }
        if data[2] != kind as u8 {
            return Err(invalid(format!(
                "pickle payload holds kind {:?}, expected {:?}",
                data[2] as char, kind as u8 as char
            )));
        }
        if data[3] != VERSION {
            return Err(invalid(format!(
                "pickle payload has format version {}, this build reads version {VERSION}",
                data[3]
            )));
        }
        Ok(Self { data, pos: 4 })
    }

    pub(crate) fn at_end(&self) -> bool {
        self.pos == self.data.len()
    }

    pub(crate) fn finish(self) -> PyPrismResult<()> {
        if self.pos != self.data.len() {
            return Err(invalid("pickle payload has trailing bytes"));
        }
        Ok(())
    }

    fn take(&mut self, len: usize) -> PyPrismResult<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .filter(|&end| end <= self.data.len())
            .ok_or_else(|| invalid("pickle payload is truncated"))?;
        let bytes = &self.data[self.pos..end];
        self.pos = end;
        Ok(bytes)
    }

    fn u8(&mut self) -> PyPrismResult<u8> {
        Ok(self.take(1)?[0])
    }

    fn u64(&mut self) -> PyPrismResult<u64> {
        let bytes = self.take(8)?;
        Ok(u64::from_le_bytes(
            bytes.try_into().expect("took eight bytes"),
        ))
    }

    fn usize(&mut self) -> PyPrismResult<usize> {
        usize::try_from(self.u64()?).map_err(|_| invalid("pickle payload index overflows usize"))
    }

    /// A length prefix, bounded by the bytes left so a corrupt prefix cannot
    /// drive a huge allocation.
    fn len(&mut self, min_item_bytes: usize) -> PyPrismResult<usize> {
        let len = self.usize()?;
        if len.saturating_mul(min_item_bytes.max(1)) > self.data.len() - self.pos {
            return Err(invalid("pickle payload is truncated"));
        }
        Ok(len)
    }

    fn bool(&mut self) -> PyPrismResult<bool> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            other => Err(invalid(format!("pickle payload has bool byte {other}"))),
        }
    }

    fn f64(&mut self) -> PyPrismResult<f64> {
        Ok(f64::from_bits(self.u64()?))
    }

    fn c64(&mut self) -> PyPrismResult<Complex64> {
        Ok(Complex64::new(self.f64()?, self.f64()?))
    }

    fn str(&mut self) -> PyPrismResult<String> {
        let len = self.len(1)?;
        String::from_utf8(self.take(len)?.to_vec())
            .map_err(|_| invalid("pickle payload holds a string that is not UTF-8"))
    }

    fn usizes(&mut self) -> PyPrismResult<Vec<usize>> {
        let len = self.len(8)?;
        (0..len).map(|_| self.usize()).collect()
    }

    fn f64s(&mut self) -> PyPrismResult<Vec<f64>> {
        let len = self.len(8)?;
        (0..len).map(|_| self.f64()).collect()
    }

    fn c64s(&mut self) -> PyPrismResult<Vec<Complex64>> {
        let len = self.len(16)?;
        (0..len).map(|_| self.c64()).collect()
    }

    fn matrix<const N: usize>(&mut self) -> PyPrismResult<[[Complex64; N]; N]> {
        let flat = self.c64s()?;
        if flat.len() != N * N {
            return Err(invalid(format!(
                "pickle payload holds {} matrix entries, expected {}",
                flat.len(),
                N * N
            )));
        }
        let mut mat = [[Complex64::new(0.0, 0.0); N]; N];
        for (row, chunk) in mat.iter_mut().zip(flat.as_chunks::<N>().0) {
            row.copy_from_slice(chunk);
        }
        Ok(mat)
    }
}

pub(super) fn bad_tag(what: &str, tag: u8) -> crate::error::PyPrismError {
    invalid(format!("pickle payload has unknown {what} tag {tag}"))
}

pub(super) fn flat<const N: usize>(
    mat: &[[Complex64; N]; N],
) -> impl ExactSizeIterator<Item = Complex64> {
    mat.as_flattened().to_vec().into_iter()
}

pub(super) fn axis_tag(axis: PauliAxis) -> u8 {
    match axis {
        PauliAxis::X => 0,
        PauliAxis::Y => 1,
        PauliAxis::Z => 2,
    }
}

pub(super) fn axis_of(tag: u8) -> PyPrismResult<PauliAxis> {
    match tag {
        0 => Ok(PauliAxis::X),
        1 => Ok(PauliAxis::Y),
        2 => Ok(PauliAxis::Z),
        other => Err(bad_tag("Pauli axis", other)),
    }
}
