//! Resolution of qubit and bit operands to indices.

use super::*;

impl<'a> Parser<'a> {
    /// Qubits an operand names: a physical index, a whole register, one
    /// element, a slice, or an alias of any of those.
    pub(in crate::circuit::openqasm) fn qubits_of(
        &self,
        operand: &Operand,
    ) -> Result<SmallVec<[usize; 4]>> {
        let name = match &operand.name {
            OperandName::Physical(index) => return Ok(smallvec![*index]),
            OperandName::Register(name) => name,
        };
        if let Some(indices) = self.alias_indices(ast::RegisterKind::Qubit, name, operand)? {
            return Ok(indices);
        }
        self.register_indices(&self.qregs, ast::RegisterKind::Qubit, name, operand)
    }

    pub(in crate::circuit::openqasm) fn bits_of(
        &self,
        operand: &Operand,
    ) -> Result<SmallVec<[usize; 4]>> {
        let Some(name) = operand.register() else {
            return Err(parse_error(
                operand.line,
                format!(
                    "`{}` is a qubit where a classical bit belongs",
                    operand.describe()
                ),
            ));
        };
        if let Some(indices) = self.alias_indices(ast::RegisterKind::Classical, name, operand)? {
            return Ok(indices);
        }
        self.register_indices(&self.cregs, ast::RegisterKind::Classical, name, operand)
    }

    pub(in crate::circuit::openqasm) fn bit_of(&self, operand: &Operand) -> Result<usize> {
        match self.bits_of(operand)?.as_slice() {
            [single] => Ok(*single),
            other => Err(parse_error(
                operand.line,
                format!(
                    "`{}` names {} bits where one belongs",
                    operand.describe(),
                    other.len()
                ),
            )),
        }
    }

    fn alias_indices(
        &self,
        kind: ast::RegisterKind,
        name: &str,
        operand: &Operand,
    ) -> Result<Option<SmallVec<[usize; 4]>>> {
        let Some(alias) = self.alias(name) else {
            return Ok(None);
        };
        if alias.kind != kind {
            return Err(parse_error(
                operand.line,
                format!("alias `{name}` names {}s", alias.kind.name()),
            ));
        }
        let Some(index) = &operand.index else {
            return Ok(Some(alias.indices.iter().copied().collect()));
        };
        let picks = self.pick_indices(alias.indices.len(), index, kind, operand)?;
        Ok(Some(picks.iter().map(|at| alias.indices[*at]).collect()))
    }

    fn register_indices(
        &self,
        registers: &HashMap<&'a str, Register>,
        kind: ast::RegisterKind,
        name: &str,
        operand: &Operand,
    ) -> Result<SmallVec<[usize; 4]>> {
        let register = registers
            .get(name)
            .ok_or_else(|| PrismError::UndefinedRegister {
                name: name.to_string(),
                line: operand.line,
            })?;
        let Some(index) = &operand.index else {
            return Ok((0..register.size).map(|at| register.offset + at).collect());
        };
        let picks = self.pick_indices(register.size, index, kind, operand)?;
        Ok(picks.iter().map(|at| register.offset + at).collect())
    }

    /// Positions a subscript names on a run of `size`.
    pub(in crate::circuit::openqasm) fn pick_indices(
        &self,
        size: usize,
        index: &Index,
        kind: ast::RegisterKind,
        operand: &Operand,
    ) -> Result<SmallVec<[usize; 4]>> {
        let line = operand.line;
        let from_end = |value: i64| {
            if value < 0 {
                value.saturating_add(size as i64)
            } else {
                value
            }
        };
        let check_resolved = |at: i64, written: i64| -> Result<usize> {
            let index = usize::try_from(at).map_err(|_| {
                parse_error(
                    line,
                    format!(
                        "index {written} in `{}` is before its start",
                        operand.describe()
                    ),
                )
            })?;
            if index >= size {
                return Err(invalid_index(kind, index, size));
            }
            Ok(index)
        };
        let bound = |value: i64| -> Result<usize> { check_resolved(from_end(value), value) };
        match index {
            Index::Single(expr) => Ok(smallvec![bound(self.integer_of(expr, line)?)?]),
            Index::Set(entries) => {
                let mut out = SmallVec::new();
                for entry in entries {
                    out.push(bound(self.integer_of(entry, line)?)?);
                }
                Ok(out)
            }
            Index::Range(range) => {
                let at = |bound: &Option<Expr>, fallback: i64| -> Result<i64> {
                    match bound {
                        None => Ok(fallback),
                        Some(expr) => self.integer_of(expr, line),
                    }
                };
                let stride = at(&range.step, 1)?;
                if stride == 0 {
                    return Err(parse_error(
                        line,
                        format!("range step in `{}` must be non-zero", operand.describe()),
                    ));
                }
                let (default_start, default_stop) = if stride > 0 {
                    (0, size as i64 - 1)
                } else {
                    (size as i64 - 1, 0)
                };
                let first = from_end(at(&range.start, default_start)?);
                let last = from_end(at(&range.stop, default_stop)?);
                let mut out = SmallVec::new();
                let mut at = first;
                while (stride > 0 && at <= last) || (stride < 0 && at >= last) {
                    let reported = if at < 0 {
                        at.saturating_sub(size as i64)
                    } else {
                        at
                    };
                    out.push(check_resolved(at, reported)?);
                    // A step past the integer range is past `last` too.
                    let Some(next) = at.checked_add(stride) else {
                        break;
                    };
                    at = next;
                }
                if out.is_empty() {
                    return Err(parse_error(
                        line,
                        format!("`{}` names no index", operand.describe()),
                    ));
                }
                Ok(out)
            }
        }
    }
}

/// Row-major position of `array[indices]`, each index folded by `fold`.
pub(super) fn element_offset(
    array: &ClassicalArray,
    name: &str,
    indices: &[Expr],
    line: usize,
    fold: impl Fn(&Expr) -> Result<ClassicalValue>,
) -> Result<usize> {
    if indices.len() != array.dims.len() {
        return Err(parse_error(
            line,
            format!(
                "`{name}` has {} dimension(s) but is indexed with {}",
                array.dims.len(),
                indices.len()
            ),
        ));
    }
    let mut at = 0usize;
    for (index, &size) in indices.iter().zip(&array.dims) {
        at = at * size + position(fold(index)?.to_float(), size, name, line)?;
    }
    Ok(at)
}

/// The position index `written` names along a dimension of `size`, where a
/// negative index counts from the end.
fn position(written: f64, size: usize, name: &str, line: usize) -> Result<usize> {
    let value = if written < 0.0 {
        written + size as f64
    } else {
        written
    };
    if value.fract() != 0.0 || value < 0.0 || value >= size as f64 {
        return Err(parse_error(
            line,
            format!("index {written} is outside `{name}`, whose dimension has size {size}"),
        ));
    }
    Ok(value as usize)
}

/// Positions an inclusive `start:step:stop` range names along a dimension of
/// `size`, an open bound reaching the end it faces.
pub(super) fn range_positions(
    range: &ast::Range,
    size: usize,
    name: &str,
    line: usize,
    fold: impl Fn(&Expr) -> Result<ClassicalValue>,
) -> Result<Vec<usize>> {
    let bound = |expr: &Option<Expr>, fallback: i64| -> Result<i64> {
        match expr {
            None => Ok(fallback),
            Some(expr) => whole(fold(expr)?, line),
        }
    };
    let from_end = |value: i64| {
        if value < 0 {
            value.saturating_add(size as i64)
        } else {
            value
        }
    };
    let step = bound(&range.step, 1)?;
    if step == 0 {
        return Err(parse_error(
            line,
            format!("range step in `{name}[{range}]` must be non-zero"),
        ));
    }
    let (default_start, default_stop) = if step > 0 {
        (0, size as i64 - 1)
    } else {
        (size as i64 - 1, 0)
    };
    let first = from_end(bound(&range.start, default_start)?);
    let last = from_end(bound(&range.stop, default_stop)?);
    let mut out = Vec::new();
    let mut at = first;
    while (step > 0 && at <= last) || (step < 0 && at >= last) {
        let index = usize::try_from(at)
            .ok()
            .filter(|&index| index < size)
            .ok_or_else(|| {
                let reported = if at < 0 {
                    at.saturating_sub(size as i64)
                } else {
                    at
                };
                parse_error(
                    line,
                    format!(
                        "index {reported} is outside `{name}`, whose dimension has size {size}"
                    ),
                )
            })?;
        out.push(index);
        let Some(next) = at.checked_add(step) else {
            break;
        };
        at = next;
    }
    Ok(out)
}

/// The elements a subscript of an array names: the shape it leaves, each fixed
/// index dropping its dimension and each range keeping one, and the row-major
/// positions it covers, in order.
pub(super) struct ArrayView {
    pub(super) dims: Vec<usize>,
    pub(super) offsets: Vec<usize>,
}

pub(super) fn array_view(
    array: &ClassicalArray,
    name: &str,
    indices: &[Expr],
    line: usize,
    fold: impl Fn(&Expr) -> Result<ClassicalValue>,
) -> Result<ArrayView> {
    if indices.len() > array.dims.len() {
        return Err(parse_error(
            line,
            format!(
                "`{name}` has {} dimension(s) but is indexed with {}",
                array.dims.len(),
                indices.len()
            ),
        ));
    }
    let mut dims = Vec::new();
    let mut offsets = vec![0usize];
    for (axis, &size) in array.dims.iter().enumerate() {
        let picks = match indices.get(axis) {
            None => (0..size).collect(),
            Some(Expr::Range(range)) => range_positions(range, size, name, line, &fold)?,
            Some(index) => vec![position(fold(index)?.to_float(), size, name, line)?],
        };
        if !matches!(indices.get(axis), Some(index) if !matches!(index, Expr::Range(_))) {
            dims.push(picks.len());
        }
        offsets = offsets
            .iter()
            .flat_map(|&base| picks.iter().map(move |&pick| base * size + pick))
            .collect();
    }
    Ok(ArrayView { dims, offsets })
}
