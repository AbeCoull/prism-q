//! Classical condition and boolean expression evaluation across 64 shot lanes.

use crate::circuit::ClassicalCondition;
use crate::circuit::dynamic::{BinaryOp, ClassicalExpr, ClassicalValue, UnaryOp};
use crate::error::Result;

pub(in crate::engines) fn eval_classical_condition(
    c: &ClassicalCondition,
    cbits: &[u64],
    active: u64,
) -> u64 {
    match c {
        ClassicalCondition::BitIsOne(bit) => cbits[*bit] & active,
        ClassicalCondition::BitIsZero(bit) => !cbits[*bit] & active,
        ClassicalCondition::RegisterEquals {
            offset,
            size,
            value,
        }
        | ClassicalCondition::RegisterNotEquals {
            offset,
            size,
            value,
        } => {
            let mut eq = if *size < 64 && (*value >> *size) != 0 {
                0
            } else {
                let mut mask = active;
                let low = (*size).min(64);
                for i in 0..low {
                    let bit_word = cbits[*offset + i];
                    if (*value >> i) & 1 != 0 {
                        mask &= bit_word;
                    } else {
                        mask &= !bit_word;
                    }
                }
                for i in 64..*size {
                    mask &= !cbits[*offset + i];
                }
                mask
            };
            if matches!(c, ClassicalCondition::RegisterNotEquals { .. }) {
                eq = active & !eq;
            }
            eq
        }
        ClassicalCondition::Parity { bits, expected } => {
            let mut acc = 0u64;
            for &bit in bits.iter() {
                acc ^= cbits[bit];
            }
            if *expected {
                acc & active
            } else {
                !acc & active
            }
        }
    }
}

/// Evaluate `expr` across all `active` lanes as a 1-bit mask when every
/// subexpression is guaranteed to produce a non-float `{0, 1}` value (`Bool`
/// or `Int(0 | 1)`).
///
/// Only strictly `{0, 1}` non-float expressions satisfy both
/// `truthy() == (bit == 1)` and `(to_int() & 1 == 1) == (bit == 1)` and agree
/// with full-width integer semantics under `BitAnd`/`BitOr`/`BitXor`. All
/// other expressions return `None` so callers fall back to per-lane
/// `ClassicalExpr::eval`.
pub(super) fn try_eval_bool_expr(expr: &ClassicalExpr, active: u64, cbits: &[u64]) -> Option<u64> {
    match expr {
        ClassicalExpr::Const(ClassicalValue::Bool(value)) => Some(if *value { active } else { 0 }),
        ClassicalExpr::Const(ClassicalValue::Int(0)) => Some(0),
        ClassicalExpr::Const(ClassicalValue::Int(1)) => Some(active),
        ClassicalExpr::Const(_) => None,
        ClassicalExpr::Bit(bit) => Some(cbits[*bit] & active),
        ClassicalExpr::Unary {
            op: UnaryOp::Not,
            operand,
        } => Some(active & !try_eval_bool_expr(operand, active, cbits)?),
        ClassicalExpr::Binary { op, lhs, rhs } => match op {
            BinaryOp::And | BinaryOp::BitAnd => {
                let l = try_eval_bool_expr(lhs, active, cbits)?;
                let r = try_eval_bool_expr(rhs, active, cbits)?;
                Some(l & r)
            }
            BinaryOp::Or | BinaryOp::BitOr => {
                let l = try_eval_bool_expr(lhs, active, cbits)?;
                let r = try_eval_bool_expr(rhs, active, cbits)?;
                Some(l | r)
            }
            BinaryOp::BitXor => {
                let l = try_eval_bool_expr(lhs, active, cbits)?;
                let r = try_eval_bool_expr(rhs, active, cbits)?;
                Some(l ^ r)
            }
            _ => None,
        },
        _ => None,
    }
}

pub(super) fn unpack_lane_cbits(cbits: &[u64], lane: usize, out: &mut [bool]) {
    let bit = 1u64 << lane;
    for (slot, &word) in out.iter_mut().zip(cbits.iter()) {
        *slot = (word & bit) != 0;
    }
}

pub(super) fn eval_expr_truthy_mask(
    expr: &ClassicalExpr,
    active: u64,
    cbits: &[u64],
    vars: &[Vec<ClassicalValue>],
    shot_cbits: &mut [bool],
) -> Result<u64> {
    if let Some(mask) = try_eval_bool_expr(expr, active, cbits) {
        return Ok(mask);
    }
    let mut out = 0u64;
    let mut rem = active;
    while rem != 0 {
        let lane = rem.trailing_zeros() as usize;
        unpack_lane_cbits(cbits, lane, shot_cbits);
        let lane_vars = vars.get(lane).map_or(&[][..], Vec::as_slice);
        if expr.eval(shot_cbits, lane_vars)?.truthy() {
            out |= 1u64 << lane;
        }
        rem &= rem - 1;
    }
    Ok(out)
}
